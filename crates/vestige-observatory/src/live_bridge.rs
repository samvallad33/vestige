//! Allocation-free `LiveBridge`: manages the real 2.5D 4-Column `Strata` Causal Bus DAG,
//! octilinear PCB edges, binary `/ws` `TelemetryFrame` ingestion, critically-damped
//! 2.5D/2D camera glide, `< 15 µs` 3D ray-slab picking, 2D NDC projection,
//! deterministic timeline replay reset, and spatial `AudioTrigger` emission.

use bytemuck::Zeroable;
use vestige_telemetry::{
    EventKind, GateVerdict, PassportEventKind, RuntimeKind, TELEMETRY_FRAME_BYTES, TelemetryFrame,
    encode_hex_32, fnv1a_64,
};

use crate::cubecl_kernels::{
    LIVE_BIRTH_SENTINEL, deterministic_node_seed, slab_elevation_y, solve_strata_causal_layout,
    splitmix64, step_kinetic_nodes,
};
use crate::gpu_types::{
    AudioTrigger, EDGE_KIND_CAUSAL, EDGE_KIND_CONTRADICTS_BLOCK, EDGE_KIND_PASSPORT_FORK,
    FOCUS_MASK_ACTIVE, GpuCausalEdge, GpuStrataNode, NODE_COL_AUTO, NODE_KIND_INTERCEPT,
    NODE_KIND_MEMORY, NODE_KIND_PASSPORT, ObservatoryUniforms,
};

pub const MAX_NODES: usize = 512;
pub const MAX_EDGES: usize = 2048;
pub const RING_FRAMES: usize = 1024;
pub const AUDIO_RING_CAP: usize = 32;
const SESSION_HYDRATION_CAP: usize = 32;
const INTERCEPT_POOL_CAP: usize = 64;

/// Default 2.5D oblique CAD drafting camera parameters looking cleanly across `x = -3.6..+3.6`.
pub const DEFAULT_ORBIT_YAW: f32 = 0.0;
pub const DEFAULT_ORBIT_PITCH: f32 = 0.62;
pub const TOP_DOWN_PLAN_PITCH: f32 = 1.48;
pub const DEFAULT_ORBIT_DISTANCE: f32 = 7.6;

/// Decoded inspection summary for a validated 256-byte `TelemetryFrame` across the live bridge.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedFrameSummary {
    pub kind: EventKind,
    pub seq: u64,
    pub timestamp_us: u64,
    pub focus_kind: &'static str,
    pub process_spawned: bool,
    pub decision: &'static str,
    pub runtime_name: &'static str,
    pub tool_label: String,
    pub rule_id: String,
    pub owasp_asi: String,
    pub target_preview: String,
    pub receipt_digest_hex: String,
    pub exit_code: Option<i32>,
    pub passport_status_code: Option<u32>,
    pub branch_id: Option<u64>,
    pub parent_branch_id: Option<u64>,
    pub itc_hex: Option<String>,
    pub intent_uid: Option<u64>,
    pub gate_uid: Option<u64>,
}

/// Decode a 256-byte wire `TelemetryFrame` into a structured inspection summary without lossy UTF-8 binary corruption.
#[must_use]
pub fn decode_frame_summary(bytes: &[u8]) -> Option<DecodedFrameSummary> {
    let frame = TelemetryFrame::from_bytes(bytes)?;
    let kind = frame.kind();
    let seq = frame.header.seq;
    let timestamp_us = frame.header.timestamp_us;

    match kind {
        EventKind::RsbHydration => {
            let p = frame.as_rsb_hydration()?;
            Some(DecodedFrameSummary {
                kind,
                seq,
                timestamp_us,
                focus_kind: "memory",
                process_spawned: true,
                decision: "RECALLED",
                runtime_name: "Strata",
                tool_label: format!("RSB {}/{}", p.winning_count, p.candidate_count),
                rule_id: String::new(),
                owasp_asi: String::new(),
                target_preview: String::new(),
                receipt_digest_hex: String::new(),
                exit_code: None,
                passport_status_code: None,
                branch_id: None,
                parent_branch_id: None,
                itc_hex: None,
                intent_uid: None,
                gate_uid: None,
            })
        }
        EventKind::OperatorPreToolUse => {
            let p = frame.as_pre_tool_use()?;
            let is_block = p.verdict == GateVerdict::Block as u8;
            let is_warn = p.verdict == GateVerdict::Warn as u8;
            let tlen = usize::from(p.tool_label_len).min(p.tool_label.len());
            let rlen = usize::from(p.rule_id_len).min(p.rule_id.len());
            let alen = usize::from(p.owasp_asi_len).min(p.owasp_asi.len());
            let (flat, tplen) = p.target_preview_flat();

            let mut intent_key = [0_u8; 17];
            intent_key[..8].copy_from_slice(b"V_INTENT");
            intent_key[8] = p.runtime_id;
            intent_key[9..17].copy_from_slice(&p.session_hash.to_le_bytes());
            let intent_uid = fnv1a_64(&intent_key);

            let mut gate_key = [0_u8; 48];
            gate_key[0..8].copy_from_slice(&seq.to_le_bytes());
            gate_key[8..16].copy_from_slice(&p.session_hash.to_le_bytes());
            gate_key[16..24].copy_from_slice(&p.target_resource_id.to_le_bytes());
            gate_key[24..24 + rlen].copy_from_slice(&p.rule_id[..rlen]);
            let gate_uid = fnv1a_64(&gate_key[..24 + rlen]);

            let has_digest = p.receipt_digest.iter().any(|&b| b != 0);
            let receipt_digest_hex = if has_digest {
                encode_hex_32(&p.receipt_digest)
            } else {
                String::new()
            };

            Some(DecodedFrameSummary {
                kind,
                seq,
                timestamp_us,
                focus_kind: if is_block { "stop" } else { "allow" },
                process_spawned: !is_block,
                decision: if is_block {
                    "STOP"
                } else if is_warn {
                    "WARN"
                } else {
                    "ALLOW"
                },
                runtime_name: RuntimeKind::from_u8(p.runtime_id).display_name(),
                tool_label: String::from_utf8_lossy(&p.tool_label[..tlen]).into_owned(),
                rule_id: String::from_utf8_lossy(&p.rule_id[..rlen]).into_owned(),
                owasp_asi: String::from_utf8_lossy(&p.owasp_asi[..alen]).into_owned(),
                target_preview: String::from_utf8_lossy(&flat[..tplen]).into_owned(),
                receipt_digest_hex,
                exit_code: None,
                passport_status_code: None,
                branch_id: None,
                parent_branch_id: None,
                itc_hex: None,
                intent_uid: Some(intent_uid),
                gate_uid: Some(gate_uid),
            })
        }
        EventKind::OperatorPostToolUse => {
            let p = frame.as_post_tool_use()?;
            let tlen = usize::from(p.tool_label_len).min(p.tool_label.len());
            let slen = usize::from(p.slice_len).min(p.stdout_diff_slice.len());
            Some(DecodedFrameSummary {
                kind,
                seq,
                timestamp_us,
                focus_kind: "allow",
                process_spawned: true,
                decision: "ALLOW",
                runtime_name: RuntimeKind::from_u8(p.runtime_id).display_name(),
                tool_label: String::from_utf8_lossy(&p.tool_label[..tlen]).into_owned(),
                rule_id: String::new(),
                owasp_asi: String::new(),
                target_preview: String::from_utf8_lossy(&p.stdout_diff_slice[..slen]).into_owned(),
                receipt_digest_hex: String::new(),
                exit_code: Some(p.exit_code),
                passport_status_code: None,
                branch_id: None,
                parent_branch_id: None,
                itc_hex: None,
                intent_uid: None,
                gate_uid: None,
            })
        }
        EventKind::PassportLifecycle => {
            let p = frame.as_passport_lifecycle()?;
            let is_quarantine = p.lifecycle_kind == PassportEventKind::Quarantine as u8;
            let is_join = p.lifecycle_kind == PassportEventKind::Join as u8;
            let decision = if is_quarantine {
                "STOP"
            } else if is_join {
                "JOINED"
            } else {
                "FORKED"
            };
            let itc_hex = encode_hex_32(&p.itc_pair_bytes);
            Some(DecodedFrameSummary {
                kind,
                seq,
                timestamp_us,
                focus_kind: if is_quarantine { "stop" } else { "allow" },
                process_spawned: !is_quarantine,
                decision,
                runtime_name: "Passport",
                tool_label: format!("branch {:016x}", p.branch_id),
                rule_id: String::new(),
                owasp_asi: String::new(),
                target_preview: format!(
                    "parent {:016x} status {} itc {}",
                    p.parent_branch_id,
                    p.status_code,
                    &itc_hex[..16]
                ),
                receipt_digest_hex: String::new(),
                exit_code: None,
                passport_status_code: Some(p.status_code),
                branch_id: Some(p.branch_id),
                parent_branch_id: Some(p.parent_branch_id),
                itc_hex: Some(itc_hex),
                intent_uid: None,
                gate_uid: None,
            })
        }
        EventKind::StrataCommit => {
            let p = frame.as_strata_commit()?;
            Some(DecodedFrameSummary {
                kind,
                seq,
                timestamp_us,
                focus_kind: "memory",
                process_spawned: true,
                decision: "SEALED",
                runtime_name: "Strata",
                tool_label: "StrataCommit".to_string(),
                rule_id: String::new(),
                owasp_asi: String::new(),
                target_preview: encode_hex_32(&p.merkle_tip),
                receipt_digest_hex: encode_hex_32(&p.receipt_id),
                exit_code: None,
                passport_status_code: None,
                branch_id: None,
                parent_branch_id: None,
                itc_hex: None,
                intent_uid: None,
                gate_uid: None,
            })
        }
        EventKind::EventsDropped => {
            let p = frame.as_events_dropped()?;
            Some(DecodedFrameSummary {
                kind,
                seq,
                timestamp_us,
                focus_kind: "memory",
                process_spawned: true,
                decision: "DROPPED",
                runtime_name: "Telemetry",
                tool_label: format!("missed {}", p.missed_count),
                rule_id: String::new(),
                owasp_asi: String::new(),
                target_preview: String::new(),
                receipt_digest_hex: String::new(),
                exit_code: None,
                passport_status_code: None,
                branch_id: None,
                parent_branch_id: None,
                itc_hex: None,
                intent_uid: None,
                gate_uid: None,
            })
        }
        EventKind::Heartbeat | EventKind::Unknown => Some(DecodedFrameSummary {
            kind,
            seq,
            timestamp_us,
            focus_kind: "allow",
            process_spawned: true,
            decision: "HEARTBEAT",
            runtime_name: "Telemetry",
            tool_label: "Heartbeat".to_string(),
            rule_id: String::new(),
            owasp_asi: String::new(),
            target_preview: String::new(),
            receipt_digest_hex: String::new(),
            exit_code: None,
            passport_status_code: None,
            branch_id: None,
            parent_branch_id: None,
            itc_hex: None,
            intent_uid: None,
            gate_uid: None,
        }),
    }
}

#[derive(Clone, Copy, Default)]
struct SessionHydrationSlot {
    session_hash: u64,
    uids: [u64; 4],
    count: usize,
    active: bool,
}

pub struct LiveBridge {
    frame_ring: Box<[TelemetryFrame]>,
    ring_head: usize,
    ring_count: usize,

    nodes: Box<[GpuStrataNode]>,
    node_transient: Box<[bool]>,
    node_base_stability: Box<[f32]>,
    node_base_sealed: Box<[bool]>,
    node_count: usize,

    edges: Box<[GpuCausalEdge]>,
    edge_transient: Box<[bool]>,
    edge_count: usize,

    session_hydrated_uids: [SessionHydrationSlot; SESSION_HYDRATION_CAP],
    session_hydration_head: usize,
    unclaimed_hydrated_uids: ([u64; 4], usize),

    intercept_pool: [u64; INTERCEPT_POOL_CAP],
    intercept_pool_head: usize,
    intercept_pool_len: usize,

    hovered_node: Option<u32>,
    selected_node: Option<u32>,
    causal_focus_active: bool,

    audio_ring: [AudioTrigger; AUDIO_RING_CAP],
    audio_head: usize,
    audio_tail: usize,

    uniforms: ObservatoryUniforms,
    time_sec: f32,
    orbit_yaw: f32,
    target_orbit_yaw: f32,
    orbit_yaw_vel: f32,
    orbit_pitch: f32,
    target_orbit_pitch: f32,
    orbit_pitch_vel: f32,
    orbit_distance: f32,
    target_orbit_distance: f32,
    orbit_distance_vel: f32,
    top_down_plan: bool,

    camera_target: [f32; 3],
    focus_target: [f32; 3],
    camera_target_vel: [f32; 3],

    viewport_w: u32,
    viewport_h: u32,

    active_sector: u32,
    sector_weights: [f32; 4],
    energy_flux: [f32; 4],
    focus_impulse_pos: [f32; 4],

    pass_count: u32,
    block_count: u32,
    passport_count: u32,
    commit_count: u32,
    events_dropped: u64,
}

impl Default for LiveBridge {
    fn default() -> Self {
        Self::new()
    }
}

impl LiveBridge {
    #[must_use]
    pub fn new() -> Self {
        let mut bridge = Self {
            frame_ring: vec![TelemetryFrame::zeroed(); RING_FRAMES].into_boxed_slice(),
            ring_head: 0,
            ring_count: 0,
            nodes: vec![GpuStrataNode::zeroed(); MAX_NODES].into_boxed_slice(),
            node_transient: vec![false; MAX_NODES].into_boxed_slice(),
            node_base_stability: vec![0.0; MAX_NODES].into_boxed_slice(),
            node_base_sealed: vec![false; MAX_NODES].into_boxed_slice(),
            node_count: 0,
            edges: vec![GpuCausalEdge::zeroed(); MAX_EDGES].into_boxed_slice(),
            edge_transient: vec![false; MAX_EDGES].into_boxed_slice(),
            edge_count: 0,
            session_hydrated_uids: [SessionHydrationSlot::default(); SESSION_HYDRATION_CAP],
            session_hydration_head: 0,
            unclaimed_hydrated_uids: ([0; 4], 0),
            intercept_pool: [0; INTERCEPT_POOL_CAP],
            intercept_pool_head: 0,
            intercept_pool_len: 0,
            hovered_node: None,
            selected_node: None,
            causal_focus_active: false,
            audio_ring: [AudioTrigger::default(); AUDIO_RING_CAP],
            audio_head: 0,
            audio_tail: 0,
            uniforms: ObservatoryUniforms::zeroed(),
            time_sec: 0.0,
            orbit_yaw: DEFAULT_ORBIT_YAW,
            target_orbit_yaw: DEFAULT_ORBIT_YAW,
            orbit_yaw_vel: 0.0,
            orbit_pitch: DEFAULT_ORBIT_PITCH,
            target_orbit_pitch: DEFAULT_ORBIT_PITCH,
            orbit_pitch_vel: 0.0,
            orbit_distance: DEFAULT_ORBIT_DISTANCE,
            target_orbit_distance: DEFAULT_ORBIT_DISTANCE,
            orbit_distance_vel: 0.0,
            top_down_plan: false,
            camera_target: [0.0, 0.0, 0.0],
            focus_target: [0.0, 0.0, 0.0],
            camera_target_vel: [0.0, 0.0, 0.0],
            viewport_w: 1440,
            viewport_h: 900,
            active_sector: 0,
            sector_weights: target_sector_weights(0),
            energy_flux: [0.0, 0.0, 0.0, 0.0],
            focus_impulse_pos: [0.0, 0.0, 0.0, 0.0],
            pass_count: 0,
            block_count: 0,
            passport_count: 0,
            commit_count: 0,
            events_dropped: 0,
        };
        bridge.sync_uniforms_and_matrices(0.016);
        bridge
    }

    /// Remove all nodes, causal edges, hover/selection reticles, and focus masks.
    pub fn clear_strata_graph(&mut self) {
        for i in 0..self.node_count {
            self.nodes[i] = GpuStrataNode::zeroed();
            self.node_transient[i] = false;
            self.node_base_stability[i] = 0.0;
            self.node_base_sealed[i] = false;
        }
        for i in 0..self.edge_count {
            self.edges[i] = GpuCausalEdge::zeroed();
            self.edge_transient[i] = false;
        }
        self.node_count = 0;
        self.edge_count = 0;
        self.hovered_node = None;
        self.selected_node = None;
        self.causal_focus_active = false;
        self.session_hydrated_uids = [SessionHydrationSlot::default(); SESSION_HYDRATION_CAP];
        self.session_hydration_head = 0;
        self.unclaimed_hydrated_uids = ([0; 4], 0);
        self.intercept_pool = [0; INTERCEPT_POOL_CAP];
        self.intercept_pool_head = 0;
        self.intercept_pool_len = 0;
        self.focus_target = [0.0, 0.0, 0.0];
        self.sync_uniforms_and_matrices(0.016);
    }

    /// Find an existing node index by exact 64-bit `(uid_lo, uid_hi)` match.
    #[inline]
    #[must_use]
    pub fn find_node_by_uid(&self, uid_lo: u32, uid_hi: u32) -> Option<usize> {
        self.nodes[..self.node_count]
            .iter()
            .position(|n| n.ids_flags[0] == uid_lo && n.ids_flags[1] == uid_hi)
    }

    /// Upsert a real `Strata` memory, directive, gate monolith, or agent intent slab.
    /// Returns the `0..node_count` index, or `-1` if capacity cannot accommodate it.
    #[allow(
        clippy::too_many_arguments,
        reason = "matches flat #[wasm_bindgen] FFI signature without struct boxing"
    )]
    pub fn upsert_strata_node(
        &mut self,
        uid_lo: u32,
        uid_hi: u32,
        stability: f32,
        retention: f32,
        node_kind: u32,
        sealed: u32,
        is_live_birth: bool,
    ) -> i32 {
        self.upsert_node_internal(
            uid_lo,
            uid_hi,
            stability,
            retention,
            node_kind,
            sealed != 0,
            is_live_birth,
            false,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "internal zero-allocation node upsert helper"
    )]
    fn upsert_node_internal(
        &mut self,
        uid_lo: u32,
        uid_hi: u32,
        stability: f32,
        retention: f32,
        node_kind: u32,
        is_sealed: bool,
        is_live_birth: bool,
        is_transient_live: bool,
    ) -> i32 {
        let stab = stability.max(0.05);
        let ret = retention.clamp(0.0, 1.0);
        let kind = node_kind.min(3);

        if let Some(existing_idx) = self.find_node_by_uid(uid_lo, uid_hi) {
            let node = &mut self.nodes[existing_idx];
            let prev_focus = node.is_causal_focus();
            let prev_supp = node.is_suppressed();
            let prev_raw_col = node.raw_column();

            node.pos_stability[3] = stab;
            node.target_retention[3] = ret;
            let keep_live = is_live_birth || node.is_live_birth();
            node.ids_flags[2] = GpuStrataNode::pack_kind_flags(kind, is_sealed, keep_live);
            node.set_causal_focus(prev_focus);
            node.set_suppressed(prev_supp);
            if prev_raw_col <= 3 {
                node.set_column(prev_raw_col);
            }
            if !is_transient_live {
                self.node_transient[existing_idx] = false;
                self.node_base_stability[existing_idx] = stab;
                self.node_base_sealed[existing_idx] = is_sealed;
                if kind == NODE_KIND_INTERCEPT {
                    node.visual_state[2] = if ret < 0.5 { -1.0 } else { 1.0 };
                }
            }
            if is_live_birth {
                node.visual_state[0] = 1.0;
            }
            return existing_idx as i32;
        }

        let idx = if self.node_count < MAX_NODES {
            let i = self.node_count;
            self.node_count += 1;
            i
        } else if let Some(evict) = (0..self.node_count).find(|&i| {
            self.node_transient[i]
                && self.nodes[i].node_kind() == NODE_KIND_INTERCEPT
                && !self.nodes[i].is_sealed()
        }) {
            self.remove_incident_edges(evict as u32);
            evict
        } else {
            return -1;
        };

        let (seed_pos, _col_x, phase) = deterministic_node_seed(uid_lo, uid_hi, stab, ret, kind);
        let start_pos = if is_live_birth {
            LIVE_BIRTH_SENTINEL
        } else {
            seed_pos
        };

        self.nodes[idx] = GpuStrataNode {
            pos_stability: [start_pos[0], start_pos[1], start_pos[2], stab],
            target_retention: [seed_pos[0], seed_pos[1], seed_pos[2], ret],
            ids_flags: [
                uid_lo,
                uid_hi,
                GpuStrataNode::pack_kind_flags(kind, is_sealed, is_live_birth),
                0,
            ],
            visual_state: [
                if is_live_birth { 1.0 } else { 0.0 },
                0.0,
                if kind == NODE_KIND_INTERCEPT {
                    if ret < 0.5 { -1.0 } else { 1.0 }
                } else {
                    0.0
                },
                phase,
            ],
        };
        self.node_transient[idx] = is_transient_live;
        self.node_base_stability[idx] = stab;
        self.node_base_sealed[idx] = is_sealed;
        self.uniforms.counts[0] = self.node_count as u32;
        idx as i32
    }

    /// Assign explicit causal bus column (`0..=3`, or `>= 4` for `NODE_COL_AUTO`),
    /// `group_hash` (`fileAnchor` / `RuntimeKind` swimlane), and `suppressed` state on node `idx`.
    pub fn set_node_column_and_group(
        &mut self,
        idx: u32,
        column: u32,
        group_hash: u32,
        suppressed: bool,
    ) {
        let i = idx as usize;
        if i >= self.node_count {
            return;
        }
        let col = if column <= 3 { column } else { NODE_COL_AUTO };
        let node = &mut self.nodes[i];
        node.set_column(col);
        node.set_group_hash(group_hash);
        node.set_suppressed(suppressed);

        let y = slab_elevation_y(node.target_retention[3], suppressed);
        node.target_retention[1] = y;
        if !node.is_live_birth() {
            node.pos_stability[1] = y;
        }
        if matches!(node.resolved_column(), 0 | 3) {
            self.node_transient[i] = false;
        }
    }

    /// Activate or clear the 1-click `WHY` causal focus cone from flat `[uid_lo, uid_hi, ...]` pairs.
    /// Passing an empty slice clears `FOCUS_MASK_ACTIVE` and restores 100% brightness across all slabs.
    pub fn set_causal_focus_uids(&mut self, flat_uid_pairs: &[u32]) {
        for node in &mut self.nodes[..self.node_count] {
            node.set_causal_focus(false);
        }
        let pairs = flat_uid_pairs.as_chunks::<2>().0;
        if pairs.is_empty() {
            self.causal_focus_active = false;
            self.sync_counts_and_flux();
            return;
        }

        for &[lo, hi] in pairs {
            for node in &mut self.nodes[..self.node_count] {
                if node.ids_flags[0] == lo && node.ids_flags[1] == hi {
                    node.set_causal_focus(true);
                }
            }
        }
        self.causal_focus_active = true;
        self.sync_counts_and_flux();
    }

    /// Mark or unmark a node identified by `(uid_lo, uid_hi)` as suppressed/superseded
    /// (`NODE_FLAG_SUPPRESSED`, recessed terrace `y = -0.22`).
    pub fn mark_node_suppressed(&mut self, uid_lo: u32, uid_hi: u32, suppressed: bool) {
        for node in &mut self.nodes[..self.node_count] {
            if node.ids_flags[0] == uid_lo && node.ids_flags[1] == uid_hi {
                node.set_suppressed(suppressed);
                let y = slab_elevation_y(node.target_retention[3], suppressed);
                node.target_retention[1] = y;
            }
        }
    }

    /// Reset transient live telemetry state (`col 1/2` intents & gate monoliths, live edges,
    /// counters, and pulses) while keeping bootstrapped `Strata` `col 0/3` slabs and edges
    /// intact so timeline scrubbing is 100% deterministic.
    pub fn reset_replay_state(&mut self) {
        let mut remap = [u32::MAX; MAX_NODES];
        let mut kept_nodes = 0_usize;

        for old_i in 0..self.node_count {
            let col = self.nodes[old_i].resolved_column();
            let keep = !self.node_transient[old_i] && matches!(col, 0 | 3);
            if keep {
                let mut node = self.nodes[old_i];
                let base_stab = self.node_base_stability[old_i];
                let base_seal = self.node_base_sealed[old_i];
                node.pos_stability[3] = base_stab;
                node.set_sealed(base_seal);
                node.visual_state[0] = 0.0;
                node.visual_state[1] = 0.0;
                node.clear_live_birth_flag();
                self.nodes[kept_nodes] = node;
                self.node_transient[kept_nodes] = false;
                self.node_base_stability[kept_nodes] = base_stab;
                self.node_base_sealed[kept_nodes] = base_seal;
                remap[old_i] = kept_nodes as u32;
                kept_nodes += 1;
            }
        }
        for i in kept_nodes..self.node_count {
            self.nodes[i] = GpuStrataNode::zeroed();
            self.node_transient[i] = false;
            self.node_base_stability[i] = 0.0;
            self.node_base_sealed[i] = false;
        }
        self.node_count = kept_nodes;

        let mut kept_edges = 0_usize;
        for old_e in 0..self.edge_count {
            if self.edge_transient[old_e] {
                continue;
            }
            let e = self.edges[old_e];
            let s_old = e.src_idx as usize;
            let d_old = e.dst_idx as usize;
            if s_old >= MAX_NODES || d_old >= MAX_NODES {
                continue;
            }
            let ns = remap[s_old];
            let nd = remap[d_old];
            if ns != u32::MAX && nd != u32::MAX && ns != nd {
                let mut clean_edge = e;
                clean_edge.src_idx = ns;
                clean_edge.dst_idx = nd;
                clean_edge.set_pulse(0.0);
                self.edges[kept_edges] = clean_edge;
                self.edge_transient[kept_edges] = false;
                kept_edges += 1;
            }
        }
        for i in kept_edges..self.edge_count {
            self.edges[i] = GpuCausalEdge::zeroed();
            self.edge_transient[i] = false;
        }
        self.edge_count = kept_edges;

        self.hovered_node = self
            .hovered_node
            .and_then(|h| remap.get(h as usize).copied())
            .filter(|&m| m != u32::MAX);
        self.selected_node = self
            .selected_node
            .and_then(|s| remap.get(s as usize).copied())
            .filter(|&m| m != u32::MAX);

        self.ring_head = 0;
        self.ring_count = 0;
        self.audio_head = 0;
        self.audio_tail = 0;
        self.session_hydrated_uids = [SessionHydrationSlot::default(); SESSION_HYDRATION_CAP];
        self.session_hydration_head = 0;
        self.unclaimed_hydrated_uids = ([0; 4], 0);
        self.intercept_pool = [0; INTERCEPT_POOL_CAP];
        self.intercept_pool_head = 0;
        self.intercept_pool_len = 0;

        self.energy_flux = [0.0, 0.0, 0.0, 0.0];
        self.focus_impulse_pos = [0.0, 0.0, 0.0, 0.0];
        self.pass_count = 0;
        self.block_count = 0;
        self.passport_count = 0;
        self.commit_count = 0;
        self.events_dropped = 0;

        if self.node_count > 0 {
            solve_strata_causal_layout(
                &mut self.nodes[..self.node_count],
                &self.edges[..self.edge_count],
                32,
            );
        }
        self.sync_uniforms_and_matrices(0.016);
    }

    /// Toggle between `1.48` rad top-down 2D CAD schematic plan (`true`) and
    /// `0.62` rad 2.5D oblique execution bus perspective (`false`).
    pub fn set_top_down_plan(&mut self, plan_2d: bool) {
        self.top_down_plan = plan_2d;
        if plan_2d {
            self.target_orbit_pitch = TOP_DOWN_PLAN_PITCH;
            self.target_orbit_yaw = 0.0;
            self.target_orbit_distance = DEFAULT_ORBIT_DISTANCE * 0.94;
        } else {
            self.target_orbit_pitch = DEFAULT_ORBIT_PITCH;
            self.target_orbit_distance = DEFAULT_ORBIT_DISTANCE;
        }
    }

    #[must_use]
    pub const fn is_top_down_plan(&self) -> bool {
        self.top_down_plan
    }

    #[must_use]
    pub const fn orbit_pitch(&self) -> f32 {
        self.orbit_pitch
    }

    fn remove_incident_edges(&mut self, dead_idx: u32) {
        let mut dst_w = 0_usize;
        for i in 0..self.edge_count {
            let e = self.edges[i];
            if e.src_idx != dead_idx && e.dst_idx != dead_idx {
                self.edges[dst_w] = e;
                self.edge_transient[dst_w] = self.edge_transient[i];
                dst_w += 1;
            }
        }
        for i in dst_w..self.edge_count {
            self.edges[i] = GpuCausalEdge::zeroed();
            self.edge_transient[i] = false;
        }
        self.edge_count = dst_w;
        self.uniforms.counts[1] = self.edge_count as u32;
    }

    /// Replace the bootstrapped causal edge table from flat `[src_idx, dst_idx, edge_kind, raw_weight, ...]` quads.
    pub fn set_strata_edges(&mut self, flat_quads: &[u32]) {
        let prev_count = self.edge_count;
        let mut prev_pulses = [(0_u32, 0_u32, 0.0_f32); 64];
        let mut saved_p = 0_usize;
        for e in &self.edges[..prev_count] {
            let p = e.pulse();
            if p > 0.02 && saved_p < prev_pulses.len() {
                prev_pulses[saved_p] = (e.src_idx, e.dst_idx, p);
                saved_p += 1;
            }
        }

        let mut out_idx = 0_usize;
        let n_nodes = self.node_count as u32;
        for quad in flat_quads.as_chunks::<4>().0 {
            if out_idx >= MAX_EDGES {
                break;
            }
            let src = quad[0];
            let dst = quad[1];
            let kind = quad[2].min(3);
            let raw_w = quad[3];
            if src >= n_nodes || dst >= n_nodes || src == dst {
                continue;
            }
            let weight = decode_raw_edge_weight(raw_w);
            let mut pulse = 0.0_f32;
            for &(ps, pd, pp) in &prev_pulses[..saved_p] {
                if ps == src && pd == dst {
                    pulse = pp;
                    break;
                }
            }
            self.edges[out_idx] = GpuCausalEdge::new(src, dst, kind, weight, pulse);
            self.edge_transient[out_idx] = false;
            out_idx += 1;
        }
        for i in out_idx..prev_count.max(out_idx) {
            self.edges[i] = GpuCausalEdge::zeroed();
            self.edge_transient[i] = false;
        }
        self.edge_count = out_idx;
        self.uniforms.counts[1] = self.edge_count as u32;
    }

    /// Upsert a single live causal edge (`OperatorPreToolUse` / `PassportLifecycle` / `StrataCommit`).
    fn upsert_live_edge(
        &mut self,
        src_idx: u32,
        dst_idx: u32,
        edge_kind: u32,
        weight: f32,
        pulse: f32,
    ) {
        let n_nodes = self.node_count as u32;
        if src_idx >= n_nodes || dst_idx >= n_nodes || src_idx == dst_idx {
            return;
        }
        let kind = edge_kind.min(3);
        for edge in &mut self.edges[..self.edge_count] {
            if edge.src_idx == src_idx && edge.dst_idx == dst_idx {
                edge.edge_kind = kind;
                let w = weight.max(edge.weight());
                let p = pulse.max(edge.pulse());
                edge.weight_and_pulse = GpuCausalEdge::pack_weight_pulse(w, p);
                return;
            }
        }
        if self.edge_count < MAX_EDGES {
            let idx = self.edge_count;
            self.edges[idx] = GpuCausalEdge::new(src_idx, dst_idx, kind, weight, pulse);
            self.edge_transient[idx] = true;
            self.edge_count += 1;
            self.uniforms.counts[1] = self.edge_count as u32;
        }
    }

    fn pulse_incident_edges(&mut self, node_idx: u32, energy: f32) {
        for edge in &mut self.edges[..self.edge_count] {
            if edge.src_idx == node_idx || edge.dst_idx == node_idx {
                let next_p = edge.pulse().max(energy).clamp(0.0, 1.0);
                edge.set_pulse(next_p);
            }
        }
    }

    /// Run deterministic 4-Column Sugiyama + Barycenter Causal Bus layout solver.
    pub fn solve_strata_layout(&mut self, iterations: u32) {
        if self.node_count == 0 {
            return;
        }
        solve_strata_causal_layout(
            &mut self.nodes[..self.node_count],
            &self.edges[..self.edge_count],
            iterations,
        );
    }

    pub fn set_hovered_node(&mut self, idx: i32) {
        self.hovered_node = if idx >= 0 && (idx as usize) < self.node_count {
            Some(idx as u32)
        } else {
            None
        };
        self.uniforms.counts[2] = self.hovered_node.map_or(0, |i| i + 1);
    }

    pub fn set_selected_node(&mut self, idx: i32) {
        self.selected_node = if idx >= 0 && (idx as usize) < self.node_count {
            Some(idx as u32)
        } else {
            None
        };
        self.uniforms.counts[3] = self.selected_node.map_or(0, |i| i + 1);
    }

    #[must_use]
    pub fn hovered_node(&self) -> i32 {
        self.hovered_node.map_or(-1, |i| i as i32)
    }

    #[must_use]
    pub fn selected_node(&self) -> i32 {
        self.selected_node.map_or(-1, |i| i as i32)
    }

    /// Smoothly glide & zoom the 3D camera into node `idx` at a close-up oblique hero angle
    /// (or smoothly zoom back out to the 4-column macro bus if `idx < 0`).
    pub fn focus_on_node(&mut self, idx: i32) {
        if idx >= 0 && (idx as usize) < self.node_count {
            let p = self.nodes[idx as usize].target_retention;
            let cur = self.nodes[idx as usize].pos_stability;
            let tx = if p[0].abs() > 0.01 { p[0] } else { cur[0] };
            let ty = if p[1].abs() > 0.01 { p[1] } else { cur[1] };
            let tz = if p[2].abs() > 0.01 { p[2] } else { cur[2] };
            self.focus_target = [tx * 0.82, ty + 0.06, tz];
            self.target_orbit_distance = if self.top_down_plan { 4.2 } else { 2.55 };
            if !self.top_down_plan {
                self.target_orbit_pitch = 0.39;
                self.target_orbit_yaw = if tx < -0.2 { 0.26 } else { -0.26 };
            }
        } else {
            self.focus_target = [0.0, 0.0, 0.0];
            self.target_orbit_distance = DEFAULT_ORBIT_DISTANCE;
            self.target_orbit_yaw = DEFAULT_ORBIT_YAW;
            self.target_orbit_pitch = if self.top_down_plan {
                TOP_DOWN_PLAN_PITCH
            } else {
                DEFAULT_ORBIT_PITCH
            };
        }
    }

    /// Incrementally orbit camera yaw/pitch around the active focus target.
    pub fn orbit_camera(&mut self, delta_yaw: f32, delta_pitch: f32) {
        self.target_orbit_yaw += delta_yaw;
        self.target_orbit_pitch = (self.target_orbit_pitch + delta_pitch).clamp(0.14, 1.52);
    }

    /// Incrementally zoom camera distance toward or away from the active focus target.
    pub fn zoom_camera(&mut self, delta_distance: f32) {
        self.target_orbit_distance =
            (self.target_orbit_distance + delta_distance).clamp(1.45, 16.0);
    }

    #[inline]
    #[must_use]
    pub fn node_uid_lo(&self, idx: u32) -> u32 {
        let i = idx as usize;
        if i < self.node_count {
            self.nodes[i].ids_flags[0]
        } else {
            0
        }
    }

    #[inline]
    #[must_use]
    pub fn node_uid_hi(&self, idx: u32) -> u32 {
        let i = idx as usize;
        if i < self.node_count {
            self.nodes[i].ids_flags[1]
        } else {
            0
        }
    }

    /// Project a 3D slab center into WebGPU NDC `[ndc_x, ndc_y, depth, visible]`
    /// for 60fps SVG leader-line tethering.
    #[must_use]
    pub fn project_node_to_ndc(&self, idx: u32) -> [f32; 4] {
        let i = idx as usize;
        if i >= self.node_count {
            return [0.0, 0.0, 1.0, 0.0];
        }
        let p = self.nodes[i].pos_stability;
        let clip = mul_mat4_vec4(self.uniforms.view_proj, [p[0], p[1], p[2], 1.0]);
        if clip[3] <= 1e-4 {
            return [0.0, 0.0, 1.0, 0.0];
        }
        let inv_w = 1.0 / clip[3];
        let ndc_x = clip[0] * inv_w;
        let ndc_y = clip[1] * inv_w;
        let depth = clip[2] * inv_w;
        let visible = if (-1.15..=1.15).contains(&ndc_x)
            && (-1.15..=1.15).contains(&ndc_y)
            && (0.0..=1.0).contains(&depth)
        {
            1.0
        } else {
            0.0
        };
        [ndc_x, ndc_y, depth, visible]
    }

    /// `< 15 µs` allocation-free 3D ray-AABB intersection matching the exact extruded
    /// `0.72 x 0.12 x 0.34` CAD logic slab bounds at `(ndc_x, ndc_y)`.
    /// Returns `0..node_count` on hit, or `-1` when no slab is intersected.
    #[must_use]
    pub fn pick_node_at_ndc(&self, ndc_x: f32, ndc_y: f32) -> i32 {
        if self.node_count == 0 {
            return -1;
        }

        let near_h = mul_mat4_vec4(self.uniforms.inv_view_proj, [ndc_x, ndc_y, 0.0, 1.0]);
        let far_h = mul_mat4_vec4(self.uniforms.inv_view_proj, [ndc_x, ndc_y, 1.0, 1.0]);
        let nw = if near_h[3].abs() > 1e-6 {
            1.0 / near_h[3]
        } else {
            1.0
        };
        let fw = if far_h[3].abs() > 1e-6 {
            1.0 / far_h[3]
        } else {
            1.0
        };

        let ro = [near_h[0] * nw, near_h[1] * nw, near_h[2] * nw];
        let far_w = [far_h[0] * fw, far_h[1] * fw, far_h[2] * fw];
        let rd = normalize3([far_w[0] - ro[0], far_w[1] - ro[1], far_w[2] - ro[2]]);

        let mut best_idx: i32 = -1;
        let mut best_t = f32::MAX;

        for (i, node) in self.nodes[..self.node_count].iter().enumerate() {
            let center = [
                node.pos_stability[0],
                node.pos_stability[1],
                node.pos_stability[2],
            ];
            let mut half_extents = slab_pick_half_extents(node.node_kind());
            if node.node_kind() == NODE_KIND_INTERCEPT && node.visual_state[2] < -0.1 {
                half_extents[1] = 0.29;
            }

            if let Some(t_hit) = ray_intersect_slab_aabb(ro, rd, center, half_extents)
                && t_hit < best_t
            {
                best_t = t_hit;
                best_idx = i as i32;
            }
        }

        best_idx
    }

    pub fn set_active_sector(&mut self, sector_id: u32) {
        self.active_sector = sector_id.min(7);
        self.sync_counts_and_flux();
    }

    #[must_use]
    pub fn active_sector(&self) -> u32 {
        self.active_sector
    }

    /// Ingest a 256-byte binary `TelemetryFrame` with zero heap allocations.
    pub fn ingest_bytes(&mut self, bytes: &[u8]) -> bool {
        if bytes.len() != TELEMETRY_FRAME_BYTES {
            return false;
        }
        let Some(frame) = TelemetryFrame::from_bytes(bytes) else {
            return false;
        };
        let frame = *frame;
        self.frame_ring[self.ring_head] = frame;
        self.ring_head = (self.ring_head + 1) % RING_FRAMES;
        if self.ring_count < RING_FRAMES {
            self.ring_count += 1;
        }
        self.apply_frame(&frame);
        true
    }

    fn push_audio(&mut self, trig: AudioTrigger) {
        self.audio_ring[self.audio_head] = trig;
        self.audio_head = (self.audio_head + 1) % AUDIO_RING_CAP;
        if self.audio_head == self.audio_tail {
            self.audio_tail = (self.audio_tail + 1) % AUDIO_RING_CAP;
        }
    }

    fn spatial_angles(&self, world_pos: [f32; 3]) -> (f32, f32) {
        let cam = self.uniforms.camera_pos;
        let dx = world_pos[0] - cam[0];
        let dy = world_pos[1] - cam[1];
        let dz = world_pos[2] - cam[2];
        let horiz = (dx * dx + dz * dz).sqrt().max(1e-4);
        let world_az = dx.atan2(-dz);
        let rel_az = (world_az - self.orbit_yaw + std::f32::consts::PI)
            .rem_euclid(std::f32::consts::TAU)
            - std::f32::consts::PI;
        let elev = dy.atan2(horiz).clamp(-1.4, 1.4);
        (rel_az, elev)
    }

    fn record_session_hydration(&mut self, session_hash: u64, uids: [u64; 4], count: usize) {
        if count == 0 {
            return;
        }
        if session_hash != 0 {
            for slot in &mut self.session_hydrated_uids {
                if slot.active && slot.session_hash == session_hash {
                    slot.uids = uids;
                    slot.count = count;
                    return;
                }
            }
            let h = self.session_hydration_head;
            self.session_hydrated_uids[h] = SessionHydrationSlot {
                session_hash,
                uids,
                count,
                active: true,
            };
            self.session_hydration_head = (h + 1) % SESSION_HYDRATION_CAP;
        } else {
            self.unclaimed_hydrated_uids = (uids, count);
        }
    }

    fn resolve_session_hydrated_uids(&mut self, session_hash: u64) -> ([u64; 4], usize) {
        if session_hash != 0 {
            for slot in &self.session_hydrated_uids {
                if slot.active && slot.session_hash == session_hash {
                    return (slot.uids, slot.count);
                }
            }
            let folded32 = session_hash & 0xFFFF_FFFF;
            if folded32 != 0 {
                for slot in &self.session_hydrated_uids {
                    if slot.active && slot.session_hash == folded32 {
                        return (slot.uids, slot.count);
                    }
                }
            }
        }

        // Claim pending hydration recorded immediately prior on this stream for this session
        if self.unclaimed_hydrated_uids.1 > 0 {
            let (uids, cnt) = self.unclaimed_hydrated_uids;
            self.unclaimed_hydrated_uids = ([0; 4], 0);
            if session_hash != 0 {
                self.record_session_hydration(session_hash, uids, cnt);
            }
            return (uids, cnt);
        }

        ([0; 4], 0)
    }

    fn upsert_gate_monolith_pooled(
        &mut self,
        gate_uid: u64,
        runtime_id: u8,
        verdict_state: f32,
    ) -> Option<usize> {
        let glo = (gate_uid & 0xFFFF_FFFF) as u32;
        let ghi = (gate_uid >> 32) as u32;

        if let Some(existing) = self.find_node_by_uid(glo, ghi) {
            let node = &mut self.nodes[existing];
            node.set_node_kind(NODE_KIND_INTERCEPT);
            node.set_column(2);
            node.set_group_hash(u32::from(runtime_id));
            node.visual_state[1] = 1.0;
            node.visual_state[2] = verdict_state;
            return Some(existing);
        }

        // Bounded 64-slot intercept pool recycling so high-throughput tool streams never overflow MAX_NODES
        if self.intercept_pool_len >= INTERCEPT_POOL_CAP {
            let oldest_uid = self.intercept_pool[self.intercept_pool_head];
            let olo = (oldest_uid & 0xFFFF_FFFF) as u32;
            let ohi = (oldest_uid >> 32) as u32;
            if let Some(recycle_idx) = self.find_node_by_uid(olo, ohi)
                && self.node_transient[recycle_idx]
            {
                self.remove_incident_edges(recycle_idx as u32);
                let (seed_pos, _cx, phase) =
                    deterministic_node_seed(glo, ghi, 1.5, 1.0, NODE_KIND_INTERCEPT);
                let mut node = GpuStrataNode {
                    pos_stability: [seed_pos[0], seed_pos[1], seed_pos[2], 1.5],
                    target_retention: [seed_pos[0], seed_pos[1], seed_pos[2], 1.0],
                    ids_flags: [
                        glo,
                        ghi,
                        GpuStrataNode::pack_kind_flags(NODE_KIND_INTERCEPT, false, false),
                        u32::from(runtime_id),
                    ],
                    visual_state: [0.55, 1.0, verdict_state, phase],
                };
                node.set_column(2);
                self.nodes[recycle_idx] = node;
                self.node_transient[recycle_idx] = true;
                self.intercept_pool[self.intercept_pool_head] = gate_uid;
                self.intercept_pool_head = (self.intercept_pool_head + 1) % INTERCEPT_POOL_CAP;
                return Some(recycle_idx);
            }
        }

        let created =
            self.upsert_node_internal(glo, ghi, 1.5, 1.0, NODE_KIND_INTERCEPT, false, false, true);
        if created < 0 {
            return None;
        }
        let u = created as usize;
        self.nodes[u].set_column(2);
        self.nodes[u].set_group_hash(u32::from(runtime_id));
        self.nodes[u].visual_state[0] = 0.55;
        self.nodes[u].visual_state[1] = 1.0;
        self.nodes[u].visual_state[2] = verdict_state;

        let write_pos = (self.intercept_pool_head + self.intercept_pool_len) % INTERCEPT_POOL_CAP;
        self.intercept_pool[write_pos] = gate_uid;
        if self.intercept_pool_len < INTERCEPT_POOL_CAP {
            self.intercept_pool_len += 1;
        } else {
            self.intercept_pool_head = (self.intercept_pool_head + 1) % INTERCEPT_POOL_CAP;
        }
        Some(u)
    }

    fn apply_frame(&mut self, frame: &TelemetryFrame) {
        match frame.kind() {
            EventKind::RsbHydration => {
                if let Some(p) = frame.as_rsb_hydration() {
                    let boost = ((p.retroactive_salience_boost as f32) / 65_536.0).clamp(0.15, 1.0);
                    self.energy_flux[0] = (self.energy_flux[0] + 0.65).min(1.0);
                    self.energy_flux[2] = 1.0;

                    let win_n = (p.winning_count as usize).min(4);
                    let mut focus_pos = [0.0_f32; 3];
                    let mut any_winner = false;
                    let mut recorded_uids = [0_u64; 4];
                    let mut recorded_n = 0_usize;
                    let mut created_any = false;

                    for i in 0..win_n {
                        let uid = p.winning_node_ids[i];
                        if uid == 0 {
                            continue;
                        }
                        recorded_uids[recorded_n] = uid;
                        recorded_n += 1;

                        let uid_lo = (uid & 0xFFFF_FFFF) as u32;
                        let uid_hi = (uid >> 32) as u32;
                        let delta_stab =
                            ((p.fsrs_stability_deltas[i] as f32) / 65_536.0).clamp(0.0, 24.0);

                        let idx = if let Some(existing) = self.find_node_by_uid(uid_lo, uid_hi) {
                            self.nodes[existing].pos_stability[3] =
                                (self.nodes[existing].pos_stability[3] + delta_stab * 0.25)
                                    .max(0.2);
                            self.nodes[existing].visual_state[1] = 1.0;
                            existing
                        } else {
                            let created = self.upsert_node_internal(
                                uid_lo,
                                uid_hi,
                                delta_stab.max(2.0),
                                0.90,
                                NODE_KIND_MEMORY,
                                false,
                                false,
                                true,
                            );
                            if created < 0 {
                                continue;
                            }
                            created_any = true;
                            let u = created as usize;
                            self.nodes[u].set_column(0);
                            self.nodes[u].visual_state[1] = 1.0;
                            u
                        };

                        self.pulse_incident_edges(idx as u32, 1.0);
                        if !any_winner {
                            let np = self.nodes[idx].pos_stability;
                            focus_pos = [np[0], np[1], np[2]];
                            any_winner = true;
                        }
                    }

                    // Record top hydrated UIDs per session_hash (or pending stream slot if _pad == 0)
                    if recorded_n > 0 {
                        let explicit_sess = u64::from(p._pad);
                        self.record_session_hydration(explicit_sess, recorded_uids, recorded_n);
                    }

                    if created_any {
                        self.solve_strata_layout(16);
                    }

                    if any_winner {
                        self.focus_impulse_pos = [focus_pos[0], focus_pos[1], focus_pos[2], 0.0];
                    }
                    let (az, el) = self.spatial_angles(focus_pos);
                    self.push_audio(AudioTrigger {
                        voice_kind: 2.0, // rsbHydration
                        azimuth_rad: az,
                        elevation_rad: el,
                        gain_or_stability: boost,
                    });
                }
            }
            EventKind::OperatorPreToolUse => {
                if let Some(p) = frame.as_pre_tool_use() {
                    let is_deny = p.verdict == GateVerdict::Block as u8;
                    let verdict_state = if is_deny { -1.0 } else { 1.0 };
                    let rt_group = u32::from(p.runtime_id);

                    if is_deny {
                        self.block_count = self.block_count.saturating_add(1);
                        self.energy_flux[1] = 1.0;
                        self.energy_flux[0] = self.energy_flux[0].max(0.75);
                    } else {
                        self.pass_count = self.pass_count.saturating_add(1);
                        self.energy_flux[0] = 1.0;
                    }

                    // 1. Upsert Agent Intent carrier slab in Column 1 keyed by (runtime_id, session_hash)
                    let mut intent_key = [0_u8; 17];
                    intent_key[..8].copy_from_slice(b"V_INTENT");
                    intent_key[8] = p.runtime_id;
                    intent_key[9..17].copy_from_slice(&p.session_hash.to_le_bytes());
                    let intent_uid = fnv1a_64(&intent_key);
                    let intent_created = self.upsert_node_internal(
                        (intent_uid & 0xFFFF_FFFF) as u32,
                        (intent_uid >> 32) as u32,
                        3.0,
                        0.95,
                        NODE_KIND_PASSPORT,
                        false,
                        false,
                        true,
                    );

                    // 2. Upsert distinct Gate Monolith in Column 2 keyed by fnv1a_64(header.seq, session_hash, target_resource_id, rule_id)
                    let rlen = usize::from(p.rule_id_len).min(p.rule_id.len());
                    let mut gate_key = [0_u8; 48];
                    gate_key[0..8].copy_from_slice(&frame.header.seq.to_le_bytes());
                    gate_key[8..16].copy_from_slice(&p.session_hash.to_le_bytes());
                    gate_key[16..24].copy_from_slice(&p.target_resource_id.to_le_bytes());
                    gate_key[24..24 + rlen].copy_from_slice(&p.rule_id[..rlen]);
                    let gate_uid = fnv1a_64(&gate_key[..24 + rlen]);

                    let maybe_gate_idx =
                        self.upsert_gate_monolith_pooled(gate_uid, p.runtime_id, verdict_state);

                    let maybe_intent_idx = (intent_created >= 0).then_some(intent_created as usize);
                    if let Some(i_idx) = maybe_intent_idx {
                        self.nodes[i_idx].set_column(1);
                        self.nodes[i_idx].set_group_hash(rt_group);
                        self.nodes[i_idx].visual_state[1] = 0.85;
                        self.nodes[i_idx].visual_state[2] = if is_deny { -0.2 } else { 0.5 };
                    }

                    if let Some(gate_idx) = maybe_gate_idx {
                        // 3. Link Agent Intent (Col 1) -> Gate Monolith (Col 2)
                        if let Some(i_idx) = maybe_intent_idx
                            && i_idx != gate_idx
                        {
                            let ek = if is_deny {
                                EDGE_KIND_CONTRADICTS_BLOCK
                            } else {
                                EDGE_KIND_CAUSAL
                            };
                            self.upsert_live_edge(i_idx as u32, gate_idx as u32, ek, 1.15, 1.0);
                        }

                        // 4a. Link real RsbHydration memory UIDs for this session_hash: Memory (Col 0) -> Agent Intent (Col 1)
                        if let Some(i_idx) = maybe_intent_idx {
                            let (hydrated_uids, hydrated_n) =
                                self.resolve_session_hydrated_uids(p.session_hash);
                            for &m_uid in hydrated_uids.iter().take(hydrated_n) {
                                if m_uid == 0 {
                                    continue;
                                }
                                let mlo = (m_uid & 0xFFFF_FFFF) as u32;
                                let mhi = (m_uid >> 32) as u32;
                                if let Some(m_idx) = self.find_node_by_uid(mlo, mhi)
                                    && m_idx != i_idx
                                {
                                    self.nodes[m_idx].visual_state[1] = 0.85;
                                    self.upsert_live_edge(
                                        m_idx as u32,
                                        i_idx as u32,
                                        EDGE_KIND_CAUSAL,
                                        1.05,
                                        0.95,
                                    );
                                }
                            }
                        }

                        // 4b. ONLY link Rule (Col 0) -> Gate Monolith (Col 2) if an actual node with fnv1a_64(rule_id) exists!
                        // NEVER attach to an arbitrary highest-stability directive!
                        if rlen > 0 {
                            let rule_hash = fnv1a_64(&p.rule_id[..rlen]);
                            let rlo = (rule_hash & 0xFFFF_FFFF) as u32;
                            let rhi = (rule_hash >> 32) as u32;
                            if let Some(rule_idx) = self.find_node_by_uid(rlo, rhi)
                                && rule_idx != gate_idx
                            {
                                self.nodes[rule_idx].visual_state[1] = 1.0;
                                let ek = if is_deny {
                                    EDGE_KIND_CONTRADICTS_BLOCK
                                } else {
                                    EDGE_KIND_CAUSAL
                                };
                                self.upsert_live_edge(
                                    rule_idx as u32,
                                    gate_idx as u32,
                                    ek,
                                    1.25,
                                    1.0,
                                );
                            }
                        }

                        // 5. If Allow and target_resource_id != 0, upsert/link Target Resource slab in Column 3
                        if !is_deny && p.target_resource_id != 0 {
                            let raw_tlo = (p.target_resource_id & 0xFFFF_FFFF) as u32;
                            let raw_thi = (p.target_resource_id >> 32) as u32;
                            let (tlo, thi) = if let Some(existing_t) =
                                self.find_node_by_uid(raw_tlo, raw_thi)
                            {
                                if self.nodes[existing_t].resolved_column() == 3 {
                                    (raw_tlo, raw_thi)
                                } else {
                                    let derived =
                                        splitmix64(p.target_resource_id ^ 0x5441_5247_4554_3033);
                                    ((derived & 0xFFFF_FFFF) as u32, (derived >> 32) as u32)
                                }
                            } else {
                                (raw_tlo, raw_thi)
                            };

                            let t_created = self.upsert_node_internal(
                                tlo,
                                thi,
                                2.2,
                                0.95,
                                NODE_KIND_MEMORY,
                                true,
                                false,
                                true,
                            );
                            if t_created >= 0 {
                                let t_idx = t_created as usize;
                                self.nodes[t_idx].set_column(3);
                                if self.nodes[t_idx].group_hash() == 0 {
                                    self.nodes[t_idx].set_group_hash(rt_group);
                                }
                                self.nodes[t_idx].visual_state[1] = 0.90;
                                if t_idx != gate_idx {
                                    self.upsert_live_edge(
                                        gate_idx as u32,
                                        t_idx as u32,
                                        EDGE_KIND_CAUSAL,
                                        1.10,
                                        1.0,
                                    );
                                }
                            }
                        }

                        // Solve 4-column swimlanes so live intents, gates, and outcomes align cleanly
                        self.solve_strata_layout(20);

                        if let Some(g_now) = self.find_node_by_uid(
                            (gate_uid & 0xFFFF_FFFF) as u32,
                            (gate_uid >> 32) as u32,
                        ) {
                            self.pulse_incident_edges(g_now as u32, 1.0);
                            let np = self.nodes[g_now].pos_stability;
                            let pos3 = [np[0], np[1], np[2]];
                            self.focus_impulse_pos =
                                [pos3[0], pos3[1], pos3[2], if is_deny { 2.0 } else { 1.0 }];
                            let (az, el) = self.spatial_angles(pos3);
                            self.push_audio(AudioTrigger {
                                // 1.0 = gateBlock, 3.0 = gatePass
                                voice_kind: if is_deny { 1.0 } else { 3.0 },
                                azimuth_rad: az,
                                elevation_rad: el,
                                gain_or_stability: if is_deny { 0.95 } else { 0.38 },
                            });
                        }
                    }
                }
            }
            EventKind::OperatorPostToolUse => {
                if let Some(p) = frame.as_post_tool_use() {
                    let count = usize::from(p.touched_count).min(4);
                    for &uid in p.touched_node_ids.iter().take(count) {
                        if uid == 0 {
                            continue;
                        }
                        let lo = (uid & 0xFFFF_FFFF) as u32;
                        let hi = (uid >> 32) as u32;
                        if let Some(idx) = self.find_node_by_uid(lo, hi) {
                            self.nodes[idx].visual_state[1] = 0.85;
                            self.pulse_incident_edges(idx as u32, 0.85);
                        }
                    }
                    // Pulse or materialize the Column 3 Target Resource / Outcome slab without ever
                    // marking non-zero exit codes (e.g. `rg` exit 1 on 0 matches) as a gate block.
                    if p.target_resource_id != 0 {
                        let raw_tlo = (p.target_resource_id & 0xFFFF_FFFF) as u32;
                        let raw_thi = (p.target_resource_id >> 32) as u32;
                        let (tlo, thi) =
                            if let Some(existing_t) = self.find_node_by_uid(raw_tlo, raw_thi) {
                                if self.nodes[existing_t].resolved_column() == 3 {
                                    (raw_tlo, raw_thi)
                                } else {
                                    let derived =
                                        splitmix64(p.target_resource_id ^ 0x5441_5247_4554_3033);
                                    ((derived & 0xFFFF_FFFF) as u32, (derived >> 32) as u32)
                                }
                            } else {
                                (raw_tlo, raw_thi)
                            };
                        let t_created = self.upsert_node_internal(
                            tlo,
                            thi,
                            2.2,
                            0.95,
                            NODE_KIND_MEMORY,
                            true,
                            false,
                            true,
                        );
                        if t_created >= 0 {
                            let t_idx = t_created as usize;
                            self.nodes[t_idx].set_column(3);
                            if self.nodes[t_idx].group_hash() == 0 {
                                self.nodes[t_idx].set_group_hash(u32::from(p.runtime_id));
                            }
                            self.nodes[t_idx].visual_state[1] = 0.90;
                            self.pulse_incident_edges(t_idx as u32, 0.90);
                            self.solve_strata_layout(12);
                        }
                    }
                }
            }
            EventKind::StrataCommit => {
                if let Some(p) = frame.as_strata_commit() {
                    self.commit_count = self.commit_count.saturating_add(1);
                    self.energy_flux[3] = 1.0;
                    self.energy_flux[0] = self.energy_flux[0].max(0.80);

                    let primary_uid = if p.parent_count > 0 && p.parent_edge_ids[0] != 0 {
                        p.parent_edge_ids[0]
                    } else {
                        u64::from_le_bytes([
                            p.merkle_tip[0],
                            p.merkle_tip[1],
                            p.merkle_tip[2],
                            p.merkle_tip[3],
                            p.merkle_tip[4],
                            p.merkle_tip[5],
                            p.merkle_tip[6],
                            p.merkle_tip[7],
                        ])
                    };

                    if primary_uid != 0 {
                        let lo = (primary_uid & 0xFFFF_FFFF) as u32;
                        let hi = (primary_uid >> 32) as u32;
                        let mut spawned_new = false;
                        let commit_idx = if let Some(idx) = self.find_node_by_uid(lo, hi) {
                            self.nodes[idx].set_sealed(true);
                            self.nodes[idx].visual_state[0] = 1.0;
                            self.nodes[idx].visual_state[1] = 1.0;
                            Some(idx)
                        } else {
                            let created = self.upsert_node_internal(
                                lo,
                                hi,
                                2.4,
                                1.0,
                                NODE_KIND_MEMORY,
                                true,
                                true,
                                true,
                            );
                            if created >= 0 {
                                spawned_new = true;
                                let u = created as usize;
                                self.nodes[u].set_column(3);
                                self.nodes[u].visual_state[1] = 1.0;
                                Some(u)
                            } else {
                                None
                            }
                        };

                        if let Some(c_idx) = commit_idx {
                            let p_count = (p.parent_count as usize).min(4);
                            for pid in p.parent_edge_ids.iter().take(p_count).skip(1) {
                                if *pid == 0 {
                                    continue;
                                }
                                let plo = (*pid & 0xFFFF_FFFF) as u32;
                                let phi = (*pid >> 32) as u32;
                                if let Some(p_idx) = self.find_node_by_uid(plo, phi) {
                                    self.upsert_live_edge(
                                        p_idx as u32,
                                        c_idx as u32,
                                        EDGE_KIND_CAUSAL,
                                        1.0,
                                        1.0,
                                    );
                                }
                            }
                            if spawned_new {
                                self.solve_strata_layout(16);
                            }
                            self.pulse_incident_edges(c_idx as u32, 1.0);
                            let np = self.nodes[c_idx].target_retention;
                            self.focus_impulse_pos = [np[0], np[1], np[2], 3.0];
                        }
                    }
                }
            }
            EventKind::PassportLifecycle => {
                if let Some(p) = frame.as_passport_lifecycle() {
                    let is_fork = p.lifecycle_kind == PassportEventKind::Fork as u8;
                    let is_join = p.lifecycle_kind == PassportEventKind::Join as u8;
                    let is_quarantine = p.lifecycle_kind == PassportEventKind::Quarantine as u8;

                    if is_fork {
                        self.passport_count = self.passport_count.saturating_add(1);
                    } else if is_join {
                        self.passport_count = self.passport_count.saturating_sub(1);
                    }

                    if p.branch_id != 0 {
                        let blo = (p.branch_id & 0xFFFF_FFFF) as u32;
                        let bhi = (p.branch_id >> 32) as u32;
                        let b_idx = self.upsert_node_internal(
                            blo,
                            bhi,
                            3.2,
                            0.95,
                            NODE_KIND_PASSPORT,
                            is_join,
                            is_fork,
                            true,
                        );
                        if b_idx >= 0 {
                            let bu = b_idx as usize;
                            self.nodes[bu].set_column(1);
                            self.nodes[bu].visual_state[1] = 1.0;
                            if is_quarantine {
                                self.nodes[bu].visual_state[2] = -1.0;
                                self.energy_flux[1] = self.energy_flux[1].max(0.85);
                            } else {
                                self.nodes[bu].visual_state[2] = 1.0;
                                self.energy_flux[0] = self.energy_flux[0].max(0.70);
                            }

                            if p.parent_branch_id != 0 && p.parent_branch_id != p.branch_id {
                                let plo = (p.parent_branch_id & 0xFFFF_FFFF) as u32;
                                let phi = (p.parent_branch_id >> 32) as u32;
                                let p_idx = self.find_node_by_uid(plo, phi).or_else(|| {
                                    let c = self.upsert_node_internal(
                                        plo,
                                        phi,
                                        5.0,
                                        0.96,
                                        NODE_KIND_PASSPORT,
                                        false,
                                        false,
                                        true,
                                    );
                                    (c >= 0).then(|| {
                                        let cu = c as usize;
                                        self.nodes[cu].set_column(1);
                                        cu
                                    })
                                });
                                if let Some(pu) = p_idx {
                                    self.upsert_live_edge(
                                        pu as u32,
                                        bu as u32,
                                        EDGE_KIND_PASSPORT_FORK,
                                        1.2,
                                        1.0,
                                    );
                                }
                            }

                            self.solve_strata_layout(16);
                            self.pulse_incident_edges(bu as u32, 1.0);
                            let np = self.nodes[bu].target_retention;
                            self.focus_impulse_pos = [np[0], np[1], np[2], 3.0];
                        }
                    }
                }
            }
            EventKind::EventsDropped => {
                if let Some(p) = frame.as_events_dropped() {
                    self.events_dropped = self.events_dropped.saturating_add(p.missed_count);
                }
            }
            _ => {}
        }
        self.sync_counts_and_flux();
    }

    pub fn set_camera_orbit(&mut self, yaw: f32, pitch: f32, distance: f32) {
        let clamped_pitch = pitch.clamp(-1.25, 1.53);
        let clamped_dist = distance.clamp(1.45, 22.0);
        self.orbit_yaw = yaw;
        self.target_orbit_yaw = yaw;
        self.orbit_yaw_vel = 0.0;
        self.orbit_pitch = clamped_pitch;
        self.target_orbit_pitch = clamped_pitch;
        self.orbit_pitch_vel = 0.0;
        self.orbit_distance = clamped_dist;
        self.target_orbit_distance = clamped_dist;
        self.orbit_distance_vel = 0.0;
        self.sync_uniforms_and_matrices(0.016);
    }

    pub fn reset_camera(&mut self) {
        self.top_down_plan = false;
        self.target_orbit_yaw = DEFAULT_ORBIT_YAW;
        self.target_orbit_pitch = DEFAULT_ORBIT_PITCH;
        self.target_orbit_distance = DEFAULT_ORBIT_DISTANCE;
        self.focus_target = [0.0, 0.0, 0.0];
    }

    pub fn step(&mut self, dt_sec: f32) {
        let dt = dt_sec.clamp(0.001, 0.1);
        self.time_sec += dt;

        // 1. Step real-time kinetic slab springs & incident PCB trace pulses
        if self.node_count > 0 {
            step_kinetic_nodes(
                &mut self.nodes[..self.node_count],
                &mut self.edges[..self.edge_count],
                dt,
            );
        }

        // 2. Critically-damped harmonic glide of `camera_target` and `orbit_pitch` (omega = 10.5)
        let omega = 10.5_f32;
        let exp_term = (-omega * dt).exp();
        for k in 0..3 {
            let diff = self.camera_target[k] - self.focus_target[k];
            let temp = (self.camera_target_vel[k] + omega * diff) * dt;
            self.camera_target_vel[k] = (self.camera_target_vel[k] - omega * temp) * exp_term;
            self.camera_target[k] = self.focus_target[k] + (diff + temp) * exp_term;
        }

        let cam_omega = 7.4_f32;
        let cam_exp = (-cam_omega * dt).exp();

        let p_diff = self.orbit_pitch - self.target_orbit_pitch;
        if p_diff.abs() > 1e-6 || self.orbit_pitch_vel.abs() > 1e-6 {
            let p_temp = (self.orbit_pitch_vel + cam_omega * p_diff) * dt;
            self.orbit_pitch_vel = (self.orbit_pitch_vel - cam_omega * p_temp) * cam_exp;
            self.orbit_pitch =
                (self.target_orbit_pitch + (p_diff + p_temp) * cam_exp).clamp(-1.25, 1.53);
        } else {
            self.orbit_pitch = self.target_orbit_pitch;
            self.orbit_pitch_vel = 0.0;
        }

        let y_diff = self.orbit_yaw - self.target_orbit_yaw;
        if y_diff.abs() > 1e-6 || self.orbit_yaw_vel.abs() > 1e-6 {
            let y_temp = (self.orbit_yaw_vel + cam_omega * y_diff) * dt;
            self.orbit_yaw_vel = (self.orbit_yaw_vel - cam_omega * y_temp) * cam_exp;
            self.orbit_yaw = self.target_orbit_yaw + (y_diff + y_temp) * cam_exp;
        } else {
            self.orbit_yaw = self.target_orbit_yaw;
            self.orbit_yaw_vel = 0.0;
        }

        let d_diff = self.orbit_distance - self.target_orbit_distance;
        if d_diff.abs() > 1e-6 || self.orbit_distance_vel.abs() > 1e-6 {
            let d_temp = (self.orbit_distance_vel + cam_omega * d_diff) * dt;
            self.orbit_distance_vel = (self.orbit_distance_vel - cam_omega * d_temp) * cam_exp;
            self.orbit_distance =
                (self.target_orbit_distance + (d_diff + d_temp) * cam_exp).clamp(1.45, 22.0);
        } else {
            self.orbit_distance = self.target_orbit_distance;
            self.orbit_distance_vel = 0.0;
        }

        // 3. Smoothly interpolate sector emphasis weights
        let targets = target_sector_weights(self.active_sector);
        let alpha = (dt * 6.5).min(1.0);
        for (w, tgt) in self.sector_weights.iter_mut().zip(targets.iter()) {
            *w += (*tgt - *w) * alpha;
        }

        // 4. Decay real-event HDR flux envelopes cleanly to 0.0 (100% calm instrument when idle!)
        let decay_gate = (-dt * 1.55).exp();
        let decay_block = (-dt * 1.25).exp();
        let decay_rsb = (-dt * 1.45).exp();
        let decay_commit = (-dt * 1.35).exp();
        let decays = [decay_gate, decay_block, decay_rsb, decay_commit];
        for (flux, d) in self.energy_flux.iter_mut().zip(decays.iter()) {
            *flux *= *d;
            if *flux < 0.004 {
                *flux = 0.0;
            }
        }

        self.sync_uniforms_and_matrices(dt);
    }

    pub fn update_viewport(&mut self, width: u32, height: u32, dt_sec: f32) {
        self.viewport_w = width.max(1);
        self.viewport_h = height.max(1);
        self.sync_uniforms_and_matrices(dt_sec.clamp(0.001, 0.1));
    }

    fn sync_counts_and_flux(&mut self) {
        self.uniforms.counts = [
            self.node_count as u32,
            self.edge_count as u32,
            self.hovered_node.map_or(0, |i| i + 1),
            self.selected_node.map_or(0, |i| i + 1),
        ];
        self.uniforms.energy_flux = self.energy_flux;
        let sector_word = (self.active_sector & 0xFF)
            | if self.causal_focus_active {
                FOCUS_MASK_ACTIVE
            } else {
                0
            };
        self.uniforms.sector_and_flags = [
            sector_word,
            self.pass_count,
            self.block_count,
            self.commit_count,
        ];
        self.uniforms.focus_impulse_pos = self.focus_impulse_pos;
    }

    fn sync_uniforms_and_matrices(&mut self, dt: f32) {
        // ZERO automatic rotation: camera azimuth is strictly user-controlled `self.orbit_yaw`.
        let cam_angle = self.orbit_yaw;
        let pitch = self.orbit_pitch.clamp(-1.25, 1.53);
        let dist = self.orbit_distance.clamp(1.6, 22.0);
        let horiz = dist * pitch.cos();

        let cam_x = self.camera_target[0] + cam_angle.sin() * horiz;
        let cam_y = self.camera_target[1] + dist * pitch.sin();
        let cam_z = self.camera_target[2] + cam_angle.cos() * horiz;

        let w = self.viewport_w.max(1) as f32;
        let h = self.viewport_h.max(1) as f32;
        let aspect = w / h;

        let vp = perspective_look_at(
            [cam_x, cam_y, cam_z],
            self.camera_target,
            [0.0, 1.0, 0.0],
            aspect,
        );
        self.uniforms.view_proj = vp;
        self.uniforms.inv_view_proj = invert_mat4(vp);
        self.uniforms.camera_pos = [cam_x, cam_y, cam_z, self.time_sec];
        self.uniforms.camera_target = [
            self.camera_target[0],
            self.camera_target[1],
            self.camera_target[2],
            dt,
        ];
        self.uniforms.viewport = [w, h, 1.0 / w, 1.0 / h];
        self.uniforms.sector_weights = self.sector_weights;
        self.sync_counts_and_flux();
    }

    #[must_use]
    pub fn uniforms(&self) -> &ObservatoryUniforms {
        &self.uniforms
    }

    #[must_use]
    pub fn uniforms_bytes(&self) -> &[u8] {
        bytemuck::bytes_of(&self.uniforms)
    }

    #[must_use]
    pub fn nodes_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.nodes[..self.node_count])
    }

    #[must_use]
    pub fn edges_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.edges[..self.edge_count])
    }

    #[must_use]
    pub fn node_count(&self) -> u32 {
        self.node_count as u32
    }

    #[must_use]
    pub fn edge_count(&self) -> u32 {
        self.edge_count as u32
    }

    #[must_use]
    pub fn nodes(&self) -> &[GpuStrataNode] {
        &self.nodes[..self.node_count]
    }

    #[must_use]
    pub fn edges(&self) -> &[GpuCausalEdge] {
        &self.edges[..self.edge_count]
    }

    /// Returns the packed node kind for the node at `idx` or `0` if out of bounds.
    #[must_use]
    pub fn node_kind_at(&self, idx: u32) -> u32 {
        self.nodes
            .get(idx as usize)
            .map_or(0, GpuStrataNode::node_kind)
    }

    /// Ingest a 256-byte binary `TelemetryFrame` and return its decoded summary in one step.
    pub fn ingest_and_summarize(&mut self, bytes: &[u8]) -> Option<DecodedFrameSummary> {
        let summary = decode_frame_summary(bytes)?;
        if self.ingest_bytes(bytes) {
            Some(summary)
        } else {
            None
        }
    }

    #[must_use]
    pub const fn pass_count(&self) -> u32 {
        self.pass_count
    }

    #[must_use]
    pub const fn block_count(&self) -> u32 {
        self.block_count
    }

    #[must_use]
    pub const fn passport_count(&self) -> u32 {
        self.passport_count
    }

    #[must_use]
    pub const fn commit_count(&self) -> u32 {
        self.commit_count
    }

    #[must_use]
    pub const fn ring_frame_count(&self) -> usize {
        self.ring_count
    }

    #[must_use]
    pub fn events_dropped(&self) -> u64 {
        self.events_dropped
    }

    /// Drain pending audio triggers into a flat `[voice_kind, azimuth, elevation, gain, ...]` slice.
    pub fn drain_audio_triggers(&mut self, out: &mut [f32]) -> usize {
        let mut written = 0;
        while self.audio_tail != self.audio_head && written + 4 <= out.len() {
            let t = self.audio_ring[self.audio_tail];
            self.audio_tail = (self.audio_tail + 1) % AUDIO_RING_CAP;
            out[written] = t.voice_kind;
            out[written + 1] = t.azimuth_rad;
            out[written + 2] = t.elevation_rad;
            out[written + 3] = t.gain_or_stability;
            written += 4;
        }
        written / 4
    }
}

fn slab_pick_half_extents(node_kind: u32) -> [f32; 3] {
    match node_kind & 0xFF {
        NODE_KIND_INTERCEPT => [0.365, 0.105, 0.190],
        1 => [0.375, 0.088, 0.185],
        _ => [0.375, 0.080, 0.185],
    }
}

/// Exact Kay-Kajiya 3D ray-AABB intersection matching the grid-aligned 2.5D logic slab bounds.
fn ray_intersect_slab_aabb(
    ro: [f32; 3],
    rd: [f32; 3],
    center: [f32; 3],
    half_extents: [f32; 3],
) -> Option<f32> {
    let mut t_min = 0.0_f32;
    let mut t_max = f32::MAX;

    for axis in 0..3 {
        let lo = center[axis] - half_extents[axis];
        let hi = center[axis] + half_extents[axis];
        let d = rd[axis];
        let o = ro[axis];
        if d.abs() < 1e-6 {
            if o < lo || o > hi {
                return None;
            }
        } else {
            let inv_d = 1.0 / d;
            let mut t1 = (lo - o) * inv_d;
            let mut t2 = (hi - o) * inv_d;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
            }
            t_min = t_min.max(t1);
            t_max = t_max.min(t2);
            if t_min > t_max {
                return None;
            }
        }
    }

    if t_max > 0.0 {
        Some(if t_min > 0.0 { t_min } else { t_max })
    } else {
        None
    }
}

fn decode_raw_edge_weight(raw: u32) -> f32 {
    if raw <= 1 {
        1.0
    } else if (0x3800_0000..=0x42c8_0000).contains(&raw) {
        let f = f32::from_bits(raw);
        if f.is_finite() {
            f.clamp(0.10, 2.50)
        } else {
            1.0
        }
    } else if raw >= 4_096 {
        ((raw as f32) / 65_536.0).clamp(0.10, 2.50)
    } else if raw >= 101 {
        ((raw as f32) / 1_000.0).clamp(0.10, 2.50)
    } else {
        ((raw as f32) / 100.0).clamp(0.10, 1.00)
    }
}

fn target_sector_weights(sector: u32) -> [f32; 4] {
    match sector {
        0 => [1.0, 0.25, 0.50, 0.25],
        1 => [0.15, 1.0, 0.15, 0.10],
        2 => [0.30, 0.15, 1.0, 0.20],
        4 => [0.25, 0.15, 0.35, 1.0],
        _ => [0.80, 0.20, 0.65, 0.30],
    }
}

fn perspective_look_at(
    eye: [f32; 3],
    target: [f32; 3],
    up: [f32; 3],
    aspect: f32,
) -> [[f32; 4]; 4] {
    let f = normalize3([target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]]);
    let s = normalize3(cross3(f, up));
    let u = cross3(s, f);

    let fov_y = 54.0_f32.to_radians();
    let t = (fov_y * 0.5).tan();
    let near = 0.1_f32;
    let far = 120.0_f32;

    let p00 = 1.0 / (aspect * t);
    let p11 = 1.0 / t;
    let p22 = far / (near - far);
    let p32 = (near * far) / (near - far);

    let view = [
        [s[0], u[0], -f[0], 0.0],
        [s[1], u[1], -f[1], 0.0],
        [s[2], u[2], -f[2], 0.0],
        [-dot3(s, eye), -dot3(u, eye), dot3(f, eye), 1.0],
    ];
    let proj = [
        [p00, 0.0, 0.0, 0.0],
        [0.0, p11, 0.0, 0.0],
        [0.0, 0.0, p22, -1.0],
        [0.0, 0.0, p32, 0.0],
    ];
    mul4(proj, view)
}

/// Exact cofactor 4x4 matrix inverse (`M * inv(M) = I`) for unprojecting clip-space rays.
pub fn invert_mat4(m: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut a = [0.0_f32; 16];
    for c in 0..4 {
        for r in 0..4 {
            a[c * 4 + r] = m[c][r];
        }
    }

    let mut inv = [0.0_f32; 16];
    inv[0] = a[5] * a[10] * a[15] - a[5] * a[11] * a[14] - a[9] * a[6] * a[15]
        + a[9] * a[7] * a[14]
        + a[13] * a[6] * a[11]
        - a[13] * a[7] * a[10];
    inv[4] = -a[4] * a[10] * a[15] + a[4] * a[11] * a[14] + a[8] * a[6] * a[15]
        - a[8] * a[7] * a[14]
        - a[12] * a[6] * a[11]
        + a[12] * a[7] * a[10];
    inv[8] = a[4] * a[9] * a[15] - a[4] * a[11] * a[13] - a[8] * a[5] * a[15]
        + a[8] * a[7] * a[13]
        + a[12] * a[5] * a[11]
        - a[12] * a[7] * a[9];
    inv[12] = -a[4] * a[9] * a[14] + a[4] * a[10] * a[13] + a[8] * a[5] * a[14]
        - a[8] * a[6] * a[13]
        - a[12] * a[5] * a[10]
        + a[12] * a[6] * a[9];

    inv[1] = -a[1] * a[10] * a[15] + a[1] * a[11] * a[14] + a[9] * a[2] * a[15]
        - a[9] * a[3] * a[14]
        - a[13] * a[2] * a[11]
        + a[13] * a[3] * a[10];
    inv[5] = a[0] * a[10] * a[15] - a[0] * a[11] * a[14] - a[8] * a[2] * a[15]
        + a[8] * a[3] * a[14]
        + a[12] * a[2] * a[11]
        - a[12] * a[3] * a[10];
    inv[9] = -a[0] * a[9] * a[15] + a[0] * a[11] * a[13] + a[8] * a[1] * a[15]
        - a[8] * a[3] * a[13]
        - a[12] * a[1] * a[11]
        + a[12] * a[3] * a[9];
    inv[13] = a[0] * a[9] * a[14] - a[0] * a[10] * a[13] - a[8] * a[1] * a[14]
        + a[8] * a[2] * a[13]
        + a[12] * a[1] * a[10]
        - a[12] * a[2] * a[9];

    inv[2] = a[1] * a[6] * a[15] - a[1] * a[7] * a[14] - a[5] * a[2] * a[15]
        + a[5] * a[3] * a[14]
        + a[13] * a[2] * a[7]
        - a[13] * a[3] * a[6];
    inv[6] = -a[0] * a[6] * a[15] + a[0] * a[7] * a[14] + a[4] * a[2] * a[15]
        - a[4] * a[3] * a[14]
        - a[12] * a[2] * a[7]
        + a[12] * a[3] * a[6];
    inv[10] = a[0] * a[5] * a[15] - a[0] * a[7] * a[13] - a[4] * a[1] * a[15]
        + a[4] * a[3] * a[13]
        + a[12] * a[1] * a[7]
        - a[12] * a[3] * a[5];
    inv[14] = -a[0] * a[5] * a[14] + a[0] * a[6] * a[13] + a[4] * a[1] * a[14]
        - a[4] * a[2] * a[13]
        - a[12] * a[1] * a[6]
        + a[12] * a[2] * a[5];

    inv[3] = -a[1] * a[6] * a[11] + a[1] * a[7] * a[10] + a[5] * a[2] * a[11]
        - a[5] * a[3] * a[10]
        - a[9] * a[2] * a[7]
        + a[9] * a[3] * a[6];
    inv[7] = a[0] * a[6] * a[11] - a[0] * a[7] * a[10] - a[4] * a[2] * a[11]
        + a[4] * a[3] * a[10]
        + a[8] * a[2] * a[7]
        - a[8] * a[3] * a[6];
    inv[11] = -a[0] * a[5] * a[11] + a[0] * a[7] * a[9] + a[4] * a[1] * a[11]
        - a[4] * a[3] * a[9]
        - a[8] * a[1] * a[7]
        + a[8] * a[3] * a[5];
    inv[15] = a[0] * a[5] * a[10] - a[0] * a[6] * a[9] - a[4] * a[1] * a[10]
        + a[4] * a[2] * a[9]
        + a[8] * a[1] * a[6]
        - a[8] * a[2] * a[5];

    let det = a[0] * inv[0] + a[1] * inv[4] + a[2] * inv[8] + a[3] * inv[12];
    if det.abs() < 1e-12 {
        return [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
    }
    let inv_det = 1.0 / det;
    let mut out = [[0.0; 4]; 4];
    for c in 0..4 {
        for r in 0..4 {
            out[c][r] = inv[c * 4 + r] * inv_det;
        }
    }
    out
}

#[inline]
pub(crate) fn mul_mat4_vec4(m: [[f32; 4]; 4], v: [f32; 4]) -> [f32; 4] {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2] + m[3][0] * v[3],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2] + m[3][1] * v[3],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2] + m[3][2] * v[3],
        m[0][3] * v[0] + m[1][3] * v[1] + m[2][3] * v[2] + m[3][3] * v[3],
    ]
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let l = dot3(v, v).sqrt().max(1e-6);
    [v[0] / l, v[1] / l, v[2] / l]
}

pub fn mul4(a: [[f32; 4]; 4], b: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut out = [[0.0; 4]; 4];
    for c in 0..4 {
        for r in 0..4 {
            out[c][r] =
                a[0][r] * b[c][0] + a[1][r] * b[c][1] + a[2][r] * b[c][2] + a[3][r] * b[c][3];
        }
    }
    out
}
