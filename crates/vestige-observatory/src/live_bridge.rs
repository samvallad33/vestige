//! Allocation-free `LiveBridge`: manages the real 3D `Strata` crystal graph,
//! causal edges, binary `/ws` `TelemetryFrame` ingestion, critically-damped
//! camera focus glide, `< 15 µs` 3D ray-octahedron picking, 2D NDC projection,
//! and spatial `AudioTrigger` emission.

use bytemuck::Zeroable;
use vestige_telemetry::{
    EventKind, GateVerdict, PassportEventKind, TELEMETRY_FRAME_BYTES, TelemetryFrame, fnv1a_64,
};

use crate::cubecl_kernels::{
    deterministic_node_seed, solve_strata_causal_layout, splitmix64, step_kinetic_nodes,
};
use crate::gpu_types::{
    AudioTrigger, EDGE_KIND_CAUSAL, EDGE_KIND_CONTRADICTS_BLOCK, EDGE_KIND_PASSPORT_FORK,
    GpuCausalEdge, GpuStrataNode, NODE_KIND_DIRECTIVE, NODE_KIND_INTERCEPT, NODE_KIND_MEMORY,
    NODE_KIND_PASSPORT, ObservatoryUniforms,
};

pub const MAX_NODES: usize = 512;
pub const MAX_EDGES: usize = 2048;
pub const RING_FRAMES: usize = 1024;
pub const AUDIO_RING_CAP: usize = 32;

pub struct LiveBridge {
    frame_ring: Box<[TelemetryFrame]>,
    ring_head: usize,
    ring_count: usize,

    nodes: Box<[GpuStrataNode]>,
    node_count: usize,

    edges: Box<[GpuCausalEdge]>,
    edge_count: usize,

    hovered_node: Option<u32>,
    selected_node: Option<u32>,
    last_winning_node: Option<u32>,

    audio_ring: [AudioTrigger; AUDIO_RING_CAP],
    audio_head: usize,
    audio_tail: usize,

    uniforms: ObservatoryUniforms,
    time_sec: f32,
    orbit_yaw: f32,
    orbit_pitch: f32,
    orbit_distance: f32,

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
            node_count: 0,
            edges: vec![GpuCausalEdge::zeroed(); MAX_EDGES].into_boxed_slice(),
            edge_count: 0,
            hovered_node: None,
            selected_node: None,
            last_winning_node: None,
            audio_ring: [AudioTrigger::default(); AUDIO_RING_CAP],
            audio_head: 0,
            audio_tail: 0,
            uniforms: ObservatoryUniforms::zeroed(),
            time_sec: 0.0,
            orbit_yaw: 0.0,
            orbit_pitch: 0.38,
            orbit_distance: 6.2,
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

    /// Remove all nodes, causal edges, hover/selection reticles, and focus targets.
    pub fn clear_strata_graph(&mut self) {
        for node in &mut self.nodes[..self.node_count] {
            *node = GpuStrataNode::zeroed();
        }
        for edge in &mut self.edges[..self.edge_count] {
            *edge = GpuCausalEdge::zeroed();
        }
        self.node_count = 0;
        self.edge_count = 0;
        self.hovered_node = None;
        self.selected_node = None;
        self.last_winning_node = None;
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

    /// Upsert a real `Strata` memory, directive, intercept shard, or passport branch node.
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
        let stab = stability.max(0.05);
        let ret = retention.clamp(0.0, 1.0);
        let kind = node_kind.min(3);
        let is_sealed = sealed != 0;

        if let Some(existing_idx) = self.find_node_by_uid(uid_lo, uid_hi) {
            let node = &mut self.nodes[existing_idx];
            node.pos_stability[3] = stab;
            node.target_retention[3] = ret;
            let keep_live = is_live_birth || node.is_live_birth();
            node.ids_flags[2] = GpuStrataNode::pack_kind_flags(kind, is_sealed, keep_live);
            if is_live_birth {
                node.visual_state[0] = 1.0;
            }
            return existing_idx as i32;
        }

        let idx = if self.node_count < MAX_NODES {
            let i = self.node_count;
            self.node_count += 1;
            i
        } else if let Some(evict) = self.nodes[..self.node_count]
            .iter()
            .position(|n| n.node_kind() == NODE_KIND_INTERCEPT && !n.is_sealed())
        {
            evict
        } else {
            return -1;
        };

        let (seed_pos, _r_shell, phase) =
            deterministic_node_seed(uid_lo, uid_hi, stab, ret, kind);
        let start_pos = if is_live_birth {
            [0.0, 0.8, 0.0]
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
            visual_state: [if is_live_birth { 1.0 } else { 0.0 }, 0.0, 0.0, phase],
        };
        self.uniforms.counts[0] = self.node_count as u32;
        idx as i32
    }

    /// Replace the causal edge table from flat `[src_idx, dst_idx, edge_kind, raw_weight, ...]` quads.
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
            out_idx += 1;
        }
        for e in &mut self.edges[out_idx..prev_count.max(out_idx)] {
            *e = GpuCausalEdge::zeroed();
        }
        self.edge_count = out_idx;
        self.uniforms.counts[1] = self.edge_count as u32;
    }

    /// Upsert a single causal edge (used on real live `OperatorPreToolUse` / `PassportLifecycle` events).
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
            self.edges[self.edge_count] = GpuCausalEdge::new(src_idx, dst_idx, kind, weight, pulse);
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

    /// Run deterministic 3D FSRS-7 horizon + spring-repulsion causal layout solver.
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

    /// Smoothly glide the camera target to focus on node `idx` (or reset to `[0, 0, 0]` if `idx < 0`).
    pub fn focus_on_node(&mut self, idx: i32) {
        if idx >= 0 && (idx as usize) < self.node_count {
            let p = self.nodes[idx as usize].pos_stability;
            self.focus_target = [p[0], p[1], p[2]];
        } else {
            self.focus_target = [0.0, 0.0, 0.0];
        }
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

    /// Project a 3D crystal node center into WebGPU NDC `[ndc_x, ndc_y, depth, visible]`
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

    /// `< 15 µs` allocation-free 3D ray-octahedron + pick-envelope intersection at `(ndc_x, ndc_y)`.
    /// Returns `0..node_count` on hit, or `-1` when no crystal is intersected.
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
            let stab = node.pos_stability[3].clamp(0.1, 64.0);
            let stab_log = (1.0 + stab).log2() * 0.16;
            let base_scale = 0.115 + stab_log.min(0.085);

            // Match crystal aspect ratio per node_kind with ergonomic tactile pick halo
            let y_stretch = if node.node_kind() == NODE_KIND_DIRECTIVE {
                1.65
            } else {
                1.35
            };
            let rx = base_scale * 1.48;
            let ry = base_scale * y_stretch * 1.28;
            let rz = base_scale * 1.48;

            if let Some(t_hit) = ray_intersect_octahedron_or_halo(ro, rd, center, [rx, ry, rz])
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
        self.uniforms.sector_and_flags[0] = self.active_sector;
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

    fn find_rule_or_winning_node(&self, rule_id: &[u8], rule_id_len: u8) -> Option<usize> {
        let rlen = usize::from(rule_id_len).min(rule_id.len());
        if rlen > 0 {
            let h = fnv1a_64(&rule_id[..rlen]);
            let lo = (h & 0xFFFF_FFFF) as u32;
            let hi = (h >> 32) as u32;
            if let Some(idx) = self.find_node_by_uid(lo, hi) {
                return Some(idx);
            }
        }
        if let Some(win) = self.last_winning_node
            && (win as usize) < self.node_count
        {
            return Some(win as usize);
        }
        // Highest-stability constitutional directive / antibody node if present
        let mut best_dir: Option<(usize, f32)> = None;
        for (i, n) in self.nodes[..self.node_count].iter().enumerate() {
            if n.node_kind() == NODE_KIND_DIRECTIVE {
                let s = n.pos_stability[3];
                if best_dir.is_none_or(|(_, bs)| s > bs) {
                    best_dir = Some((i, s));
                }
            }
        }
        best_dir.map(|(i, _)| i)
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

                    for i in 0..win_n {
                        let uid = p.winning_node_ids[i];
                        if uid == 0 {
                            continue;
                        }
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
                            let created = self.upsert_strata_node(
                                uid_lo,
                                uid_hi,
                                delta_stab.max(2.0),
                                0.90,
                                NODE_KIND_MEMORY,
                                0,
                                false,
                            );
                            if created < 0 {
                                continue;
                            }
                            let u = created as usize;
                            self.nodes[u].visual_state[1] = 1.0;
                            u
                        };

                        self.pulse_incident_edges(idx as u32, 1.0);
                        if !any_winner {
                            let np = self.nodes[idx].pos_stability;
                            focus_pos = [np[0], np[1], np[2]];
                            self.last_winning_node = Some(idx as u32);
                            any_winner = true;
                        }
                    }

                    if any_winner {
                        self.focus_impulse_pos = [focus_pos[0], focus_pos[1], focus_pos[2], 0.0];
                    }
                    let (az, el) = self.spatial_angles(focus_pos);
                    self.push_audio(AudioTrigger {
                        voice_kind: 2.0,
                        azimuth_rad: az,
                        elevation_rad: el,
                        gain_or_stability: boost,
                    });
                }
            }
            EventKind::OperatorPreToolUse => {
                if let Some(p) = frame.as_pre_tool_use() {
                    let raw_uid = if p.target_resource_id != 0 {
                        p.target_resource_id
                    } else if p.tool_name_hash != 0 {
                        p.tool_name_hash
                    } else {
                        fnv1a_64(&p.tool_label[..usize::from(p.tool_label_len).min(32)])
                    };
                    let uid_lo = (raw_uid & 0xFFFF_FFFF) as u32;
                    let uid_hi = (raw_uid >> 32) as u32;
                    let is_block = p.verdict == GateVerdict::Block as u8;

                    if is_block {
                        self.block_count = self.block_count.saturating_add(1);
                        self.energy_flux[1] = 1.0;
                        self.energy_flux[0] = self.energy_flux[0].max(0.75);
                    } else {
                        self.pass_count = self.pass_count.saturating_add(1);
                        self.energy_flux[0] = 1.0;
                    }

                    let rule_source = self.find_rule_or_winning_node(&p.rule_id, p.rule_id_len);

                    let target_idx = if let Some(existing) = self.find_node_by_uid(uid_lo, uid_hi) {
                        let node = &mut self.nodes[existing];
                        node.ids_flags[3] = u32::from(p.runtime_id);
                        node.visual_state[1] = 1.0;
                        node.visual_state[2] = f32::from(p.verdict);
                        existing
                    } else {
                        // Upsert tactical intercept prism shard at outer gate perimeter r = 3.2
                        let h = splitmix64(raw_uid);
                        let az = (((h & 0xFFFF) as f32) * 2.399_963_1)
                            .rem_euclid(std::f32::consts::TAU);
                        let y_off = ((((h >> 16) & 0xFFFF) as f32 / 65_535.0) - 0.5) * 0.36;
                        let pos = [az.cos() * 3.2, y_off, az.sin() * 3.2];

                        let created = self.upsert_strata_node(
                            uid_lo,
                            uid_hi,
                            1.0,
                            1.0,
                            NODE_KIND_INTERCEPT,
                            0,
                            false,
                        );
                        if created >= 0 {
                            let u = created as usize;
                            self.nodes[u].pos_stability = [pos[0], pos[1], pos[2], 1.0];
                            self.nodes[u].target_retention = [pos[0], pos[1], pos[2], 1.0];
                            self.nodes[u].ids_flags[3] = u32::from(p.runtime_id);
                            self.nodes[u].visual_state[0] = 0.55;
                            self.nodes[u].visual_state[1] = 1.0;
                            self.nodes[u].visual_state[2] = f32::from(p.verdict);
                            u
                        } else {
                            0
                        }
                    };

                    if target_idx < self.node_count {
                        if let Some(src_idx) = rule_source
                            && src_idx != target_idx
                        {
                            self.nodes[src_idx].visual_state[1] = 1.0;
                            let ek = if is_block {
                                EDGE_KIND_CONTRADICTS_BLOCK
                            } else {
                                EDGE_KIND_CAUSAL
                            };
                            self.upsert_live_edge(
                                src_idx as u32,
                                target_idx as u32,
                                ek,
                                1.15,
                                1.0,
                            );
                        }
                        self.pulse_incident_edges(target_idx as u32, 1.0);

                        let np = self.nodes[target_idx].pos_stability;
                        let pos3 = [np[0], np[1], np[2]];
                        self.focus_impulse_pos = [
                            pos3[0],
                            pos3[1],
                            pos3[2],
                            if is_block { 2.0 } else { 1.0 },
                        ];
                        let (az, el) = self.spatial_angles(pos3);
                        self.push_audio(AudioTrigger {
                            voice_kind: if is_block { 1.0 } else { 3.0 },
                            azimuth_rad: az,
                            elevation_rad: el,
                            gain_or_stability: if is_block { 0.95 } else { 0.38 },
                        });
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
                        let commit_idx = if let Some(idx) = self.find_node_by_uid(lo, hi) {
                            self.nodes[idx].set_sealed(true);
                            self.nodes[idx].visual_state[0] = 1.0;
                            self.nodes[idx].visual_state[1] = 1.0;
                            Some(idx)
                        } else {
                            let created = self.upsert_strata_node(
                                lo,
                                hi,
                                2.4,
                                1.0,
                                NODE_KIND_MEMORY,
                                1,
                                true,
                            );
                            if created >= 0 {
                                let u = created as usize;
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
                        let b_idx = self.upsert_strata_node(
                            blo,
                            bhi,
                            3.2,
                            0.95,
                            NODE_KIND_PASSPORT,
                            u32::from(is_join),
                            is_fork,
                        );
                        if b_idx >= 0 {
                            let bu = b_idx as usize;
                            self.nodes[bu].visual_state[1] = 1.0;
                            if is_quarantine {
                                self.nodes[bu].visual_state[2] = 2.0;
                                self.energy_flux[1] = self.energy_flux[1].max(0.85);
                            } else {
                                self.energy_flux[0] = self.energy_flux[0].max(0.70);
                            }

                            if p.parent_branch_id != 0 && p.parent_branch_id != p.branch_id {
                                let plo = (p.parent_branch_id & 0xFFFF_FFFF) as u32;
                                let phi = (p.parent_branch_id >> 32) as u32;
                                let p_idx = self.find_node_by_uid(plo, phi).map_or_else(
                                    || {
                                        let c = self.upsert_strata_node(
                                            plo,
                                            phi,
                                            5.0,
                                            0.96,
                                            NODE_KIND_PASSPORT,
                                            0,
                                            false,
                                        );
                                        (c >= 0).then_some(c as usize)
                                    },
                                    Some,
                                );
                                if let Some(pu) = p_idx {
                                    if is_fork
                                        && (self.nodes[bu].pos_stability[0].abs() < 1e-4)
                                        && ((self.nodes[bu].pos_stability[1] - 0.8).abs() < 1e-3)
                                    {
                                        let pp = self.nodes[pu].pos_stability;
                                        self.nodes[bu].pos_stability[0] = pp[0];
                                        self.nodes[bu].pos_stability[1] = pp[1];
                                        self.nodes[bu].pos_stability[2] = pp[2];
                                    }
                                    self.upsert_live_edge(
                                        pu as u32,
                                        bu as u32,
                                        EDGE_KIND_PASSPORT_FORK,
                                        1.2,
                                        1.0,
                                    );
                                }
                            }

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
        self.orbit_yaw = yaw;
        self.orbit_pitch = pitch.clamp(-1.25, 1.25);
        self.orbit_distance = distance.clamp(1.6, 18.0);
        self.sync_uniforms_and_matrices(0.016);
    }

    pub fn reset_camera(&mut self) {
        self.orbit_yaw = 0.0;
        self.orbit_pitch = 0.38;
        self.orbit_distance = 6.2;
        self.focus_target = [0.0, 0.0, 0.0];
        self.sync_uniforms_and_matrices(0.016);
    }

    pub fn step(&mut self, dt_sec: f32) {
        let dt = dt_sec.clamp(0.001, 0.1);
        self.time_sec += dt;

        // 1. Step real-time kinetic crystal springs & incident edge shockwaves
        if self.node_count > 0 {
            step_kinetic_nodes(
                &mut self.nodes[..self.node_count],
                &mut self.edges[..self.edge_count],
                dt,
            );
        }

        // 2. Critically-damped harmonic glide of `camera_target` toward `focus_target` (omega = 10.5)
        let omega = 10.5_f32;
        let exp_term = (-omega * dt).exp();
        for k in 0..3 {
            let diff = self.camera_target[k] - self.focus_target[k];
            let temp = (self.camera_target_vel[k] + omega * diff) * dt;
            self.camera_target_vel[k] = (self.camera_target_vel[k] - omega * temp) * exp_term;
            self.camera_target[k] = self.focus_target[k] + (diff + temp) * exp_term;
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
        self.uniforms.sector_and_flags = [
            self.active_sector,
            self.pass_count,
            self.block_count,
            self.commit_count,
        ];
        self.uniforms.focus_impulse_pos = self.focus_impulse_pos;
    }

    fn sync_uniforms_and_matrices(&mut self, dt: f32) {
        // ZERO automatic rotation: camera azimuth is strictly user-controlled `self.orbit_yaw`.
        let cam_angle = self.orbit_yaw;
        let pitch = self.orbit_pitch.clamp(-1.25, 1.25);
        let dist = self.orbit_distance.clamp(1.6, 18.0);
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

/// Exact 4-slab ray-octahedron (`|x|/rx + |y|/ry + |z|/rz <= 1`) intersection with
/// inner bounding-ellipsoid reticle fallback for sub-microsecond 3D crystal picking.
fn ray_intersect_octahedron_or_halo(
    ro: [f32; 3],
    rd: [f32; 3],
    center: [f32; 3],
    radii: [f32; 3],
) -> Option<f32> {
    let inv_r = [
        1.0 / radii[0].max(1e-4),
        1.0 / radii[1].max(1e-4),
        1.0 / radii[2].max(1e-4),
    ];
    let orig = [
        (ro[0] - center[0]) * inv_r[0],
        (ro[1] - center[1]) * inv_r[1],
        (ro[2] - center[2]) * inv_r[2],
    ];
    let dir = [rd[0] * inv_r[0], rd[1] * inv_r[1], rd[2] * inv_r[2]];

    // Exact 4-slab intersection for unit L1 octahedron `|x| + |y| + |z| <= 1`
    let signs: [[f32; 3]; 4] = [
        [1.0, 1.0, 1.0],
        [1.0, 1.0, -1.0],
        [1.0, -1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ];
    let mut t_min = 0.0_f32;
    let mut t_max = f32::MAX;
    let mut oct_valid = true;

    for sign in signs {
        let num_o = sign[0] * orig[0] + sign[1] * orig[1] + sign[2] * orig[2];
        let den_d = sign[0] * dir[0] + sign[1] * dir[1] + sign[2] * dir[2];
        if den_d.abs() < 1e-6 {
            if num_o.abs() > 1.0 {
                oct_valid = false;
                break;
            }
        } else {
            let t1 = (-1.0 - num_o) / den_d;
            let t2 = (1.0 - num_o) / den_d;
            let (lo, hi) = if t1 < t2 { (t1, t2) } else { (t2, t1) };
            t_min = t_min.max(lo);
            t_max = t_max.min(hi);
            if t_min > t_max {
                oct_valid = false;
                break;
            }
        }
    }

    if oct_valid && t_max > 0.0 {
        return Some(if t_min > 0.0 { t_min } else { t_max });
    }

    // Ellipsoid Vernier reticle pick envelope (`|x/rx|^2 + |y/ry|^2 + |z/rz|^2 <= 0.78^2`)
    let qa = dot3(dir, dir);
    if qa < 1e-8 {
        return None;
    }
    let qb = dot3(orig, dir);
    let qc = dot3(orig, orig) - (0.78 * 0.78);
    let disc = qb * qb - qa * qc;
    if disc < 0.0 {
        return None;
    }
    let sqrt_disc = disc.sqrt();
    let t0 = (-qb - sqrt_disc) / qa;
    let t1 = (-qb + sqrt_disc) / qa;
    if t0 > 0.0 {
        Some(t0)
    } else if t1 > 0.0 {
        Some(t1)
    } else {
        None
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
pub(crate) fn invert_mat4(m: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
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

pub(crate) fn mul4(a: [[f32; 4]; 4], b: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut out = [[0.0; 4]; 4];
    for c in 0..4 {
        for r in 0..4 {
            out[c][r] =
                a[0][r] * b[c][0] + a[1][r] * b[c][1] + a[2][r] * b[c][2] + a[3][r] * b[c][3];
        }
    }
    out
}
