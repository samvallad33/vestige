use bytemuck::Zeroable;

use crate::cubecl_kernels::{
    LIVE_BIRTH_SENTINEL, deterministic_node_seed, slab_elevation_y, solve_strata_causal_layout,
};
use crate::gpu_types::{GpuCausalEdge, GpuStrataNode, NODE_COL_AUTO, NODE_KIND_INTERCEPT};

use super::math::decode_raw_edge_weight;
use super::{
    INTERCEPT_POOL_CAP, LiveBridge, MAX_EDGES, MAX_NODES, SESSION_HYDRATION_CAP,
    SessionHydrationSlot,
};

impl LiveBridge {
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
    pub(super) fn upsert_node_internal(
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

    pub(super) fn remove_incident_edges(&mut self, dead_idx: u32) {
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
    pub(super) fn upsert_live_edge(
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

    pub(super) fn pulse_incident_edges(&mut self, node_idx: u32, energy: f32) {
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
}
