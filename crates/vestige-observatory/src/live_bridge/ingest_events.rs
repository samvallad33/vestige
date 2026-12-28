use vestige_telemetry::{PassportEventKind, TelemetryFrame};

use crate::cubecl_kernels::splitmix64;
use crate::gpu_types::{
    EDGE_KIND_CAUSAL, EDGE_KIND_PASSPORT_FORK, NODE_KIND_MEMORY, NODE_KIND_PASSPORT,
};

use super::LiveBridge;

impl LiveBridge {
    pub(super) fn apply_post_tool_use(&mut self, frame: &TelemetryFrame) {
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
                let (tlo, thi) = if let Some(existing_t) = self.find_node_by_uid(raw_tlo, raw_thi) {
                    if self.nodes[existing_t].resolved_column() == 3 {
                        (raw_tlo, raw_thi)
                    } else {
                        let derived = splitmix64(p.target_resource_id ^ 0x5441_5247_4554_3033);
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

    pub(super) fn apply_strata_commit(&mut self, frame: &TelemetryFrame) {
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

    pub(super) fn apply_passport_lifecycle(&mut self, frame: &TelemetryFrame) {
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

    pub(super) fn apply_events_dropped(&mut self, frame: &TelemetryFrame) {
        if let Some(p) = frame.as_events_dropped() {
            self.events_dropped = self.events_dropped.saturating_add(p.missed_count);
        }
    }
}
