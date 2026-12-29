use vestige_telemetry::{EventKind, GateVerdict, TELEMETRY_FRAME_BYTES, TelemetryFrame, fnv1a_64};

use crate::cubecl_kernels::{deterministic_node_seed, splitmix64};
use crate::gpu_types::{
    AudioTrigger, EDGE_KIND_CAUSAL, EDGE_KIND_CONTRADICTS_BLOCK, GpuStrataNode,
    NODE_KIND_INTERCEPT, NODE_KIND_MEMORY, NODE_KIND_PASSPORT,
};

use super::{
    AUDIO_RING_CAP, INTERCEPT_POOL_CAP, LiveBridge, RING_FRAMES, SESSION_HYDRATION_CAP,
    SessionHydrationSlot,
};

impl LiveBridge {
    /// Ingest a 256-byte binary `TelemetryFrame` with zero heap allocations.
    pub fn ingest_bytes(&mut self, bytes: &[u8]) -> bool {
        if bytes.len() != TELEMETRY_FRAME_BYTES {
            return false;
        }
        let Some(frame) = TelemetryFrame::read_unaligned(bytes) else {
            return false;
        };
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
            for offset in 0..INTERCEPT_POOL_CAP {
                let slot = (self.intercept_pool_head + offset) % INTERCEPT_POOL_CAP;
                let cand_uid = self.intercept_pool[slot];
                let olo = (cand_uid & 0xFFFF_FFFF) as u32;
                let ohi = (cand_uid >> 32) as u32;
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
                    self.intercept_pool[slot] = gate_uid;
                    self.intercept_pool_head = (slot + 1) % INTERCEPT_POOL_CAP;
                    return Some(recycle_idx);
                }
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
            EventKind::RsbHydration => self.apply_rsb_hydration(frame),
            EventKind::OperatorPreToolUse => self.apply_pre_tool_use(frame),
            EventKind::OperatorPostToolUse => self.apply_post_tool_use(frame),
            EventKind::StrataCommit => self.apply_strata_commit(frame),
            EventKind::PassportLifecycle => self.apply_passport_lifecycle(frame),
            EventKind::EventsDropped => self.apply_events_dropped(frame),
            _ => {}
        }
        self.sync_counts_and_flux();
    }

    fn apply_rsb_hydration(&mut self, frame: &TelemetryFrame) {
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
                let delta_stab = ((p.fsrs_stability_deltas[i] as f32) / 65_536.0).clamp(0.0, 24.0);

                let idx = if let Some(existing) = self.find_node_by_uid(uid_lo, uid_hi) {
                    self.nodes[existing].pos_stability[3] =
                        (self.nodes[existing].pos_stability[3] + delta_stab * 0.25).max(0.2);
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

    fn apply_pre_tool_use(&mut self, frame: &TelemetryFrame) {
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
                        self.upsert_live_edge(rule_idx as u32, gate_idx as u32, ek, 1.25, 1.0);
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

                if let Some(g_now) =
                    self.find_node_by_uid((gate_uid & 0xFFFF_FFFF) as u32, (gate_uid >> 32) as u32)
                {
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
}
