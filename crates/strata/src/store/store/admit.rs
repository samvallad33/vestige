use super::{
    EffectRecord, GateRuntime, KIND_STORE_WRITE, PlannedOp, Propose, SeqAck, StagedGateLog,
    StagedOpItem, StoreError, StoreOp, StrataStore, Verdict, borsh_vec, hash32, retire_rule_id,
};

impl StrataStore {
    pub(super) fn admit_write(
        &mut self,
        op: StoreOp,
        action_kind_code: u8,
        context: Vec<u64>,
    ) -> Result<(u64, u64), StoreError> {
        self.admit_write_with_params(op, action_kind_code, context, None)
    }

    pub(crate) fn admit_write_with_params(
        &mut self,
        op: StoreOp,
        action_kind_code: u8,
        context: Vec<u64>,
        params_hash: Option<[u8; 32]>,
    ) -> Result<(u64, u64), StoreError> {
        let results = self.admit_ops_atomic(vec![StagedOpItem {
            op,
            action_kind_code,
            context,
            params_hash,
            skip_live_validation: false,
        }])?;
        results
            .into_iter()
            .next()
            .ok_or_else(|| StoreError::Verify("atomic batch returned no op ack".into()))
    }

    pub(super) fn record_gate_only_wal(
        &mut self,
        gate_events: Vec<strata::gate::record::GateEvent>,
        acks: &[strata::SeqAck],
    ) {
        for (ev, ack) in gate_events.iter().zip(acks.iter()) {
            let _ = self.replay_tracker.observe(ev.kind, ack.seq, &ev.payload);
        }
        self.gate_log.push_committed_events(gate_events);
        if let Some(last) = acks.last() {
            self.last_replayed_seq = self.last_replayed_seq.max(last.seq);
        }
    }

    /// Plant a canary record in the durable gate log, returning its gate-space sequence number.
    pub fn plant_canary(&mut self, canary_id: u64) -> Result<u64, StoreError> {
        let _tx = self.begin_write_tx()?;
        let staged = StagedGateLog::new(self.gate_log.clone());
        let mut runtime = GateRuntime::new(staged, self.policy.clone());
        let ack = runtime.commit_canary(canary_id);
        let (gate_events, wal_frames) = runtime.into_inner().into_parts();
        let wal_acks = self.log.append_batch(wal_frames)?;
        self.record_gate_only_wal(gate_events, &wal_acks);
        Ok(ack.seq)
    }

    /// Acknowledge active canary alerts (`Some(canary_id)` for a single canary, or `None` for all),
    /// returning the `AlertAck` gate-space sequence number.
    pub fn acknowledge_canary_alerts(&mut self, canary_id: Option<u64>) -> Result<u64, StoreError> {
        let _tx = self.begin_write_tx()?;
        let staged = StagedGateLog::new(self.gate_log.clone());
        let mut runtime = GateRuntime::new(staged, self.policy.clone());
        let ack = runtime.acknowledge_canary_alerts(canary_id);
        let (gate_events, wal_frames) = runtime.into_inner().into_parts();
        let wal_acks = self.log.append_batch(wal_frames)?;
        self.record_gate_only_wal(gate_events, &wal_acks);
        Ok(ack.seq)
    }

    pub(super) fn admit_ops_atomic(
        &mut self,
        items: Vec<StagedOpItem>,
    ) -> Result<Vec<(u64, u64)>, StoreError> {
        let _tx = self.begin_write_tx()?;
        for item in &items {
            if !item.skip_live_validation {
                self.validate_live_op(&item.op)?;
            }
        }
        let mut staged = StagedGateLog::new(self.gate_log.clone());
        let mut planned: Vec<PlannedOp> = Vec::with_capacity(items.len());

        for item in items {
            let fresh_id = match &item.op {
                StoreOp::UpsertNode { record }
                    if self.tool_call_open && !self.nodes.contains_key(&record.id) =>
                {
                    Some(record.id.clone())
                }
                _ => None,
            };
            let op_bytes = borsh_vec(&item.op)?;
            let action_hash = hash32(&op_bytes);
            let params_hash = item.params_hash.unwrap_or(action_hash);

            let mut runtime = GateRuntime::new(staged, self.policy.clone());
            let propose = Propose {
                action_hash,
                action_kind: item.action_kind_code,
                params_hash,
                context: item.context,
            };
            let propose_ack = runtime.commit_propose(propose);
            let gate_ack = runtime
                .commit_gate(propose_ack.seq)
                .map_err(|e| StoreError::Gate(e.to_string()))?;
            let Some((_, verdict)) = runtime.latest_gate(propose_ack.seq) else {
                return Err(StoreError::Gate(
                    "commit_gate did not record a gate verdict".into(),
                ));
            };
            match verdict {
                Verdict::Allow => {}
                Verdict::Deny => {
                    if planned.is_empty() {
                        let (gate_events, wal_frames) = runtime.into_inner().into_parts();
                        let wal_acks = self.log.append_batch(wal_frames)?;
                        self.record_gate_only_wal(gate_events, &wal_acks);
                    }
                    return Err(StoreError::Denied {
                        propose_seq: propose_ack.seq,
                    });
                }
                Verdict::Hold => {
                    if planned.is_empty() {
                        let (gate_events, wal_frames) = runtime.into_inner().into_parts();
                        let wal_acks = self.log.append_batch(wal_frames)?;
                        self.record_gate_only_wal(gate_events, &wal_acks);
                    }
                    return Err(StoreError::Held {
                        propose_seq: propose_ack.seq,
                    });
                }
            }

            let effect = EffectRecord {
                propose_seq: propose_ack.seq,
                gate_seq: gate_ack.seq,
                action_hash,
                payload_digest: action_hash,
            };
            let effect_ack: SeqAck = runtime
                .commit_effect(effect)
                .map_err(|r| StoreError::Rejected(r.to_string()))?;
            staged = runtime.into_inner();
            let data_idx = staged.push_store_frame(KIND_STORE_WRITE, op_bytes);
            let rule = retire_rule_id(&params_hash);
            planned.push(PlannedOp {
                op: item.op,
                action_hash,
                effect_seq: effect_ack.seq,
                rule,
                data_idx,
                fresh_id,
            });
        }

        let (gate_events, wal_frames) = staged.into_parts();
        let acks = self.log.append_batch(wal_frames)?;
        let mut gate_iter = gate_events.iter();
        let mut plan_cursor = 0usize;
        for (idx, ack) in acks.iter().enumerate() {
            if planned.get(plan_cursor).is_some_and(|p| p.data_idx == idx) {
                plan_cursor += 1;
            } else if let Some(ev) = gate_iter.next() {
                let _ = self.replay_tracker.observe(ev.kind, ack.seq, &ev.payload);
            }
        }
        self.gate_log.push_committed_events(gate_events);
        if let Some(last) = acks.last() {
            self.last_replayed_seq = self.last_replayed_seq.max(last.seq);
        }

        let mut out = Vec::with_capacity(planned.len());
        for PlannedOp {
            op,
            action_hash,
            effect_seq,
            rule,
            data_idx,
            fresh_id,
        } in planned
        {
            let data_seq = acks.get(data_idx).map(|ack| ack.seq).ok_or_else(|| {
                StoreError::Verify("append_batch returned no ack for the data frame".into())
            })?;
            if let Some(r) = rule {
                self.retire_rules.insert(effect_seq, r);
            }
            self.apply_op(&op, effect_seq, data_seq)?;
            self.effect_index
                .record(&op, effect_seq, data_seq, action_hash, rule);
            if let Some(id) = fresh_id {
                self.call_admitted.insert(id);
            }
            out.push((effect_seq, data_seq));
        }
        Ok(out)
    }
}
