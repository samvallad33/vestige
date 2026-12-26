use super::{
    ALGO_V4, BorshDeserialize, Checkpoint, EffectProof, FsrsFold, GateAdmissionTracker, HashMap,
    HashMapExt, HashSet, KIND_STORE_CHECKPOINT, KIND_STORE_WRITE, NodeRecord, RecordKind,
    StoreError, StoreOp, StrataStore, VecDeque, borsh_vec, checkpoint_hash, effect_proofs_for_op,
    handle_of, hash32, migration_node,
};

impl StrataStore {
    /// Re-verify the log from disk and return every proved effect in effect-seq order.
    pub fn prove_effects(&self) -> Result<Vec<EffectProof>, StoreError> {
        self.log.verify_tail()?;
        let frames = self.log.read_frames(1)?;
        let mut tracker = GateAdmissionTracker::default();
        let mut pending: HashMap<[u8; 32], VecDeque<(u64, Option<&'static str>)>> = HashMap::new();
        let mut handles: HashMap<u64, String> = HashMap::new();
        let mut proofs = Vec::new();

        for frame in frames {
            if frame.payload_blake3 != strata::payload_blake3(frame.kind, &frame.payload) {
                return Err(StoreError::Verify(format!(
                    "frame {} payload blake3 does not match its bytes",
                    frame.seq
                )));
            }
            if let Some(kind) = RecordKind::from_u8(frame.kind) {
                if let Some(adm) = tracker.observe(kind, frame.seq, &frame.payload)
                    && adm.action_matches_digest
                {
                    pending
                        .entry(adm.payload_digest)
                        .or_default()
                        .push_back((adm.effect_gate_seq, adm.retire_rule));
                }
            } else if frame.kind == KIND_STORE_WRITE {
                let digest = hash32(&frame.payload);
                let Some((effect_seq, rule)) =
                    pending.get_mut(&digest).and_then(VecDeque::pop_front)
                else {
                    if let Some(node) = migration_node(&frame.payload) {
                        handles.insert(handle_of(&node.legacy_id), node.legacy_id);
                    }
                    continue;
                };
                let op = StoreOp::try_from_slice(&frame.payload).map_err(|_| {
                    StoreError::Verify(format!("admitted frame {} is not a StoreOp", frame.seq))
                })?;
                proofs.extend(effect_proofs_for_op(
                    &op,
                    effect_seq,
                    frame.seq,
                    digest,
                    rule,
                    &mut handles,
                )?);
            }
        }
        Ok(proofs)
    }

    /// First proved effect at `effect_seq` from the derived effect index.
    pub fn effect_by_seq(&self, effect_seq: u64) -> Result<Option<EffectProof>, StoreError> {
        self.effect_index.check()?;
        Ok(self
            .effect_index
            .by_seq
            .get(&effect_seq)
            .and_then(|&idx| self.effect_index.proofs.get(idx).cloned()))
    }

    /// Every proof citing `effect_seq` in batch order.
    pub fn effects_by_seq(&self, effect_seq: u64) -> Result<Vec<EffectProof>, StoreError> {
        self.effect_index.check()?;
        let Some(&first) = self.effect_index.by_seq.get(&effect_seq) else {
            return Ok(Vec::new());
        };
        Ok(self
            .effect_index
            .proofs
            .get(first..)
            .unwrap_or(&[])
            .iter()
            .take_while(|proof| proof.effect_seq == effect_seq)
            .cloned()
            .collect())
    }

    /// Latest proved non-edge effect for `node_id`.
    pub fn latest_effect(&self, node_id: &str) -> Result<Option<EffectProof>, StoreError> {
        self.effect_index.check()?;
        Ok(self
            .effect_index
            .latest
            .get(node_id)
            .and_then(|&idx| self.effect_index.proofs.get(idx).cloned()))
    }

    /// Every proved effect in log order paired with its op clock.
    pub fn indexed_effects(
        &self,
    ) -> Result<impl DoubleEndedIterator<Item = (&EffectProof, Option<i64>)> + '_, StoreError> {
        self.effect_index.check()?;
        Ok(self
            .effect_index
            .proofs
            .iter()
            .zip(self.effect_index.clocks.iter().copied()))
    }

    /// Borrow one node record by id without cloning.
    pub fn node_record(&self, id: &str) -> Option<&NodeRecord> {
        self.nodes.get(id)
    }

    /// Review clock recorded on the latest explicit review of `id`.
    pub fn reviewed_at_ms(&self, id: &str) -> Option<i64> {
        self.reviewed_at.get(&handle_of(id)).copied()
    }

    /// Current FSRS scheduling card for `id`.
    pub fn card_state(&self, id: &str) -> Option<strata::kernel::fsrs::CardState> {
        self.fsrs.cards.get(&handle_of(id)).cloned()
    }

    /// Retrievability of `id` evaluated at [`Self::head_clock_ms`].
    pub fn retrievability(&self, id: &str) -> Result<Option<f64>, StoreError> {
        self.retrievability_at(id, self.head_clock_ms())
    }

    /// Retrievability of `id` evaluated at `as_of_ms`.
    pub fn retrievability_at(&self, id: &str, as_of_ms: i64) -> Result<Option<f64>, StoreError> {
        let handle = handle_of(id);
        let Some(card) = self.fsrs.cards.get(&handle) else {
            return Ok(None);
        };
        let clock = self.reviewed_at.get(&handle).copied().or_else(|| {
            (card.review_count <= 1)
                .then(|| self.nodes.get(id).map(|record| record.created_at_ms))
                .flatten()
                .filter(|ms| *ms > 0)
        });
        if self.algo_version == ALGO_V4 {
            let current = match clock {
                Some(at) => card
                    .last_seq
                    .saturating_add(FsrsFold::elapsed_review_days(at, as_of_ms)),
                None => self.log.head().last_acked_seq,
            };
            let s_short_q = self.fsrs.short_stability_q.get(&handle).copied();
            return Ok(Some(FsrsFold::retrievability_v4(card, s_short_q, current)));
        }
        FsrsFold::retrievability_at_review(
            card,
            clock,
            as_of_ms,
            self.log.head().last_acked_seq,
            self.algo_version,
        )
        .map(Some)
        .map_err(|e| StoreError::Verify(e.to_string()))
    }

    /// Whether `id` carries a recorded failure tag (`None` if unknown).
    pub fn is_failure_memory(&self, id: &str) -> Option<bool> {
        self.nodes
            .get(id)
            .map(|r| crate::store::types::looks_like_failure(&r.content, &r.tags))
    }

    /// Live node pairs in `scope` with no edge between them in either direction, up to `limit`.
    pub fn get_never_composed(&self, scope: &str, limit: usize) -> Vec<(String, String)> {
        if limit == 0 {
            return Vec::new();
        }
        let ids: Vec<&str> = self
            .nodes
            .values()
            .filter(|r| r.is_live() && r.scope == scope)
            .map(|r| r.id.as_str())
            .collect();
        let mut pairs = Vec::with_capacity(limit.min(ids.len()));
        let mut linked_to_a: HashSet<&str> = HashSet::new();
        'outer: for (i, &a) in ids.iter().enumerate() {
            linked_to_a.clear();
            if let Some(out) = self.forward.get(a) {
                for &idx in out {
                    if let Some(edge) = self.edges.get(idx) {
                        linked_to_a.insert(edge.target_id.as_str());
                    }
                }
            }
            if let Some(inc) = self.reverse.get(a) {
                for &idx in inc {
                    if let Some(edge) = self.edges.get(idx) {
                        linked_to_a.insert(edge.source_id.as_str());
                    }
                }
            }
            for &b in ids.iter().skip(i + 1) {
                if !linked_to_a.contains(b) {
                    pairs.push((a.to_string(), b.to_string()));
                    if pairs.len() >= limit {
                        break 'outer;
                    }
                }
            }
        }
        pairs
    }

    /// Seal an FSRS checkpoint over the current fold and anchor its hash in `store.meta`.
    pub fn seal_checkpoint(&mut self) -> Result<Checkpoint, StoreError> {
        let _tx = self.begin_write_tx()?;
        let log_seq = self.fsrs.applied_seq;
        if let Some(last) = self.checkpoints.last()
            && log_seq <= last.log_seq
        {
            return Ok(*last);
        }
        let prev = self.checkpoints.last().map_or([0u8; 32], checkpoint_hash);
        let cp = Checkpoint::seal(self.algo_version, log_seq, prev, &self.fsrs);
        let payload = borsh_vec(&cp)?;
        self.write_meta_atomic(&cp, &self.pending_meta_path(), "pending")?;
        let acks = self
            .log
            .append_batch(vec![(KIND_STORE_CHECKPOINT, payload)])?;
        if let Some(last_ack) = acks.last() {
            self.last_replayed_seq = self.last_replayed_seq.max(last_ack.seq);
        }
        self.checkpoint_segments.push((cp.log_seq, cp.algo_version));
        self.checkpoints.push(cp);
        self.write_anchor(&cp)?;
        Ok(cp)
    }
}
