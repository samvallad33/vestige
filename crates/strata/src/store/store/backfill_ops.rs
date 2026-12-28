use super::{
    AdmissionContext, AnchorRecord, BackfillAdjustment, BackfillReceipt, DEFAULT_NODE_TYPE,
    NodeRecord, RULE_EDIT, RetireReceipt, StagedOpItem, StoreError, StoreOp, StrataStore,
    action_kind, bounded_stability, effect_receipt_id, handle_of, named_retire_rule,
    records_entity, rule_id_hash,
};

impl StrataStore {
    /// Apply a backward-only, exact-entity salience adjustment atomically.
    pub fn apply_backfill(
        &mut self,
        mut adjustment: BackfillAdjustment,
    ) -> Result<Option<BackfillReceipt>, StoreError> {
        let _tx = self.begin_write_tx()?;
        if self
            .backfill_pairs
            .contains(&(adjustment.memory_id.clone(), adjustment.trigger_id.clone()))
        {
            return Ok(None);
        }
        if adjustment.new_stability_q <= 0 {
            return Err(StoreError::InvalidInput(
                "backfill stability must be positive Q32.32 days".into(),
            ));
        }
        let card_id = handle_of(&adjustment.memory_id);
        let old = self
            .card_state(&adjustment.memory_id)
            .ok_or_else(|| StoreError::NotFound(adjustment.memory_id.clone()))?
            .stability_q;
        adjustment.new_stability_q = bounded_stability(old, adjustment.new_stability_q);
        let prior = self
            .last_card_event_seq(card_id)
            .ok_or_else(|| StoreError::NotFound(adjustment.memory_id.clone()))?;
        self.validate_backfill_op(&adjustment, old, prior, None)?;
        if adjustment.new_stability_q == old {
            return Ok(None);
        }
        let context = self.context_for(&[&adjustment.memory_id, &adjustment.trigger_id]);
        self.admit_write(
            StoreOp::AdjustSalience {
                adjustment,
                old_stability_q: old,
                prior_card_event_seq: prior,
                undo_of: None,
            },
            action_kind::WRITE,
            context,
        )?;
        Ok(self
            .backfill_history
            .last()
            .map(|(receipt, _)| receipt.clone()))
    }

    /// Restore an adjustment's exact prior stability with a compensating admitted write.
    pub fn undo_backfill(
        &mut self,
        receipt_id: &str,
        timestamp_ms: i64,
    ) -> Result<BackfillReceipt, StoreError> {
        let _tx = self.begin_write_tx()?;
        if let Some((receipt, _)) = self
            .backfill_history
            .iter()
            .find(|(receipt, _)| receipt.undo_of.as_deref() == Some(receipt_id))
        {
            return Ok(receipt.clone());
        }
        let (original, original_seq) = self
            .backfill_history
            .iter()
            .find(|(receipt, _)| receipt.receipt_id == receipt_id)
            .cloned()
            .ok_or_else(|| StoreError::NotFound(receipt_id.to_string()))?;
        if original.undo_of.is_some() {
            return Err(StoreError::InvalidInput(
                "cannot undo a backfill undo".into(),
            ));
        }
        let adjustment = BackfillAdjustment {
            memory_id: original.memory_id.clone(),
            trigger_id: original.trigger_id.clone(),
            shared_entity: original.shared_entity.clone(),
            reason: format!("Undo backfill {receipt_id}: restore the exact previous stability"),
            new_stability_q: original.old_stability_q,
            timestamp_ms,
        };
        self.validate_backfill_op(
            &adjustment,
            original.new_stability_q,
            original_seq,
            Some(receipt_id),
        )?;
        let context = self.context_for(&[&original.memory_id, &original.trigger_id]);
        self.admit_write(
            StoreOp::AdjustSalience {
                adjustment,
                old_stability_q: original.new_stability_q,
                prior_card_event_seq: original_seq,
                undo_of: Some(receipt_id.to_string()),
            },
            action_kind::WRITE,
            context,
        )?;
        self.backfill_history
            .last()
            .map(|(receipt, _)| receipt.clone())
            .ok_or_else(|| StoreError::Verify("admitted backfill undo has no receipt".into()))
    }

    /// Every admitted salience adjustment and undo, in log order.
    pub fn backfill_receipts(&self) -> Vec<BackfillReceipt> {
        self.backfill_history
            .iter()
            .map(|(receipt, _)| receipt.clone())
            .collect()
    }

    pub(super) fn last_card_event_seq(&self, card_id: u64) -> Option<u64> {
        self.last_card_event.get(&card_id).copied()
    }

    pub(super) fn validate_backfill_op(
        &self,
        adjustment: &BackfillAdjustment,
        old: i64,
        prior: u64,
        undo_of: Option<&str>,
    ) -> Result<(), StoreError> {
        let invalid = |reason: &str| StoreError::InvalidInput(format!("backfill: {reason}"));
        if adjustment.reason.trim().is_empty() || adjustment.shared_entity.trim().is_empty() {
            return Err(invalid(
                "an exact shared entity and plain-language reason are required",
            ));
        }
        if adjustment.timestamp_ms < 0 || adjustment.new_stability_q <= 0 {
            return Err(invalid(
                "timestamp must be nonnegative and stability positive",
            ));
        }
        let target = self.require_node(&adjustment.memory_id)?;
        let trigger = self.require_node(&adjustment.trigger_id)?;
        if !target.is_live() {
            return Err(invalid("target memory is retired"));
        }
        if target.id == trigger.id || target.scope != trigger.scope {
            return Err(invalid("distinct memories in the same scope are required"));
        }
        let card_id = handle_of(&adjustment.memory_id);
        let card = self
            .card_state(&adjustment.memory_id)
            .ok_or_else(|| StoreError::NotFound(adjustment.memory_id.clone()))?;
        if card.stability_q != old || self.last_card_event_seq(card_id) != Some(prior) {
            return Err(invalid(
                "score changed after the referenced adjustment; no changes applied",
            ));
        }
        if old < strata::kernel::canonical::to_q32_32(strata::kernel::fsrs::S_MIN)
            || old > strata::kernel::canonical::to_q32_32(strata::kernel::fsrs::S_MAX)
        {
            return Err(invalid("current stability is outside kernel bounds"));
        }
        if let Some(original_id) = undo_of {
            let (original, seq) = self
                .backfill_history
                .iter()
                .find(|(receipt, _)| receipt.receipt_id == original_id)
                .ok_or_else(|| StoreError::NotFound(original_id.to_string()))?;
            if original.undo_of.is_some()
                || *seq != prior
                || original.memory_id != adjustment.memory_id
                || original.trigger_id != adjustment.trigger_id
                || original.shared_entity != adjustment.shared_entity
                || original.old_stability_q != adjustment.new_stability_q
                || original.new_stability_q != old
            {
                return Err(invalid(
                    "undo does not exactly restore its original adjustment",
                ));
            }
            if self
                .backfill_history
                .iter()
                .any(|(receipt, _)| receipt.undo_of.as_deref() == Some(original_id))
            {
                return Err(invalid("the adjustment was already undone"));
            }
            return Ok(());
        }
        if !trigger.is_live() || target.created_at_ms > trigger.created_at_ms {
            return Err(invalid(
                "trigger must be live and target cannot be newer than trigger",
            ));
        }
        if let (Some(target_writes), Some(trigger_writes)) =
            (self.upserts.get(&target.id), self.upserts.get(&trigger.id))
            && target_writes.first().map(|w| w.0) >= trigger_writes.first().map(|w| w.0)
        {
            return Err(invalid("target must precede trigger in the log"));
        }
        if !records_entity(target, &adjustment.shared_entity)
            || !records_entity(trigger, &adjustment.shared_entity)
        {
            return Err(invalid(
                "shared entity is not recorded exactly on both memories",
            ));
        }
        let strict_medical = ["allergy:", "medication:", "diet:", "medical:", "diagnosis:"];
        let personal_context_only = ["preference:", "health:", "condition:"];
        let is_personal_entity = adjustment.shared_entity.starts_with("place:")
            || adjustment.shared_entity.starts_with("food:");
        let requires_person = trigger.tags.iter().any(|tag| {
            strict_medical.iter().any(|prefix| tag.starts_with(prefix))
                || (is_personal_entity
                    && personal_context_only
                        .iter()
                        .any(|prefix| tag.starts_with(prefix)))
        });
        if requires_person && !adjustment.shared_entity.starts_with("person:") {
            return Err(invalid(
                "health and preference attributes require the same explicit person identity",
            ));
        }
        if self
            .backfill_pairs
            .contains(&(adjustment.memory_id.clone(), adjustment.trigger_id.clone()))
        {
            return Err(invalid("target/trigger pair was already applied"));
        }
        if bounded_stability(old, adjustment.new_stability_q) != adjustment.new_stability_q {
            return Err(invalid(
                "adjustment exceeds the 1.5/+365 cap or reciprocal floor",
            ));
        }
        Ok(())
    }

    /// Replace `id` with a newly ingested successor and retire `id` under rule `edit`
    /// in a single atomic WAL batch.
    pub fn edit(
        &mut self,
        id: &str,
        content: &str,
        ctx: &AdmissionContext,
    ) -> Result<(String, RetireReceipt), StoreError> {
        if content.trim().is_empty() {
            return Err(StoreError::InvalidInput("content must not be empty".into()));
        }
        let _tx = self.begin_write_tx()?;
        let old = self.require_node(id)?.clone();
        if old.superseded_by.is_some() {
            return Err(StoreError::InvalidInput(format!(
                "node {id} is already superseded"
            )));
        }
        if named_retire_rule(ctx.rule_id.as_deref(), ctx.confirm, true) != Some(RULE_EDIT) {
            return Err(StoreError::Held {
                propose_seq: self.gate_log.gate_frame_count(),
            });
        }
        let prior_anchors = self.anchors_for(id);
        let successor = format!("mem-{:016x}", self.log.head().next_seq);
        let fallback_source = old.source.clone().or_else(|| {
            self.strict_provenance
                .then(|| super::super::types::SourceKey {
                    system: "system:edit".to_string(),
                    project: old.scope.clone(),
                    id: id.to_string(),
                })
        });
        let mut tags = old.tags.clone();
        tags.sort_unstable();
        tags.dedup();
        let successor_record = NodeRecord {
            id: successor.clone(),
            kernel_id: self.algo_version,
            scope: old.scope.clone(),
            content: content.to_string(),
            node_type: if old.node_type.is_empty() {
                DEFAULT_NODE_TYPE.to_string()
            } else {
                old.node_type.clone()
            },
            tags,
            created_at_ms: old.created_at_ms,
            valid_from_ms: old.valid_from_ms,
            valid_until_ms: old.valid_until_ms,
            superseded_by: None,
            source: fallback_source,
            source_updated_at_ms: old.source_updated_at_ms,
        };
        let successor_effect_seq = self.gate_log.gate_frame_count() + 2;
        let mut retire_context = self.context_for(&[id]);
        retire_context.push(successor_effect_seq);

        let mut items = Vec::with_capacity(3);
        items.push(StagedOpItem {
            op: StoreOp::UpsertNode {
                record: successor_record,
            },
            action_kind_code: action_kind::WRITE,
            context: Vec::new(),
            params_hash: None,
            skip_live_validation: false,
        });
        items.push(StagedOpItem {
            op: StoreOp::SupersedeNode {
                id: id.to_string(),
                superseded_by: successor.clone(),
            },
            action_kind_code: action_kind::RETIRE,
            context: retire_context,
            params_hash: Some(rule_id_hash(RULE_EDIT)),
            skip_live_validation: false,
        });
        if !prior_anchors.is_empty() {
            let moved: Vec<AnchorRecord> = prior_anchors
                .into_iter()
                .map(|anchor| AnchorRecord {
                    node_id: successor.clone(),
                    ..anchor
                })
                .collect();
            self.validate_anchor_records(&moved, false)?;
            items.push(StagedOpItem {
                op: StoreOp::RecordAnchors { anchors: moved },
                action_kind_code: action_kind::WRITE,
                context: vec![successor_effect_seq],
                params_hash: None,
                skip_live_validation: true,
            });
        }

        let opened = !self.tool_call_open;
        if opened {
            self.begin_tool_call();
        }
        let batch_res = self.admit_ops_atomic(items);
        if opened {
            self.end_tool_call();
        }
        let acks = batch_res?;
        let retire_effect_seq = acks
            .get(1)
            .map(|(eff_seq, _)| *eff_seq)
            .ok_or_else(|| StoreError::Verify("edit batch missing retire effect ack".into()))?;
        Ok((
            successor,
            RetireReceipt {
                receipt_id: effect_receipt_id(retire_effect_seq),
                rule_id: Some(RULE_EDIT),
                effect_seq: retire_effect_seq,
            },
        ))
    }
}
