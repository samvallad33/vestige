use super::{
    BorshDeserialize, Checkpoint, CheckpointPayload, EffectAction, EffectProof, EffectRecord,
    GateAdmissionTracker, GateRecord, HashMap, Propose, RULE_EDIT, RecordKind, StoreError, StoreOp,
    Verdict, WritePayload, decode_exact, handle_of, migration_edge, migration_node, retire_rule_id,
};

pub(crate) struct AdmittedGateEffect {
    pub(crate) effect_gate_seq: u64,
    pub(crate) effect_log_seq: u64,
    pub(crate) propose_log_seq: Option<u64>,
    pub(crate) gate_log_seq: Option<u64>,
    pub(crate) payload_digest: [u8; 32],
    pub(crate) retire_rule: Option<&'static str>,
    pub(crate) action_matches_digest: bool,
}

impl GateAdmissionTracker {
    pub(crate) fn observe(
        &mut self,
        kind: RecordKind,
        log_seq: u64,
        payload: &[u8],
    ) -> Option<AdmittedGateEffect> {
        let gseq = self.gate_seq;
        self.gate_seq += 1;
        match kind {
            RecordKind::Propose => {
                self.propose_log.insert(gseq, log_seq);
                if let Ok(p) = Propose::try_from_slice(payload) {
                    self.propose_at.insert(gseq, p);
                }
                None
            }
            RecordKind::Gate => {
                self.gate_log.insert(gseq, log_seq);
                match GateRecord::try_from_slice(payload) {
                    Ok(g) => {
                        self.gates_for
                            .entry(g.propose_seq)
                            .or_default()
                            .push((gseq, g));
                    }
                    Err(_) => {
                        return None;
                    }
                }
                None
            }
            RecordKind::Effect => {
                let Ok(effect) = EffectRecord::try_from_slice(payload) else {
                    return None;
                };
                let propose = self.propose_at.get(&effect.propose_seq)?;
                if propose.action_hash != effect.action_hash {
                    return None;
                }
                let allowed = self.gates_for.get(&effect.propose_seq).is_some_and(|gs| {
                    gs.iter()
                        .filter(|(gsq, _)| *gsq < gseq)
                        .max_by_key(|(gsq, _)| *gsq)
                        .is_some_and(|(gsq, g)| {
                            *gsq == effect.gate_seq && g.verdict == Verdict::Allow
                        })
                });
                allowed.then(|| AdmittedGateEffect {
                    effect_gate_seq: gseq,
                    effect_log_seq: log_seq,
                    propose_log_seq: self.propose_log.get(&effect.propose_seq).copied(),
                    gate_log_seq: self.gate_log.get(&effect.gate_seq).copied(),
                    payload_digest: effect.payload_digest,
                    retire_rule: retire_rule_id(&propose.params_hash),
                    action_matches_digest: effect.action_hash == effect.payload_digest,
                })
            }
            _ => None,
        }
    }
}

pub(super) fn effect_proofs_for_op(
    op: &StoreOp,
    effect_seq: u64,
    data_seq: u64,
    digest: [u8; 32],
    rule: Option<&'static str>,
    handles: &mut HashMap<u64, String>,
) -> Result<Vec<EffectProof>, StoreError> {
    let mk = |node_id: String, action, rating, edge| EffectProof {
        effect_seq,
        data_seq,
        node_id,
        action,
        payload_digest: digest,
        rating,
        edge,
    };
    let single =
        |node_id: String, action, rating, edge| Ok(vec![mk(node_id, action, rating, edge)]);
    match op {
        StoreOp::UpsertNode { record } => {
            let handle = handle_of(&record.id);
            let action = if handles.insert(handle, record.id.clone()).is_some() {
                EffectAction::Rewrite
            } else {
                EffectAction::Create
            };
            single(record.id.clone(), action, None, None)
        }
        StoreOp::SupersedeNode { superseded_by, .. } if rule == Some(RULE_EDIT) => {
            single(superseded_by.clone(), EffectAction::Edit, None, None)
        }
        StoreOp::ReviewNode {
            card_id, rating, ..
        } => {
            let node_id = handles.get(card_id).cloned().ok_or_else(|| {
                StoreError::Verify(format!("review effect {effect_seq} names an unknown card"))
            })?;
            single(node_id, EffectAction::Review, Some(*rating), None)
        }
        StoreOp::AdjustSalience { adjustment, .. } => single(
            adjustment.memory_id.clone(),
            EffectAction::Backfill,
            None,
            None,
        ),
        StoreOp::UpsertIntentions { records } => Ok(records
            .iter()
            .map(|r| mk(r.id.clone(), EffectAction::Intention, None, None))
            .collect()),
        StoreOp::RecordAnchors { anchors } | StoreOp::ReplaceAnchors { anchors, .. } => Ok(anchors
            .iter()
            .map(|a| mk(a.id.clone(), EffectAction::Anchor, None, None))
            .collect()),
        StoreOp::RecordAnchorVerdict { anchor_id, .. } => {
            single(anchor_id.clone(), EffectAction::AnchorVerdict, None, None)
        }
        StoreOp::SaveEdge { edge } => single(
            edge.source_id.clone(),
            EffectAction::Edge,
            None,
            Some((edge.target_id.clone(), edge.link_type.clone())),
        ),
        StoreOp::SaveEdges { edges } => Ok(edges
            .iter()
            .map(|e| {
                mk(
                    e.source_id.clone(),
                    EffectAction::Edge,
                    None,
                    Some((e.target_id.clone(), e.link_type.clone())),
                )
            })
            .collect()),
        StoreOp::GrantWriter { writer_did, .. } => {
            single(writer_did.clone(), EffectAction::Grant, None, None)
        }
        StoreOp::MergeChain { writer_did, .. } => {
            single(writer_did.clone(), EffectAction::Merge, None, None)
        }
        StoreOp::ConflictRecord { subject_id, .. } => {
            single(subject_id.clone(), EffectAction::Conflict, None, None)
        }
        StoreOp::AssertClaim { subject_id, .. } => {
            single(subject_id.clone(), EffectAction::Claim, None, None)
        }
        StoreOp::Equivocation { writer_did, .. } => {
            single(writer_did.clone(), EffectAction::Equivocation, None, None)
        }
        StoreOp::PolicyMismatch { .. } => {
            single(String::new(), EffectAction::PolicyMismatch, None, None)
        }
        StoreOp::IndexMismatch { handle, .. } => {
            single(handle.clone(), EffectAction::IndexMismatch, None, None)
        }
        StoreOp::TombstoneReceipt { memory_id, .. } => {
            single(memory_id.clone(), EffectAction::Tombstone, None, None)
        }
        StoreOp::DenyRange { writer_did, .. } => {
            single(writer_did.clone(), EffectAction::DenyRange, None, None)
        }
        StoreOp::ForkGenesis {
            derived_from_did, ..
        } => single(derived_from_did.clone(), EffectAction::Fork, None, None),
        StoreOp::PurgeTombstone { memory_id } => {
            single(memory_id.clone(), EffectAction::Purge, None, None)
        }
        StoreOp::SupersedeNode { .. } => Ok(Vec::new()),
    }
}

pub(super) fn op_clock_ms(op: &StoreOp) -> Option<i64> {
    match op {
        StoreOp::UpsertNode { record } => Some(record.created_at_ms),
        StoreOp::SaveEdge { edge } => Some(edge.created_at_ms),
        StoreOp::SaveEdges { edges } => edges.first().map(|edge| edge.created_at_ms),
        StoreOp::ReviewNode { reviewed_at_ms, .. } => *reviewed_at_ms,
        StoreOp::RecordAnchorVerdict { checked_at_ms, .. } => Some(*checked_at_ms),
        StoreOp::AdjustSalience { adjustment, .. } => Some(adjustment.timestamp_ms),
        _ => None,
    }
}

#[derive(Default)]
pub(super) struct EffectIndex {
    pub(super) proofs: Vec<EffectProof>,
    pub(super) clocks: Vec<Option<i64>>,
    pub(super) by_seq: HashMap<u64, usize>,
    pub(super) latest: HashMap<String, usize>,
    pub(super) handles: HashMap<u64, String>,
    pub(super) poisoned: Option<String>,
}

impl EffectIndex {
    pub(super) fn note_imported(&mut self, legacy_id: &str) {
        self.handles
            .insert(handle_of(legacy_id), legacy_id.to_string());
    }

    pub(super) fn record(
        &mut self,
        op: &StoreOp,
        effect_seq: u64,
        data_seq: u64,
        digest: [u8; 32],
        rule: Option<&'static str>,
    ) {
        if self.poisoned.is_some() {
            return;
        }
        match effect_proofs_for_op(op, effect_seq, data_seq, digest, rule, &mut self.handles) {
            Ok(rows) => {
                let clock = op_clock_ms(op);
                for proof in rows {
                    let idx = self.proofs.len();
                    self.by_seq.entry(proof.effect_seq).or_insert(idx);
                    if proof.action != EffectAction::Edge {
                        let newer = self.latest.get(&proof.node_id).is_none_or(|&at| {
                            self.proofs
                                .get(at)
                                .is_none_or(|prior| prior.effect_seq <= proof.effect_seq)
                        });
                        if newer {
                            self.latest.insert(proof.node_id.clone(), idx);
                        }
                    }
                    self.proofs.push(proof);
                    self.clocks.push(clock);
                }
            }
            Err(StoreError::Verify(message)) => self.poisoned = Some(message),
            Err(other) => self.poisoned = Some(other.to_string()),
        }
    }

    pub(super) fn check(&self) -> Result<(), StoreError> {
        self.poisoned
            .as_ref()
            .map_or(Ok(()), |msg| Err(StoreError::Verify(msg.clone())))
    }
}

pub(crate) fn classify_write_payload(payload: &[u8]) -> WritePayload {
    if let Some(op) = decode_exact::<StoreOp>(payload) {
        WritePayload::StoreOp(op)
    } else if let Some(node) = migration_node(payload) {
        WritePayload::ImportedNode(node)
    } else {
        WritePayload::Neither
    }
}

pub(crate) fn classify_checkpoint_payload(payload: &[u8]) -> CheckpointPayload {
    if let Some(cp) = decode_exact::<Checkpoint>(payload)
        .filter(|cp| cp.magic == strata::kernel::checkpoint::MAGIC)
    {
        CheckpointPayload::Checkpoint(cp)
    } else if let Some(edge) = migration_edge(payload) {
        CheckpointPayload::ImportedEdge(edge)
    } else {
        CheckpointPayload::Neither
    }
}
