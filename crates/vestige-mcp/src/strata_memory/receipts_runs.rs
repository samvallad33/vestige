use super::{
    AgentRunSummary, CoreIntention, DecayRisk, EffectAction, EffectProof, HashMap, IngestInput,
    MemoryTraceEvent, Receipt, SecretFinding, SecretPolicy, SourceKey, StorageError, StrataStore,
    WriteSource, hex32, json, map_store, mutation_kind, receipt_from_proof, receipt_id_for,
    retrievability_of, retrievable, scan_secrets,
};

pub(super) fn receipt_from_edge_batch(
    store: &StrataStore,
    proofs: &[EffectProof],
) -> Option<Receipt> {
    let mut receipt: Option<Receipt> = None;
    for proof in proofs {
        let trust = retrievability_of(store, &proof.node_id);
        let one = receipt_from_proof(proof, trust);
        if let Some(all) = receipt.as_mut() {
            if !all.retrieved.contains(&proof.node_id) {
                all.retrieved.push(proof.node_id.clone());
            }
            all.mutations.extend(one.mutations);
            if trust < all.trust_floor {
                all.trust_floor = trust;
                all.decay_risk = DecayRisk::from_trust_floor(trust);
            }
        } else {
            receipt = Some(one);
        }
    }
    receipt
}

pub(super) fn strata_receipt(store: &StrataStore, proof: &EffectProof) -> Receipt {
    receipt_from_proof(proof, retrievability_of(store, &proof.node_id))
}

pub(super) fn listed_memory_effect(store: &StrataStore, proof: &EffectProof) -> bool {
    let live = |id: &str| store.node_record(id).is_some_and(retrievable);
    match proof.action {
        EffectAction::Create
        | EffectAction::Rewrite
        | EffectAction::Edit
        | EffectAction::Review
        | EffectAction::Backfill => live(&proof.node_id),
        EffectAction::Edge => {
            live(&proof.node_id)
                && proof
                    .edge
                    .as_ref()
                    .is_none_or(|(target, _)| store.node_record(target).is_none_or(retrievable))
        }
        _ => false,
    }
}

pub(super) fn effect_memories<'a>(
    store: &StrataStore,
    proof: &'a EffectProof,
) -> [Option<&'a str>; 2] {
    let target = proof
        .edge
        .as_ref()
        .map(|(target, _)| target.as_str())
        .filter(|target| *target != proof.node_id && store.node_record(target).is_some());
    [Some(proof.node_id.as_str()), target]
}

pub(super) fn effect_clock_ms(store: &StrataStore, proof: &EffectProof, clock: Option<i64>) -> i64 {
    clock
        .or_else(|| {
            (proof.action == EffectAction::Edit)
                .then(|| store.node_record(&proof.node_id))
                .flatten()
                .map(|r| r.created_at_ms)
        })
        .unwrap_or(0)
}

pub(super) struct RunTally<'a> {
    pub(super) run_id: &'a str,
    pub(super) first_kind: &'static str,
    pub(super) events: i64,
    pub(super) started_at: i64,
    pub(super) last_at: i64,
}

#[derive(Clone, Copy)]
pub(super) enum RunSelection<'a> {
    Newest(usize),
    One(&'a str),
}

pub(super) fn tally_runs<'a>(
    store: &'a StrataStore,
    selection: RunSelection<'_>,
) -> Result<Vec<RunTally<'a>>, StorageError> {
    let mut order: Vec<&'a str> = Vec::new();
    let mut tallies: HashMap<&'a str, RunTally<'a>> = HashMap::new();
    for (proof, clock) in store.indexed_effects().map_err(map_store)?.rev() {
        if !listed_memory_effect(store, proof) {
            continue;
        }
        let at = effect_clock_ms(store, proof, clock);
        for id in effect_memories(store, proof).into_iter().flatten() {
            if !tallies.contains_key(id) {
                let admit = match selection {
                    RunSelection::Newest(limit) => order.len() < limit,
                    RunSelection::One(want) => id == want,
                };
                if !admit {
                    continue;
                }
                order.push(id);
                tallies.insert(
                    id,
                    RunTally {
                        run_id: id,
                        first_kind: mutation_kind(proof),
                        events: 0,
                        started_at: at,
                        last_at: at,
                    },
                );
            }
            if let Some(tally) = tallies.get_mut(id) {
                tally.first_kind = mutation_kind(proof);
                tally.events += 1;
                tally.started_at = tally.started_at.min(at);
                tally.last_at = tally.last_at.max(at);
            }
        }
    }
    Ok(order
        .into_iter()
        .filter_map(|id| tallies.remove(id))
        .collect())
}

pub(super) fn run_summary(tally: &RunTally<'_>) -> AgentRunSummary {
    AgentRunSummary {
        run_id: tally.run_id.to_string(),
        first_tool: Some(tally.first_kind.to_string()),
        event_count: tally.events,
        retrieved_count: 0,
        suppressed_count: 0,
        write_count: tally.events,
        veto_count: 0,
        started_at: tally.started_at,
        last_at: tally.last_at,
    }
}

pub(super) fn run_event(
    store: &StrataStore,
    run_id: &str,
    proof: &EffectProof,
    clock: Option<i64>,
) -> MemoryTraceEvent {
    let mut diff = json!({
        "receiptId": receipt_id_for(proof.effect_seq),
        "kind": mutation_kind(proof),
        "effectSeq": proof.effect_seq,
        "dataSeq": proof.data_seq,
        "digest": hex32(&proof.payload_digest),
    });
    if let Some(obj) = diff.as_object_mut() {
        if let Some(rating) = proof.rating {
            obj.insert("rating".to_string(), json!(rating));
        }
        if let Some((target, link_type)) = &proof.edge {
            obj.insert(
                "edge".to_string(),
                json!({ "target": target, "linkType": link_type }),
            );
        }
    }
    let connector = store
        .node_record(&proof.node_id)
        .and_then(|r| r.source.as_ref())
        .is_some_and(|k| !k.id.is_empty());
    MemoryTraceEvent::MemoryWrite {
        run_id: run_id.to_string(),
        id: proof.node_id.clone(),
        diff,
        source: if connector {
            WriteSource::Connector
        } else {
            WriteSource::Agent
        },
        at: effect_clock_ms(store, proof, clock),
    }
}

pub(super) fn blocking_secrets(text: &str) -> Vec<String> {
    scan_secrets(text)
        .into_iter()
        .filter(SecretFinding::blocks_ingestion)
        .map(|f| f.kind.to_string())
        .collect()
}

pub(crate) fn blocking_secrets_in<'a>(texts: impl IntoIterator<Item = &'a str>) -> Vec<String> {
    let mut kinds: Vec<String> = Vec::new();
    for text in texts {
        for kind in blocking_secrets(text) {
            if !kinds.contains(&kind) {
                kinds.push(kind);
            }
        }
    }
    kinds
}

pub(super) fn check_no_secrets<'a>(
    texts: impl IntoIterator<Item = &'a str>,
) -> Result<(), StorageError> {
    let kinds = blocking_secrets_in(texts);
    if kinds.is_empty() {
        Ok(())
    } else {
        Err(StorageError::SecretDetected { kinds })
    }
}

pub(super) fn gate_ingest(
    input: &IngestInput,
    scope: &str,
    policy: SecretPolicy,
) -> Result<(), StorageError> {
    let mut texts = vec![scope];
    if policy != SecretPolicy::AllowExplicitly {
        texts.extend([input.content.as_str(), input.node_type.as_str()]);
        texts.extend(input.tags.iter().map(String::as_str));
        texts.extend(input.source.as_deref());
        if let Some(env) = input.source_envelope.as_ref() {
            texts.extend(env.source_system.as_deref());
            texts.extend(env.source_id.as_deref());
            texts.extend(env.source_project.as_deref());
        }
    }
    check_no_secrets(texts)
}

pub(super) fn gate_intention(i: &CoreIntention) -> Result<(), StorageError> {
    let mut texts = vec![i.content.as_str(), i.trigger_data.as_str()];
    texts.extend(i.notes.as_deref());
    texts.extend(i.source_data.as_deref());
    texts.extend(i.scope.as_deref());
    texts.extend(i.tags.iter().map(String::as_str));
    check_no_secrets(texts)
}

pub(super) fn nonempty(value: Option<&str>) -> Option<&str> {
    value.filter(|text| !text.is_empty())
}

pub(super) fn store_provenance(input: &IngestInput) -> (Option<SourceKey>, Option<i64>) {
    let envelope = input.source_envelope.as_ref();
    let updated = envelope.and_then(|e| e.source_updated_at.map(|t| t.timestamp_millis()));
    if let Some(env) = envelope
        && let (Some(system), Some(id)) = (
            nonempty(env.source_system.as_deref()),
            nonempty(env.source_id.as_deref()),
        )
    {
        return (
            Some(SourceKey {
                system: system.to_string(),
                project: env.source_project.clone().unwrap_or_default(),
                id: id.to_string(),
            }),
            updated,
        );
    }
    let content_digest = strata::store::canonical::canonical_hash_hex(&input.content);
    let system = if let Some(label) = nonempty(input.source.as_deref()) {
        label.to_string()
    } else {
        let kind = input.node_type.trim();
        format!("vestige:{}", if kind.is_empty() { "fact" } else { kind })
    };
    (
        Some(SourceKey {
            system,
            project: String::new(),
            id: content_digest,
        }),
        updated,
    )
}
