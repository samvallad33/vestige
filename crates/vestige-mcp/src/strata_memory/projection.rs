use super::{
    BTreeSet, ConnectionRecord, DateTime, IngestInput, KnowledgeNode, NodeRecord, Refold,
    SourceEnvelope, StorageError, StoreIngestInput, StrataStore, Utc, VALID_FOREVER_MS,
    VestigeEdge, f64_to_i64_clamped, i64_to_f64, is_memory_id, ms_to_dt, parse_receipt_seq, q32,
    retrievability_of, store_provenance, u64_to_f64,
};

pub(super) fn to_store_input(input: &IngestInput) -> StoreIngestInput {
    let (source, source_updated_at_ms) = store_provenance(input);
    StoreIngestInput {
        content: input.content.clone(),
        source,
        source_updated_at_ms,
        node_type: input.node_type.clone(),
        tags: input.tags.clone(),
        created_at_ms: Some(Utc::now().timestamp_millis()),
        valid_from_ms: input.valid_from.map(|t| t.timestamp_millis()),
        valid_until_ms: input.valid_until.map(|t| t.timestamp_millis()),
    }
}

pub(super) fn bjork_storage_strength(stability: f64, reps: i32, retrieval: f64) -> f64 {
    let stability = if stability.is_finite() {
        stability.max(0.0)
    } else {
        0.0
    };
    let reps = f64::from(reps.max(0));
    let retrieval = if retrieval.is_finite() {
        retrieval.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let encoded = 1.0 - (-(stability / 30.0 + reps / 8.0)).exp();
    if encoded.is_finite() {
        encoded.max(retrieval).clamp(0.0, 1.0)
    } else {
        retrieval
    }
}

pub(super) fn project_node(store: &StrataStore, record: &NodeRecord) -> KnowledgeNode {
    let card = store.card_state(&record.id);
    let retrieval = retrievability_of(store, &record.id);
    let created = ms_to_dt(record.created_at_ms);
    let mut node = KnowledgeNode::default();
    node.id.clone_from(&record.id);
    node.content.clone_from(&record.content);
    node.node_type.clone_from(&record.node_type);
    node.created_at = created;
    node.updated_at = created;
    node.last_accessed = created;
    if card.is_some()
        && let Some(reviewed_ms) = store.reviewed_at_ms(&record.id)
        && reviewed_ms > record.created_at_ms
    {
        let reviewed = ms_to_dt(reviewed_ms);
        node.updated_at = reviewed;
        node.last_accessed = reviewed;
    }
    node.tags.clone_from(&record.tags);
    node.valid_from = Some(ms_to_dt(record.valid_from_ms));
    node.valid_until =
        (record.valid_until_ms != VALID_FOREVER_MS).then(|| ms_to_dt(record.valid_until_ms));
    let stability = card.as_ref().map_or(0.0, |c| q32(c.stability_q));
    let reps = card
        .as_ref()
        .map_or(0, |c| i32::try_from(c.review_count).unwrap_or(i32::MAX));
    node.stability = stability;
    node.difficulty = card.as_ref().map_or(0.0, |c| q32(c.difficulty_q));
    node.reps = reps;
    node.lapses = card
        .as_ref()
        .map_or(0, |c| i32::try_from(c.lapse_count).unwrap_or(i32::MAX));
    node.retrieval_strength = retrieval;
    node.retention_strength = retrieval;
    node.storage_strength = bjork_storage_strength(stability, reps, retrieval);
    node.has_embedding = Some(false);
    apply_store_provenance(&mut node, record);
    node
}

pub(super) fn envelope_with(
    system: Option<String>,
    project: Option<String>,
    id: Option<String>,
    updated: Option<DateTime<Utc>>,
) -> SourceEnvelope {
    let mut env = SourceEnvelope::default();
    env.source_system = system;
    env.source_project = project;
    env.source_id = id;
    env.source_updated_at = updated;
    env
}

pub(super) fn apply_store_provenance(node: &mut KnowledgeNode, record: &NodeRecord) {
    let updated = record
        .source_updated_at_ms
        .and_then(DateTime::from_timestamp_millis);
    let Some(key) = &record.source else {
        if updated.is_some() {
            node.source_envelope = Some(envelope_with(None, None, None, updated));
        }
        return;
    };
    if key.id.is_empty() && key.project.is_empty() {
        node.source = Some(key.system.clone());
        if updated.is_some() {
            node.source_envelope = Some(envelope_with(None, None, None, updated));
        }
        return;
    }
    if key.project.is_empty()
        && !key.system.starts_with("vestige:")
        && key.id == strata::store::canonical::canonical_hash_hex(&record.content)
    {
        node.source = Some(key.system.clone());
    }
    node.source_envelope = Some(envelope_with(
        Some(key.system.clone()),
        (!key.project.is_empty()).then(|| key.project.clone()),
        (!key.id.is_empty()).then(|| key.id.clone()),
        updated,
    ));
}

pub(super) fn retrievable(record: &NodeRecord) -> bool {
    record.superseded_by.is_none()
}

pub(super) fn node_lookup_hidden(store: &StrataStore, key: &str) -> bool {
    parse_receipt_seq(key).is_none()
        && store.get_intention(key).is_none()
        && !store.node_record(key).is_some_and(retrievable)
}

pub(super) fn endpoint_retired(store: &StrataStore, id: &str) -> bool {
    store
        .node_record(id)
        .is_some_and(|r| r.superseded_by.is_some())
}

pub(super) fn edge_visible(store: &StrataStore, edge: &ConnectionRecord) -> bool {
    !endpoint_retired(store, &edge.source_id) && !endpoint_retired(store, &edge.target_id)
}

pub(super) fn whole_days_since(created_at_ms: i64, now_ms: i64) -> i64 {
    now_ms.saturating_sub(created_at_ms) / 86_400_000
}

pub(super) fn anchor_coverage_pct(anchored: u64, total: u64) -> f64 {
    if total == 0 {
        0.0
    } else {
        ((u64_to_f64(anchored) / u64_to_f64(total)) * 10_000.0).round() / 100.0
    }
}

pub(super) fn code_anchored(
    store: &StrataStore,
    record: &NodeRecord,
    linked: &BTreeSet<String>,
) -> bool {
    record
        .tags
        .iter()
        .any(|t| t.starts_with("file:") || t.starts_with("symbol:"))
        || linked.contains(&record.id)
        || !store.anchors_for(&record.id).is_empty()
}

pub(super) fn is_git_commit_node(record: &NodeRecord) -> bool {
    record.node_type == "commit"
        || record.source.as_ref().is_some_and(|s| s.system == "git")
        || record
            .tags
            .iter()
            .any(|t| t == "git-commit" || t.starts_with("commit:"))
}

pub(super) fn hygiene_access(store: &StrataStore, record: &NodeRecord) -> (bool, bool) {
    let Some(card) = store.card_state(&record.id) else {
        return (false, true);
    };
    if card.review_count > 1 {
        return (false, false);
    }
    let window_ms = vestige_core::ACCESS_LOG_RETENTION_DAYS.saturating_mul(86_400_000);
    if Utc::now()
        .timestamp_millis()
        .saturating_sub(record.created_at_ms)
        <= window_ms
    {
        (true, false)
    } else {
        (false, true)
    }
}

pub(super) fn project_edge(edge: &ConnectionRecord) -> VestigeEdge {
    let created = ms_to_dt(edge.created_at_ms);
    VestigeEdge {
        source_id: edge.source_id.clone(),
        target_id: edge.target_id.clone(),
        strength: i64_to_f64(edge.strength_milli) / 1000.0,
        link_type: edge.link_type.clone(),
        created_at: created,
        last_activated: created,
        activation_count: i32::try_from(edge.activation_count).unwrap_or(i32::MAX),
    }
}

pub(super) fn to_strata_edge(edge: &VestigeEdge) -> ConnectionRecord {
    ConnectionRecord {
        source_id: edge.source_id.clone(),
        target_id: edge.target_id.clone(),
        strength_milli: f64_to_i64_clamped(edge.strength * 1000.0),
        link_type: edge.link_type.clone(),
        meta_sha: None,
        created_at_ms: edge.created_at.timestamp_millis(),
        activation_count: i64::from(edge.activation_count),
    }
}

pub(super) fn page_bounds(
    limit: usize,
    after: Option<&str>,
    budget_ms: u64,
) -> Result<(), StorageError> {
    if !(1..=1000).contains(&limit) || !(1..=10_000).contains(&budget_ms) {
        return Err(StorageError::Init(
            "batchSize must be 1..1000 and budgetMs 1..10000".into(),
        ));
    }
    if after.is_some_and(|id| !is_memory_id(id)) {
        return Err(StorageError::Init("after must be a memory id".into()));
    }
    Ok(())
}

pub(super) fn retention_bucket(value: f64) -> &'static str {
    if value < 0.0 {
        "below0"
    } else if value < 0.2 {
        "0-20%"
    } else if value < 0.4 {
        "20-40%"
    } else if value < 0.6 {
        "40-60%"
    } else if value < 0.8 {
        "60-80%"
    } else if value <= 1.0 {
        "80-100%"
    } else {
        "above100%"
    }
}

pub(super) fn in_scope<'a>(nodes: &'a [NodeRecord], scope: Option<&str>) -> Vec<&'a NodeRecord> {
    nodes
        .iter()
        .filter(|n| scope.is_none_or(|s| n.scope == s))
        .collect()
}

pub(super) fn seed_replay_mismatches(
    store: &StrataStore,
    folded: &Refold,
) -> ([u8; 32], Vec<String>) {
    let mut mismatches = Vec::new();
    let live_digest = store.state_digest();
    if live_digest != folded.state_digest {
        mismatches.push("state_digest".to_string());
    }
    if store.mesh_digest() != folded.mesh_digest {
        mismatches.push("mesh_digest".to_string());
    }
    (live_digest, mismatches)
}

pub(super) fn finalize_replay_mismatches(
    folded: &Refold,
    mut mismatches: Vec<String>,
) -> Vec<String> {
    mismatches.extend(folded.gate_mismatches.iter().cloned());
    mismatches.extend(folded.gaps.iter().cloned());
    mismatches.sort();
    mismatches.dedup();
    mismatches
}
