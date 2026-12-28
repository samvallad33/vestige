use super::{
    AdmissionContext, AnchorRecord, AnchorStatus, CodeAnchor, CoreIntention, DateTime,
    MemoryStoreError, NodeRecord, RetireReceipt, SourceKey, StorageError, StoreError,
    StoreIngestInput, StoreIntention, StrataStore, Utc,
};

pub(super) fn map_store(err: StoreError) -> StorageError {
    match err {
        StoreError::Denied { propose_seq } => {
            StorageError::Init(format!("gate_denied: propose_seq {propose_seq}"))
        }
        StoreError::Held { propose_seq } => {
            StorageError::Init(format!("gate_held: propose_seq {propose_seq}"))
        }
        StoreError::NotFound(msg) => StorageError::NotFound(msg),
        StoreError::InvalidInput(msg) => StorageError::Init(msg),
        StoreError::Io(err) => StorageError::Io(err),
        other => StorageError::Database(other.to_string()),
    }
}

pub(super) fn similarity(op: &str) -> StorageError {
    StorageError::Refused(format!(
        "similarity_disabled: {op}: embeddings, cosine, BM25, FTS, Jaccard, and keyword or name matching are not Strata operations; pass an exact handle"
    ))
}

pub fn withheld_message(what: &str) -> String {
    format!(
        "unavailable_in_4_0: {what} is withheld on Strata in Vestige 4.0. The log is append-only, so it can hide a memory but cannot erase its bytes yet, and this call must not claim erasure. Use memory with action='demote' to lower a memory's retrieval strength."
    )
}

pub(super) fn withheld(what: &str) -> StorageError {
    StorageError::Refused(withheld_message(what))
}

pub(super) fn pending(op: &str) -> StorageError {
    StorageError::Refused(format!(
        "pending_strata: {op} is not admitted on the Strata log yet"
    ))
}

pub(super) fn projection_scope(scope: &str) -> Result<&str, StorageError> {
    if scope.is_empty()
        || scope.len() > 200
        || scope.chars().any(char::is_control)
        || scope.trim().is_empty()
    {
        return Err(StorageError::InvalidScope(
            "expected a non-empty identifier of at most 200 visible characters".into(),
        ));
    }
    Ok(scope)
}

pub(super) fn projection_durable(record: &NodeRecord) -> bool {
    matches!(record.node_type.as_str(), "decision" | "pattern")
        || (matches!(record.node_type.as_str(), "fact" | "note")
            && record.tags.iter().any(|t| {
                matches!(
                    t.to_ascii_lowercase().as_str(),
                    "rule" | "preference" | "convention"
                )
            }))
}

pub(super) fn projection_rank(node_type: &str) -> u8 {
    match node_type {
        "decision" => 0,
        "pattern" => 1,
        _ => 2,
    }
}

pub(super) fn sim_async(op: &str) -> MemoryStoreError {
    MemoryStoreError::Refused(similarity(op).to_string())
}

pub(super) fn pending_async(op: &str) -> MemoryStoreError {
    MemoryStoreError::Refused(pending(op).to_string())
}

pub(super) fn dt_ms(ms: i64) -> Result<DateTime<Utc>, StorageError> {
    DateTime::from_timestamp_millis(ms)
        .ok_or_else(|| StorageError::Init(format!("intention timestamp {ms} is out of range")))
}

pub(super) fn dt_ms_opt(ms: Option<i64>) -> Result<Option<DateTime<Utc>>, StorageError> {
    ms.map(dt_ms).transpose()
}

pub(super) fn stored_intention(i: &CoreIntention) -> StoreIntention {
    StoreIntention {
        id: i.id.clone(),
        content: i.content.clone(),
        trigger_type: i.trigger_type.clone(),
        trigger_data: i.trigger_data.clone(),
        priority: i.priority,
        status: i.status.clone(),
        created_at_ms: i.created_at.timestamp_millis(),
        deadline_ms: i.deadline.map(|t| t.timestamp_millis()),
        fulfilled_at_ms: i.fulfilled_at.map(|t| t.timestamp_millis()),
        reminder_count: i.reminder_count,
        last_reminded_at_ms: i.last_reminded_at.map(|t| t.timestamp_millis()),
        notes: i.notes.clone(),
        tags: i.tags.clone(),
        related_memories: i.related_memories.clone(),
        snoozed_until_ms: i.snoozed_until.map(|t| t.timestamp_millis()),
        source_type: i.source_type.clone(),
        source_data: i.source_data.clone(),
        scope: i.scope.clone(),
    }
}

pub(super) fn core_intention(r: &StoreIntention) -> Result<CoreIntention, StorageError> {
    Ok(CoreIntention {
        id: r.id.clone(),
        content: r.content.clone(),
        trigger_type: r.trigger_type.clone(),
        trigger_data: r.trigger_data.clone(),
        priority: r.priority,
        status: r.status.clone(),
        created_at: dt_ms(r.created_at_ms)?,
        deadline: dt_ms_opt(r.deadline_ms)?,
        fulfilled_at: dt_ms_opt(r.fulfilled_at_ms)?,
        reminder_count: r.reminder_count,
        last_reminded_at: dt_ms_opt(r.last_reminded_at_ms)?,
        notes: r.notes.clone(),
        tags: r.tags.clone(),
        related_memories: r.related_memories.clone(),
        snoozed_until: dt_ms_opt(r.snoozed_until_ms)?,
        source_type: r.source_type.clone(),
        source_data: r.source_data.clone(),
        scope: r.scope.clone(),
    })
}

pub(super) fn stored_anchor(a: &CodeAnchor) -> AnchorRecord {
    AnchorRecord {
        id: a.id.clone(),
        node_id: a.node_id.clone(),
        file_path: a.file_path.clone(),
        symbol: a.symbol.clone(),
        symbol_kind: a.symbol_kind.clone(),
        start_line: a.start_line,
        end_line: a.end_line,
        span_lines: a.span_lines,
        content_hash: a.content_hash.clone(),
        captured_at_ms: a.captured_at.timestamp_millis(),
        last_verified_at_ms: a.last_verified_at.map(|at| at.timestamp_millis()),
        last_status: a.last_status.map(|s| s.as_str().to_string()),
    }
}

pub(super) fn core_anchor(r: &AnchorRecord) -> CodeAnchor {
    CodeAnchor {
        id: r.id.clone(),
        node_id: r.node_id.clone(),
        file_path: r.file_path.clone(),
        symbol: r.symbol.clone(),
        symbol_kind: r.symbol_kind.clone(),
        start_line: r.start_line,
        end_line: r.end_line,
        span_lines: r.span_lines,
        content_hash: r.content_hash.clone(),
        captured_at: ms_to_dt(r.captured_at_ms),
        last_verified_at: r.last_verified_at_ms.map(ms_to_dt),
        last_status: r
            .last_status
            .as_deref()
            .and_then(AnchorStatus::parse_status),
    }
}

pub(super) fn is_prospective(row: &CoreIntention) -> bool {
    row.source_type != crate::intention_graph_log::SOURCE
}

pub(super) fn sort_intentions(mut rows: Vec<CoreIntention>) -> Vec<CoreIntention> {
    rows.sort_by(|a, b| {
        b.priority
            .cmp(&a.priority)
            .then(a.created_at.cmp(&b.created_at))
            .then(a.id.cmp(&b.id))
    });
    rows
}

pub(super) fn retire_live(
    store: &mut StrataStore,
    id: &str,
    rule: &'static str,
    confirm: bool,
) -> Result<RetireReceipt, StorageError> {
    let Some(record) = store.get_node(id) else {
        return Err(StorageError::NotFound(id.to_string()));
    };
    if !record.is_live() {
        return Err(StorageError::NotFound(format!("{id} is already retired")));
    }
    let scope = record.scope;
    let anchor = store
        .ingest_in_scope(
            StoreIngestInput {
                content: ".".into(),
                source: Some(SourceKey {
                    system: "system:retire-anchor".into(),
                    project: scope.clone(),
                    id: id.to_string(),
                }),
                source_updated_at_ms: None,
                node_type: "fact".into(),
                tags: Vec::new(),
                created_at_ms: Some(0),
                valid_from_ms: None,
                valid_until_ms: None,
            },
            &scope,
        )
        .map_err(map_store)?;
    let ctx = AdmissionContext {
        rule_id: Some(rule.to_string()),
        confirm,
        human_confirmed: false,
    };
    let receipt = store.retire(id, &anchor, &ctx).map_err(map_store)?;
    if receipt.rule_id != Some(rule) {
        return Err(StorageError::Init(format!(
            "{rule} retire was not admitted under {rule}"
        )));
    }
    store.retire(&anchor, id, &ctx).map_err(map_store)?;
    Ok(receipt)
}

pub(super) fn is_mem_id(id: &str) -> bool {
    id.strip_prefix("mem-")
        .is_some_and(|rest| rest.len() == 16 && rest.bytes().all(|b| b.is_ascii_hexdigit()))
}

pub(super) fn is_memory_id(id: &str) -> bool {
    uuid::Uuid::parse_str(id).is_ok() || is_mem_id(id)
}

pub(super) fn normalize_scope(scope: &str) -> Result<&str, StorageError> {
    let normalized = scope.trim();
    if normalized.is_empty() || normalized.len() > 200 || normalized.chars().any(char::is_control) {
        return Err(StorageError::InvalidScope(
            "expected a non-empty identifier of at most 200 visible characters".into(),
        ));
    }
    Ok(normalized)
}

pub(super) fn ms_to_dt(ms: i64) -> DateTime<Utc> {
    DateTime::from_timestamp_millis(ms).unwrap_or(DateTime::UNIX_EPOCH)
}
