//! Strata journal for `intention` `action=graph`.

use chrono::{DateTime, Utc};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use strata::store::VALID_FOREVER_MS;
use vestige_core::intention_graph::{Command, IntentionGraph};

pub(crate) const SOURCE: &str = "intention_graph";

const JOURNAL_KIND: &str = "graph_journal";
const STATE_KIND: &str = "graph_state";
const RECORDED: &str = "recorded";
const MAX_GRAPH_BYTES: usize = 16 * 1024 * 1024;
const MAX_COMMAND_BYTES: usize = 128 * 1024;
const MAX_JOURNAL_ENTRIES: i64 = 20_000;

#[derive(Debug, Deserialize)]
struct JournalMeta {
    seq: i64,
    output_digest: String,
    state_digest: String,
    evaluated_at: String,
}

fn storage_error(error: impl std::fmt::Display) -> String {
    format!("Intention graph storage: {error}")
}

fn digest(value: &str) -> String {
    crate::capsule::hex(&Sha256::digest(value.as_bytes()))
}

fn validate_scope(scope: &str) -> Result<(), String> {
    if scope.is_empty()
        || scope.len() > 128
        || !scope
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"._-/:".contains(&c))
    {
        return Err(
            "scope must contain 1..128 ASCII letters, digits, '.', '_', '-', '/', or ':'".into(),
        );
    }
    Ok(())
}

fn require_memory_id(memory_id: &str) -> Result<(), String> {
    let mem = memory_id
        .strip_prefix("mem-")
        .is_some_and(|rest| rest.len() == 16 && rest.bytes().all(|b| b.is_ascii_hexdigit()));
    if mem || uuid::Uuid::parse_str(memory_id).is_ok() {
        Ok(())
    } else {
        Err("memory_id must be a mem- id or UUID".into())
    }
}

fn journal_id(scope: &str, seq: i64) -> String {
    format!("igj|{scope}|{seq:020}")
}

fn snapshot_id(scope: &str) -> String {
    format!("igs|{scope}")
}

fn graph_intention(
    id: String,
    scope: &str,
    now: DateTime<Utc>,
    content: String,
    trigger_type: &str,
    trigger_data: String,
) -> strata::store::IntentionRecord {
    strata::store::IntentionRecord {
        id,
        content,
        trigger_type: trigger_type.to_string(),
        trigger_data,
        priority: 0,
        status: RECORDED.to_string(),
        created_at_ms: now.timestamp_millis(),
        deadline_ms: None,
        fulfilled_at_ms: None,
        reminder_count: 0,
        last_reminded_at_ms: None,
        notes: None,
        tags: Vec::new(),
        related_memories: Vec::new(),
        snoozed_until_ms: None,
        source_type: SOURCE.to_string(),
        source_data: None,
        scope: Some(scope.to_string()),
    }
}

fn load_journal(
    store: &strata::store::StrataStore,
    scope: &str,
) -> Result<Vec<strata::store::IntentionRecord>, String> {
    let prefix = format!("igj|{scope}|");
    let mut rows: Vec<_> = store
        .intentions()
        .into_iter()
        .filter(|row| row.id.starts_with(&prefix))
        .collect();
    rows.sort_by(|left, right| left.id.cmp(&right.id));
    for (index, row) in rows.iter().enumerate() {
        let seq = i64::try_from(index).map_err(storage_error)? + 1;
        if row.id != journal_id(scope, seq)
            || row.source_type != SOURCE
            || row.trigger_type != JOURNAL_KIND
        {
            return Err("intention graph journal sequence is invalid".into());
        }
    }
    if i64::try_from(rows.len()).unwrap_or(i64::MAX) > MAX_JOURNAL_ENTRIES {
        return Err("intention graph journal sequence is invalid".into());
    }
    Ok(rows)
}

fn load_graph(store: &strata::store::StrataStore, scope: &str) -> Result<IntentionGraph, String> {
    let Some(row) = store.get_intention(&snapshot_id(scope)) else {
        return Ok(IntentionGraph::default());
    };
    if row.source_type != SOURCE || row.trigger_type != STATE_KIND {
        return Err("intention graph snapshot is not a recorded graph state".into());
    }
    serde_json::from_str(&row.content).map_err(storage_error)
}

fn refuse_credentials<'a>(texts: impl IntoIterator<Item = &'a str>) -> Result<(), String> {
    let kinds = crate::strata_memory::blocking_secrets_in(texts);
    if kinds.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "Refused to store probable credential(s): {kinds:?}. Secret bytes were not stored, logged, or returned."
        ))
    }
}

pub(crate) fn apply(
    store: &mut strata::store::StrataStore,
    scope: &str,
    command: Command,
    now: DateTime<Utc>,
) -> Result<Value, String> {
    validate_scope(scope)?;
    let command_json = serde_json::to_string(&command).map_err(storage_error)?;
    if command_json.len() > MAX_COMMAND_BYTES {
        return Err("intention graph command exceeds 128 KiB".into());
    }
    refuse_credentials([scope, command_json.as_str()])?;
    let prior = load_journal(store, scope)?;
    let mut graph = load_graph(store, scope)?;
    let before = serde_json::to_string(&graph).map_err(storage_error)?;
    let output = graph.apply(command, now)?;
    let after = serde_json::to_string(&graph).map_err(storage_error)?;
    if after.len() > MAX_GRAPH_BYTES {
        return Err("intention graph exceeds the 16 MiB local scope limit".into());
    }
    let mut committed_seq = None;
    if before != after {
        let seq = i64::try_from(prior.len()).map_err(storage_error)? + 1;
        if seq > MAX_JOURNAL_ENTRIES {
            return Err("intention graph journal limit reached; preserve this scope and create a new scope with reviewed plan definitions".into());
        }
        let output_json = serde_json::to_string(&output).map_err(storage_error)?;
        let meta = json!({
            "seq": seq,
            "output_digest": digest(&output_json),
            "state_digest": digest(&after),
            "evaluated_at": now.to_rfc3339(),
        });
        let journal = graph_intention(
            journal_id(scope, seq),
            scope,
            now,
            command_json,
            JOURNAL_KIND,
            meta.to_string(),
        );
        let snapshot = graph_intention(
            snapshot_id(scope),
            scope,
            now,
            after,
            STATE_KIND,
            json!({"updated_at": now.to_rfc3339()}).to_string(),
        );
        store
            .upsert_intentions(vec![journal, snapshot])
            .map_err(storage_error)?;
        committed_seq = Some(seq);
    }
    Ok(json!({
        "scope": scope,
        "journal_seq": committed_seq,
        "result": output,
        "boundary": "Local deterministic evaluation of supplied evidence; no external action or independent fact verification.",
    }))
}

pub(crate) fn replay(store: &strata::store::StrataStore, scope: &str) -> Result<Value, String> {
    validate_scope(scope)?;
    refuse_credentials([scope])?;
    let rows = load_journal(store, scope)?;
    let mut graph = IntentionGraph::default();
    let mut count = 0_i64;
    for row in &rows {
        count += 1;
        let meta: JournalMeta = serde_json::from_str(&row.trigger_data).map_err(storage_error)?;
        if meta.seq != count || meta.seq > MAX_JOURNAL_ENTRIES {
            return Err("intention graph journal sequence is invalid".into());
        }
        let command: Command = serde_json::from_str(&row.content).map_err(storage_error)?;
        let now = DateTime::parse_from_rfc3339(&meta.evaluated_at)
            .map_err(storage_error)?
            .with_timezone(&Utc);
        let output = graph.apply(command, now)?;
        let actual_output = digest(&serde_json::to_string(&output).map_err(storage_error)?);
        let actual_state = digest(&serde_json::to_string(&graph).map_err(storage_error)?);
        if actual_output != meta.output_digest || actual_state != meta.state_digest {
            return Err(format!(
                "intention graph replay diverged at sequence {count}"
            ));
        }
    }
    let replayed = serde_json::to_string(&graph).map_err(storage_error)?;
    match store.get_intention(&snapshot_id(scope)) {
        Some(row)
            if row.source_type != SOURCE
                || row.trigger_type != STATE_KIND
                || row.content != replayed =>
        {
            return Err("intention graph replay differs from the current snapshot".into());
        }
        None if count != 0 => {
            return Err("intention graph replay differs from the current snapshot".into());
        }
        _ => {}
    }
    Ok(json!({
        "scope": scope,
        "matched": true,
        "commands": count,
        "state_digest": digest(&replayed),
        "boundary": "Deterministic local replay, not proof of external facts, delivery, or cryptographic authenticity.",
    }))
}

pub(crate) fn memory_snapshot(
    store: &strata::store::StrataStore,
    scope: &str,
    memory_id: &str,
    now: DateTime<Utc>,
) -> Result<Value, String> {
    validate_scope(scope)?;
    refuse_credentials([scope])?;
    require_memory_id(memory_id)?;
    let now_ms = now.timestamp_millis();
    let value = store.get_node(memory_id).and_then(|record| {
        let rec_scope = record.scope.trim();
        let eff_scope = if rec_scope.is_empty() {
            "user"
        } else {
            rec_scope
        };
        let open = record.valid_until_ms == VALID_FOREVER_MS || record.valid_until_ms > now_ms;
        (eff_scope == scope
            && record.superseded_by.is_none()
            && record.valid_from_ms <= now_ms
            && open)
            .then(|| digest(&record.content))
    });
    Ok(json!({
        "source_key": format!("memory:{memory_id}"),
        "memory_id": memory_id,
        "value": value,
        "observed_at": now,
        "boundary": "Local scoped content commitment; not external fact verification.",
    }))
}
