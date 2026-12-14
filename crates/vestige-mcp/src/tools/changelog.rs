//! Memory Changelog Tool — per-memory and system-wide audit trail.

use std::sync::Arc;

use chrono::{DateTime, Utc};
use serde::Deserialize;
use serde_json::{Value, json};
use uuid::Uuid;
use vestige_core::Storage;

const PER_MEMORY_OPERATION_WINDOW: usize = 1000;

pub fn schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "memory_id": {
                "type": "string",
                "description": "Scope to a single memory's audit trail. If omitted, returns system-wide changelog."
            },
            "start": {
                "type": "string",
                "description": "Start of time range (ISO 8601). Only used in system-wide mode."
            },
            "end": {
                "type": "string",
                "description": "End of time range (ISO 8601). Only used in system-wide mode."
            },
            "limit": {
                "type": "integer",
                "description": "Maximum number of entries (default: 20, max: 100)",
                "default": 20,
                "minimum": 1,
                "maximum": 100
            }
        }
    })
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ChangelogArgs {
    #[serde(alias = "memory_id")]
    memory_id: Option<String>,
    start: Option<String>,
    end: Option<String>,
    limit: Option<i32>,
}

fn parse_iso_bound(raw: Option<&str>, field: &str) -> Result<Option<DateTime<Utc>>, String> {
    match raw {
        Some(s) if !s.is_empty() => DateTime::parse_from_rfc3339(s)
            .map(|dt| Some(dt.with_timezone(&Utc)))
            .map_err(|e| {
                format!(
                    "Invalid {field} timestamp {s:?}: {e}. Use ISO-8601 / RFC-3339 (e.g. 2026-04-19T12:00:00Z)."
                )
            }),
        _ => Ok(None),
    }
}

#[allow(
    clippy::unused_async,
    reason = "MCP tool entrypoint keeps async signature for uniform dispatch"
)]
pub async fn execute(storage: &Arc<Storage>, args: Option<Value>) -> Result<Value, String> {
    let args: ChangelogArgs = match args {
        Some(v) => serde_json::from_value(v).map_err(|e| format!("Invalid arguments: {e}"))?,
        None => ChangelogArgs::default(),
    };

    let limit = args.limit.unwrap_or(20).clamp(1, 100);
    let start_ts = parse_iso_bound(args.start.as_deref(), "start")?;
    let end_ts = parse_iso_bound(args.end.as_deref(), "end")?;

    if let Some(ref memory_id) = args.memory_id {
        execute_per_memory(storage, memory_id, limit)
    } else {
        execute_system_wide(storage, limit, start_ts, end_ts)
    }
}

fn execute_per_memory(
    storage: &Arc<Storage>,
    memory_id: &str,
    limit: i32,
) -> Result<Value, String> {
    if Uuid::parse_str(memory_id).is_err() && !super::review::is_strata_memory_id(memory_id) {
        return Err(format!(
            "Invalid memory_id '{memory_id}'. Must be a memory id (mem- followed by 16 hex characters) or a UUID."
        ));
    }

    let node = storage
        .get_node(memory_id)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("Memory '{memory_id}' not found."))?;

    let formatted_transitions: Vec<Value> = storage
        .get_state_transitions(memory_id, limit)
        .map_err(|e| e.to_string())?
        .into_iter()
        .map(|t| {
            json!({
                "fromState": t.from_state,
                "toState": t.to_state,
                "reasonType": t.reason_type,
                "reasonData": t.reason_data,
                "timestamp": t.timestamp.to_rfc3339(),
            })
        })
        .collect();

    let operations: Vec<Value> = storage
        .list_merge_operations(PER_MEMORY_OPERATION_WINDOW)
        .unwrap_or_default()
        .into_iter()
        .filter(|op| {
            op.survivor_id.as_deref() == Some(memory_id)
                || op.affected_ids.iter().any(|id| id == memory_id)
        })
        .take(usize::try_from(limit).unwrap_or(0))
        .map(|op| {
            json!({
                "operationId": op.id,
                "opType": op.op_type,
                "status": op.status,
                "timestamp": op.created_at,
                "revertedAt": op.reverted_at,
                "reason": op.reason,
            })
        })
        .collect();

    Ok(json!({
        "tool": "memory_changelog",
        "mode": "per_memory",
        "memoryId": memory_id,
        "memoryContent": node.content,
        "memoryType": node.node_type,
        "currentRetention": node.retention_strength,
        "totalTransitions": formatted_transitions.len(),
        "transitions": formatted_transitions,
        "totalOperations": operations.len(),
        "operations": operations,
    }))
}

fn execute_system_wide(
    storage: &Arc<Storage>,
    limit: i32,
    start: Option<DateTime<Utc>>,
    end: Option<DateTime<Utc>>,
) -> Result<Value, String> {
    let fetch_limit = if start.is_some() || end.is_some() {
        limit.saturating_mul(4)
    } else {
        limit
    };

    let consolidations = storage
        .get_consolidation_history(fetch_limit)
        .map_err(|e| e.to_string())?;
    let transitions = storage
        .get_recent_state_transitions(fetch_limit)
        .map_err(|e| e.to_string())?;
    let dreams = storage.get_dream_history(fetch_limit).unwrap_or_default();
    let operations = storage
        .list_merge_operations(usize::try_from(fetch_limit).unwrap_or(0))
        .unwrap_or_default();

    let mut events: Vec<(DateTime<Utc>, Value)> = Vec::new();
    for c in consolidations {
        events.push((
            c.completed_at,
            json!({
                "type": "consolidation",
                "timestamp": c.completed_at.to_rfc3339(),
                "durationMs": c.duration_ms,
                "memoriesReplayed": c.memories_replayed,
                "connectionFound": c.connections_found,
                "connectionsStrengthened": c.connections_strengthened,
                "connectionsPruned": c.connections_pruned,
                "insightsGenerated": c.insights_generated,
            }),
        ));
    }
    for t in transitions {
        events.push((
            t.timestamp,
            json!({
                "type": "state_transition",
                "timestamp": t.timestamp.to_rfc3339(),
                "memoryId": t.memory_id,
                "fromState": t.from_state,
                "toState": t.to_state,
                "reasonType": t.reason_type,
                "reasonData": t.reason_data,
            }),
        ));
    }
    for d in dreams {
        events.push((
            d.dreamed_at,
            json!({
                "type": "dream",
                "timestamp": d.dreamed_at.to_rfc3339(),
                "durationMs": d.duration_ms,
                "memoriesReplayed": d.memories_replayed,
                "connectionFound": d.connections_found,
                "insightsGenerated": d.insights_generated,
            }),
        ));
    }
    for op in operations {
        let Ok(ts) = DateTime::parse_from_rfc3339(&op.created_at).map(|dt| dt.with_timezone(&Utc))
        else {
            continue;
        };
        let preview: Vec<&str> = op.affected_ids.iter().take(5).map(String::as_str).collect();
        events.push((
            ts,
            json!({
                "type": "merge_operation",
                "timestamp": ts.to_rfc3339(),
                "operationId": op.id,
                "opType": op.op_type,
                "status": op.status,
                "survivorId": op.survivor_id,
                "affectedCount": op.affected_ids.len(),
                "affectedIdsPreview": preview,
                "revertedAt": op.reverted_at,
                "reason": op.reason,
            }),
        ));
    }

    if start.is_some() || end.is_some() {
        events.retain(|(ts, _)| start.is_none_or(|s| *ts >= s) && end.is_none_or(|e| *ts <= e));
    }
    events.sort_by_key(|b| std::cmp::Reverse(b.0));
    events.truncate(usize::try_from(limit).unwrap_or(0));

    let formatted_events: Vec<Value> = events.into_iter().map(|(_, v)| v).collect();
    Ok(json!({
        "tool": "memory_changelog",
        "mode": "system_wide",
        "totalEvents": formatted_events.len(),
        "events": formatted_events,
        "filter": {
            "start": start.map(|s| s.to_rfc3339()),
            "end": end.map(|e| e.to_rfc3339()),
        },
    }))
}
