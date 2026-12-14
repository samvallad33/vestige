//! Merge / Supersede control tools (`merge_candidates`, `plan_merge`, `plan_supersede`, `apply_plan`, `merge_undo`, `protect`, `merge_policy`).

use std::sync::Arc;

use serde_json::{Value, json};
use vestige_core::Storage;

const MERGE_PLANNING_UNAVAILABLE: &str = "embeddings_unavailable: merge planning needs the embedding runtime, which this build does not ship. dedup action='scan' lists exact duplicates (duplicateClusters).";

pub fn merge_candidates_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "limit": {
                "type": "integer",
                "description": "Max candidate clusters to return (default 20).",
                "default": 20, "minimum": 1, "maximum": 100
            },
            "tags": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional: only consider memories with these tags (ANY match)."
            }
        }
    })
}

pub fn plan_merge_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "member_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "IDs of the memories to merge (>= 2). The survivor is kept; the rest are bitemporally invalidated (kept for audit)."
            },
            "survivor_id": {
                "type": "string",
                "description": "Optional: which member to keep. Defaults to the highest-retention member."
            }
        },
        "required": ["member_ids"]
    })
}

pub fn plan_supersede_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "old_id": {"type": "string", "description": "Memory being superseded (kept, marked invalid)."},
            "new_id": {"type": "string", "description": "Memory that supersedes the old one."}
        },
        "required": ["old_id", "new_id"]
    })
}

pub fn apply_plan_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "plan_id": {"type": "string", "description": "ID of a plan produced by plan_merge / plan_supersede."},
            "confirm": {
                "type": "boolean",
                "description": "Required true for 'possible'/'non_match' plans. 'match' plans apply only if the policy has auto_apply=true, else confirm is required too.",
                "default": false
            }
        },
        "required": ["plan_id"]
    })
}

pub fn merge_undo_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "operation_id": {
                "type": "string",
                "description": "ID of the merge/supersede or tag rename/merge operation to reverse. Omit to list recent mixed reflog entries plus a dedicated tagOperations list that cannot be buried by merge activity."
            },
            "confirm": {
                "type": "boolean",
                "description": "Required true to undo a logged write on the Strata backend: the undo changes which version of a memory reads return and cannot itself be undone.",
                "default": false
            }
        }
    })
}

pub fn protect_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "id": {"type": "string", "description": "Memory id to protect/unprotect."},
            "protected": {
                "type": "boolean",
                "description": "true to pin (block auto-merge/supersede/forget), false to unpin. Default true.",
                "default": true
            }
        },
        "required": ["id"]
    })
}

pub fn merge_policy_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "match_threshold": {
                "type": "number",
                "description": "Score >= this => 'match' (auto-merge eligible). 0-1.",
                "minimum": 0.0, "maximum": 1.0
            },
            "possible_threshold": {
                "type": "number",
                "description": "Score in [possible, match) => 'possible' (review). Below => not offered. 0-1.",
                "minimum": 0.0, "maximum": 1.0
            },
            "auto_apply": {
                "type": "boolean",
                "description": "Allow 'match'-class plans to apply without confirm. Default false (review-first)."
            }
        }
    })
}

#[allow(
    clippy::unused_async,
    reason = "MCP tool entrypoint keeps async signature for uniform dispatch"
)]
pub async fn execute(
    storage: &Arc<Storage>,
    tool: &str,
    args: Option<Value>,
) -> Result<Value, String> {
    let args_ref = args.as_ref();
    match tool {
        "merge_candidates" => Ok(super::unavailable::part(
            super::unavailable::EMBEDDINGS_UNAVAILABLE,
            "merge candidates are scored by similarity, which this build does not ship; exact duplicates are listed under duplicateClusters",
        )),
        "plan_merge" | "plan_supersede" | "apply_plan" => Err(MERGE_PLANNING_UNAVAILABLE.into()),
        "merge_undo" => merge_undo(storage, args_ref),
        "protect" => protect(storage, args_ref),
        "merge_policy" => merge_policy(storage, args_ref),
        other => Err(format!("unknown merge tool: {other}")),
    }
}

fn obj(args: Option<&Value>) -> serde_json::Map<String, Value> {
    args.and_then(|v| v.as_object().cloned())
        .unwrap_or_default()
}

fn merge_undo(storage: &Arc<Storage>, args: Option<&Value>) -> Result<Value, String> {
    let a = obj(args);
    if let Some(op_id) = a.get("operation_id").and_then(Value::as_str) {
        let original = storage
            .get_merge_operation(op_id)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| format!("operation {op_id} not found"))?;
        if matches!(original.op_type.as_str(), "tag_rename" | "tag_merge") {
            let op = storage
                .undo_tag_mutation(op_id)
                .map_err(|e| e.to_string())?;
            return Ok(json!({
                "undoOperationId": op.id,
                "revertedOperationId": op.reverts_op_id,
                "status": "reverted",
                "affectedIds": op.affected_ids,
                "reason": op.reason,
                "note": "The exact prior tag arrays were restored atomically. Undo refuses if any affected memory's tags changed after the original operation."
            }));
        }

        if crate::strata_memory::is_strata_backend(storage.as_ref()) {
            let confirm = a.get("confirm").and_then(Value::as_bool).unwrap_or(false);
            if !confirm {
                return Err(format!(
                    "Undoing {op_id} changes which version of {} reads return, and an undo cannot itself be undone. Nothing was changed. Re-run with confirm=true to apply it.",
                    original.affected_ids.join(", ")
                ));
            }
            let op = storage.merge_undo(op_id).map_err(|e| e.to_string())?;
            return Ok(json!({
                "undoOperationId": op.id,
                "revertedOperationId": op.reverts_op_id,
                "status": "reverted",
                "affectedIds": op.affected_ids,
                "reason": op.reason,
                "note": "The append-only log gained a compensating record. The undone change is no longer visible to reads."
            }));
        }

        Err("Undoing merge/supersede operations requires embeddings and vector-search features; tag operation undo is available in this build.".into())
    } else {
        const TAG_UNDO_LIST_WINDOW: usize = 50;
        let ops = storage
            .list_merge_operations(20)
            .map_err(|e| e.to_string())?;
        let mut tag_ops = storage
            .list_tag_operations(TAG_UNDO_LIST_WINDOW + 1, None)
            .map_err(|e| e.to_string())?;
        let tag_operations_truncated = tag_ops.len() > TAG_UNDO_LIST_WINDOW;
        tag_ops.truncate(TAG_UNDO_LIST_WINDOW);
        Ok(json!({
            "operations": ops.iter().map(operation_log_entry).collect::<Vec<_>>(),
            "totalOperations": ops.len(),
            "tagOperations": tag_ops.iter().map(operation_log_entry).collect::<Vec<_>>(),
            "tagOperationsReturned": tag_ops.len(),
            "tagOperationsTruncated": tag_operations_truncated,
            "note": "operations is the mixed reversible log (newest 20). tagOperations lists tag_rename/tag_merge directly so merge activity cannot hide them. Pass operation_id to reverse one."
        }))
    }
}

fn operation_log_entry(op: &vestige_core::advanced::MergeOperation) -> Value {
    let signals = op.signals.as_ref();
    json!({
        "operationId": op.id,
        "opType": op.op_type,
        "status": op.status,
        "survivorId": op.survivor_id,
        "affectedIds": op.affected_ids,
        "confidence": op.confidence.map(|c| format!("{c:.3}")),
        "reason": op.reason,
        "createdAt": op.created_at,
        "revertedAt": op.reverted_at,
        "sourceTags": signals.and_then(|v| v.get("sourceTags")),
        "targetTag": signals.and_then(|v| v.get("targetTag")),
        "scope": signals.and_then(|v| v.get("scope")),
        "allScopes": signals.and_then(|v| v.get("allScopes")).and_then(Value::as_bool).unwrap_or(false),
    })
}

fn protect(storage: &Arc<Storage>, args: Option<&Value>) -> Result<Value, String> {
    let a = obj(args);
    let id = a
        .get("id")
        .and_then(Value::as_str)
        .ok_or("id is required")?;
    let protected = a.get("protected").and_then(Value::as_bool).unwrap_or(true);
    storage
        .set_protected(id, protected)
        .map_err(|e| e.to_string())?;
    Ok(json!({
        "id": id,
        "protected": protected,
        "note": if protected {
            "Memory pinned. It can never be auto-merged, superseded, or garbage-collected until unprotected."
        } else {
            "Memory unprotected. It is now eligible for merge/supersede/forget again."
        }
    }))
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "policy similarity thresholds are bounded f32-precision parameters"
)]
fn f64_to_f32(v: f64) -> f32 {
    v as f32
}

fn merge_policy(storage: &Arc<Storage>, args: Option<&Value>) -> Result<Value, String> {
    let a = obj(args);
    let current = storage.get_merge_policy().map_err(|e| e.to_string())?;
    if a.contains_key("match_threshold")
        || a.contains_key("possible_threshold")
        || a.contains_key("auto_apply")
    {
        let match_t = a
            .get("match_threshold")
            .and_then(Value::as_f64)
            .map_or(current.match_threshold, f64_to_f32);
        let possible_t = a
            .get("possible_threshold")
            .and_then(Value::as_f64)
            .map_or(current.possible_threshold, f64_to_f32);
        let auto = a
            .get("auto_apply")
            .and_then(Value::as_bool)
            .unwrap_or(current.auto_apply);
        let policy = vestige_core::MergePolicy::new(match_t, possible_t, auto);
        storage
            .set_merge_policy(policy)
            .map_err(|e| e.to_string())?;
        Ok(json!({
            "updated": true,
            "matchThreshold": policy.match_threshold,
            "possibleThreshold": policy.possible_threshold,
            "autoApply": policy.auto_apply,
            "note": "Policy saved. Fellegi-Sunter: score>=match => auto-merge eligible; [possible,match) => review; below => not offered."
        }))
    } else {
        Ok(json!({
            "matchThreshold": current.match_threshold,
            "possibleThreshold": current.possible_threshold,
            "autoApply": current.auto_apply,
            "note": "Two-threshold merge policy. Pass match_threshold / possible_threshold / auto_apply to change it."
        }))
    }
}
