//! Unified Memory Tool
//!
//! Merges get_knowledge, delete_knowledge, and get_memory_state into a single
//! `memory` tool with action-based dispatch.

use serde::Deserialize;
use serde_json::Value;
use std::sync::Arc;
use tokio::sync::Mutex;

use crate::cognitive::CognitiveEngine;
use vestige_core::{MemoryState, Modification, OutcomeType, Storage};

// Accessibility thresholds based on retention strength
const ACCESSIBILITY_ACTIVE: f64 = 0.7;
const ACCESSIBILITY_DORMANT: f64 = 0.4;
const ACCESSIBILITY_SILENT: f64 = 0.1;

/// UUID or a Strata node id (`mem-` + 16 hex digits).
pub fn is_memory_id(id: &str) -> bool {
    if uuid::Uuid::parse_str(id).is_ok() {
        return true;
    }
    let Some(rest) = id.strip_prefix("mem-") else {
        return false;
    };
    rest.len() == 16 && rest.bytes().all(|byte| byte.is_ascii_hexdigit())
}

/// A read may name a memory by a unique id prefix of 8 or more characters,
/// the same way `recall` resolves one. Writes always need the full id.
fn resolve_read_id(storage: &Arc<Storage>, id: &str) -> Result<String, String> {
    if is_memory_id(id) {
        return Ok(id.to_string());
    }
    if id.len() < 8 || !id.chars().all(|c| c.is_ascii_hexdigit() || c == '-') {
        return Err(format!("Invalid memory ID format: {id}"));
    }
    let resolution = storage.resolve_handle(id);
    match resolution.ids.as_slice() {
        [one] if is_memory_id(one) => Ok(one.clone()),
        [] if resolution.candidates.is_empty() => Err(format!("No memory id starts with {id}")),
        _ => Err(format!(
            "The prefix {id} matches more than one memory; pass the full id: {}",
            resolution
                .ids
                .iter()
                .cloned()
                .chain(resolution.candidates.iter().map(|(id, _)| id.clone()))
                .take(5)
                .collect::<Vec<_>>()
                .join(", ")
        )),
    }
}

/// Compute accessibility score from memory strengths
/// Combines retention, retrieval, and storage strengths
fn compute_accessibility(retention: f64, retrieval: f64, storage: f64) -> f64 {
    // Weighted combination: retention is most important for accessibility
    retention * 0.5 + retrieval * 0.3 + storage * 0.2
}

/// Determine memory state from accessibility score
fn state_from_accessibility(accessibility: f64) -> MemoryState {
    if accessibility >= ACCESSIBILITY_ACTIVE {
        MemoryState::Active
    } else if accessibility >= ACCESSIBILITY_DORMANT {
        MemoryState::Dormant
    } else if accessibility >= ACCESSIBILITY_SILENT {
        MemoryState::Silent
    } else {
        MemoryState::Unavailable
    }
}

/// Input schema for the unified memory tool
pub fn schema() -> Value {
    serde_json::json!({
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["get", "get_batch", "delete", "purge", "state", "promote", "demote", "edit"],
                "description": "'get', 'get_batch' (ids), 'state', 'promote' / 'demote' (demote never deletes), 'edit' (admit a successor, retire the previous node). 'purge' (confirm=true; retired, not retrievable) and its alias 'delete' are legacy engine only; Strata withholds erasure"
            },
            "id": {
                "type": "string",
                "description": "Memory id (single-memory actions)."
            },
            "ids": {
                "type": "array",
                "items": { "type": "string" },
                "description": "[get_batch] Memory ids, max 20."
            },
            "reason": {
                "type": "string",
                "description": "Why (optional, logged)."
            },
            "role": {
                "type": "string",
                "description": "[promote/demote] CLAIMED role for provenance. Resolved against the operator-controlled policy; claims never override the process identity or self-grant authority. Unregistered claims stay neutral at 1.0."
            },
            "confirm": {
                "type": "boolean",
                "description": "Required for purge and delete (legacy engine only). Retires the memory so it can't be retrieved.",
                "default": false
            },
            "content": {
                "type": "string",
                "description": "[edit] Content for the successor. The previous node is retired under rule edit; its FSRS card is not copied."
            }
        },
        "required": ["action"]
    })
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct MemoryArgs {
    action: String,
    id: Option<String>,
    ids: Option<Vec<String>>,
    reason: Option<String>,
    confirm: Option<bool>,
    content: Option<String>,
    /// #252 Phase A: claimed role for provenance. Never overrides the
    /// process identity and never self-grants authority.
    #[serde(alias = "claimed_role")]
    role: Option<String>,
}

/// Execute the unified memory tool
/// Standalone `purge` tool schema (#219). Same parameters as
/// `memory(action='purge')`. Hosts can prompt on this tool alone.
pub fn purge_schema() -> Value {
    serde_json::json!({
        "type": "object",
        "properties": {
            "id": {
                "description": "Memory id to retire (confirm=true).",
                "type": "string"
            },
            "role": {
                "type": "string",
                "description": "[promote/demote] CLAIMED role for provenance. Resolved against the operator-controlled policy; claims never override the process identity or self-grant authority. Unregistered claims stay neutral at 1.0."
            },
            "confirm": {
                "description": "Required. Retires the memory so it can't be retrieved.",
                "type": "boolean"
            },
            "reason": {
                "description": "Why (optional, logged).",
                "type": "string"
            }
        },
        "required": ["id", "confirm"]
    })
}

pub async fn execute(
    storage: &Arc<Storage>,
    cognitive: &Arc<Mutex<CognitiveEngine>>,
    args: Option<Value>,
) -> Result<Value, String> {
    let args: MemoryArgs = match args {
        Some(v) => serde_json::from_value(v).map_err(|e| format!("Invalid arguments: {e}"))?,
        None => return Err("Missing arguments".to_string()),
    };

    // get_batch uses 'ids' array, all other actions use 'id'
    if args.action == "get_batch" {
        let ids = args.ids.ok_or("get_batch requires 'ids' array")?;
        if ids.is_empty() {
            return Err("ids array cannot be empty".to_string());
        }
        if ids.len() > 20 {
            return Err("get_batch supports max 20 IDs per call".to_string());
        }
        let ids = ids
            .iter()
            .map(|id| resolve_read_id(storage, id))
            .collect::<Result<Vec<_>, _>>()?;
        return Ok(execute_get_batch(storage, &ids));
    }

    // All other actions require 'id'
    let id = args.id.ok_or("This action requires 'id' parameter")?;
    let id = if matches!(args.action.as_str(), "get" | "state") {
        resolve_read_id(storage, &id)?
    } else {
        id
    };
    if !is_memory_id(&id) {
        return Err("Invalid memory ID format".to_string());
    }

    match args.action.as_str() {
        "get" => execute_get(storage, &id),
        "delete" => {
            execute_purge(
                storage,
                cognitive,
                &id,
                args.reason,
                args.confirm.unwrap_or(false),
                "delete",
            )
            .await
        }
        "purge" => {
            execute_purge(
                storage,
                cognitive,
                &id,
                args.reason,
                args.confirm.unwrap_or(false),
                "purge",
            )
            .await
        }
        "state" => execute_state(storage, &id),
        "promote" => execute_promote(
            storage,
            cognitive,
            &id,
            args.reason.as_deref(),
            args.role.as_deref(),
        ),
        "demote" => execute_demote(
            storage,
            cognitive,
            &id,
            args.reason.as_deref(),
            args.role.as_deref(),
        ),
        "edit" => execute_edit(storage, &id, args.content),
        _ => Err(format!(
            "Invalid action '{}'. Must be one of: get, get_batch, delete, purge, state, promote, demote, edit",
            args.action
        )),
    }
}

/// Get full memory node with all metadata
fn execute_get(storage: &Arc<Storage>, id: &str) -> Result<Value, String> {
    let node = storage.get_node(id).map_err(|e| e.to_string())?;

    match node {
        Some(n) => Ok(serde_json::json!({
            "action": "get",
            "found": true,
            "node": {
                "id": n.id,
                "content": n.content,
                "nodeType": n.node_type,
                "createdAt": n.created_at.to_rfc3339(),
                "updatedAt": n.updated_at.to_rfc3339(),
                "lastAccessed": n.last_accessed.to_rfc3339(),
                "stability": n.stability,
                "difficulty": n.difficulty,
                "reps": n.reps,
                "lapses": n.lapses,
                "storageStrength": n.storage_strength,
                "retrievalStrength": n.retrieval_strength,
                "retentionStrength": n.retention_strength,
                "sentimentScore": n.sentiment_score,
                "sentimentMagnitude": n.sentiment_magnitude,
                "nextReview": n.next_review.map(|d| d.to_rfc3339()),
                "source": n.source,
                "tags": n.tags,
                "hasEmbedding": n.has_embedding,
                "embeddingModel": n.embedding_model,
            }
        })),
        None => Ok(serde_json::json!({
            "action": "get",
            "found": false,
            "nodeId": id,
            "message": absent_message(storage, id),
        })),
    }
}

/// Get multiple full memory nodes by ID (batch retrieval for expandable IDs)
fn execute_get_batch(storage: &Arc<Storage>, ids: &[String]) -> Value {
    let mut results = Vec::with_capacity(ids.len());
    let mut found_count = 0;

    for id in ids {
        match storage.get_node(id) {
            Ok(Some(n)) => {
                found_count += 1;
                results.push(serde_json::json!({
                    "id": n.id,
                    "content": n.content,
                    "nodeType": n.node_type,
                    "createdAt": n.created_at.to_rfc3339(),
                    "updatedAt": n.updated_at.to_rfc3339(),
                    "tags": n.tags,
                    "retentionStrength": n.retention_strength,
                    "source": n.source,
                }));
            }
            Ok(None) => {
                results.push(serde_json::json!({
                    "id": id,
                    "found": false,
                    "message": absent_message(storage, id),
                }));
            }
            Err(e) => {
                results.push(serde_json::json!({
                    "id": id,
                    "error": e.to_string(),
                }));
            }
        }
    }

    serde_json::json!({
        "action": "get_batch",
        "requested": ids.len(),
        "found": found_count,
        "results": results,
    })
}

fn absent_message(storage: &Arc<Storage>, id: &str) -> &'static str {
    if storage
        .superseded_node_ids()
        .is_ok_and(|ids| ids.contains(id))
    {
        "retired, can't be retrieved"
    } else {
        "Memory not found"
    }
}

/// Retire a memory. On Strata this is a confirmed `purge` RETIRE.
async fn execute_purge(
    storage: &Arc<Storage>,
    cognitive: &Arc<Mutex<CognitiveEngine>>,
    id: &str,
    reason: Option<String>,
    confirm: bool,
    action: &str,
) -> Result<Value, String> {
    if !confirm {
        return Err("Pass confirm=true to retire this memory. It can't be retrieved.".to_string());
    }

    let report = storage
        .purge_node(id, reason.as_deref())
        .map_err(|e| e.to_string())?;

    if report.deleted {
        let mut rebuilt = CognitiveEngine::new();
        rebuilt.hydrate(storage);
        *cognitive.lock().await = rebuilt;
    }

    Ok(match report.receipt_id {
        Some(receipt_id) => serde_json::json!({
            "action": action,
            "success": true,
            "nodeId": id,
            "receiptId": receipt_id,
            "rule": "purge",
            "message": "Retired; can't be retrieved.",
        }),
        None => serde_json::json!({
            "action": action,
            "success": false,
            "nodeId": id,
            "message": absent_message(storage, id),
        }),
    })
}

/// Get accessibility state of a memory (Active/Dormant/Silent/Unavailable)
fn execute_state(storage: &Arc<Storage>, id: &str) -> Result<Value, String> {
    // Get the memory
    let memory = storage
        .get_node(id)
        .map_err(|e| format!("Error: {e}"))?
        .ok_or_else(|| absent_message(storage, id))?;

    // Calculate accessibility score
    let accessibility = compute_accessibility(
        memory.retention_strength,
        memory.retrieval_strength,
        memory.storage_strength,
    );

    // Determine state
    let state = state_from_accessibility(accessibility);

    let state_description = match state {
        MemoryState::Active => "Easily retrievable - this memory is fresh and accessible",
        MemoryState::Dormant => "Retrievable with effort - may need cues to recall",
        MemoryState::Silent => "Difficult to retrieve - exists but hard to access",
        MemoryState::Unavailable => "Cannot be retrieved - needs significant reinforcement",
    };

    Ok(serde_json::json!({
        "action": "state",
        "memoryId": id,
        "content": memory.content,
        "state": format!("{:?}", state),
        "accessibility": accessibility,
        "description": state_description,
        "components": {
            "retentionStrength": memory.retention_strength,
            "retrievalStrength": memory.retrieval_strength,
            "storageStrength": memory.storage_strength
        },
        "thresholds": {
            "active": ACCESSIBILITY_ACTIVE,
            "dormant": ACCESSIBILITY_DORMANT,
            "silent": ACCESSIBILITY_SILENT
        }
    }))
}

fn change_delta(before: f64, after: f64, legacy: &str, strata: bool) -> String {
    if strata {
        format!("{:+.4}", after - before)
    } else {
        legacy.to_string()
    }
}

fn change_multiplier(before: f64, after: f64, legacy: &str, strata: bool) -> String {
    if !strata {
        return legacy.to_string();
    }
    if before.abs() < f64::EPSILON {
        return "fsrs-6".to_string();
    }
    format!("{:.4}x", after / before)
}

fn strata_receipt_id(storage: &Arc<Storage>, id: &str) -> Result<String, String> {
    storage
        .get_receipt(id)
        .map_err(|err| err.to_string())?
        .map(|receipt| receipt.receipt_id)
        .ok_or_else(|| format!("write receipt missing for {id}"))
}

/// Promote a memory (thumbs up) — increases retrieval strength with cognitive feedback pipeline
fn execute_promote(
    storage: &Arc<Storage>,
    cognitive: &Arc<Mutex<CognitiveEngine>>,
    id: &str,
    reason: Option<&str>,
    claimed_role: Option<&str>,
) -> Result<Value, String> {
    let before = storage
        .get_node(id)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("Node not found: {id}"))?;

    // #252 Phase A: with a bound process actor, the promote is an
    // actor-attributed endorsement — mutation, evidence, and receipt commit
    // in one transaction, and same-actor retries never accumulate votes.
    // Without a bound actor the historical path runs unchanged.
    let endorsement = if storage.process_actor_did().is_some() {
        Some(
            storage
                .promote_memory_as_actor(id, claimed_role, "memory")
                .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };
    let node = match &endorsement {
        Some(outcome) => outcome.node.clone(),
        None => storage.promote_memory(id).map_err(|e| e.to_string())?,
    };

    // Cognitive feedback pipeline
    if let Ok(mut cog) = cognitive.try_lock() {
        cog.reward_signal.record_outcome(id, OutcomeType::Helpful);
        cog.importance_tracker.on_retrieved(id, true);
        if cog.reconsolidation.is_labile(id) {
            cog.reconsolidation.apply_modification(
                id,
                Modification::StrengthenConnection {
                    target_memory_id: id.to_string(),
                    boost: 0.2,
                },
            );
        }
    }

    let strata = crate::strata_memory::is_strata_backend(storage.as_ref());
    let mut result = serde_json::json!({
        "success": true,
        "action": "promoted",
        "nodeId": node.id,
        "reason": reason,
        "changes": {
            "retrievalStrength": {
                "before": before.retrieval_strength,
                "after": node.retrieval_strength,
                "delta": change_delta(before.retrieval_strength, node.retrieval_strength, "+0.20", strata)
            },
            "retentionStrength": {
                "before": before.retention_strength,
                "after": node.retention_strength,
                "delta": change_delta(before.retention_strength, node.retention_strength, "+0.10", strata)
            },
            "stability": {
                "before": before.stability,
                "after": node.stability,
                "multiplier": change_multiplier(before.stability, node.stability, "1.5x", strata)
            }
        },
        "message": if strata {
            format!(
                "Memory promoted under FSRS-6 (Easy). Stability {:.4} -> {:.4}. Reps {} -> {}. Lapses {} -> {}.",
                before.stability, node.stability, before.reps, node.reps, before.lapses, node.lapses
            )
        } else {
            format!(
                "Memory promoted. It will now surface more often in searches. Retrieval: {:.2} -> {:.2}",
                before.retrieval_strength, node.retrieval_strength
            )
        },
    });
    if strata {
        let receipt_id = match &endorsement {
            Some(outcome) => outcome.receipt.receipt_id.clone(),
            None => strata_receipt_id(storage, id)?,
        };
        if let Some(obj) = result.as_object_mut() {
            obj.insert("receiptId".to_string(), serde_json::json!(receipt_id));
            if let Some(changes) = obj.get_mut("changes").and_then(Value::as_object_mut) {
                changes.insert(
                    "reps".to_string(),
                    serde_json::json!({"before": before.reps, "after": node.reps}),
                );
                changes.insert(
                    "lapses".to_string(),
                    serde_json::json!({"before": before.lapses, "after": node.lapses}),
                );
                changes.insert(
                    "difficulty".to_string(),
                    serde_json::json!({
                    "before": before.difficulty,
                    "after": node.difficulty
                            }),
                );
            }
        }
    }
    if let Some(outcome) = &endorsement
        && let Some(obj) = result.as_object_mut()
    {
        obj.insert(
            "actor".to_string(),
            crate::actor_surface::actor_block(&outcome.endorsement),
        );
        obj.insert(
            "endorsement".to_string(),
            crate::actor_surface::endorsement_block(outcome),
        );
    }
    Ok(result)
}

/// Demote a memory (thumbs down) — decreases retrieval strength with cognitive feedback pipeline
fn execute_demote(
    storage: &Arc<Storage>,
    cognitive: &Arc<Mutex<CognitiveEngine>>,
    id: &str,
    reason: Option<&str>,
    claimed_role: Option<&str>,
) -> Result<Value, String> {
    let before = storage
        .get_node(id)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("Node not found: {id}"))?;

    // #252 Phase A: negative feedback carries actor identity too (same
    // transactional and idempotence contract as promote).
    let endorsement = if storage.process_actor_did().is_some() {
        Some(
            storage
                .demote_memory_as_actor(id, claimed_role, "memory")
                .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };
    let node = match &endorsement {
        Some(outcome) => outcome.node.clone(),
        None => storage.demote_memory(id).map_err(|e| e.to_string())?,
    };
    let _ = vestige_hook::rules::remove_memory_rules(storage.data_dir(), id);

    // Cognitive feedback pipeline
    if let Ok(mut cog) = cognitive.try_lock() {
        cog.reward_signal
            .record_outcome(id, OutcomeType::NotHelpful);
        cog.importance_tracker.on_retrieved(id, false);
        if cog.reconsolidation.is_labile(id) {
            cog.reconsolidation.apply_modification(
                id,
                Modification::AddContext {
                    context: "User reported this memory was wrong/unhelpful".to_string(),
                },
            );
        }
    }

    let strata = crate::strata_memory::is_strata_backend(storage.as_ref());
    let mut result = serde_json::json!({
        "success": true,
        "action": "demoted",
        "nodeId": node.id,
        "reason": reason,
        "changes": {
            "retrievalStrength": {
                "before": before.retrieval_strength,
                "after": node.retrieval_strength,
                "delta": change_delta(before.retrieval_strength, node.retrieval_strength, "-0.30", strata)
            },
            "retentionStrength": {
                "before": before.retention_strength,
                "after": node.retention_strength,
                "delta": change_delta(before.retention_strength, node.retention_strength, "-0.15", strata)
            },
            "stability": {
                "before": before.stability,
                "after": node.stability,
                "multiplier": change_multiplier(before.stability, node.stability, "0.5x", strata)
            }
        },
        "message": if strata {
            format!(
                "Memory demoted under FSRS-6 (Again). Stability {:.4} -> {:.4}. Reps {} -> {}. Lapses {} -> {}. Not deleted.",
                before.stability, node.stability, before.reps, node.reps, before.lapses, node.lapses
            )
        } else {
            format!(
                "Memory demoted. Better alternatives will now surface instead. Retrieval: {:.2} -> {:.2}",
                before.retrieval_strength, node.retrieval_strength
            )
        },
        // A Strata log has no ranking for a demote to lower, and
        // retrievability reads 1.0 right after any review, so "after: 1.0"
        // beside a demote needs saying out loud.
        "note": if strata {
            "The memory is not deleted and is still found by its id and tags. Retrievability reads 1.0 right after any review; the lower stability makes it fade faster from here."
        } else {
            "Memory is NOT deleted - it remains searchable but ranks lower."
        }
    });
    if strata {
        let receipt_id = match &endorsement {
            Some(outcome) => outcome.receipt.receipt_id.clone(),
            None => strata_receipt_id(storage, id)?,
        };
        if let Some(obj) = result.as_object_mut() {
            obj.insert("receiptId".to_string(), serde_json::json!(receipt_id));
            if let Some(changes) = obj.get_mut("changes").and_then(Value::as_object_mut) {
                changes.insert(
                    "reps".to_string(),
                    serde_json::json!({"before": before.reps, "after": node.reps}),
                );
                changes.insert(
                    "lapses".to_string(),
                    serde_json::json!({"before": before.lapses, "after": node.lapses}),
                );
                changes.insert(
                    "difficulty".to_string(),
                    serde_json::json!({
                    "before": before.difficulty,
                    "after": node.difficulty
                            }),
                );
            }
        }
    }
    if let Some(outcome) = &endorsement
        && let Some(obj) = result.as_object_mut()
    {
        obj.insert(
            "actor".to_string(),
            crate::actor_surface::actor_block(&outcome.endorsement),
        );
        obj.insert(
            "endorsement".to_string(),
            crate::actor_surface::endorsement_block(outcome),
        );
    }
    Ok(result)
}

/// Edit content. Strata admits a new event; the SQLite path updates the row.
fn execute_edit(
    storage: &Arc<Storage>,
    id: &str,
    content: Option<String>,
) -> Result<Value, String> {
    let new_content = content.ok_or("Missing 'content' field. Required for edit action.")?;

    if new_content.trim().is_empty() {
        return Err("Content cannot be empty".to_string());
    }
    if new_content.len() > 1_000_000 {
        return Err("Content exceeds maximum size of 1000000 bytes".to_string());
    }
    let unicode_hits = crate::tools::bot_fleet::scan_concealed_unicode(&new_content);
    if let Some(first) = unicode_hits.first() {
        return Err(format!(
            "UNICODE_CONCEALMENT_REJECTED: refused invisible {} ({}) at char offset {} — edit aborted.",
            first.kind, first.codepoint, first.char_offset
        ));
    }

    // Get existing node to capture old content and enforce DecisionWhy on decision/pattern edits
    let old_node = storage
        .get_node(id)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("Memory not found: {id}"))?;

    let old_nt = old_node.node_type.trim().to_ascii_lowercase();
    let old_has_dw = old_node
        .tags
        .iter()
        .any(|t| t == vestige_core::codebase::HAS_DECISION_WHY_TAG);
    if matches!(old_nt.as_str(), "decision" | "pattern" | "rule" | "lesson") || old_has_dw {
        let empty_obj = serde_json::json!({});
        vestige_core::codebase::DecisionWhy::validate_required(&empty_obj, &new_content).map_err(
            |missing| {
                format!(
                    "CAUSAL_COMPLETENESS_REJECTED: editing '{}' memory '{id}' requires a complete `[DECISION-WHY]` block ({})",
                    old_node.node_type,
                    missing.join(", ")
                )
            },
        )?;
    }

    let prior_anchors = storage.code_anchors_for_node(id).unwrap_or_default();

    storage
        .update_node_content(id, &new_content)
        .map_err(|e| e.to_string())?;

    // Truncate previews for response (char-safe to avoid UTF-8 panics)
    let old_preview = if old_node.content.chars().count() > 200 {
        let truncated: String = old_node.content.chars().take(197).collect();
        format!("{truncated}...")
    } else {
        old_node.content
    };
    let new_preview = if new_content.chars().count() > 200 {
        let truncated: String = new_content.chars().take(197).collect();
        format!("{truncated}...")
    } else {
        new_content
    };

    let strata = crate::strata_memory::is_strata_backend(storage.as_ref());
    let node_id = if strata {
        storage
            .supersession_pairs()
            .map_err(|e| e.to_string())?
            .into_iter()
            .find(|(old, _)| old == id)
            .map(|(_, successor)| successor)
            .ok_or_else(|| format!("edit did not retire {id}"))?
    } else {
        id.to_string()
    };

    if node_id != id
        && !prior_anchors.is_empty()
        && storage
            .code_anchors_for_node(&node_id)
            .unwrap_or_default()
            .is_empty()
    {
        let migrated: Vec<vestige_core::codebase::CodeAnchor> = prior_anchors
            .into_iter()
            .enumerate()
            .map(|(idx, mut a)| {
                a.id = format!("anc-{node_id}-{idx}");
                a.node_id.clone_from(&node_id);
                a
            })
            .collect();
        let _ = storage.record_code_anchors(&migrated);
    }
    let _ = vestige_hook::rules::remove_memory_rules(storage.data_dir(), id);
    if let Ok(Some(updated_node)) = storage.get_node(&node_id) {
        let stored_scope = crate::strata_memory::read_store(storage.as_ref(), |store| {
            store.get_node(&updated_node.id).map(|n| n.scope)
        })
        .flatten();
        let actual_scope = stored_scope
            .as_deref()
            .unwrap_or(vestige_core::DEFAULT_MEMORY_SCOPE);
        let _ = vestige_hook::rules::upsert_memory_rules(
            storage.data_dir(),
            &updated_node.id,
            &updated_node.content,
            &updated_node.node_type,
            &updated_node.tags,
            actual_scope,
            chrono::Utc::now().timestamp_millis(),
        );
    }
    let embedding_status = if strata {
        "refused"
    } else if storage
        .get_node(&node_id)
        .map_err(|e| e.to_string())?
        .is_some_and(|node| node.has_embedding == Some(true))
    {
        "available"
    } else {
        "pending"
    };
    let mut result = serde_json::json!({
        "success": true,
        "action": "edit",
        "nodeId": node_id,
        "oldContentPreview": old_preview,
        "newContentPreview": new_preview,
        "embeddingStatus": embedding_status,
        "note": if strata {
            "Successor admitted under rule edit. The previous node is retired and stays in the log. Its FSRS card is not copied."
        } else {
            "FSRS state preserved (stability, difficulty, reps, lapses unchanged). Embedding state was invalidated with the content update; regeneration may complete now or in maintenance. Inspect embeddingStatus."
        }
    });
    if strata {
        let receipt_id = strata_receipt_id(storage, &node_id)?;
        if let Some(obj) = result.as_object_mut() {
            obj.insert("supersedes".to_string(), serde_json::json!(id));
            obj.insert("rule".to_string(), serde_json::json!("edit"));
            obj.insert("receiptId".to_string(), serde_json::json!(receipt_id));
        }
    }
    Ok(result)
}
