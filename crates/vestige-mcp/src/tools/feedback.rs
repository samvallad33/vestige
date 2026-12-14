//! Feedback Tools (`promote_memory`, `demote_memory`, `request_feedback`).

use std::sync::Arc;
use tokio::sync::Mutex;

use serde::Deserialize;
use serde_json::{Value, json};

use crate::cognitive::CognitiveEngine;
use vestige_core::{Modification, OutcomeType, Storage};

const ROLE_DESC: &str = "CLAIMED role for provenance; resolved against the operator-controlled policy and never self-granting.";

pub fn promote_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "id": {"type": "string", "description": "The ID of the memory to promote"},
            "reason": {"type": "string", "description": "Why this memory was helpful (optional, for logging)"},
            "role": {"type": "string", "description": ROLE_DESC}
        },
        "required": ["id"]
    })
}

pub fn demote_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "id": {"type": "string", "description": "The ID of the memory to demote"},
            "reason": {"type": "string", "description": "Why this memory was unhelpful or wrong (optional, for logging)"},
            "role": {"type": "string", "description": ROLE_DESC}
        },
        "required": ["id"]
    })
}

pub fn request_feedback_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "id": {"type": "string", "description": "The ID of the memory to request feedback on"},
            "context": {"type": "string", "description": "What the memory was used for (e.g., 'error handling advice')"}
        },
        "required": ["id"]
    })
}

#[derive(Debug, Deserialize)]
struct FeedbackArgs {
    id: String,
    reason: Option<String>,
    #[serde(alias = "claimed_role")]
    role: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RequestFeedbackArgs {
    id: String,
    context: Option<String>,
}

fn validate_node_id(id: &str) -> Result<(), String> {
    if uuid::Uuid::parse_str(id).is_err() && !super::review::is_strata_memory_id(id) {
        return Err("Invalid node ID format".to_string());
    }
    Ok(())
}

fn execute_feedback(
    storage: &Arc<Storage>,
    cognitive: &Arc<Mutex<CognitiveEngine>>,
    args: Option<Value>,
    promote: bool,
) -> Result<Value, String> {
    let args: FeedbackArgs = match args {
        Some(v) => serde_json::from_value(v).map_err(|e| format!("Invalid arguments: {e}"))?,
        None => return Err("Missing arguments".to_string()),
    };
    validate_node_id(&args.id)?;

    let before = storage
        .get_node(&args.id)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("Node not found: {}", args.id))?;

    let claimed_role = args
        .role
        .as_deref()
        .map(str::trim)
        .filter(|r| !r.is_empty());
    let endorsement = if storage.process_actor_did().is_some() {
        Some(if promote {
            storage
                .promote_memory_as_actor(&args.id, claimed_role, "promote_memory")
                .map_err(|e| e.to_string())?
        } else {
            storage
                .demote_memory_as_actor(&args.id, claimed_role, "demote_memory")
                .map_err(|e| e.to_string())?
        })
    } else {
        None
    };
    let node = match &endorsement {
        Some(outcome) => outcome.node.clone(),
        None => {
            if promote {
                storage
                    .promote_memory(&args.id)
                    .map_err(|e| e.to_string())?
            } else {
                storage.demote_memory(&args.id).map_err(|e| e.to_string())?
            }
        }
    };

    if let Ok(mut cog) = cognitive.try_lock() {
        cog.reward_signal.record_outcome(
            &args.id,
            if promote {
                OutcomeType::Helpful
            } else {
                OutcomeType::NotHelpful
            },
        );
        cog.importance_tracker.on_retrieved(&args.id, promote);
        if cog.reconsolidation.is_labile(&args.id) {
            let modif = if promote {
                Modification::StrengthenConnection {
                    target_memory_id: args.id.clone(),
                    boost: 0.2,
                }
            } else {
                Modification::AddContext {
                    context: "User reported this memory was wrong/unhelpful".to_string(),
                }
            };
            cog.reconsolidation.apply_modification(&args.id, modif);
        }
    }

    let (action, ret_delta, rent_delta, mult, message) = if promote {
        (
            "promoted",
            "+0.20",
            "+0.10",
            "1.5x",
            format!(
                "Memory promoted. It will now surface more often in searches. Retrieval: {:.2} -> {:.2}",
                before.retrieval_strength, node.retrieval_strength
            ),
        )
    } else {
        (
            "demoted",
            "-0.30",
            "-0.15",
            "0.5x",
            format!(
                "Memory demoted. Better alternatives will now surface instead. Retrieval: {:.2} -> {:.2}",
                before.retrieval_strength, node.retrieval_strength
            ),
        )
    };

    let mut response = json!({
        "success": true,
        "action": action,
        "nodeId": node.id,
        "reason": args.reason,
        "changes": {
            "retrievalStrength": {
                "before": before.retrieval_strength,
                "after": node.retrieval_strength,
                "delta": ret_delta
            },
            "retentionStrength": {
                "before": before.retention_strength,
                "after": node.retention_strength,
                "delta": rent_delta
            },
            "stability": {
                "before": before.stability,
                "after": node.stability,
                "multiplier": mult
            }
        },
        "message": message,
    });
    if !promote && let Some(obj) = response.as_object_mut() {
        obj.insert(
            "note".to_string(),
            json!("Memory is NOT deleted - it remains searchable but ranks lower."),
        );
    }
    if let Some(outcome) = &endorsement
        && let Some(obj) = response.as_object_mut()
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
    Ok(response)
}

#[allow(
    clippy::unused_async,
    reason = "MCP tool entrypoint keeps async signature for uniform dispatch"
)]
pub async fn execute_promote(
    storage: &Arc<Storage>,
    cognitive: &Arc<Mutex<CognitiveEngine>>,
    args: Option<Value>,
) -> Result<Value, String> {
    execute_feedback(storage, cognitive, args, true)
}

#[allow(
    clippy::unused_async,
    reason = "MCP tool entrypoint keeps async signature for uniform dispatch"
)]
pub async fn execute_demote(
    storage: &Arc<Storage>,
    cognitive: &Arc<Mutex<CognitiveEngine>>,
    args: Option<Value>,
) -> Result<Value, String> {
    execute_feedback(storage, cognitive, args, false)
}

#[allow(
    clippy::unused_async,
    reason = "MCP tool entrypoint keeps async signature for uniform dispatch"
)]
pub async fn execute_request_feedback(
    storage: &Arc<Storage>,
    args: Option<Value>,
) -> Result<Value, String> {
    let args: RequestFeedbackArgs = match args {
        Some(v) => serde_json::from_value(v).map_err(|e| format!("Invalid arguments: {e}"))?,
        None => return Err("Missing arguments".to_string()),
    };
    validate_node_id(&args.id)?;

    let node = storage
        .get_node(&args.id)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("Node not found: {}", args.id))?;

    let preview: String = node.content.chars().take(100).collect();
    let preview = if node.content.len() > 100 {
        format!("{preview}...")
    } else {
        preview
    };

    Ok(json!({
        "action": "request_feedback",
        "nodeId": node.id,
        "memoryPreview": preview,
        "context": args.context,
        "prompt": "Was this memory helpful?",
        "options": [
            {"key": "A", "label": "Yes, helpful", "action": "promote", "description": "Memory will surface more often"},
            {"key": "B", "label": "No, wrong/outdated", "action": "demote", "description": "Better alternatives will surface instead"},
            {"key": "C", "label": "Ask Claude...", "action": "custom", "description": "Give Claude a custom instruction (e.g., 'update this memory', 'merge with X', 'add tag Y')"}
        ],
        "instruction": "PRESENT THESE OPTIONS TO THE USER. If they choose A, call memory(action='promote'). If B, call memory(action='demote'). If C, they will provide a custom instruction - execute it (could be: update the memory content, delete it, merge it, add tags, research something, etc.)."
    }))
}
