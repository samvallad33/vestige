//! `suppress` MCP Tool — Top-Down Active Forgetting and `derived_from` cascade gating.

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use vestige_core::Storage;
use vestige_core::neuroscience::active_forgetting::{ActiveForgettingSystem, DEFAULT_LABILE_HOURS};

pub fn schema() -> Value {
    json!({
        "type": "object",
        "description": "Hide a memory from every read; the log keeps its bytes. On Strata in 4.0 it cannot be undone and is not erasure. Legacy engine only: faster decay that compounds per call, accelerated decay of co-activated neighbours over 72 hours, and reversal within 24 hours when its snapshot still matches (journaled cascade effects are reversed atomically when neighbor state still matches).",
        "properties": {
            "id": {
                "type": "string",
                "description": "Memory id to suppress (or reverse-suppress on the legacy engine)"
            },
            "reason": {"type": "string", "description": "Optional note on why; logged."},
            "reverse": {
                "type": "boolean",
                "default": false,
                "description": "Legacy engine only (Strata refuses it): reverse a previous suppression. Requires a matching snapshot within the 24-hour labile window; later state changes and legacy suppressions need review. Includes journaled neighbor cascades when their state still matches."
            },
            "cascade_derived_from": {
                "type": "boolean",
                "default": false,
                "description": "If true, extend this suppression along derived_from edges (blast traversal, depth cap 5, exact, cycle-safe) before suppressing. Each derived target is routed through the same Memory-PR review gate as a direct suppress: Fast mode suppresses them directly; Risk-Gated/Paranoid opens one pending Memory PR per target and suppresses NOTHING until approved. Ignored by reverse=true."
            }
        },
        "required": ["id"]
    })
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
struct SuppressArgs {
    id: String,
    #[serde(default)]
    reason: Option<String>,
    #[serde(default)]
    reverse: bool,
    #[serde(default, alias = "cascade_derived_from")]
    cascade_derived_from: bool,
}

#[allow(
    clippy::unused_async,
    reason = "MCP tool entrypoint keeps async signature for uniform dispatch"
)]
pub async fn execute(storage: &Arc<Storage>, args: Option<Value>) -> Result<Value, String> {
    let args: SuppressArgs = match args {
        Some(v) => serde_json::from_value(v).map_err(|e| format!("Invalid arguments: {e}"))?,
        None => return Err("Missing arguments".to_string()),
    };

    if args.id.trim().is_empty() {
        return Err("'id' must not be empty".to_string());
    }
    if !crate::tools::memory_unified::is_memory_id(&args.id) {
        return Err(format!("Invalid memory ID format: {}", args.id));
    }

    let sys = ActiveForgettingSystem::new();
    let strata = crate::strata_memory::is_strata_backend(storage.as_ref());

    if args.reverse {
        if strata {
            return Err("unavailable_in_4_0: suppress reverse is not available on Strata in Vestige 4.0: a Strata suppression cannot be undone. The memory's bytes stay on the log; it is only hidden from reads.".to_string());
        }
        let node = storage
            .reverse_suppression(&args.id, sys.labile_hours)
            .map_err(|e| format!("Reverse failed: {e}"))?;
        let still_suppressed = node.suppression_count > 0;
        return Ok(json!({
            "success": true,
            "action": "reverse",
            "id": args.id,
            "suppressionCount": node.suppression_count,
            "stillSuppressed": still_suppressed,
            "reversalScope": "local_state_and_journaled_cascades",
            "journaledCascadeReversal": "atomic",
            "unrecordedEffectsReversed": false,
            "retentionStrength": node.retention_strength,
            "retrievalStrength": node.retrieval_strength,
            "stability": node.stability,
            "message": if still_suppressed {
                format!(
                    "Reversal applied. {} suppression(s) remain on this memory.",
                    node.suppression_count
                )
            } else {
                "Local suppression reversed. Journaled cascade effects are reversed atomically when neighbor state still matches.".to_string()
            },
        }));
    }

    let before_count = if strata {
        0
    } else {
        storage
            .get_node(&args.id)
            .map_err(|e| format!("Failed to load memory: {e}"))?
            .map_or(0, |n| n.suppression_count)
    };

    let cascade = args
        .cascade_derived_from
        .then(|| derive_and_gate_cascade(storage, &args.id, args.reason.as_deref()))
        .transpose()?;

    let node = storage
        .suppress_memory(&args.id)
        .map_err(|e| format!("Suppress failed: {e}"))?;
    let _ = vestige_hook::rules::remove_memory_rules(storage.data_dir(), &args.id);

    if strata {
        let receipt_id = node
            .source
            .clone()
            .filter(|id| id.starts_with("eff-"))
            .ok_or_else(|| "suppress admitted but the retire receipt is missing".to_string())?;
        tracing::info!(
            id = %node.id,
            receipt_id = %receipt_id,
            reason = args.reason.as_deref().unwrap_or(""),
            "Memory suppressed"
        );
        let mut response = json!({
            "success": true,
            "action": "suppress",
            "id": node.id,
            "nodeId": node.id,
            "receiptId": receipt_id,
            "rule": "suppress",
            "message": "Retired; can't be retrieved.",
            "reason": args.reason,
        });
        if let (Some(cascade), Some(obj)) = (cascade, response.as_object_mut()) {
            obj.insert("cascadeDerivedFrom".to_string(), cascade);
        }
        return Ok(response);
    }

    let estimated_cascade = storage
        .get_connections_for_memory(&args.id)
        .unwrap_or_default()
        .len()
        .min(100);
    let reversible_until = node
        .suppressed_at
        .map_or_else(chrono::Utc::now, |t| sys.reversible_until(t));
    let retrieval_penalty = sys.retrieval_penalty(node.suppression_count);

    tracing::info!(
        id = %args.id,
        count = node.suppression_count,
        reason = args.reason.as_deref().unwrap_or(""),
        "Memory suppressed"
    );

    Ok(json!({
        "success": true,
        "action": "suppress",
        "id": args.id,
        "suppressionCount": node.suppression_count,
        "priorCount": before_count,
        "retrievalPenalty": retrieval_penalty,
        "retentionStrength": node.retention_strength,
        "retrievalStrength": node.retrieval_strength,
        "stability": node.stability,
        "estimatedCascadeNeighbors": estimated_cascade,
        "cascadeDerivedFrom": cascade,
        "reversibleUntil": reversible_until.to_rfc3339(),
        "labileWindowHours": DEFAULT_LABILE_HOURS,
        "reason": args.reason,
        "message": format!(
            "Actively forgetting. Suppression #{} applied. ~{estimated_cascade} co-activated neighbors will fade over the next 72h via Rac1 cascade. Reversible for {DEFAULT_LABILE_HOURS}h.",
            node.suppression_count
        ),
        "citation": "Anderson et al. 2025, Nat Rev Neurosci, DOI: 10.1038/s41583-025-00929-y"
    }))
}

fn derive_and_gate_cascade(
    storage: &Arc<Storage>,
    id: &str,
    reason: Option<&str>,
) -> Result<Value, String> {
    let report = storage
        .blast_radius_with_link_types(id, false, &["derived_from"])
        .map_err(|e| format!("cascade traversal failed: {e}"))?;
    let targets: Vec<_> = report.affected.into_iter().filter(|a| a.id != id).collect();
    let mode = crate::trace_recorder::read_review_mode(storage);
    let mut entries = Vec::with_capacity(targets.len());
    let mut allowed: Vec<String> = Vec::new();
    let mut held = 0usize;

    for target in targets {
        let gate_args = Some(json!({"id": target.id, "reason": reason}));
        match crate::trace_recorder::gate_pending_memory_mutation(
            storage,
            None,
            "suppress_cascade_derived_from",
            "suppress",
            &gate_args,
            mode,
        ) {
            Ok(None) => {
                allowed.push(target.id.clone());
                entries.push(json!({
                    "id": target.id,
                    "via": target.via,
                    "depth": target.depth,
                    "outcome": "suppressed",
                }));
            }
            Ok(Some(pending)) => {
                held += 1;
                entries.push(json!({
                    "id": target.id,
                    "via": target.via,
                    "depth": target.depth,
                    "outcome": "pending_review",
                    "requiresReview": true,
                    "memoryPr": pending.get("memoryPrsOpened").and_then(|v| v.get(0)).and_then(|v| v.get("id")).cloned().unwrap_or(Value::Null),
                }));
            }
            Err(error) => {
                held += 1;
                entries.push(json!({
                    "id": target.id,
                    "via": target.via,
                    "depth": target.depth,
                    "outcome": "gate_error",
                    "requiresReview": true,
                    "error": error,
                }));
            }
        }
    }

    if !allowed.is_empty() {
        let refs: Vec<&str> = allowed.iter().map(String::as_str).collect();
        for outcome in storage.retire_affected(&refs, reason.unwrap_or("derived_from cascade")) {
            if !outcome.suppressed
                && let Some(entry) = entries
                    .iter_mut()
                    .find(|e| e.get("id").and_then(Value::as_str) == Some(outcome.id.as_str()))
                && let Some(obj) = entry.as_object_mut()
            {
                obj.insert("outcome".to_string(), json!("failed"));
                obj.insert("error".to_string(), json!(outcome.error));
            }
        }
    }

    Ok(json!({
        "linkType": "derived_from",
        "targets": entries,
        "suppressed": entries.len() - held,
        "heldForReview": held,
        "note": if held > 0 {
            "Held targets were NOT suppressed; approve their Memory PRs (forget) or keep them (promote)."
        } else {
            "All derived_from targets suppressed through the existing suppression mechanism (no deletions)."
        },
    }))
}
