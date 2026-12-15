//! Blast Radius MCP tool — exact downstream reach over recorded lineage edges
//! (`derived_from`, `backfill_candidate`, `evidence_of`), plus review-gated retirement.

use serde::Deserialize;
use serde_json::{Value, json};
use std::sync::Arc;

use vestige_core::{BLAST_LINK_TYPES, BLAST_MAX_DEPTH, Storage};

pub fn schema() -> Value {
    json!({
        "type": "object",
        "description": "Exact blast radius of a cause/source memory: BFS over lineage edges (derived_from, backfill_candidate, evidence_of), source->target direction, depth cap 5, cycle-safe; records sharing the root's commit sha are depth-0 siblings. action='report' (default) is read-only. action='retire' suppresses listed ids through the same Memory-PR review gate as suppress/purge (never deletes).",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["report", "retire"],
                "default": "report",
                "description": "report: read-only reach. retire: explicit suppression of listed ids, each routed through the review gate."
            },
            "root_id": {
                "type": "string",
                "description": "Memory UUID of the cause/source record (the SOURCE side of recorded lineage edges). Required for report unless commit_sha is given."
            },
            "commit_sha": {
                "type": "string",
                "description": "Commit sha prefix (>= 6 hex chars); resolves to the newest record whose 'commit <sha>' line matches. Alternative to root_id."
            },
            "open_only": {
                "type": "boolean",
                "default": true,
                "description": "Filter non-root entries to valid_until IS NULL or > now. Default true."
            },
            "ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Required for action='retire': memory ids to retire (e.g. from a prior report). Each is gated and suppressed individually."
            },
            "reason": {
                "type": "string",
                "description": "Required for action='retire': why the blast is being retired; recorded on the pending Memory PRs and the retire journal."
            }
        }
    })
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
struct Args {
    #[serde(default)]
    action: Action,
    root_id: Option<String>,
    commit_sha: Option<String>,
    #[serde(default = "default_true")]
    open_only: bool,
    ids: Option<Vec<String>>,
    reason: Option<String>,
}

#[derive(Debug, Default, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
enum Action {
    #[default]
    Report,
    Retire,
}

const fn default_true() -> bool {
    true
}

const RETIRE_NOTICE: &str = "Retire suppresses through the review-gated path (Memory PRs, not deletions): held ids stay live until their PR is approved with `forget`, kept with `promote`, or held suppressed with `quarantine`. Fast mode executes directly, matching `suppress`.";

#[allow(
    clippy::unused_async,
    reason = "MCP tool entrypoint keeps async signature for uniform dispatch"
)]
pub async fn execute(storage: &Arc<Storage>, args: Option<Value>) -> Result<Value, String> {
    let v = args.ok_or_else(|| "Missing arguments".to_string())?;
    let args: Args = serde_json::from_value(v).map_err(|e| format!("Invalid arguments: {e}"))?;
    match args.action {
        Action::Report => report(storage, &args),
        Action::Retire => retire(storage, &args),
    }
}

fn non_empty_str(s: Option<&str>) -> Option<&str> {
    s.map(str::trim).filter(|s| !s.is_empty())
}

fn report(storage: &Arc<Storage>, args: &Args) -> Result<Value, String> {
    let (root_id, resolved_via) = match (
        non_empty_str(args.root_id.as_deref()),
        non_empty_str(args.commit_sha.as_deref()),
    ) {
        (Some(id), _) => (id.to_string(), "root_id".to_string()),
        (None, Some(sha)) => {
            let id = storage
                .resolve_commit_sha_root(sha)
                .map_err(|e| format!("commit_sha resolution failed: {e}"))?
                .ok_or_else(|| {
                    format!("no record has a 'commit <sha>' line starting with '{sha}'")
                })?;
            (id, format!("commit_sha:{sha}"))
        }
        (None, None) => return Err("provide root_id or commit_sha".to_string()),
    };

    let blast = storage
        .blast_radius(&root_id, args.open_only)
        .map_err(|e| format!("blast radius failed: {e}"))?;
    let commit_sha = storage
        .get_node(&root_id)
        .ok()
        .flatten()
        .and_then(|node| vestige_core::commit_sha_of(&node.content));

    Ok(json!({
        "tool": "blast_radius",
        "action": "report",
        "rootId": blast.root_id,
        "resolvedVia": resolved_via,
        "commitSha": commit_sha,
        "openOnly": args.open_only,
        "maxDepth": BLAST_MAX_DEPTH,
        "linkTypes": BLAST_LINK_TYPES,
        "total": blast.total,
        "affected": blast
            .affected
            .iter()
            .map(|a| json!({"id": a.id, "via": a.via, "depth": a.depth}))
            .collect::<Vec<_>>(),
        "traversal": "exact BFS over source->target lineage edges; no scoring; edges are recorded hypotheses, not proven causes",
        "retireHint": "retire is a separate explicit action: {action:'retire', ids:[...], reason:'...'} — every id goes through the Memory-PR review gate before suppression.",
    }))
}

fn retire(storage: &Arc<Storage>, args: &Args) -> Result<Value, String> {
    let ids = args.ids.as_ref().ok_or_else(|| {
        "action='retire' requires 'ids' (memory ids, e.g. from a prior blast report)".to_string()
    })?;
    if ids.is_empty() {
        return Err("'ids' must not be empty".to_string());
    }
    let reason = non_empty_str(args.reason.as_deref())
        .ok_or_else(|| "action='retire' requires 'reason'".to_string())?;

    for id in ids {
        if uuid::Uuid::parse_str(id.trim()).is_err() {
            return Err(format!("Invalid memory ID format: {id}"));
        }
    }

    let mode = crate::trace_recorder::read_review_mode(storage);
    let mut results = Vec::with_capacity(ids.len());
    let mut to_execute = Vec::new();
    let mut held_ids = Vec::new();

    for id in ids.iter().map(|id| id.trim().to_string()) {
        let gate_args = Some(json!({"id": id, "reason": reason}));
        match crate::trace_recorder::gate_pending_memory_mutation(
            storage,
            None,
            "blast_radius_retire",
            "suppress",
            &gate_args,
            mode,
        ) {
            Ok(None) => to_execute.push(id),
            Ok(Some(held)) => {
                let pr_id = held
                    .get("memoryPrsOpened")
                    .and_then(|v| v.get(0))
                    .and_then(|v| v.get("id"))
                    .and_then(Value::as_str)
                    .map(str::to_string);
                held_ids.push(id.clone());
                results.push(json!({
                    "id": id,
                    "outcome": "pending_review",
                    "requiresReview": true,
                    "memoryPr": pr_id,
                    "message": held.get("message").cloned().unwrap_or(Value::Null),
                }));
            }
            Err(error) => {
                held_ids.push(id.clone());
                results.push(json!({
                    "id": id,
                    "outcome": "gate_error",
                    "requiresReview": true,
                    "error": error,
                }));
            }
        }
    }

    let mut executed_count = 0_usize;
    if !to_execute.is_empty() {
        let refs: Vec<&str> = to_execute.iter().map(String::as_str).collect();
        for outcome in storage.retire_affected(&refs, reason) {
            if outcome.suppressed {
                executed_count += 1;
                results.push(json!({
                    "id": outcome.id,
                    "outcome": "suppressed",
                    "requiresReview": false,
                    "suppressionCount": outcome.suppression_count,
                }));
            } else {
                results.push(json!({
                    "id": outcome.id,
                    "outcome": "failed",
                    "requiresReview": false,
                    "suppressionCount": outcome.suppression_count,
                    "error": outcome.error,
                }));
            }
        }
    }

    Ok(json!({
        "tool": "blast_radius",
        "action": "retire",
        "reason": reason,
        "reviewMode": format!("{mode:?}").to_lowercase(),
        "executed": executed_count,
        "heldForReview": held_ids.len(),
        "results": results,
        "requiresReviewFor": held_ids,
        "notice": RETIRE_NOTICE,
    }))
}
