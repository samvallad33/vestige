//! Unified `memory_status` Tool — health, retention, timeline, changelog, provenance, coverage, focusing, stats, and tools views.

use std::sync::Arc;
use tokio::sync::Mutex;

use serde_json::{Value, json};
use vestige_core::{DEFAULT_MEMORY_SCOPE, OutputConfig, Storage};

use crate::cognitive::CognitiveEngine;

const MAX_PROVENANCE_RESULTS: usize = 50;

pub fn tool_guide(catalog: &Value, args: &Value) -> Result<Value, String> {
    let selected = match args.get("tool") {
        None => None,
        Some(Value::String(name)) if !name.trim().is_empty() => Some(name.as_str()),
        Some(_) => return Err("tool must be a non-empty advertised tool name".into()),
    };
    let definitions = catalog
        .get("tools")
        .and_then(Value::as_array)
        .ok_or("Tool catalog unavailable")?;
    let mut entries = Vec::new();
    for definition in definitions {
        if selected.is_some_and(|name| definition.get("name").and_then(Value::as_str) != Some(name))
        {
            continue;
        }
        let Some(schema) = definition.get("inputSchema") else {
            continue;
        };
        let mut selectors = serde_json::Map::new();
        for field in ["action", "mode", "view"] {
            if let Some(field_schema) = schema.get("properties").and_then(|p| p.get(field))
                && let Some(values) = field_schema.get("enum").and_then(Value::as_array)
            {
                selectors.insert(
                    field.into(),
                    json!({
                        "values": values,
                        "default": field_schema.get("default").cloned().unwrap_or(Value::Null),
                    }),
                );
            }
        }
        let mut entry = json!({
            "name": definition.get("name").cloned().unwrap_or(Value::Null),
            "description": definition.get("description").cloned().unwrap_or(Value::Null),
            "selectors": selectors,
            "toolAnnotations": definition.get("annotations").cloned().unwrap_or(Value::Null),
        });
        if let (Some(name), Some(entry_obj)) = (selected, entry.as_object_mut()) {
            entry_obj.insert(
                "inputSchema".to_string(),
                crate::tools::compact::full_schema(name).unwrap_or_else(|| schema.clone()),
            );
        }
        entries.push(entry);
    }
    if entries.is_empty() {
        return Err(format!(
            "Unknown advertised tool '{}'; omit tool to list available names",
            selected.unwrap_or_default()
        ));
    }
    Ok(json!({
        "view": "tools",
        "catalogVersion": env!("CARGO_PKG_VERSION"),
        "source": "tools/list",
        "compiledFeatures": {
            "embeddings": false,
            "vectorSearch": false,
            "connectors": cfg!(feature = "connectors"),
            "cloudSync": cfg!(feature = "cloud-sync"),
        },
        "availabilityNote": "Compiled features are not runtime readiness. Merge candidates, merge plans and plan apply need embeddings, which this build does not ship; the exact-equality dedup scan, tag maintenance and undo work without them. Inspect health for runtime state. Connector calls additionally require configured upstream access.",
        "tools": entries,
        "guidance": "Choose tools for the task; there is no call quota. To inspect arguments, call session(action='status', view='tools', tool='<name>'). Descriptions and schemas describe capabilities, not authorization. Mixed tools include both reads and writes; inspect the selected action and confirmation requirements. Memory matches, graph links, retention scores and receipt replay do not establish truth or causality."
    }))
}

pub fn schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "view": {
                "type": "string",
                "enum": ["health", "retention", "timeline", "changelog", "provenance", "coverage", "focusing", "stats", "tools"],
                "default": "health",
                "description": "'tools': current tool/action inventory, or one full schema with tool. 'health' (default): system health, stats, decay preview, warnings, structured diagnostics (with entity IDs and next actions), recommendations. 'retention': average, distribution, trend. 'timeline': memories by date, bounded by limit (returned/truncated are explicit). 'changelog': audit trail of consolidations, dreams, state transitions, and merge/supersede/undo/tag operations; with memory_id it is legacy engine only (on Strata use 'provenance' with memoryId). 'coverage': anchor coverage (nodes with code_memory_anchors / total), memory edge counts by link type, and index freshness (newest git-commit record age, newest agent trace age). 'focusing': Gendlin Clearing-a-Space titrated crux inventory and deterministic EXP 1-7 process audit. 'stats': hygiene counts by type, tag, age, retention, and lifecycle, bounded detail lists, recommended actions with example IDs, and recent tag operations."
            },
            "tool": {
                "type": "string",
                "description": "[tools view] Exact advertised tool name. Omit for a compact inventory of every tool and action; specify a name for its complete input schema. This is discovery, not tool execution."
            },
            "schema_introspection": {"type": "boolean", "description": "[health] Include the response-schema description."},
            "start": {"type": "string", "description": "[timeline, changelog] Range start (ISO 8601)."},
            "end": {"type": "string", "description": "[timeline, changelog] Range end (ISO 8601)."},
            "node_type": {"type": "string", "description": "[timeline] Filter by node type."},
            "tags": {"type": "array", "items": {"type": "string"}, "description": "[timeline view] Filter by tags (ANY match)."},
            "detail_level": {"type": "string", "enum": ["brief", "summary", "full"], "description": "[timeline] Detail level (default 'summary')."},
            "memory_id": {"type": "string", "description": "[changelog] State transitions for this memory only. Legacy engine only; on Strata use view 'provenance' with memoryId."},
            "scope": {"type": "string", "default": "user", "description": "[stats, focusing] Scope to aggregate (default 'user'); ignored when all_scopes."},
            "all_scopes": {"type": "boolean", "default": false, "description": "[stats, focusing] Aggregate every scope. Default false."},
            "limit": {
                "type": "integer",
                "description": "Max results: timeline 50 (max 200), changelog 20 (max 100), stats lists 50 (max 200), focusing titration cap 8 (max 50). Ignored by health and retention.",
                "minimum": 1, "maximum": 200
            }
        }
    })
}

pub async fn execute(
    storage: &Arc<Storage>,
    cognitive: &Arc<Mutex<CognitiveEngine>>,
    output_config: &OutputConfig,
    args: Option<Value>,
) -> Result<Value, String> {
    let view = args
        .as_ref()
        .and_then(|a| a.get("view"))
        .and_then(Value::as_str)
        .unwrap_or("health")
        .to_string();

    match view.as_str() {
        "health" => super::maintenance::execute_system_status(storage, cognitive, args).await,
        "retention" => super::health::execute(storage, args).await,
        "timeline" => super::timeline::execute(storage, output_config, args).await,
        "changelog" => super::changelog::execute(storage, args).await,
        "stats" => super::hygiene_stats::execute(storage, args).await,
        "provenance" => execute_provenance(storage, args),
        "coverage" => execute_coverage(storage),
        "focusing" => execute_focusing(storage, args.as_ref()),
        other => Err(format!(
            "Unknown memory_status view '{other}'. Use health|retention|timeline|changelog|provenance|coverage|focusing|stats|tools."
        )),
    }
}

pub fn execute_coverage(storage: &Arc<Storage>) -> Result<Value, String> {
    let snapshot = storage.coverage_snapshot().map_err(|e| e.to_string())?;
    let edge_counts: serde_json::Map<String, Value> = snapshot
        .edge_counts_by_type
        .iter()
        .map(|(lt, count)| (lt.clone(), json!(count)))
        .collect();

    let commit_age = snapshot.newest_git_commit_record_age_days;
    let trace_age = snapshot.newest_agent_trace_age_hours;
    let staleness_note = match (commit_age, trace_age) {
        (None, None) => {
            "no git-commit records and no agent traces recorded yet; index freshness is unknown"
                .to_string()
        }
        (None, Some(_)) => {
            "no git-commit records in this store; commit coverage is unknown".to_string()
        }
        (Some(_), None) => "no agent trace events yet; Black Box freshness is unknown".to_string(),
        (Some(days), Some(hours)) => format!(
            "{}; {}",
            if days > 30 {
                format!("git-commit records are {days} days old")
            } else {
                "git-commit records are fresh".to_string()
            },
            if hours > 72.0 {
                format!("agent traces are {hours} hours old")
            } else {
                "agent traces are fresh".to_string()
            }
        ),
    };

    Ok(json!({
        "view": "coverage",
        "anchorCoveragePct": snapshot.anchor_coverage_pct,
        "anchoredNodes": snapshot.anchored_nodes,
        "totalNodes": snapshot.total_nodes,
        "edgeCountsByType": Value::Object(edge_counts),
        "indexFreshness": {
            "newestGitCommitRecord": snapshot.newest_git_commit_record,
            "newestGitCommitRecordAgeDays": commit_age,
            "newestAgentTraceAt": snapshot.newest_agent_trace_at,
            "newestAgentTraceAgeHours": trace_age,
            "stalenessNote": staleness_note,
        },
        "claimBoundary": "Coverage counts anchors, edges, and record ages. It measures how much of the store is anchored and how fresh the indexes are; it says nothing about memory truth or causal linkage.",
    }))
}

pub fn execute_focusing(storage: &Arc<Storage>, args: Option<&Value>) -> Result<Value, String> {
    let all_scopes = args
        .and_then(|a| a.get("all_scopes"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let scope = (!all_scopes).then(|| {
        args.and_then(|a| a.get("scope"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(DEFAULT_MEMORY_SCOPE)
    });
    let titration_cap = args
        .and_then(|a| a.get("limit"))
        .and_then(Value::as_u64)
        .map_or(8, |v| usize::try_from(v.clamp(1, 50)).unwrap_or(8));

    crate::cognitive_kernel::build_focusing_inventory(storage.as_ref(), scope, titration_cap)
}

pub fn execute_provenance(
    storage: &Arc<Storage>,
    mut args: Option<Value>,
) -> Result<Value, String> {
    if let Some(Value::Object(map)) = args.as_mut() {
        for (snake, camel) in [("memory_id", "memoryId"), ("actor_id", "actorId")] {
            if !map.contains_key(camel)
                && let Some(v) = map.get(snake).cloned()
            {
                map.insert(camel.to_string(), v);
            }
        }
    }
    if crate::strata_memory::is_strata_backend(storage.as_ref()) {
        return crate::strata_memory::execute_node_provenance(storage.as_ref(), args.as_ref());
    }
    let memory_id = args
        .as_ref()
        .and_then(|a| a.get("memoryId"))
        .and_then(Value::as_str);
    let actor_id = args
        .as_ref()
        .and_then(|a| a.get("actorId"))
        .and_then(Value::as_str);
    let limit = args
        .as_ref()
        .and_then(|a| a.get("limit"))
        .and_then(Value::as_u64)
        .map_or(MAX_PROVENANCE_RESULTS, |v| {
            usize::try_from(v).unwrap_or(MAX_PROVENANCE_RESULTS)
        });

    let events = storage
        .list_endorsement_events(memory_id, actor_id, limit)
        .map_err(|e| e.to_string())?;
    let snapshot = storage.actor_policy_snapshot().map_err(|e| e.to_string())?;
    let process_actor = storage.process_actor_did();

    let events_json: Vec<Value> = events
        .iter()
        .map(|ev| {
            json!({
                "eventId": ev.event_id,
                "memoryId": ev.memory_id,
                "actorId": ev.actor_did,
                "claimedRole": ev.claimed_role,
                "effectiveRole": ev.effective_role,
                "resolvedWeight": ev.resolved_weight,
                "resolutionDisposition": ev.resolution_disposition,
                "policyVersion": ev.policy_version,
                "kind": ev.endorsement_kind,
                "revisionDigest": ev.revision_digest,
                "independentPrior": ev.independent_prior,
                "tool": ev.tool,
                "receiptId": ev.receipt_id,
                "createdAt": ev.created_at,
            })
        })
        .collect();

    let weights_json: serde_json::Map<String, Value> = snapshot
        .weights
        .iter()
        .map(|(r, w)| (r.clone(), json!(w)))
        .collect();
    let memberships_json: serde_json::Map<String, Value> = snapshot
        .memberships
        .iter()
        .map(|(a, roles)| (a.clone(), json!(roles)))
        .collect();

    Ok(json!({
        "view": "provenance",
        "processActor": process_actor,
        "processActorBound": process_actor.is_some(),
        "policy": {
            "version": snapshot.policy_version,
            "roleWeights": weights_json,
            "membership": memberships_json,
            "note": "Operator-controlled. No tool call can grant roles or change weights; edits happen directly in the store and bump the version.",
        },
        "endorsements": events_json,
        "count": events_json.len(),
        "claimBoundary": "Provenance records who made or endorsed a claim and at what resolved authority. It never establishes that a claim is true. Unregistered actors are neutral at 1.0; self-support carries zero independent prior.",
    }))
}
