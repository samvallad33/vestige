//! Dashboard API endpoint handlers
//!
//! v2.0: Adds cognitive operation endpoints (dream, explore, predict, importance, consolidation)

use std::cmp::Reverse;
use std::collections::{BTreeMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path as FsPath, PathBuf};

use axum::extract::{Path, Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Json, Redirect, Response};
use chrono::{DateTime, Duration, Utc};
use serde::Deserialize;
use serde_json::Value;
use vestige_core::{KnowledgeNode, StorageError};

use super::events::VestigeEvent;
use super::state::AppState;

// ============================================================================
// ERRORS
// ============================================================================

/// A dashboard API failure: a status, plus a JSON `{error, code}` body when
/// there is something to say. A feature Vestige 4.0 withholds answers with
/// its reason (`similarity_disabled`, `unavailable_in_4_0`, `pending_strata`),
/// in the words an MCP caller sees, never with a bare 500 a page would have to
/// guess at. The dashboard's fetcher shows `error` as it is.
#[derive(Debug)]
pub struct ApiError {
    status: StatusCode,
    body: Option<Value>,
}

impl From<StatusCode> for ApiError {
    fn from(status: StatusCode) -> Self {
        Self { status, body: None }
    }
}

impl ApiError {
    /// The HTTP status this failure answers with.
    pub fn status(&self) -> StatusCode {
        self.status
    }
}

/// Compares the status alone, so a caller can still ask "was it a 404?".
impl PartialEq<StatusCode> for ApiError {
    fn eq(&self, other: &StatusCode) -> bool {
        self.status == *other
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        match self.body {
            Some(body) => (self.status, Json(body)).into_response(),
            None => self.status.into_response(),
        }
    }
}

/// The refusals Vestige 4.0 gives for what it withholds on a Strata log.
const WITHHELD_CODES: [&str; 3] = [
    "similarity_disabled",
    "unavailable_in_4_0",
    "pending_strata",
];

/// What a store's trait default says when that store lacks the method.
const NOT_IMPLEMENTED_SUFFIX: &str = " is not implemented by this backend";

impl ApiError {
    #[allow(
        clippy::needless_pass_by_value,
        reason = "callers pass owned String into serde_json::json!"
    )]
    fn reason(status: StatusCode, code: &str, error: String) -> Self {
        Self {
            status,
            body: Some(serde_json::json!({ "error": error, "code": code })),
        }
    }

    /// A withheld feature, recognised by the refusal's own words: a 4.0
    /// refusal code (kept from where it starts, so a wrapped message still
    /// reads cleanly) or a store method this store does not implement.
    fn withheld(message: &str) -> Option<Self> {
        for code in WITHHELD_CODES {
            if let Some(at) = message.find(code) {
                return Some(Self::reason(
                    StatusCode::NOT_IMPLEMENTED,
                    code,
                    message[at..].to_string(),
                ));
            }
        }
        let method = message.strip_suffix(NOT_IMPLEMENTED_SUFFIX)?;
        let method = method.rsplit(": ").next().unwrap_or(method);
        let what = withheld_what(method).map_or_else(
            || format!("{method} is not available on a Strata log"),
            str::to_string,
        );
        Some(Self::reason(
            StatusCode::NOT_IMPLEMENTED,
            "unavailable_in_4_0",
            format!("unavailable_in_4_0: {what} in Vestige 4.0"),
        ))
    }

    fn internal(detail: &dyn std::fmt::Display) -> Self {
        // The detail can name paths; it goes to the log, not the page.
        tracing::warn!(error = %detail, "dashboard request failed");
        Self::reason(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal",
            "internal: the request failed; the Vestige log has the detail".to_string(),
        )
    }
}

/// What a store method that a Strata log lacks would have given, in words.
fn withheld_what(method: &str) -> Option<&'static str> {
    Some(match method {
        "get_dream_history" => "past dream cycles are not recorded on a Strata log",
        "get_recent_connections" => "link history is not recorded on a Strata log",
        "get_state_transitions" => "per-memory state transitions are not recorded on a Strata log",
        "reverse_suppression" => {
            "a Strata suppression cannot be undone (the memory's bytes stay on the log, hidden from every read)"
        }
        _ => return None,
    })
}

/// Map a store error to the answer the page shows.
#[allow(
    clippy::needless_pass_by_value,
    reason = "passed directly as Result::map_err(storage_error) callback"
)]
fn storage_error(err: StorageError) -> ApiError {
    match &err {
        StorageError::NotFound(what) => ApiError::reason(
            StatusCode::NOT_FOUND,
            "not_found",
            format!("not_found: {what}"),
        ),
        StorageError::SecretDetected { .. }
        | StorageError::InvalidScope(_)
        | StorageError::InvalidEdge(_) => ApiError::reason(
            StatusCode::UNPROCESSABLE_ENTITY,
            "invalid_input",
            err.to_string(),
        ),
        StorageError::Refused(message) => {
            ApiError::withheld(message).unwrap_or_else(|| ApiError::internal(&err))
        }
        StorageError::Init(message) => {
            if let Some(withheld) = ApiError::withheld(message) {
                withheld
            } else if message.starts_with("gate_denied") || message.starts_with("gate_held") {
                let code = if message.starts_with("gate_denied") {
                    "gate_denied"
                } else {
                    "gate_held"
                };
                ApiError::reason(StatusCode::CONFLICT, code, message.clone())
            } else {
                ApiError::internal(&err)
            }
        }
        _ => ApiError::internal(&err),
    }
}

/// Map an MCP tool's refusal (the text an MCP caller would see).
fn tool_error(message: String) -> ApiError {
    ApiError::withheld(&message).unwrap_or_else(|| {
        ApiError::reason(StatusCode::INTERNAL_SERVER_ERROR, "tool_error", message)
    })
}

/// Every retrievable memory in the store, newest first. The dashboard's
/// totals and distributions are over the whole store, never over a page.
fn all_memories(
    storage: &std::sync::Arc<vestige_core::Storage>,
) -> Result<Vec<KnowledgeNode>, ApiError> {
    storage.get_all_nodes(i32::MAX, 0).map_err(storage_error)
}

/// How many memories the store holds, for a list's `total`.
fn memory_count(storage: &std::sync::Arc<vestige_core::Storage>) -> Result<i64, ApiError> {
    Ok(storage.get_stats().map_err(storage_error)?.total_nodes)
}

/// Redirect root to the SvelteKit dashboard
pub async fn serve_dashboard() -> Redirect {
    Redirect::permanent("/dashboard")
}

#[derive(Debug, Deserialize)]
pub struct MemoryListParams {
    pub q: Option<String>,
    /// An exact handle: a memory id, a unique id prefix, or an exact tag,
    /// resolved across the whole store the way `recall` resolves it. Free
    /// text never matches.
    pub handle: Option<String>,
    pub node_type: Option<String>,
    pub tag: Option<String>,
    pub min_retention: Option<f64>,
    pub sort: Option<String>,
    pub limit: Option<i32>,
    pub offset: Option<i32>,
}

fn memory_list_row(n: &KnowledgeNode) -> Value {
    serde_json::json!({
        "id": n.id,
        "content": n.content,
        "nodeType": n.node_type,
        "tags": n.tags,
        "retentionStrength": n.retention_strength,
        "storageStrength": n.storage_strength,
        "retrievalStrength": n.retrieval_strength,
        "createdAt": n.created_at.to_rfc3339(),
        "updatedAt": n.updated_at.to_rfc3339(),
        "source": n.source,
        "reviewCount": n.reps,
    })
}

/// List memories with optional search.
///
/// `total` is every memory the request matches across the whole store;
/// `returned` is the length of this page.
pub async fn list_memories(
    State(state): State<AppState>,
    Query(params): Query<MemoryListParams>,
) -> Result<Json<Value>, ApiError> {
    let limit = params.limit.unwrap_or(50).clamp(1, 200);
    let offset = params.offset.unwrap_or(0).max(0);

    if let Some(handle) = params.handle.as_ref() {
        return Ok(Json(resolve_memory_handle(&state, handle, limit, offset)?));
    }

    if let Some(query) = params.q.as_ref().filter(|q| !q.trim().is_empty()) {
        // Use hybrid search
        let results = state
            .storage
            .hybrid_search(query, limit, 0.3, 0.7)
            .map_err(storage_error)?;

        let formatted: Vec<Value> = results
            .into_iter()
            .filter(|r| {
                if let Some(min_ret) = params.min_retention {
                    r.node.retention_strength >= min_ret
                } else {
                    true
                }
            })
            // Honor node_type/tag filters on the search path too. Previously
            // these were applied only in the no-query branch, so a filtered
            // search (?q=foo&node_type=decision&tag=x) silently returned
            // non-matching rows.
            .filter(|r| {
                params
                    .node_type
                    .as_ref()
                    .is_none_or(|nt| &r.node.node_type == nt)
            })
            .filter(|r| {
                params
                    .tag
                    .as_ref()
                    .is_none_or(|tag| r.node.tags.iter().any(|t| t == tag))
            })
            .map(|r| {
                let mut row = memory_list_row(&r.node);
                if let Some(obj) = row.as_object_mut() {
                    obj.insert(
                        "combinedScore".to_string(),
                        serde_json::json!(r.combined_score),
                    );
                }
                row
            })
            .collect();

        return Ok(Json(serde_json::json!({
            "total": formatted.len(),
            "returned": formatted.len(),
            "memories": formatted,
        })));
    }

    let filtered =
        params.node_type.is_some() || params.tag.is_some() || params.min_retention.is_some();
    let (nodes, total) = if filtered {
        // A filter applies to the whole store, then the page is cut, so a
        // tag or type that only older memories carry is still found and
        // `total` counts every match.
        let mut nodes = all_memories(&state.storage)?;
        if let Some(ref node_type) = params.node_type {
            nodes.retain(|n| n.node_type == *node_type);
        }
        if let Some(ref tag) = params.tag {
            nodes.retain(|n| n.tags.iter().any(|t| t == tag));
        }
        if let Some(min_ret) = params.min_retention {
            nodes.retain(|n| n.retention_strength >= min_ret);
        }
        let total = i64::try_from(nodes.len()).unwrap_or(i64::MAX);
        let page = nodes
            .into_iter()
            .skip(usize::try_from(offset.max(0)).unwrap_or(0))
            .take(usize::try_from(limit.max(0)).unwrap_or(0))
            .collect::<Vec<_>>();
        (page, total)
    } else {
        let page = state
            .storage
            .get_all_nodes(limit, offset)
            .map_err(storage_error)?;
        (page, memory_count(&state.storage)?)
    };

    let formatted: Vec<Value> = nodes.iter().map(memory_list_row).collect();

    Ok(Json(serde_json::json!({
        "total": total,
        "returned": formatted.len(),
        "memories": formatted,
    })))
}

/// Resolve a search handle the way `recall` does: an exact memory id, a
/// unique id prefix (8 characters or more), or an exact tag, across the
/// whole store. An ambiguous prefix returns its candidates. Anything else
/// resolves to nothing: Vestige 4.0 has no free-text or similarity search.
fn resolve_memory_handle(
    state: &AppState,
    handle: &str,
    limit: i32,
    offset: i32,
) -> Result<Value, ApiError> {
    use vestige_core::storage::{HANDLE_REQUIRED_DETAIL, HandleKind};

    let resolution = state.storage.resolve_handle(handle);
    let ambiguous = resolution.ids.is_empty() && !resolution.candidates.is_empty();
    let ids: Vec<String> = if ambiguous {
        resolution
            .candidates
            .iter()
            .filter(|(_, kind)| *kind == HandleKind::Memory)
            .map(|(id, _)| id.clone())
            .collect()
    } else if matches!(resolution.kind, HandleKind::Memory | HandleKind::Tag) {
        resolution.ids.clone()
    } else {
        Vec::new()
    };
    let mut memories = Vec::new();
    for id in ids
        .iter()
        .skip(usize::try_from(offset.max(0)).unwrap_or(0))
        .take(usize::try_from(limit.max(0)).unwrap_or(0))
    {
        if let Some(node) = state.storage.get_node(id).map_err(storage_error)? {
            memories.push(memory_list_row(&node));
        }
    }
    let kind = if ids.is_empty() {
        HandleKind::Unknown
    } else {
        resolution.kind
    };
    let handle_required = if ids.is_empty() {
        Some(
            resolution
                .handle_required
                .unwrap_or_else(|| HANDLE_REQUIRED_DETAIL.to_string()),
        )
    } else {
        None
    };
    Ok(serde_json::json!({
        "total": ids.len(),
        "returned": memories.len(),
        "memories": memories,
        "resolution": {
            "handle": handle.trim(),
            "kind": kind.as_str(),
            "exact": resolution.exact && !ambiguous,
            "ambiguous": ambiguous,
            "handleRequired": handle_required,
        },
    }))
}

/// Get a single memory by ID
pub async fn get_memory(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let node = state
        .storage
        .get_node(&id)
        .map_err(storage_error)?
        .ok_or(StatusCode::NOT_FOUND)?;

    Ok(Json(serde_json::json!({
        "id": node.id,
        "content": node.content,
        "nodeType": node.node_type,
        "tags": node.tags,
        "retentionStrength": node.retention_strength,
        "storageStrength": node.storage_strength,
        "retrievalStrength": node.retrieval_strength,
        "sentimentScore": node.sentiment_score,
        "sentimentMagnitude": node.sentiment_magnitude,
        "source": node.source,
        "createdAt": node.created_at.to_rfc3339(),
        "updatedAt": node.updated_at.to_rfc3339(),
        "lastAccessedAt": node.last_accessed.to_rfc3339(),
        "nextReviewAt": node.next_review.map(|dt| dt.to_rfc3339()),
        "reviewCount": node.reps,
        "validFrom": node.valid_from.map(|dt| dt.to_rfc3339()),
        "validUntil": node.valid_until.map(|dt| dt.to_rfc3339()),
    })))
}

/// Delete a memory by ID
pub async fn delete_memory(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let deleted = state.storage.delete_node(&id).map_err(storage_error)?;

    if deleted {
        let _ = vestige_rules::remove_memory_rules(state.storage.data_dir(), &id);
        state.emit(VestigeEvent::MemoryDeleted {
            id: id.clone(),
            timestamp: chrono::Utc::now(),
        });
        Ok(Json(serde_json::json!({ "deleted": true, "id": id })))
    } else {
        Err(StatusCode::NOT_FOUND.into())
    }
}

/// Promote a memory
pub async fn promote_memory(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let node = state.storage.promote_memory(&id).map_err(storage_error)?;

    state.emit(VestigeEvent::MemoryPromoted {
        id: node.id.clone(),
        new_retention: node.retention_strength,
        timestamp: chrono::Utc::now(),
    });

    Ok(Json(serde_json::json!({
        "promoted": true,
        "id": node.id,
        "retentionStrength": node.retention_strength,
    })))
}

/// Demote a memory
pub async fn demote_memory(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let node = state.storage.demote_memory(&id).map_err(storage_error)?;

    state.emit(VestigeEvent::MemoryDemoted {
        id: node.id.clone(),
        new_retention: node.retention_strength,
        timestamp: chrono::Utc::now(),
    });

    Ok(Json(serde_json::json!({
        "demoted": true,
        "id": node.id,
        "retentionStrength": node.retention_strength,
    })))
}

/// Actively suppress a memory via top-down inhibitory control.
///
/// Optional JSON body: `{"reason": "..."}`. Each call compounds — the
/// `suppression_count` field on the memory increments, FSRS takes a hit,
/// and the background Rac1 worker fades co-activated neighbors over the
/// next 72 hours. Emits a `MemorySuppressed` event so the 3D graph plays
/// the violet implosion animation.
///
/// Reversible within the 24-hour labile window via `unsuppress_memory` on a
/// legacy v3 store. On a 4.0 Strata log a suppression retires the memory and
/// cannot be undone: the answer says `reversible: false` and carries no
/// reversal deadline.
///
/// Fixes the v2.0.5 UI gap: `suppress` had full graph event handlers and
/// MCP tool exposure, but zero HTTP endpoint and no dashboard trigger.
pub async fn suppress_memory(
    State(state): State<AppState>,
    Path(id): Path<String>,
    body: Option<Json<Value>>,
) -> Result<Json<Value>, ApiError> {
    use vestige_core::neuroscience::active_forgetting::{
        ActiveForgettingSystem, DEFAULT_LABILE_HOURS,
    };

    let reason = body
        .as_ref()
        .and_then(|Json(v)| v.get("reason"))
        .and_then(|r| r.as_str())
        .map(String::from);

    let sys = ActiveForgettingSystem::new();

    // Pre-count to surface in the response + for the event payload.
    let before_count = state
        .storage
        .get_node(&id)
        .map_err(storage_error)?
        .map_or(0, |n| n.suppression_count);

    let node = state.storage.suppress_memory(&id).map_err(storage_error)?;
    let _ = vestige_rules::remove_memory_rules(state.storage.data_dir(), &node.id);
    if node.id != id {
        let _ = vestige_rules::remove_memory_rules(state.storage.data_dir(), &id);
    }

    // Estimate cascade size for the UX; capped at 100 so the number is
    // stable even on highly-connected nodes.
    let estimated_cascade = state
        .storage
        .get_connections_for_memory(&id)
        .map_or(0, |edges| edges.len().min(100));

    // A Strata suppression is a retirement: no labile window to undo it in.
    let reversible = !crate::strata_memory::is_strata_backend(state.storage.as_ref());
    let reversible_until = node
        .suppressed_at
        .map_or_else(chrono::Utc::now, |t| sys.reversible_until(t));
    let retrieval_penalty = sys.retrieval_penalty(node.suppression_count);

    tracing::info!(
        id = %id,
        count = node.suppression_count,
        reason = reason.as_deref().unwrap_or(""),
        "Memory suppressed via dashboard"
    );

    state.emit(VestigeEvent::MemorySuppressed {
        id: node.id.clone(),
        suppression_count: node.suppression_count,
        estimated_cascade,
        reversible_until,
        timestamp: chrono::Utc::now(),
    });

    Ok(Json(serde_json::json!({
        "suppressed": true,
        "id": node.id,
        "suppressionCount": node.suppression_count,
        "priorCount": before_count,
        "retrievalPenalty": retrieval_penalty,
        "retentionStrength": node.retention_strength,
        "retrievalStrength": node.retrieval_strength,
        "stability": node.stability,
        "estimatedCascadeNeighbors": estimated_cascade,
        "reversible": reversible,
        "reversibleUntil": reversible.then(|| reversible_until.to_rfc3339()),
        "labileWindowHours": if reversible { DEFAULT_LABILE_HOURS } else { 0 },
        "reason": reason,
    })))
}

/// Reverse a prior suppression, if still inside the 24-hour labile
/// window. Emits `MemoryUnsuppressed` so the graph plays the rainbow
/// reversal burst. Returns the current suppression state so the UI
/// knows whether a single click fully cleared the suppression or whether
/// the memory still has compounded suppressions remaining.
pub async fn unsuppress_memory(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    use vestige_core::neuroscience::active_forgetting::ActiveForgettingSystem;

    let sys = ActiveForgettingSystem::new();
    let node = state
        .storage
        .reverse_suppression(&id, sys.labile_hours)
        .map_err(storage_error)?;

    let still_suppressed = node.suppression_count > 0;

    state.emit(VestigeEvent::MemoryUnsuppressed {
        id: node.id.clone(),
        remaining_count: node.suppression_count,
        timestamp: chrono::Utc::now(),
    });

    Ok(Json(serde_json::json!({
        "unsuppressed": true,
        "id": node.id,
        "suppressionCount": node.suppression_count,
        "stillSuppressed": still_suppressed,
        "retentionStrength": node.retention_strength,
        "retrievalStrength": node.retrieval_strength,
        "stability": node.stability,
    })))
}

#[derive(Debug, Deserialize)]
pub struct SanhedrinAppealRequest {
    pub reason: String,
    pub note: Option<String>,
    #[serde(rename = "receiptId")]
    pub receipt_id: Option<String>,
    #[serde(rename = "claimId")]
    pub claim_id: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct SanhedrinTelemetryParams {
    pub days: Option<i64>,
}

/// Return the latest Sanhedrin receipt written by the Stop-hook bridge.
pub async fn get_sanhedrin_latest() -> Result<Json<Value>, ApiError> {
    let state_dir = sanhedrin_state_dir();
    let latest_path = state_dir.join("latest.json");
    if !latest_path.exists() {
        return Ok(Json(serde_json::json!({
            "receipt": null,
            "stateDir": state_dir,
        })));
    }

    let raw = fs::read_to_string(&latest_path).map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    let receipt: Value =
        serde_json::from_str(&raw).map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    let schema_warning = sanhedrin_schema_warning(&receipt);

    Ok(Json(serde_json::json!({
        "receipt": receipt,
        "stateDir": state_dir,
        "receiptPath": latest_path,
        "htmlPath": state_dir.join("latest.html"),
        "schemaWarning": schema_warning,
    })))
}

/// Return rolling Sanhedrin receipts, appeals, and fail-open counters.
pub async fn get_sanhedrin_telemetry(
    Query(params): Query<SanhedrinTelemetryParams>,
) -> Result<Json<Value>, ApiError> {
    let state_dir = sanhedrin_state_dir();
    let days = params.days.unwrap_or(7).clamp(1, 90);
    let telemetry =
        tokio::task::spawn_blocking(move || build_sanhedrin_telemetry(&state_dir, days))
            .await
            .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    Ok(Json(telemetry))
}

fn build_sanhedrin_telemetry(state_dir: &FsPath, days: i64) -> Value {
    let cutoff = Utc::now() - Duration::days(days);
    let receipts_dir = state_dir.join("receipts");
    let mut by_verdict = serde_json::Map::new();
    for verdict in ["PASS", "NOTE", "CAUTION", "VETO", "APPEALED"] {
        by_verdict.insert(verdict.to_string(), Value::from(0));
    }
    let mut by_class: BTreeMap<String, i64> = BTreeMap::new();
    let mut daily: BTreeMap<String, serde_json::Map<String, Value>> = BTreeMap::new();
    let mut total_runs = 0i64;
    let mut last_run_at: Option<DateTime<Utc>> = None;

    for path in bounded_receipt_entries(&receipts_dir, cutoff) {
        let Ok(raw) = fs::read_to_string(&path) else {
            continue;
        };
        let Ok(receipt) = serde_json::from_str::<Value>(&raw) else {
            continue;
        };
        let Some(created_at) =
            parse_sanhedrin_timestamp(receipt.get("createdAt").unwrap_or(&Value::Null))
        else {
            continue;
        };
        if created_at < cutoff {
            continue;
        }
        total_runs += 1;
        if last_run_at.is_none_or(|last| created_at > last) {
            last_run_at = Some(created_at);
        }
        let verdict = receipt
            .get("verdictBar")
            .and_then(Value::as_str)
            .unwrap_or("NOTE")
            .to_ascii_uppercase();
        increment_json_counter(&mut by_verdict, &verdict);
        let day = created_at.date_naive().to_string();
        let bucket = daily.entry(day).or_insert_with(|| {
            let mut map = serde_json::Map::new();
            map.insert("date".to_string(), Value::String(String::new()));
            map.insert("total".to_string(), Value::from(0));
            map.insert("pass".to_string(), Value::from(0));
            map.insert("note".to_string(), Value::from(0));
            map.insert("caution".to_string(), Value::from(0));
            map.insert("veto".to_string(), Value::from(0));
            map.insert("appealed".to_string(), Value::from(0));
            map.insert("failOpen".to_string(), Value::from(0));
            map
        });
        increment_json_counter(bucket, "total");
        match verdict.as_str() {
            "PASS" => increment_json_counter(bucket, "pass"),
            "CAUTION" => increment_json_counter(bucket, "caution"),
            "VETO" => increment_json_counter(bucket, "veto"),
            "APPEALED" => increment_json_counter(bucket, "appealed"),
            _ => increment_json_counter(bucket, "note"),
        }

        if let Some(claims) = receipt.get("claims").and_then(Value::as_array) {
            for claim in claims {
                let class = known_sanhedrin_class(
                    claim
                        .get("class")
                        .and_then(Value::as_str)
                        .unwrap_or("UNKNOWN"),
                );
                *by_class.entry(class).or_insert(0) += 1;
            }
        }
    }
    let truncated = total_runs >= 5_000;

    let appeals = count_jsonl_since(&state_dir.join("appeals.jsonl"), cutoff, false);
    let fail_open = count_jsonl_since(&state_dir.join("fail-open.jsonl"), cutoff, true);
    for (date, bucket) in &mut daily {
        bucket.insert("date".to_string(), Value::String(date.clone()));
    }

    serde_json::json!({
        "days": days,
        "stateDir": state_dir,
        "totalRuns": total_runs,
        "byVerdict": by_verdict,
        "byClass": by_class,
        "appeals": appeals,
        "failOpen": fail_open,
        "truncated": truncated,
        "lastRunAt": last_run_at.map(|dt| dt.to_rfc3339()),
        "daily": daily.into_values().map(Value::Object).collect::<Vec<_>>(),
    })
}

/// Record feedback that a Sanhedrin veto was stale, wrong, or too strict.
///
/// This intentionally does not promote, demote, suppress, edit, or delete any
/// memory. The hook reads this ledger and suppresses future same-fingerprint
/// vetoes, which keeps appeal training scoped to Sanhedrin behavior.
pub async fn appeal_sanhedrin(
    State(state): State<AppState>,
    Json(req): Json<SanhedrinAppealRequest>,
) -> Result<Json<Value>, ApiError> {
    let reason = req.reason.trim().to_ascii_lowercase();
    if !matches!(reason.as_str(), "stale" | "wrong" | "too_strict") {
        return Err(StatusCode::BAD_REQUEST.into());
    }

    let state_dir = sanhedrin_state_dir();
    let latest_path = state_dir.join("latest.json");
    let raw = match fs::read_to_string(&latest_path) {
        Ok(raw) => raw,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Err(StatusCode::NOT_FOUND.into());
        }
        Err(_) => return Err(StatusCode::INTERNAL_SERVER_ERROR.into()),
    };
    let mut receipt: Value = serde_json::from_str(&raw).map_err(|_| StatusCode::BAD_REQUEST)?;
    let original_receipt = receipt.clone();
    let note = req.note.unwrap_or_default();
    let receipt_id = receipt
        .get("id")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    let receipt_id_ref = receipt_id.as_deref().ok_or(StatusCode::BAD_REQUEST)?;
    let _ = sanitize_receipt_id(receipt_id_ref)?;
    let expected_receipt_id = req.receipt_id.as_deref().ok_or(StatusCode::BAD_REQUEST)?;
    if expected_receipt_id != receipt_id_ref {
        return Err(StatusCode::CONFLICT.into());
    }
    if receipt.get("verdictBar").and_then(Value::as_str) != Some("VETO") {
        return Err(StatusCode::CONFLICT.into());
    }
    let claim = mark_sanhedrin_claim(&mut receipt, &reason, &note, req.claim_id.as_deref())?;

    let appeal = serde_json::json!({
        "timestamp": Utc::now().to_rfc3339(),
        "receiptId": receipt_id.as_deref(),
        "claimId": claim.get("id").and_then(Value::as_str),
        "claimFingerprint": claim.get("fingerprint").and_then(Value::as_str),
        "claim": claim.get("text").and_then(Value::as_str),
        "reason": &reason,
        "note": &note,
        "status": "active",
    });

    set_json_field(&mut receipt, "overall", "appealed");
    set_json_field(&mut receipt, "verdictBar", "APPEALED");
    set_json_field(&mut receipt, "summary", &format!("Appealed as {reason}."));
    save_sanhedrin_receipt(&state_dir, &receipt)?;
    if let Err(err) = append_sanhedrin_appeal(&state_dir, &appeal) {
        let _ = save_sanhedrin_receipt(&state_dir, &original_receipt);
        return Err(err.into());
    }

    state.emit(VestigeEvent::HookVerdictRecorded {
        hook: "sanhedrin".to_string(),
        verdict: "APPEALED".to_string(),
        phase: "appeal".to_string(),
        reason: reason.clone(),
        receipt_id: receipt_id.clone(),
        timestamp: Utc::now(),
    });

    Ok(Json(serde_json::json!({
        "appeal": appeal,
        "receipt": receipt,
    })))
}

fn sanhedrin_state_dir() -> PathBuf {
    std::env::var_os("VESTIGE_SANHEDRIN_STATE_DIR")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".vestige/sanhedrin"))
        })
        .unwrap_or_else(|| PathBuf::from(".vestige/sanhedrin"))
}

fn sanhedrin_schema_warning(receipt: &Value) -> Option<String> {
    let schema = receipt.get("schema").and_then(Value::as_str).unwrap_or("");
    if schema.is_empty() || schema == "vestige.sanhedrin.receipt.v1" {
        None
    } else {
        Some(format!(
            "Unsupported Sanhedrin receipt schema '{schema}'; dashboard expects vestige.sanhedrin.receipt.v1"
        ))
    }
}

fn parse_sanhedrin_timestamp(value: &Value) -> Option<DateTime<Utc>> {
    let raw = value.as_str()?;
    DateTime::parse_from_rfc3339(raw)
        .map(|dt| dt.with_timezone(&Utc))
        .ok()
}

fn bounded_receipt_entries(receipts_dir: &FsPath, cutoff: DateTime<Utc>) -> Vec<PathBuf> {
    const MAX_RECEIPTS: usize = 5_000;
    const MAX_RECEIPT_BYTES: u64 = 256 * 1024;

    let mut entries: Vec<(Option<DateTime<Utc>>, PathBuf)> = Vec::new();
    let Ok(read_dir) = fs::read_dir(receipts_dir) else {
        return Vec::new();
    };

    for entry in read_dir.flatten() {
        let path = entry.path();
        if path.extension().and_then(|ext| ext.to_str()) != Some("json") {
            continue;
        }
        let Ok(metadata) = fs::symlink_metadata(&path) else {
            continue;
        };
        if metadata.file_type().is_symlink()
            || !metadata.is_file()
            || metadata.len() > MAX_RECEIPT_BYTES
        {
            continue;
        }
        let modified = metadata.modified().ok().map(DateTime::<Utc>::from);
        if modified.is_some_and(|mtime| mtime < cutoff) {
            continue;
        }
        entries.push((modified, path));
    }

    entries.sort_by(|(left_time, _), (right_time, _)| right_time.cmp(left_time));
    entries
        .into_iter()
        .take(MAX_RECEIPTS)
        .map(|(_, path)| path)
        .collect()
}

fn increment_json_counter(map: &mut serde_json::Map<String, Value>, key: &str) {
    let current = map.get(key).and_then(Value::as_i64).unwrap_or(0);
    map.insert(key.to_string(), Value::from(current + 1));
}

fn count_jsonl_since(path: &FsPath, cutoff: DateTime<Utc>, distinct_run: bool) -> i64 {
    const MAX_LEDGER_BYTES: u64 = 2 * 1024 * 1024;
    let Ok(metadata) = fs::symlink_metadata(path) else {
        return 0;
    };
    if metadata.file_type().is_symlink() || !metadata.is_file() || metadata.len() > MAX_LEDGER_BYTES
    {
        return 0;
    }
    let Ok(file) = fs::File::open(path) else {
        return 0;
    };
    let mut seen_runs = HashSet::new();
    let mut count = 0i64;
    for line in BufReader::new(file).lines().map_while(Result::ok) {
        let Ok(item) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        let Some(timestamp) =
            parse_sanhedrin_timestamp(item.get("timestamp").unwrap_or(&Value::Null))
        else {
            continue;
        };
        if timestamp < cutoff {
            continue;
        }
        if distinct_run
            && let Some(run_id) = item.get("runId").and_then(Value::as_str)
            && !seen_runs.insert(run_id.to_string())
        {
            continue;
        }
        count += 1;
    }
    count
}

fn known_sanhedrin_class(class: &str) -> String {
    match class {
        "receipt_lock"
        | "TECHNICAL"
        | "BIOGRAPHICAL"
        | "FINANCIAL"
        | "ACHIEVEMENT"
        | "TIMELINE"
        | "QUANTITATIVE"
        | "ATTRIBUTION"
        | "CAUSAL"
        | "COMPARATIVE"
        | "EXISTENTIAL"
        | "VAGUE-QUANTIFIER"
        | "UNVERIFIED-POSITIVE" => class.to_string(),
        _ => "OTHER".to_string(),
    }
}

fn ensure_sanhedrin_dirs(state_dir: &FsPath) -> Result<(), StatusCode> {
    fs::create_dir_all(state_dir.join("receipts")).map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)
}

fn mark_sanhedrin_claim(
    receipt: &mut Value,
    reason: &str,
    note: &str,
    claim_id: Option<&str>,
) -> Result<Value, StatusCode> {
    let claim_id = claim_id.ok_or(StatusCode::BAD_REQUEST)?;
    let claims = receipt
        .get_mut("claims")
        .and_then(Value::as_array_mut)
        .ok_or(StatusCode::BAD_REQUEST)?;

    if claims.is_empty() {
        return Err(StatusCode::BAD_REQUEST);
    }

    let selected = claims
        .iter()
        .position(|claim| claim.get("id").and_then(Value::as_str) == Some(claim_id))
        .ok_or(StatusCode::NOT_FOUND)?;

    if claims
        .get(selected)
        .and_then(|claim| claim.get("decision"))
        .and_then(Value::as_str)
        != Some("veto")
    {
        return Err(StatusCode::CONFLICT);
    }

    let claim = claims
        .get_mut(selected)
        .and_then(Value::as_object_mut)
        .ok_or(StatusCode::BAD_REQUEST)?;

    claim.insert(
        "decision".to_string(),
        Value::String("appealed".to_string()),
    );
    claim.insert(
        "evidence_state".to_string(),
        Value::String("appealed".to_string()),
    );
    claim.insert(
        "appeal".to_string(),
        serde_json::json!({
            "status": "appealed",
            "lastReason": reason,
            "note": note,
            "actions": ["stale", "wrong", "too_strict"],
        }),
    );

    Ok(Value::Object(claim.clone()))
}

fn set_json_field(receipt: &mut Value, key: &str, value: &str) {
    if let Some(obj) = receipt.as_object_mut() {
        obj.insert(key.to_string(), Value::String(value.to_string()));
    }
}

fn save_sanhedrin_receipt(state_dir: &FsPath, receipt: &Value) -> Result<(), StatusCode> {
    ensure_sanhedrin_dirs(state_dir)?;
    let rendered = render_sanhedrin_receipt_html(receipt);
    let pretty = serde_json::to_string_pretty(receipt).map_err(|_| StatusCode::BAD_REQUEST)?;
    let safe_id = receipt
        .get("id")
        .and_then(Value::as_str)
        .map(sanitize_receipt_id)
        .transpose()?;

    if let Some(safe_id) = safe_id {
        write_atomic(
            &state_dir.join("receipts").join(format!("{safe_id}.json")),
            pretty.as_bytes(),
        )?;
        write_atomic(
            &state_dir.join("receipts").join(format!("{safe_id}.html")),
            rendered.as_bytes(),
        )?;
    }

    write_atomic(&state_dir.join("latest.json"), pretty.as_bytes())?;
    write_atomic(&state_dir.join("latest.html"), rendered.as_bytes())?;
    Ok(())
}

fn append_sanhedrin_appeal(state_dir: &FsPath, appeal: &Value) -> Result<(), StatusCode> {
    ensure_sanhedrin_dirs(state_dir)?;
    let mut appeals = OpenOptions::new()
        .create(true)
        .append(true)
        .open(state_dir.join("appeals.jsonl"))
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    writeln!(appeals, "{appeal}").map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)
}

fn sanitize_receipt_id(id: &str) -> Result<&str, StatusCode> {
    if !id.is_empty()
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
    {
        Ok(id)
    } else {
        Err(StatusCode::BAD_REQUEST)
    }
}

fn write_atomic(path: &FsPath, bytes: &[u8]) -> Result<(), StatusCode> {
    let parent = path.parent().ok_or(StatusCode::INTERNAL_SERVER_ERROR)?;
    fs::create_dir_all(parent).map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    let tmp = path.with_extension(format!(
        "{}.tmp",
        Utc::now().timestamp_nanos_opt().unwrap_or_default()
    ));
    fs::write(&tmp, bytes).map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    fs::rename(&tmp, path).map_err(|_| {
        let _ = fs::remove_file(&tmp);
        StatusCode::INTERNAL_SERVER_ERROR
    })
}

fn render_sanhedrin_receipt_html(receipt: &Value) -> String {
    let verdict = escape_html(
        receipt
            .get("verdictBar")
            .and_then(Value::as_str)
            .unwrap_or("PASS"),
    );
    let summary = escape_html(receipt.get("summary").and_then(Value::as_str).unwrap_or(""));
    let mut claims_html = String::new();

    if let Some(claims) = receipt.get("claims").and_then(Value::as_array) {
        for claim in claims {
            let text = escape_html(claim.get("text").and_then(Value::as_str).unwrap_or(""));
            let decision = escape_html(claim.get("decision").and_then(Value::as_str).unwrap_or(""));
            let evidence_state = escape_html(
                claim
                    .get("evidence_state")
                    .and_then(Value::as_str)
                    .unwrap_or(""),
            );
            let fix = escape_html(
                claim
                    .get("fix")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("No change required."),
            );
            let mut precedents = String::new();
            if let Some(items) = claim.get("precedent").and_then(Value::as_array) {
                for item in items {
                    let summary = item
                        .get("summary")
                        .and_then(Value::as_str)
                        .unwrap_or("Precedent recorded.");
                    let _ = std::fmt::Write::write_fmt(
                        &mut precedents,
                        format_args!("<li>{}</li>", escape_html(summary)),
                    );
                }
            }
            let _ = std::fmt::Write::write_fmt(
                &mut claims_html,
                format_args!(
                    "<section class='claim'><div class='meta'>{decision} / {evidence_state}</div><h2>{text}</h2><p><strong>Fix:</strong> {fix}</p><p><strong>Appeal:</strong> stale | wrong | too_strict</p><ul>{precedents}</ul></section>"
                ),
            );
        }
    }

    format!(
        r#"<!doctype html>
<html><head><meta charset="utf-8"><title>Vestige Veto Receipt</title>
<style>
body{{margin:0;background:#050509;color:#e7e7f4;font-family:Inter,ui-sans-serif,system-ui;padding:32px}}
.bar{{display:inline-flex;gap:10px;align-items:center;border:1px solid #6d5dfc66;border-radius:8px;padding:10px 14px;background:#171528}}
.status{{font-weight:800;color:#fff;letter-spacing:.08em}}
.claim{{margin-top:18px;border:1px solid #ffffff1a;border-radius:8px;padding:16px;background:#0e0f18}}
.meta{{font-size:12px;color:#a8a8c8;text-transform:uppercase;letter-spacing:.08em}}
h1{{font-size:24px;margin:18px 0 4px}} h2{{font-size:16px;line-height:1.4}} p,li{{color:#c7c7dd}}
</style></head><body>
<div class="bar"><span>Verdict</span><span class="status">{verdict}</span></div>
<h1>Veto Receipt</h1><p>{summary}</p>{claims_html}
</body></html>"#
    )
}

fn escape_html(value: &str) -> String {
    value
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}

/// Get system stats
pub async fn get_stats(State(state): State<AppState>) -> Result<Json<Value>, ApiError> {
    let stats = state.storage.get_stats().map_err(storage_error)?;

    Ok(Json(dashboard_stats_response(&stats)))
}

#[allow(
    clippy::cast_precision_loss,
    reason = "node counts for percentage telemetry fit comfortably within f64 52-bit mantissa"
)]
fn count_pct(part: i64, total: i64) -> f64 {
    if total > 0 {
        (part as f64 / total as f64) * 100.0
    } else {
        0.0
    }
}

fn dashboard_stats_response(stats: &vestige_core::memory::MemoryStats) -> Value {
    // Coverage must describe the profile currently serving semantic retrieval.
    // Qwen profile vectors intentionally stay out of the legacy
    // `node_embeddings` mirror, so using `nodes_with_embeddings` here would
    // falsely report zero coverage after a complete Qwen migration.
    let embedding_coverage = count_pct(stats.nodes_with_active_embeddings, stats.total_nodes);

    serde_json::json!({
        "totalMemories": stats.total_nodes,
        "dueForReview": stats.nodes_due_for_review,
        "averageRetention": stats.average_retention,
        "averageStorageStrength": stats.average_storage_strength,
        "averageRetrievalStrength": stats.average_retrieval_strength,
        "withEmbeddings": stats.nodes_with_embeddings,
        "withActiveEmbeddings": stats.nodes_with_active_embeddings,
        "mismatchedEmbeddings": stats.nodes_with_mismatched_embeddings,
        "embeddingCoverage": embedding_coverage,
        "embeddingsCompiledIn": crate::embeddings_compiled_in(),
        "embeddingModel": stats.embedding_model,
        "activeEmbeddingModel": stats.active_embedding_model,
        "oldestMemory": stats.oldest_memory.map(|dt| dt.to_rfc3339()),
        "newestMemory": stats.newest_memory.map(|dt| dt.to_rfc3339()),
    })
}

#[derive(Debug, Deserialize)]
pub struct TimelineParams {
    pub days: Option<i64>,
    pub limit: Option<i32>,
}

#[derive(Debug, Deserialize)]
pub struct ChangelogParams {
    pub start: Option<String>,
    pub end: Option<String>,
    pub limit: Option<i32>,
}

/// Get timeline data.
///
/// `totalMemories` counts every memory created in the window; `timeline`
/// holds the newest `limit` of them (`returned`, with `truncated` when the
/// window holds more). `days` is the window actually served.
pub async fn get_timeline(
    State(state): State<AppState>,
    Query(params): Query<TimelineParams>,
) -> Result<Json<Value>, ApiError> {
    // The dashboard offers a 365-day window; serve it rather than cut it.
    let days = params.days.unwrap_or(7).clamp(1, 365);
    let limit = params.limit.unwrap_or(200).clamp(1, 500);

    let now = Utc::now();
    let start = now - Duration::days(days);
    // Newest first, the whole window: its size is the total.
    let mut nodes = state
        .storage
        .query_time_range(Some(start), Some(now), i32::MAX, None, None)
        .map_err(storage_error)?;
    let window_total = nodes.len();
    nodes.truncate(usize::try_from(limit).unwrap_or(200));

    // Group by day
    let mut by_day: std::collections::BTreeMap<String, Vec<Value>> =
        std::collections::BTreeMap::new();
    for node in &nodes {
        let date = node.created_at.format("%Y-%m-%d").to_string();
        let content_preview: String = {
            let preview: String = node.content.chars().take(100).collect();
            if preview.len() < node.content.len() {
                format!("{preview}...")
            } else {
                preview
            }
        };
        by_day.entry(date).or_default().push(serde_json::json!({
            "id": node.id,
            "content": content_preview,
            "nodeType": node.node_type,
            "retentionStrength": node.retention_strength,
            "createdAt": node.created_at.to_rfc3339(),
            "updatedAt": node.updated_at.to_rfc3339(),
        }));
    }

    let timeline: Vec<Value> = by_day
        .into_iter()
        .rev()
        .map(|(date, memories)| {
            serde_json::json!({
                "date": date,
                "count": memories.len(),
                "memories": memories,
            })
        })
        .collect();

    Ok(Json(serde_json::json!({
        "days": days,
        "totalMemories": window_total,
        "returned": nodes.len(),
        "truncated": window_total > nodes.len(),
        "limit": limit,
        "timeline": timeline,
    })))
}

/// Recent cognitive events in the same envelope used by the WebSocket event
/// stream. The pulse hook polls this endpoint once per Claude wake, so keep it
/// cheap, bounded, and tolerant of empty history.
pub async fn get_changelog(
    State(state): State<AppState>,
    Query(params): Query<ChangelogParams>,
) -> Result<Json<Value>, ApiError> {
    let limit = params.limit.unwrap_or(50).clamp(1, 100);
    let start = parse_changelog_bound(params.start.as_deref())?;
    let end = parse_changelog_bound(params.end.as_deref())?;
    let fetch_limit = if start.is_some() || end.is_some() {
        limit.saturating_mul(4)
    } else {
        limit
    };

    let mut events: Vec<(DateTime<Utc>, Value)> = Vec::new();

    let dreams = state
        .storage
        .get_dream_history(fetch_limit)
        .map_err(storage_error)?;
    for dream in dreams {
        if changelog_window_contains(dream.dreamed_at, start.as_ref(), end.as_ref()) {
            events.push((dream.dreamed_at, dream_changelog_event(&dream)));
        }
    }

    // Connections are currently persisted as graph edges rather than as audit
    // rows, so filter by created_at from the connection table. Fetch only the
    // most recent `fetch_limit` connections (not the entire table) — this
    // endpoint is polled once per wake and must stay cheap on a large graph.
    let connections = state
        .storage
        .get_recent_connections(usize::try_from(fetch_limit.max(0)).unwrap_or(0))
        .map_err(storage_error)?;
    for conn in connections {
        if changelog_window_contains(conn.created_at, start.as_ref(), end.as_ref()) {
            events.push((conn.created_at, connection_changelog_event(&conn)));
        }
    }

    events.sort_by_key(|event| Reverse(event.0));
    events.truncate(usize::try_from(limit.max(0)).unwrap_or(0));
    let formatted_events: Vec<Value> = events.into_iter().map(|(_, event)| event).collect();
    let total_events = formatted_events.len();

    Ok(Json(serde_json::json!({
        "events": formatted_events,
        "totalEvents": total_events,
        "filter": {
            "start": start.as_ref().map(DateTime::to_rfc3339),
            "end": end.as_ref().map(DateTime::to_rfc3339),
            "limit": limit,
        },
    })))
}

fn parse_changelog_bound(raw: Option<&str>) -> Result<Option<DateTime<Utc>>, StatusCode> {
    match raw {
        Some(value) if !value.trim().is_empty() => DateTime::parse_from_rfc3339(value)
            .map(|dt| Some(dt.with_timezone(&Utc)))
            .map_err(|_| StatusCode::BAD_REQUEST),
        _ => Ok(None),
    }
}

fn changelog_window_contains(
    ts: DateTime<Utc>,
    start: Option<&DateTime<Utc>>,
    end: Option<&DateTime<Utc>>,
) -> bool {
    start.is_none_or(|s| ts >= *s) && end.is_none_or(|e| ts <= *e)
}

fn dream_changelog_event(dream: &vestige_core::DreamHistoryRecord) -> Value {
    serde_json::json!({
        "type": "DreamCompleted",
        "timestamp": dream.dreamed_at.to_rfc3339(),
        "data": {
            "memories_replayed": dream.memories_replayed,
            "connections_found": dream.connections_found,
            "connections_persisted": dream.connections_found,
            "insights_generated": dream.insights_generated,
            "duration_ms": dream.duration_ms,
            "timestamp": dream.dreamed_at.to_rfc3339(),
        },
    })
}

fn connection_changelog_event(conn: &vestige_core::ConnectionRecord) -> Value {
    serde_json::json!({
        "type": "ConnectionDiscovered",
        "timestamp": conn.created_at.to_rfc3339(),
        "data": {
            "source_id": &conn.source_id,
            "target_id": &conn.target_id,
            "connection_type": &conn.link_type,
            "weight": conn.strength,
            "timestamp": conn.created_at.to_rfc3339(),
        },
    })
}

/// Health check
pub async fn health_check(State(state): State<AppState>) -> Result<Json<Value>, ApiError> {
    let stats = state.storage.get_stats().map_err(storage_error)?;

    let status = if stats.total_nodes == 0 {
        "empty"
    } else if stats.average_retention < 0.3 {
        "critical"
    } else if stats.average_retention < 0.5 {
        "degraded"
    } else {
        "healthy"
    };

    Ok(Json(serde_json::json!({
        "status": status,
        "totalMemories": stats.total_nodes,
        "averageRetention": stats.average_retention,
        "version": env!("CARGO_PKG_VERSION"),
        "embeddingsCompiledIn": crate::embeddings_compiled_in(),
    })))
}

// ============================================================================
// MEMORY GRAPH
// ============================================================================

/// Redirect legacy graph to SvelteKit dashboard graph page
pub async fn serve_graph() -> Redirect {
    Redirect::permanent("/dashboard/graph")
}

#[derive(Debug, Deserialize)]
pub struct GraphParams {
    pub query: Option<String>,
    pub center_id: Option<String>,
    pub depth: Option<u32>,
    pub max_nodes: Option<usize>,
    /// How to choose the default center when neither `query` nor `center_id`
    /// is provided. "recent" (default) uses the newest memory — matches
    /// what users actually expect ("show me my recent stuff"). "connected"
    /// uses the most-connected memory for a richer initial subgraph; used
    /// to be the default but ended up clustering on historical hotspots
    /// and hiding fresh memories that hadn't accumulated edges yet.
    /// Unknown values fall back to "recent".
    pub sort: Option<String>,
}

/// Which memory to center the default subgraph on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GraphSort {
    Recent,
    Connected,
}

impl GraphSort {
    fn parse(raw: Option<&str>) -> Self {
        match raw.map(str::to_ascii_lowercase).as_deref() {
            Some("connected") => Self::Connected,
            _ => Self::Recent,
        }
    }
}

/// Get memory graph data (nodes + edges with layout positions)
pub async fn get_graph(
    State(state): State<AppState>,
    Query(params): Query<GraphParams>,
) -> Result<Json<Value>, ApiError> {
    let depth = params.depth.unwrap_or(2).clamp(1, 3);
    let max_nodes = params.max_nodes.unwrap_or(50).clamp(1, 200);
    let sort = GraphSort::parse(params.sort.as_deref());

    // Determine center node
    let explicit_center = params.center_id.is_some() || params.query.is_some();
    let center_id = if let Some(ref id) = params.center_id {
        id.clone()
    } else if let Some(ref query) = params.query {
        let results = state.storage.search(query, 1).map_err(storage_error)?;
        results
            .first()
            .map(|n| n.id.clone())
            .ok_or(StatusCode::NOT_FOUND)?
    } else {
        default_center_id(&state.storage, sort)?
    };

    // Get subgraph
    let (mut nodes, mut edges) = state
        .storage
        .get_memory_subgraph(&center_id, depth, max_nodes)
        .map_err(storage_error)?;

    // Default-load fallback: if the newest memory is isolated (1 node, 0 edges),
    // silently re-resolve via Connected so the user sees the densest cluster
    // instead of a lonely orb. Explicit query/center_id requests are honored
    // as-is — the user asked for that specific subgraph.
    let mut center_id = center_id;
    if !explicit_center
        && sort == GraphSort::Recent
        && nodes.len() <= 1
        && edges.is_empty()
        && let Ok(fallback) = default_center_id(&state.storage, GraphSort::Connected)
        && fallback != center_id
        && let Ok((n2, e2)) = state
            .storage
            .get_memory_subgraph(&fallback, depth, max_nodes)
        && n2.len() > nodes.len()
    {
        center_id = fallback;
        nodes = n2;
        edges = e2;
    }

    if nodes.is_empty() {
        return Err(StatusCode::NOT_FOUND.into());
    }

    // Build nodes JSON with timestamps for recency calculation
    let nodes_json: Vec<Value> = nodes
        .iter()
        .map(|n| {
            let label = if n.content.chars().count() > 80 {
                format!("{}...", n.content.chars().take(77).collect::<String>())
            } else {
                n.content.clone()
            };
            serde_json::json!({
                "id": n.id,
                "label": label,
                "type": n.node_type,
                "retention": n.retention_strength,
                "tags": n.tags,
                "createdAt": n.created_at.to_rfc3339(),
                "updatedAt": n.updated_at.to_rfc3339(),
                "isCenter": n.id == center_id,
            })
        })
        .collect();

    let edges_json: Vec<Value> = edges
        .iter()
        .map(|e| {
            serde_json::json!({
                "source": e.source_id,
                "target": e.target_id,
                "weight": e.strength,
                "type": e.link_type,
            })
        })
        .collect();

    Ok(Json(serde_json::json!({
        "nodes": nodes_json,
        "edges": edges_json,
        "center_id": center_id,
        "depth": depth,
        "nodeCount": nodes.len(),
        "edgeCount": edges.len(),
    })))
}

/// Pick the default subgraph center when neither `query` nor `center_id`
/// was provided. Factored out so both the route handler and unit tests can
/// exercise the same branching (recent vs connected + empty-db fallback)
/// without spinning up a full axum server.
fn default_center_id(
    storage: &std::sync::Arc<vestige_core::Storage>,
    sort: GraphSort,
) -> Result<String, ApiError> {
    match sort {
        GraphSort::Recent => {
            let recent = storage.get_all_nodes(1, 0).map_err(storage_error)?;
            recent
                .first()
                .map(|n| n.id.clone())
                .ok_or_else(|| StatusCode::NOT_FOUND.into())
        }
        GraphSort::Connected => {
            let most_connected = storage.get_most_connected_memory().map_err(storage_error)?;
            if let Some(id) = most_connected {
                Ok(id)
            } else {
                // Nothing connected yet (fresh DB, or every node is isolated) —
                // fall through to the newest memory so the user still sees
                // SOMETHING rather than a 404.
                let recent = storage.get_all_nodes(1, 0).map_err(storage_error)?;
                recent
                    .first()
                    .map(|n| n.id.clone())
                    .ok_or_else(|| StatusCode::NOT_FOUND.into())
            }
        }
    }
}

// ============================================================================
// SEARCH (dedicated endpoint)
// ============================================================================

#[derive(Debug, Deserialize)]
pub struct SearchParams {
    pub q: String,
    pub limit: Option<i32>,
    pub min_retention: Option<f64>,
}

/// Search memories with hybrid search
pub async fn search_memories(
    State(state): State<AppState>,
    Query(params): Query<SearchParams>,
) -> Result<Json<Value>, ApiError> {
    let limit = params.limit.unwrap_or(20).clamp(1, 100);
    let start = std::time::Instant::now();

    let results = state
        .storage
        .hybrid_search(&params.q, limit, 0.3, 0.7)
        .map_err(storage_error)?;

    let duration_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);

    let result_ids: Vec<String> = results.iter().map(|r| r.node.id.clone()).collect();

    // Emit search event
    state.emit(VestigeEvent::SearchPerformed {
        query: params.q.clone(),
        result_count: results.len(),
        result_ids,
        duration_ms,
        timestamp: Utc::now(),
    });

    let formatted: Vec<Value> = results
        .into_iter()
        .filter(|r| {
            params
                .min_retention
                .is_none_or(|min| r.node.retention_strength >= min)
        })
        .map(|r| {
            serde_json::json!({
                "id": r.node.id,
                "content": r.node.content,
                "nodeType": r.node.node_type,
                "tags": r.node.tags,
                "retentionStrength": r.node.retention_strength,
                "combinedScore": r.combined_score,
                "createdAt": r.node.created_at.to_rfc3339(),
            })
        })
        .collect();

    Ok(Json(serde_json::json!({
        "query": params.q,
        "total": formatted.len(),
        "durationMs": duration_ms,
        "results": formatted,
    })))
}

// ============================================================================
// COGNITIVE OPERATIONS (v2.0)
// ============================================================================

/// Trigger a dream cycle via CognitiveEngine
pub async fn trigger_dream(State(state): State<AppState>) -> Result<Json<Value>, ApiError> {
    let cognitive = state
        .cognitive
        .as_ref()
        .ok_or(StatusCode::SERVICE_UNAVAILABLE)?;
    let start = std::time::Instant::now();
    let memory_count: i32 = 50;

    // Load memories for dreaming
    let all_nodes = state
        .storage
        .get_all_nodes(memory_count, 0)
        .map_err(storage_error)?;

    if all_nodes.len() < 5 {
        return Ok(Json(serde_json::json!({
            "status": "insufficient_memories",
            "message": format!("Need at least 5 memories. Current: {}", all_nodes.len()),
        })));
    }

    // Emit start event
    state.emit(VestigeEvent::DreamStarted {
        memory_count: all_nodes.len(),
        timestamp: Utc::now(),
    });

    // Build dream memories
    let dream_memories: Vec<vestige_core::DreamMemory> = all_nodes
        .iter()
        .map(|n| vestige_core::DreamMemory {
            id: n.id.clone(),
            content: n.content.clone(),
            // w1b: vector embeddings removed; the dreamer's content-word
            // similarity path is the only connection scorer left.
            embedding: None,
            tags: n.tags.clone(),
            created_at: n.created_at,
            access_count: n.reps.max(0).cast_unsigned(),
        })
        .collect();

    // Run the dream OFF the engine lock: snapshot the (Arc-sharing) dreamer
    // under a short lock, then scan on the blocking pool so the MCP tools that
    // share `CognitiveEngine` keep answering during the O(n²) walk.
    let dreamer = {
        let cog = cognitive.lock().await;
        cog.dreamer.clone()
    };
    let (dream_result, new_connections, insights, dream_memories) =
        tokio::task::spawn_blocking(move || {
            let (dream_result, new_connections) =
                dreamer.dream_with_connections_blocking(&dream_memories);
            let insights = dreamer.synthesize_insights(&dream_memories);
            (dream_result, new_connections, insights, dream_memories)
        })
        .await
        .map_err(|err| ApiError::internal(&err))?;

    // Persist new connections
    let mut connections_persisted = 0u64;
    let now = Utc::now();
    for conn in &new_connections {
        let link_type = match conn.connection_type {
            vestige_core::DiscoveredConnectionType::Semantic => "semantic",
            vestige_core::DiscoveredConnectionType::SharedConcept => "shared_concepts",
            vestige_core::DiscoveredConnectionType::Temporal => "temporal",
            vestige_core::DiscoveredConnectionType::Complementary => "complementary",
            vestige_core::DiscoveredConnectionType::CausalChain => "causal",
        };
        let record = vestige_core::ConnectionRecord {
            source_id: conn.from_id.clone(),
            target_id: conn.to_id.clone(),
            strength: conn.similarity,
            link_type: link_type.to_string(),
            created_at: now,
            last_activated: now,
            activation_count: 1,
        };
        if state.storage.save_connection(&record).is_ok() {
            connections_persisted += 1;
        }

        // Emit connection events
        state.emit(VestigeEvent::ConnectionDiscovered {
            source_id: conn.from_id.clone(),
            target_id: conn.to_id.clone(),
            connection_type: link_type.to_string(),
            weight: conn.similarity,
            timestamp: now,
        });
    }

    let duration_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
    let completed_at = Utc::now();
    let insights_generated = insights.len();

    if let Err(e) = state
        .storage
        .save_dream_history(&vestige_core::DreamHistoryRecord {
            dreamed_at: completed_at,
            duration_ms: i64::try_from(duration_ms).unwrap_or(i64::MAX),
            memories_replayed: i32::try_from(dream_memories.len()).unwrap_or(i32::MAX),
            connections_found: i32::try_from(connections_persisted).unwrap_or(i32::MAX),
            insights_generated: i32::try_from(insights_generated).unwrap_or(i32::MAX),
            memories_strengthened: i32::try_from(dream_result.memories_strengthened)
                .unwrap_or(i32::MAX),
            memories_compressed: i32::try_from(dream_result.memories_compressed)
                .unwrap_or(i32::MAX),
            phase_nrem1_ms: None,
            phase_nrem3_ms: None,
            phase_rem_ms: None,
            phase_integration_ms: None,
            summaries_generated: None,
            emotional_memories_processed: None,
            creative_connections_found: None,
        })
    {
        tracing::warn!("Failed to persist dashboard dream history: {}", e);
    }

    // Emit completion event
    state.emit(VestigeEvent::DreamCompleted {
        memories_replayed: dream_memories.len(),
        connections_found: usize::try_from(connections_persisted).unwrap_or(usize::MAX),
        insights_generated,
        duration_ms,
        timestamp: completed_at,
    });

    Ok(Json(serde_json::json!({
        "status": "dreamed",
        "memoriesReplayed": dream_memories.len(),
        "connectionsPersisted": connections_persisted,
        "insights": insights.iter().map(|i| serde_json::json!({
            "type": format!("{:?}", i.insight_type),
            "insight": i.insight,
            "sourceMemories": i.source_memories,
            "confidence": i.confidence,
            "noveltyScore": i.novelty_score,
        })).collect::<Vec<Value>>(),
        "stats": {
            "newConnectionsFound": dream_result.new_connections_found,
            "connectionsPersisted": connections_persisted,
            "memoriesStrengthened": dream_result.memories_strengthened,
            "memoriesCompressed": dream_result.memories_compressed,
            "insightsGenerated": dream_result.insights_generated.len(),
            "durationMs": duration_ms,
        }
    })))
}

#[derive(Debug, Deserialize)]
pub struct ExploreRequest {
    pub from_id: String,
    pub to_id: Option<String>,
    pub action: Option<String>, // "associations", "chains", "bridges"
    pub limit: Option<usize>,
}

/// Explore connections between memories
pub async fn explore_connections(
    State(state): State<AppState>,
    Json(req): Json<ExploreRequest>,
) -> Result<Json<Value>, ApiError> {
    let action = req.action.as_deref().unwrap_or("associations");
    let limit = req.limit.unwrap_or(10).clamp(1, 50);

    match action {
        "associations" => {
            // Get the source memory content for similarity search
            let source_node = state
                .storage
                .get_node(&req.from_id)
                .map_err(storage_error)?
                .ok_or(StatusCode::NOT_FOUND)?;

            // Use hybrid search with source content to find associated memories
            let results = state
                .storage
                .hybrid_search(
                    &source_node.content,
                    i32::try_from(limit).unwrap_or(i32::MAX),
                    0.3,
                    0.7,
                )
                .map_err(storage_error)?;

            let formatted: Vec<Value> = results
                .iter()
                .filter(|r| r.node.id != req.from_id) // Exclude self
                .map(|r| {
                    serde_json::json!({
                        "id": r.node.id,
                        "content": r.node.content,
                        "nodeType": r.node.node_type,
                        "score": r.combined_score,
                        "retention": r.node.retention_strength,
                    })
                })
                .collect();

            Ok(Json(serde_json::json!({
                "action": "associations",
                "fromId": req.from_id,
                "results": formatted,
            })))
        }
        "chains" | "bridges" => {
            let to_id = req.to_id.as_deref().ok_or(StatusCode::BAD_REQUEST)?;

            let (nodes, edges) = state
                .storage
                .get_memory_subgraph(&req.from_id, 2, limit)
                .map_err(storage_error)?;

            let nodes_json: Vec<Value> = nodes
                .iter()
                .map(|n| {
                    serde_json::json!({
                        "id": n.id,
                        "content": n.content.chars().take(100).collect::<String>(),
                        "nodeType": n.node_type,
                        "retention": n.retention_strength,
                    })
                })
                .collect();

            let edges_json: Vec<Value> = edges
                .iter()
                .map(|e| {
                    serde_json::json!({
                        "source": e.source_id,
                        "target": e.target_id,
                        "weight": e.strength,
                        "type": e.link_type,
                    })
                })
                .collect();

            Ok(Json(serde_json::json!({
                "action": action,
                "fromId": req.from_id,
                "toId": to_id,
                "nodes": nodes_json,
                "edges": edges_json,
            })))
        }
        _ => Err(StatusCode::BAD_REQUEST.into()),
    }
}

/// Predict which memories will be needed
pub async fn predict_memories(State(state): State<AppState>) -> Result<Json<Value>, ApiError> {
    // Get recent memories as predictions based on activity
    let recent = state.storage.get_all_nodes(10, 0).map_err(storage_error)?;

    let predictions: Vec<Value> = recent
        .iter()
        .map(|n| {
            serde_json::json!({
                "id": n.id,
                "content": n.content.chars().take(100).collect::<String>(),
                "nodeType": n.node_type,
                "retention": n.retention_strength,
                "predictedNeed": "high",
            })
        })
        .collect();

    Ok(Json(serde_json::json!({
        "predictions": predictions,
        "basedOn": "recent_activity",
    })))
}

#[derive(Debug, Deserialize)]
pub struct ImportanceRequest {
    pub content: String,
}

/// Score content importance using 4-channel model.
///
/// The shared engine is preferred. If it is absent, or its lock does not land
/// within 250ms, a fresh stateless [`vestige_core::ImportanceSignals`] runs
/// the same `compute_importance` math. No constant stand-in is returned.
pub async fn score_importance(
    State(state): State<AppState>,
    Json(req): Json<ImportanceRequest>,
) -> Result<Json<Value>, ApiError> {
    let context = vestige_core::ImportanceContext::current();
    let locked = if let Some(cognitive) = state.cognitive.as_ref() {
        tokio::time::timeout(std::time::Duration::from_millis(250), cognitive.lock())
            .await
            .ok()
    } else {
        None
    };
    let score = match locked {
        Some(cog) => cog
            .importance_signals
            .compute_importance(&req.content, &context),
        None => vestige_core::ImportanceSignals::new().compute_importance(&req.content, &context),
    };

    let composite = score.composite;
    let novelty = score.novelty;
    let arousal = score.arousal;
    let reward = score.reward;
    let attention = score.attention;

    state.emit(VestigeEvent::ImportanceScored {
        memory_id: None, // /api/importance scores arbitrary content, not a stored memory
        content_preview: req.content.chars().take(80).collect(),
        composite_score: composite,
        novelty,
        arousal,
        reward,
        attention,
        timestamp: Utc::now(),
    });

    Ok(Json(serde_json::json!({
        "composite": composite,
        "channels": {
            "novelty": novelty,
            "arousal": arousal,
            "reward": reward,
            "attention": attention,
        },
        "recommendation": if composite > 0.6 { "save" } else { "skip" },
    })))
}

/// Trigger consolidation
pub async fn trigger_consolidation(State(state): State<AppState>) -> Result<Json<Value>, ApiError> {
    // Every consolidation phase is a no-op on a Strata log, and its all-zero
    // counters would show as a completed pass ("0 nodes processed"). Refuse
    // the way `maintain action='consolidate'` does, before announcing a start.
    if crate::strata_memory::is_strata_backend(state.storage.as_ref()) {
        return Err(ApiError::reason(
            StatusCode::NOT_IMPLEMENTED,
            "unavailable_in_4_0",
            crate::tools::unavailable::withheld_in_4_0(
                "consolidation",
                crate::tools::unavailable::CONSOLIDATE_NOOP,
            ),
        ));
    }
    state.emit(VestigeEvent::ConsolidationStarted {
        timestamp: Utc::now(),
    });

    let start = std::time::Instant::now();

    let result = state.storage.run_consolidation().map_err(storage_error)?;

    let duration_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);

    state.emit(VestigeEvent::ConsolidationCompleted {
        nodes_processed: usize::try_from(result.nodes_processed.max(0)).unwrap_or(0),
        decay_applied: usize::try_from(result.decay_applied.max(0)).unwrap_or(0),
        embeddings_generated: usize::try_from(result.embeddings_generated.max(0)).unwrap_or(0),
        duration_ms,
        timestamp: Utc::now(),
    });

    Ok(Json(serde_json::json!({
        "nodesProcessed": result.nodes_processed,
        "decayApplied": result.decay_applied,
        "embeddingsGenerated": result.embeddings_generated,
        "duplicatesMerged": result.duplicates_merged,
        "activationsComputed": result.activations_computed,
        "durationMs": duration_ms,
    })))
}

/// Get retention distribution (for histogram visualization)
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "clamped [0.0, 9.0] floor fits exactly in usize 0..=9"
)]
fn retention_bucket_idx(strength: f64) -> usize {
    if !strength.is_finite() {
        return 0;
    }
    (strength * 10.0).floor().clamp(0.0, 9.0) as usize
}

pub async fn retention_distribution(
    State(state): State<AppState>,
) -> Result<Json<Value>, ApiError> {
    // Every memory, not a sample: the Stats page calls these bands the
    // whole store, and the first N rows of a store are not a fair sample.
    let nodes = all_memories(&state.storage)?;

    // Build distribution buckets
    let mut buckets = [0u32; 10]; // 0-10%, 10-20%, ..., 90-100%
    let mut by_type: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    let mut endangered = Vec::new();

    for node in &nodes {
        let bucket = retention_bucket_idx(node.retention_strength);
        if let Some(slot) = buckets.get_mut(bucket) {
            *slot += 1;
        }
        *by_type.entry(node.node_type.clone()).or_default() += 1;

        // Endangered: retention below 30%
        if node.retention_strength < 0.3 {
            endangered.push(serde_json::json!({
                "id": node.id,
                "content": node.content.chars().take(60).collect::<String>(),
                "retention": node.retention_strength,
                "nodeType": node.node_type,
            }));
        }
    }

    let distribution: Vec<Value> = buckets
        .iter()
        .enumerate()
        .map(|(i, &count)| {
            serde_json::json!({
                "range": format!("{}-{}%", i * 10, (i + 1) * 10),
                "count": count,
            })
        })
        .collect();

    Ok(Json(serde_json::json!({
        "distribution": distribution,
        "byType": by_type,
        "endangered": endangered,
        "total": nodes.len(),
    })))
}

// ============================================================================
// INTENTIONS (v2.0)
// ============================================================================

#[derive(Debug, Deserialize)]
pub struct IntentionListParams {
    pub status: Option<String>,
}

/// List intentions
pub async fn list_intentions(
    State(state): State<AppState>,
    Query(params): Query<IntentionListParams>,
) -> Result<Json<Value>, ApiError> {
    let status_filter = params.status.unwrap_or_else(|| "active".to_string());

    let intentions = if status_filter == "all" {
        // Get all statuses
        let mut all = state.storage.get_active_intentions().unwrap_or_default();
        all.extend(
            state
                .storage
                .get_intentions_by_status("fulfilled")
                .unwrap_or_default(),
        );
        all.extend(
            state
                .storage
                .get_intentions_by_status("cancelled")
                .unwrap_or_default(),
        );
        all.extend(
            state
                .storage
                .get_intentions_by_status("snoozed")
                .unwrap_or_default(),
        );
        all
    } else if status_filter == "active" {
        state
            .storage
            .get_active_intentions()
            .map_err(storage_error)?
    } else {
        state
            .storage
            .get_intentions_by_status(&status_filter)
            .map_err(storage_error)?
    };

    let count = intentions.len();
    Ok(Json(serde_json::json!({
        "intentions": intentions,
        "total": count,
        "filter": status_filter,
    })))
}

// ============================================================================
// DEEP REFERENCE (Reasoning Theater, v2.0.8)
// ============================================================================

#[derive(Debug, Deserialize)]
pub struct DeepReferenceBody {
    pub query: String,
    pub depth: Option<i32>,
    #[serde(alias = "runId", default)]
    pub run_id: Option<String>,
}

/// Run the 8-stage deep_reference cognitive pipeline over HTTP.
///
/// Wraps the existing `crate::tools::cross_reference::execute` tool so the
/// dashboard can surface the same reasoning chain the MCP clients see. Emits
/// a `DeepReferenceCompleted` event with primary + supporting + contradicting
/// memory IDs so Graph3D can camera-glide, pulse evidence nodes, and draw
/// contradiction arcs in the 3D scene.
pub async fn deep_reference_query(
    State(state): State<AppState>,
    Json(body): Json<DeepReferenceBody>,
) -> Result<Json<Value>, ApiError> {
    let cognitive = state
        .cognitive
        .as_ref()
        .ok_or(StatusCode::SERVICE_UNAVAILABLE)?;

    if body.query.trim().is_empty() {
        return Err(StatusCode::BAD_REQUEST.into());
    }

    if body.run_id.as_ref().is_some_and(|id| {
        id.trim().is_empty() || id.len() > 200 || id.chars().any(char::is_control)
    }) {
        return Err(StatusCode::BAD_REQUEST.into());
    }

    let args = serde_json::json!({
        "query": body.query.clone(),
        "depth": body.depth.unwrap_or(20).clamp(5, 50),
        "run_id": body.run_id,
    });

    let run_id = crate::trace_recorder::run_id_for(&Some(args.clone()));
    crate::trace_recorder::record_call(
        &state.storage,
        Some(&state.event_tx),
        &run_id,
        "deep_reference",
        &Some(args.clone()),
    );
    let start = std::time::Instant::now();
    let mut response =
        crate::tools::cross_reference::execute(&state.storage, cognitive, Some(args))
            .await
            .map_err(tool_error)?;
    let duration_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);

    // Pull evidence IDs out for the WebSocket event so Graph3D can glide,
    // pulse, and arc. We intentionally read from the serialized JSON rather
    // than re-running the pipeline — whatever the tool decided is what the
    // Theater visualizes.
    let primary_id = response
        .get("recommended")
        .and_then(|r| r.get("memory_id"))
        .and_then(|v| v.as_str())
        .map(String::from);

    let supporting_ids: Vec<String> = response
        .get("evidence")
        .and_then(|v| v.as_array())
        .map_or_default(|arr| {
            arr.iter()
                .filter_map(|e| {
                    let role = e.get("role").and_then(|r| r.as_str()).unwrap_or("");
                    if role == "supporting" || role == "primary" {
                        e.get("id").and_then(|v| v.as_str()).map(String::from)
                    } else {
                        None
                    }
                })
                .collect()
        });

    let contradicting_ids: Vec<String> = response
        .get("evidence")
        .and_then(|v| v.as_array())
        .map_or_default(|arr| {
            arr.iter()
                .filter_map(|e| {
                    let role = e.get("role").and_then(|r| r.as_str()).unwrap_or("");
                    if role == "contradicting" {
                        e.get("id").and_then(|v| v.as_str()).map(String::from)
                    } else {
                        None
                    }
                })
                .collect()
        });

    let contradiction_pairs: Vec<(String, String)> = response
        .get("contradictions")
        .and_then(|v| v.as_array())
        .map_or_default(|arr| {
            arr.iter()
                .filter_map(|c| {
                    let a = c.get("a_id").and_then(|v| v.as_str())?.to_string();
                    let b = c.get("b_id").and_then(|v| v.as_str())?.to_string();
                    Some((a, b))
                })
                .collect()
        });

    let memories_analyzed = response
        .get("memoriesAnalyzed")
        .and_then(serde_json::Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or(0);

    let confidence = response
        .get("confidence")
        .and_then(serde_json::Value::as_f64)
        .unwrap_or(0.0);

    let intent = response
        .get("intent")
        .and_then(|v| v.as_str())
        .unwrap_or("Synthesis")
        .to_string();

    let status = response
        .get("status")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_string();

    state.emit(VestigeEvent::DeepReferenceCompleted {
        query: body.query,
        intent,
        status,
        confidence,
        primary_id,
        supporting_ids,
        contradicting_ids,
        contradiction_pairs,
        memories_analyzed,
        duration_ms,
        timestamp: Utc::now(),
    });

    crate::trace_recorder::record_result(
        &state.storage,
        Some(&state.event_tx),
        &run_id,
        "deep_reference",
        &response,
    );
    let receipt = crate::trace_recorder::build_and_save_receipt(
        &state.storage,
        &run_id,
        "deep_reference",
        &response,
        None,
    );
    let receipt_id = receipt
        .as_ref()
        .and_then(|value| value.get("receipt_id"))
        .and_then(Value::as_str);
    if receipt.is_some() && receipt_id.is_none() {
        return Err(StatusCode::INTERNAL_SERVER_ERROR.into());
    }
    // The shared recorder is best-effort. Never advertise a receipt that failed
    // to persist; callers must be able to open the exact identity we return.
    if let Some(id) = receipt_id {
        state
            .storage
            .get_receipt(id)
            .map_err(storage_error)?
            .ok_or(StatusCode::INTERNAL_SERVER_ERROR)?;
    }
    if state
        .storage
        .get_trace(&run_id)
        .map_err(storage_error)?
        .is_empty()
    {
        return Err(StatusCode::INTERNAL_SERVER_ERROR.into());
    }
    if let Some(object) = response.as_object_mut() {
        object.insert("runId".to_string(), serde_json::json!(run_id));
        object.insert("receiptId".to_string(), serde_json::json!(receipt_id));
    }
    Ok(Json(response))
}

// ============================================================================
// RETROACTIVE SALIENCE BACKFILL — receipt-first dashboard surface
// ============================================================================

#[derive(Debug, Deserialize)]
pub struct BackfillBody {
    pub action: Option<String>,
    #[serde(alias = "triggerId")]
    pub trigger_id: Option<String>,
    #[serde(alias = "receiptId")]
    pub receipt_id: Option<String>,
    pub scope: Option<String>,
    #[serde(alias = "dryRun")]
    pub dry_run: Option<bool>,
    pub scan_limit: Option<usize>,
    pub failure_id: Option<String>,
    #[serde(default)]
    pub manual: bool,
    pub lookback_days: Option<i64>,
    /// Dashboard requests are previews by default. Promotion is an explicit
    /// user action because a candidate match must never silently rewrite memory.
    pub promote: Option<bool>,
    #[serde(alias = "runId", default)]
    pub run_id: Option<String>,
}

/// Run Backfill from the dashboard and return the immutable receipt that every
/// downstream surface uses. Thin adapter over the MCP tool so terminal, agent,
/// Black Box, and Observatory all see the same result.
pub async fn backfill_query(
    State(state): State<AppState>,
    Json(body): Json<BackfillBody>,
) -> Result<Json<Value>, ApiError> {
    let lookback_days = body.lookback_days.unwrap_or(30).clamp(1, 365);
    let action = body.action.as_deref().unwrap_or("run");
    let invalid = |message: &str| {
        ApiError::reason(
            StatusCode::BAD_REQUEST,
            "invalid_backfill_args",
            message.to_string(),
        )
    };
    if !matches!(action, "run" | "undo" | "receipts") {
        return Err(invalid("unknown backfill action"));
    }
    if action == "run"
        && body
            .trigger_id
            .as_deref()
            .or(body.failure_id.as_deref())
            .is_none_or(|id| id.trim().is_empty())
    {
        return Err(invalid(
            "trigger_id is required; Backfill never guesses the trigger",
        ));
    }
    if action == "undo"
        && body
            .receipt_id
            .as_deref()
            .is_none_or(|id| id.trim().is_empty())
    {
        return Err(invalid("receipt_id is required for undo"));
    }
    if body
        .scan_limit
        .is_some_and(|limit| !(1..=500).contains(&limit))
    {
        return Err(invalid("scan_limit must be between 1 and 500"));
    }
    // Preserve the dashboard's preview-first default. Its dry path bypasses
    // all trace/receipt/event writes, just like the MCP and CLI dry paths.
    let dry_run = body.dry_run.unwrap_or_else(|| body.promote != Some(true));
    let call_args = serde_json::json!({
        "action":action,"trigger_id":body.trigger_id,"receipt_id":body.receipt_id,
        "scope":body.scope,"dry_run":dry_run,"scan_limit":body.scan_limit,
        "failure_id": body.failure_id,
        "manual": body.manual,
        "lookback_days": lookback_days,
        "run_id": body.run_id,
    });
    if dry_run {
        return crate::tools::backfill::execute(&state.storage, Some(call_args))
            .await
            .map(Json)
            .map_err(tool_error);
    }
    let run_id = crate::trace_recorder::run_id_for(&Some(call_args.clone()));
    crate::trace_recorder::record_call(
        &state.storage,
        Some(&state.event_tx),
        &run_id,
        "backfill",
        &Some(call_args.clone()),
    );

    let mut response = crate::tools::backfill::execute(&state.storage, Some(call_args))
        .await
        .map_err(tool_error)?;
    crate::trace_recorder::record_result(
        &state.storage,
        Some(&state.event_tx),
        &run_id,
        "backfill",
        &response,
    );
    let receipt = crate::trace_recorder::build_and_save_receipt(
        &state.storage,
        &run_id,
        "backfill",
        &response,
        None,
    );
    let receipt_id = receipt
        .as_ref()
        .and_then(|value| value.get("receipt_id"))
        .and_then(|value| value.as_str())
        .map(ToString::to_string);

    if let Some(object) = response.as_object_mut() {
        object.insert("runId".to_string(), serde_json::json!(run_id));
        object.insert("receiptId".to_string(), serde_json::json!(receipt_id));
        object.insert(
            "receipt".to_string(),
            receipt.clone().unwrap_or(Value::Null),
        );
    }

    // Emit only an exact, persisted proof. A non-trigger/no-candidate result is
    // still returned to the caller but never gets a fabricated victory event.
    if let (Some(receipt_id), Some(proof)) = (
        receipt_id.as_ref(),
        receipt
            .as_ref()
            .and_then(|value| value.get("evidence"))
            .filter(|evidence| evidence.get("kind").and_then(|k| k.as_str()) == Some("backfill"))
            .and_then(|evidence| evidence.get("predicate")),
    ) {
        let failure_id = proof
            .get("failure_id")
            .and_then(|value| value.as_str())
            .unwrap_or_default()
            .to_string();
        let candidates = proof
            .get("candidates")
            .and_then(|value| value.as_array())
            .cloned()
            .unwrap_or_default();
        let candidate_ids: Vec<String> = candidates
            .iter()
            .filter_map(|candidate| candidate.get("memory_id").and_then(|value| value.as_str()))
            .map(ToString::to_string)
            .collect();
        let shared_entities: Vec<String> = candidates
            .iter()
            .flat_map(|candidate| {
                candidate
                    .get("shared_entities")
                    .and_then(|value| value.as_array())
                    .cloned()
                    .unwrap_or_default()
            })
            .filter_map(|entity| entity.as_str().map(ToString::to_string))
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        let promoted = candidates.iter().any(|candidate| {
            candidate
                .get("promoted")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false)
        });
        let path_ids: Vec<String> = proof
            .get("path_ids")
            .and_then(|value| value.as_array())
            .map_or_default(|ids| {
                ids.iter()
                    .filter_map(|id| id.as_str().map(ToString::to_string))
                    .collect()
            });
        // A live scene is only allowed to animate a receipt-authored route.
        // Do not manufacture candidate -> failure topology in this adapter.
        if path_ids.len() >= 2 {
            state.emit(VestigeEvent::BackfillFired {
                run_id,
                receipt_id: receipt_id.clone(),
                failure_id,
                candidate_ids,
                path_ids,
                shared_entities,
                promoted,
                timestamp: Utc::now(),
            });
        }
    }

    Ok(Json(response))
}

// ============================================================================
// AGENT BLACK BOX (v2.2) — replayable agent-run traces
// ============================================================================

#[derive(Debug, Deserialize)]
pub struct TraceListParams {
    pub limit: Option<usize>,
    /// Optional run filter — receipts/traces scoped to one run (B5).
    pub run: Option<String>,
}

/// List recent agent runs (newest activity first) for the Black Box run picker.
pub async fn list_traces(
    State(state): State<AppState>,
    Query(params): Query<TraceListParams>,
) -> Result<Json<Value>, ApiError> {
    let limit = params.limit.unwrap_or(50).clamp(1, 500);
    let runs = state
        .storage
        .list_agent_runs(limit)
        .map_err(storage_error)?;
    let runs_json: Vec<Value> = runs
        .into_iter()
        .map(|r| {
            serde_json::json!({
                "runId": r.run_id,
                "firstTool": r.first_tool,
                "eventCount": r.event_count,
                "retrievedCount": r.retrieved_count,
                "suppressedCount": r.suppressed_count,
                "writeCount": r.write_count,
                "vetoCount": r.veto_count,
                "startedAt": r.started_at,
                "lastAt": r.last_at,
            })
        })
        .collect();
    Ok(Json(serde_json::json!({
        "total": runs_json.len(),
        "runs": runs_json,
    })))
}

/// Fetch the full event timeline for one run — the black-box replay payload.
pub async fn get_trace(
    State(state): State<AppState>,
    Path(run_id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let events = state.storage.get_trace(&run_id).map_err(storage_error)?;
    if events.is_empty() {
        return Err(StatusCode::NOT_FOUND.into());
    }
    let summary = state.storage.get_agent_run(&run_id).ok().flatten();
    Ok(Json(serde_json::json!({
        "runId": run_id,
        "summary": summary.map(|s| serde_json::json!({
            "firstTool": s.first_tool,
            "eventCount": s.event_count,
            "retrievedCount": s.retrieved_count,
            "suppressedCount": s.suppressed_count,
            "writeCount": s.write_count,
            "vetoCount": s.veto_count,
            "startedAt": s.started_at,
            "lastAt": s.last_at,
        })),
        "events": events,
    })))
}

/// Export a run as a downloadable `.vestige-trace.json` artifact.
pub async fn export_trace(
    State(state): State<AppState>,
    Path(run_id): Path<String>,
) -> Result<([(axum::http::HeaderName, String); 2], Json<Value>), ApiError> {
    let events = state.storage.get_trace(&run_id).map_err(storage_error)?;
    if events.is_empty() {
        return Err(StatusCode::NOT_FOUND.into());
    }
    let summary = state.storage.get_agent_run(&run_id).ok().flatten();
    let body = serde_json::json!({
        "format": "vestige-trace",
        "version": 1,
        "runId": run_id,
        "exportedAt": Utc::now().to_rfc3339(),
        "summary": summary.map(|s| serde_json::json!({
            "firstTool": s.first_tool,
            "eventCount": s.event_count,
            "retrievedCount": s.retrieved_count,
            "suppressedCount": s.suppressed_count,
            "writeCount": s.write_count,
            "vetoCount": s.veto_count,
            "startedAt": s.started_at,
            "lastAt": s.last_at,
        })),
        "events": events,
    });
    // B7: sanitize the run_id before putting it in the download filename so a
    // crafted run_id (quotes, path separators, control chars) can't break the
    // Content-Disposition header or the filename. Falls back to "trace".
    let safe: String = run_id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let safe = if safe.trim_matches('_').is_empty() {
        "trace".to_string()
    } else {
        safe
    };
    let headers = [
        (
            axum::http::header::CONTENT_TYPE,
            "application/json".to_string(),
        ),
        (
            axum::http::header::CONTENT_DISPOSITION,
            format!("attachment; filename=\"{safe}.vestige-trace.json\""),
        ),
    ];
    Ok((headers, Json(body)))
}

// ============================================================================
// MEMORY RECEIPTS (v2.2)
// ============================================================================

/// List recent retrieval receipts.
pub async fn list_receipts(
    State(state): State<AppState>,
    Query(params): Query<TraceListParams>,
) -> Result<Json<Value>, ApiError> {
    let limit = params.limit.unwrap_or(50).clamp(1, 500);
    // B5: when a run is given, scope to that run's receipts so the Black Box
    // panel shows only receipts that actually belong to the selected run.
    let receipts = match params.run.as_deref().filter(|r| !r.is_empty()) {
        Some(run_id) => state.storage.list_receipts_for_run(run_id, limit),
        None => state.storage.list_receipts(limit),
    }
    .map_err(storage_error)?;
    Ok(Json(serde_json::json!({
        "total": receipts.len(),
        "receipts": receipts,
    })))
}

fn hex64(value: Option<&Value>) -> Option<&str> {
    let text = value?.as_str()?;
    if text.len() == 64 && text.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        Some(text)
    } else {
        None
    }
}

/// One cinema frame for a gate receipt. An ALLOW is not drawn as a STOP.
/// The view is local: `export_span` stays false, and the handle is the
/// digest prefix the gate already prints. A break is the chain flag the
/// receipt reader computed against the predecessor.
pub(crate) fn cinema_proof_frame(item: &Value) -> Value {
    let decision = item.get("decision").and_then(Value::as_str).unwrap_or("");
    if decision != "STOP" {
        return serde_json::json!({
            "kind": "not-stop",
            "stop": false,
            "decision": decision,
            "local": true,
            "export_span": false,
        });
    }
    let digest = hex64(item.get("digest")).unwrap_or("");
    let proof_handle = if digest.is_empty() {
        Value::Null
    } else {
        Value::String(format!("op-receipt-{}", &digest[..16]))
    };
    let rule = item
        .get("commitment")
        .and_then(Value::as_str)
        .or_else(|| item.get("rule").and_then(Value::as_str))
        .unwrap_or("");
    serde_json::json!({
        "kind": "stop",
        "stop": true,
        "rule": rule,
        "proof_handle": proof_handle,
        "receipt_digest": if digest.is_empty() { Value::Null } else { Value::String(digest.to_string()) },
        "tool_process_created": false,
        "chain_break": item.get("chain_break").and_then(Value::as_bool).unwrap_or(false),
        "local": true,
        "export_span": false,
    })
}

fn attach_cinema_proof_frames(body: &mut Value) {
    let Some(items) = body.get_mut("items").and_then(Value::as_array_mut) else {
        return;
    };
    for item in items {
        let frame = cinema_proof_frame(item);
        if let Some(obj) = item.as_object_mut() {
            obj.insert("proof_frame".to_string(), frame);
        }
    }
}

/// Fetch one receipt by id — the payload behind "Open receipt in Cinema".
pub async fn get_receipt(
    State(state): State<AppState>,
    Path(receipt_id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let receipt = state
        .storage
        .get_receipt(&receipt_id)
        .map_err(storage_error)?
        .ok_or(StatusCode::NOT_FOUND)?;
    let mut value = serde_json::to_value(receipt).unwrap_or_default();
    // Operator STOP receipts opened from this payload carry the same frame
    // the playhead uses. A memory receipt is not a STOP and gains no frame.
    if value.get("decision").and_then(Value::as_str) == Some("STOP") {
        let frame = cinema_proof_frame(&value);
        if let Some(obj) = value.as_object_mut() {
            obj.insert("proof_frame".to_string(), frame);
        }
    }
    Ok(Json(value))
}

// ============================================================================
// TOOL BRIDGE — every MCP tool, live in the dashboard
// ============================================================================

/// Run one MCP tool for the dashboard through the same `tools/call` path an
/// agent's call takes (Strata withholding, trace, review gate, receipt,
/// events). The body is the tool's arguments object. A tool's own refusal
/// answers with its words: a withheld feature as 501 with its 4.0 code,
/// anything else as 422 `tool_error`.
pub async fn call_tool(
    State(state): State<AppState>,
    Path(tool): Path<String>,
    body: Option<Json<Value>>,
) -> Result<Json<Value>, ApiError> {
    if tool.is_empty()
        || tool.len() > 64
        || !tool.bytes().all(|b| b.is_ascii_lowercase() || b == b'_')
    {
        return Err(ApiError::reason(
            StatusCode::BAD_REQUEST,
            "invalid_input",
            "invalid_input: tool names are lowercase letters and underscores".to_string(),
        ));
    }
    let arguments = match body {
        Some(Json(Value::Object(map))) => Value::Object(map),
        Some(Json(Value::Null)) | None => serde_json::json!({}),
        Some(Json(_)) => {
            return Err(ApiError::reason(
                StatusCode::BAD_REQUEST,
                "invalid_input",
                "invalid_input: tool arguments must be a JSON object".to_string(),
            ));
        }
    };
    // A Strata replay re-derives state from the whole log while it holds the
    // store; from the dashboard it froze every other request for minutes
    // (health included). Agents keep it; the dashboard answers with why.
    if tool == "receipt" && arguments.get("action").and_then(Value::as_str) == Some("replay") {
        return Err(ApiError::reason(
            StatusCode::NOT_IMPLEMENTED,
            "too_slow_for_dashboard",
            "too_slow_for_dashboard: receipt replay re-derives state from the whole log and can hold the store for minutes; run it from an agent".to_string(),
        ));
    }
    let server = state.mcp_server();
    let call = serde_json::json!({ "name": tool, "arguments": arguments });
    // Tools do their store work synchronously inside an async fn. Each call
    // runs on a blocking thread, so a slow one never occupies the async
    // workers the rest of the dashboard is served from.
    let runtime = tokio::runtime::Handle::current();
    let result =
        tokio::task::spawn_blocking(move || runtime.block_on(server.handle_tools_call(Some(call))))
            .await
            .map_err(|e| {
                ApiError::reason(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "tool_failed",
                    format!("tool_failed: the tool call did not finish ({e})"),
                )
            })?
            .map_err(|e| ApiError::reason(StatusCode::BAD_REQUEST, "invalid_input", e.message))?;
    let structured = result
        .get("structuredContent")
        .cloned()
        .unwrap_or(Value::Null);
    if result.get("isError").and_then(Value::as_bool) == Some(true) {
        let message = structured
            .get("error")
            .and_then(Value::as_str)
            .map_or_else(|| structured.to_string(), str::to_string);
        return Err(ApiError::withheld(&message).unwrap_or_else(|| {
            ApiError::reason(StatusCode::UNPROCESSABLE_ENTITY, "tool_error", message)
        }));
    }
    Ok(Json(structured))
}

// ============================================================================
// OPERATOR STOPS — the Guard organ (Consciousness Theater)
// ============================================================================

#[derive(Debug, Deserialize)]
pub struct StopsParams {
    pub since: Option<String>,
    pub session: Option<String>,
    pub rule: Option<String>,
    pub decision: Option<String>,
    pub limit: Option<i64>,
}

/// What the Operator gate stopped and allowed, newest first: a thin adapter
/// over the read-only `precedent` tool, so the Guard organ shows exactly
/// the receipts an agent reads. Nothing here writes, approves or issues a
/// permit, and secret-shaped text stays masked by the tool.
pub async fn list_stops(
    State(_state): State<AppState>,
    Query(params): Query<StopsParams>,
) -> Result<Json<Value>, ApiError> {
    let args = serde_json::json!({
        "since": params.since,
        "session": params.session,
        "rule": params.rule,
        "decision": params.decision,
        "limit": params.limit,
    });
    // The Guard organ draws a whole window of stops, so this view reads up
    // to 2,000 records (agents get the tool's 50-record page). The reader
    // walks receipt files on disk, so it runs off the async workers.
    tokio::task::spawn_blocking(move || crate::tools::precedent::execute_wide(Some(args), 2000))
        .await
        .map_err(|e| {
            ApiError::reason(
                StatusCode::INTERNAL_SERVER_ERROR,
                "stops_failed",
                format!("stops_failed: {e}"),
            )
        })?
        .map(|mut body| {
            attach_cinema_proof_frames(&mut body);
            Json(body)
        })
        .map_err(|message| ApiError::reason(StatusCode::BAD_REQUEST, "invalid_input", message))
}

// ============================================================================
// MEMORY PRs (v2.2) — risk-gated brain-change review queue
// ============================================================================

#[derive(Debug, Deserialize)]
pub struct MemoryPrListParams {
    pub status: Option<String>,
    pub limit: Option<usize>,
}

/// List Memory PRs, optionally filtered by status.
pub async fn list_memory_prs(
    State(state): State<AppState>,
    Query(params): Query<MemoryPrListParams>,
) -> Result<Json<Value>, ApiError> {
    if crate::strata_memory::is_strata_backend(state.storage.as_ref()) {
        return Ok(Json(serde_json::json!({
            "total": 0,
            "pendingCount": 0,
            "mode": vestige_core::ReviewMode::Fast.as_str(),
            "prs": [],
            "available": false,
            "reason": "Memory PR review is not available on a Strata log in Vestige 4.0. Every write passes the log's gate and leaves a receipt instead.",
        })));
    }
    let limit = params.limit.unwrap_or(100).clamp(1, 500);
    let status = params.status.as_deref().and_then(|s| {
        serde_json::from_value::<vestige_core::MemoryPrStatus>(serde_json::Value::String(
            s.to_string(),
        ))
        .ok()
    });
    let prs = state
        .storage
        .list_memory_prs(status, limit)
        .map_err(storage_error)?;
    let pending = state.storage.count_pending_memory_prs().unwrap_or(0);
    Ok(Json(serde_json::json!({
        "total": prs.len(),
        "pendingCount": pending,
        "mode": read_review_mode(&state).as_str(),
        "prs": prs,
    })))
}

/// Fetch one Memory PR by id.
pub async fn get_memory_pr(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let pr = state
        .storage
        .get_memory_pr(&id)
        .map_err(storage_error)?
        .ok_or(StatusCode::NOT_FOUND)?;
    Ok(Json(serde_json::to_value(pr).unwrap_or_default()))
}

/// Act on a Memory PR: promote / merge / supersede / quarantine / forget /
/// ask_agent_why. `ask_agent_why` is read-only and returns the risk signals.
pub async fn act_on_memory_pr(
    State(state): State<AppState>,
    Path((id, action)): Path<(String, String)>,
) -> Result<Json<Value>, ApiError> {
    let action =
        vestige_core::MemoryPrAction::from_label(&action).ok_or(StatusCode::BAD_REQUEST)?;

    // Ask Agent Why is read-only — return the self-explaining signals.
    if matches!(action, vestige_core::MemoryPrAction::AskAgentWhy) {
        let pr = state
            .storage
            .get_memory_pr(&id)
            .map_err(storage_error)?
            .ok_or(StatusCode::NOT_FOUND)?;
        return Ok(Json(serde_json::json!({
            "id": pr.id,
            "kind": pr.kind.as_str(),
            "title": pr.title,
            "why": pr.signals,
            "explanation": "These are the risk signals that opened this Memory PR.",
        })));
    }

    let pending_decision = state
        .storage
        .decide_pending_memory_mutation(&id, action)
        .map_err(|e| {
            tracing::warn!("failed to decide pending memory mutation {id}: {e}");
            StatusCode::CONFLICT
        })?;
    let (decided, pending_effect) = match pending_decision {
        Some(decision) => (decision.pr, Some(decision.effect)),
        None => (
            state
                .storage
                .decide_memory_pr(&id, action)
                .map_err(|_| StatusCode::NOT_FOUND)?,
            None,
        ),
    };

    // B1: an accept action (promote/merge/supersede) must RELEASE the subject
    // memory from quarantine — gate_writes suppressed it, so deciding the PR
    // without un-suppressing would leave it "promoted" yet still held out of
    // retrieval. Forget/Quarantine intentionally keep it suppressed.
    let mut released = false;
    if pending_effect.is_none()
        && action.releases_memory()
        && let Some(subject_id) = decided.subject_id.as_deref()
    {
        // Use the UNCONDITIONAL quarantine release, not reverse_suppression:
        // approving a PR must restore the memory even if reviewed days later,
        // past the active-forgetting labile window (the C1 fix).
        match state.storage.release_quarantine(subject_id) {
            Ok(node) => {
                released = true;
                state.emit(VestigeEvent::MemoryUnsuppressed {
                    id: node.id.clone(),
                    remaining_count: node.suppression_count,
                    timestamp: Utc::now(),
                });
            }
            Err(e) => {
                // Best-effort: the PR is decided regardless, but surface the
                // failure so a stuck-suppressed memory isn't silent.
                tracing::warn!(
                    "memory PR {} {}d but failed to release subject {}: {}",
                    id,
                    action_label(action),
                    subject_id,
                    e
                );
            }
        }
    }

    if let Some(effect) = pending_effect {
        use vestige_core::PendingMemoryMutationEffect::{Kept, Purged, Suppressed};
        match effect {
            Kept => {}
            Purged => {
                if let Some(subject_id) = decided.subject_id.as_deref() {
                    let _ = vestige_rules::remove_memory_rules(state.storage.data_dir(), subject_id);
                }
                state.emit(VestigeEvent::MemoryDeleted {
                    id: decided.subject_id.clone().unwrap_or_default(),
                    timestamp: Utc::now(),
                });
            }
            Suppressed => {
                if let Some(subject_id) = decided.subject_id.as_deref() {
                    let _ = vestige_rules::remove_memory_rules(state.storage.data_dir(), subject_id);
                }
                if let Some(subject_id) = decided.subject_id.as_deref()
                    && let Ok(Some(node)) = state.storage.get_node(subject_id)
                {
                    state.emit(VestigeEvent::MemorySuppressed {
                        id: node.id,
                        suppression_count: node.suppression_count,
                        estimated_cascade: 0,
                        reversible_until: node
                            .suppressed_at
                            .map_or_else(Utc::now, |at| at + Duration::hours(24)),
                        timestamp: Utc::now(),
                    });
                }
            }
        }
    }

    state.emit(VestigeEvent::MemoryPrDecided {
        id: decided.id.clone(),
        decision: decided
            .decision
            .and_then(|d| serde_json::to_value(d).ok())
            .and_then(|v| v.as_str().map(String::from))
            .unwrap_or_default(),
        status: decided.status.as_str().to_string(),
        timestamp: Utc::now(),
    });

    let mut out = serde_json::to_value(&decided).unwrap_or_default();
    if let Some(obj) = out.as_object_mut() {
        obj.insert("subjectReleased".to_string(), serde_json::json!(released));
        if let Some(effect) = pending_effect {
            let label = match effect {
                vestige_core::PendingMemoryMutationEffect::Kept => "kept",
                vestige_core::PendingMemoryMutationEffect::Purged => "purged",
                vestige_core::PendingMemoryMutationEffect::Suppressed => "suppressed",
            };
            obj.insert(
                "pendingMutationEffect".to_string(),
                serde_json::json!(label),
            );
        }
    }
    Ok(Json(out))
}

/// Short label for a Memory PR action, for log lines.
fn action_label(action: vestige_core::MemoryPrAction) -> &'static str {
    use vestige_core::MemoryPrAction::{
        AskAgentWhy, Forget, Merge, Promote, Quarantine, Supersede,
    };
    match action {
        Promote => "promote",
        Merge => "merge",
        Supersede => "supersede",
        Quarantine => "quarantine",
        Forget => "forget",
        AskAgentWhy => "ask_agent_why",
    }
}

#[derive(Debug, Deserialize)]
pub struct ReviewModeBody {
    pub mode: String,
}

/// Get the current review mode (fast / risk_gated / paranoid).
pub async fn get_review_mode(State(state): State<AppState>) -> Json<Value> {
    let mode = read_review_mode(&state);
    Json(serde_json::json!({
        "mode": mode.as_str(),
        "pendingCount": state.storage.count_pending_memory_prs().unwrap_or(0),
    }))
}

/// Set the review mode. Persisted to a small JSON file in the data dir so it
/// survives restarts (local-first, no extra config service).
pub async fn set_review_mode(
    State(state): State<AppState>,
    Json(body): Json<ReviewModeBody>,
) -> Result<Json<Value>, ApiError> {
    let mode =
        vestige_core::ReviewMode::try_from_label(&body.mode).ok_or(StatusCode::BAD_REQUEST)?;
    // No Memory PR store on Strata in 4.0: a gated mode would hide writes it
    // can never release, so only fast can be set there.
    if !matches!(mode, vestige_core::ReviewMode::Fast)
        && crate::strata_memory::is_strata_backend(state.storage.as_ref())
    {
        return Err(StatusCode::CONFLICT.into());
    }
    let path = review_mode_path(&state);
    let payload = serde_json::json!({ "mode": mode.as_str() });
    // B7: atomic write (temp + rename) so a concurrent read can never see a
    // partially-written / corrupt review_mode.json, reusing the same helper the
    // Sanhedrin receipt path uses.
    write_atomic(
        &path,
        &serde_json::to_vec_pretty(&payload).unwrap_or_default(),
    )?;
    Ok(Json(serde_json::json!({ "mode": mode.as_str() })))
}

/// Path to the persisted review-mode file.
fn review_mode_path(state: &AppState) -> PathBuf {
    state.storage.data_dir().join("review_mode.json")
}

/// Read the persisted review mode, defaulting to Fast.
///
/// Delegates to [`crate::trace_recorder::read_review_mode`] so the dashboard and
/// the MCP write path read the mode through exactly one implementation. If these
/// ever diverged, the UI could report "Paranoid" while writes were auto-landing.
pub fn read_review_mode(state: &AppState) -> vestige_core::ReviewMode {
    crate::trace_recorder::read_review_mode(&state.storage)
}

// ============================================================================
// MEMORY HYGIENE + INTELLIGENCE SURFACES (live-wire endpoints)
//
// GET /api/duplicates            — cosine duplicate clusters (dedup tool reshaped)
// GET /api/contradictions        — trust-weighted contradiction pairs
// GET /api/patterns/cross-project — CrossProjectLearner hydrated on demand
// GET /api/memories/{id}/audit   — per-memory audit trail (state transitions)
// ============================================================================

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DuplicatesPlanBody {
    pub member_ids: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DuplicatesApplyBody {
    pub plan_id: String,
    #[serde(default)]
    pub confirm: bool,
}

/// Map a `dedup` tool error onto an HTTP status with the message kept, so the
/// dashboard can show the same words the MCP caller would see.
#[allow(
    clippy::needless_pass_by_value,
    reason = "passed directly to Result::map_err(dedup_tool_error)"
)]
fn dedup_tool_error(message: String) -> (StatusCode, Json<Value>) {
    let lower = message.to_ascii_lowercase();
    let status = if lower.contains("not found") {
        StatusCode::NOT_FOUND
    } else if lower.contains("not enabled") || lower.contains("not compiled") {
        StatusCode::NOT_IMPLEMENTED
    } else {
        StatusCode::BAD_REQUEST
    };
    (status, Json(serde_json::json!({ "error": message })))
}

/// POST /api/duplicates/plan: preview a reversible merge of a cluster.
///
/// Delegates to the `dedup` tool's `plan_merge`, so the dashboard and the MCP
/// surface produce the same plan ids, classification and undo reflog. Nothing
/// is written; the response says so in `note`.
pub async fn plan_duplicates_merge(
    State(state): State<AppState>,
    Json(body): Json<DuplicatesPlanBody>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    if body.member_ids.len() < 2 {
        return Err(dedup_tool_error(
            "memberIds must contain at least two memory ids".to_string(),
        ));
    }
    let args = serde_json::json!({ "action": "plan_merge", "member_ids": body.member_ids });
    crate::tools::dedup::execute_unified(&state.storage, None, Some(args))
        .await
        .map(Json)
        .map_err(dedup_tool_error)
}

/// POST /api/duplicates/apply: execute a previewed plan. The tool enforces
/// the confirm rule (anything below a `match` needs `confirm: true`); this
/// handler forwards the flag and the operation id that `dedup undo` reverses.
pub async fn apply_duplicates_merge(
    State(state): State<AppState>,
    Json(body): Json<DuplicatesApplyBody>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let args = serde_json::json!({
        "action": "apply",
        "plan_id": body.plan_id,
        "confirm": body.confirm,
    });
    crate::tools::dedup::execute_unified(&state.storage, None, Some(args))
        .await
        .map(Json)
        .map_err(dedup_tool_error)
}

#[derive(Debug, Deserialize)]
pub struct DuplicatesParams {
    pub threshold: Option<f64>,
    pub limit: Option<usize>,
}

/// Duplicate clusters for the dashboard. Reuses the `dedup` tool's
/// union-find clustering, then re-fetches each member node so the response
/// carries full content and nodeType (the tool only keeps a 120-char preview).
pub async fn list_duplicates(
    State(state): State<AppState>,
    Query(params): Query<DuplicatesParams>,
) -> Result<Json<Value>, ApiError> {
    let threshold = params.threshold.unwrap_or(0.80).clamp(0.5, 0.99);
    let limit = params.limit.unwrap_or(20).clamp(1, 50);

    let args = serde_json::json!({
        "similarity_threshold": threshold,
        "limit": limit,
    });
    let raw = crate::tools::dedup::execute(&state.storage, Some(args))
        .await
        .map_err(tool_error)?;

    let mut clusters: Vec<Value> = Vec::new();
    if let Some(raw_clusters) = raw.get("clusters").and_then(|v| v.as_array()) {
        for cluster in raw_clusters {
            let members = cluster
                .get("members")
                .and_then(|v| v.as_array())
                .cloned()
                .unwrap_or_default();

            // Representative pair similarity: max member similarity-to-anchor,
            // skipping the anchor itself (members[0], always exactly 1.0).
            let similarity = members
                .iter()
                .skip(1)
                .filter_map(|m| {
                    m.get("similarityToAnchor")
                        .and_then(|s| s.as_str())
                        .and_then(|s| s.parse::<f64>().ok())
                })
                .fold(0.0_f64, f64::max);

            let memories: Vec<Value> = members
                .iter()
                .filter_map(|m| {
                    let id = m.get("id").and_then(|v| v.as_str())?;
                    let node = state.storage.get_node(id).ok().flatten()?;
                    Some(serde_json::json!({
                        "id": node.id,
                        "content": node.content,
                        "nodeType": node.node_type,
                        "tags": node.tags,
                        "retention": node.retention_strength,
                        "createdAt": node.created_at.to_rfc3339(),
                    }))
                })
                .collect();

            if memories.len() < 2 {
                continue;
            }

            clusters.push(serde_json::json!({
                "similarity": similarity,
                "suggestedAction": if similarity >= 0.9 { "merge" } else { "review" },
                "memories": memories,
            }));
        }
    }

    Ok(Json(serde_json::json!({
        "threshold": threshold,
        "total": clusters.len(),
        "clusters": clusters,
    })))
}

#[derive(Debug, Deserialize)]
pub struct ContradictionsParams {
    pub topic: Option<String>,
    pub min_trust: Option<f64>,
    pub limit: Option<i32>,
}

/// Contradiction pairs for the dashboard. Same pairing primitives as the
/// `contradictions` MCP tool (topic overlap >= 0.4, negation/correction
/// heuristics, trust gate), but built directly against the nodes so the
/// response carries nodeType/createdAt and chronological a→b ordering
/// (a = older, b = newer — b is the memory that supersedes a).
#[allow(
    clippy::cast_precision_loss,
    reason = "word overlap counts fit comfortably within f32 24-bit mantissa"
)]
fn ratio_f32(num: usize, den: usize) -> f32 {
    num as f32 / den as f32
}

pub async fn list_contradictions(
    State(state): State<AppState>,
    Query(params): Query<ContradictionsParams>,
) -> Result<Json<Value>, ApiError> {
    use crate::tools::cross_reference::{appears_contradictory, compute_trust};

    let limit = params.limit.unwrap_or(50).clamp(2, 200);
    let min_trust = params.min_trust.unwrap_or(0.3).clamp(0.0, 1.0);
    // A Strata log pairs nothing by wording: tension is what the log recorded.
    if crate::strata_memory::is_strata_backend(state.storage.as_ref()) {
        return recorded_tension_pairs(&state, usize::try_from(limit).unwrap_or(50));
    }
    let topic_param = params
        .topic
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from);

    let memories = if let Some(topic) = topic_param.as_deref() {
        state
            .storage
            .hybrid_search(topic, limit, 0.3, 0.7)
            .map_err(storage_error)?
            .into_iter()
            .map(|result| result.node)
            .collect::<Vec<_>>()
    } else {
        state
            .storage
            .get_all_nodes(limit, 0)
            .map_err(storage_error)?
    };

    let trusts: Vec<f64> = memories
        .iter()
        .map(|m| compute_trust(m.retention_strength, m.stability, m.reps, m.lapses))
        .collect();
    let lowers: Vec<String> = memories.iter().map(|m| m.content.to_lowercase()).collect();
    let word_sets: Vec<HashSet<&str>> = lowers
        .iter()
        .map(|s| s.split_whitespace().filter(|w| w.len() > 3).collect())
        .collect();
    let mut postings: std::collections::HashMap<&str, Vec<usize>> =
        std::collections::HashMap::new();
    for (idx, words) in word_sets.iter().enumerate() {
        if trusts.get(idx).copied().unwrap_or(0.0) < min_trust || words.is_empty() {
            continue;
        }
        for &w in words {
            postings.entry(w).or_default().push(idx);
        }
    }

    let mut pairs: Vec<(f32, Value)> = Vec::new();
    let mut hit_counts = vec![0usize; memories.len()];
    let mut touched: Vec<usize> = Vec::new();
    for i in 0..memories.len() {
        let Some(words_i) = word_sets.get(i) else {
            continue;
        };
        let len_i = words_i.len();
        let Some(&x_trust) = trusts.get(i) else {
            continue;
        };
        if x_trust < min_trust || len_i == 0 {
            continue;
        }
        for &w in words_i {
            if let Some(list) = postings.get(w) {
                for &j in list.iter().rev() {
                    if j <= i {
                        break;
                    }
                    if let Some(slot) = hit_counts.get_mut(j) {
                        if *slot == 0 {
                            touched.push(j);
                        }
                        *slot += 1;
                    }
                }
            }
        }
        if touched.is_empty() {
            continue;
        }
        if touched.len() > 1 {
            touched.sort_unstable();
        }
        let Some(x) = memories.get(i) else {
            continue;
        };
        for &j in &touched {
            let Some(slot) = hit_counts.get_mut(j) else {
                continue;
            };
            let intersection = *slot;
            *slot = 0;
            let len_j = word_sets.get(j).map_or(0, HashSet::len);
            let union = len_i + len_j - intersection;
            if union == 0 {
                continue;
            }
            let overlap = ratio_f32(intersection, union);
            if overlap < 0.4 {
                continue;
            }
            let (Some(y), Some(&y_trust)) = (memories.get(j), trusts.get(j)) else {
                continue;
            };
            if !appears_contradictory(&x.content, &y.content) {
                continue;
            }

            // a = older, b = newer (b supersedes a).
            let ((a, trust_a), (b, trust_b)) = if x.created_at <= y.created_at {
                ((x, x_trust), (y, y_trust))
            } else {
                ((y, y_trust), (x, x_trust))
            };
            let date_diff_days = (b.created_at - a.created_at).num_days().abs();
            let topic_label = topic_param
                .clone()
                .unwrap_or_else(|| shared_keywords(&a.content, &b.content));

            pairs.push((
                overlap,
                serde_json::json!({
                    "memory_a_id": a.id,
                    "memory_b_id": b.id,
                    "memory_a_preview": a.content.chars().take(200).collect::<String>(),
                    "memory_b_preview": b.content.chars().take(200).collect::<String>(),
                    "memory_a_type": a.node_type,
                    "memory_b_type": b.node_type,
                    "memory_a_created": a.created_at.to_rfc3339(),
                    "memory_b_created": b.created_at.to_rfc3339(),
                    "memory_a_tags": a.tags,
                    "memory_b_tags": b.tags,
                    "trust_a": (trust_a * 100.0).round() / 100.0,
                    "trust_b": (trust_b * 100.0).round() / 100.0,
                    "similarity": overlap,
                    "date_diff_days": date_diff_days,
                    "topic": topic_label,
                }),
            ));
        }
        touched.clear();
    }

    pairs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let contradictions: Vec<Value> = pairs.into_iter().map(|(_, v)| v).collect();

    Ok(Json(serde_json::json!({
        "memoriesAnalyzed": memories.len(),
        "total": contradictions.len(),
        "contradictions": contradictions,
    })))
}

/// Edge types that record one memory standing against, replacing or closing
/// another. Only these join a pair on the Healing organ.
const TENSION_EDGES: [&str; 4] = ["corrects", "supersedes", "contradicts", "closed_by"];

/// Healing pairs on a Strata log: every recorded `corrects` / `supersedes` /
/// `contradicts` / `closed_by` edge whose two memories still resolve, newest
/// first, in the dashboard's contradiction contract (a = older, b = newer).
/// `similarity` carries the edge's recorded strength and `topic` its type;
/// `relation`, `source_id` and `target_id` keep the edge's own direction.
fn recorded_tension_pairs(state: &AppState, limit: usize) -> Result<Json<Value>, ApiError> {
    use crate::tools::cross_reference::compute_trust;

    let edges = state.storage.get_all_connections().map_err(storage_error)?;
    let mut recorded: Vec<_> = edges
        .into_iter()
        .filter(|e| TENSION_EDGES.contains(&e.link_type.as_str()) && e.source_id != e.target_id)
        .collect();
    recorded.sort_by_key(|e| Reverse(e.created_at));

    let mut seen = HashSet::new();
    let mut pairs = Vec::new();
    for edge in recorded {
        if pairs.len() >= limit {
            break;
        }
        let Some(source) = state
            .storage
            .get_node(&edge.source_id)
            .map_err(storage_error)?
        else {
            continue;
        };
        let Some(target) = state
            .storage
            .get_node(&edge.target_id)
            .map_err(storage_error)?
        else {
            continue;
        };
        if !seen.insert((
            edge.source_id.clone(),
            edge.target_id.clone(),
            edge.link_type.clone(),
        )) {
            continue;
        }
        let (a, b) = if source.created_at <= target.created_at {
            (&source, &target)
        } else {
            (&target, &source)
        };
        let trust = |n: &KnowledgeNode| {
            (compute_trust(n.retention_strength, n.stability, n.reps, n.lapses) * 100.0).round()
                / 100.0
        };
        pairs.push(serde_json::json!({
            "memory_a_id": a.id,
            "memory_b_id": b.id,
            "memory_a_preview": a.content.chars().take(200).collect::<String>(),
            "memory_b_preview": b.content.chars().take(200).collect::<String>(),
            "memory_a_type": a.node_type,
            "memory_b_type": b.node_type,
            "memory_a_created": a.created_at.to_rfc3339(),
            "memory_b_created": b.created_at.to_rfc3339(),
            "memory_a_tags": a.tags,
            "memory_b_tags": b.tags,
            "trust_a": trust(a),
            "trust_b": trust(b),
            "similarity": edge.strength.clamp(0.0, 1.0),
            "date_diff_days": (b.created_at - a.created_at).num_days().abs(),
            "topic": edge.link_type,
            "relation": edge.link_type,
            "source_id": edge.source_id,
            "target_id": edge.target_id,
            "recorded_at": edge.created_at.to_rfc3339(),
        }));
    }

    let involved: HashSet<&str> = pairs
        .iter()
        .flat_map(|p| [p["memory_a_id"].as_str(), p["memory_b_id"].as_str()])
        .flatten()
        .collect();
    Ok(Json(serde_json::json!({
        "memoriesAnalyzed": involved.len(),
        "total": pairs.len(),
        "contradictions": pairs,
        "source": "recorded_edges",
        "edgeTypes": TENSION_EDGES,
    })))
}

/// Top shared substantive keywords between two contents — same tokenization
/// as `topic_overlap` (lowercase, whitespace split, length > 3), trimmed of
/// punctuation for display. Deterministic: longest-first, then alphabetical.
fn shared_keywords(a: &str, b: &str) -> String {
    let a_lower = a.to_lowercase();
    let b_lower = b.to_lowercase();
    let tokenize = |s: &'_ str| -> HashSet<String> {
        s.split_whitespace()
            .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()).to_string())
            .filter(|w| w.len() > 3)
            .collect()
    };
    let a_words = tokenize(&a_lower);
    let b_words = tokenize(&b_lower);
    let mut shared: Vec<&String> = a_words.intersection(&b_words).collect();
    shared.sort_by(|x, y| y.len().cmp(&x.len()).then_with(|| x.cmp(y)));
    shared
        .into_iter()
        .take(3)
        .cloned()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Cross-project pattern transfer. The `CrossProjectLearner` state is not
/// persisted, so hydrate on demand: fetch the 500 most recent memories, infer
/// project + category for each, run `learn_from_memories`, then map the
/// discovered patterns to the dashboard DTO. Only the six frontend categories
/// are emitted; sparse or empty results are expected on small stores.
pub async fn get_cross_project_patterns(
    State(state): State<AppState>,
) -> Result<Json<Value>, ApiError> {
    use std::collections::HashMap;
    use vestige_core::advanced::cross_project::{
        CrossProjectLearner, MemoryForLearning, PatternCategory,
    };

    let nodes = state.storage.get_all_nodes(500, 0).map_err(storage_error)?;

    let mut projects: Vec<String> = Vec::new();
    // Earliest memory creation per project — used to order projects_seen_in
    // (the learner stores them in HashSet order, which is nondeterministic).
    let mut project_first_seen: HashMap<String, DateTime<Utc>> = HashMap::new();
    let mut memories: Vec<MemoryForLearning> = Vec::new();

    for node in &nodes {
        // Memories with no real project attribution are skipped — patterns
        // need genuine cross-project evidence, not an "unknown" bucket.
        let Some(project) = infer_project(node) else {
            continue;
        };
        if !projects.contains(&project) {
            projects.push(project.clone());
        }
        project_first_seen
            .entry(project.clone())
            .and_modify(|t| {
                if node.created_at < *t {
                    *t = node.created_at;
                }
            })
            .or_insert(node.created_at);
        memories.push(MemoryForLearning {
            id: node.id.clone(),
            content: node.content.clone(),
            project_name: project,
            category: infer_category(node),
        });
    }

    let learner = CrossProjectLearner::new();
    learner.learn_from_memories(&memories);

    let mut patterns: Vec<Value> = learner
        .get_all_patterns()
        .into_iter()
        .filter_map(|p| {
            let category = match p.pattern.category {
                PatternCategory::ErrorHandling => "ErrorHandling",
                PatternCategory::AsyncConcurrency => "AsyncConcurrency",
                PatternCategory::Testing => "Testing",
                PatternCategory::Architecture => "Architecture",
                PatternCategory::Performance => "Performance",
                PatternCategory::Security => "Security",
                // Frontend tracks exactly six categories; drop the rest.
                _ => return None,
            };

            let mut seen_in = p.projects_seen_in.clone();
            seen_in.sort_by_key(|proj| {
                project_first_seen
                    .get(proj)
                    .copied()
                    .unwrap_or_else(Utc::now)
            });
            let origin_project = seen_in.first().cloned()?;
            let transferred_to: Vec<String> = seen_in.into_iter().skip(1).collect();

            Some(serde_json::json!({
                "name": p.pattern.name,
                "category": category,
                "origin_project": origin_project,
                "transferred_to": transferred_to,
                "transfer_count": transferred_to.len(),
                "last_used": p.last_seen.to_rfc3339(),
                "confidence": p.confidence,
            }))
        })
        .collect();

    // Deterministic order: confidence desc, then name.
    patterns.sort_by(|a, b| {
        let ca = a["confidence"].as_f64().unwrap_or(0.0);
        let cb = b["confidence"].as_f64().unwrap_or(0.0);
        cb.partial_cmp(&ca)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a["name"].as_str().cmp(&b["name"].as_str()))
    });

    Ok(Json(serde_json::json!({
        "projects": projects,
        "patterns": patterns,
    })))
}

/// Infer which project a memory belongs to. Priority order:
/// 1. connector envelope's `source_project` (authoritative)
/// 2. a `codebase:{name}` / `project:{name}` tag (codebase tool convention)
/// 3. the `source` field when it is a bare project identifier
///
/// Returns None when no real attribution exists — such memories are skipped.
fn infer_project(node: &vestige_core::KnowledgeNode) -> Option<String> {
    if let Some(project) = node
        .source_envelope
        .as_ref()
        .and_then(|e| e.source_project.as_deref())
        .filter(|p| !p.trim().is_empty())
    {
        return Some(project.trim().to_string());
    }

    for tag in &node.tags {
        for prefix in ["codebase:", "project:"] {
            if let Some(name) = tag.strip_prefix(prefix).filter(|n| !n.trim().is_empty()) {
                return Some(name.trim().to_string());
            }
        }
    }

    // `codebase` tool sets source to the bare codebase name. Reject paths and
    // URLs by shape; no list of generic labels.
    if let Some(source) = node.source.as_deref().map(str::trim)
        && !source.is_empty()
        && !source.contains('/')
        && !source.contains(':')
        && !source.contains(char::is_whitespace)
    {
        return Some(source.to_string());
    }

    None
}

/// Map a memory onto a `PatternCategory` only through an explicit tag equal to
/// a category's canonical name. No keyword list over content.
fn infer_category(
    node: &vestige_core::KnowledgeNode,
) -> Option<vestige_core::advanced::cross_project::PatternCategory> {
    node.tags
        .iter()
        .find_map(|t| vestige_core::advanced::cross_project::PatternCategory::from_tag(t))
}

#[derive(Debug, Deserialize)]
pub struct AuditParams {
    pub limit: Option<i32>,
}

/// Per-memory audit trail: state transitions mapped to the 8 dashboard
/// `AuditAction`s, plus a synthetic `created` event at node creation time.
/// Events are returned newest-first (matches `splitVisible` in the frontend).
pub async fn get_memory_audit(
    State(state): State<AppState>,
    Path(id): Path<String>,
    Query(params): Query<AuditParams>,
) -> Result<Json<Value>, ApiError> {
    let limit = params.limit.unwrap_or(100).clamp(1, 500);

    let node = state
        .storage
        .get_node(&id)
        .map_err(storage_error)?
        .ok_or(StatusCode::NOT_FOUND)?;

    let transitions = state
        .storage
        .get_state_transitions(&id, limit)
        .map_err(storage_error)?;

    let mut events: Vec<(DateTime<Utc>, Value)> = Vec::new();
    for t in &transitions {
        let Some(action) = audit_action_for(&t.reason_type, &t.from_state, &t.to_state) else {
            continue;
        };
        let triggered_by = match t.reason_type.as_str() {
            "user_suppression" | "manual_override" => "user",
            _ => "system",
        };
        let reason = t
            .reason_data
            .clone()
            .unwrap_or_else(|| format!("{} → {} ({})", t.from_state, t.to_state, t.reason_type));
        events.push((
            t.timestamp,
            serde_json::json!({
                "action": action,
                "timestamp": t.timestamp.to_rfc3339(),
                "reason": reason,
                "triggered_by": triggered_by,
            }),
        ));
    }

    // Synthetic anchor: every memory's trail begins with its creation.
    events.push((
        node.created_at,
        serde_json::json!({
            "action": "created",
            "timestamp": node.created_at.to_rfc3339(),
            "reason": "Memory ingested",
            "triggered_by": "system",
        }),
    ));

    // Newest-first, matching the frontend's expected ordering.
    events.sort_by_key(|(ts, _)| Reverse(*ts));
    let events: Vec<Value> = events.into_iter().map(|(_, v)| v).collect();

    Ok(Json(serde_json::json!({
        "memoryId": node.id,
        "events": events,
    })))
}

/// Map a `state_transitions.reason_type` onto a dashboard `AuditAction`.
///
/// Real reason_type values (see migrations.rs V-schema comment): access,
/// time_decay, cue_reactivation, competition_loss, interference_resolved,
/// user_suppression, suppression_expired, manual_override, system_init.
/// Unknown reasons fall back to the state-rank direction (up → promoted,
/// down → demoted, flat → accessed). `system_init` is dropped because the
/// synthetic `created` event already anchors the trail.
fn audit_action_for(reason_type: &str, from_state: &str, to_state: &str) -> Option<&'static str> {
    match reason_type {
        "access" | "cue_reactivation" => Some("accessed"),
        "time_decay" | "competition_loss" => Some("demoted"),
        "user_suppression" => Some("suppressed"),
        "suppression_expired" | "interference_resolved" => Some("reconsolidated"),
        "manual_override" => Some("edited"),
        "system_init" => None,
        other if other.contains("dream") => Some("dreamed"),
        _ => {
            let rank = |s: &str| match s {
                "active" => 3,
                "silent" => 1,
                "unavailable" => 0,
                _ => 2,
            };
            Some(match rank(to_state).cmp(&rank(from_state)) {
                std::cmp::Ordering::Greater => "promoted",
                std::cmp::Ordering::Less => "demoted",
                std::cmp::Ordering::Equal => "accessed",
            })
        }
    }
}

// ============================================================================
// OBSERVATORY BOOTSTRAP, CAUSAL WHY-INSPECTOR & STRATA LOG VERIFICATION
// ============================================================================

fn split_uid64(id: &str) -> (u32, u32) {
    let uid = vestige_telemetry::fnv1a_64(id.as_bytes());
    let lo = u32::try_from(uid & 0xFFFF_FFFF).unwrap_or(0);
    let hi = u32::try_from(uid >> 32).unwrap_or(0);
    (lo, hi)
}

fn clean_headline(content: &str) -> String {
    content
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .map_or_default(|line| {
            line.chars()
                .take(120)
                .collect::<String>()
                .trim()
                .to_string()
        })
}

fn extract_prefixed_tag(tags: &[String], prefix: &str) -> Option<String> {
    tags.iter().find_map(|tag| {
        tag.strip_prefix(prefix)
            .map(str::trim)
            .filter(|val| !val.is_empty())
            .map(ToString::to_string)
    })
}

fn strip_trailing_line_col(raw: &str) -> &str {
    let mut cur = raw;
    for _ in 0..2 {
        if let Some((before, after)) = cur.rsplit_once(':')
            && !before.is_empty()
            && !before.ends_with(':')
            && !after.is_empty()
            && after.bytes().all(|b| b.is_ascii_digit())
        {
            cur = before;
        } else {
            break;
        }
    }
    cur
}

fn normalize_file_candidate(raw: &str) -> Option<String> {
    let trimmed = raw
        .trim()
        .trim_matches(|c: char| {
            matches!(
                c,
                '`' | '\'' | '\"' | '(' | ')' | '[' | ']' | '{' | '}' | '<' | '>' | ',' | ';'
            )
        })
        .trim_end_matches('.');
    if trimmed.is_empty()
        || trimmed.starts_with('-')
        || trimmed.contains("://")
        || trimmed.contains(char::is_whitespace)
        || trimmed.chars().any(char::is_control)
        || trimmed
            .bytes()
            .any(|b| matches!(b, b'*' | b'?' | b'$' | b'|' | b'&' | b'='))
    {
        return None;
    }
    let without_line = strip_trailing_line_col(trimmed);
    let norm = without_line.replace('\\', "/");
    let clean = norm.strip_prefix("./").unwrap_or(&norm);
    if !clean.contains('/') || clean.contains("..") || clean.contains("::") {
        return None;
    }
    let file_name = clean.rsplit('/').next()?;
    let (stem, ext) = file_name.rsplit_once('.')?;
    if stem.is_empty()
        || ext.is_empty()
        || ext.len() > 10
        || !ext.bytes().all(|b| b.is_ascii_alphanumeric())
        || !ext.bytes().any(|b| b.is_ascii_alphabetic())
    {
        return None;
    }
    Some(clean.to_string())
}

fn extract_backtick_file_path(content: &str) -> Option<String> {
    let mut rest = content;
    while let Some(start) = rest.find('`') {
        let after_open = rest.get(start + 1..)?;
        let Some(end) = after_open.find('`') else {
            break;
        };
        let span = after_open.get(..end).unwrap_or("");
        if let Some(path) = normalize_file_candidate(span) {
            return Some(path);
        }
        rest = after_open.get(end + 1..).unwrap_or("");
    }
    None
}

fn extract_file_paths_from_text(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut push_unique = |p: String| {
        if !out.contains(&p) {
            out.push(p);
        }
    };
    if let Some(bt) = extract_backtick_file_path(text) {
        push_unique(bt);
    }
    for token in text.split_whitespace() {
        if let Some(path) = normalize_file_candidate(token) {
            push_unique(path);
        }
    }
    out
}

#[derive(Debug, Clone)]
struct NodeEnrichment {
    headline: String,
    file_anchor: Option<String>,
    symbol_anchor: Option<String>,
    commit_anchor: Option<String>,
    project_anchor: Option<String>,
    is_suppressed: bool,
}

fn collect_strata_anchors(
    storage: &vestige_core::Storage,
    nodes: &[KnowledgeNode],
) -> std::collections::HashMap<String, (Option<String>, Option<String>)> {
    if let Some(map) = crate::strata_memory::read_store(storage, |store| {
        let mut out = std::collections::HashMap::with_capacity(nodes.len());
        for n in nodes {
            let anchors = store.anchors_for(&n.id);
            if let Some(first) = anchors.iter().find(|a| !a.file_path.trim().is_empty()) {
                out.insert(
                    n.id.clone(),
                    (
                        Some(first.file_path.trim().replace('\\', "/")),
                        first
                            .symbol
                            .as_deref()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(ToString::to_string),
                    ),
                );
            }
        }
        out
    }) {
        return map;
    }
    let ids: Vec<String> = nodes.iter().map(|n| n.id.clone()).collect();
    storage
        .code_anchors_for_nodes(&ids)
        .unwrap_or_default()
        .into_iter()
        .filter_map(|(id, anchors)| {
            let first = anchors
                .into_iter()
                .find(|a| !a.file_path.trim().is_empty())?;
            Some((
                id,
                (
                    Some(first.file_path.trim().replace('\\', "/")),
                    first
                        .symbol
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(ToString::to_string),
                ),
            ))
        })
        .collect()
}

fn enrich_node(
    node: &KnowledgeNode,
    strata_anchors: &std::collections::HashMap<String, (Option<String>, Option<String>)>,
) -> NodeEnrichment {
    let (strata_file, strata_symbol) = strata_anchors
        .get(&node.id)
        .cloned()
        .unwrap_or((None, None));
    let file_anchor = strata_file
        .or_else(|| {
            extract_prefixed_tag(&node.tags, "file:").map(|p| p.replace('\\', "/"))
        })
        .or_else(|| extract_backtick_file_path(&node.content));
    let symbol_anchor = extract_prefixed_tag(&node.tags, "symbol:").or(strata_symbol);
    let commit_anchor = extract_prefixed_tag(&node.tags, "commit:");
    let project_anchor = extract_prefixed_tag(&node.tags, "project:");
    let is_suppressed = node.retention_strength <= 0.001;
    NodeEnrichment {
        headline: clean_headline(&node.content),
        file_anchor,
        symbol_anchor,
        commit_anchor,
        project_anchor,
        is_suppressed,
    }
}

fn normalize_epoch_ms(raw: i64) -> i64 {
    if raw > 0 && raw < 100_000_000_000 {
        raw.saturating_mul(1_000)
    } else {
        raw.max(0)
    }
}

fn parse_session_entry(session_id: &str, entry: &Value) -> Option<(i64, Value)> {
    fn push_id(injected: &mut Vec<String>, id: &str) {
        let clean = id.trim();
        if !clean.is_empty() && !injected.iter().any(|existing| existing == clean) {
            injected.push(clean.to_string());
        }
    }
    let sid = session_id.trim();
    if sid.is_empty() {
        return None;
    }
    let mut injected: Vec<String> = Vec::new();

    for key in ["injectedMemoryIds", "injected_memory_ids", "memoryIds"] {
        if let Some(arr) = entry.get(key).and_then(Value::as_array) {
            for item in arr {
                if let Some(id) = item.as_str() {
                    push_id(&mut injected, id);
                }
            }
        }
    }

    let mut max_ctx_touched: i64 = 0;
    if let Some(contexts) = entry.get("contexts").and_then(Value::as_object) {
        for ctx in contexts.values() {
            if let Some(t) = ctx.get("touched").and_then(Value::as_i64) {
                max_ctx_touched = max_ctx_touched.max(t);
            }
            if let Some(held) = ctx.get("held").and_then(Value::as_array) {
                for item in held {
                    if let Some(id) = item.as_str() {
                        push_id(&mut injected, id);
                    } else if let Some(pair) = item.as_array()
                        && let Some(id) = pair.first().and_then(Value::as_str)
                    {
                        push_id(&mut injected, id);
                    } else if let Some(id) = item.get("id").and_then(Value::as_str) {
                        push_id(&mut injected, id);
                    }
                }
            }
        }
    }

    if injected.is_empty()
        && let Some(manifest) = entry
            .get("checkpoint")
            .and_then(|c| c.get("manifest"))
            .and_then(Value::as_array)
    {
        for item in manifest {
            if let Some(id) = item.as_str() {
                push_id(&mut injected, id);
            }
        }
    }

    let last_active_ms = entry
        .get("lastActiveMs")
        .or_else(|| entry.get("last_active_ms"))
        .and_then(Value::as_i64)
        .map_or_else(
            || {
                let touched = entry
                    .get("touched")
                    .and_then(Value::as_i64)
                    .unwrap_or(0)
                    .max(max_ctx_touched);
                normalize_epoch_ms(touched)
            },
            normalize_epoch_ms,
        );

    Some((
        last_active_ms,
        serde_json::json!({
            "sessionId": sid,
            "injectedMemoryIds": injected,
            "lastActiveMs": last_active_ms,
        }),
    ))
}

fn read_active_reflex_sessions(data_dir: &FsPath) -> Vec<Value> {
    let sessions_path = data_dir.join("reflex").join("sessions.json");
    let Ok(raw) = fs::read_to_string(sessions_path) else {
        return Vec::new();
    };
    let Ok(parsed) = serde_json::from_str::<Value>(&raw) else {
        return Vec::new();
    };

    let mut rows: Vec<(i64, String, Value)> = Vec::new();
    match parsed {
        Value::Object(map) => {
            if let Some(arr) = map.get("sessions").and_then(Value::as_array) {
                for item in arr {
                    let sid = item
                        .get("sessionId")
                        .or_else(|| item.get("session_id"))
                        .or_else(|| item.get("id"))
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    if let Some((ms, val)) = parse_session_entry(sid, item) {
                        rows.push((ms, sid.to_string(), val));
                    }
                }
            } else {
                for (sid, entry) in &map {
                    if let Some((ms, val)) = parse_session_entry(sid, entry) {
                        rows.push((ms, sid.clone(), val));
                    }
                }
            }
        }
        Value::Array(arr) => {
            for item in arr {
                let sid = item
                    .get("sessionId")
                    .or_else(|| item.get("session_id"))
                    .or_else(|| item.get("id"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if let Some((ms, val)) = parse_session_entry(sid, &item) {
                    rows.push((ms, sid.to_string(), val));
                }
            }
        }
        _ => {}
    }

    rows.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    rows.into_iter().map(|(_, _, val)| val).collect()
}

async fn load_observatory_contradictions(state: &AppState) -> Vec<Value> {
    let storage_clone = std::sync::Arc::clone(&state.storage);
    if let Ok(val) = crate::tools::contradictions::execute(
        &storage_clone,
        Some(serde_json::json!({ "limit": 30 })),
    )
    .await
        && let Some(arr) = val.get("contradictions").and_then(Value::as_array)
    {
        return arr.clone();
    }
    if crate::strata_memory::is_strata_backend(state.storage.as_ref())
        && let Ok(Json(val)) = recorded_tension_pairs(state, 30)
        && let Some(arr) = val.get("contradictions").and_then(Value::as_array)
    {
        return arr.clone();
    }
    Vec::new()
}

/// Single-request live Strata bootstrap payload for the WebGPU Observatory:
/// up to 200 live memories with deterministic 64-bit FNV-1a split UIDs,
/// codebase/file/symbol/commit/project anchors, recorded graph edges among
/// those memories, real Strata log head + mesh digest metadata, recent
/// Operator gate executions (`STOP` + `ALLOW` + `PASS`), active sessions,
/// recorded contradictions, verification commands, and active governance mode.
///
/// Always answers `200 OK` with `nodes: []` and `edges: []` on an empty Strata
/// store — never `404`.
pub async fn get_observatory_bootstrap(
    State(state): State<AppState>,
) -> Result<Json<Value>, ApiError> {
    let nodes = state.storage.get_all_nodes(200, 0).map_err(storage_error)?;
    let total_memories = memory_count(&state.storage)
        .unwrap_or_else(|_| i64::try_from(nodes.len()).unwrap_or(0));

    let strata_meta = crate::strata_memory::read_store(state.storage.as_ref(), |store| {
        let head = store.log().head();
        (
            head.last_acked_seq,
            crate::capsule::hex(&head.last_frame_hash),
            crate::capsule::hex(&head.prev_segment_hash),
            crate::capsule::hex(&store.mesh_digest()),
            store.head_clock_ms(),
            store.checkpoints().len(),
        )
    });
    let is_open_strata = strata_meta.is_some();
    let is_strata =
        is_open_strata || crate::strata_memory::is_strata_backend(state.storage.as_ref());
    let proof_header = crate::resources::proof_header::line(state.storage.as_ref());
    let (
        head_seq,
        head_frame_hash,
        prev_segment_hash,
        mesh_digest,
        clock_ms,
        checkpoint_count,
    ) = strata_meta.unwrap_or_else(|| {
        let zeros = "0".repeat(64);
        (0, zeros.clone(), zeros.clone(), zeros, 0, 0)
    });

    let strata_anchors = collect_strata_anchors(state.storage.as_ref(), &nodes);
    let mut loaded_ids: HashSet<&str> = HashSet::with_capacity(nodes.len());
    let mut nodes_json: Vec<Value> = Vec::with_capacity(nodes.len());
    for n in &nodes {
        loaded_ids.insert(n.id.as_str());
        let (uid_lo, uid_hi) = split_uid64(&n.id);
        let label = if n.content.chars().count() > 80 {
            format!("{}...", n.content.chars().take(77).collect::<String>())
        } else {
            n.content.clone()
        };
        let enriched = enrich_node(n, &strata_anchors);
        nodes_json.push(serde_json::json!({
            "id": n.id,
            "uidLo": uid_lo,
            "uidHi": uid_hi,
            "label": label,
            "headline": enriched.headline,
            "content": n.content,
            "nodeType": n.node_type,
            "retention": n.retention_strength,
            "storageStrength": n.storage_strength,
            "retrievalStrength": n.retrieval_strength,
            "tags": n.tags,
            "source": n.source,
            "createdAt": n.created_at.to_rfc3339(),
            "updatedAt": n.updated_at.to_rfc3339(),
            "sealed": is_open_strata,
            "fileAnchor": enriched.file_anchor,
            "symbolAnchor": enriched.symbol_anchor,
            "commitAnchor": enriched.commit_anchor,
            "projectAnchor": enriched.project_anchor,
            "isSuppressed": enriched.is_suppressed,
        }));
    }

    let mut edges_json: Vec<Value> = Vec::new();
    if !loaded_ids.is_empty() {
        let all_edges = state.storage.get_all_connections().unwrap_or_default();
        let mut seen_edges: HashSet<(String, String, String)> = HashSet::new();
        for e in all_edges {
            if !loaded_ids.contains(e.source_id.as_str())
                || !loaded_ids.contains(e.target_id.as_str())
            {
                continue;
            }
            if !seen_edges.insert((
                e.source_id.clone(),
                e.target_id.clone(),
                e.link_type.clone(),
            )) {
                continue;
            }
            let (src_lo, src_hi) = split_uid64(&e.source_id);
            let (dst_lo, dst_hi) = split_uid64(&e.target_id);
            edges_json.push(serde_json::json!({
                "source": e.source_id,
                "target": e.target_id,
                "sourceUidLo": src_lo,
                "sourceUidHi": src_hi,
                "targetUidLo": dst_lo,
                "targetUidHi": dst_hi,
                "weight": e.strength,
                "edgeType": e.link_type,
            }));
        }
    }

    let stops_raw = tokio::task::spawn_blocking(|| {
        crate::tools::precedent::execute_wide(
            Some(serde_json::json!({ "decision": "all", "limit": 100 })),
            100,
        )
    })
    .await
    .ok()
    .and_then(Result::ok);

    let (stop_items, stops_envelope) = if let Some(mut body) = stops_raw {
        attach_cinema_proof_frames(&mut body);
        let items = body
            .get("items")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        (items, body)
    } else {
        (Vec::new(), serde_json::json!({ "items": [], "total": 0 }))
    };

    let active_sessions = read_active_reflex_sessions(state.storage.data_dir());
    let contradictions = load_observatory_contradictions(&state).await;
    let review_mode = read_review_mode(&state);
    let pending_count = state.storage.count_pending_memory_prs().unwrap_or(0);

    Ok(Json(serde_json::json!({
        "nodes": nodes_json,
        "edges": edges_json,
        "nodeCount": nodes_json.len(),
        "edgeCount": edges_json.len(),
        "totalMemories": total_memories,
        "isStrata": is_strata,
        "headSeq": head_seq,
        "headFrameHash": head_frame_hash,
        "prevSegmentHash": prev_segment_hash,
        "meshDigest": mesh_digest,
        "clockMs": clock_ms,
        "checkpointCount": checkpoint_count,
        "proofHeader": proof_header,
        "strata": {
            "isStrata": is_strata,
            "headSeq": head_seq,
            "headFrameHash": head_frame_hash,
            "prevSegmentHash": prev_segment_hash,
            "meshDigest": mesh_digest,
            "clockMs": clock_ms,
            "checkpointCount": checkpoint_count,
            "proofHeader": proof_header,
        },
        "stops": stop_items,
        "operator": stops_envelope,
        "activeSessions": active_sessions,
        "contradictions": contradictions,
        "verifyCommands": {
            "commitProofCli": "vestige verify-proof --repo . --commit HEAD",
            "strataVerifyEndpoint": "/api/strata/verify",
        },
        "mode": review_mode.as_str(),
        "pendingCount": pending_count,
        "governance": {
            "mode": review_mode.as_str(),
            "pendingCount": pending_count,
        },
    })))
}

#[derive(Debug, Default, Deserialize)]
pub struct ObservatoryWhyParams {
    #[serde(alias = "memoryId")]
    pub memory_id: Option<String>,
    #[serde(alias = "stopDigest")]
    pub stop_digest: Option<String>,
    pub session: Option<String>,
    pub file: Option<String>,
    pub rule: Option<String>,
    pub target: Option<String>,
}

fn trimmed_opt(opt: Option<&str>) -> Option<&str> {
    opt.map(str::trim).filter(|s| !s.is_empty())
}

fn paths_overlap(a: &str, b: &str) -> bool {
    let na = a.trim().replace('\\', "/");
    let nb = b.trim().replace('\\', "/");
    let ca = na.strip_prefix("./").unwrap_or(&na);
    let cb = nb.strip_prefix("./").unwrap_or(&nb);
    if ca.is_empty() || cb.is_empty() {
        return false;
    }
    if ca == cb {
        return true;
    }
    ca.ends_with(&format!("/{cb}")) || cb.ends_with(&format!("/{ca}"))
}

fn tokenize_for_context_match(text: &str) -> HashSet<String> {
    text.split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '-' && c != '.')
        .map(|tok| tok.trim_matches('.').to_ascii_lowercase())
        .filter(|tok| tok.len() >= 3)
        .collect()
}

fn format_why_memory_entry(
    node: &KnowledgeNode,
    enriched: &NodeEnrichment,
    relation: &str,
) -> Value {
    let (uid_lo, uid_hi) = split_uid64(&node.id);
    serde_json::json!({
        "kind": "memory",
        "id": node.id,
        "uidLo": uid_lo,
        "uidHi": uid_hi,
        "headline": enriched.headline,
        "content": node.content,
        "nodeType": node.node_type,
        "fileAnchor": enriched.file_anchor,
        "symbolAnchor": enriched.symbol_anchor,
        "commitAnchor": enriched.commit_anchor,
        "projectAnchor": enriched.project_anchor,
        "retention": node.retention_strength,
        "storageStrength": node.storage_strength,
        "isSuppressed": enriched.is_suppressed,
        "relation": relation,
    })
}

fn resolve_why_anchor_node(
    storage: &vestige_core::Storage,
    loaded_nodes: &[KnowledgeNode],
    strata_anchors: &std::collections::HashMap<String, (Option<String>, Option<String>)>,
    memory_id: Option<&str>,
    file: Option<&str>,
) -> Option<KnowledgeNode> {
    if let Some(mid) = memory_id {
        if let Ok(Some(node)) = storage.get_node(mid) {
            return Some(node);
        }
        let resolution = storage.resolve_handle(mid);
        if let Some(first_id) = resolution.ids.first()
            && let Ok(Some(node)) = storage.get_node(first_id)
        {
            return Some(node);
        }
        if let Some((cand_id, _)) = resolution.candidates.first()
            && let Ok(Some(node)) = storage.get_node(cand_id)
        {
            return Some(node);
        }
        if let Some(found) = loaded_nodes.iter().find(|n| n.id.starts_with(mid)) {
            return Some(found.clone());
        }
    }
    if let Some(target_file) = file {
        for n in loaded_nodes {
            let enriched = enrich_node(n, strata_anchors);
            if enriched
                .file_anchor
                .as_deref()
                .is_some_and(|fa| paths_overlap(fa, target_file))
            {
                return Some(n.clone());
            }
        }
    }
    None
}

/// Causal lineage & execution inspector (`GET /api/observatory/why`).
///
/// Explains *why* an agent tool call was stopped or allowed (Case A: `stop_digest` /
/// `rule` / `target`) or *what* upstream causes and downstream blast radius a
/// `Strata` memory or file carries (Case B: `memory_id` / `file`).
/// Always answers `200 OK` with `{ focusKind, inputs, intent, verdict, blastRadius }`.
pub async fn get_observatory_why(
    State(state): State<AppState>,
    Query(params): Query<ObservatoryWhyParams>,
) -> Result<Json<Value>, ApiError> {
    let mem_param = trimmed_opt(params.memory_id.as_deref());
    let digest_param = trimmed_opt(params.stop_digest.as_deref())
        .map(|d| d.strip_prefix("op-receipt-").unwrap_or(d));
    let session_param = trimmed_opt(params.session.as_deref());
    let file_param = trimmed_opt(params.file.as_deref());
    let rule_param = trimmed_opt(params.rule.as_deref());
    let target_param = trimmed_opt(params.target.as_deref());

    let loaded_nodes = state.storage.get_all_nodes(200, 0).unwrap_or_default();
    let strata_anchors = collect_strata_anchors(state.storage.as_ref(), &loaded_nodes);
    let contradictions_all = load_observatory_contradictions(&state).await;

    let is_stop_case = digest_param.is_some()
        || (mem_param.is_none() && (rule_param.is_some() || target_param.is_some()));

    if is_stop_case {
        let digest_owned = digest_param.map(str::to_ascii_lowercase);
        let rule_owned = rule_param.map(str::to_ascii_lowercase);
        let target_owned = target_param.map(ToString::to_string);
        let session_owned = session_param.map(ToString::to_string);

        let matched_receipt = tokio::task::spawn_blocking(move || {
            let body = crate::tools::precedent::execute_wide(
                Some(serde_json::json!({ "decision": "all", "limit": 200 })),
                200,
            )
            .ok()?;
            let items = body.get("items")?.as_array()?;
            if let Some(ref want_digest) = digest_owned
                && let Some(hit) = items.iter().find(|it| {
                    it.get("digest")
                        .and_then(Value::as_str)
                        .map(str::to_ascii_lowercase)
                        .is_some_and(|d| d == *want_digest || d.starts_with(want_digest))
                })
            {
                return Some(hit.clone());
            }
            if (rule_owned.is_some() || target_owned.is_some())
                && let Some(hit) = items.iter().find(|it| {
                    let rule_ok = rule_owned.as_ref().is_none_or(|want_r| {
                        let r1 = it
                            .get("commitment")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_ascii_lowercase();
                        let r2 = it
                            .get("rule")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_ascii_lowercase();
                        r1 == *want_r || r2 == *want_r || r1.contains(want_r) || r2.contains(want_r)
                    });
                    let target_ok = target_owned.as_ref().is_none_or(|want_t| {
                        [
                            it.get("action_preview").and_then(Value::as_str),
                            it.get("target").and_then(Value::as_str),
                            it.get("command").and_then(Value::as_str),
                        ]
                        .into_iter()
                        .flatten()
                        .any(|s| s.contains(want_t.as_str()))
                    });
                    let sess_ok = session_owned.as_ref().is_none_or(|want_s| {
                        it.get("session").and_then(Value::as_str) == Some(want_s.as_str())
                    });
                    rule_ok && target_ok && sess_ok
                })
            {
                return Some(hit.clone());
            }
            None
        })
        .await
        .ok()
        .flatten();

        let decision = matched_receipt
            .as_ref()
            .and_then(|r| r.get("decision"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| if rule_param.is_some() { "STOP" } else { "PASS" })
            .to_string();

        let rule_code = matched_receipt
            .as_ref()
            .and_then(|r| {
                r.get("commitment")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                    .or_else(|| {
                        r.get("rule")
                            .and_then(Value::as_str)
                            .filter(|s| !s.trim().is_empty())
                    })
            })
            .or(rule_param)
            .map(ToString::to_string);

        let compiled_rule = rule_code.as_deref().and_then(|code| {
            let snap = vestige_rules::load_snapshot(state.storage.data_dir());
            snap.rules
                .into_iter()
                .find(|r| r.rule_id.eq_ignore_ascii_case(code))
        });

        let detail = matched_receipt
            .as_ref()
            .and_then(|r| r.get("detail"))
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .map(ToString::to_string)
            .or_else(|| compiled_rule.as_ref().map(|r| r.summary.clone()))
            .or_else(|| {
                rule_code
                    .as_ref()
                    .map(|code| format!("Evaluated deterministic enforcement rule {code}"))
            })
            .unwrap_or_default();

        let action_preview = matched_receipt
            .as_ref()
            .and_then(|r| {
                r.get("action_preview")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .or_else(|| {
                        r.get("command")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                    })
                    .or_else(|| {
                        r.get("target")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                    })
            })
            .or(target_param)
            .or(file_param)
            .unwrap_or("")
            .to_string();

        let runtime_val = matched_receipt
            .as_ref()
            .and_then(|r| {
                r.get("runtime")
                    .or_else(|| r.get("source"))
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
            })
            .map_or(Value::Null, |s| Value::String(s.to_string()));

        let effective_session = matched_receipt
            .as_ref()
            .and_then(|r| r.get("session"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .or(session_param)
            .map(ToString::to_string);

        let tool_val = matched_receipt
            .as_ref()
            .and_then(|r| r.get("tool"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map_or(Value::Null, |s| Value::String(s.to_string()));

        let cwd_str = matched_receipt
            .as_ref()
            .and_then(|r| r.get("cwd"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);

        let timestamp_str = matched_receipt
            .as_ref()
            .and_then(|r| r.get("ts_utc"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map_or_else(|| Utc::now().to_rfc3339(), ToString::to_string);

        let latency_us = matched_receipt
            .as_ref()
            .and_then(|r| r.get("latency_us"))
            .and_then(Value::as_u64)
            .unwrap_or(0);

        let owasp_asi = matched_receipt
            .as_ref()
            .and_then(|r| r.get("owasp_asi"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map_or(Value::Null, |s| Value::String(s.to_string()));

        let digest_val = matched_receipt
            .as_ref()
            .and_then(|r| r.get("digest"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .or(digest_param)
            .map_or(Value::Null, |s| Value::String(s.to_string()));

        let mut affected_files = extract_file_paths_from_text(&action_preview);
        if let Some(explicit_target) = matched_receipt
            .as_ref()
            .and_then(|r| r.get("target"))
            .and_then(Value::as_str)
            .or(target_param)
        {
            for p in extract_file_paths_from_text(explicit_target) {
                if !affected_files.contains(&p) {
                    affected_files.push(p);
                }
            }
        }
        if let Some(f) = file_param {
            let clean_f = f.replace('\\', "/");
            if !affected_files.contains(&clean_f) {
                affected_files.push(clean_f);
            }
        }

        let primary_file_anchor = affected_files.first().cloned().or_else(|| {
            cwd_str
                .as_deref()
                .and_then(normalize_file_candidate)
        });

        let mut inputs: Vec<Value> = Vec::new();
        if let Some(ref code) = rule_code {
            let (uid_lo, uid_hi) = split_uid64(code);
            let rule_headline = if detail.is_empty() {
                code.clone()
            } else {
                clean_headline(&detail)
            };
            inputs.push(serde_json::json!({
                "kind": "rule",
                "id": code,
                "uidLo": uid_lo,
                "uidHi": uid_hi,
                "headline": rule_headline,
                "content": detail,
                "nodeType": "rule",
                "fileAnchor": primary_file_anchor,
                "retention": 1.0,
                "storageStrength": 5.0,
                "isSuppressed": false,
                "relation": "firing_rule",
            }));
        }

        let active_sessions = read_active_reflex_sessions(state.storage.data_dir());
        let mut session_injected_ids: HashSet<String> = HashSet::new();
        if let Some(ref sid) = effective_session {
            for s in &active_sessions {
                if s.get("sessionId").and_then(Value::as_str) == Some(sid.as_str())
                    && let Some(arr) = s.get("injectedMemoryIds").and_then(Value::as_array)
                {
                    for id_val in arr {
                        if let Some(id_str) = id_val.as_str() {
                            session_injected_ids.insert(id_str.to_string());
                        }
                    }
                }
            }
        }
        if let Some(ref rule) = compiled_rule {
            session_injected_ids.insert(rule.source_memory_id.clone());
        }

        let action_tokens = tokenize_for_context_match(&action_preview);
        let mut candidate_memories: Vec<(u8, Value, String)> = Vec::new();
        for n in &loaded_nodes {
            let enriched = enrich_node(n, &strata_anchors);
            if session_injected_ids.contains(&n.id) {
                candidate_memories.push((
                    0,
                    format_why_memory_entry(n, &enriched, "hydrated_in_session"),
                    n.id.clone(),
                ));
                continue;
            }
            let shares_file = enriched.file_anchor.as_deref().is_some_and(|fa| {
                affected_files.iter().any(|af| paths_overlap(fa, af))
                    || fa
                        .rsplit('/')
                        .next()
                        .is_some_and(|base| action_tokens.contains(&base.to_ascii_lowercase()))
            });
            if shares_file {
                candidate_memories.push((
                    1,
                    format_why_memory_entry(n, &enriched, "file_context"),
                    n.id.clone(),
                ));
                continue;
            }
            if matches!(n.node_type.as_str(), "rule" | "decision") && !action_tokens.is_empty() {
                let mem_tokens = tokenize_for_context_match(&n.content);
                if mem_tokens.intersection(&action_tokens).next().is_some() {
                    candidate_memories.push((
                        2,
                        format_why_memory_entry(n, &enriched, "file_context"),
                        n.id.clone(),
                    ));
                }
            }
        }
        candidate_memories.sort_by_key(|(prio, _, _)| *prio);
        let mut involved_ids: HashSet<String> = HashSet::new();
        for (_, val, id) in candidate_memories.into_iter().take(6) {
            involved_ids.insert(id);
            inputs.push(val);
        }

        let mut dependent_memories: Vec<Value> = Vec::new();
        if !affected_files.is_empty() {
            for n in &loaded_nodes {
                let enriched = enrich_node(n, &strata_anchors);
                if enriched
                    .file_anchor
                    .as_deref()
                    .is_some_and(|fa| affected_files.iter().any(|af| paths_overlap(fa, af)))
                {
                    involved_ids.insert(n.id.clone());
                    dependent_memories.push(format_why_memory_entry(
                        n,
                        &enriched,
                        "anchored_to_file",
                    ));
                }
            }
        }

        let matching_contradictions: Vec<Value> = contradictions_all
            .into_iter()
            .filter(|c| {
                let a = c.get("memory_a_id").and_then(Value::as_str).unwrap_or("");
                let b = c.get("memory_b_id").and_then(Value::as_str).unwrap_or("");
                involved_ids.contains(a) || involved_ids.contains(b)
            })
            .collect();

        return Ok(Json(serde_json::json!({
            "focusKind": "stop",
            "inputs": inputs,
            "intent": {
                "runtime": runtime_val,
                "session": effective_session,
                "tool": tool_val,
                "action": action_preview,
                "cwd": cwd_str,
                "timestamp": timestamp_str,
            },
            "verdict": {
                "decision": decision,
                "latencyUs": latency_us,
                "processSpawned": decision != "STOP",
                "ruleId": rule_code,
                "owaspAsi": owasp_asi,
                "detail": detail,
                "digest": digest_val,
            },
            "blastRadius": {
                "affectedFiles": affected_files,
                "dependentMemories": dependent_memories,
                "contradictions": matching_contradictions,
                "traceEvents": [],
            },
        })));
    }

    // Case B: `memory_id` or `file` provided (Strata memory slab or file filter).
    let focus_kind = if mem_param.is_some() {
        "memory"
    } else if file_param.is_some() {
        "file"
    } else {
        "memory"
    };

    let Some(anchor) = resolve_why_anchor_node(
        state.storage.as_ref(),
        &loaded_nodes,
        &strata_anchors,
        mem_param,
        file_param,
    ) else {
        let fallback_files: Vec<String> = file_param
            .map_or_default(|f| vec![f.replace('\\', "/")]);
        return Ok(Json(serde_json::json!({
            "focusKind": focus_kind,
            "inputs": [],
            "intent": {
                "source": Value::Null,
                "createdAt": Value::Null,
                "nodeType": Value::Null,
                "headline": file_param.or(mem_param).unwrap_or_default(),
            },
            "verdict": {
                "decision": "UNANCHORED",
                "processSpawned": false,
                "detail": "No matching Strata memory found for requested handle",
            },
            "blastRadius": {
                "affectedFiles": fallback_files,
                "dependentMemories": [],
                "contradictions": [],
                "traceEvents": [],
            },
        })));
    };

    let mut all_anchors = strata_anchors;
    if !all_anchors.contains_key(&anchor.id) {
        for (k, v) in collect_strata_anchors(state.storage.as_ref(), std::slice::from_ref(&anchor))
        {
            all_anchors.insert(k, v);
        }
    }
    let anchor_enriched = enrich_node(&anchor, &all_anchors);
    let all_edges = state.storage.get_all_connections().unwrap_or_default();

    // 1. Walk real causal connections 2 hops upstream (`target_id == current` -> `source_id`).
    let mut upstream_ids: Vec<String> = Vec::new();
    let mut visited_up: HashSet<String> = HashSet::from([anchor.id.clone()]);
    let mut up_queue = std::collections::VecDeque::from([(anchor.id.clone(), 0u8)]);
    while let Some((curr, depth)) = up_queue.pop_front() {
        if depth >= 2 {
            continue;
        }
        for edge in &all_edges {
            if edge.target_id == curr
                && edge.source_id != curr
                && visited_up.insert(edge.source_id.clone())
            {
                upstream_ids.push(edge.source_id.clone());
                up_queue.push_back((edge.source_id.clone(), depth + 1));
            }
        }
    }

    let mut inputs: Vec<Value> = Vec::new();
    for uid in &upstream_ids {
        if let Ok(Some(up_node)) = state.storage.get_node(uid) {
            if !all_anchors.contains_key(&up_node.id) {
                for (k, v) in
                    collect_strata_anchors(state.storage.as_ref(), std::slice::from_ref(&up_node))
                {
                    all_anchors.insert(k, v);
                }
            }
            let up_enriched = enrich_node(&up_node, &all_anchors);
            inputs.push(format_why_memory_entry(
                &up_node,
                &up_enriched,
                "upstream_cause",
            ));
        }
    }

    // 2. Downstream blast radius via `storage.blast_radius` (depth <= 4) + 3-hop forward edge walk.
    let mut downstream_ids: Vec<(String, String)> = Vec::new();
    let mut seen_down: HashSet<String> = HashSet::from([anchor.id.clone()]);
    if let Ok(report) = state.storage.blast_radius(&anchor.id, false) {
        for item in report.affected {
            if item.id != anchor.id && item.depth <= 4 && seen_down.insert(item.id.clone()) {
                downstream_ids.push((item.id, item.via));
            }
        }
    }
    let mut down_queue = std::collections::VecDeque::from([(anchor.id.clone(), 0u8)]);
    let mut bfs_visited: HashSet<String> = HashSet::from([anchor.id.clone()]);
    while let Some((curr, depth)) = down_queue.pop_front() {
        if depth >= 3 {
            continue;
        }
        for edge in &all_edges {
            if edge.source_id == curr
                && edge.target_id != curr
                && bfs_visited.insert(edge.target_id.clone())
            {
                if seen_down.insert(edge.target_id.clone()) {
                    downstream_ids.push((edge.target_id.clone(), edge.link_type.clone()));
                }
                down_queue.push_back((edge.target_id.clone(), depth + 1));
            }
        }
    }

    if let Some(target_file) = file_param {
        for n in &loaded_nodes {
            if n.id == anchor.id || upstream_ids.contains(&n.id) {
                continue;
            }
            let en = enrich_node(n, &all_anchors);
            if en
                .file_anchor
                .as_deref()
                .is_some_and(|fa| paths_overlap(fa, target_file))
                && seen_down.insert(n.id.clone())
            {
                downstream_ids.push((n.id.clone(), "same_file".to_string()));
            }
        }
    }

    let mut affected_files: Vec<String> = Vec::new();
    let mut push_file = |f: Option<&str>| {
        if let Some(path) = f.map(str::trim).filter(|p| !p.is_empty()) {
            let norm = path.replace('\\', "/");
            if !affected_files.contains(&norm) {
                affected_files.push(norm);
            }
        }
    };
    push_file(file_param);
    push_file(anchor_enriched.file_anchor.as_deref());

    let mut dependent_memories: Vec<Value> = Vec::new();
    for (did, via_rel) in &downstream_ids {
        if let Ok(Some(down_node)) = state.storage.get_node(did) {
            if !all_anchors.contains_key(&down_node.id) {
                for (k, v) in collect_strata_anchors(
                    state.storage.as_ref(),
                    std::slice::from_ref(&down_node),
                ) {
                    all_anchors.insert(k, v);
                }
            }
            let down_enriched = enrich_node(&down_node, &all_anchors);
            push_file(down_enriched.file_anchor.as_deref());
            dependent_memories.push(format_why_memory_entry(
                &down_node,
                &down_enriched,
                via_rel,
            ));
        }
    }

    let mut involved_ids: HashSet<&str> = HashSet::from([anchor.id.as_str()]);
    for id in &upstream_ids {
        involved_ids.insert(id.as_str());
    }
    for (id, _) in &downstream_ids {
        involved_ids.insert(id.as_str());
    }
    let matching_contradictions: Vec<Value> = contradictions_all
        .into_iter()
        .filter(|c| {
            let a = c.get("memory_a_id").and_then(Value::as_str).unwrap_or("");
            let b = c.get("memory_b_id").and_then(Value::as_str).unwrap_or("");
            involved_ids.contains(a) || involved_ids.contains(b)
        })
        .collect();

    let trace_events: Vec<Value> = state
        .storage
        .get_trace(&anchor.id)
        .unwrap_or_default()
        .into_iter()
        .filter_map(|ev| serde_json::to_value(ev).ok())
        .collect();

    let verdict_decision = if anchor_enriched.is_suppressed {
        "SUPPRESSED"
    } else {
        "COMMITTED"
    };

    Ok(Json(serde_json::json!({
        "focusKind": focus_kind,
        "inputs": inputs,
        "intent": {
            "id": anchor.id,
            "source": anchor.source,
            "createdAt": anchor.created_at.to_rfc3339(),
            "nodeType": anchor.node_type,
            "headline": anchor_enriched.headline,
            "fileAnchor": anchor_enriched.file_anchor,
        },
        "verdict": {
            "decision": verdict_decision,
            "processSpawned": false,
            "detail": "Persisted in Strata append-only causal log",
            "latencyUs": 0,
            "ruleId": Value::Null,
            "owaspAsi": Value::Null,
            "digest": Value::Null,
        },
        "blastRadius": {
            "affectedFiles": affected_files,
            "dependentMemories": dependent_memories,
            "contradictions": matching_contradictions,
            "traceEvents": trace_events,
        },
    })))
}

/// Cryptographically verify every frame, segment chain, and signed sealed-segment
/// trailer of the active Strata log and return head digests + proof header.
pub async fn verify_strata_log(State(state): State<AppState>) -> Result<Json<Value>, ApiError> {
    let storage = std::sync::Arc::clone(&state.storage);
    let payload = tokio::task::spawn_blocking(move || {
        let check = crate::strata_memory::verify_log(storage.as_ref());
        let proof_header = crate::resources::proof_header::line(storage.as_ref());
        let head_meta = crate::strata_memory::read_store(storage.as_ref(), |store| {
            let head = store.log().head();
            (
                head.last_acked_seq,
                crate::capsule::hex(&head.last_frame_hash),
                crate::capsule::hex(&head.prev_segment_hash),
                crate::capsule::hex(&store.mesh_digest()),
            )
        });
        let (head_seq, head_frame_hash, prev_segment_hash, mesh_digest) =
            head_meta.unwrap_or_else(|| {
                let zeros = "0".repeat(64);
                (0, zeros.clone(), zeros.clone(), zeros)
            });
        match check {
            Ok(report) => serde_json::json!({
                "verified": true,
                "error": Value::Null,
                "segments": report.segments,
                "sealedSegments": report.sealed_segments,
                "frames": report.frames,
                "headSeq": head_seq,
                "headFrameHash": head_frame_hash,
                "prevSegmentHash": prev_segment_hash,
                "meshDigest": mesh_digest,
                "proofHeader": proof_header,
            }),
            Err(err) => serde_json::json!({
                "verified": false,
                "error": err,
                "segments": 0,
                "sealedSegments": 0,
                "frames": 0,
                "headSeq": head_seq,
                "headFrameHash": head_frame_hash,
                "prevSegmentHash": prev_segment_hash,
                "meshDigest": mesh_digest,
                "proofHeader": proof_header,
            }),
        }
    })
    .await
    .map_err(|err| ApiError::internal(&err))?;

    Ok(Json(payload))
}

#[cfg(test)]
mod cinema_frame_tests {
    use super::cinema_proof_frame;
    use serde_json::json;

    #[test]
    fn stop_frame_names_the_rule_the_handle_and_that_the_tool_did_not_run() {
        let digest = "a7892fe4b29ca21b".repeat(4);
        let frame = cinema_proof_frame(&json!({
            "decision": "STOP",
            "commitment": "OP-004",
            "digest": digest,
            "chain_break": true,
        }));
        assert_eq!(frame["stop"], true);
        assert_eq!(frame["rule"], "OP-004");
        assert_eq!(frame["proof_handle"], "op-receipt-a7892fe4b29ca21b");
        assert_eq!(frame["receipt_digest"], digest);
        assert_eq!(frame["tool_process_created"], false);
        assert_eq!(frame["chain_break"], true);
        assert_eq!(frame["export_span"], false);
        assert_eq!(frame["local"], true);
        assert!(frame.get("confidence").is_none());
    }

    #[test]
    fn an_allow_is_not_drawn_as_a_stop() {
        let frame = cinema_proof_frame(&json!({"decision": "ALLOW", "digest": "ab".repeat(32)}));
        assert_eq!(frame["stop"], false);
        assert_eq!(frame["kind"], "not-stop");
        assert!(frame.get("proof_handle").is_none());
        assert_eq!(frame["export_span"], false);
    }
}
