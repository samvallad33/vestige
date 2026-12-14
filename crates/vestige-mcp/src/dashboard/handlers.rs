//! Dashboard API endpoint handlers.

use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path as FsPath, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use axum::extract::{Path, Query, State};
use axum::http::{HeaderName, StatusCode, header};
use axum::response::{IntoResponse, Json, Redirect, Response};
use chrono::{DateTime, Duration, Utc};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use vestige_core::advanced::cross_project::{
    CrossProjectLearner, MemoryForLearning, PatternCategory,
};
use vestige_core::neuroscience::active_forgetting::{ActiveForgettingSystem, DEFAULT_LABILE_HOURS};
use vestige_core::storage::{HANDLE_REQUIRED_DETAIL, HandleKind};
use vestige_core::{
    AgentRunSummary, ConnectionRecord, DiscoveredConnectionType, DreamHistoryRecord, DreamMemory,
    ImportanceContext, ImportanceSignals, KnowledgeNode, MemoryPrAction, MemoryPrStatus,
    PendingMemoryMutationEffect, ReviewMode, Storage, StorageError,
};

use super::events::VestigeEvent;
use super::state::AppState;
use crate::tools::cross_reference::{appears_contradictory, compute_trust};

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

const WITHHELD_CODES: [&str; 4] = [
    "similarity_disabled",
    "unavailable_in_4_0",
    "pending_strata",
    "embeddings_unavailable",
];
const NOT_IMPLEMENTED_SUFFIX: &str = " is not implemented by this backend";
const TENSION_EDGES: [&str; 4] = ["corrects", "supersedes", "contradicts", "closed_by"];

fn find_withheld_code(message: &str) -> Option<(&'static str, &str)> {
    for code in WITHHELD_CODES {
        if let Some(at) = message.find(code) {
            return Some((code, message.get(at..).unwrap_or(message)));
        }
    }
    None
}

impl ApiError {
    pub fn status(&self) -> StatusCode {
        self.status
    }

    #[allow(
        clippy::needless_pass_by_value,
        reason = "callers pass owned String into serde_json::json!"
    )]
    fn reason(status: StatusCode, code: &str, error: String) -> Self {
        Self {
            status,
            body: Some(json!({ "error": error, "code": code })),
        }
    }

    fn withheld(message: &str) -> Option<Self> {
        if let Some((code, tail)) = find_withheld_code(message) {
            return Some(Self::reason(
                StatusCode::NOT_IMPLEMENTED,
                code,
                tail.to_string(),
            ));
        }
        let method = message.strip_suffix(NOT_IMPLEMENTED_SUFFIX)?;
        let method = method.rsplit(": ").next().unwrap_or(method);
        let what = match method {
            "get_dream_history" => {
                "past dream cycles are not recorded on a Strata log".to_string()
            }
            "get_recent_connections" => "link history is not recorded on a Strata log".to_string(),
            "get_state_transitions" => {
                "per-memory state transitions are not recorded on a Strata log".to_string()
            }
            "reverse_suppression" => {
                "a Strata suppression cannot be undone (the memory's bytes stay on the log, hidden from every read)".to_string()
            }
            _ => format!("{method} is not available on a Strata log"),
        };
        Some(Self::reason(
            StatusCode::NOT_IMPLEMENTED,
            "unavailable_in_4_0",
            format!("unavailable_in_4_0: {what} in Vestige 4.0"),
        ))
    }

    fn internal(detail: &dyn std::fmt::Display) -> Self {
        tracing::warn!(error = %detail, "dashboard request failed");
        Self::reason(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal",
            "internal: the request failed; the Vestige log has the detail".to_string(),
        )
    }
}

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
        StorageError::Refused(msg) => {
            ApiError::withheld(msg).unwrap_or_else(|| ApiError::internal(&err))
        }
        StorageError::Init(msg) => {
            if let Some(withheld) = ApiError::withheld(msg) {
                withheld
            } else if msg.starts_with("gate_denied") || msg.starts_with("gate_held") {
                let code = if msg.starts_with("gate_denied") {
                    "gate_denied"
                } else {
                    "gate_held"
                };
                ApiError::reason(StatusCode::CONFLICT, code, msg.clone())
            } else {
                ApiError::internal(&err)
            }
        }
        _ => ApiError::internal(&err),
    }
}

fn tool_error(message: String) -> ApiError {
    ApiError::withheld(&message).unwrap_or_else(|| {
        ApiError::reason(StatusCode::INTERNAL_SERVER_ERROR, "tool_error", message)
    })
}

fn is_strata(state: &AppState) -> bool {
    crate::strata_memory::is_strata_backend(state.storage.as_ref())
}

fn to_usize<T: TryInto<usize>>(n: T) -> usize {
    n.try_into().unwrap_or(0)
}

fn elapsed_ms(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX)
}

fn take_chars(s: &str, max: usize) -> String {
    s.chars().take(max).collect()
}

fn opt_rfc3339(dt: Option<&DateTime<Utc>>) -> Option<String> {
    dt.map(DateTime::to_rfc3339)
}

fn get_node_or_404(state: &AppState, id: &str) -> Result<KnowledgeNode, ApiError> {
    state
        .storage
        .get_node(id)
        .map_err(storage_error)?
        .ok_or_else(|| StatusCode::NOT_FOUND.into())
}

fn all_memories(storage: &Arc<Storage>) -> Result<Vec<KnowledgeNode>, ApiError> {
    storage.get_all_nodes(i32::MAX, 0).map_err(storage_error)
}

fn edge_json(e: &ConnectionRecord) -> Value {
    json!({
        "source": e.source_id,
        "target": e.target_id,
        "weight": e.strength,
        "type": e.link_type,
    })
}

fn run_summary_json(s: &AgentRunSummary, include_run_id: bool) -> Value {
    let mut obj = json!({
        "firstTool": s.first_tool,
        "eventCount": s.event_count,
        "retrievedCount": s.retrieved_count,
        "suppressedCount": s.suppressed_count,
        "writeCount": s.write_count,
        "vetoCount": s.veto_count,
        "startedAt": s.started_at,
        "lastAt": s.last_at,
    });
    if include_run_id && let Some(map) = obj.as_object_mut() {
        map.insert("runId".to_string(), json!(s.run_id));
    }
    obj
}

pub async fn serve_dashboard() -> Redirect {
    Redirect::permanent("/dashboard")
}

pub async fn serve_graph() -> Redirect {
    Redirect::permanent("/dashboard/graph")
}

#[derive(Debug, Deserialize)]
pub struct MemoryListParams {
    pub q: Option<String>,
    pub handle: Option<String>,
    pub node_type: Option<String>,
    pub tag: Option<String>,
    pub min_retention: Option<f64>,
    pub sort: Option<String>,
    pub limit: Option<i32>,
    pub offset: Option<i32>,
}

fn memory_list_row(n: &KnowledgeNode) -> Value {
    json!({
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

fn node_matches_filters(n: &KnowledgeNode, params: &MemoryListParams) -> bool {
    params
        .min_retention
        .is_none_or(|min| n.retention_strength >= min)
        && params
            .node_type
            .as_ref()
            .is_none_or(|nt| &n.node_type == nt)
        && params
            .tag
            .as_ref()
            .is_none_or(|tag| n.tags.iter().any(|t| t == tag))
}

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
        let formatted: Vec<Value> = state
            .storage
            .hybrid_search(query, limit, 0.3, 0.7)
            .map_err(storage_error)?
            .into_iter()
            .filter(|r| node_matches_filters(&r.node, &params))
            .map(|r| {
                let mut row = memory_list_row(&r.node);
                if let Some(obj) = row.as_object_mut() {
                    obj.insert("combinedScore".to_string(), json!(r.combined_score));
                }
                row
            })
            .collect();
        return Ok(Json(json!({
            "total": formatted.len(),
            "returned": formatted.len(),
            "memories": formatted,
        })));
    }

    let filtered =
        params.node_type.is_some() || params.tag.is_some() || params.min_retention.is_some();
    let (nodes, total) = if filtered {
        let mut nodes = all_memories(&state.storage)?;
        nodes.retain(|n| node_matches_filters(n, &params));
        let total = i64::try_from(nodes.len()).unwrap_or(i64::MAX);
        let page: Vec<_> = nodes
            .into_iter()
            .skip(to_usize(offset))
            .take(to_usize(limit))
            .collect();
        (page, total)
    } else {
        let page = state
            .storage
            .get_all_nodes(limit, offset)
            .map_err(storage_error)?;
        let total = state
            .storage
            .get_stats()
            .map_err(storage_error)?
            .total_nodes;
        (page, total)
    };

    let formatted: Vec<Value> = nodes.iter().map(memory_list_row).collect();
    Ok(Json(json!({
        "total": total,
        "returned": formatted.len(),
        "memories": formatted,
    })))
}

fn resolve_memory_handle(
    state: &AppState,
    handle: &str,
    limit: i32,
    offset: i32,
) -> Result<Value, ApiError> {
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
        resolution.ids
    } else {
        Vec::new()
    };

    let mut memories = Vec::new();
    for id in ids.iter().skip(to_usize(offset)).take(to_usize(limit)) {
        if let Some(node) = state.storage.get_node(id).map_err(storage_error)? {
            memories.push(memory_list_row(&node));
        }
    }
    let kind = if ids.is_empty() {
        HandleKind::Unknown
    } else {
        resolution.kind
    };
    let handle_required = ids.is_empty().then(|| {
        resolution
            .handle_required
            .unwrap_or_else(|| HANDLE_REQUIRED_DETAIL.to_string())
    });

    Ok(json!({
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

pub async fn get_memory(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let node = get_node_or_404(&state, &id)?;
    Ok(Json(json!({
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
        "nextReviewAt": opt_rfc3339(node.next_review.as_ref()),
        "reviewCount": node.reps,
        "validFrom": opt_rfc3339(node.valid_from.as_ref()),
        "validUntil": opt_rfc3339(node.valid_until.as_ref()),
    })))
}

pub async fn delete_memory(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    if is_strata(&state) {
        return Err(ApiError::reason(
            StatusCode::CONFLICT,
            "unavailable_in_4_0",
            "unavailable_in_4_0: Strata is append-only; use POST /api/memories/{id}/suppress instead".to_string(),
        ));
    }
    if state.storage.delete_node(&id).map_err(storage_error)? {
        state.emit(VestigeEvent::MemoryDeleted {
            id: id.clone(),
            timestamp: Utc::now(),
        });
        Ok(Json(json!({ "deleted": true, "id": id })))
    } else {
        Err(StatusCode::NOT_FOUND.into())
    }
}

pub async fn promote_memory(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let node = state.storage.promote_memory(&id).map_err(storage_error)?;
    state.emit(VestigeEvent::MemoryPromoted {
        id: node.id.clone(),
        new_retention: node.retention_strength,
        timestamp: Utc::now(),
    });
    Ok(Json(json!({
        "promoted": true,
        "id": node.id,
        "retentionStrength": node.retention_strength,
    })))
}

pub async fn demote_memory(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let node = state.storage.demote_memory(&id).map_err(storage_error)?;
    state.emit(VestigeEvent::MemoryDemoted {
        id: node.id.clone(),
        new_retention: node.retention_strength,
        timestamp: Utc::now(),
    });
    Ok(Json(json!({
        "demoted": true,
        "id": node.id,
        "retentionStrength": node.retention_strength,
    })))
}

pub async fn suppress_memory(
    State(state): State<AppState>,
    Path(id): Path<String>,
    body: Option<Json<Value>>,
) -> Result<Json<Value>, ApiError> {
    let reason = body
        .as_ref()
        .and_then(|Json(v)| v.get("reason"))
        .and_then(Value::as_str)
        .map(String::from);
    let sys = ActiveForgettingSystem::new();
    let before_count = state
        .storage
        .get_node(&id)
        .map_err(storage_error)?
        .map_or(0, |n| n.suppression_count);
    let node = state.storage.suppress_memory(&id).map_err(storage_error)?;
    let estimated_cascade = state
        .storage
        .get_connections_for_memory(&id)
        .map_or(0, |edges| edges.len().min(100));

    let reversible = !is_strata(&state);
    let reversible_until = node
        .suppressed_at
        .map_or_else(Utc::now, |t| sys.reversible_until(t));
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
        timestamp: Utc::now(),
    });

    Ok(Json(json!({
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

pub async fn unsuppress_memory(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let sys = ActiveForgettingSystem::new();
    let node = state
        .storage
        .reverse_suppression(&id, sys.labile_hours)
        .map_err(storage_error)?;
    state.emit(VestigeEvent::MemoryUnsuppressed {
        id: node.id.clone(),
        remaining_count: node.suppression_count,
        timestamp: Utc::now(),
    });
    Ok(Json(json!({
        "unsuppressed": true,
        "id": node.id,
        "suppressionCount": node.suppression_count,
        "stillSuppressed": node.suppression_count > 0,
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

pub async fn get_sanhedrin_latest() -> Result<Json<Value>, ApiError> {
    let state_dir = sanhedrin_state_dir();
    let latest_path = state_dir.join("latest.json");
    let Ok(meta) = fs::symlink_metadata(&latest_path) else {
        return Ok(Json(json!({ "receipt": null, "stateDir": state_dir })));
    };
    if meta.file_type().is_symlink() {
        return Err(StatusCode::FORBIDDEN.into());
    }
    let raw = fs::read_to_string(&latest_path).map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    let receipt: Value =
        serde_json::from_str(&raw).map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    let schema = receipt.get("schema").and_then(Value::as_str).unwrap_or("");
    let schema_warning = if schema.is_empty() || schema == "vestige.sanhedrin.receipt.v1" {
        None
    } else {
        Some(format!(
            "Unsupported Sanhedrin receipt schema '{schema}'; dashboard expects vestige.sanhedrin.receipt.v1"
        ))
    };

    Ok(Json(json!({
        "receipt": receipt,
        "stateDir": state_dir,
        "receiptPath": latest_path,
        "htmlPath": state_dir.join("latest.html"),
        "schemaWarning": schema_warning,
    })))
}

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
    let mut by_verdict = Map::new();
    for verdict in ["PASS", "NOTE", "CAUTION", "VETO", "APPEALED"] {
        by_verdict.insert(verdict.to_string(), Value::from(0));
    }
    let mut by_class: BTreeMap<String, i64> = BTreeMap::new();
    let mut daily: BTreeMap<String, Map<String, Value>> = BTreeMap::new();
    let mut total_runs = 0i64;
    let mut last_run_at: Option<DateTime<Utc>> = None;

    for path in bounded_receipt_entries(&state_dir.join("receipts"), cutoff) {
        let Ok(raw) = fs::read_to_string(&path) else {
            continue;
        };
        let Ok(receipt) = serde_json::from_str::<Value>(&raw) else {
            continue;
        };
        let Some(created_at) = parse_sanhedrin_timestamp(receipt.get("createdAt")) else {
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
        let bucket = daily.entry(day.clone()).or_insert_with(|| {
            let mut map = Map::new();
            map.insert("date".to_string(), Value::String(day));
            for key in [
                "total", "pass", "note", "caution", "veto", "appealed", "failOpen",
            ] {
                map.insert(key.to_string(), Value::from(0));
            }
            map
        });
        increment_json_counter(bucket, "total");
        let bucket_key = match verdict.as_str() {
            "PASS" => "pass",
            "CAUTION" => "caution",
            "VETO" => "veto",
            "APPEALED" => "appealed",
            _ => "note",
        };
        increment_json_counter(bucket, bucket_key);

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

    json!({
        "days": days,
        "stateDir": state_dir,
        "totalRuns": total_runs,
        "byVerdict": by_verdict,
        "byClass": by_class,
        "appeals": count_jsonl_since(&state_dir.join("appeals.jsonl"), cutoff, false),
        "failOpen": count_jsonl_since(&state_dir.join("fail-open.jsonl"), cutoff, true),
        "truncated": total_runs >= 5_000,
        "lastRunAt": opt_rfc3339(last_run_at.as_ref()),
        "daily": daily.into_values().map(Value::Object).collect::<Vec<_>>(),
    })
}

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
    if let Ok(meta) = fs::symlink_metadata(&latest_path)
        && meta.file_type().is_symlink()
    {
        return Err(StatusCode::FORBIDDEN.into());
    }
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
    if req.receipt_id.as_deref().ok_or(StatusCode::BAD_REQUEST)? != receipt_id_ref
        || receipt.get("verdictBar").and_then(Value::as_str) != Some("VETO")
    {
        return Err(StatusCode::CONFLICT.into());
    }
    let claim = mark_sanhedrin_claim(&mut receipt, &reason, &note, req.claim_id.as_deref())?;

    let appeal = json!({
        "timestamp": Utc::now().to_rfc3339(),
        "receiptId": receipt_id.as_deref(),
        "claimId": claim.get("id").and_then(Value::as_str),
        "claimFingerprint": claim.get("fingerprint").and_then(Value::as_str),
        "claim": claim.get("text").and_then(Value::as_str),
        "reason": &reason,
        "note": &note,
        "status": "active",
    });

    if let Some(obj) = receipt.as_object_mut() {
        obj.insert("overall".to_string(), json!("appealed"));
        obj.insert("verdictBar".to_string(), json!("APPEALED"));
        obj.insert(
            "summary".to_string(),
            json!(format!("Appealed as {reason}.")),
        );
    }
    save_sanhedrin_receipt(&state_dir, &receipt)?;
    if let Err(err) = append_sanhedrin_appeal(&state_dir, &appeal) {
        let _ = save_sanhedrin_receipt(&state_dir, &original_receipt);
        return Err(err.into());
    }

    state.emit(VestigeEvent::HookVerdictRecorded {
        hook: "sanhedrin".to_string(),
        verdict: "APPEALED".to_string(),
        phase: "appeal".to_string(),
        reason,
        receipt_id,
        timestamp: Utc::now(),
    });

    Ok(Json(json!({ "appeal": appeal, "receipt": receipt })))
}

fn sanhedrin_state_dir() -> PathBuf {
    std::env::var_os("VESTIGE_SANHEDRIN_STATE_DIR")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".vestige/sanhedrin"))
        })
        .unwrap_or_else(|| PathBuf::from(".vestige/sanhedrin"))
}

fn parse_sanhedrin_timestamp(value: Option<&Value>) -> Option<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(value?.as_str()?)
        .map(|dt| dt.with_timezone(&Utc))
        .ok()
}

fn bounded_receipt_entries(receipts_dir: &FsPath, cutoff: DateTime<Utc>) -> Vec<PathBuf> {
    let Ok(read_dir) = fs::read_dir(receipts_dir) else {
        return Vec::new();
    };
    let mut entries: Vec<(Option<DateTime<Utc>>, PathBuf)> = read_dir
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                return None;
            }
            let meta = fs::symlink_metadata(&path).ok()?;
            if meta.file_type().is_symlink() || !meta.is_file() || meta.len() > 256 * 1024 {
                return None;
            }
            let modified = meta.modified().ok().map(DateTime::<Utc>::from);
            if modified.is_some_and(|mtime| mtime < cutoff) {
                return None;
            }
            Some((modified, path))
        })
        .collect();
    entries.sort_by(|(l, _), (r, _)| r.cmp(l));
    entries.into_iter().take(5_000).map(|(_, p)| p).collect()
}

fn increment_json_counter(map: &mut Map<String, Value>, key: &str) {
    let current = map.get(key).and_then(Value::as_i64).unwrap_or(0);
    map.insert(key.to_string(), Value::from(current + 1));
}

fn count_jsonl_since(path: &FsPath, cutoff: DateTime<Utc>, distinct_run: bool) -> i64 {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return 0;
    };
    if meta.file_type().is_symlink() || !meta.is_file() || meta.len() > 2 * 1024 * 1024 {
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
        let Some(ts) = parse_sanhedrin_timestamp(item.get("timestamp")) else {
            continue;
        };
        if ts < cutoff {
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
        .filter(|c| !c.is_empty())
        .ok_or(StatusCode::BAD_REQUEST)?;
    let selected = claims
        .iter()
        .position(|c| c.get("id").and_then(Value::as_str) == Some(claim_id))
        .ok_or(StatusCode::NOT_FOUND)?;
    if claims
        .get(selected)
        .and_then(|c| c.get("decision"))
        .and_then(Value::as_str)
        != Some("veto")
    {
        return Err(StatusCode::CONFLICT);
    }
    let claim = claims
        .get_mut(selected)
        .and_then(Value::as_object_mut)
        .ok_or(StatusCode::BAD_REQUEST)?;
    claim.insert("decision".to_string(), json!("appealed"));
    claim.insert("evidence_state".to_string(), json!("appealed"));
    claim.insert(
        "appeal".to_string(),
        json!({
            "status": "appealed",
            "lastReason": reason,
            "note": note,
            "actions": ["stale", "wrong", "too_strict"],
        }),
    );
    Ok(Value::Object(claim.clone()))
}

fn save_sanhedrin_receipt(state_dir: &FsPath, receipt: &Value) -> Result<(), StatusCode> {
    let receipts_dir = state_dir.join("receipts");
    fs::create_dir_all(&receipts_dir).map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    let rendered = render_sanhedrin_receipt_html(receipt);
    let pretty = serde_json::to_string_pretty(receipt).map_err(|_| StatusCode::BAD_REQUEST)?;
    if let Some(safe_id) = receipt
        .get("id")
        .and_then(Value::as_str)
        .map(sanitize_receipt_id)
        .transpose()?
    {
        write_atomic(
            &receipts_dir.join(format!("{safe_id}.json")),
            pretty.as_bytes(),
        )?;
        write_atomic(
            &receipts_dir.join(format!("{safe_id}.html")),
            rendered.as_bytes(),
        )?;
    }
    write_atomic(&state_dir.join("latest.json"), pretty.as_bytes())?;
    write_atomic(&state_dir.join("latest.html"), rendered.as_bytes())
}

fn append_sanhedrin_appeal(state_dir: &FsPath, appeal: &Value) -> Result<(), StatusCode> {
    fs::create_dir_all(state_dir.join("receipts"))
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    let mut appeals = OpenOptions::new()
        .create(true)
        .append(true)
        .open(state_dir.join("appeals.jsonl"))
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    writeln!(appeals, "{appeal}").map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)
}

fn sanitize_receipt_id(id: &str) -> Result<&str, StatusCode> {
    if id.is_empty()
        || !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
    {
        Err(StatusCode::BAD_REQUEST)
    } else {
        Ok(id)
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
    let str_or = |v: &Value, k: &str, d: &'static str| {
        escape_html(v.get(k).and_then(Value::as_str).unwrap_or(d))
    };
    let verdict = str_or(receipt, "verdictBar", "PASS");
    let summary = str_or(receipt, "summary", "");
    let mut claims_html = String::new();
    if let Some(claims) = receipt.get("claims").and_then(Value::as_array) {
        for claim in claims {
            let text = str_or(claim, "text", "");
            let decision = str_or(claim, "decision", "");
            let evidence_state = str_or(claim, "evidence_state", "");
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
                    let s = str_or(item, "summary", "Precedent recorded.");
                    let _ = write!(&mut precedents, "<li>{s}</li>");
                }
            }
            let _ = write!(
                &mut claims_html,
                "<section class='claim'><div class='meta'>{decision} / {evidence_state}</div><h2>{text}</h2><p><strong>Fix:</strong> {fix}</p><p><strong>Appeal:</strong> stale | wrong | too_strict</p><ul>{precedents}</ul></section>"
            );
        }
    }
    format!(
        "<!doctype html>\n<html><head><meta charset=\"utf-8\"><title>Vestige Veto Receipt</title>\n<style>\nbody{{margin:0;background:#050509;color:#e7e7f4;font-family:Inter,ui-sans-serif,system-ui;padding:32px}}\n.bar{{display:inline-flex;gap:10px;align-items:center;border:1px solid #6d5dfc66;border-radius:8px;padding:10px 14px;background:#171528}}\n.status{{font-weight:800;color:#fff;letter-spacing:.08em}}\n.claim{{margin-top:18px;border:1px solid #ffffff1a;border-radius:8px;padding:16px;background:#0e0f18}}\n.meta{{font-size:12px;color:#a8a8c8;text-transform:uppercase;letter-spacing:.08em}}\nh1{{font-size:24px;margin:18px 0 4px}} h2{{font-size:16px;line-height:1.4}} p,li{{color:#c7c7dd}}\n</style></head><body>\n<div class=\"bar\"><span>Verdict</span><span class=\"status\">{verdict}</span></div>\n<h1>Veto Receipt</h1><p>{summary}</p>{claims_html}\n</body></html>"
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

pub async fn get_stats(State(state): State<AppState>) -> Result<Json<Value>, ApiError> {
    let stats = state.storage.get_stats().map_err(storage_error)?;
    Ok(Json(json!({
        "totalMemories": stats.total_nodes,
        "dueForReview": stats.nodes_due_for_review,
        "averageRetention": stats.average_retention,
        "averageStorageStrength": stats.average_storage_strength,
        "averageRetrievalStrength": stats.average_retrieval_strength,
        "withEmbeddings": stats.nodes_with_embeddings,
        "withActiveEmbeddings": stats.nodes_with_active_embeddings,
        "mismatchedEmbeddings": stats.nodes_with_mismatched_embeddings,
        "embeddingCoverage": count_pct(stats.nodes_with_active_embeddings, stats.total_nodes),
        "embeddingsCompiledIn": crate::embeddings_compiled_in(),
        "embeddingModel": stats.embedding_model,
        "activeEmbeddingModel": stats.active_embedding_model,
        "oldestMemory": opt_rfc3339(stats.oldest_memory.as_ref()),
        "newestMemory": opt_rfc3339(stats.newest_memory.as_ref()),
    })))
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

pub async fn get_timeline(
    State(state): State<AppState>,
    Query(params): Query<TimelineParams>,
) -> Result<Json<Value>, ApiError> {
    let days = params.days.unwrap_or(7).clamp(1, 365);
    let limit = params.limit.unwrap_or(200).clamp(1, 500);
    let now = Utc::now();
    let mut nodes = state
        .storage
        .query_time_range(
            Some(now - Duration::days(days)),
            Some(now),
            i32::MAX,
            None,
            None,
        )
        .map_err(storage_error)?;
    let window_total = nodes.len();
    nodes.truncate(to_usize(limit));

    let mut by_day: BTreeMap<String, Vec<Value>> = BTreeMap::new();
    for node in &nodes {
        let preview = take_chars(&node.content, 100);
        let content = if preview.len() < node.content.len() {
            format!("{preview}...")
        } else {
            preview
        };
        by_day
            .entry(node.created_at.format("%Y-%m-%d").to_string())
            .or_default()
            .push(json!({
                "id": node.id,
                "content": content,
                "nodeType": node.node_type,
                "retentionStrength": node.retention_strength,
                "createdAt": node.created_at.to_rfc3339(),
                "updatedAt": node.updated_at.to_rfc3339(),
            }));
    }

    let timeline: Vec<Value> = by_day
        .into_iter()
        .rev()
        .map(|(date, memories)| json!({ "date": date, "count": memories.len(), "memories": memories }))
        .collect();

    Ok(Json(json!({
        "days": days,
        "totalMemories": window_total,
        "returned": nodes.len(),
        "truncated": window_total > nodes.len(),
        "limit": limit,
        "timeline": timeline,
    })))
}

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
    let in_window =
        |ts: DateTime<Utc>| start.is_none_or(|s| ts >= s) && end.is_none_or(|e| ts <= e);

    let mut events: Vec<(DateTime<Utc>, Value)> = Vec::new();
    for dream in state
        .storage
        .get_dream_history(fetch_limit)
        .map_err(storage_error)?
    {
        if in_window(dream.dreamed_at) {
            events.push((dream.dreamed_at, dream_changelog_event(&dream)));
        }
    }
    for conn in state
        .storage
        .get_recent_connections(to_usize(fetch_limit))
        .map_err(storage_error)?
    {
        if in_window(conn.created_at) {
            events.push((conn.created_at, connection_changelog_event(&conn)));
        }
    }

    events.sort_by_key(|event| Reverse(event.0));
    events.truncate(to_usize(limit));
    let formatted_events: Vec<Value> = events.into_iter().map(|(_, e)| e).collect();

    Ok(Json(json!({
        "events": formatted_events,
        "totalEvents": formatted_events.len(),
        "filter": {
            "start": opt_rfc3339(start.as_ref()),
            "end": opt_rfc3339(end.as_ref()),
            "limit": limit,
        },
    })))
}

fn parse_changelog_bound(raw: Option<&str>) -> Result<Option<DateTime<Utc>>, StatusCode> {
    match raw {
        Some(v) if !v.trim().is_empty() => DateTime::parse_from_rfc3339(v)
            .map(|dt| Some(dt.with_timezone(&Utc)))
            .map_err(|_| StatusCode::BAD_REQUEST),
        _ => Ok(None),
    }
}

fn dream_changelog_event(dream: &DreamHistoryRecord) -> Value {
    let ts = dream.dreamed_at.to_rfc3339();
    json!({
        "type": "DreamCompleted",
        "timestamp": ts,
        "data": {
            "memories_replayed": dream.memories_replayed,
            "connections_found": dream.connections_found,
            "connections_persisted": dream.connections_found,
            "insights_generated": dream.insights_generated,
            "duration_ms": dream.duration_ms,
            "timestamp": ts,
        },
    })
}

fn connection_changelog_event(conn: &ConnectionRecord) -> Value {
    let ts = conn.created_at.to_rfc3339();
    json!({
        "type": "ConnectionDiscovered",
        "timestamp": ts,
        "data": {
            "source_id": &conn.source_id,
            "target_id": &conn.target_id,
            "connection_type": &conn.link_type,
            "weight": conn.strength,
            "timestamp": ts,
        },
    })
}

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
    Ok(Json(json!({
        "status": status,
        "totalMemories": stats.total_nodes,
        "averageRetention": stats.average_retention,
        "version": env!("CARGO_PKG_VERSION"),
        "embeddingsCompiledIn": crate::embeddings_compiled_in(),
    })))
}

#[derive(Debug, Deserialize)]
pub struct GraphParams {
    pub query: Option<String>,
    pub center_id: Option<String>,
    pub depth: Option<u32>,
    pub max_nodes: Option<usize>,
    pub sort: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GraphSort {
    Recent,
    Connected,
}

impl GraphSort {
    fn parse(raw: Option<&str>) -> Self {
        if raw.is_some_and(|s| s.eq_ignore_ascii_case("connected")) {
            Self::Connected
        } else {
            Self::Recent
        }
    }
}

pub async fn get_graph(
    State(state): State<AppState>,
    Query(params): Query<GraphParams>,
) -> Result<Json<Value>, ApiError> {
    let depth = params.depth.unwrap_or(2).clamp(1, 3);
    let max_nodes = params.max_nodes.unwrap_or(50).clamp(1, 200);
    let sort = GraphSort::parse(params.sort.as_deref());

    let explicit_center = params.center_id.is_some() || params.query.is_some();
    let mut center_id = if let Some(ref id) = params.center_id {
        id.clone()
    } else if let Some(ref query) = params.query {
        state
            .storage
            .search(query, 1)
            .map_err(storage_error)?
            .first()
            .map(|n| n.id.clone())
            .ok_or(StatusCode::NOT_FOUND)?
    } else {
        default_center_id(&state.storage, sort)?
    };

    let (mut nodes, mut edges) = state
        .storage
        .get_memory_subgraph(&center_id, depth, max_nodes)
        .map_err(storage_error)?;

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

    let nodes_json: Vec<Value> = nodes
        .iter()
        .map(|n| {
            let label = if n.content.chars().count() > 80 {
                format!("{}...", take_chars(&n.content, 77))
            } else {
                n.content.clone()
            };
            json!({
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
    let edges_json: Vec<Value> = edges.iter().map(edge_json).collect();

    Ok(Json(json!({
        "nodes": nodes_json,
        "edges": edges_json,
        "center_id": center_id,
        "depth": depth,
        "nodeCount": nodes.len(),
        "edgeCount": edges.len(),
    })))
}

fn newest_node_id(storage: &Arc<Storage>) -> Result<String, ApiError> {
    storage
        .get_all_nodes(1, 0)
        .map_err(storage_error)?
        .first()
        .map(|n| n.id.clone())
        .ok_or_else(|| StatusCode::NOT_FOUND.into())
}

fn default_center_id(storage: &Arc<Storage>, sort: GraphSort) -> Result<String, ApiError> {
    if sort == GraphSort::Connected
        && let Some(id) = storage.get_most_connected_memory().map_err(storage_error)?
    {
        return Ok(id);
    }
    newest_node_id(storage)
}

#[derive(Debug, Deserialize)]
pub struct SearchParams {
    pub q: String,
    pub limit: Option<i32>,
    pub min_retention: Option<f64>,
}

pub async fn search_memories(
    State(state): State<AppState>,
    Query(params): Query<SearchParams>,
) -> Result<Json<Value>, ApiError> {
    let limit = params.limit.unwrap_or(20).clamp(1, 100);
    let start = Instant::now();
    let results = state
        .storage
        .hybrid_search(&params.q, limit, 0.3, 0.7)
        .map_err(storage_error)?;
    let duration_ms = elapsed_ms(start);

    state.emit(VestigeEvent::SearchPerformed {
        query: params.q.clone(),
        result_count: results.len(),
        result_ids: results.iter().map(|r| r.node.id.clone()).collect(),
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
            json!({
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

    Ok(Json(json!({
        "query": params.q,
        "total": formatted.len(),
        "durationMs": duration_ms,
        "results": formatted,
    })))
}

pub async fn trigger_dream(State(state): State<AppState>) -> Result<Json<Value>, ApiError> {
    let cognitive = state
        .cognitive
        .as_ref()
        .ok_or(StatusCode::SERVICE_UNAVAILABLE)?;
    let start = Instant::now();
    let all_nodes = state.storage.get_all_nodes(50, 0).map_err(storage_error)?;
    if all_nodes.len() < 5 {
        return Ok(Json(json!({
            "status": "insufficient_memories",
            "message": format!("Need at least 5 memories. Current: {}", all_nodes.len()),
        })));
    }

    state.emit(VestigeEvent::DreamStarted {
        memory_count: all_nodes.len(),
        timestamp: Utc::now(),
    });

    let dream_memories: Vec<DreamMemory> = all_nodes
        .iter()
        .map(|n| DreamMemory {
            id: n.id.clone(),
            content: n.content.clone(),
            embedding: None,
            tags: n.tags.clone(),
            created_at: n.created_at,
            access_count: n.reps.max(0).cast_unsigned(),
        })
        .collect();

    let dreamer = cognitive.lock().await.dreamer.clone();
    let (dream_result, new_connections, insights, dream_memories) =
        tokio::task::spawn_blocking(move || {
            let (res, conns) = dreamer.dream_with_connections_blocking(&dream_memories);
            let ins = dreamer.synthesize_insights(&dream_memories);
            (res, conns, ins, dream_memories)
        })
        .await
        .map_err(|err| ApiError::internal(&err))?;

    let mut connections_persisted = 0u64;
    let now = Utc::now();
    for conn in &new_connections {
        let link_type = match conn.connection_type {
            DiscoveredConnectionType::Semantic => "semantic",
            DiscoveredConnectionType::SharedConcept => "shared_concepts",
            DiscoveredConnectionType::Temporal => "temporal",
            DiscoveredConnectionType::Complementary => "complementary",
            DiscoveredConnectionType::CausalChain => "causal",
        };
        let record = ConnectionRecord {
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
        state.emit(VestigeEvent::ConnectionDiscovered {
            source_id: conn.from_id.clone(),
            target_id: conn.to_id.clone(),
            connection_type: link_type.to_string(),
            weight: conn.similarity,
            timestamp: now,
        });
    }

    let duration_ms = elapsed_ms(start);
    let completed_at = Utc::now();
    let insights_generated = insights.len();
    let to_i32 = |v: usize| i32::try_from(v).unwrap_or(i32::MAX);

    if let Err(e) = state.storage.save_dream_history(&DreamHistoryRecord {
        dreamed_at: completed_at,
        duration_ms: i64::try_from(duration_ms).unwrap_or(i64::MAX),
        memories_replayed: to_i32(dream_memories.len()),
        connections_found: i32::try_from(connections_persisted).unwrap_or(i32::MAX),
        insights_generated: to_i32(insights_generated),
        memories_strengthened: to_i32(dream_result.memories_strengthened),
        memories_compressed: to_i32(dream_result.memories_compressed),
        phase_nrem1_ms: None,
        phase_nrem3_ms: None,
        phase_rem_ms: None,
        phase_integration_ms: None,
        summaries_generated: None,
        emotional_memories_processed: None,
        creative_connections_found: None,
    }) {
        tracing::warn!("Failed to persist dashboard dream history: {e}");
    }

    state.emit(VestigeEvent::DreamCompleted {
        memories_replayed: dream_memories.len(),
        connections_found: usize::try_from(connections_persisted).unwrap_or(usize::MAX),
        insights_generated,
        duration_ms,
        timestamp: completed_at,
    });

    Ok(Json(json!({
        "status": "dreamed",
        "memoriesReplayed": dream_memories.len(),
        "connectionsPersisted": connections_persisted,
        "insights": insights.iter().map(|i| json!({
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
    pub action: Option<String>,
    pub limit: Option<usize>,
}

pub async fn explore_connections(
    State(state): State<AppState>,
    Json(req): Json<ExploreRequest>,
) -> Result<Json<Value>, ApiError> {
    let action = req.action.as_deref().unwrap_or("associations");
    let limit = req.limit.unwrap_or(10).clamp(1, 50);

    match action {
        "associations" => {
            let source_node = get_node_or_404(&state, &req.from_id)?;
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
                .filter(|r| r.node.id != req.from_id)
                .map(|r| {
                    json!({
                        "id": r.node.id,
                        "content": r.node.content,
                        "nodeType": r.node.node_type,
                        "score": r.combined_score,
                        "retention": r.node.retention_strength,
                    })
                })
                .collect();
            Ok(Json(json!({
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
                    json!({
                        "id": n.id,
                        "content": take_chars(&n.content, 100),
                        "nodeType": n.node_type,
                        "retention": n.retention_strength,
                    })
                })
                .collect();
            let edges_json: Vec<Value> = edges.iter().map(edge_json).collect();
            Ok(Json(json!({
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

pub async fn predict_memories(State(state): State<AppState>) -> Result<Json<Value>, ApiError> {
    let predictions: Vec<Value> = state
        .storage
        .get_all_nodes(10, 0)
        .map_err(storage_error)?
        .iter()
        .map(|n| {
            json!({
                "id": n.id,
                "content": take_chars(&n.content, 100),
                "nodeType": n.node_type,
                "retention": n.retention_strength,
                "urgency": (1.0 - n.retention_strength).clamp(0.0, 1.0),
                "predictedNeed": "high",
            })
        })
        .collect();
    Ok(Json(json!({
        "predictions": predictions,
        "basedOn": "recent_activity",
    })))
}

#[derive(Debug, Deserialize)]
pub struct ImportanceRequest {
    pub content: String,
}

pub async fn score_importance(
    State(state): State<AppState>,
    Json(req): Json<ImportanceRequest>,
) -> Result<Json<Value>, ApiError> {
    let context = ImportanceContext::current();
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
        None => ImportanceSignals::new().compute_importance(&req.content, &context),
    };

    state.emit(VestigeEvent::ImportanceScored {
        memory_id: None,
        content_preview: take_chars(&req.content, 80),
        composite_score: score.composite,
        novelty: score.novelty,
        arousal: score.arousal,
        reward: score.reward,
        attention: score.attention,
        timestamp: Utc::now(),
    });

    Ok(Json(json!({
        "composite": score.composite,
        "channels": {
            "novelty": score.novelty,
            "arousal": score.arousal,
            "reward": score.reward,
            "attention": score.attention,
        },
        "recommendation": if score.composite > 0.6 { "save" } else { "skip" },
    })))
}

pub async fn trigger_consolidation(State(state): State<AppState>) -> Result<Json<Value>, ApiError> {
    if is_strata(&state) {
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
    let start = Instant::now();
    let result = state.storage.run_consolidation().map_err(storage_error)?;
    let duration_ms = elapsed_ms(start);

    state.emit(VestigeEvent::ConsolidationCompleted {
        nodes_processed: to_usize(result.nodes_processed),
        decay_applied: to_usize(result.decay_applied),
        embeddings_generated: to_usize(result.embeddings_generated),
        duration_ms,
        timestamp: Utc::now(),
    });

    Ok(Json(json!({
        "nodesProcessed": result.nodes_processed,
        "decayApplied": result.decay_applied,
        "embeddingsGenerated": result.embeddings_generated,
        "duplicatesMerged": result.duplicates_merged,
        "activationsComputed": result.activations_computed,
        "durationMs": duration_ms,
    })))
}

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
    let nodes = all_memories(&state.storage)?;
    let mut buckets = [0u32; 10];
    let mut by_type: HashMap<String, usize> = HashMap::new();
    let mut endangered = Vec::new();

    for node in &nodes {
        if let Some(slot) = buckets.get_mut(retention_bucket_idx(node.retention_strength)) {
            *slot += 1;
        }
        *by_type.entry(node.node_type.clone()).or_default() += 1;
        if node.retention_strength < 0.3 {
            endangered.push(json!({
                "id": node.id,
                "content": take_chars(&node.content, 60),
                "retention": node.retention_strength,
                "nodeType": node.node_type,
            }));
        }
    }

    let distribution: Vec<Value> = buckets
        .iter()
        .enumerate()
        .map(|(i, &count)| json!({ "range": format!("{}-{}%", i * 10, (i + 1) * 10), "count": count }))
        .collect();

    Ok(Json(json!({
        "distribution": distribution,
        "byType": by_type,
        "endangered": endangered,
        "total": nodes.len(),
    })))
}

#[derive(Debug, Deserialize)]
pub struct IntentionListParams {
    pub status: Option<String>,
}

pub async fn list_intentions(
    State(state): State<AppState>,
    Query(params): Query<IntentionListParams>,
) -> Result<Json<Value>, ApiError> {
    let filter = params.status.unwrap_or_else(|| "active".to_string());
    let intentions = if filter == "all" {
        let mut all = state.storage.get_active_intentions().unwrap_or_default();
        for s in ["fulfilled", "cancelled", "snoozed"] {
            all.extend(
                state
                    .storage
                    .get_intentions_by_status(s)
                    .unwrap_or_default(),
            );
        }
        all
    } else if filter == "active" {
        state
            .storage
            .get_active_intentions()
            .map_err(storage_error)?
    } else {
        state
            .storage
            .get_intentions_by_status(&filter)
            .map_err(storage_error)?
    };

    Ok(Json(json!({
        "intentions": intentions,
        "total": intentions.len(),
        "filter": filter,
    })))
}

#[derive(Debug, Deserialize)]
pub struct DeepReferenceBody {
    pub query: String,
    pub depth: Option<i32>,
    #[serde(alias = "runId", default)]
    pub run_id: Option<String>,
}

pub async fn deep_reference_query(
    State(state): State<AppState>,
    Json(body): Json<DeepReferenceBody>,
) -> Result<Json<Value>, ApiError> {
    let cognitive = state
        .cognitive
        .as_ref()
        .ok_or(StatusCode::SERVICE_UNAVAILABLE)?;
    if body.query.trim().is_empty()
        || body.run_id.as_ref().is_some_and(|id| {
            id.trim().is_empty() || id.len() > 200 || id.chars().any(char::is_control)
        })
    {
        return Err(StatusCode::BAD_REQUEST.into());
    }

    let args = json!({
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
    let start = Instant::now();
    let mut response =
        crate::tools::cross_reference::execute(&state.storage, cognitive, Some(args))
            .await
            .map_err(tool_error)?;
    let duration_ms = elapsed_ms(start);

    let evidence_by_roles = |roles: &[&str]| -> Vec<String> {
        response
            .get("evidence")
            .and_then(Value::as_array)
            .map_or_default(|arr| {
                arr.iter()
                    .filter_map(|e| {
                        let role = e.get("role").and_then(Value::as_str).unwrap_or("");
                        roles
                            .contains(&role)
                            .then(|| e.get("id").and_then(Value::as_str).map(String::from))
                            .flatten()
                    })
                    .collect()
            })
    };

    let primary_id = response
        .get("recommended")
        .and_then(|r| r.get("memory_id"))
        .and_then(Value::as_str)
        .map(String::from);
    let supporting_ids = evidence_by_roles(&["supporting", "primary"]);
    let contradicting_ids = evidence_by_roles(&["contradicting"]);
    let contradiction_pairs: Vec<(String, String)> = response
        .get("contradictions")
        .and_then(Value::as_array)
        .map_or_default(|arr| {
            arr.iter()
                .filter_map(|c| {
                    Some((
                        c.get("a_id").and_then(Value::as_str)?.to_string(),
                        c.get("b_id").and_then(Value::as_str)?.to_string(),
                    ))
                })
                .collect()
        });
    let memories_analyzed = response
        .get("memoriesAnalyzed")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or(0);

    state.emit(VestigeEvent::DeepReferenceCompleted {
        query: body.query,
        intent: response
            .get("intent")
            .and_then(Value::as_str)
            .unwrap_or("Synthesis")
            .to_string(),
        status: response
            .get("status")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string(),
        confidence: response
            .get("confidence")
            .and_then(Value::as_f64)
            .unwrap_or(0.0),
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
        .and_then(|v| v.get("receipt_id"))
        .and_then(Value::as_str);
    if receipt.is_some() && receipt_id.is_none() {
        return Err(StatusCode::INTERNAL_SERVER_ERROR.into());
    }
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
        object.insert("runId".to_string(), json!(run_id));
        object.insert("receiptId".to_string(), json!(receipt_id));
    }
    Ok(Json(response))
}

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
    pub promote: Option<bool>,
    #[serde(alias = "runId", default)]
    pub run_id: Option<String>,
}

pub async fn backfill_query(
    State(state): State<AppState>,
    Json(body): Json<BackfillBody>,
) -> Result<Json<Value>, ApiError> {
    let lookback_days = body.lookback_days.unwrap_or(30).clamp(1, 365);
    let action = body.action.as_deref().unwrap_or("run");
    let invalid = |msg: &str| {
        ApiError::reason(
            StatusCode::BAD_REQUEST,
            "invalid_backfill_args",
            msg.to_string(),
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
    if body.scan_limit.is_some_and(|l| !(1..=500).contains(&l)) {
        return Err(invalid("scan_limit must be between 1 and 500"));
    }

    let dry_run = body.dry_run.unwrap_or_else(|| body.promote != Some(true));
    let call_args = json!({
        "action": action,
        "trigger_id": body.trigger_id,
        "receipt_id": body.receipt_id,
        "scope": body.scope,
        "dry_run": dry_run,
        "scan_limit": body.scan_limit,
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
        .and_then(|v| v.get("receipt_id"))
        .and_then(Value::as_str)
        .map(ToString::to_string);

    if let (Some(rid), Some(proof)) = (
        receipt_id.as_ref(),
        receipt
            .as_ref()
            .and_then(|v| v.get("evidence"))
            .filter(|ev| ev.get("kind").and_then(Value::as_str) == Some("backfill"))
            .and_then(|ev| ev.get("predicate")),
    ) {
        let path_ids: Vec<String> = proof
            .get("path_ids")
            .and_then(Value::as_array)
            .map_or_default(|ids| {
                ids.iter()
                    .filter_map(|id| id.as_str().map(ToString::to_string))
                    .collect()
            });
        if path_ids.len() >= 2 {
            let candidates = proof
                .get("candidates")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let candidate_ids: Vec<String> = candidates
                .iter()
                .filter_map(|c| c.get("memory_id").and_then(Value::as_str))
                .map(ToString::to_string)
                .collect();
            let shared_entities: Vec<String> = candidates
                .iter()
                .flat_map(|c| {
                    c.get("shared_entities")
                        .and_then(Value::as_array)
                        .cloned()
                        .unwrap_or_default()
                })
                .filter_map(|e| e.as_str().map(ToString::to_string))
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();
            let promoted = candidates
                .iter()
                .any(|c| c.get("promoted").and_then(Value::as_bool).unwrap_or(false));
            state.emit(VestigeEvent::BackfillFired {
                run_id: run_id.clone(),
                receipt_id: rid.clone(),
                failure_id: proof
                    .get("failure_id")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
                candidate_ids,
                path_ids,
                shared_entities,
                promoted,
                timestamp: Utc::now(),
            });
        }
    }

    if let Some(object) = response.as_object_mut() {
        object.insert("runId".to_string(), json!(run_id));
        object.insert("receiptId".to_string(), json!(receipt_id));
        object.insert("receipt".to_string(), receipt.unwrap_or(Value::Null));
    }
    Ok(Json(response))
}

#[derive(Debug, Deserialize)]
pub struct TraceListParams {
    pub limit: Option<usize>,
    pub run: Option<String>,
}

pub async fn list_traces(
    State(state): State<AppState>,
    Query(params): Query<TraceListParams>,
) -> Result<Json<Value>, ApiError> {
    let limit = params.limit.unwrap_or(50).clamp(1, 500);
    let runs_json: Vec<Value> = state
        .storage
        .list_agent_runs(limit)
        .map_err(storage_error)?
        .iter()
        .map(|r| run_summary_json(r, true))
        .collect();
    Ok(Json(json!({ "total": runs_json.len(), "runs": runs_json })))
}

fn load_trace_events_and_summary(
    state: &AppState,
    run_id: &str,
) -> Result<(Vec<vestige_core::MemoryTraceEvent>, Option<Value>), ApiError> {
    let events = state.storage.get_trace(run_id).map_err(storage_error)?;
    if events.is_empty() {
        return Err(StatusCode::NOT_FOUND.into());
    }
    let summary = state
        .storage
        .get_agent_run(run_id)
        .ok()
        .flatten()
        .map(|s| run_summary_json(&s, false));
    Ok((events, summary))
}

pub async fn get_trace(
    State(state): State<AppState>,
    Path(run_id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let (events, summary) = load_trace_events_and_summary(&state, &run_id)?;
    Ok(Json(json!({
        "runId": run_id,
        "summary": summary,
        "events": events,
    })))
}

pub async fn export_trace(
    State(state): State<AppState>,
    Path(run_id): Path<String>,
) -> Result<([(HeaderName, String); 2], Json<Value>), ApiError> {
    let (events, summary) = load_trace_events_and_summary(&state, &run_id)?;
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
    let body = json!({
        "format": "vestige-trace",
        "version": 1,
        "runId": run_id,
        "exportedAt": Utc::now().to_rfc3339(),
        "summary": summary,
        "events": events,
    });
    let headers = [
        (header::CONTENT_TYPE, "application/json".to_string()),
        (
            header::CONTENT_DISPOSITION,
            format!("attachment; filename=\"{safe}.vestige-trace.json\""),
        ),
    ];
    Ok((headers, Json(body)))
}

pub async fn list_receipts(
    State(state): State<AppState>,
    Query(params): Query<TraceListParams>,
) -> Result<Json<Value>, ApiError> {
    let limit = params.limit.unwrap_or(50).clamp(1, 500);
    let receipts = match params.run.as_deref().filter(|r| !r.is_empty()) {
        Some(run_id) => state.storage.list_receipts_for_run(run_id, limit),
        None => state.storage.list_receipts(limit),
    }
    .map_err(storage_error)?;
    Ok(Json(
        json!({ "total": receipts.len(), "receipts": receipts }),
    ))
}

fn hex64(value: Option<&Value>) -> Option<&str> {
    let text = value?.as_str()?;
    (text.len() == 64 && text.bytes().all(|b| b.is_ascii_hexdigit())).then_some(text)
}

pub(crate) fn cinema_proof_frame(item: &Value) -> Value {
    let decision = item.get("decision").and_then(Value::as_str).unwrap_or("");
    if decision != "STOP" {
        return json!({
            "kind": "not-stop",
            "stop": false,
            "decision": decision,
            "local": true,
            "export_span": false,
        });
    }
    let digest = hex64(item.get("digest")).unwrap_or("");
    let (proof_handle, receipt_digest) = if digest.is_empty() {
        (Value::Null, Value::Null)
    } else {
        (
            Value::String(format!("op-receipt-{}", digest.get(..16).unwrap_or(digest))),
            Value::String(digest.to_string()),
        )
    };
    let rule = item
        .get("commitment")
        .and_then(Value::as_str)
        .or_else(|| item.get("rule").and_then(Value::as_str))
        .unwrap_or("");
    json!({
        "kind": "stop",
        "stop": true,
        "rule": rule,
        "proof_handle": proof_handle,
        "receipt_digest": receipt_digest,
        "tool_process_created": false,
        "chain_break": item.get("chain_break").and_then(Value::as_bool).unwrap_or(false),
        "local": true,
        "export_span": false,
    })
}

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
    if value.get("decision").and_then(Value::as_str) == Some("STOP") {
        let frame = cinema_proof_frame(&value);
        if let Some(obj) = value.as_object_mut() {
            obj.insert("proof_frame".to_string(), frame);
        }
    }
    Ok(Json(value))
}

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
        Some(Json(Value::Null)) | None => json!({}),
        Some(Json(_)) => {
            return Err(ApiError::reason(
                StatusCode::BAD_REQUEST,
                "invalid_input",
                "invalid_input: tool arguments must be a JSON object".to_string(),
            ));
        }
    };
    if tool == "receipt" && arguments.get("action").and_then(Value::as_str) == Some("replay") {
        return Err(ApiError::reason(
            StatusCode::NOT_IMPLEMENTED,
            "too_slow_for_dashboard",
            "too_slow_for_dashboard: receipt replay re-derives state from the whole log and can hold the store for minutes; run it from an agent".to_string(),
        ));
    }
    let server = state.mcp_server();
    let call = json!({ "name": tool, "arguments": arguments });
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

#[derive(Debug, Deserialize)]
pub struct StopsParams {
    pub since: Option<String>,
    pub session: Option<String>,
    pub rule: Option<String>,
    pub decision: Option<String>,
    pub limit: Option<i64>,
}

pub async fn list_stops(
    State(_state): State<AppState>,
    Query(params): Query<StopsParams>,
) -> Result<Json<Value>, ApiError> {
    let args = json!({
        "since": params.since,
        "session": params.session,
        "rule": params.rule,
        "decision": params.decision,
        "limit": params.limit,
    });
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
            if let Some(items) = body.get_mut("items").and_then(Value::as_array_mut) {
                for item in items {
                    let frame = cinema_proof_frame(item);
                    if let Some(obj) = item.as_object_mut() {
                        obj.insert("proof_frame".to_string(), frame);
                    }
                }
            }
            Json(body)
        })
        .map_err(|msg| ApiError::reason(StatusCode::BAD_REQUEST, "invalid_input", msg))
}

#[derive(Debug, Deserialize)]
pub struct MemoryPrListParams {
    pub status: Option<String>,
    pub limit: Option<usize>,
}

pub async fn list_memory_prs(
    State(state): State<AppState>,
    Query(params): Query<MemoryPrListParams>,
) -> Result<Json<Value>, ApiError> {
    if is_strata(&state) {
        return Ok(Json(json!({
            "total": 0,
            "pendingCount": 0,
            "mode": ReviewMode::Fast.as_str(),
            "prs": [],
            "available": false,
            "reason": "Memory PR review is not available on a Strata log in Vestige 4.0. Every write passes the log's gate and leaves a receipt instead.",
        })));
    }
    let limit = params.limit.unwrap_or(100).clamp(1, 500);
    let status = params
        .status
        .as_deref()
        .and_then(|s| serde_json::from_value::<MemoryPrStatus>(Value::String(s.to_string())).ok());
    let prs = state
        .storage
        .list_memory_prs(status, limit)
        .map_err(storage_error)?;
    Ok(Json(json!({
        "total": prs.len(),
        "pendingCount": state.storage.count_pending_memory_prs().unwrap_or(0),
        "mode": read_review_mode(&state).as_str(),
        "prs": prs,
    })))
}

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

pub async fn act_on_memory_pr(
    State(state): State<AppState>,
    Path((id, action)): Path<(String, String)>,
) -> Result<Json<Value>, ApiError> {
    let action = MemoryPrAction::from_label(&action).ok_or(StatusCode::BAD_REQUEST)?;
    if matches!(action, MemoryPrAction::AskAgentWhy) {
        let pr = state
            .storage
            .get_memory_pr(&id)
            .map_err(storage_error)?
            .ok_or(StatusCode::NOT_FOUND)?;
        return Ok(Json(json!({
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

    let mut released = false;
    if pending_effect.is_none()
        && action.releases_memory()
        && let Some(subject_id) = decided.subject_id.as_deref()
    {
        match state.storage.release_quarantine(subject_id) {
            Ok(node) => {
                released = true;
                state.emit(VestigeEvent::MemoryUnsuppressed {
                    id: node.id,
                    remaining_count: node.suppression_count,
                    timestamp: Utc::now(),
                });
            }
            Err(e) => {
                let label = match action {
                    MemoryPrAction::Promote => "promote",
                    MemoryPrAction::Merge => "merge",
                    MemoryPrAction::Supersede => "supersede",
                    MemoryPrAction::Quarantine => "quarantine",
                    MemoryPrAction::Forget => "forget",
                    MemoryPrAction::AskAgentWhy => "ask_agent_why",
                };
                tracing::warn!(
                    "memory PR {id} {label}d but failed to release subject {subject_id}: {e}"
                );
            }
        }
    }

    if let Some(effect) = pending_effect {
        match effect {
            PendingMemoryMutationEffect::Kept => {}
            PendingMemoryMutationEffect::Purged => state.emit(VestigeEvent::MemoryDeleted {
                id: decided.subject_id.clone().unwrap_or_default(),
                timestamp: Utc::now(),
            }),
            PendingMemoryMutationEffect::Suppressed => {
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
        obj.insert("subjectReleased".to_string(), json!(released));
        if let Some(effect) = pending_effect {
            let label = match effect {
                PendingMemoryMutationEffect::Kept => "kept",
                PendingMemoryMutationEffect::Purged => "purged",
                PendingMemoryMutationEffect::Suppressed => "suppressed",
            };
            obj.insert("pendingMutationEffect".to_string(), json!(label));
        }
    }
    Ok(Json(out))
}

#[derive(Debug, Deserialize)]
pub struct ReviewModeBody {
    pub mode: String,
}

pub async fn get_review_mode(State(state): State<AppState>) -> Json<Value> {
    Json(json!({
        "mode": read_review_mode(&state).as_str(),
        "pendingCount": state.storage.count_pending_memory_prs().unwrap_or(0),
    }))
}

pub async fn set_review_mode(
    State(state): State<AppState>,
    Json(body): Json<ReviewModeBody>,
) -> Result<Json<Value>, ApiError> {
    let mode = ReviewMode::try_from_label(&body.mode).ok_or(StatusCode::BAD_REQUEST)?;
    if !matches!(mode, ReviewMode::Fast) && is_strata(&state) {
        return Err(ApiError::reason(
            StatusCode::CONFLICT,
            "pending_strata",
            "Memory PR gated review modes are withheld on a Strata log".to_string(),
        ));
    }
    let payload = json!({ "mode": mode.as_str() });
    write_atomic(
        &state.storage.data_dir().join("review_mode.json"),
        &serde_json::to_vec_pretty(&payload).unwrap_or_default(),
    )?;
    Ok(Json(payload))
}

pub fn read_review_mode(state: &AppState) -> ReviewMode {
    crate::trace_recorder::read_review_mode(&state.storage)
}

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

#[allow(
    clippy::needless_pass_by_value,
    reason = "passed directly to Result::map_err(dedup_tool_error)"
)]
fn dedup_tool_error(message: String) -> (StatusCode, Json<Value>) {
    if let Some((code, tail)) = find_withheld_code(&message) {
        return (
            StatusCode::NOT_IMPLEMENTED,
            Json(json!({ "error": tail, "code": code })),
        );
    }
    let lower = message.to_ascii_lowercase();
    let status = if lower.contains("not found") {
        StatusCode::NOT_FOUND
    } else if lower.contains("not enabled")
        || lower.contains("not compiled")
        || lower.contains("not implemented")
    {
        StatusCode::NOT_IMPLEMENTED
    } else {
        StatusCode::BAD_REQUEST
    };
    (status, Json(json!({ "error": message })))
}

pub async fn plan_duplicates_merge(
    State(state): State<AppState>,
    Json(body): Json<DuplicatesPlanBody>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    if body.member_ids.len() < 2 {
        return Err(dedup_tool_error(
            "memberIds must contain at least two memory ids".to_string(),
        ));
    }
    let args = json!({ "action": "plan_merge", "member_ids": body.member_ids });
    crate::tools::dedup::execute_unified(&state.storage, None, Some(args))
        .await
        .map(Json)
        .map_err(dedup_tool_error)
}

pub async fn apply_duplicates_merge(
    State(state): State<AppState>,
    Json(body): Json<DuplicatesApplyBody>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let args = json!({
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

pub async fn list_duplicates(
    State(state): State<AppState>,
    Query(params): Query<DuplicatesParams>,
) -> Result<Json<Value>, ApiError> {
    let threshold = params.threshold.unwrap_or(0.80).clamp(0.5, 0.99);
    let limit = params.limit.unwrap_or(20).clamp(1, 50);
    let args = json!({ "similarity_threshold": threshold, "limit": limit });
    let raw = crate::tools::dedup::execute(&state.storage, Some(args))
        .await
        .map_err(tool_error)?;

    let mut clusters: Vec<Value> = Vec::new();
    if let Some(raw_clusters) = raw.get("clusters").and_then(Value::as_array) {
        for cluster in raw_clusters {
            let members = cluster
                .get("members")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let similarity = members
                .iter()
                .skip(1)
                .filter_map(|m| {
                    m.get("similarityToAnchor")
                        .and_then(Value::as_str)
                        .and_then(|s| s.parse::<f64>().ok())
                })
                .fold(0.0_f64, f64::max);
            let memories: Vec<Value> = members
                .iter()
                .filter_map(|m| {
                    let id = m.get("id").and_then(Value::as_str)?;
                    let node = state.storage.get_node(id).ok().flatten()?;
                    Some(json!({
                        "id": node.id,
                        "content": node.content,
                        "nodeType": node.node_type,
                        "tags": node.tags,
                        "retention": node.retention_strength,
                        "createdAt": node.created_at.to_rfc3339(),
                    }))
                })
                .collect();
            if memories.len() >= 2 {
                clusters.push(json!({
                    "similarity": similarity,
                    "suggestedAction": if similarity >= 0.9 { "merge" } else { "review" },
                    "memories": memories,
                }));
            }
        }
    }

    Ok(Json(json!({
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

#[allow(
    clippy::cast_precision_loss,
    reason = "word overlap counts fit comfortably within f32 24-bit mantissa"
)]
fn ratio_f32(num: usize, den: usize) -> f32 {
    num as f32 / den as f32
}

fn round_trust(trust: f64) -> f64 {
    (trust * 100.0).round() / 100.0
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "json! moves or clones Value cleanly at call sites"
)]
fn contradiction_pair_json(
    a: &KnowledgeNode,
    b: &KnowledgeNode,
    trust_a: f64,
    trust_b: f64,
    similarity: Value,
    topic: &str,
) -> Value {
    json!({
        "memory_a_id": a.id,
        "memory_b_id": b.id,
        "memory_a_preview": take_chars(&a.content, 200),
        "memory_b_preview": take_chars(&b.content, 200),
        "memory_a_type": a.node_type,
        "memory_b_type": b.node_type,
        "memory_a_created": a.created_at.to_rfc3339(),
        "memory_b_created": b.created_at.to_rfc3339(),
        "memory_a_tags": a.tags,
        "memory_b_tags": b.tags,
        "trust_a": round_trust(trust_a),
        "trust_b": round_trust(trust_b),
        "similarity": similarity,
        "date_diff_days": (b.created_at - a.created_at).num_days().abs(),
        "topic": topic,
    })
}

pub async fn list_contradictions(
    State(state): State<AppState>,
    Query(params): Query<ContradictionsParams>,
) -> Result<Json<Value>, ApiError> {
    let limit = params.limit.unwrap_or(50).clamp(2, 200);
    let min_trust = params.min_trust.unwrap_or(0.3).clamp(0.0, 1.0);
    if is_strata(&state) {
        return recorded_tension_pairs(&state, to_usize(limit));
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
            .map(|r| r.node)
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

    let mut postings: HashMap<&str, Vec<usize>> = HashMap::new();
    for (idx, words) in word_sets.iter().enumerate() {
        if trusts.get(idx).copied().unwrap_or(0.0) >= min_trust && !words.is_empty() {
            for &w in words {
                postings.entry(w).or_default().push(idx);
            }
        }
    }

    let mut pairs: Vec<(f32, Value)> = Vec::new();
    let mut hit_counts = vec![0usize; memories.len()];
    let mut touched: Vec<usize> = Vec::new();
    for i in 0..memories.len() {
        let (Some(words_i), Some(&x_trust), Some(x)) =
            (word_sets.get(i), trusts.get(i), memories.get(i))
        else {
            continue;
        };
        if x_trust < min_trust || words_i.is_empty() {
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
        touched.sort_unstable();
        for &j in &touched {
            let Some(slot) = hit_counts.get_mut(j) else {
                continue;
            };
            let intersection = *slot;
            *slot = 0;
            let union = words_i.len() + word_sets.get(j).map_or(0, HashSet::len) - intersection;
            if union == 0 {
                continue;
            }
            let overlap = ratio_f32(intersection, union);
            let (Some(y), Some(&y_trust)) = (memories.get(j), trusts.get(j)) else {
                continue;
            };
            if overlap < 0.4 || !appears_contradictory(&x.content, &y.content) {
                continue;
            }
            let ((a, trust_a), (b, trust_b)) = if x.created_at <= y.created_at {
                ((x, x_trust), (y, y_trust))
            } else {
                ((y, y_trust), (x, x_trust))
            };
            let topic_label = topic_param
                .clone()
                .unwrap_or_else(|| shared_keywords(&a.content, &b.content));
            pairs.push((
                overlap,
                contradiction_pair_json(a, b, trust_a, trust_b, json!(overlap), &topic_label),
            ));
        }
        touched.clear();
    }

    pairs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));
    let contradictions: Vec<Value> = pairs.into_iter().map(|(_, v)| v).collect();
    Ok(Json(json!({
        "memoriesAnalyzed": memories.len(),
        "total": contradictions.len(),
        "contradictions": contradictions,
    })))
}

fn recorded_tension_pairs(state: &AppState, limit: usize) -> Result<Json<Value>, ApiError> {
    let mut recorded: Vec<_> = state
        .storage
        .get_all_connections()
        .map_err(storage_error)?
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
        let (Some(source), Some(target)) = (
            state
                .storage
                .get_node(&edge.source_id)
                .map_err(storage_error)?,
            state
                .storage
                .get_node(&edge.target_id)
                .map_err(storage_error)?,
        ) else {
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
        let trust_of =
            |n: &KnowledgeNode| compute_trust(n.retention_strength, n.stability, n.reps, n.lapses);
        let mut row = contradiction_pair_json(
            a,
            b,
            trust_of(a),
            trust_of(b),
            json!(edge.strength.clamp(0.0, 1.0)),
            &edge.link_type,
        );
        if let Some(obj) = row.as_object_mut() {
            obj.insert("relation".to_string(), json!(edge.link_type));
            obj.insert("source_id".to_string(), json!(edge.source_id));
            obj.insert("target_id".to_string(), json!(edge.target_id));
            obj.insert(
                "recorded_at".to_string(),
                json!(edge.created_at.to_rfc3339()),
            );
        }
        pairs.push(row);
    }

    let involved: HashSet<&str> = pairs
        .iter()
        .flat_map(|p| {
            [
                p.get("memory_a_id").and_then(Value::as_str),
                p.get("memory_b_id").and_then(Value::as_str),
            ]
        })
        .flatten()
        .collect();
    Ok(Json(json!({
        "memoriesAnalyzed": involved.len(),
        "total": pairs.len(),
        "contradictions": pairs,
        "source": "recorded_edges",
        "edgeTypes": TENSION_EDGES,
    })))
}

fn shared_keywords(a: &str, b: &str) -> String {
    let tokenize = |s: &str| -> HashSet<String> {
        s.to_lowercase()
            .split_whitespace()
            .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()).to_string())
            .filter(|w| w.len() > 3)
            .collect()
    };
    let a_words = tokenize(a);
    let b_words = tokenize(b);
    let mut shared: Vec<&String> = a_words.intersection(&b_words).collect();
    shared.sort_by(|x, y| y.len().cmp(&x.len()).then_with(|| x.cmp(y)));
    shared
        .into_iter()
        .take(3)
        .cloned()
        .collect::<Vec<_>>()
        .join(" ")
}

pub async fn get_cross_project_patterns(
    State(state): State<AppState>,
) -> Result<Json<Value>, ApiError> {
    let nodes = state.storage.get_all_nodes(500, 0).map_err(storage_error)?;
    let mut projects: Vec<String> = Vec::new();
    let mut project_first_seen: HashMap<String, DateTime<Utc>> = HashMap::new();
    let mut memories: Vec<MemoryForLearning> = Vec::new();

    for node in &nodes {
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
            category: node.tags.iter().find_map(|t| PatternCategory::from_tag(t)),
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
                _ => return None,
            };
            let mut seen_in = p.projects_seen_in;
            seen_in.sort_by_key(|proj| {
                project_first_seen
                    .get(proj)
                    .copied()
                    .unwrap_or_else(Utc::now)
            });
            let origin_project = seen_in.first().cloned()?;
            let transferred_to: Vec<String> = seen_in.into_iter().skip(1).collect();
            Some(json!({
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

    patterns.sort_by(|a, b| {
        let ca = a.get("confidence").and_then(Value::as_f64).unwrap_or(0.0);
        let cb = b.get("confidence").and_then(Value::as_f64).unwrap_or(0.0);
        cb.partial_cmp(&ca)
            .unwrap_or(Ordering::Equal)
            .then_with(|| {
                a.get("name")
                    .and_then(Value::as_str)
                    .cmp(&b.get("name").and_then(Value::as_str))
            })
    });

    Ok(Json(json!({ "projects": projects, "patterns": patterns })))
}

fn infer_project(node: &KnowledgeNode) -> Option<String> {
    if let Some(project) = node
        .source_envelope
        .as_ref()
        .and_then(|e| e.source_project.as_deref())
        .map(str::trim)
        .filter(|p| !p.is_empty())
    {
        return Some(project.to_string());
    }
    for tag in &node.tags {
        for prefix in ["codebase:", "project:"] {
            if let Some(name) = tag
                .strip_prefix(prefix)
                .map(str::trim)
                .filter(|n| !n.is_empty())
            {
                return Some(name.to_string());
            }
        }
    }
    node.source
        .as_deref()
        .map(str::trim)
        .filter(|s| {
            !s.is_empty()
                && !s.contains('/')
                && !s.contains(':')
                && !s.contains(char::is_whitespace)
        })
        .map(str::to_string)
}

#[derive(Debug, Deserialize)]
pub struct AuditParams {
    pub limit: Option<i32>,
}

pub async fn get_memory_audit(
    State(state): State<AppState>,
    Path(id): Path<String>,
    Query(params): Query<AuditParams>,
) -> Result<Json<Value>, ApiError> {
    let limit = params.limit.unwrap_or(100).clamp(1, 500);
    let node = get_node_or_404(&state, &id)?;
    let transitions = state
        .storage
        .get_state_transitions(&id, limit)
        .map_err(storage_error)?;

    let mut events: Vec<(DateTime<Utc>, Value)> = transitions
        .iter()
        .filter_map(|t| {
            let action = audit_action_for(&t.reason_type, &t.from_state, &t.to_state)?;
            let triggered_by = match t.reason_type.as_str() {
                "user_suppression" | "manual_override" => "user",
                _ => "system",
            };
            let reason = t.reason_data.clone().unwrap_or_else(|| {
                format!("{} → {} ({})", t.from_state, t.to_state, t.reason_type)
            });
            Some((
                t.timestamp,
                json!({
                    "action": action,
                    "timestamp": t.timestamp.to_rfc3339(),
                    "reason": reason,
                    "triggered_by": triggered_by,
                }),
            ))
        })
        .collect();

    events.push((
        node.created_at,
        json!({
            "action": "created",
            "timestamp": node.created_at.to_rfc3339(),
            "reason": "Memory ingested",
            "triggered_by": "system",
        }),
    ));
    events.sort_by_key(|(ts, _)| Reverse(*ts));
    let events: Vec<Value> = events.into_iter().map(|(_, v)| v).collect();

    Ok(Json(json!({ "memoryId": node.id, "events": events })))
}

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
                Ordering::Greater => "promoted",
                Ordering::Less => "demoted",
                Ordering::Equal => "accessed",
            })
        }
    }
}
