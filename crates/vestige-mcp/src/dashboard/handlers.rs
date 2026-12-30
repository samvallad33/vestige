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

#[path = "handlers/audit.rs"]
mod audit;
#[path = "handlers/cognition.rs"]
mod cognition;
#[path = "handlers/memories.rs"]
mod memories;
#[path = "handlers/observatory.rs"]
mod observatory;
#[path = "handlers/receipts_prs.rs"]
mod receipts_prs;
#[path = "handlers/reference_backfill.rs"]
mod reference_backfill;
#[path = "handlers/review_dedup.rs"]
mod review_dedup;
#[path = "handlers/sanhedrin.rs"]
mod sanhedrin;
#[path = "handlers/stats_graph.rs"]
mod stats_graph;
#[path = "handlers/tensions.rs"]
mod tensions;
#[path = "handlers/why_support.rs"]
mod why_support;
pub use audit::*;
pub use cognition::*;
pub use memories::*;
pub use observatory::*;
pub use receipts_prs::*;
pub use reference_backfill::*;
pub use review_dedup::*;
pub use sanhedrin::*;
pub use stats_graph::*;
pub use tensions::*;
pub use why_support::*;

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
const TENSION_EDGES: [&str; 2] = ["contradicts", "corrects"];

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
        .or_else(|| trimmed_opt(params.receipt_id.as_deref()))
        .map(|d| d.strip_prefix("op-receipt-").unwrap_or(d));
    let decision_param = trimmed_opt(params.decision.as_deref());
    let decision_class = decision_param.and_then(classify_decision_token);
    let uid_pair = match (params.uid_lo, params.uid_hi) {
        (Some(lo), Some(hi)) if lo != 0 || hi != 0 => Some((lo, hi)),
        _ => None,
    };
    let session_param = trimmed_opt(params.session.as_deref());
    let file_param = trimmed_opt(params.file.as_deref());
    let rule_param = trimmed_opt(params.rule.as_deref());
    let effective_rule_param = rule_param.filter(|r| !is_non_stop_pseudo_rule(r));
    let target_param = trimmed_opt(params.target.as_deref());

    let loaded_nodes = state.storage.get_all_nodes(200, 0).unwrap_or_default();
    let strata_anchors = collect_strata_anchors(state.storage.as_ref(), &loaded_nodes);
    let contradictions_all = load_observatory_contradictions(&state).await;

    let is_memory_event = decision_class == Some("memory")
        || (mem_param.is_some()
            && digest_param.is_none()
            && effective_rule_param.is_none()
            && !matches!(decision_class, Some("stop" | "allow")))
        || (uid_pair.is_some()
            && digest_param.is_none()
            && effective_rule_param.is_none()
            && !matches!(decision_class, Some("stop" | "allow"))
            && rule_param.is_none());

    let is_execution_case = !is_memory_event
        && (digest_param.is_some()
            || matches!(decision_class, Some("stop" | "allow"))
            || (mem_param.is_none() && (rule_param.is_some() || target_param.is_some())));

    if is_execution_case {
        let digest_owned = digest_param.map(str::to_ascii_lowercase);
        let rule_owned = effective_rule_param.map(str::to_ascii_lowercase);
        let target_owned = target_param.map(ToString::to_string);
        let session_owned = session_param.map(ToString::to_string);
        let want_decision_class = decision_class;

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
            // Never match an older historical STOP receipt on target/file substring alone
            // when neither a blocking rule nor an explicit stop decision was queried.
            let allow_fuzzy_search =
                rule_owned.is_some() || matches!(want_decision_class, Some("stop" | "allow"));
            if allow_fuzzy_search
                && (rule_owned.is_some() || target_owned.is_some())
                && let Some(hit) = items.iter().find(|it| {
                    if let Some(want_cls) = want_decision_class {
                        let item_cls = it
                            .get("decision")
                            .and_then(Value::as_str)
                            .and_then(classify_decision_token);
                        if item_cls != Some(want_cls) {
                            return false;
                        }
                    }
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

        let receipt_decision_str = matched_receipt
            .as_ref()
            .and_then(|r| r.get("decision"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty());

        let is_stop_verdict = if let Some(rec_dec) = receipt_decision_str {
            classify_decision_token(rec_dec) == Some("stop")
        } else if let Some(cls) = decision_class {
            cls == "stop"
        } else {
            digest_param.is_some() || effective_rule_param.is_some()
        };

        let decision = receipt_decision_str.map_or_else(
            || {
                if is_stop_verdict {
                    "STOP".to_string()
                } else {
                    "ALLOW".to_string()
                }
            },
            ToString::to_string,
        );

        let rule_code = matched_receipt
            .as_ref()
            .and_then(|r| {
                r.get("commitment")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty() && !is_non_stop_pseudo_rule(s))
                    .or_else(|| {
                        r.get("rule")
                            .and_then(Value::as_str)
                            .filter(|s| !s.trim().is_empty() && !is_non_stop_pseudo_rule(s))
                    })
            })
            .or(effective_rule_param)
            .map(ToString::to_string);

        let compiled_rule = rule_code.as_deref().and_then(|code| {
            let snap = match vestige_hook::rules::try_load_snapshot(state.storage.data_dir()) {
                Ok(Some(s)) => s,
                Ok(None) => return None,
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        "failed loading compiled rules snapshot for dashboard lookup"
                    );
                    return None;
                }
            };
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
                rule_param
                    .filter(|r| is_non_stop_pseudo_rule(r))
                    .map(|pseudo| {
                        if pseudo.to_ascii_lowercase().starts_with("exit") {
                            format!("Allowed execution completed ({pseudo})")
                        } else {
                            format!("Allowed Subagent Passport lifecycle ({pseudo})")
                        }
                    })
            })
            .or_else(|| {
                rule_code
                    .as_ref()
                    .map(|code| format!("Evaluated deterministic enforcement rule {code}"))
            })
            .unwrap_or_else(|| {
                if is_stop_verdict {
                    "Blocked before tool process spawn".to_string()
                } else {
                    "Permitted by deterministic pre-execution gate".to_string()
                }
            });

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

        let primary_file_anchor = affected_files
            .first()
            .cloned()
            .or_else(|| cwd_str.as_deref().and_then(normalize_file_candidate));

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

        let exec_focus_kind = if is_stop_verdict { "stop" } else { "allow" };
        let process_spawned = !is_stop_verdict;

        return Ok(Json(serde_json::json!({
            "focusKind": exec_focus_kind,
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
                "processSpawned": process_spawned,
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

    // Case B: `memory_id`, `(uid_lo, uid_hi)`, `RECALLED`/`SAVED` decision, or `file` filter.
    let focus_kind =
        if mem_param.is_some() || uid_pair.is_some() || decision_class == Some("memory") {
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
        uid_pair,
        file_param,
    ) else {
        let fallback_files: Vec<String> = file_param.map_or_default(|f| vec![f.replace('\\', "/")]);
        let (unanchored_dec, unanchored_detail) = if decision_class == Some("memory") {
            ("RECORDED", "Hydrated from Strata causal memory store")
        } else {
            (
                "UNANCHORED",
                "No matching Strata memory found for requested handle",
            )
        };
        return Ok(Json(serde_json::json!({
            "focusKind": focus_kind,
            "inputs": [],
            "intent": {
                "source": Value::Null,
                "createdAt": Value::Null,
                "nodeType": Value::Null,
                "headline": target_param.or(file_param).or(mem_param).unwrap_or_default(),
            },
            "verdict": {
                "decision": unanchored_dec,
                "processSpawned": false,
                "detail": unanchored_detail,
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
                for (k, v) in
                    collect_strata_anchors(state.storage.as_ref(), std::slice::from_ref(&down_node))
                {
                    all_anchors.insert(k, v);
                }
            }
            let down_enriched = enrich_node(&down_node, &all_anchors);
            push_file(down_enriched.file_anchor.as_deref());
            dependent_memories.push(format_why_memory_entry(&down_node, &down_enriched, via_rel));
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
