use super::*;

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

pub(super) fn load_trace_events_and_summary(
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

pub(super) fn hex64(value: Option<&Value>) -> Option<&str> {
    let text = value?.as_str()?;
    (text.len() == 64 && text.bytes().all(|b| b.is_ascii_hexdigit())).then_some(text)
}

/// One cinema frame for a gate receipt. An ALLOW is not drawn as a STOP.
/// The view is local: `export_span` stays false, and the handle is the
/// digest prefix the gate already prints. A break is the chain flag the
/// receipt reader computed against the predecessor.
pub fn cinema_proof_frame(item: &Value) -> Value {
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
            PendingMemoryMutationEffect::Purged => {
                if let Some(subject_id) = decided.subject_id.as_deref() {
                    let _ = vestige_hook::rules::remove_memory_rules(
                        state.storage.data_dir(),
                        subject_id,
                    );
                }
                state.emit(VestigeEvent::MemoryDeleted {
                    id: decided.subject_id.clone().unwrap_or_default(),
                    timestamp: Utc::now(),
                });
            }
            PendingMemoryMutationEffect::Suppressed => {
                if let Some(subject_id) = decided.subject_id.as_deref() {
                    let _ = vestige_hook::rules::remove_memory_rules(
                        state.storage.data_dir(),
                        subject_id,
                    );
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
