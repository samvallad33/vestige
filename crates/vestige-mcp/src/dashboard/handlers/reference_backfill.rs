use super::*;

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
