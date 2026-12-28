use super::{
    Arc, BackfillCandidate, BackfillResult, DateTime, FailureEvent, HashMap, KnowledgeNode,
    RetroactiveBackfill, Storage, Utc, Value, WALK_RECEIPT_CLAIM_BOUNDARY, WALK_RECEIPT_SCHEMA_V1,
    canonical_walk_json, extract_entities, git_records, json, safe_storage_error,
};

pub(super) fn execute_save_walk(storage: &Arc<Storage>, params: &Value) -> Result<Value, String> {
    let canonical = canonical_walk_json(params)
        .map_err(|error| format!("Walk params could not be canonicalized: {error}"))?;
    let handle = storage
        .save_walk_receipt(&canonical, params)
        .map_err(|error| safe_storage_error("walk receipt save", &error))?;
    let stored_engine_version = storage
        .get_walk_receipt(&handle.receipt_id)
        .map_err(|error| safe_storage_error("walk receipt lookup", &error))?
        .map_or_default(|row| row.engine_version);
    Ok(json!({
        "action": "save_walk",
        "schema": WALK_RECEIPT_SCHEMA_V1,
        "receiptId": handle.receipt_id,
        "digest": handle.digest,
        "canonicalParams": canonical,
        "engineVersion": stored_engine_version,
        "reusedExisting": handle.reused_existing,
        "claimBoundary": WALK_RECEIPT_CLAIM_BOUNDARY,
    }))
}

#[derive(Debug)]
pub(super) struct WalkReplayParams {
    pub(super) scope: String,
    pub(super) failure_id: Option<String>,
    pub(super) manual: bool,
    pub(super) lookback_days: i64,
    pub(super) scan_limit: i32,
    pub(super) promote_recorded: bool,
}

pub(super) fn walk_replay_params(params: &Value) -> WalkReplayParams {
    let raw_limit = params
        .get("scan_limit")
        .and_then(Value::as_i64)
        .unwrap_or(500)
        .clamp(10, 5000);
    WalkReplayParams {
        scope: params
            .get("scope")
            .and_then(Value::as_str)
            .unwrap_or("user")
            .trim()
            .to_string(),
        failure_id: params
            .get("failure_id")
            .and_then(Value::as_str)
            .map(str::to_string),
        manual: params
            .get("manual")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        lookback_days: params
            .get("lookback_days")
            .and_then(Value::as_i64)
            .unwrap_or(30)
            .clamp(1, 365),
        scan_limit: i32::try_from(raw_limit).unwrap_or(500),
        promote_recorded: params
            .get("promote")
            .and_then(Value::as_bool)
            .unwrap_or(false),
    }
}

pub(super) fn assemble_walk_candidates(
    failure_id: &str,
    failure_created: DateTime<Utc>,
    all: &[KnowledgeNode],
    supersession: &HashMap<String, String>,
) -> Vec<BackfillCandidate> {
    let supersession_bt: std::collections::BTreeMap<String, String> = supersession
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let mut candidates: Vec<BackfillCandidate> = Vec::new();
    for node in all {
        if node.id == failure_id || node.suppression_count > 0 {
            continue;
        }
        let (terminal, _cycle) =
            super::super::mmr_proof::resolve_active_node(&node.id, &supersession_bt);
        let current: &vestige_core::KnowledgeNode = if terminal == node.id {
            node
        } else {
            let Some(rep) = all.iter().find(|n| n.id == terminal) else {
                continue;
            };
            rep
        };
        if current.id == failure_id {
            continue;
        }
        let age_secs = (failure_created - node.created_at).num_seconds();
        let age = f64::from(i32::try_from(age_secs).unwrap_or(if age_secs < 0 {
            i32::MIN
        } else {
            i32::MAX
        })) / 86_400.0;
        let mut entities = extract_entities(&current.content, &current.tags);
        if current.id != node.id {
            for entity in extract_entities(&node.content, &node.tags) {
                if !entities.contains(&entity) {
                    entities.push(entity);
                }
            }
        }
        let is_commit = current
            .tags
            .iter()
            .chain(node.tags.iter())
            .any(|tag| tag == git_records::COMMIT_TAG);
        let candidate = BackfillCandidate {
            id: current.id.clone(),
            content: current.content.clone(),
            entities,
            age_days_before_failure: age,
            stability: current.stability,
            via_supersession_of: (current.id != node.id).then(|| node.id.clone()),
            is_change_record: is_commit,
        };
        match candidates.iter_mut().find(|c| c.id == candidate.id) {
            Some(existing) if candidate.via_supersession_of.is_some() => *existing = candidate,
            Some(_) => {}
            None => candidates.push(candidate),
        }
    }
    candidates
}

pub(super) fn walk_verdict_summary(result: &BackfillResult) -> Value {
    json!({
        "triggered": result.triggered,
        "failureId": result.failure_id,
        "causeCount": result.causes.len(),
        "causeIds": result.causes.iter().map(|c| c.memory_id.clone()).collect::<Vec<_>>(),
        "topCauseId": result.causes.first().map(|c| c.memory_id.clone()),
        "topCauseScore": result.causes.first().map(|c| (c.score * 100.0).round() / 100.0),
        "scanned": result.scanned,
    })
}

pub(super) fn execute_walk_replay(
    storage: &Arc<Storage>,
    receipt_id: &str,
    remove_edge: Option<&str>,
) -> Result<Value, String> {
    let walk = storage
        .get_walk_receipt(receipt_id)
        .map_err(|error| safe_storage_error("walk receipt lookup", &error))?
        .ok_or_else(|| format!("Walk receipt '{receipt_id}' was not found"))?;
    let params = walk_replay_params(&walk.params);
    if params.scope.is_empty() {
        return Err("recorded walk scope must not be empty".into());
    }

    let failure_node = if let Some(id) = params.failure_id.as_deref() {
        if !storage
            .node_is_in_scope(id, &params.scope)
            .map_err(|e| e.to_string())?
        {
            return Err(format!(
                "recorded failure memory '{id}' is no longer in scope '{}'",
                params.scope
            ));
        }
        storage
            .get_node(id)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| "recorded failure memory no longer exists".to_string())?
    } else {
        storage
            .get_all_nodes_in_scope(&params.scope, params.scan_limit, 0)
            .map_err(|e| e.to_string())?
            .into_iter()
            .find(super::super::backfill::looks_like_failure)
            .ok_or_else(|| {
                "no failure-like memory remains in the recorded scope; the walk cannot be replayed"
                    .to_string()
            })?
    };

    let mut failure_entities = extract_entities(&failure_node.content, &failure_node.tags);
    failure_entities.sort();
    failure_entities.dedup();
    let failure = FailureEvent {
        id: failure_node.id.clone(),
        content: failure_node.content.clone(),
        entities: failure_entities.clone(),
        tags: failure_node.tags.clone(),
        prediction_error: if super::super::backfill::looks_like_failure(&failure_node) {
            0.9_f32
        } else {
            0.3_f32
        },
        manual: params.manual,
    };

    let all = storage
        .get_all_nodes_in_scope(&params.scope, params.scan_limit, 0)
        .map_err(|e| e.to_string())?;
    let supersession: HashMap<String, String> = storage
        .supersession_pairs()
        .map_err(|e| e.to_string())?
        .into_iter()
        .collect();
    let candidates = assemble_walk_candidates(
        &failure_node.id,
        failure_node.created_at,
        &all,
        &supersession,
    );

    // 3. Apply the edge-only `remove_edge` filter for the counterfactual run:
    // When `source->target` is given, remove ONLY the directed edge from `source`
    // (never deleting an unrelated `target` node from the candidate pool!).
    let (edge_source, edge_target) = match remove_edge.map(|edge| edge.split_once("->")) {
        Some(Some((source, target))) => (
            Some(source.trim().to_string()),
            Some(target.trim().to_string()),
        ),
        _ => (None, None),
    };
    let filter_matches = |candidate: &BackfillCandidate| -> bool {
        match (&edge_source, &edge_target) {
            (Some(source), Some(target)) => {
                // Directed edge removal: match only when this candidate is the directed edge's
                // non-failure endpoint connected to `target` (never drop both endpoints).
                if target == &failure_node.id {
                    &candidate.id == source
                } else if source == &failure_node.id {
                    &candidate.id == target
                } else {
                    &candidate.id == source
                        && candidate.via_supersession_of.as_deref() == Some(target.as_str())
                }
            }
            _ => candidate.id == remove_edge.unwrap_or_default().trim(),
        }
    };
    let removed_candidate_ids: Vec<String> = candidates
        .iter()
        .filter(|c| filter_matches(c))
        .map(|c| c.id.clone())
        .collect();
    let ablated_candidates: Vec<BackfillCandidate> = candidates
        .iter()
        .filter(|c| !filter_matches(c))
        .cloned()
        .collect();

    let backfill = RetroactiveBackfill {
        lookback_days: params.lookback_days,
        ..RetroactiveBackfill::new()
    };
    let baseline = backfill.run_trail(&failure, &candidates, &[]);
    let ablated = backfill.run_trail(&failure, &ablated_candidates, &[]);
    if baseline.failure_id != ablated.failure_id || baseline.failure_id != failure_node.id {
        return Err("walk replay invariant violated: runs evaluated different failures".into());
    }

    let baseline_summary = walk_verdict_summary(&baseline);
    let ablated_summary = walk_verdict_summary(&ablated);
    let verdict_changed = baseline_summary.get("triggered") != ablated_summary.get("triggered")
        || baseline_summary.get("causeIds") != ablated_summary.get("causeIds");
    let filter_applied = remove_edge.is_some_and(|edge| !edge.trim().is_empty());

    Ok(json!({
        "action": "replay",
        "kind": "walk",
        "schema": WALK_RECEIPT_SCHEMA_V1,
        "receiptId": walk.receipt_id,
        "digest": walk.digest,
        "params": walk.params,
        "recordedEngineVersion": walk.engine_version,
        "replayMode": "preview",
        "promoteRecordedButNotApplied": params.promote_recorded,
        "ignoredRecordedFields": ["promote", "git_repo", "worked_in", "broke_in", "why_not"],
        "failure": {
            "id": failure_node.id,
            "contentPreview": failure_node.content.chars().take(160).collect::<String>(),
            "entities": failure_entities,
        },
        "lookbackDays": params.lookback_days,
        "scanLimit": params.scan_limit,
        "candidateCount": candidates.len(),
        "filter": {
            "removeEdge": remove_edge,
            "removedCandidateIds": removed_candidate_ids,
            "applied": filter_applied,
        },
        "verdict": baseline_summary,
        "verdictDelta": {
            "filterApplied": filter_applied,
            "verdictChanged": verdict_changed,
            "baseline": baseline_summary,
            "ablated": ablated_summary,
            "note": "Verdict delta compares candidate rankings between the unfiltered and filtered re-runs on the current store. It is evidence about the ranking, not a causal claim.",
        },
        "claimBoundary": WALK_RECEIPT_CLAIM_BOUNDARY,
    }))
}
