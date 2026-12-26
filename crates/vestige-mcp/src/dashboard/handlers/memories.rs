use super::*;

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

pub(super) fn resolve_memory_handle(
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
    let deleted = state.storage.delete_node(&id).map_err(storage_error)?;

    if deleted {
        let _ = vestige_hook::rules::remove_memory_rules(state.storage.data_dir(), &id);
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
    let _ = vestige_hook::rules::remove_memory_rules(state.storage.data_dir(), &node.id);
    if node.id != id {
        let _ = vestige_hook::rules::remove_memory_rules(state.storage.data_dir(), &id);
    }

    // Estimate cascade size for the UX; capped at 100 so the number is
    // stable even on highly-connected nodes.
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
