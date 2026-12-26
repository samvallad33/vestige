use super::*;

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

pub(super) fn parse_changelog_bound(
    raw: Option<&str>,
) -> Result<Option<DateTime<Utc>>, StatusCode> {
    match raw {
        Some(v) if !v.trim().is_empty() => DateTime::parse_from_rfc3339(v)
            .map(|dt| Some(dt.with_timezone(&Utc)))
            .map_err(|_| StatusCode::BAD_REQUEST),
        _ => Ok(None),
    }
}

pub(super) fn dream_changelog_event(dream: &DreamHistoryRecord) -> Value {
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

pub(super) fn connection_changelog_event(conn: &ConnectionRecord) -> Value {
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
    let (status, strata_verified, integrity_error) =
        if crate::strata_memory::is_strata_backend(state.storage.as_ref()) {
            let storage = Arc::clone(&state.storage);
            let check = tokio::task::spawn_blocking(move || {
                crate::strata_memory::verify_log(storage.as_ref())
            })
            .await
            .map_err(|err| ApiError::internal(&err))?;
            match check {
                Ok(_) => ("healthy", Some(true), Value::Null),
                Err(err) => {
                    let lower = err.to_ascii_lowercase();
                    let lvl = if lower.contains("busy") || lower.contains("lock") {
                        "degraded"
                    } else {
                        "critical"
                    };
                    (lvl, Some(false), Value::String(err))
                }
            }
        } else {
            ("healthy", None, Value::Null)
        };
    Ok(Json(json!({
        "status": status,
        "strataVerified": strata_verified,
        "integrityError": integrity_error,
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
pub(super) enum GraphSort {
    Recent,
    Connected,
}

impl GraphSort {
    pub(super) fn parse(raw: Option<&str>) -> Self {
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

pub(super) fn newest_node_id(storage: &Arc<Storage>) -> Result<String, ApiError> {
    storage
        .get_all_nodes(1, 0)
        .map_err(storage_error)?
        .first()
        .map(|n| n.id.clone())
        .ok_or_else(|| StatusCode::NOT_FOUND.into())
}

pub(super) fn default_center_id(
    storage: &Arc<Storage>,
    sort: GraphSort,
) -> Result<String, ApiError> {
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
