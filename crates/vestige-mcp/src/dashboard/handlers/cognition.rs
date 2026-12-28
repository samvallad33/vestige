use super::*;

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
pub(super) fn retention_bucket_idx(strength: f64) -> usize {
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
