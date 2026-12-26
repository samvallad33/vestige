use super::*;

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
pub(super) fn dedup_tool_error(message: String) -> (StatusCode, Json<Value>) {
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
pub(super) fn ratio_f32(num: usize, den: usize) -> f32 {
    num as f32 / den as f32
}

pub(super) fn round_trust(trust: f64) -> f64 {
    (trust * 100.0).round() / 100.0
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "json! moves or clones Value cleanly at call sites"
)]
pub(super) fn contradiction_pair_json(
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
    let all_conns = state.storage.get_all_connections().unwrap_or_default();
    let retired_or_closed = collect_retired_or_closed_ids(state.storage.as_ref(), &all_conns);
    let now = Utc::now();
    let memories: Vec<KnowledgeNode> = memories
        .into_iter()
        .filter(|m| is_node_live_for_conflict(m, &retired_or_closed, now))
        .collect();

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
