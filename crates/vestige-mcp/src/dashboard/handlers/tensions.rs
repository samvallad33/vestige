use super::{
    ApiError, AppState, ConnectionRecord, CrossProjectLearner, DateTime, HashMap, HashSet, Json,
    KnowledgeNode, MemoryForLearning, Ordering, PatternCategory, Reverse, State, Storage,
    TENSION_EDGES, Utc, Value, compute_trust, contradiction_pair_json, infer_project, json,
    storage_error,
};

pub(super) fn collect_retired_or_closed_ids(
    storage: &Storage,
    connections: &[ConnectionRecord],
) -> HashSet<String> {
    let mut retired = storage.superseded_node_ids().unwrap_or_default();
    for edge in connections {
        if edge.link_type == "supersedes" {
            retired.insert(edge.target_id.clone());
        } else if edge.link_type == "closed_by" || edge.link_type.starts_with("closed_by_") {
            retired.insert(edge.source_id.clone());
        } else if edge.link_type == "closes" {
            retired.insert(edge.target_id.clone());
        }
    }
    retired
}

pub(super) fn is_node_live_for_conflict(
    node: &KnowledgeNode,
    retired_or_closed: &HashSet<String>,
    now: DateTime<Utc>,
) -> bool {
    if retired_or_closed.contains(&node.id) || node.retention_strength <= 0.001 {
        return false;
    }
    if node.valid_until.is_some_and(|until| until <= now) {
        return false;
    }
    !node.tags.iter().any(|t| {
        matches!(
            t.trim().to_ascii_lowercase().as_str(),
            "suppressed" | "retired" | "closed" | "superseded"
        )
    })
}

pub(super) fn recorded_tension_pairs(
    state: &AppState,
    limit: usize,
) -> Result<Json<Value>, ApiError> {
    let all_connections = state.storage.get_all_connections().map_err(storage_error)?;
    let retired_or_closed = collect_retired_or_closed_ids(state.storage.as_ref(), &all_connections);
    let now = Utc::now();
    let mut recorded: Vec<_> = all_connections
        .into_iter()
        .filter(|e| {
            TENSION_EDGES.contains(&e.link_type.as_str())
                && e.source_id != e.target_id
                && !retired_or_closed.contains(&e.source_id)
                && !retired_or_closed.contains(&e.target_id)
        })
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
        if !is_node_live_for_conflict(&source, &retired_or_closed, now)
            || !is_node_live_for_conflict(&target, &retired_or_closed, now)
        {
            continue;
        }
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

pub(super) fn shared_keywords(a: &str, b: &str) -> String {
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
