use super::{
    ActiveForgettingSystem, BTreeMap, DateTime, HashMap, HashSet, KnowledgeNode, Params, Query,
    RankRequest, Session, Storage, Turn, TurnLink, Utc, Value, rank,
};

pub fn rank_nodes_lexical_scoped(
    storage: &Storage,
    scope: Option<&str>,
    include_superseded: bool,
    valid_at: Option<DateTime<Utc>>,
    query: &str,
    top_k: usize,
) -> Vec<(String, f32)> {
    let mut nodes = match scope {
        Some(sc) => storage
            .get_all_nodes_in_scope(sc, i32::MAX, 0)
            .unwrap_or_default(),
        None => storage.get_all_nodes(i32::MAX, 0).unwrap_or_default(),
    };
    if nodes.is_empty() || query.trim().is_empty() {
        return Vec::new();
    }
    if !include_superseded && let Ok(retired) = storage.superseded_node_ids() {
        nodes.retain(|n| !retired.contains(&n.id));
    }
    if let Some(check_ts) = valid_at {
        nodes.retain(|n| {
            n.valid_from.is_none_or(|t| t <= check_ts) && n.valid_until.is_none_or(|t| t > check_ts)
        });
        return if nodes.is_empty() {
            Vec::new()
        } else {
            rank_loaded_nodes_total_recall(storage, &nodes, query, top_k)
        };
    }
    let (active_nodes, inactive_nodes): (Vec<KnowledgeNode>, Vec<KnowledgeNode>) = nodes
        .into_iter()
        .partition(KnowledgeNode::is_currently_valid);
    let mut out = if active_nodes.is_empty() {
        Vec::new()
    } else {
        rank_loaded_nodes_total_recall(storage, &active_nodes, query, top_k)
    };
    if out.len() < top_k && !inactive_nodes.is_empty() {
        let rem = top_k - out.len();
        let min_active = out.iter().map(|&(_, sc)| sc).fold(f32::INFINITY, f32::min);
        let cap = if min_active.is_finite() {
            (min_active * 0.5).max(1e-6)
        } else {
            0.01
        };
        let expired_hits = rank_loaded_nodes_total_recall(storage, &inactive_nodes, query, rem);
        let max_exp = expired_hits
            .iter()
            .map(|&(_, sc)| sc)
            .fold(0.0f32, f32::max)
            .max(1.0);
        for (id, sc) in expired_hits {
            if out.len() >= top_k {
                break;
            }
            out.push((id, ((sc / max_exp) * cap * 0.5).max(1e-7)));
        }
    }
    out
}

pub(crate) fn rank_loaded_nodes_total_recall(
    storage: &Storage,
    raw_nodes: &[KnowledgeNode],
    query: &str,
    top_k: usize,
) -> Vec<(String, f32)> {
    let receipts = storage.salience_receipts().unwrap_or_default();
    rank_loaded_nodes_preloaded(raw_nodes, None, &receipts, Some(storage), query, top_k)
}

pub(super) fn active_receipt_pairs(receipts: &[Value]) -> Vec<(&Value, &str, &str)> {
    let undone: HashSet<&str> = receipts
        .iter()
        .filter_map(|row| {
            row.get("undo_of")
                .and_then(Value::as_str)
                .filter(|id| !id.is_empty())
        })
        .collect();
    receipts
        .iter()
        .filter_map(|row| {
            if row.get("undo_of").is_some_and(|v| !v.is_null()) {
                return None;
            }
            if row
                .get("receipt_id")
                .and_then(Value::as_str)
                .is_some_and(|id| undone.contains(id))
            {
                return None;
            }
            let mem = row.get("memory_id").and_then(Value::as_str).unwrap_or("");
            let trig = row.get("trigger_id").and_then(Value::as_str).unwrap_or("");
            (!mem.is_empty() && !trig.is_empty() && mem != trig).then_some((row, trig, mem))
        })
        .collect()
}

pub(crate) fn rank_loaded_nodes_preloaded(
    raw_nodes: &[KnowledgeNode],
    preloaded_links: Option<&HashMap<String, Vec<TurnLink>>>,
    receipts: &[Value],
    storage_fallback: Option<&Storage>,
    query: &str,
    top_k: usize,
) -> Vec<(String, f32)> {
    if raw_nodes.is_empty() || query.trim().is_empty() {
        return Vec::new();
    }
    let mut nodes: Vec<&KnowledgeNode> = raw_nodes.iter().collect();
    nodes.sort_by(|a, b| a.created_at.cmp(&b.created_at).then(a.id.cmp(&b.id)));
    let forgetting = ActiveForgettingSystem::default();
    let penalty_by_id: HashMap<&str, f32> = nodes
        .iter()
        .filter(|n| n.suppression_count > 0)
        .map(|n| {
            #[allow(
                clippy::cast_possible_truncation,
                reason = "retrieval penalty is bounded in [0, 1]"
            )]
            let p = forgetting.retrieval_penalty(n.suppression_count) as f32;
            (n.id.as_str(), p)
        })
        .collect();

    let mut links_of: HashMap<String, Vec<TurnLink>> = HashMap::new();
    let mut tag_members: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for node in &nodes {
        if let Some(pre) = preloaded_links {
            if let Some(conns) = pre.get(&node.id)
                && !conns.is_empty()
            {
                links_of.insert(node.id.clone(), conns.clone());
            }
        } else if let Some(storage) = storage_fallback
            && let Ok(conns) = storage.get_connections_for_memory(&node.id)
        {
            for edge in conns {
                let other = if edge.source_id == node.id {
                    edge.target_id
                } else if edge.target_id == node.id {
                    edge.source_id
                } else {
                    continue;
                };
                if !other.is_empty() && other != node.id {
                    links_of.entry(node.id.clone()).or_default().push(TurnLink {
                        kind: edge.link_type,
                        to: other,
                        degree: 2,
                    });
                }
            }
        }
        for tag in &node.tags {
            if tag.contains(':') {
                tag_members
                    .entry(tag.as_str())
                    .or_default()
                    .push(node.id.as_str());
            }
        }
    }
    for (_, trigger, memory) in active_receipt_pairs(receipts) {
        links_of
            .entry(trigger.to_string())
            .or_default()
            .push(TurnLink {
                kind: "backfill".into(),
                to: memory.to_string(),
                degree: 2,
            });
    }
    for ids in tag_members.values_mut() {
        ids.sort_unstable();
        ids.dedup();
        if let [canonical, rest @ ..] = ids.as_slice()
            && !rest.is_empty()
        {
            let degree = u32::try_from(ids.len()).unwrap_or(u32::MAX);
            for &id in rest {
                links_of.entry(id.to_string()).or_default().push(TurnLink {
                    kind: "tag".into(),
                    to: (*canonical).to_string(),
                    degree,
                });
            }
        }
    }

    let mut by_day: BTreeMap<String, (i64, String, Vec<Turn>)> = BTreeMap::new();
    for node in nodes {
        let day = node.created_at.format("%Y-%m-%d").to_string();
        let role = if node.tags.iter().any(|t| t == "assistant" || t == "system") {
            "assistant".to_string()
        } else if let Some(person) = node.tags.iter().find_map(|t| {
            t.strip_prefix("person:")
                .or_else(|| t.strip_prefix("speaker:"))
                .filter(|s| !s.trim().is_empty())
        }) {
            person.trim().to_string()
        } else {
            "user".to_string()
        };
        let entry = by_day.entry(day).or_insert_with(|| {
            (
                node.created_at.timestamp(),
                node.created_at.to_rfc3339(),
                Vec::new(),
            )
        });
        entry.2.push(Turn {
            id: node.id.clone(),
            role,
            content: format!("{} {}", node.content, node.tags.join(" ")),
            links: links_of.remove(&node.id).unwrap_or_default(),
            #[allow(
                clippy::cast_possible_truncation,
                reason = "FSRS stability fits in f32"
            )]
            stability: node.stability as f32,
        });
    }
    let sessions = by_day
        .into_iter()
        .map(|(id, (timestamp, date, turns))| Session {
            id,
            date,
            timestamp,
            turns,
        })
        .collect();

    let resp = rank(&RankRequest {
        sessions,
        queries: vec![Query {
            text: query.to_string(),
            date: Utc::now().to_rfc3339(),
        }],
        top_k: top_k.max(1),
        params: Params::default(),
    });
    let Some(q_res) = resp.results.into_iter().next() else {
        return Vec::new();
    };
    let top_raw = q_res
        .turns
        .iter()
        .map(|h| h.score)
        .fold(0.0_f32, f32::max)
        .max(1e-4);
    let mut scored: Vec<(String, f32)> = q_res
        .turns
        .into_iter()
        .enumerate()
        .filter_map(|(rk, hit)| {
            if hit.score <= 0.0 {
                return None;
            }
            #[allow(clippy::cast_precision_loss, reason = "rank index fits in f32")]
            let rank_preserving = top_raw / (1.0 + 0.05 * (rk as f32));
            let mult = 1.0 - penalty_by_id.get(hit.id.as_str()).copied().unwrap_or(0.0);
            let adj = rank_preserving * mult;
            (adj > 0.0).then_some((hit.id, adj))
        })
        .collect();
    if !penalty_by_id.is_empty() {
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    }
    scored.truncate(top_k);
    scored
}
