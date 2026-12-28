use super::{
    Arc, BTreeMap, BTreeSet, ConnectionRecord, DiagHop, HashSet, Storage, Value, VecDeque,
    WALK_MAX_DEPTH, WHY_NOT_DIAG_DEPTH, first_trimmed, json, val_str,
};

pub(super) fn resolve_single_handle_in_scope(
    storage: &Storage,
    handle: &str,
    scope: &str,
) -> Option<String> {
    if storage.get_node(handle).ok().flatten().is_some() {
        return Some(handle.to_string());
    }
    let ids = storage.resolve_handle(handle).ids;
    ids.iter()
        .find(|id| storage.node_is_in_scope(id, scope).unwrap_or(false))
        .cloned()
        .or_else(|| ids.into_iter().next())
}

pub(super) fn constrained_backward_path(
    storage: &Storage,
    scope: &str,
    start: &str,
    expected: &str,
    edges: &[ConnectionRecord],
) -> Option<Vec<Value>> {
    let mut visited: HashSet<(String, bool)> = HashSet::from([(start.to_string(), false)]);
    let mut queue: VecDeque<(String, bool, u32, Vec<Value>)> =
        VecDeque::from([(start.to_string(), false, 0, Vec::new())]);

    while let Some((curr, touched_used, depth, path)) = queue.pop_front() {
        if curr == expected {
            return Some(path);
        }
        if depth >= WALK_MAX_DEPTH {
            continue;
        }
        for e in edges {
            let Some(next) = crate::tools::causal_walk::upstream_end(e, curr.as_str()) else {
                continue;
            };
            let is_touched = e.link_type == "touched";
            if (is_touched && touched_used)
                || (storage.get_node(next).ok().flatten().is_some()
                    && !storage.node_is_in_scope(next, scope).unwrap_or(false))
            {
                continue;
            }
            let next_touched = touched_used || is_touched;
            if visited.insert((next.to_string(), next_touched)) {
                let mut next_path = path.clone();
                next_path.push(json!({"from": curr, "to": next, "edge": e.link_type}));
                queue.push_back((next.to_string(), next_touched, depth + 1, next_path));
            }
        }
    }
    None
}

/// Unconstrained diagnostic BFS using canonical `vestige_core::causal::EDGE_RULES`
/// (`upstream_end` for forward-legal hops, plus reverse hops when `allow_reverse` is true)
/// to isolate the minimal algebraic obstruction when the constrained walk fails.
pub(super) fn unconstrained_diagnostic_path(
    start: &str,
    expected: &str,
    edges: &[ConnectionRecord],
    allow_reverse: bool,
) -> Option<Vec<DiagHop>> {
    // Each hop: (from, to, link_type, was_reversed)
    let mut adj: BTreeMap<&str, Vec<(&str, &str, bool)>> = BTreeMap::new();
    for e in edges {
        if e.source_id == e.target_id {
            continue;
        }
        let src_up = vestige_core::causal::upstream_end(
            &e.link_type,
            &e.source_id,
            &e.target_id,
            &e.source_id,
        );
        let tgt_up = vestige_core::causal::upstream_end(
            &e.link_type,
            &e.source_id,
            &e.target_id,
            &e.target_id,
        );
        if let Some(next) = src_up {
            adj.entry(e.source_id.as_str())
                .or_default()
                .push((next, e.link_type.as_str(), false));
        } else if allow_reverse {
            adj.entry(e.source_id.as_str()).or_default().push((
                e.target_id.as_str(),
                e.link_type.as_str(),
                true,
            ));
        }
        if let Some(next) = tgt_up {
            adj.entry(e.target_id.as_str())
                .or_default()
                .push((next, e.link_type.as_str(), false));
        } else if allow_reverse {
            adj.entry(e.target_id.as_str()).or_default().push((
                e.source_id.as_str(),
                e.link_type.as_str(),
                true,
            ));
        }
    }
    for neighbors in adj.values_mut() {
        neighbors.sort_unstable();
        neighbors.dedup();
    }

    let mut visited: BTreeSet<String> = BTreeSet::new();
    let mut queue: VecDeque<(String, Vec<DiagHop>)> = VecDeque::new();
    visited.insert(start.to_string());
    queue.push_back((start.to_string(), Vec::new()));

    while let Some((curr, path)) = queue.pop_front() {
        if curr == expected {
            return Some(path);
        }
        if u32::try_from(path.len()).unwrap_or(u32::MAX) >= WHY_NOT_DIAG_DEPTH {
            continue;
        }
        if let Some(neighbors) = adj.get(curr.as_str()) {
            for &(next, kind, rev) in neighbors {
                if visited.insert(next.to_string()) {
                    let mut next_path = path.clone();
                    next_path.push((curr.clone(), next.to_string(), kind.to_string(), rev));
                    queue.push_back((next.to_string(), next_path));
                }
            }
        }
    }
    None
}

pub(super) fn why_not_resp(code: &str, extra: Value) -> Value {
    let mut base = json!({
        "tool": "causal_walk",
        "action": "why_not",
        "obstruction_code": code,
    });
    if let (Some(dst), Value::Object(src)) = (base.as_object_mut(), extra) {
        dst.extend(src);
    }
    base
}

#[allow(
    clippy::unused_async,
    reason = "MCP tool entrypoint keeps async signature for uniform dispatch"
)]
pub async fn execute_why_not(storage: &Arc<Storage>, args: Option<Value>) -> Result<Value, String> {
    let raw = args.unwrap_or_else(|| json!({}));
    let scope = val_str(&raw, "scope", "user");
    let from_raw = first_trimmed(&raw, &["from_handle", "fromHandle", "node_id", "nodeId"])
        .ok_or_else(|| {
            "causal_walk action='why_not' requires `from_handle` (or `node_id`) and `expected_id`"
                .to_string()
        })?;
    let expected_raw = first_trimmed(&raw, &["expected_id", "expectedId"])
        .ok_or_else(|| "causal_walk action='why_not' requires `expected_id`".to_string())?;

    let Some(start_id) = resolve_single_handle_in_scope(storage.as_ref(), from_raw, scope) else {
        return Ok(why_not_resp(
            "MISSING_START_NODE",
            json!({
                "why_not_reason": vestige_core::causal::WhyNotReason::NodeMissingOrOutOfScope,
                "from_handle": from_raw,
            "expected_id": expected_raw,
            "detail": format!("Start handle `{from_raw}` does not resolve to any recorded Strata node."), }),
        ));
    };
    let Some(expected_id) = resolve_single_handle_in_scope(storage.as_ref(), expected_raw, scope)
    else {
        return Ok(why_not_resp(
            "MISSING_EXPECTED_NODE",
            json!({
                "why_not_reason": vestige_core::causal::WhyNotReason::NodeMissingOrOutOfScope,
                "from_id": start_id,
            "expected_id": expected_raw,
            "detail": format!("Expected handle `{expected_raw}` does not exist in Strata (never ingested or wrong handle)."),
            "remedy": "Ingest the commit/memory via remember(action='save') or session(action='codebase', params={'action':'ingest_repo', ...}).", }),
        ));
    };

    let start_node = storage
        .get_node(&start_id)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("start node `{start_id}` disappeared"))?;
    let expected_node = storage
        .get_node(&expected_id)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("expected node `{expected_id}` disappeared"))?;

    let start_in_scope = storage
        .node_is_in_scope(&start_id, scope)
        .map_err(|e| e.to_string())?;
    let in_walk_scope = storage
        .node_is_in_scope(&expected_id, scope)
        .map_err(|e| e.to_string())?;
    if !start_in_scope || !in_walk_scope {
        return Ok(why_not_resp(
            "SCOPE_MISMATCH",
            json!({
                "why_not_reason": vestige_core::causal::WhyNotReason::NodeMissingOrOutOfScope,
                "from_id": start_id,
            "expected_id": expected_id,
            "walk_scope": scope,
            "detail": format!("Start node `{start_id}` or expected node `{expected_id}` is outside walk scope `{scope}` (cross-scope traversal is strictly disabled)."),
            "remedy": "Re-run causal_walk with the matching scope where both nodes were recorded.", }),
        ));
    }

    // Tier 2: Bitemporal validity check (`valid_until <= now`).
    let now = chrono::Utc::now();
    if expected_node.valid_until.is_some_and(|vu| vu <= now) {
        return Ok(json!({
            "tool": "causal_walk",
            "action": "why_not",
            "why_not_reason": vestige_core::causal::WhyNotReason::TemporallyInvalidAtT,
            "obstruction_code": "TEMPORALLY_INVALID_AT_T",
            "from_id": start_id,
            "expected_id": expected_id,
            "valid_until": expected_node.valid_until.map(|t| t.to_rfc3339()),
            "detail": format!("Expected node `{expected_id}` expired before the query instant."),
        }));
    }

    let edges = storage
        .get_all_connections()
        .map_err(|e| format!("failed to load edges: {e}"))?;

    if let Some(path) =
        constrained_backward_path(storage.as_ref(), scope, &start_id, &expected_id, &edges)
    {
        return Ok(why_not_resp(
            "ALREADY_REACHED",
            json!({
                "why_not_reason": vestige_core::causal::WhyNotReason::Reached,
                "from_id": start_id,
            "expected_id": expected_id,
            "hops": path.len(),
            "path": path,
            "detail": "No obstruction — expected_id IS reachable under standard causal_walk constraints.", }),
        ));
    }

    // Tier 3: Check if superseded or suppressed before edge obstructions.
    let superseder = edges
        .iter()
        .find(|e| e.link_type == "supersedes" && e.target_id == expected_id)
        .map(|e| e.source_id.clone());
    let is_suppressed = expected_node.tags.iter().any(|t| t == "suppressed");
    if superseder.is_some() || is_suppressed {
        return Ok(json!({
            "tool": "causal_walk",
            "action": "why_not",
            "why_not_reason": vestige_core::causal::WhyNotReason::SuppressedOrSuperseded,
            "obstruction_code": if superseder.is_some() { "SUPERSEDED_NODE" } else { "SUPPRESSED_NODE" },
            "from_id": start_id,
            "expected_id": expected_id,
            "superseded_by": superseder,
            "suppressed": is_suppressed,
            "detail": format!("Expected node `{expected_id}` is superseded or suppressed."),
        }));
    }

    if let Some(diag_path) = unconstrained_diagnostic_path(&start_id, &expected_id, &edges, false) {
        let touched_hops: Vec<&DiagHop> = diag_path
            .iter()
            .filter(|(_, _, kind, _)| kind == "touched")
            .collect();
        let path_json: Vec<Value> = diag_path
            .iter()
            .map(|(u, v, k, _)| json!({"from": u, "to": v, "edge": k}))
            .collect();

        if touched_hops.len() >= 2
            && let Some(cut) = touched_hops.get(1)
        {
            return Ok(why_not_resp(
                "TOUCHED_EDGE_CAP_OBSTRUCTION",
                json!({
                    "why_not_reason": vestige_core::causal::WhyNotReason::DirectionReversedObstruction,
                    "from_id": start_id,
                "expected_id": expected_id,
                "superseded_by": superseder,
                "touched_edges_on_path": touched_hops.len(),
                "blocking_cut_edge": { "from": cut.0, "to": cut.1, "edge": cut.2 },
                "unconstrained_path": path_json,
                "detail": format!(
                    "Path from `{start_id}` to `{expected_id}` crosses {} `touched` edges; causal_walk allows at most 1 `touched` edge per path (blocked at `{} --touched--> {}`).",
                    touched_hops.len(), cut.0, cut.1
                ),
                "remedy": format!(
                    "Promote the blocking co-touch into lineage: curate(action='link', source_id='{}', target_id='{}', link_type='derived_from')",
                    cut.0, cut.1
                ), }),
            ));
        }
        if u32::try_from(diag_path.len()).unwrap_or(u32::MAX) > WALK_MAX_DEPTH {
            return Ok(why_not_resp(
                "DEPTH_BOUND_OBSTRUCTION",
                json!({
                    "why_not_reason": vestige_core::causal::WhyNotReason::CutByRankCap,
                    "from_id": start_id,
                "expected_id": expected_id,
                "required_depth": diag_path.len(),
                "max_depth": WALK_MAX_DEPTH,
                "unconstrained_path": path_json,
                "detail": format!(
                    "Valid lineage path exists at depth {}, exceeding MAX_DEPTH ({WALK_MAX_DEPTH}).",
                    diag_path.len()
                ), }),
            ));
        }
    }

    if let Some(rev_path) = unconstrained_diagnostic_path(&start_id, &expected_id, &edges, true) {
        let path_json: Vec<Value> = rev_path
            .iter()
            .map(|(u, v, k, rev)| json!({"from": u, "to": v, "edge": k, "reversed": rev}))
            .collect();
        return Ok(why_not_resp(
            "DIRECTION_REVERSED_OBSTRUCTION",
            json!({
                "why_not_reason": vestige_core::causal::WhyNotReason::DirectionReversedObstruction,
                "from_id": start_id,
            "expected_id": expected_id,
            "superseded_by": superseder,
            "undirected_path": path_json,
            "detail": format!(
                "`{expected_id}` is connected to `{start_id}` only by traversing forward/downstream edges (it is downstream or sibling, not an upstream causal ancestor)."
            ),
            "remedy": "Use causal_walk(action='fence') for forward traversal, or verify edge direction (`derived_from` points from child -> parent).", }),
        ));
    }

    if let Some(sup_id) = superseder {
        return Ok(why_not_resp(
            "SUPERSEDED_NODE",
            json!({
                "why_not_reason": vestige_core::causal::WhyNotReason::SuppressedOrSuperseded,
                "from_id": start_id,
            "expected_id": expected_id,
            "superseded_by": sup_id,
            "detail": format!("`{expected_id}` has no path from `{start_id}` and was superseded by `{sup_id}`."), }),
        ));
    }

    let start_tags: HashSet<&str> = start_node.tags.iter().map(String::as_str).collect();
    let shared_anchors: Vec<&str> = expected_node
        .tags
        .iter()
        .map(String::as_str)
        .filter(|t| start_tags.contains(t))
        .collect();

    Ok(why_not_resp(
        "DISCONNECTED_COMPONENT",
        json!({
            "why_not_reason": vestige_core::causal::WhyNotReason::DisconnectedComponent,
            "from_id": start_id,
        "expected_id": expected_id,
        "shared_exact_tags": shared_anchors,
        "detail": format!(
            "No graph path (directed or undirected, within depth {WHY_NOT_DIAG_DEPTH}) connects `{start_id}` and `{expected_id}` in Strata."
        ),
        "remedy": format!(
            "Record the exact causal edge with curate(action='link', source_id='{start_id}', target_id='{expected_id}', link_type='derived_from')."
        ), }),
    ))
}
