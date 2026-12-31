//! Forward blast-radius projection for `retrotrace(action="blast" | direction="forward")`.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

use serde_json::{Value, json};
use vestige_core::Storage;

use super::normalize_path;

/// Given target files, symbols, or handles, walks forward up to 2 hops over recorded
/// causal edges to surface downstream incidents, owner directives, and contracts before editing.
pub(crate) fn execute_forward_blast(storage: &Arc<Storage>, args: Option<&Value>) -> Value {
    let scope = args
        .and_then(|a| a.get("scope"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("user");

    let mut seed_handles: Vec<String> = Vec::new();
    if let Some(obj) = args.and_then(Value::as_object) {
        for key in [
            "from_handle",
            "fromHandle",
            "node_id",
            "nodeId",
            "symbol",
            "target",
        ] {
            if let Some(s) = obj
                .get(key)
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                seed_handles.push(s.to_string());
                if matches!(key, "from_handle" | "fromHandle" | "target")
                    && !s.contains(':')
                    && !s.chars().any(char::is_whitespace)
                    && (s.contains('/') || s.contains('\\') || s.contains('.'))
                {
                    let stripped = s.split('#').next().unwrap_or(s);
                    let no_line = strip_trailing_line(stripped);
                    let norm = normalize_path(no_line);
                    if !norm.is_empty() {
                        seed_handles.push(format!("file:{norm}"));
                    }
                }
            }
        }
        if let Some(f) = obj
            .get("file")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let stripped = f.split('#').next().unwrap_or(f);
            let no_line = strip_trailing_line(stripped);
            let norm = normalize_path(no_line);
            if !norm.is_empty() {
                seed_handles.push(format!("file:{norm}"));
            }
        }
        for key in ["files", "targets"] {
            if let Some(arr) = obj.get(key).and_then(Value::as_array) {
                for f in arr.iter().filter_map(Value::as_str) {
                    let stripped = f.split('#').next().unwrap_or(f);
                    let no_line = strip_trailing_line(stripped);
                    let norm = normalize_path(no_line);
                    if !norm.is_empty() {
                        seed_handles.push(format!("file:{norm}"));
                    }
                }
            }
        }
    }

    let mut seed_ids: BTreeSet<String> = BTreeSet::new();
    for h in &seed_handles {
        let res = storage.resolve_handle(h);
        for id in res.ids {
            match storage.node_is_in_scope(&id, scope) {
                Ok(true) => {
                    seed_ids.insert(id);
                }
                Ok(false) => {}
                Err(error) => {
                    tracing::debug!(%error, id, scope, "blast seed scope check skipped");
                }
            }
        }
    }

    let mut visited: BTreeMap<String, u32> = BTreeMap::new();
    let mut queue: VecDeque<(String, u32)> = VecDeque::new();
    for id in &seed_ids {
        visited.insert(id.clone(), 0);
        queue.push_back((id.clone(), 0));
    }

    let mut forward_edges: Vec<Value> = Vec::new();
    while let Some((curr, depth)) = queue.pop_front() {
        if depth >= 2 {
            continue;
        }
        let conns = match storage.get_connections_for_memory(&curr) {
            Ok(c) => c,
            Err(error) => {
                tracing::debug!(%error, id = curr, "blast edge read skipped");
                continue;
            }
        };
        for c in conns {
            // Forward direction: nodes that depend on or derive from `curr`.
            let downstream = if c.target_id == curr
                && matches!(
                    c.link_type.as_str(),
                    "derived_from" | "evidence_of" | "corrects" | "closed_by"
                ) {
                &c.source_id
            } else if c.source_id == curr && c.link_type == "touched" && depth == 0 {
                &c.target_id
            } else {
                continue;
            };
            let in_sc = match storage.node_is_in_scope(downstream, scope) {
                Ok(v) => v,
                Err(error) => {
                    tracing::debug!(%error, id = downstream, scope, "blast edge scope check skipped");
                    false
                }
            };
            if !in_sc {
                continue;
            }
            forward_edges.push(json!({
                "from": curr,
                "to": downstream,
                "link_type": c.link_type,
                "depth": depth + 1,
            }));
            if !visited.contains_key(downstream) && visited.len() < 40 {
                visited.insert(downstream.clone(), depth + 1);
                queue.push_back((downstream.clone(), depth + 1));
            }
        }
    }

    let mut incidents = Vec::new();
    let mut directives = Vec::new();
    let mut contracts = Vec::new();
    let mut downstream_nodes = Vec::new();

    for (id, depth) in &visited {
        let node = match storage.get_node(id) {
            Ok(Some(n)) => n,
            Ok(None) => continue,
            Err(error) => {
                tracing::debug!(%error, id, "blast node read skipped");
                continue;
            }
        };
        if node.suppression_count > 0 || !node.is_currently_valid() {
            continue;
        }
        let preview: String = node.content.chars().take(180).collect();
        let entry = json!({
            "id": node.id,
            "depth": depth,
            "node_type": node.node_type,
            "tags": node.tags,
            "preview": preview,
        });
        if node
            .tags
            .iter()
            .any(|t| matches!(t.as_str(), "incident" | "postmortem" | "bug" | "regression"))
        {
            incidents.push(entry.clone());
        }
        if node
            .tags
            .iter()
            .any(|t| t == "owner-directive" || t == "pinned")
        {
            directives.push(entry.clone());
        }
        if node
            .tags
            .iter()
            .any(|t| t == "contract" || t == "invariant" || t == "has:decision-why")
        {
            contracts.push(entry.clone());
        }
        downstream_nodes.push(entry);
    }

    if seed_ids.is_empty() {
        return json!({
            "action": "blast",
            "direction": "forward",
            "status": "unresolved",
            "scope": scope,
            "seed_handles": seed_handles,
            "risk_tier": "unknown",
            "counts": {
                "total_affected": 0,
                "incidents": 0,
                "owner_directives": 0,
                "contracts": 0,
            },
            "incidents": [],
            "owner_directives": [],
            "contracts": [],
            "downstream": [],
            "edges": [],
        });
    }

    let risk_tier = if !incidents.is_empty() || !directives.is_empty() {
        "high"
    } else if !contracts.is_empty() || downstream_nodes.len() >= 5 {
        "medium"
    } else {
        "low"
    };

    json!({
        "action": "blast",
        "direction": "forward",
        "status": "ok",
        "scope": scope,
        "seed_handles": seed_handles,
        "risk_tier": risk_tier,
        "counts": {
            "total_affected": downstream_nodes.len(),
            "incidents": incidents.len(),
            "owner_directives": directives.len(),
            "contracts": contracts.len(),
        },
        "incidents": incidents,
        "owner_directives": directives,
        "contracts": contracts,
        "downstream": downstream_nodes,
        "edges": forward_edges,
    })
}

fn strip_trailing_line(raw: &str) -> &str {
    if let Some((head, tail)) = raw.rsplit_once(':')
        && !head.is_empty()
        && tail
            .chars()
            .all(|c| c.is_ascii_digit() || c == '-' || c == ':')
    {
        head
    } else {
        raw
    }
}
