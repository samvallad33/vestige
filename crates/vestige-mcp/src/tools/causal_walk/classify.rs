use super::{
    Arc, Args, BTreeMap, BTreeSet, CO_TOUCH, ConnectionRecord, HashSet, HeldEdge, Hop, Identity,
    Ranking, Reached, Reverse, Storage, Value, identities_of, json, locator_of,
};

#[derive(Default)]
pub(super) struct NotFollowed {
    pub(super) edges: usize,
    pub(super) memories: usize,
    pub(super) shared: Vec<(Identity, usize, usize)>,
    pub(super) no_counted_identity: usize,
    pub(super) held: Vec<HeldLead>,
}

pub(super) struct HeldLead {
    pub(super) upstream: String,
    pub(super) from: String,
    pub(super) from_depth: u32,
    pub(super) shared: Vec<(Identity, usize)>,
}

pub(super) fn held_leads(
    held: &BTreeSet<HeldEdge>,
    held_shared: &[BTreeSet<Identity>],
    ranking: &Ranking,
    nodes: &[Reached],
    cap: usize,
) -> Vec<HeldLead> {
    let depth_of: BTreeMap<&str, u32> = nodes
        .iter()
        .map(|node| (node.id.as_str(), node.depth))
        .collect();
    let mut best: BTreeMap<&str, HeldLead> = BTreeMap::new();
    for (edge, shared) in held.iter().zip(held_shared) {
        let Some(&from_depth) = depth_of.get(edge.from.as_str()) else {
            continue;
        };
        let mut shared: Vec<(Identity, usize)> = shared
            .iter()
            .filter(|identity| !ranking.is_hub(identity))
            .map(|identity| (identity.clone(), ranking.carried_by(identity)))
            .collect();
        shared.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        let candidate = HeldLead {
            upstream: edge.upstream.clone(),
            from: edge.from.clone(),
            from_depth,
            shared,
        };
        let better = match best.get(edge.upstream.as_str()) {
            None => true,
            Some(current) => {
                (
                    candidate.from_depth,
                    Reverse(candidate.shared.len()),
                    &candidate.from,
                ) < (
                    current.from_depth,
                    Reverse(current.shared.len()),
                    &current.from,
                )
            }
        };
        if better {
            best.insert(edge.upstream.as_str(), candidate);
        }
    }
    let mut out: Vec<HeldLead> = best.into_values().collect();
    out.sort_by(|a, b| {
        (a.from_depth, Reverse(a.shared.len()), &a.upstream).cmp(&(
            b.from_depth,
            Reverse(b.shared.len()),
            &b.upstream,
        ))
    });
    out.truncate(cap);
    out
}

pub(super) fn shared_on(
    storage: &Arc<Storage>,
    held: &BTreeSet<HeldEdge>,
) -> Vec<BTreeSet<Identity>> {
    let mut identities: BTreeMap<&str, BTreeSet<Identity>> = BTreeMap::new();
    for id in held
        .iter()
        .flat_map(|edge| [edge.upstream.as_str(), edge.from.as_str()])
    {
        identities
            .entry(id)
            .or_insert_with(|| identities_of(storage, id).unwrap_or_default());
    }
    held.iter()
        .map(|edge| {
            match (
                identities.get(edge.upstream.as_str()),
                identities.get(edge.from.as_str()),
            ) {
                (Some(upstream), Some(from)) => upstream.intersection(from).cloned().collect(),
                _ => BTreeSet::new(),
            }
        })
        .collect()
}

pub(super) fn describe_not_followed(
    held: &BTreeSet<HeldEdge>,
    held_shared: &[BTreeSet<Identity>],
    ranking: &Ranking,
) -> NotFollowed {
    let mut on: BTreeMap<&Identity, usize> = BTreeMap::new();
    let mut no_counted_identity = 0usize;
    for shared in held_shared {
        let mut any = false;
        for identity in shared.iter().filter(|identity| !ranking.is_hub(identity)) {
            *on.entry(identity).or_insert(0) += 1;
            any = true;
        }
        if !any {
            no_counted_identity += 1;
        }
    }
    let mut shared: Vec<(Identity, usize, usize)> = on
        .into_iter()
        .map(|(identity, edges)| (identity.clone(), ranking.carried_by(identity), edges))
        .collect();
    shared.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
    NotFollowed {
        edges: held.len(),
        memories: held
            .iter()
            .map(|edge| edge.upstream.as_str())
            .collect::<BTreeSet<_>>()
            .len(),
        shared,
        no_counted_identity,
        held: Vec::new(),
    }
}

pub(super) struct StartRow {
    pub(super) index: Option<usize>,
    pub(super) kind: &'static str,
    pub(super) label: String,
    pub(super) node_id: Option<String>,
    pub(super) status: &'static str,
    pub(super) reason: Option<String>,
    pub(super) locator: Option<PathLoc>,
}

#[derive(Clone)]
pub(super) struct PathLoc {
    pub(super) path: String,
    pub(super) line: Option<u32>,
}

impl StartRow {
    pub(super) fn json(&self) -> Value {
        json!({
            "index": self.index,
            "kind": self.kind,
            "label": self.label,
            "node_id": self.node_id,
            "status": self.status,
            "reason": self.reason,
        })
    }
}

pub(super) struct WalkOut {
    pub(super) promote_requested: bool,
    pub(super) starts: Vec<String>,
    pub(super) rows: Vec<StartRow>,
    pub(super) nodes: Vec<Reached>,
    pub(super) causes: Vec<Reached>,
    pub(super) ranking: Ranking,
    pub(super) not_followed: NotFollowed,
    pub(super) truncated: bool,
    pub(super) node_cap: usize,
    pub(super) needs_report: Option<Value>,
    pub(super) structure: BTreeMap<String, Value>,
    pub(super) upstream_note: Option<String>,
    pub(super) range: Option<Value>,
    pub(super) ancestry_note: Option<String>,
    pub(super) structural_rank: bool,
}

pub(super) fn start_rows(args: &Args) -> Vec<StartRow> {
    let mut rows = Vec::new();
    for handle in [
        &args.node_id,
        &args.node,
        &args.logged_write,
        &args.from_handle,
    ] {
        if let Some(id) = nonempty(handle.as_deref()) {
            rows.push(StartRow {
                index: None,
                kind: "logged_write",
                label: format!("logged_write {id}"),
                node_id: Some(id),
                status: "pending",
                reason: None,
                locator: None,
            });
        }
    }
    for (index, point) in args.start_points.iter().flatten().enumerate() {
        rows.push(StartRow {
            index: Some(index),
            kind: point.kind(),
            label: point.label(),
            node_id: point.record_id().map(str::to_string),
            status: "pending",
            reason: None,
            locator: locator_of(point),
        });
    }
    rows
}

pub(super) fn classify_starts(
    storage: &Arc<Storage>,
    scope: &str,
    rows: &mut [StartRow],
) -> Result<Vec<String>, String> {
    let mut seen: HashSet<String> = HashSet::new();
    let mut walkable = Vec::new();
    for row in rows {
        let Some(id) = row.node_id.clone() else {
            if row.locator.is_some() {
                row.status = "pending";
            } else {
                row.status = "unresolved";
                row.reason = Some(format!(
                    "this {} start point carries no node_id; the walk begins at a recorded node, so add node_id (the id of the memory that records this symptom)",
                    row.kind
                ));
            }
            continue;
        };
        if !seen.insert(id.clone()) {
            row.status = "duplicate";
            row.reason = Some("names a node an earlier start point already walks".to_string());
        } else if !in_scope(storage.as_ref(), &id, scope)? {
            row.status = "not_in_scope";
            let actual_scopes: Vec<&str> = ["user", "project", "global"]
                .into_iter()
                .filter(|sc| *sc != scope && in_scope(storage.as_ref(), &id, sc).unwrap_or(false))
                .collect();
            let hint = if let Some(first_scope) = actual_scopes.first() {
                format!(
                    "; node is recorded in scope {} — pass scope='{first_scope}' to walk it",
                    actual_scopes.join("/")
                )
            } else {
                String::new()
            };
            row.reason = Some(format!("node is not recorded in scope '{scope}'{hint}"));
        } else {
            row.status = "walked";
            walkable.push(id);
        }
    }
    Ok(walkable)
}

pub(super) fn refusal(scope: &str, rows: &[StartRow]) -> Value {
    let file_miss = rows.iter().any(|row| {
        row.reason
            .as_deref()
            .is_some_and(|reason| reason.starts_with("no recorded file anchor"))
    });
    let (missing, detail) = if rows.is_empty() {
        (
            "node_id",
            "no start point given; causal_walk does not guess. Pass start_points with a node_id on at least one start point (any kind), or a logged_write start point".to_string(),
        )
    } else if file_miss && rows.iter().all(|row| row.node_id.is_none()) {
        (
            "file",
            rows.iter()
                .find_map(|row| row.reason.clone())
                .unwrap_or_else(|| "no recorded file anchor matches the path".to_string()),
        )
    } else if rows.iter().all(|row| row.node_id.is_none()) {
        (
            "node_id",
            "no start point carries a node_id. The walk begins at a recorded node, so add node_id (the id of the memory that records the symptom) to any start point, for example {\"kind\":\"stack_frame\",\"frame\":\"src/a.rs:10\",\"node_id\":\"mem-...\"}. A stack_frame or failing_test that names a repo-relative path resolves without node_id once ingest_repo has recorded that file.".to_string(),
        )
    } else {
        (
            "node",
            format!(
                "no start node is recorded in scope '{scope}'; pass the scope the symptom was written to"
            ),
        )
    };
    json!({
        "missing": [missing],
        "detail": detail,
        "unresolved_start_points": rows
            .iter()
            .filter(|row| row.status != "walked")
            .map(StartRow::json)
            .collect::<Vec<_>>(),
    })
}

pub(super) fn nonempty(value: Option<&str>) -> Option<String> {
    value
        .map(str::trim)
        .filter(|id| !id.is_empty())
        .map(str::to_string)
}

pub(super) fn in_scope(storage: &Storage, id: &str, scope: &str) -> Result<bool, String> {
    storage
        .node_is_in_scope(id, scope)
        .map_err(|err| err.to_string())
}

pub(super) fn has_admissible_cause(
    storage: &Storage,
    node_id: &str,
    scope: &str,
    used_touch: bool,
    listed: &HashSet<String>,
) -> Result<bool, String> {
    for (upstream, edge) in upstream_causal(storage, node_id)? {
        if !(listed.contains(upstream.as_str()) || (used_touch && edge.link_type == CO_TOUCH))
            && in_scope(storage, &upstream, scope)?
        {
            return Ok(true);
        }
    }
    for (upstream, _) in child_corrections(storage, node_id)? {
        if !listed.contains(upstream.as_str()) && in_scope(storage, &upstream, scope)? {
            return Ok(true);
        }
    }
    Ok(false)
}

pub(super) fn child_corrections(
    storage: &Storage,
    node_id: &str,
) -> Result<Vec<(String, Hop)>, String> {
    let edges = storage
        .get_connections_for_memory(node_id)
        .map_err(|err| err.to_string())?;
    let mut children: Vec<String> = edges
        .into_iter()
        .filter(|e| {
            e.link_type == "derived_from" && e.target_id == node_id && e.source_id != node_id
        })
        .map(|e| e.source_id)
        .collect();
    children.sort();
    children.dedup();
    let mut out = Vec::new();
    for child in children {
        let child_edges = storage
            .get_connections_for_memory(&child)
            .map_err(|err| err.to_string())?;
        for edge in child_edges {
            if edge.link_type == "corrects" && edge.source_id == child && edge.target_id != node_id
            {
                out.push((
                    edge.target_id.clone(),
                    Hop {
                        source_id: edge.source_id,
                        target_id: edge.target_id,
                        link_type: edge.link_type,
                    },
                ));
            }
        }
    }
    out.sort_by(|left, right| left.0.cmp(&right.0));
    out.dedup_by(|left, right| left.0 == right.0);
    Ok(out)
}

/// Which end of a recorded causal edge is upstream of `node_id`, if the edge
/// leads upstream from it at all.
///
/// An edge is stored the way its writer names it, so the earlier record is
/// not always the source:
///
/// - `A derived_from B` (a link declared at save, a GhostLink weave): A came
///   from B, so from A the walk goes to B. The same edge seen from B leads
///   downstream, to something built on B, and is not followed.
/// - `E evidence_of S`, `I closed_by F`, `C touched S`: the source is the
///   earlier record, so from the target the walk goes to the source.
///
/// 4.1.0 followed every kind from target to source. For `derived_from` that
/// reported the memories derived from a symptom as its causes and never
/// reached what the symptom itself derives from.
pub(crate) fn upstream_end<'a>(
    edge: &'a vestige_core::ConnectionRecord,
    node_id: &str,
) -> Option<&'a str> {
    vestige_core::causal::upstream_end(&edge.link_type, &edge.source_id, &edge.target_id, node_id)
}

pub(super) fn upstream_causal(
    storage: &Storage,
    node_id: &str,
) -> Result<Vec<(String, ConnectionRecord)>, String> {
    let mut out: Vec<(String, ConnectionRecord)> = storage
        .get_connections_for_memory(node_id)
        .map_err(|err| err.to_string())?
        .into_iter()
        .filter_map(|edge| {
            let upstream = upstream_end(&edge, node_id)?.to_string();
            Some((upstream, edge))
        })
        .collect();
    out.sort_by(|a, b| (&a.1.link_type, &a.0).cmp(&(&b.1.link_type, &b.0)));
    Ok(out)
}
