use super::*;

pub(super) fn walk_payload(storage: &Arc<Storage>, scope: &str, walk: &WalkOut) -> Value {
    let node_json = |node: &Reached| {
        let mut row = json!({
            "id": node.id,
            "depth": node.depth,
            "content": content_of(storage, &node.id),
            "path": node.path.iter().map(|hop| json!({
                "source_id": hop.source_id,
                "target_id": hop.target_id,
                "link_type": hop.link_type,
            })).collect::<Vec<_>>(),
            "from": node.from,
        });
        if let (Some(structure), Some(obj)) = (walk.structure.get(&node.id), row.as_object_mut()) {
            obj.insert("structure".to_string(), structure.clone());
        }
        row
    };
    let with_carriers = |entries: &[(Identity, usize)]| -> Vec<Value> {
        entries
            .iter()
            .map(|(identity, carriers)| {
                json!({ "identity": identity.to_string(), "carriers": carriers })
            })
            .collect()
    };
    let cause_json = |(index, node): (usize, &Reached)| {
        let mut value = node_json(node);
        if let Some(obj) = value.as_object_mut() {
            obj.insert("rank".to_string(), json!(index + 1));
            if let Some(evidence) = walk.ranking.evidence.get(&node.id) {
                obj.insert("start".to_string(), json!(node.start));
                obj.insert("shared_count".to_string(), json!(evidence.count));
                obj.insert(
                    "joined_on".to_string(),
                    json!(with_carriers(&evidence.shared)),
                );
                obj.insert(
                    "not_counted_hub_tags".to_string(),
                    json!(with_carriers(&evidence.hub_tags)),
                );
            }
        }
        value
    };
    let ranking = (!walk.causes.is_empty()).then(|| {
        json!({
            "order": if walk.structural_rank { STRUCTURAL_RANK_ORDER } else { RANK_ORDER },
            "scope_size": walk.ranking.scope_size,
            "joined_on": "per cause: the exact identities it records that its start records too, each with its carriers out of scope_size; a depth-1 cause is linked to the start itself, a deeper one is only compared with it",
            "touched": "a path follows lineage edges (derived_from, evidence_of, closed_by) freely and at most one touched edge",
            "evidence_status": "hypothesis",
        })
    });
    let not_followed = (walk.not_followed.edges > 0).then(|| {
        json!({
            "touched_edges": walk.not_followed.edges,
            "memories": walk.not_followed.memories,
            "shared": walk
                .not_followed
                .shared
                .iter()
                .take(NOT_FOLLOWED_LISTED)
                .map(|(identity, carriers, edges)| {
                    json!({ "identity": identity.to_string(), "carriers": carriers, "edges": edges })
                })
                .collect::<Vec<_>>(),
            "shared_identities": walk.not_followed.shared.len(),
            "no_counted_identity": walk.not_followed.no_counted_identity,
            "scope_size": walk.ranking.scope_size,
            "reason": NOT_FOLLOWED_REASON,
            "held": walk.not_followed.held.iter().map(|lead| json!({
                "memory": lead.upstream,
                "from": lead.from,
                "depth": lead.from_depth + 1,
                "shared": with_carriers(&lead.shared),
                "content": content_of(storage, &lead.upstream),
            })).collect::<Vec<_>>(),
            "held_note": "the memories behind those edges, one touched edge beyond a reached memory, in the order the causes use; not ranked with them and not followed. A tool that tests hypotheses may try them after the causes",
        })
    });
    let empty = (walk.needs_report.is_none() && walk.causes.is_empty())
        .then(|| why_empty(storage, scope, &walk.starts));
    let empty_because = empty.as_ref().map(|(why, _)| {
        let mut text = match &walk.upstream_note {
            Some(note) => format!("{why}. {note}"),
            None => why.clone(),
        };
        if let Some(note) = &walk.ancestry_note {
            text = format!("{text}. {note}");
        }
        text
    });
    let ingest_hints = build_ingest_hints(walk, scope);
    let walk_status = if walk.needs_report.is_some() {
        "needs_report"
    } else if walk.causes.is_empty() {
        "no_causes"
    } else {
        "completed"
    };
    let causes_json: Vec<Value> = walk.causes.iter().enumerate().map(cause_json).collect();
    let vwc1 = super::super::wire_codec::format_vwc1_chain(
        walk.starts.first().map_or("none", String::as_str),
        if walk.truncated { "PARTIAL" } else { "EXACT" },
        &causes_json,
    );
    json!({
        "tool": "causal_walk",
        "status": walk_status,
        "vwc1": vwc1,
        "scope": scope,
        "direction": "backward",
        "emptyBecause": empty_because,
        "incomingEdges": empty.map(|(_, edges)| edges),
        "promote": {
            "requested": walk.promote_requested,
            "edges_persisted": 0,
            "note": "A recorded walk follows only edges the log already holds, so there is no inferred trail to record; promote=true changes nothing here.",
        },
        "start": walk.starts.first(),
        "starts": walk.starts,
        "start_points": walk.rows.iter().map(StartRow::json).collect::<Vec<_>>(),
        "truncated": walk.truncated,
        "bounds": { "max_depth": MAX_DEPTH, "max_nodes": walk.node_cap },
        "nodes": walk.nodes.iter().map(&node_json).collect::<Vec<_>>(),
        "causes": causes_json,
        "ranking": ranking,
        "not_followed": not_followed,
        "needs_report": walk.needs_report,
        "ingest_hints": ingest_hints,
        "upstreamSkipped": walk.upstream_note,
        "ancestrySkipped": walk.ancestry_note,
        "range": walk.range,
        "note": "Backward BFS over recorded causal edges only, plus the newest lessons saved on a start file, from every start node and from file or package anchors a stack_frame or failing_test resolved. From a memory to what it is derived_from, along corrects (a git revert to the commit it names, or a lesson to the failure), and to the records that are evidence_of it, that it closed, or that touched it. A path follows lineage freely and at most one touched edge; not_followed counts the rest. When a frame, package anchor, or failure revision resolved, rank is structural (reverted after the failure, blame of the line, hunk, hop, edge kind). Otherwise rank is depth, then exact identities shared with the start. A node_id on any start point names the recorded symptom.",
    })
}

pub(super) fn build_ingest_hints(walk: &WalkOut, scope: &str) -> Option<Vec<Value>> {
    let mut hints = Vec::new();
    let unresolved_files: Vec<&str> = walk
        .rows
        .iter()
        .filter(|row| {
            matches!(row.kind, "stack_frame" | "failing_test")
                && row.status != "resolved"
                && row.status != "walked"
        })
        .filter_map(|row| row.locator.as_ref().map(|loc| loc.path.as_str()))
        .collect();
    if !unresolved_files.is_empty() {
        hints.push(json!({
            "code": "missing_file_anchor",
            "paths": unresolved_files,
            "action": format!(
                "Run session(action='codebase', params={{'action':'ingest_repo','repo_path':'<repo>','scope':'{scope}'}}) or save memories with files=[...] so stack_frame/failing_test resolves to exact file: anchors."
            ),
        }));
    }
    if walk.not_followed.edges > 0 {
        hints.push(json!({
            "code": "touched_edge_cap",
            "blocked_edges": walk.not_followed.edges,
            "blocked_memories": walk.not_followed.memories,
            "action": "Memories stopped behind the 1-touched-edge cap. Pass repo_path + explicit links=[{'kind':'derived_from'|'evidence_of'|'closes','to':'<id>'}] on remember(action='save') so causal_walk traverses full lineage depth.",
        }));
    }
    if walk.causes.is_empty() && walk.needs_report.is_none() {
        hints.push(json!({
            "code": "no_upstream_lineage",
            "action": "Install git hooks (`vestige init --git-hooks`) and pass repo_path + files + links on remember(action='save') so commits, test witnesses, failures, and fixes form a traversable backward chain.",
        }));
    }
    (!hints.is_empty()).then_some(hints)
}

pub(super) fn why_empty(storage: &Arc<Storage>, scope: &str, starts: &[String]) -> (String, Value) {
    let mut other_scope = 0usize;
    let mut downstream = 0usize;
    let mut non_causal: BTreeMap<String, usize> = BTreeMap::new();
    for start in starts {
        let Ok(edges) = storage.get_connections_for_memory(start) else {
            continue;
        };
        for edge in edges {
            if edge.source_id == edge.target_id {
                continue;
            }
            if let Some(upstream) = upstream_end(&edge, start) {
                if !in_scope(storage.as_ref(), upstream, scope).unwrap_or(false) {
                    other_scope += 1;
                }
            } else if CAUSAL_LINKS.contains(&edge.link_type.as_str()) {
                downstream += 1;
            } else if edge.target_id == *start {
                *non_causal.entry(edge.link_type).or_default() += 1;
            }
        }
    }
    let mut why = format!(
        "no recorded causal edge (closed_by, corrects, derived_from, evidence_of, touched) leads upstream from the start node{} in scope '{scope}'",
        if starts.len() == 1 { "" } else { "s" }
    );
    if other_scope > 0 {
        let _ = write!(
            why,
            "; {other_scope} causal edge(s) lead upstream into another scope, which this walk does not cross"
        );
    }
    if downstream > 0 {
        let _ = write!(
            why,
            "; {downstream} causal edge(s) lead downstream from here (to memories that came after), which a backward walk does not follow"
        );
    }
    if !non_causal.is_empty() {
        let kinds: Vec<String> = non_causal
            .iter()
            .map(|(kind, count)| format!("{count} {kind}"))
            .collect();
        let _ = write!(
            why,
            "; incoming edges that are not causal: {}",
            kinds.join(", ")
        );
    }
    why.push_str(". A cause becomes walkable once the symptom records a link to it: save the symptom with links [{kind: 'derived_from', to: <cause id>}], or save the evidence with links [{kind: 'evidence_of', to: <symptom id>}].");
    (
        why,
        json!({
            "causalFromOtherScopes": other_scope,
            "causalDownstream": downstream,
            "nonCausal": non_causal,
        }),
    )
}

pub(super) struct GitQuery {
    pub(super) anchors: Vec<String>,
    pub(super) files: Vec<String>,
    pub(super) line: Option<u32>,
    pub(super) failure_commit_id: Option<String>,
    pub(super) failure_time: Option<DateTime<Utc>>,
    pub(super) blame_shas: HashSet<String>,
    pub(super) failure_sha: Option<String>,
    pub(super) root: Option<PathBuf>,
    pub(super) active: bool,
}

pub(super) struct Revision {
    pub(super) id: String,
    pub(super) sha: String,
    pub(super) time: DateTime<Utc>,
    pub(super) root: Option<PathBuf>,
}

pub(super) fn resolve_git_frames(
    storage: &Arc<Storage>,
    scope: &str,
    starts: &[String],
    rows: &mut [StartRow],
) -> Result<GitQuery, String> {
    let recorded = file_anchors_in_scope(storage, scope)?;
    let recorded_packages = package_anchors_in_scope(storage, scope)?;
    let mut anchors = Vec::new();
    let mut anchor_seen = HashSet::new();
    let mut files = Vec::new();
    let mut file_seen = HashSet::new();
    let mut line = None;
    for row in rows {
        let Some(loc) = row.locator.clone() else {
            continue;
        };
        let package = recorded_package(&loc.path, &recorded_packages);
        let matched = match_paths(&loc.path, &recorded);
        if matched.is_empty() && package.is_none() {
            if row.status == "pending" {
                row.status = "unresolved";
                row.reason = Some(file_miss_reason(&loc));
            }
            continue;
        }
        if row.status == "pending" {
            row.status = "walked";
            row.reason = None;
        }
        if line.is_none() {
            line = loc.line;
        }
        if let Some(package) = package
            && anchor_seen.insert(package.clone())
        {
            anchors.push(package);
        }
        for (anchor, path) in matched {
            if file_seen.insert(path.clone()) {
                files.push(path);
            }
            if anchor_seen.insert(anchor.clone()) {
                anchors.push(anchor);
            }
        }
    }

    let mut revision: Option<Revision> = None;
    for id in starts {
        if let Some(rev) = failure_revision(storage, id)?
            && revision.as_ref().is_none_or(|have| rev.time >= have.time)
        {
            revision = Some(rev);
        }
    }
    let (failure_commit_id, failure_time, failure_sha, mut root) = match revision {
        Some(rev) => (Some(rev.id), Some(rev.time), Some(rev.sha), rev.root),
        None => (None, None, None, None),
    };
    if root.is_none() && !files.is_empty() {
        root = git_root_from_touchers(storage, scope, &files)?;
    }
    let mut blame_shas = HashSet::new();
    if let (Some(line), Some(sha), Some(root)) = (line, failure_sha.as_deref(), root.as_ref()) {
        for file in &files {
            if let Ok(Some(blamed)) = crate::tools::repo_ingest::blame_line(root, sha, file, line) {
                blame_shas.insert(blamed);
            }
        }
    }
    if files.is_empty()
        && let Some(failure_id) = failure_commit_id.as_deref()
    {
        for package in packages_on_parent_chain(storage, failure_id, MAX_DEPTH)? {
            if anchor_seen.insert(package.clone()) {
                anchors.push(package);
            }
        }
    }
    let active = !files.is_empty() || failure_sha.is_some() || !anchors.is_empty();
    Ok(GitQuery {
        anchors,
        files,
        line,
        failure_commit_id,
        failure_time,
        blame_shas,
        failure_sha,
        root,
        active,
    })
}
