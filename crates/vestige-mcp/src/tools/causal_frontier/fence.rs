use super::{
    Arc, BTreeMap, BlamedCommit, ConnectionRecord, DECISION_WHY_HEADER, DecisionWhy,
    FENCE_MAX_DEPTH, FenceTarget, HAS_DECISION_WHY_TAG, HashMap, HashSet, KnowledgeNode, Path,
    Storage, Value, VecDeque, actor_provenance, blame_target, git_native_zombie_matches,
    git_patch_id_stable, git_stdout, json, node_scoped_to_other_files, parse_fence_target_in_repo,
    resolve_commit_handles, trust_tier, val_str, validate_repo_dir,
};

pub(super) fn collect_fence_seeds(
    storage: &Storage,
    blamed: &[BlamedCommit],
    file_path: &str,
) -> Vec<String> {
    let mut seed_ids = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for b in blamed {
        for id in resolve_commit_handles(storage, &b.sha) {
            if seen.insert(id.clone()) {
                seed_ids.push(id);
            }
        }
    }
    for id in storage.resolve_handle(&format!("file:{file_path}")).ids {
        if seen.insert(id.clone()) {
            seed_ids.push(id);
        }
    }
    seed_ids
}

pub(super) fn fence_forward_next<'a>(
    link_type: &str,
    source_id: &'a str,
    target_id: &'a str,
    curr: &str,
) -> Option<&'a str> {
    match link_type {
        "derived_from" | "evidence_of" | "corrects" | "supersedes" => {
            (target_id == curr).then_some(source_id)
        }
        "closes" | "closed_by" => {
            if source_id == curr {
                Some(target_id)
            } else if target_id == curr {
                Some(source_id)
            } else {
                None
            }
        }
        _ => None,
    }
}

pub(super) fn forward_fence_walk(
    storage: &Storage,
    scope: &str,
    seeds: &[String],
    all_edges: &[ConnectionRecord],
) -> Vec<(KnowledgeNode, String, u32)> {
    let mut adj: HashMap<&str, Vec<(&str, &str)>> = HashMap::new();
    for e in all_edges {
        if let Some(next) =
            fence_forward_next(&e.link_type, &e.source_id, &e.target_id, &e.target_id)
        {
            adj.entry(e.target_id.as_str())
                .or_default()
                .push((next, e.link_type.as_str()));
        }
        if e.source_id != e.target_id
            && let Some(next) =
                fence_forward_next(&e.link_type, &e.source_id, &e.target_id, &e.source_id)
        {
            adj.entry(e.source_id.as_str())
                .or_default()
                .push((next, e.link_type.as_str()));
        }
    }

    let mut visited: HashSet<String> = HashSet::new();
    let mut queue: VecDeque<(String, String, u32)> = VecDeque::new();
    for s in seeds {
        if visited.insert(s.clone()) {
            queue.push_back((s.clone(), "seed".to_string(), 0));
        }
    }

    let mut out = Vec::new();
    while let Some((curr, via, depth)) = queue.pop_front() {
        if let Ok(Some(node)) = storage.get_node(&curr)
            && storage.node_is_in_scope(&curr, scope).unwrap_or(false)
        {
            out.push((node, via, depth));
        }
        if depth >= FENCE_MAX_DEPTH {
            continue;
        }
        if let Some(neighbors) = adj.get(curr.as_str()) {
            for &(next, kind) in neighbors {
                if visited.insert(next.to_string()) {
                    queue.push_back((next.to_string(), kind.to_string(), depth + 1));
                }
            }
        }
    }
    out
}

pub(super) fn forward_fence_walk_local(
    storage: &Storage,
    scope: &str,
    seeds: &[String],
) -> Vec<(KnowledgeNode, String, u32)> {
    if let Some(matches) = crate::strata_memory::read_store(storage, |store| {
        let mut visited: HashSet<String> = HashSet::new();
        let mut queue: VecDeque<(String, String, u32)> = VecDeque::new();
        for s in seeds {
            if visited.insert(s.clone()) {
                queue.push_back((s.clone(), "seed".to_string(), 0));
            }
        }
        let mut pairs: Vec<(String, String, u32)> = Vec::new();
        while let Some((curr, via, depth)) = queue.pop_front() {
            if store.node_record(&curr).is_some_and(|rec| {
                rec.is_live() && rec.superseded_by.is_none() && rec.scope == scope
            }) {
                pairs.push((curr.clone(), via, depth));
            }
            if depth >= FENCE_MAX_DEPTH {
                continue;
            }
            for e in store.get_connections_for_memory(&curr) {
                if let Some(next) =
                    fence_forward_next(&e.link_type, &e.source_id, &e.target_id, &curr)
                    && visited.insert(next.to_string())
                {
                    queue.push_back((next.to_string(), e.link_type.clone(), depth + 1));
                }
            }
        }
        pairs
    }) {
        return matches
            .into_iter()
            .filter_map(|(id, via, depth)| {
                storage
                    .get_node(&id)
                    .ok()
                    .flatten()
                    .map(|n| (n, via, depth))
            })
            .collect();
    }
    storage
        .get_all_connections()
        .map_or_default(|edges| forward_fence_walk(storage, scope, seeds, &edges))
}

pub(super) fn extract_commit_sha_from_node(node: &KnowledgeNode) -> Option<String> {
    node.tags.iter().find_map(|tag| {
        let sha = tag.strip_prefix("commit:")?;
        (sha.len() >= 7 && sha.bytes().all(|b| b.is_ascii_hexdigit()))
            .then(|| sha.to_ascii_lowercase())
    })
}

pub(super) fn detect_zombie_patch(
    storage: &Storage,
    repo: &Path,
    all_edges: &[ConnectionRecord],
    proposed_diff: &str,
) -> (Option<String>, Vec<Value>) {
    let Some(proposed_pid) = git_patch_id_stable(repo, proposed_diff) else {
        return (None, Vec::new());
    };

    let mut tombstones: BTreeMap<String, (String, String)> = BTreeMap::new();
    for edge in all_edges {
        if edge.link_type == "corrects"
            && let Ok(Some(target)) = storage.get_node(&edge.target_id)
            && let Some(sha) = extract_commit_sha_from_node(&target)
        {
            tombstones.insert(
                sha,
                (
                    edge.source_id.clone(),
                    format!("reverted/corrected by {}", edge.source_id),
                ),
            );
        }
    }
    for tag in ["rejected", "zombie-tombstone"] {
        for id in storage.resolve_handle(tag).ids {
            if let Ok(Some(node)) = storage.get_node(&id)
                && let Some(sha) = extract_commit_sha_from_node(&node)
            {
                tombstones
                    .entry(sha)
                    .or_insert_with(|| (id, format!("marked `{tag}` in Strata")));
            }
        }
    }

    let mut matches = Vec::new();
    for (sha, (reverter_id, reason)) in tombstones {
        if let Ok(commit_diff) = git_stdout(repo, &["show", "--format=", &sha])
            && git_patch_id_stable(repo, &commit_diff).as_deref() == Some(proposed_pid.as_str())
        {
            matches.push(json!({
                "code": "ZOMBIE_REGRESSION_DETECTED",
                "patch_id": proposed_pid,
                "reverted_commit": sha,
                "tombstone_memory_id": reverter_id,
                "reason": reason,
                "action": "STOP — your proposed diff has the exact canonical git patch-id of a previously reverted or rejected commit. Review the tombstone memory before re-introducing it.",
            }));
        }
    }
    (Some(proposed_pid), matches)
}

pub(super) fn classify_guard_node(
    node: &KnowledgeNode,
    via: &str,
) -> (bool, bool, Option<DecisionWhy>, &'static str, bool) {
    let is_pinned = node.tags.iter().any(|t| t == "pinned");
    let parsed_why = DecisionWhy::parse_from_content(&node.content);
    let has_dw = parsed_why.is_some()
        || node.tags.iter().any(|t| t == HAS_DECISION_WHY_TAG)
        || node.content.contains(DECISION_WHY_HEADER);
    let is_fix_or_revert = matches!(via, "closes" | "closed_by" | "corrects");
    let actor = actor_provenance(node);
    let is_critical = is_pinned || has_dw || is_fix_or_revert || actor == "human-git";
    (is_pinned, has_dw, parsed_why, actor, is_critical)
}

pub async fn execute_fence(storage: &Arc<Storage>, args: Option<Value>) -> Result<Value, String> {
    let raw = args.unwrap_or_else(|| json!({}));
    let repo = validate_repo_dir(&raw)?;
    let scope = val_str(&raw, "scope", "user").to_string();
    let target_list: Vec<FenceTarget> = raw
        .get("targets")
        .or_else(|| raw.get("files"))
        .and_then(Value::as_array)
        .map_or_default(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .filter_map(|s| parse_fence_target_in_repo(&repo, s))
                .collect()
        });
    if target_list.is_empty() {
        return Err(
            "causal_walk action='fence' requires non-empty `targets` (e.g. [\"src/auth.rs:10-40\"]) or `files`"
                .to_string(),
        );
    }
    let proposed_diff = raw
        .get("proposed_diff")
        .or_else(|| raw.get("proposedDiff"))
        .and_then(Value::as_str)
        .map(str::to_string);
    let check_working_tree = raw
        .get("check_working_tree")
        .or_else(|| raw.get("checkWorkingTree"))
        .and_then(Value::as_bool)
        .unwrap_or(true);

    let storage = Arc::clone(storage);
    tokio::task::spawn_blocking(move || {
        let all_edges = storage
            .get_all_connections()
            .map_err(|e| format!("failed to read Strata connections: {e}"))?;

        let mut fence_reports = Vec::new();
        let mut highest_severity = "OPEN_GROUND";

        for target in &target_list {
            let blamed = blame_target(&repo, target).unwrap_or_default();
            let seed_ids = collect_fence_seeds(storage.as_ref(), &blamed, &target.path);
            let guarded = forward_fence_walk(storage.as_ref(), &scope, &seed_ids, &all_edges);
            let mut has_critical = false;
            let mut has_guarded = false;
            let mut guards_json = Vec::new();

            for (node, via, depth) in &guarded {
                if node_scoped_to_other_files(node, &target.path) {
                    continue;
                }
                let (is_pinned, has_dw, parsed_why, actor, is_critical) =
                    classify_guard_node(node, via);
                if is_critical {
                    has_critical = true;
                } else {
                    has_guarded = true;
                }
                let summary_cap = if has_dw { 2_400 } else { 240 };
                let mut rec = json!({
                    "id": node.id,
                    "node_type": node.node_type,
                    "via": via,
                    "depth": depth,
                    "actor": actor,
                    "trust_tier": trust_tier(node),
                    "pinned": is_pinned,
                    "tags": node.tags,
                    "summary": node.content.chars().take(summary_cap).collect::<String>(),
                });
                if let (Some(dw), Some(map)) = (parsed_why, rec.as_object_mut()) {
                    map.insert("decision_why".to_string(), json!(dw));
                }
                guards_json.push(rec);
            }

            let severity = if has_critical {
                highest_severity = "CRITICAL_FENCE";
                "CRITICAL_FENCE"
            } else if has_guarded {
                if highest_severity == "OPEN_GROUND" {
                    highest_severity = "GUARDED_FENCE";
                }
                "GUARDED_FENCE"
            } else {
                "OPEN_GROUND"
            };

            fence_reports.push(json!({
                "path": target.path,
                "start_line": target.start_line,
                "end_line": target.end_line,
                "severity": severity,
                "blamed_commits": blamed.iter().map(|b| json!({
                    "sha": b.sha,
                    "author": b.author,
                    "lines_blamed": b.lines_blamed,
                })).collect::<Vec<_>>(),
                "guarding_records": guards_json,
            }));
        }

        let effective_diff = match proposed_diff {
            Some(d) => d,
            None if check_working_tree => git_stdout(&repo, &["diff", "HEAD"]).unwrap_or_default(),
            None => String::new(),
        };
        let (proposed_patch_id, mut zombie_matches) =
            detect_zombie_patch(storage.as_ref(), &repo, &all_edges, &effective_diff);
        let (_, git_zombies) = git_native_zombie_matches(&repo, &effective_diff);
        for gz in git_zombies {
            let rev = val_str(&gz, "reverted_commit", "");
            if !zombie_matches
                .iter()
                .any(|z| val_str(z, "reverted_commit", "") == rev)
            {
                zombie_matches.push(gz);
            }
        }
        let blocked_by_zombie = !zombie_matches.is_empty();
        if blocked_by_zombie {
            highest_severity = "ZOMBIE_REGRESSION_BLOCKED";
        }

        Ok(json!({
            "tool": "causal_walk",
            "action": "fence",
            "direction": "forward",
            "scope": scope,
            "severity": highest_severity,
            "blocked_by_zombie": blocked_by_zombie,
            "proposed_patch_id": proposed_patch_id,
            "zombie_matches": zombie_matches,
            "fences": fence_reports,
            "note": "Forward Chesterton's Fence shield: blames target lines via local git, walks forward across recorded Strata lineage/closes/corrects/pinned edges, and hashes the proposed diff against reverted/rejected commit patch-ids.",
        }))
    })
    .await
    .map_err(|e| format!("fence task failed: {e}"))?
}
