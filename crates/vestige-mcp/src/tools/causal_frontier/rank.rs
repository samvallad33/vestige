use super::{
    BTreeMap, BTreeSet, ConnectionRecord, HashSet, KnowledgeNode, LINEAGE_LINKS, Path, PathBuf,
    Storage, Value, blame_target, classify_guard_node, collect_fence_seeds,
    extract_commit_sha_from_node, forward_fence_walk_local, git_patch_id_stable, git_stdout,
    is_full_sha, json, parse_fence_target, prefix_str, relativize_to_repo_root,
    strip_windows_verbatim, trust_tier, val_str,
};

pub fn enrich_walk_response(storage: &Storage, response: &mut Value) {
    let Some(causes) = response.get("causes").and_then(Value::as_array) else {
        return;
    };
    if causes.is_empty() {
        return;
    }

    let mut nodes_by_id: BTreeMap<String, KnowledgeNode> = BTreeMap::new();
    let mut ordered_cause_ids: Vec<String> = Vec::new();
    for row in causes {
        if let Some(id) = row.get("id").and_then(Value::as_str) {
            ordered_cause_ids.push(id.to_string());
            if let Ok(Some(node)) = storage.get_node(id) {
                nodes_by_id.insert(id.to_string(), node);
            }
        }
    }
    if let Some(starts) = response.get("starts").and_then(Value::as_array) {
        for s in starts {
            if let Some(id) = s.as_str()
                && let Ok(Some(node)) = storage.get_node(id)
            {
                nodes_by_id.insert(id.to_string(), node);
            }
        }
    }

    let diverse_causes = select_diverse_causes(causes, &nodes_by_id, 5);
    let interaction_pairs = detect_interaction_pairs(&ordered_cause_ids, &nodes_by_id);
    let all_edges = storage.get_all_connections().unwrap_or_default();
    let zombie_oscillations = detect_zombie_oscillations(&nodes_by_id, &all_edges);
    let trust_audit = audit_trust_floor(&ordered_cause_ids, &nodes_by_id, &all_edges);
    let env_drift = detect_env_drift(&nodes_by_id);

    if let Some(obj) = response.as_object_mut() {
        obj.insert("diverse_causes".to_string(), json!(diverse_causes));
        obj.insert("interaction_pairs".to_string(), json!(interaction_pairs));
        obj.insert(
            "zombie_oscillations".to_string(),
            json!(zombie_oscillations),
        );
        obj.insert("trust_audit".to_string(), trust_audit);
        obj.insert("env_drift".to_string(), json!(env_drift));
    }
}

pub(super) fn anchor_set(node: &KnowledgeNode) -> BTreeSet<String> {
    node.tags
        .iter()
        .filter(|t| {
            t.starts_with("file:")
                || t.starts_with("pkg:")
                || t.starts_with("env:")
                || t.starts_with("cfg:")
                || t.starts_with("commit:")
        })
        .cloned()
        .collect()
}

pub(super) fn select_diverse_causes(
    causes: &[Value],
    nodes_by_id: &BTreeMap<String, KnowledgeNode>,
    k: usize,
) -> Vec<Value> {
    let mut covered_anchors: HashSet<String> = HashSet::new();
    let mut chosen_indices: Vec<usize> = Vec::new();
    let mut used = vec![false; causes.len()];

    for _ in 0..k.min(causes.len()) {
        let mut best_idx: Option<usize> = None;
        let mut best_gain: usize = 0;

        for (idx, row) in causes.iter().enumerate() {
            if used.get(idx).copied().unwrap_or(true) {
                continue;
            }
            let id = val_str(row, "id", "");
            let gain = nodes_by_id.get(id).map_or(0, |n| {
                anchor_set(n)
                    .into_iter()
                    .filter(|a| !covered_anchors.contains(a))
                    .count()
            });
            if best_idx.is_none() || gain > best_gain {
                best_idx = Some(idx);
                best_gain = gain;
            }
        }
        let Some(pick) = best_idx else {
            break;
        };
        if !chosen_indices.is_empty() && best_gain == 0 {
            break;
        }
        if let Some(slot) = used.get_mut(pick) {
            *slot = true;
        }
        chosen_indices.push(pick);
        if let Some(id) = causes
            .get(pick)
            .and_then(|c| c.get("id"))
            .and_then(Value::as_str)
            && let Some(node) = nodes_by_id.get(id)
        {
            covered_anchors.extend(anchor_set(node));
        }
    }

    chosen_indices
        .into_iter()
        .filter_map(|idx| {
            let row = causes.get(idx)?;
            let id = row.get("id").and_then(Value::as_str)?;
            let anchors: Vec<String> = nodes_by_id
                .get(id)
                .map_or_default(|n| anchor_set(n).into_iter().collect());
            Some(json!({
                "id": id,
                "rank_index": idx,
                "distinct_anchors": anchors,
            }))
        })
        .collect()
}

pub(super) fn detect_interaction_pairs(
    cause_ids: &[String],
    nodes_by_id: &BTreeMap<String, KnowledgeNode>,
) -> Vec<Value> {
    let mut file_to_commits: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
    for id in cause_ids {
        let Some(node) = nodes_by_id.get(id) else {
            continue;
        };
        let Some(sha) = extract_commit_sha_from_node(node) else {
            continue;
        };
        for file in node.tags.iter().filter_map(|t| t.strip_prefix("file:")) {
            file_to_commits
                .entry(file.to_string())
                .or_default()
                .push((id.clone(), sha.clone()));
        }
    }

    let mut pairs: BTreeMap<(String, String), (String, String, BTreeSet<String>)> = BTreeMap::new();
    for (file, commits) in file_to_commits {
        for (i, (id_a, sha_a)) in commits.iter().enumerate() {
            for (id_b, sha_b) in commits.iter().skip(i + 1) {
                if sha_a == sha_b {
                    continue;
                }
                let ((ka, kb), (sa, sb)) = if id_a <= id_b {
                    ((id_a.clone(), id_b.clone()), (sha_a.clone(), sha_b.clone()))
                } else {
                    ((id_b.clone(), id_a.clone()), (sha_b.clone(), sha_a.clone()))
                };
                pairs
                    .entry((ka, kb))
                    .or_insert_with(|| (sa, sb, BTreeSet::new()))
                    .2
                    .insert(file.clone());
            }
        }
    }

    pairs
        .into_iter()
        .take(10)
        .map(|((id_a, id_b), (sha_a, sha_b, files))| {
            json!({
                "commit_a": sha_a,
                "commit_b": sha_b,
                "memory_a": id_a,
                "memory_b": id_b,
                "shared_files": files.into_iter().collect::<Vec<_>>(),
                "hypothesis": "Multi-commit interaction candidate (TraceVIC/TrAC): both commits mutated overlapping file anchor(s); test joint contingency if single-commit bisect is inconclusive.",
            })
        })
        .collect()
}

pub(super) fn detect_zombie_oscillations(
    nodes_by_id: &BTreeMap<String, KnowledgeNode>,
    edges: &[ConnectionRecord],
) -> Vec<Value> {
    let mut file_flips: BTreeMap<String, Vec<Value>> = BTreeMap::new();
    for edge in edges {
        if !matches!(edge.link_type.as_str(), "corrects" | "supersedes") {
            continue;
        }
        let (Some(src), Some(dst)) = (
            nodes_by_id.get(&edge.source_id),
            nodes_by_id.get(&edge.target_id),
        ) else {
            continue;
        };
        let dst_files: HashSet<&str> = dst
            .tags
            .iter()
            .filter_map(|t| t.strip_prefix("file:"))
            .collect();
        for f in src.tags.iter().filter_map(|t| t.strip_prefix("file:")) {
            if dst_files.contains(f) {
                file_flips.entry(f.to_string()).or_default().push(json!({
                    "source": edge.source_id,
                    "target": edge.target_id,
                    "edge": edge.link_type,
                }));
            }
        }
    }

    file_flips
        .into_iter()
        .filter(|(_, flips)| flips.len() >= 2)
        .map(|(file, flips)| {
            json!({
                "file": file,
                "flip_count": flips.len(),
                "flips": flips,
                "warning": "RETRACE oscillation cycle detected: >= 2 revert/supersede flips on the same file anchor.",
            })
        })
        .collect()
}

pub(super) fn audit_trust_floor(
    cause_ids: &[String],
    nodes_by_id: &BTreeMap<String, KnowledgeNode>,
    edges: &[ConnectionRecord],
) -> Value {
    let mut tiers: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut untrusted_ids: HashSet<&str> = HashSet::new();
    for id in cause_ids {
        if let Some(node) = nodes_by_id.get(id) {
            let tier = trust_tier(node);
            *tiers.entry(tier).or_insert(0) += 1;
            if tier == "untrusted_external" {
                untrusted_ids.insert(id.as_str());
            }
        }
    }

    let mut laundering_alerts = Vec::new();
    if !untrusted_ids.is_empty() {
        for edge in edges {
            if LINEAGE_LINKS.contains(&edge.link_type.as_str())
                && untrusted_ids.contains(edge.target_id.as_str())
                && let Some(downstream) = nodes_by_id.get(&edge.source_id)
            {
                let dtier = trust_tier(downstream);
                if matches!(dtier, "owner_pinned" | "agent_derived") {
                    laundering_alerts.push(json!({
                        "code": "UNTRUSTED_UPSTREAM_LAUNDERING_RISK",
                        "untrusted_source_id": edge.target_id,
                        "downstream_id": edge.source_id,
                        "downstream_tier": dtier,
                        "edge": edge.link_type,
                    }));
                }
            }
        }
    }

    json!({
        "tier_counts": tiers,
        "laundering_risk": !laundering_alerts.is_empty(),
        "laundering_alerts": laundering_alerts,
    })
}

pub(super) fn detect_env_drift(nodes_by_id: &BTreeMap<String, KnowledgeNode>) -> Vec<Value> {
    let mut key_values: BTreeMap<String, BTreeMap<String, Vec<String>>> = BTreeMap::new();
    for (id, node) in nodes_by_id {
        for tag in &node.tags {
            let Some((prefix, rest)) = tag.split_once(':') else {
                continue;
            };
            if !matches!(prefix, "env" | "cfg") {
                continue;
            }
            if let Some((key, val)) = rest.split_once(':')
                && !key.is_empty()
                && !val.is_empty()
            {
                key_values
                    .entry(format!("{prefix}:{key}"))
                    .or_default()
                    .entry(val.to_string())
                    .or_default()
                    .push(id.clone());
            }
        }
    }

    key_values
        .into_iter()
        .filter(|(_, vals)| vals.len() >= 2)
        .map(|(key, vals)| {
            let distinct: Vec<Value> = vals
                .into_iter()
                .map(|(v, ids)| json!({"value": v, "node_ids": ids}))
                .collect();
            json!({
                "key": key,
                "distinct_values": distinct,
                "warning": "OOM-RL II environment/config drift detected across causal chain.",
            })
        })
        .collect()
}

pub(super) fn git_reverted_commits(repo: &Path) -> Vec<(String, String)> {
    const SEP: &str = "---VESTIGE-COMMIT-END---";
    let Ok(log) = git_stdout(
        repo,
        &[
            "log",
            "-n",
            "250",
            "--grep=This reverts commit ",
            &format!("--format=%H%n%B%n{SEP}"),
        ],
    ) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for block in log.split(SEP) {
        let mut lines = block.trim().lines();
        let Some(revert_sha) = lines.next().map(str::trim).filter(|s| is_full_sha(s)) else {
            continue;
        };
        let revert_lower = revert_sha.to_ascii_lowercase();
        for line in lines {
            if let Some(rest) = line.trim().strip_prefix("This reverts commit ") {
                let target = rest.trim_end_matches('.').trim();
                if is_full_sha(target) && seen.insert(target.to_ascii_lowercase()) {
                    out.push((target.to_ascii_lowercase(), revert_lower.clone()));
                }
            }
        }
    }
    out
}

pub fn git_native_zombie_matches(repo: &Path, proposed_diff: &str) -> (Option<String>, Vec<Value>) {
    let Some(proposed_pid) = git_patch_id_stable(repo, proposed_diff) else {
        return (None, Vec::new());
    };
    let mut matches = Vec::new();
    for (reverted_sha, revert_by_sha) in git_reverted_commits(repo) {
        if let Ok(commit_diff) = git_stdout(repo, &["show", "--format=", &reverted_sha])
            && git_patch_id_stable(repo, &commit_diff).as_deref() == Some(proposed_pid.as_str())
        {
            matches.push(json!({
                "code": "ZOMBIE_REGRESSION_DETECTED",
                "patch_id": proposed_pid,
                "reverted_commit": reverted_sha,
                "reverted_by_commit": revert_by_sha,
                "reason": format!(
                    "matches canonical git patch-id of commit {} previously reverted by {}",
                    prefix_str(&reverted_sha, 8),
                    prefix_str(&revert_by_sha, 8)
                ),
                "action": "STOP — this diff re-introduces a previously reverted commit. Inspect the revert commit before proceeding.",
            }));
        }
    }
    (Some(proposed_pid), matches)
}

pub(super) fn node_scoped_to_other_files(node: &KnowledgeNode, target_path: &str) -> bool {
    let norm_target = target_path.trim_start_matches("./").replace('\\', "/");
    let mut has_file_tag = false;
    for tag in &node.tags {
        if let Some(raw) = tag.strip_prefix("file:") {
            has_file_tag = true;
            let nft = raw.trim_start_matches("./").replace('\\', "/");
            if nft == norm_target
                || nft.ends_with(&format!("/{norm_target}"))
                || norm_target.ends_with(&format!("/{nft}"))
            {
                return false;
            }
        }
    }
    has_file_tag
}

pub fn pre_edit_fence_summary(storage: &Storage, file: &str, cwd: Option<&Path>) -> Option<String> {
    let base = cwd.or_else(|| Path::new(file).parent())?.to_path_buf();
    if !base.exists() {
        return None;
    }
    let repo_root_str = git_stdout(&base, &["rev-parse", "--show-toplevel"]).ok()?;
    let repo_root = PathBuf::from(strip_windows_verbatim(repo_root_str.trim()));
    let rel = relativize_to_repo_root(file, &repo_root);

    let target = parse_fence_target(&rel)?;
    let mut blamed = blame_target(&repo_root, &target).unwrap_or_default();
    blamed.truncate(24);
    let seed_ids = collect_fence_seeds(storage, &blamed, &target.path);
    if seed_ids.is_empty() {
        return None;
    }
    let mut guarded = forward_fence_walk_local(storage, "user", &seed_ids);
    if let Some(codebase_scope) = repo_root
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty() && *s != "user")
    {
        for entry in forward_fence_walk_local(storage, codebase_scope, &seed_ids) {
            if !guarded
                .iter()
                .any(|(existing, _, _)| existing.id == entry.0.id)
            {
                guarded.push(entry);
            }
        }
    }
    let mut critical_ids = Vec::new();
    let mut why_clauses = Vec::new();
    let mut critical_seen: HashSet<String> = HashSet::new();
    for (node, via, _) in &guarded {
        if node_scoped_to_other_files(node, &target.path) {
            continue;
        }
        let (_, _, parsed_why, _, is_critical) = classify_guard_node(node, via);
        if is_critical && critical_seen.insert(node.id.clone()) {
            critical_ids.push(node.id.clone());
            if let Some(dw) = parsed_why
                && why_clauses.len() < 2
            {
                why_clauses.push(format!("{} ({})", node.id, dw.compact_guard_summary()));
            }
        }
    }
    if critical_ids.is_empty() {
        return None;
    }
    let preview: Vec<&str> = critical_ids.iter().take(3).map(String::as_str).collect();
    let why_suffix = if why_clauses.is_empty() {
        String::new()
    } else {
        format!(" Decision-Why: {}.", why_clauses.join(" || "))
    };
    Some(format!(
        "Chesterton's Fence [CRITICAL_FENCE]: `{}` is guarded by {} pinned/fix/decision-why Strata invariant(s) [{}].{why_suffix} Run causal_walk(action='fence') before altering guarded lines.",
        target.path,
        critical_ids.len(),
        preview.join(", "),
    ))
}
