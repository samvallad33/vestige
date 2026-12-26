use super::{
    Arc, BTreeMap, DateTime, GitQuery, HashSet, Hop, Path, PathBuf, Reached, StartPoint, StartRow,
    Storage, Utc, Value, collect_in_scope_edges, commit_sha, git_root_of, in_scope, json,
    node_commit_sha, registry_path_without_local_vcs,
};

pub(super) fn git_root_from_touchers(
    storage: &Arc<Storage>,
    scope: &str,
    files: &[String],
) -> Result<Option<PathBuf>, String> {
    let file_set: HashSet<&str> = files.iter().map(String::as_str).collect();
    let raw_sources = collect_in_scope_edges(storage, scope, |source, target, kind| {
        if kind != "touched" {
            return None;
        }
        let path = target.strip_prefix("file:")?;
        file_set.contains(path).then(|| source.to_string())
    })?;
    let mut seen = HashSet::new();
    for source_id in raw_sources {
        if seen.insert(source_id.clone())
            && let Some(node) = storage
                .get_node(&source_id)
                .map_err(|err| err.to_string())?
            && let Some(root) = git_root_of(&node)
        {
            return Ok(Some(root));
        }
    }
    Ok(None)
}

pub(super) fn git_admissible(storage: &Arc<Storage>, id: &str, git: &GitQuery) -> bool {
    if id.starts_with("file:")
        || id.starts_with("hunk:")
        || id.starts_with("pkg:")
        || id.starts_with("upstream:")
    {
        return false;
    }
    let resolved_evidence =
        !git.files.is_empty() || !git.anchors.is_empty() || !git.blame_shas.is_empty();
    if resolved_evidence && git.failure_commit_id.as_deref() == Some(id) {
        return false;
    }
    if let Some(failure_time) = git.failure_time
        && let Ok(Some(node)) = storage.get_node(id)
        && node.valid_from.is_some_and(|valid| valid > failure_time)
    {
        return false;
    }
    true
}

pub(super) fn reverted_after(
    storage: &Arc<Storage>,
    id: &str,
    failure_time: Option<DateTime<Utc>>,
) -> bool {
    let Some(failure_time) = failure_time else {
        return false;
    };
    let Ok(edges) = storage.get_connections_for_memory(id) else {
        return false;
    };
    edges.into_iter().any(|edge| {
        edge.link_type == "corrects"
            && edge.target_id == id
            && storage
                .get_node(&edge.source_id)
                .ok()
                .flatten()
                .and_then(|rev| rev.valid_from)
                .is_some_and(|valid| valid > failure_time)
    })
}

pub(super) fn touched_line(
    storage: &Arc<Storage>,
    id: &str,
    files: &[String],
    line: Option<u32>,
) -> bool {
    let Some(line) = line else {
        return false;
    };
    let Ok(edges) = storage.get_connections_for_memory(id) else {
        return false;
    };
    for edge in edges {
        if edge.link_type != "touched" || edge.source_id != id {
            continue;
        }
        let Some((file, span)) = edge
            .target_id
            .strip_prefix("hunk:")
            .and_then(|rest| rest.rsplit_once(':'))
        else {
            continue;
        };
        if !files.iter().any(|candidate| candidate == file) {
            continue;
        }
        if let Some((start_s, len_s)) = span.split_once('+')
            && let (Ok(start), Ok(len)) = (start_s.parse::<u32>(), len_s.parse::<u32>())
            && len > 0
            && line >= start
            && line < start.saturating_add(len)
        {
            return true;
        }
    }
    false
}

pub(super) fn edge_rank(path: &[Hop]) -> u8 {
    match path.last().map(|hop| hop.link_type.as_str()) {
        Some("corrects") => 0,
        Some("touched") => 1,
        Some("derived_from") => 2,
        _ => 3,
    }
}

pub(super) fn git_rank(
    storage: &Arc<Storage>,
    cause: &Reached,
    git: &GitQuery,
) -> (u8, u8, u8, i64, u32, u8, i64, String) {
    let node = storage.get_node(&cause.id).ok().flatten();
    let sha = node.as_ref().and_then(commit_sha);
    let reverted = u8::from(!reverted_after(storage, &cause.id, git.failure_time));
    let blame = u8::from(!sha.as_ref().is_some_and(|s| git.blame_shas.contains(s)));
    let hunk = u8::from(!touched_line(storage, &cause.id, &git.files, git.line));
    // Newest first. Every other cause sorts after the lessons.
    let lesson = match node.as_ref() {
        Some(n)
            if cause.depth == 1
                && cause
                    .path
                    .last()
                    .is_some_and(|hop| hop.target_id.starts_with("file:"))
                && super::super::lessons::is_lesson(n) =>
        {
            n.created_at.timestamp_millis().saturating_neg()
        }
        _ => i64::MAX,
    };
    let gap = match (git.failure_time, node.as_ref().and_then(|n| n.valid_from)) {
        (Some(failure), Some(commit)) if commit <= failure => {
            (failure - commit).num_milliseconds().max(0)
        }
        _ => i64::MAX,
    };
    (
        reverted,
        blame,
        hunk,
        lesson,
        cause.depth,
        edge_rank(&cause.path),
        gap,
        cause.id.clone(),
    )
}

pub(super) fn git_structure(
    storage: &Arc<Storage>,
    causes: &[Reached],
    git: &GitQuery,
) -> BTreeMap<String, Value> {
    let mut out = BTreeMap::new();
    for cause in causes {
        let node = storage.get_node(&cause.id).ok().flatten();
        let sha = node.as_ref().and_then(commit_sha);
        out.insert(
            cause.id.clone(),
            json!({
                "sha": sha,
                "revertedAfterFailure": reverted_after(storage, &cause.id, git.failure_time),
                "blameOfLine": sha.as_ref().is_some_and(|s| git.blame_shas.contains(s)),
                "touchedFailingHunk": touched_line(storage, &cause.id, &git.files, git.line),
                "hop": cause.depth,
                "edge": cause.path.last().map(|hop| hop.link_type.as_str()),
                "lockfile": lockfile_of(storage, &cause.id),
            }),
        );
    }
    out
}

pub(super) fn lockfile_of(storage: &Arc<Storage>, id: &str) -> Option<Value> {
    let edges = storage.get_connections_for_memory(id).ok()?;
    let mut touched = Vec::new();
    let mut replaced = Vec::new();
    for edge in edges {
        if edge.source_id != id {
            continue;
        }
        let Some(package) = parse_package_anchor(&edge.target_id) else {
            continue;
        };
        if edge.link_type == "touched" {
            touched.push(package);
        } else if edge.link_type == "supersedes" {
            replaced.push(package);
        }
    }
    for new in &touched {
        if let Some(old) = replaced.iter().find(|old| {
            old.ecosystem == new.ecosystem && old.name == new.name && old.version != new.version
        }) {
            return Some(json!({
                "ecosystem": new.ecosystem,
                "package": new.name,
                "from": old.version,
                "to": new.version,
            }));
        }
    }
    None
}

pub(super) struct PackageAnchor {
    pub(super) ecosystem: String,
    pub(super) name: String,
    pub(super) version: String,
}

pub(super) fn parse_package_anchor(id: &str) -> Option<PackageAnchor> {
    let (head, version) = id.strip_prefix("pkg:")?.rsplit_once('@')?;
    let (ecosystem, name) = head.split_once(':')?;
    (!ecosystem.is_empty() && !name.is_empty() && !version.is_empty()).then(|| PackageAnchor {
        ecosystem: ecosystem.to_string(),
        name: name.to_string(),
        version: version.to_string(),
    })
}

pub(super) fn upstream_note_for(
    storage: &Arc<Storage>,
    rows: &[StartRow],
    causes: &[Reached],
) -> Option<String> {
    if rows.iter().any(|row| {
        row.locator
            .as_ref()
            .is_some_and(|loc| registry_path_without_local_vcs(&loc.path))
    }) {
        return Some(
            "no local .cargo_vcs_info.json or package.json gitHead for the registry path; the upstream commit range was not recorded and nothing was fetched"
                .to_string(),
        );
    }
    let lockfile_cause = causes.iter().any(|cause| {
        storage
            .get_connections_for_memory(&cause.id)
            .is_ok_and(|edges| {
                edges.iter().any(|e| {
                    e.source_id == cause.id
                        && e.link_type == "touched"
                        && e.target_id.starts_with("pkg:")
                }) && !edges.iter().any(|e| {
                    e.source_id == cause.id
                        && e.link_type == "anchored_to"
                        && e.target_id.starts_with("upstream:")
                })
            })
    });
    lockfile_cause.then(|| {
        "no local .cargo_vcs_info.json or package.json gitHead for the lockfile bump; the upstream old..new range was not recorded and nothing was fetched"
            .to_string()
    })
}

pub(super) fn extend_revert_ancestry(
    storage: &Arc<Storage>,
    scope: &str,
    git: &GitQuery,
    nodes: &mut Vec<Reached>,
    causes: &mut Vec<Reached>,
) -> Option<String> {
    let (Some(failure_sha), Some(root), Some(failure_id)) = (
        git.failure_sha.as_deref(),
        git.root.as_ref(),
        git.failure_commit_id.as_deref(),
    ) else {
        return None;
    };
    if !git.active || !root.is_dir() {
        return None;
    }
    let edges = storage.get_all_connections().ok()?;
    let mut missing_objects = false;
    let mut added = Vec::new();
    for edge in edges {
        if edge.link_type != "corrects"
            || edge.source_id == edge.target_id
            || edge.target_id == failure_id
            || causes.iter().any(|cause| cause.id == edge.target_id)
            || !in_scope(storage.as_ref(), &edge.source_id, scope).unwrap_or(false)
            || !in_scope(storage.as_ref(), &edge.target_id, scope).unwrap_or(false)
        {
            continue;
        }
        let (Ok(Some(revert)), Ok(Some(cause))) = (
            storage.get_node(&edge.source_id),
            storage.get_node(&edge.target_id),
        ) else {
            continue;
        };
        let (Some(revert_sha), Some(cause_sha)) = (commit_sha(&revert), commit_sha(&cause)) else {
            continue;
        };
        if revert_sha == failure_sha || cause_sha == failure_sha {
            continue;
        }
        match crate::tools::repo_ingest::git_is_ancestor(root, &cause_sha, failure_sha) {
            Ok(true) => added.push((edge.target_id, edge.source_id)),
            Err(_) => missing_objects = true,
            Ok(false) => {}
        }
    }
    let failure_node = nodes.iter().find(|node| node.id == failure_id);
    let from = failure_node.map_or_default(|node| node.from.clone());
    let depth = failure_node.map_or(1, |node| node.depth.saturating_add(1));
    for (cause_id, revert_id) in added {
        if nodes.iter().any(|node| node.id == cause_id) {
            continue;
        }
        let start = from
            .first()
            .cloned()
            .unwrap_or_else(|| failure_id.to_string());
        let path = vec![Hop {
            source_id: revert_id,
            target_id: cause_id.clone(),
            link_type: "corrects".into(),
        }];
        nodes.push(Reached {
            id: cause_id.clone(),
            depth,
            path: path.clone(),
            start: start.clone(),
            from: from.clone(),
        });
        causes.push(Reached {
            id: cause_id,
            depth,
            path,
            start,
            from: from.clone(),
        });
    }
    missing_objects.then(|| {
        "a revert's ancestry could not be checked because a commit object is not in the local repository; nothing was fetched".to_string()
    })
}

pub(super) fn apply_version_range(
    storage: &Arc<Storage>,
    points: Option<&[StartPoint]>,
    nodes: &mut Vec<Reached>,
    causes: &mut Vec<Reached>,
) -> Option<Value> {
    let (worked_in, broke_in, repo) = points?.iter().find_map(|point| match point {
        StartPoint::VersionRange {
            worked_in,
            broke_in,
            repo,
            ..
        } => Some((worked_in.as_str(), broke_in.as_str(), repo.as_str())),
        _ => None,
    })?;
    let window = match crate::tools::repo_ingest::first_parent_rev_list(
        Path::new(repo),
        worked_in,
        broke_in,
    ) {
        Ok(window) => window,
        Err(err) => {
            return Some(json!({
                "workedIn": worked_in,
                "brokeIn": broke_in,
                "repo": repo,
                "good": Value::Null,
                "bad": Value::Null,
                "excluded": 0,
                "excludedShas": [],
                "because": err,
            }));
        }
    };
    let mut excluded = Vec::new();
    causes.retain(|cause| match node_commit_sha(storage, &cause.id) {
        Some(sha) if !window.shas.contains(&sha) => {
            excluded.push(sha);
            false
        }
        _ => true,
    });
    let dropped: HashSet<&str> = excluded.iter().map(String::as_str).collect();
    nodes.retain(|node| {
        node_commit_sha(storage, &node.id).is_none_or(|sha| !dropped.contains(sha.as_str()))
    });
    let because = if excluded.is_empty() {
        format!(
            "no commit candidate was outside git rev-list --first-parent {}..{}",
            window.good, window.bad
        )
    } else {
        format!(
            "{} commit(s) excluded: outside git rev-list --first-parent {}..{}",
            excluded.len(),
            window.good,
            window.bad
        )
    };
    Some(json!({
        "workedIn": worked_in,
        "brokeIn": broke_in,
        "repo": repo,
        "good": window.good,
        "bad": window.bad,
        "excluded": excluded.len(),
        "excludedShas": excluded,
        "because": because,
    }))
}
