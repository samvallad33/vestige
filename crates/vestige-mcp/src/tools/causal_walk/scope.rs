use super::{
    Arc, HashSet, KnowledgeNode, PathBuf, PathLoc, Revision, StartPoint, Storage, VecDeque,
    in_scope,
};

pub(super) fn recorded_package(path: &str, recorded: &HashSet<String>) -> Option<String> {
    let (ecosystem, name, version) = vestige_core::advanced::git_records::registry_package(path)?;
    let id = vestige_core::advanced::git_records::package_anchor_id(&ecosystem, &name, &version);
    recorded.contains(&id).then_some(id)
}

pub(super) fn collect_in_scope_edges<T>(
    storage: &Arc<Storage>,
    scope: &str,
    mut on_edge: impl FnMut(&str, &str, &str) -> Option<T>,
) -> Result<Vec<T>, String> {
    if let Some(items) = crate::strata_memory::read_store(storage.as_ref(), |store| {
        let mut out = Vec::new();
        for edge in store.edge_list() {
            if store.node_record(&edge.source_id).is_some_and(|rec| {
                rec.is_live() && rec.superseded_by.is_none() && rec.scope == scope
            }) && let Some(item) = on_edge(&edge.source_id, &edge.target_id, &edge.link_type)
            {
                out.push(item);
            }
        }
        out
    }) {
        return Ok(items);
    }
    let mut out = Vec::new();
    for edge in storage
        .get_all_connections()
        .map_err(|err| err.to_string())?
    {
        if let Some(item) = on_edge(&edge.source_id, &edge.target_id, &edge.link_type)
            && in_scope(storage.as_ref(), &edge.source_id, scope)?
        {
            out.push(item);
        }
    }
    Ok(out)
}

pub(super) fn package_anchors_in_scope(
    storage: &Arc<Storage>,
    scope: &str,
) -> Result<HashSet<String>, String> {
    Ok(collect_in_scope_edges(storage, scope, |_, target, kind| {
        ((kind == "touched" || kind == "supersedes") && target.starts_with("pkg:"))
            .then(|| target.to_string())
    })?
    .into_iter()
    .collect())
}

pub(super) fn bfs_packages_on_parents<F>(
    start: &str,
    max_depth: u32,
    mut edges_of: F,
) -> Result<Vec<String>, String>
where
    F: FnMut(&str) -> Result<Vec<(String, String, String)>, String>,
{
    let mut out = Vec::new();
    let mut seen_nodes = HashSet::new();
    let mut seen_pkg = HashSet::new();
    let mut queue = VecDeque::from([(start.to_string(), 0u32)]);
    while let Some((id, depth)) = queue.pop_front() {
        if !seen_nodes.insert(id.clone()) || depth > max_depth {
            continue;
        }
        for (source_id, target_id, link_type) in edges_of(&id)? {
            if link_type == "touched"
                && source_id == id
                && target_id.starts_with("pkg:")
                && seen_pkg.insert(target_id.clone())
            {
                out.push(target_id);
            } else if link_type == "derived_from" && source_id == id && depth < max_depth {
                queue.push_back((target_id, depth + 1));
            }
        }
    }
    Ok(out)
}

pub(super) fn packages_on_parent_chain(
    storage: &Arc<Storage>,
    start: &str,
    max_depth: u32,
) -> Result<Vec<String>, String> {
    if let Some(res) = crate::strata_memory::read_store(storage.as_ref(), |store| {
        bfs_packages_on_parents(start, max_depth, |id| {
            Ok(store
                .get_connections_for_memory(id)
                .into_iter()
                .map(|e| (e.source_id, e.target_id, e.link_type))
                .collect())
        })
    }) {
        return res;
    }
    bfs_packages_on_parents(start, max_depth, |id| {
        storage
            .get_connections_for_memory(id)
            .map(|v| {
                v.into_iter()
                    .map(|e| (e.source_id, e.target_id, e.link_type))
                    .collect()
            })
            .map_err(|err| err.to_string())
    })
}

pub(super) fn file_miss_reason(loc: &PathLoc) -> String {
    let shown = match loc.line {
        Some(line) => format!("{}:{line}", loc.path),
        None => loc.path.clone(),
    };
    format!(
        "no recorded file anchor matches `{shown}` by exact path (a bare file name does not match). ingest_repo records file:<repo-relative path> from the diff; add node_id to walk a memory instead"
    )
}

pub(super) fn file_anchors_in_scope(
    storage: &Arc<Storage>,
    scope: &str,
) -> Result<Vec<(String, String)>, String> {
    let raw = collect_in_scope_edges(storage, scope, |_, target, kind| {
        if kind != "touched" {
            return None;
        }
        let path = target.strip_prefix("file:")?;
        (!path.is_empty()).then(|| (target.to_string(), path.to_string()))
    })?;
    let mut seen = HashSet::new();
    Ok(raw
        .into_iter()
        .filter(|(target, _)| seen.insert(target.clone()))
        .collect())
}

pub(super) fn match_paths(reported: &str, recorded: &[(String, String)]) -> Vec<(String, String)> {
    let reported = normalize_path(reported);
    let exact: Vec<(String, String)> = recorded
        .iter()
        .filter(|(_, path)| path == &reported)
        .cloned()
        .collect();
    if !exact.is_empty() {
        return exact;
    }
    recorded
        .iter()
        .filter(|(_, path)| paths_identify(&reported, path))
        .cloned()
        .collect()
}

pub(super) fn paths_identify(reported: &str, recorded: &str) -> bool {
    if reported == recorded {
        return true;
    }
    let rep: Vec<&str> = reported.split('/').filter(|p| !p.is_empty()).collect();
    let rec: Vec<&str> = recorded.split('/').filter(|p| !p.is_empty()).collect();
    rep.iter()
        .rev()
        .zip(rec.iter().rev())
        .take_while(|(l, r)| l == r)
        .count()
        >= 2
}

pub(super) fn normalize_path(path: &str) -> String {
    path.trim()
        .replace('\\', "/")
        .trim_start_matches("./")
        .to_string()
}

pub(super) fn split_frame(frame: &str) -> (String, Option<u32>) {
    let frame = frame.trim();
    let Some((rest, last)) = frame.rsplit_once(':') else {
        return (frame.to_string(), None);
    };
    if parse_line(last).is_none() || rest.is_empty() {
        return (frame.to_string(), None);
    }
    if let Some((path, mid)) = rest.rsplit_once(':')
        && parse_line(mid).is_some()
        && !path.is_empty()
    {
        return (path.to_string(), parse_line(mid));
    }
    (rest.to_string(), parse_line(last))
}

pub(super) fn parse_line(text: &str) -> Option<u32> {
    (!text.is_empty() && text.bytes().all(|b| b.is_ascii_digit()))
        .then(|| text.parse::<u32>().ok())
        .flatten()
        .filter(|line| *line > 0)
}

pub(super) fn locator_of(point: &StartPoint) -> Option<PathLoc> {
    match point {
        StartPoint::StackFrame { frame, .. } => {
            let (path, line) = split_frame(frame);
            let path = normalize_path(&path);
            (!path.is_empty()).then_some(PathLoc { path, line })
        }
        StartPoint::FailingTest { name, .. } => failing_test_path(name).map(|path| PathLoc {
            path: normalize_path(&path),
            line: None,
        }),
        _ => None,
    }
}

pub(super) fn failing_test_path(name: &str) -> Option<String> {
    let file = name
        .trim()
        .split("::")
        .next()
        .unwrap_or("")
        .split_whitespace()
        .next()
        .unwrap_or("");
    (file.contains('/') || file.contains('\\') || file.contains('.')).then(|| file.to_string())
}

pub(super) fn full_sha(sha: &str) -> bool {
    sha.len() == 40 && sha.bytes().all(|b| b.is_ascii_hexdigit())
}

pub(super) fn commit_sha(node: &KnowledgeNode) -> Option<String> {
    node.tags.iter().find_map(|tag| {
        let sha = tag.strip_prefix("commit:")?;
        full_sha(sha).then(|| sha.to_ascii_lowercase())
    })
}

pub(super) fn git_root_of(node: &KnowledgeNode) -> Option<PathBuf> {
    node.tags.iter().find_map(|tag| {
        tag.strip_prefix(crate::tools::repo_ingest::GIT_ROOT_PREFIX)
            .filter(|path| !path.is_empty())
            .map(PathBuf::from)
    })
}

pub(super) fn failure_revision(
    storage: &Arc<Storage>,
    id: &str,
) -> Result<Option<Revision>, String> {
    let edges = storage
        .get_connections_for_memory(id)
        .map_err(|err| err.to_string())?;
    let mut best: Option<Revision> = None;
    for edge in edges {
        if edge.link_type != "derived_from" || edge.source_id != id {
            continue;
        }
        let Some(node) = storage
            .get_node(&edge.target_id)
            .map_err(|err| err.to_string())?
        else {
            continue;
        };
        let (Some(sha), Some(time)) = (commit_sha(&node), node.valid_from) else {
            continue;
        };
        if best.as_ref().is_none_or(|have| time >= have.time) {
            best = Some(Revision {
                id: node.id.clone(),
                sha,
                time,
                root: git_root_of(&node),
            });
        }
    }
    Ok(best)
}
