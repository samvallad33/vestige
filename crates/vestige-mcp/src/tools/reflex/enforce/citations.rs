use super::*;

pub(in crate::tools::reflex) fn apply_valve(
    blocks: u32,
    reasons: &[String],
) -> (Option<String>, u32, bool) {
    if reasons.is_empty() {
        return (None, blocks, false);
    }
    let next = blocks.saturating_add(1);
    let mut out = format!("Stop block #{next} | Open debts ({}):", reasons.len());
    for (idx, reason) in reasons.iter().enumerate() {
        let _ = // SILENT-OK: writing to a String cannot fail
            std::fmt::Write::write_fmt(&mut out, format_args!("\n{}. {}", idx + 1, reason.trim()));
    }
    out.push_str("\nTake the next step now.");
    (Some(out), next, next >= 3)
}

pub(super) fn citation_reasons(
    storage: &Arc<Storage>,
    retired: &[super::super::stale::Retirement],
    held: &HashSet<String>,
    known_repo_files: &[String],
    touched_repo_roots: &[String],
    inp: &Input,
    probes: &ExternalProbes,
) -> Vec<String> {
    let text = &inp.last_assistant_message;
    if text.is_empty() {
        return Vec::new();
    }
    let handles = memory_handles(text);
    let mut reasons = Vec::new();
    if !handles.is_empty() {
        match SupersessionIndex::load(storage) {
            Ok(sup) => {
                for handle in handles {
                    reasons.extend(memory_reason_with_index(
                        storage, retired, &handle, held, &sup,
                    ));
                    if reasons.len() >= 8 {
                        break;
                    }
                }
            }
            Err(err) => {
                reasons.push(format!(
                    "Turn blocked [OP-STORAGE-ERR]: failed to verify cited memory handles ({err})."
                ));
            }
        }
    }
    for sha in &probes.missing_commits {
        reasons.push(format!(
            "Turn blocked: commit {sha} is not in this repository."
        ));
    }
    let mut known_repo_roots: Vec<String> = known_repo_files
        .iter()
        .filter_map(|p| {
            let norm = p.replace('\\', "/");
            (norm.starts_with('/') || has_win_drive_prefix(&norm))
                .then(|| find_git_root_for(&canonicalize_deepest_path(&norm)))
                .flatten()
        })
        .collect();
    for root in touched_repo_roots {
        push_unique(&mut known_repo_roots, root);
    }
    for path in &probes.missing_files {
        let clean = strip_file_line_col_suffix(path.trim()).replace('\\', "/");
        if known_repo_files
            .iter()
            .any(|k| k == &clean || k.ends_with(&format!("/{clean}")))
            || known_repo_roots
                .iter()
                .any(|root| Path::new(root).join(&clean).exists())
        {
            continue;
        }
        reasons.push(format!("Turn blocked: file {path} is not on disk."));
    }
    reasons.truncate(8);
    reasons
}

pub(super) fn memory_reason_with_index(
    storage: &Arc<Storage>,
    retired: &[super::super::stale::Retirement],
    handle: &str,
    _held: &HashSet<String>,
    sup: &SupersessionIndex,
) -> Vec<String> {
    let id = match classify_handle_with_index(storage, retired, handle, sup) {
        HandleDisposition::Replaced(named) => {
            return vec![format!("Turn blocked: {handle} was replaced by {named}.")];
        }
        HandleDisposition::Suppressed => {
            return vec![format!("Turn blocked: {handle} is suppressed.")];
        }
        HandleDisposition::Missing => {
            return vec![format!("Turn blocked: {handle} is missing.")];
        }
        HandleDisposition::Live(id) => id,
    };
    if let Some(node) = storage.get_node(&id).ok().flatten()
        && node.tags.iter().any(|t| {
            t.eq_ignore_ascii_case("unverified")
                || t.eq_ignore_ascii_case("quarantined")
                || t == "unverified-receipt"
        })
        && claim_state(storage, &id) == Claim::Unverified
    {
        return vec![format!(
            "Turn blocked: decision {id} has no execution receipt; it is an unverified claim."
        )];
    }
    Vec::new()
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Claim {
    NotADecision,
    Verified,
    Unverified,
}

pub(super) fn claim_state(storage: &Arc<Storage>, id: &str) -> Claim {
    let node = match storage.get_node(id) {
        Ok(Some(n)) => n,
        Ok(None) => return Claim::NotADecision,
        Err(err) => {
            tracing::warn!(id, error = %err, "claim_state: storage read error; failing closed as Unverified");
            return Claim::Unverified;
        }
    };
    if node.node_type != "decision" && !node.tags.iter().any(|t| t == "decision") {
        return Claim::NotADecision;
    }
    if has_execution_receipt(storage, &node) {
        Claim::Verified
    } else {
        Claim::Unverified
    }
}

pub(super) fn has_execution_receipt(
    storage: &Arc<Storage>,
    node: &vestige_core::KnowledgeNode,
) -> bool {
    for tag in &node.tags {
        if tag == "reflex-witness" || tag.starts_with("tree-") {
            return true;
        }
        if let Some(rest) = tag.strip_prefix("execution-receipt:").map(str::trim)
            && !rest.is_empty()
            && rest != node.id
        {
            if storage
                .receipt_attestation_status(rest)
                .ok()
                .flatten()
                .is_some()
            {
                return true;
            }
            let resolved_node = storage.get_node(rest).ok().flatten().or_else(|| {
                let ids = storage.resolve_handle(rest).ids;
                (ids.len() == 1)
                    .then(|| ids.first())
                    .flatten()
                    .and_then(|id| storage.get_node(id).ok().flatten())
            });
            if let Some(rnode) = resolved_node
                && rnode.id != node.id
                && !rnode
                    .tags
                    .iter()
                    .any(|t| t.starts_with("fail-") || t == "unverified-receipt")
                && rnode.tags.iter().any(|t| {
                    matches!(
                        t.as_str(),
                        "witness"
                            | "vestige-witness"
                            | "reflex-witness"
                            | "commit-receipt"
                            | "commit-receipt-auto"
                    ) || t.starts_with("tree-")
                })
            {
                return true;
            }
        }
    }
    let Ok(edges) = storage.get_connections_for_memory(&node.id) else {
        return false;
    };
    for edge in edges {
        if !matches!(
            edge.link_type.as_str(),
            "closes" | "derived_from" | "evidence_of"
        ) {
            continue;
        }
        let other = if edge.source_id == node.id {
            edge.target_id.as_str()
        } else {
            edge.source_id.as_str()
        };
        if let Some(peer) = storage.get_node(other).ok().flatten()
            && peer.tags.iter().any(|t| {
                t == "reflex-witness" || t.starts_with("tree-") || t.starts_with("op-receipt-")
            })
        {
            return true;
        }
    }
    false
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum HandleDisposition {
    Live(String),
    Replaced(String),
    Suppressed,
    Missing,
}

pub(super) struct SupersessionIndex {
    pub(super) next_by_old: HashMap<String, String>,
    pub(super) superseded: HashSet<String>,
}

impl SupersessionIndex {
    pub(super) fn load(storage: &Arc<Storage>) -> Result<Self, String> {
        let pairs = storage.supersession_pairs().map_err(|err| {
            tracing::error!(error = %err, "SupersessionIndex::load failed on supersession_pairs");
            format!("supersession_pairs: {err}")
        })?;
        let mut next_by_old = HashMap::with_capacity(pairs.len());
        for (old, new) in pairs {
            next_by_old.entry(old).or_insert(new);
        }
        let superseded = storage.superseded_node_ids().map_err(|err| {
            tracing::error!(error = %err, "SupersessionIndex::load failed on superseded_node_ids");
            format!("superseded_node_ids: {err}")
        })?;
        Ok(Self {
            next_by_old,
            superseded,
        })
    }
}

pub(super) fn classify_handle_with_index(
    storage: &Arc<Storage>,
    retired: &[super::super::stale::Retirement],
    handle: &str,
    sup: &SupersessionIndex,
) -> HandleDisposition {
    let pair_map = &sup.next_by_old;
    let superseded = &sup.superseded;
    if handle.starts_with("eff-") && storage.get_receipt(handle).ok().flatten().is_some() {
        return HandleDisposition::Live(handle.to_string());
    }
    let edge_successor = |target: &str| -> Option<String> {
        storage
            .get_connections_for_memory(target)
            .unwrap_or_default()
            .into_iter()
            .find_map(|edge| {
                (edge.link_type == "supersedes"
                    && edge.target_id == target
                    && edge.source_id != target
                    && !superseded.contains(&edge.source_id)
                    && storage.resolve_handle(&edge.source_id).ids.len() == 1)
                    .then_some(edge.source_id)
            })
    };

    let start = if superseded.contains(handle) || pair_map.contains_key(handle) {
        Some(handle.to_string())
    } else {
        match storage.resolve_handle(handle).ids.as_slice() {
            [single] => Some(single.clone()),
            _ => None,
        }
    };

    if let Some(id) = start {
        if superseded.contains(&id) || pair_map.contains_key(id.as_str()) {
            let mut cur = id.clone();
            let mut visited = HashSet::from([cur.clone()]);
            for _ in 0..8 {
                let Some(next) = pair_map.get(cur.as_str()) else {
                    break;
                };
                if next.is_empty() || !visited.insert(next.clone()) {
                    break;
                }
                cur.clone_from(next);
            }
            if cur != id
                && !cur.is_empty()
                && !superseded.contains(&cur)
                && storage.resolve_handle(&cur).ids.len() == 1
            {
                return HandleDisposition::Replaced(cur);
            }
            if let Some(succ) = edge_successor(&id) {
                return HandleDisposition::Replaced(succ);
            }
            return HandleDisposition::Suppressed;
        }
        if let Some(succ) = edge_successor(&id) {
            return HandleDisposition::Replaced(succ);
        }
        return HandleDisposition::Live(id);
    }

    if let Some(entry) = retired.iter().find(|r| r.old == handle) {
        if entry.how.contains("suppressed") {
            return HandleDisposition::Suppressed;
        }
        if let Some(next) = entry.new.as_deref().filter(|s| !s.is_empty()) {
            return HandleDisposition::Replaced(next.to_string());
        }
    }
    HandleDisposition::Missing
}
