use super::{
    ChiralRoleBinding, ConnectionRecord, HashMap, HashSet, KernelState, KnowledgeNode, Mutex,
    OnceLock, Path, PathBuf, PersistedKernelRuntime, PoisonError, Storage, WatchedAnchorEntry,
    hydrate_kernel_state_locked, kernel_runtime_path,
};

pub(super) fn load_persisted_runtime_locked(data_dir: &Path, k: &mut KernelState) {
    let path = kernel_runtime_path(data_dir);
    let disk_mtime = match std::fs::metadata(&path).and_then(|m| m.modified()) {
        Ok(mt) => Some(mt),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
        Err(err) => {
            tracing::error!(error = %err, path = %path.display(), "kernel-runtime.json metadata error");
            k.runtime_mtime = None;
            k.unread = Some(err.to_string());
            return;
        }
    };
    if k.runtime_mtime.is_some() && k.runtime_mtime == disk_mtime {
        return;
    }
    let bytes = match std::fs::read(&path) {
        Ok(b) => b,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            k.runtime_mtime = None;
            k.unread = None;
            return;
        }
        Err(err) => {
            tracing::error!(error = %err, path = %path.display(), "kernel-runtime.json read error; preserving in-memory state");
            k.runtime_mtime = None;
            k.unread = Some(err.to_string());
            return;
        }
    };
    let snap = match serde_json::from_slice::<PersistedKernelRuntime>(&bytes) {
        Ok(s) => s,
        Err(err) => {
            let quarantined = kernel_quarantine_path(data_dir);
            k.runtime_mtime = None;
            k.unread = None;
            if let Err(q_err) = std::fs::copy(&path, &quarantined) {
                tracing::error!(error = %q_err, src = %path.display(), dst = %quarantined.display(), "failed to quarantine corrupt kernel-runtime.json");
                k.unread = Some(format!(
                    "it is corrupt and could not be set aside ({q_err})"
                ));
            }
            tracing::error!(
                error = %err,
                path = %path.display(),
                quarantined = %quarantined.display(),
                "kernel-runtime.json corrupt; quarantined and preserved in-memory state"
            );
            return;
        }
    };
    k.runtime_mtime = disk_mtime;
    k.unread = None;
    for (agent, passport) in snap.passports {
        let branch_name = format!("branch:{agent}");
        k.branch_dag.fork("main", &branch_name);
        if let Some(items) = snap.subagent_produced.get(&agent) {
            for item in items {
                k.branch_dag.append(&branch_name, item.clone());
            }
        }
        k.passports.entry(agent).or_insert(passport);
    }
    for (agent, items) in snap.subagent_produced {
        k.subagent_produced.entry(agent).or_insert(items);
    }
    k.focusing_processes = snap.focusing_processes;
    k.conflict_holds = snap.conflict_holds;
    k.untangled_pairs = snap.untangled_pairs;
    for (slot_k, slot_v) in snap.slot_values {
        k.slot_values.entry(slot_k).or_insert(slot_v);
    }
    for (fk, fvals) in snap.facet_crossings {
        k.facet_crossings.entry(fk).or_insert(fvals);
    }
    for (gk, gset) in snap.galperin_verifications {
        k.galperin_verifications.entry(gk).or_default().extend(gset);
    }
}

/// Where a corrupt `kernel-runtime.json` is set aside. While it is there, records are missing.
pub(super) fn kernel_quarantine_path(data_dir: &Path) -> PathBuf {
    kernel_runtime_path(data_dir).with_extension("json.corrupt")
}

pub(super) fn persist_runtime_locked(data_dir: &Path, k: &mut KernelState) {
    if let Some(why) = &k.unread {
        tracing::error!(why = %why, "kernel-runtime.json is unread; not writing over it");
        return;
    }
    let dir = data_dir.join("reflex");
    if let Err(err) = std::fs::create_dir_all(&dir) {
        tracing::error!(error = %err, dir = %dir.display(), "failed to create reflex dir for kernel-runtime.json");
        return;
    }
    let snap = PersistedKernelRuntime {
        passports: k.passports.clone(),
        subagent_produced: k.subagent_produced.clone(),
        focusing_processes: k.focusing_processes.clone(),
        conflict_holds: k.conflict_holds.clone(),
        untangled_pairs: k.untangled_pairs.clone(),
        slot_values: k.slot_values.clone(),
        facet_crossings: k.facet_crossings.clone(),
        galperin_verifications: k.galperin_verifications.clone(),
    };
    let bytes = match serde_json::to_vec(&snap) {
        Ok(b) => b,
        Err(err) => {
            tracing::error!(error = %err, "failed to serialize kernel-runtime.json");
            return;
        }
    };
    let target = kernel_runtime_path(data_dir);
    let tmp = dir.join(format!("kernel-runtime.{}.tmp", std::process::id()));
    if let Err(err) = std::fs::write(&tmp, &bytes) {
        tracing::error!(error = %err, path = %tmp.display(), "failed to write temp kernel-runtime.json");
        return;
    }
    if let Err(ren_err) = std::fs::rename(&tmp, &target) {
        if let Err(fb_err) = std::fs::write(&target, &bytes) {
            tracing::error!(
                rename_error = %ren_err,
                fallback_error = %fb_err,
                path = %target.display(),
                "failed to persist kernel-runtime.json; runtime_mtime not advanced"
            );
            let _ = std::fs::remove_file(&tmp); // SILENT-OK: best-effort temp cleanup after logged fallback error
            return;
        }
        let _ = std::fs::remove_file(&tmp); // SILENT-OK: best-effort temp cleanup after fallback write
    }
    if let Ok(mt) = std::fs::metadata(&target).and_then(|m| m.modified()) {
        k.runtime_mtime = Some(mt);
    }
}

pub(super) fn kernel_registry() -> &'static Mutex<HashMap<PathBuf, KernelState>> {
    static REG: OnceLock<Mutex<HashMap<PathBuf, KernelState>>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(HashMap::new()))
}

pub(super) fn with_kernel<R>(
    storage: &Storage,
    hydrate: bool,
    persist: bool,
    f: impl FnOnce(&Path, &mut KernelState) -> R,
) -> R {
    let dir = storage.data_dir().to_path_buf();
    let mut reg = kernel_registry()
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let k = reg.entry(dir.clone()).or_default();
    if hydrate {
        hydrate_kernel_state_locked(storage, k);
    } else {
        load_persisted_runtime_locked(&dir, k);
    }
    let out = f(&dir, k);
    if persist {
        persist_runtime_locked(&dir, k);
    }
    out
}

pub(super) fn is_owner_tagged(tags: &[String]) -> bool {
    tags.iter()
        .any(|t| matches!(t.as_str(), "pinned" | "owner-directive" | "owner"))
}

pub(super) fn has_episode_failure_tag(tags: &[String]) -> bool {
    tags.iter().any(|t| {
        matches!(
            t.as_str(),
            "reflex-failure" | "operator-stop" | "failure" | "bug" | "regression"
        )
    })
}

pub(super) fn has_tangle_failure_tag(tags: &[String]) -> bool {
    tags.iter().any(|t| {
        matches!(
            t.as_str(),
            "reflex-failure" | "operator-stop" | "failure" | "regression"
        ) || t.starts_with("fail-")
    })
}

pub(super) fn has_verified_receipt_tag(tags: &[String]) -> bool {
    tags.iter().any(|t| {
        matches!(t.as_str(), "reflex-witness" | "commit-receipt" | "verified")
            || t.starts_with("tree-")
            || t.starts_with("execution-receipt:")
            || t.starts_with("fix-")
    })
}

pub(super) fn is_node_closed(node_id: &str, edges: &[ConnectionRecord]) -> bool {
    edges.iter().any(|e| {
        (e.source_id == node_id && e.link_type == "closed_by")
            || (e.target_id == node_id && (e.link_type == "closes" || e.link_type == "supersedes"))
    })
}

pub(super) fn is_non_tangle_node(node: &KnowledgeNode, edges: &[ConnectionRecord]) -> bool {
    let is_reopened = edges
        .iter()
        .any(|e| e.source_id == node.id && e.link_type == "reopened");
    let is_commit = node.node_type == "git_commit" || node.tags.iter().any(|t| t == "git-commit");
    is_reopened || has_tangle_failure_tag(&node.tags) || is_commit
}

pub(super) fn build_edge_index(
    edges: Vec<ConnectionRecord>,
) -> HashMap<String, Vec<ConnectionRecord>> {
    let mut map: HashMap<String, Vec<ConnectionRecord>> = HashMap::new();
    for edge in edges {
        if edge.source_id != edge.target_id {
            map.entry(edge.target_id.clone())
                .or_default()
                .push(edge.clone());
        }
        map.entry(edge.source_id.clone()).or_default().push(edge);
    }
    map
}

pub(super) fn edges_of<'a>(
    index: &'a HashMap<String, Vec<ConnectionRecord>>,
    id: &str,
) -> &'a [ConnectionRecord] {
    index.get(id).map_or(&[], Vec::as_slice)
}

pub(super) fn edge_tension_partner<'a>(
    node_id: &str,
    edge: &'a ConnectionRecord,
    non_tangle_ids: &HashSet<String>,
) -> Option<&'a str> {
    if edge.source_id == edge.target_id {
        return None;
    }
    if edge.link_type == "contradicts" {
        Some(if edge.source_id == node_id {
            edge.target_id.as_str()
        } else {
            edge.source_id.as_str()
        })
    } else if edge.link_type == "corrects"
        && edge.source_id == node_id
        && !non_tangle_ids.contains(node_id)
        && !non_tangle_ids.contains(&edge.target_id)
    {
        Some(edge.target_id.as_str())
    } else {
        None
    }
}

pub(super) fn normalize_rel_watch_path(raw: &str) -> String {
    let replaced = raw.trim().replace('\\', "/");
    replaced.trim_start_matches("./").to_string()
}

pub(super) fn watch_entry_key(repo_root: Option<&Path>, rel_path: &str) -> String {
    let root_key = repo_root.map_or_else(String::new, |p| {
        p.to_string_lossy()
            .replace('\\', "/")
            .trim_end_matches('/')
            .to_string()
    });
    format!("{root_key}::{rel_path}")
}

pub(super) fn resolve_watch_file(
    raw_file: &str,
    base_dir: Option<&Path>,
) -> Option<(String, String, Option<PathBuf>, PathBuf)> {
    let clean = raw_file.split('#').next().unwrap_or(raw_file).trim();
    if clean.is_empty() {
        return None;
    }
    let rel_norm = normalize_rel_watch_path(clean);
    if rel_norm.is_empty() {
        return None;
    }
    let (repo_root, full_path) = if Path::new(clean).is_absolute() {
        (None, PathBuf::from(clean))
    } else if let Some(base) = base_dir {
        (Some(base.to_path_buf()), base.join(&rel_norm))
    } else {
        (None, PathBuf::from(&rel_norm))
    };
    let key = watch_entry_key(repo_root.as_deref(), &rel_norm);
    Some((key, rel_norm, repo_root, full_path))
}

pub(super) fn paths_match_component_boundary(
    entry: &WatchedAnchorEntry,
    touched_raw: &str,
) -> bool {
    let touched = normalize_rel_watch_path(touched_raw);
    if touched.is_empty() {
        return false;
    }
    if Path::new(&touched).is_absolute() {
        let full_norm = entry.full_path.to_string_lossy().replace('\\', "/");
        if full_norm == touched {
            return true;
        }
        if let Some(root) = &entry.repo_root {
            let root_norm = root
                .to_string_lossy()
                .replace('\\', "/")
                .trim_end_matches('/')
                .to_string();
            if let Some(rest) = touched.strip_prefix(&root_norm)
                && let Some(stripped) = rest.strip_prefix('/')
            {
                return stripped == entry.rel_path;
            }
        }
        return false;
    }
    entry.rel_path == touched
}

#[derive(Debug, Clone)]
pub(super) struct TypedSlotDecl {
    pub(super) scope: String,
    pub(super) subj: String,
    pub(super) attr: String,
    pub(super) val: String,
    pub(super) binding: ChiralRoleBinding,
}
