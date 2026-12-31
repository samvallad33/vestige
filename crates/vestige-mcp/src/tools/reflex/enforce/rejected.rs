use super::*;

/// `rel` and, for a Rust file, the module files that own it. Code split out of `foo.rs` into
/// `foo/*.rs` stays guarded by the decisions anchored to `foo.rs` or `foo/mod.rs`.
pub(super) fn anchor_paths(rel: &str) -> Vec<String> {
    let mut out = vec![rel.to_string()];
    if is_rust_file(rel) {
        let mut inner = rel;
        while let Some((dir, _)) = inner.rsplit_once('/') {
            out.push(format!("{dir}.rs"));
            out.push(format!("{dir}/mod.rs"));
            inner = dir;
        }
    }
    out
}

fn is_rust_file(rel: &str) -> bool {
    Path::new(rel)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("rs"))
}

fn file_handles(norm_file: &str, candidate: &str) -> Vec<String> {
    let cand_clean = candidate.trim().trim_start_matches("./").replace('\\', "/");
    let mut handles = Vec::new();
    for path in [norm_file, cand_clean.as_str()] {
        if !path.is_empty() {
            for anchor in anchor_paths(path) {
                push_unique(&mut handles, &format!("file:{anchor}"));
            }
        }
    }
    handles
}

/// Files on disk in the folder of the module `rel` declares, so that shell writes to them are
/// protected like writes to `rel` itself.
fn module_child_files(root: &str, rel: &str) -> Vec<String> {
    let Some(stem) = rel.strip_suffix(".rs") else {
        return Vec::new();
    };
    let dir = stem.strip_suffix("/mod").unwrap_or(stem);
    let mut pending = vec![dir.to_string()];
    let mut out = Vec::new();
    while let Some(folder) = pending.pop() {
        let Ok(entries) = std::fs::read_dir(Path::new(root).join(&folder)) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = format!("{folder}/{}", entry.file_name().to_string_lossy());
            if entry.path().is_dir() {
                pending.push(path);
            } else if is_rust_file(&path) && path != rel {
                out.push(path);
            }
        }
    }
    out.sort();
    out
}

pub(super) fn check_counterfactual_rejected_alternatives_with_scope(
    storage: &Storage,
    norm_file: &str,
    candidate: &str,
    old_text: Option<&str>,
    new_body: &str,
    repo: &RepoScope,
    retired_opt: Option<&HashSet<String>>,
) -> Option<String> {
    if new_body.trim().is_empty() {
        return None;
    }
    let owned_retired;
    let retired = if let Some(r) = retired_opt {
        r
    } else {
        owned_retired = match storage.superseded_node_ids() {
            Ok(ids) => ids,
            Err(err) => {
                return Some(format!(
                    "Vestige Counterfactual Gate [OP-REJECTED-ALT]: failed to load superseded_node_ids for `{norm_file}` ({err}); failing closed."
                ));
            }
        };
        &owned_retired
    };
    let mut seen_ids = HashSet::new();
    for h in file_handles(norm_file, candidate) {
        for id in storage.resolve_handle(&h).ids {
            if !seen_ids.insert(id.clone()) || retired.contains(&id) {
                continue;
            }
            let node = match storage.get_node(&id) {
                Ok(Some(n)) => n,
                Ok(None) => continue,
                Err(err) => {
                    return Some(format!(
                        "Vestige Counterfactual Gate [OP-REJECTED-ALT]: failed to read Decision-Why node `{id}` for `{norm_file}` ({err}); failing closed."
                    ));
                }
            };
            if node.suppression_count > 0 || !node.is_currently_valid() {
                continue;
            }
            if !repo.matches(&node.tags) {
                continue;
            }
            if let Some(dw) = vestige_core::codebase::DecisionWhy::parse_from_content(&node.content)
                && let Some((tok, why)) = dw.check_counterfactual_violation(old_text, new_body)
            {
                let reason_txt = if why.trim().is_empty() {
                    dw.invariant.as_str()
                } else {
                    why.as_str()
                };
                return Some(format!(
                    "Vestige Counterfactual Gate [OP-REJECTED-ALT]: Edit to `{norm_file}` re-introduces rejected value `{tok}` forbidden by active Decision-Why `{}`. Avoid `{tok}` because: {reason_txt} (Invariant: {}). Obey the invariant or supersede `{}` via `fossilize(..., supersedes=['...'])` with new verification proof.",
                    node.id, dw.invariant, node.id
                ));
            }
        }
    }
    None
}

pub(super) fn check_counterfactual_rejected_alternatives_shell(
    storage: &Storage,
    norm_file: &str,
    candidate: &str,
    old_disk_text: Option<&str>,
    shell_cmd: &str,
    cwd: &str,
) -> Option<String> {
    if shell_cmd.trim().is_empty() {
        return None;
    }
    let repo = RepoScope::new(cwd);
    let retired = match storage.superseded_node_ids() {
        Ok(ids) => ids,
        Err(err) => {
            return Some(format!(
                "Vestige Counterfactual Gate [OP-REJECTED-ALT]: failed to load superseded_node_ids for `{norm_file}` ({err}); failing closed."
            ));
        }
    };
    let mut seen_ids = HashSet::new();
    for h in file_handles(norm_file, candidate) {
        for id in storage.resolve_handle(&h).ids {
            if !seen_ids.insert(id.clone()) || retired.contains(&id) {
                continue;
            }
            let node = match storage.get_node(&id) {
                Ok(Some(n)) => n,
                Ok(None) => continue,
                Err(err) => {
                    return Some(format!(
                        "Vestige Counterfactual Gate [OP-REJECTED-ALT]: failed to read Decision-Why node `{id}` for `{norm_file}` ({err}); failing closed."
                    ));
                }
            };
            if node.suppression_count > 0 || !node.is_currently_valid() {
                continue;
            }
            if !repo.matches(&node.tags) {
                continue;
            }
            if let Some(dw) = vestige_core::codebase::DecisionWhy::parse_from_content(&node.content)
                && let Some((tok, why)) =
                    dw.check_counterfactual_violation_including_quotes(old_disk_text, shell_cmd)
            {
                let reason_txt = if why.trim().is_empty() {
                    dw.invariant.as_str()
                } else {
                    why.as_str()
                };
                return Some(format!(
                    "Vestige Counterfactual Gate [OP-REJECTED-ALT]: Shell write to `{norm_file}` re-introduces rejected value `{tok}` forbidden by active Decision-Why `{}`. Avoid `{tok}` because: {reason_txt} (Invariant: {}).",
                    node.id, dw.invariant
                ));
            }
        }
    }
    None
}

pub(super) type ProtectedFilesEntry = (
    Vec<String>,
    Option<Arc<daachorse::DoubleArrayAhoCorasick<u32>>>,
);

pub(super) struct CachedDwFiles {
    pub(super) log_head: u64,
    pub(super) at: Instant,
    pub(super) files: Vec<String>,
    pub(super) matcher: Option<Arc<daachorse::DoubleArrayAhoCorasick<u32>>>,
}

pub(super) fn build_protected_files_matcher(
    files: &[String],
) -> Option<Arc<daachorse::DoubleArrayAhoCorasick<u32>>> {
    let mut pat_set: Vec<(&str, u32)> = Vec::with_capacity(files.len());
    let mut seen: HashSet<&str> = HashSet::with_capacity(files.len());
    for (idx, pf) in files.iter().enumerate() {
        let Ok(pat_id) = u32::try_from(idx) else {
            break;
        };
        if !pf.is_empty() && seen.insert(pf.as_str()) {
            pat_set.push((pf.as_str(), pat_id));
        }
    }
    if pat_set.is_empty() {
        return None;
    }
    daachorse::DoubleArrayAhoCorasick::with_values(pat_set)
        .ok()
        .map(Arc::new)
}

pub(super) fn compute_active_decision_why_files(
    storage: &Storage,
    repo: &RepoScope,
) -> Result<Vec<String>, String> {
    decision_why_files_from(
        storage.superseded_node_ids(),
        storage.resolve_handle("has:decision-why").ids,
        |id| storage.get_node(id),
        repo,
    )
}

/// The files active Decision-Why records protect. `Err` when a record cannot be read: a shorter
/// list would leave its file unchecked.
pub(super) fn decision_why_files_from<E: std::fmt::Display>(
    retired: Result<HashSet<String>, E>,
    ids: Vec<String>,
    read: impl Fn(&str) -> Result<Option<vestige_core::KnowledgeNode>, E>,
    repo: &RepoScope,
) -> Result<Vec<String>, String> {
    let unread = |err: E| {
        format!(
            "Vestige Counterfactual Gate [OP-REJECTED-ALT]: cannot read the Decision-Why records ({err}); failing closed."
        )
    };
    let retired = retired.map_err(unread)?;
    let mut out = Vec::new();
    for id in ids {
        if retired.contains(&id) {
            continue;
        }
        let Some(node) = read(&id).map_err(unread)? else {
            continue;
        };
        if node.suppression_count > 0 || !node.is_currently_valid() {
            continue;
        }
        if !repo.matches(&node.tags) {
            continue;
        }
        for tag in &node.tags {
            if let Some(rel) = tag.strip_prefix("file:") {
                let clean = rel.trim().trim_start_matches("./").replace('\\', "/");
                if !clean.is_empty() {
                    if let Some(root) = repo.raw_root() {
                        for child in module_child_files(root, &clean) {
                            push_unique(&mut out, &child);
                        }
                    }
                    push_unique(&mut out, &clean);
                }
            }
        }
    }
    Ok(out)
}

pub(super) fn active_decision_why_cached_with_scope(
    storage: &Storage,
    repo: &RepoScope,
) -> Result<ProtectedFilesEntry, String> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<HashMap<(PathBuf, String), CachedDwFiles>>> =
        std::sync::OnceLock::new();

    let log_head = crate::strata_memory::head_seq(storage);
    let cache_key = (
        storage.data_dir().to_path_buf(),
        repo.root_key().to_string(),
    );
    if let Some(head) = log_head {
        let guard = CACHE
            .get_or_init(std::sync::Mutex::default)
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(entry) = guard.get(&cache_key)
            && entry.log_head == head
            && entry.at.elapsed() < OFFLINE_COPY_MAX_AGE
        {
            return Ok((entry.files.clone(), entry.matcher.clone()));
        }
    }
    // A failed read is never cached.
    let files = compute_active_decision_why_files(storage, repo)?;
    let matcher = build_protected_files_matcher(&files);
    if let Some(head) = log_head {
        let mut guard = CACHE
            .get_or_init(std::sync::Mutex::default)
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.insert(
            cache_key,
            CachedDwFiles {
                log_head: head,
                at: Instant::now(),
                files: files.clone(),
                matcher: matcher.clone(),
            },
        );
    }
    Ok((files, matcher))
}

pub(super) fn active_decision_why_cached(
    storage: &Storage,
    cwd: &str,
) -> Result<ProtectedFilesEntry, String> {
    let repo = RepoScope::new(cwd);
    active_decision_why_cached_with_scope(storage, &repo)
}

pub(super) fn read_repo_file_text(rel_path: &str, cwd: &str) -> Option<String> {
    let base = find_git_root_for(cwd).unwrap_or_else(|| cwd.to_string());
    if base.trim().is_empty() {
        return None;
    }
    let full = Path::new(&base).join(rel_path);
    let meta = std::fs::metadata(&full).ok()?; // SILENT-OK: a missing file has no previous text
    if meta.len() > MAX_CHECK_BYTES {
        return None;
    }
    std::fs::read_to_string(&full).ok() // SILENT-OK: a missing file has no previous text
}

/// The reason to deny the call when what it must leave intact cannot be read.
pub(super) fn capture_effect_snapshots(
    ledger: &mut TurnLedger,
    storage: &Storage,
    cwd: &str,
) -> Option<String> {
    let repo = RepoScope::new(cwd);
    let base = repo.raw_root().unwrap_or(cwd);
    if base.trim().is_empty() {
        return None;
    }
    let protected_files = match active_decision_why_cached_with_scope(storage, &repo) {
        Ok((files, _)) => files,
        Err(why) => return Some(why),
    };
    for rel in protected_files {
        let abs = Path::new(base).join(&rel);
        let Ok(meta) = std::fs::metadata(&abs) else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        let file_len = meta.len();
        let file_mtime = meta.modified().ok();
        let fast_key = normalize_repo_tag_path(&abs.to_string_lossy());
        if file_mtime.is_some()
            && let Some(prev) = ledger.effect_snapshots.get(&fast_key)
            && prev.rel_path == rel
            && prev.file_len == file_len
            && prev.file_mtime == file_mtime
        {
            continue;
        }
        let Some((blake3_hex, bytes)) = baseline_of(&abs) else {
            continue;
        };
        let abs_key = canonical_abs_key(&abs);
        ledger.effect_snapshots.insert(
            abs_key.clone(),
            FileEffectSnapshot {
                rel_path: rel,
                abs_path: abs_key,
                blake3_hex,
                bytes,
                file_len,
                file_mtime,
            },
        );
    }
    None
}

/// Fast pure-Rust check via `gix` whether the worktree file bytes match the `HEAD` tree blob OID.
/// Returns `Some(true)` on exact match; `None` on error or mismatch so callers can fall back to `git diff`.
#[cfg(feature = "git-gix")]
pub(super) fn gix_file_matches_head(base: &str, rel: &str, abs: &Path) -> Option<bool> {
    let repo = gix::open(base).ok()?; // SILENT-OK: falls back to git diff below
    let head_tree = repo.head_tree().ok()?; // SILENT-OK: falls back to git diff below
    let entry = head_tree.lookup_entry_by_path(Path::new(rel)).ok()??; // SILENT-OK: falls back to git diff below
    let bytes = std::fs::read(abs).ok()?; // SILENT-OK: falls back to git diff below
    let oid = gix::objs::compute_hash(repo.object_hash(), gix::object::Kind::Blob, &bytes).ok()?; // SILENT-OK: falls back to git diff below
    (oid == entry.id().detach()).then_some(true)
}

#[cfg(not(feature = "git-gix"))]
pub(super) fn gix_file_matches_head(_base: &str, _rel: &str, _abs: &Path) -> Option<bool> {
    None
}

/// True when the file is exactly what git has checked out and this session has not committed:
/// the value came from a branch switch, pull or the repo itself, not from the agent.
fn session_commit_touched_file(base: &str, shas: &[String], rel: &str) -> bool {
    let rel_norm = rel.trim().trim_start_matches("./").replace('\\', "/");
    for sha in shas {
        let out = std::process::Command::new("git")
            .args(["-C", base, "show", "--name-only", "--pretty=format:", sha])
            .stdin(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .output();
        match out {
            Ok(o) if o.status.success() => {
                if String::from_utf8_lossy(&o.stdout).lines().any(|l| {
                    l.trim().trim_start_matches("./").replace('\\', "/") == rel_norm
                }) {
                    return true;
                }
            }
            _ => return true,
        }
    }
    false
}

pub(super) fn came_from_git(ledger: &TurnLedger, base: &str, rel: &str) -> bool {
    let commit_shas: Vec<String> = ledger.commits.iter().map(|c| c.sha.clone()).collect();
    if session_commit_touched_file(base, &commit_shas, rel)
        || session_commit_touched_file(base, &ledger.unreceipted, rel)
    {
        return false;
    }
    let abs = Path::new(base).join(rel);
    if gix_file_matches_head(base, rel, &abs) == Some(true) {
        return true;
    }
    let git = |args: &[&str]| {
        std::process::Command::new("git")
            .args(["-C", base])
            .args(args)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok_and(|st| st.success())
    };
    // `git diff` also passes a file git does not track, so HEAD has to hold it.
    git(&["cat-file", "-e", &format!("HEAD:{rel}")]) && git(&["diff", "--quiet", "HEAD", "--", rel])
}

#[cfg(test)]
mod tests {
    use super::*;
    use vestige_core::codebase::{DecisionWhy, RejectedAlternative};

    #[test]
    fn decision_on_a_parent_file_guards_its_child_modules() -> Result<(), Box<dyn std::error::Error>>
    {
        let td = tempfile::tempdir()?;
        let storage = crate::strata_memory::open(td.path().join("store"))?;
        let why = DecisionWhy {
            root_cause: "an error path allowed the action".to_string(),
            invariant: "the gate denies when it cannot check".to_string(),
            rejected_alternatives: vec![RejectedAlternative {
                alternative: "`allow_on_error`".to_string(),
                why_rejected: "fails open".to_string(),
            }],
            verification: "unit test".to_string(),
        };
        storage.ingest(vestige_core::IngestInput {
            content: why.render_canonical_block(),
            node_type: "decision".to_string(),
            tags: vec!["file:src/gate.rs".to_string()],
            ..Default::default()
        })?;
        let repo = RepoScope::new("");
        let denied = |path: &str| {
            check_counterfactual_rejected_alternatives_with_scope(
                &*storage,
                path,
                path,
                Some("fn f() {}"),
                "fn f() { allow_on_error(); }",
                &repo,
                None,
            )
            .is_some()
        };
        assert!(denied("src/gate.rs"));
        assert!(denied("src/gate/check.rs"));
        assert!(denied("src/gate/check/inner.rs"));
        assert!(!denied("src/other/check.rs"));

        std::fs::create_dir_all(td.path().join("src/gate"))?;
        std::fs::write(td.path().join("src/gate/check.rs"), "fn f() {}")?;
        let root = td.path().to_string_lossy();
        assert_eq!(
            module_child_files(&root, "src/gate.rs"),
            ["src/gate/check.rs"]
        );
        Ok(())
    }
}
