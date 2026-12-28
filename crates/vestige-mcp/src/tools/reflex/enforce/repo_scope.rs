use super::*;

pub(super) fn is_readonly_corrupt_fallback(cmd: &str) -> bool {
    let toks: Vec<&str> = cmd.split_whitespace().collect();
    let Some(first) = toks.first().map(|t| t.to_ascii_lowercase()) else {
        return false;
    };
    if cmd.contains([';', '|', '&', '>', '<', '`', '\n']) || cmd.contains("$(") {
        return false;
    }
    matches!(
        first.as_str(),
        "ls" | "dir" | "pwd" | "cat" | "head" | "tail"
    ) || (first == "git"
        && toks.get(1).is_some_and(|s| {
            matches!(
                s.to_ascii_lowercase().as_str(),
                "status" | "log" | "diff" | "show" | "branch" | "rev-parse"
            )
        }))
}

pub(super) fn extract_payload_text(
    tool_input: &Value,
    top_keys: &[&str],
    chunk_key: &str,
    edit_keys: &[&str],
) -> Option<String> {
    let obj = tool_input.as_object()?;
    let mut parts: Vec<String> = Vec::new();
    for key in top_keys {
        if let Some(s) = obj
            .get(*key)
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            parts.push(s.to_string());
        }
    }
    if let Some(chunks) = obj.get("ReplacementChunks").and_then(Value::as_array) {
        for c in chunks {
            if let Some(s) = c
                .get(chunk_key)
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                parts.push(s.to_string());
            }
        }
    }
    if let Some(edits) = obj
        .get("edits")
        .or_else(|| obj.get("Edits"))
        .and_then(Value::as_array)
    {
        for e in edits {
            for k in edit_keys {
                if let Some(s) = e.get(*k).and_then(Value::as_str).filter(|s| !s.is_empty()) {
                    parts.push(s.to_string());
                }
            }
        }
    }
    (!parts.is_empty()).then(|| parts.join("\n"))
}

pub(super) const OLD_TEXT_KEYS: [&str; 5] = [
    "old_string",
    "old_text",
    "old_str",
    "Target",
    "TargetContent",
];

pub(super) const NEW_TEXT_KEYS: [&str; 6] = [
    "new_string",
    "new_text",
    "new_str",
    "Replacement",
    "ReplacementContent",
    "replacement",
];

/// The file as it would be after a replace-text edit, or `None` when the call is another kind of write,
/// names text the file does not hold, or does not say what replaces it. Several edits in one call apply in order.
pub(super) fn file_after_edit(before: &str, tool_input: &Value) -> Option<String> {
    let text = |v: &Value, keys: &[&str]| {
        keys.iter()
            .find_map(|k| v.get(*k).and_then(Value::as_str))
            .map(str::to_string)
    };
    let mut steps: Vec<&Value> = ["edits", "Edits", "ReplacementChunks"]
        .iter()
        .filter_map(|k| tool_input.get(*k).and_then(Value::as_array))
        .flatten()
        .collect();
    if steps.is_empty() {
        steps.push(tool_input);
    }
    let mut after = before.to_string();
    let mut changed = false;
    for step in steps {
        let Some(old) = text(step, &OLD_TEXT_KEYS).filter(|t| !t.is_empty()) else {
            continue;
        };
        // No new text named: the file after this edit is unknown, so the edit is checked by its own text
        let new = text(step, &NEW_TEXT_KEYS)?;
        // A file with Windows line ends is edited with plain ones by some tools
        let old = if after.contains(&old) {
            old
        } else {
            old.replace('\n', "\r\n")
        };
        if !after.contains(&old) {
            continue;
        }
        let every = ["replace_all", "replaceAll", "AllowMultiple"]
            .iter()
            .any(|k| step.get(*k).and_then(Value::as_bool) == Some(true));
        after = if every {
            after.replace(&old, &new)
        } else {
            after.replacen(&old, &new, 1)
        };
        changed = true;
    }
    changed.then_some(after)
}

pub(super) fn extract_old_payload_text(tool_input: &Value) -> Option<String> {
    extract_payload_text(
        tool_input,
        &[
            "old_text",
            "old_string",
            "old_str",
            "Target",
            "TargetContent",
        ],
        "TargetContent",
        &[
            "old_string",
            "old_text",
            "old_str",
            "Target",
            "TargetContent",
        ],
    )
}

pub(super) fn normalize_repo_tag_path(raw: &str) -> String {
    let cleaned = strip_verbatim_win_prefix(raw.trim().replace('\\', "/"));
    let trimmed = cleaned.trim_end_matches('/');
    if cfg!(windows) {
        trimmed.to_ascii_lowercase()
    } else {
        trimmed.to_string()
    }
}

pub(super) fn canonical_abs_key(p: &Path) -> String {
    let canon = canonicalize_deepest_path(&lexical_collapse_slashes(&p.to_string_lossy()));
    normalize_repo_tag_path(&canon)
}

pub(super) fn worktree_parent_root(repo_root: &str) -> Option<String> {
    let dot_git = Path::new(repo_root).join(".git");
    let meta = std::fs::metadata(&dot_git).ok()?; // SILENT-OK: no readable .git file means not a linked worktree
    if !meta.is_file() || meta.len() > 1024 {
        return None;
    }
    let text = std::fs::read_to_string(&dot_git).ok()?; // SILENT-OK: no readable .git file means not a linked worktree
    for line in text.lines() {
        let Some(rest) = line.trim().strip_prefix("gitdir:") else {
            continue;
        };
        let norm = normalize_repo_tag_path(rest);
        if let Some((parent_root, _)) = norm.split_once("/.git/worktrees/") {
            let trimmed = parent_root.trim_end_matches('/');
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

/// The repo a call stands in, read from disk once. Build it before a loop over records: finding the repo
/// takes several disk reads and the answer is the same for every record in one check.
pub(crate) struct RepoScope {
    /// `None` when the call names no directory, which matches every record.
    pub(super) here: Option<RepoHere>,
}

pub(super) struct RepoHere {
    pub(super) raw_root: String,
    pub(super) cwd_canon: String,
    pub(super) root: String,
    pub(super) worktree_parent: Option<String>,
    pub(super) leaf: String,
}

impl RepoScope {
    pub(crate) fn new(cwd: &str) -> Self {
        if cwd.trim().is_empty() {
            return Self { here: None };
        }
        let raw_root = find_git_root_for(cwd).unwrap_or_else(|| cwd.to_string());
        let cwd_canon = canonicalize_deepest_path(&lexical_collapse_slashes(cwd.trim()));
        let root = normalize_repo_tag_path(&raw_root);
        let leaf = Path::new(&root)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        Self {
            here: Some(RepoHere {
                worktree_parent: worktree_parent_root(&raw_root),
                raw_root,
                cwd_canon,
                root,
                leaf,
            }),
        }
    }

    pub(crate) fn raw_root(&self) -> Option<&str> {
        self.here.as_ref().map(|h| h.raw_root.as_str())
    }

    pub(crate) fn root_key(&self) -> &str {
        self.here.as_ref().map_or("", |h| h.root.as_str())
    }

    pub(crate) fn normalize_path(&self, raw: &str, cwd: &str) -> String {
        let Some(here) = &self.here else {
            return normalize_repo_path(raw, cwd);
        };
        let base = raw.trim().split('#').next().unwrap_or("");
        let no_range = match base.rsplit_once(':') {
            Some((prefix, suffix))
                if !suffix.is_empty()
                    && suffix.bytes().all(|b| b.is_ascii_digit() || b == b'-')
                    && suffix.bytes().any(|b| b.is_ascii_digit()) =>
            {
                prefix
            }
            _ => base,
        };
        let trimmed = no_range.trim().replace('\\', "/");
        if trimmed.is_empty() {
            return String::new();
        }
        let is_abs = trimmed.starts_with('/') || has_win_drive_prefix(&trimmed);
        let combined = if is_abs || cwd.trim().is_empty() {
            lexical_collapse_slashes(&trimmed)
        } else {
            lexical_collapse_slashes(&format!("{}/{}", here.cwd_canon, trimmed))
        };
        // Fast path: lexically clean path inside the precomputed repo root needs zero disk syscalls.
        if let Some(rel) = strip_dir_prefix_rel(&combined, &here.raw_root) {
            return rel;
        }
        let resolved = canonicalize_deepest_path(&combined);
        if let Some(rel) = strip_dir_prefix_rel(&resolved, &here.raw_root) {
            return rel;
        }
        if let Some(git_root) = find_git_root_for(&resolved)
            && let Some(rel) = strip_dir_prefix_rel(&resolved, &git_root)
        {
            return rel;
        }
        if let Some(rel) = strip_dir_prefix_rel(&resolved, &here.cwd_canon) {
            return rel;
        }
        resolved.trim_start_matches("./").to_string()
    }

    pub(crate) fn matches(&self, tags: &[String]) -> bool {
        let Some(here) = &self.here else {
            return true;
        };
        let mut git_roots = Vec::new();
        let mut named_repos = Vec::new();
        for tag in tags {
            if let Some(v) = tag.strip_prefix("git-root:") {
                let norm = normalize_repo_tag_path(v);
                if !norm.is_empty() {
                    git_roots.push(norm);
                }
            } else if let Some(v) = tag
                .strip_prefix("repo:")
                .or_else(|| tag.strip_prefix("project:"))
                .or_else(|| tag.strip_prefix("codebase:"))
            {
                let norm = normalize_repo_tag_path(v);
                if !norm.is_empty() {
                    named_repos.push(norm);
                }
            }
        }
        let is_here =
            |r: &String| *r == here.root || here.worktree_parent.as_deref() == Some(r.as_str());
        if !git_roots.is_empty() {
            return git_roots.iter().any(is_here);
        }
        if !named_repos.is_empty() {
            return named_repos.iter().any(|r| {
                is_here(r) || (!r.contains('/') && !here.leaf.is_empty() && *r == here.leaf)
            });
        }
        true
    }
}

pub(super) fn check_counterfactual_rejected_alternatives(
    storage: &Storage,
    norm_file: &str,
    candidate: &str,
    old_text: Option<&str>,
    new_text: Option<&str>,
    cwd: &str,
) -> Option<String> {
    let new_body = new_text?.trim();
    if new_body.is_empty() {
        return None;
    }
    let repo = RepoScope::new(cwd);
    check_counterfactual_rejected_alternatives_with_scope(
        storage, norm_file, candidate, old_text, new_body, &repo, None,
    )
}
