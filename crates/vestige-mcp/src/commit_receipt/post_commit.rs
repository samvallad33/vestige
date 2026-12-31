use super::{
    ABANDONED_STOP_TTL_SECS, CommitFacts, DIFF_CACHED_FLAGS, HashSet, Path, git, is_hex,
    parse_hunk_header_counts, prefix_str, read,
};

/// Added lines of the staged change, per file, for the pre-commit secret scan,
/// respecting hunk line counts so added `++ foo` lines never overwrite the current file header.
pub fn staged_added_lines(repo: &Path) -> Vec<(String, String)> {
    staged_added_lines_checked(repo).unwrap_or_default()
}

pub(super) fn staged_added_lines_checked(repo: &Path) -> Result<Vec<(String, String)>, String> {
    let mut args = DIFF_CACHED_FLAGS.to_vec();
    args.push("-U0");
    let diff = git(repo, &args)
        .ok_or_else(|| "git diff --cached -U0 failed (unreadable staged diff)".to_string())?;
    let mut out: Vec<(String, String)> = Vec::new();
    let mut current = String::new();
    let mut old_rem: u32 = 0;
    let mut new_rem: u32 = 0;

    for line in diff.lines() {
        if old_rem > 0 || new_rem > 0 {
            if line.starts_with('\\') {
                continue;
            }
            if old_rem > 0 && line.starts_with('-') {
                old_rem -= 1;
                continue;
            }
            if new_rem > 0
                && let Some(added) = line.strip_prefix('+')
            {
                new_rem -= 1;
                if !current.is_empty() {
                    match out.last_mut() {
                        Some((p, body)) if *p == current => {
                            body.push_str(added);
                            body.push('\n');
                        }
                        _ => out.push((current.clone(), format!("{added}\n"))),
                    }
                }
                continue;
            }
            if old_rem > 0 && new_rem > 0 && (line.starts_with(' ') || line.is_empty()) {
                old_rem -= 1;
                new_rem -= 1;
                continue;
            }
            old_rem = 0;
            new_rem = 0;
        }

        if line.starts_with("diff --git ") {
            current.clear();
            continue;
        }
        if let Some(rest) = line.strip_prefix("+++ ") {
            current = rest.strip_prefix("b/").unwrap_or("").to_string();
            continue;
        }
        if let Some((old_c, _, new_c)) = parse_hunk_header_counts(line) {
            old_rem = old_c;
            new_rem = new_c;
        }
    }
    Ok(out)
}

pub enum ReceiptStore {
    Owner(std::path::PathBuf),
    Local(std::sync::Arc<vestige_core::Storage>),
}

pub(super) fn collect_ids(v: &serde_json::Value, out: &mut Vec<String>) {
    match v {
        serde_json::Value::Object(map) => {
            for (k, x) in map {
                if matches!(k.as_str(), "id" | "nodeId")
                    && let Some(s) = x.as_str()
                    && !out.iter().any(|o| o == s)
                {
                    out.push(s.to_string());
                }
                if !matches!(k.as_str(), "neighbors" | "edges" | "links") {
                    collect_ids(x, out);
                }
            }
        }
        serde_json::Value::Array(rows) => rows.iter().for_each(|r| collect_ids(r, out)),
        _ => {}
    }
}

impl ReceiptStore {
    pub fn remember(&self, args: serde_json::Value) -> Result<serde_json::Value, String> {
        match self {
            ReceiptStore::Owner(dir) => {
                crate::attach::call_commit_receipt_blocking(dir, args).map_err(|e| e.to_string())
            }
            ReceiptStore::Local(storage) => {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .map_err(|e| e.to_string())?;
                let cognitive = std::sync::Arc::new(tokio::sync::Mutex::new(
                    crate::cognitive::CognitiveEngine::new(),
                ));
                rt.block_on(crate::tools::fossilize::execute_with_authority(
                    storage,
                    &cognitive,
                    Some(args),
                    true,
                ))
            }
        }
    }

    pub fn tag_ids(&self, tag: &str) -> Vec<String> {
        match self {
            ReceiptStore::Owner(dir) => {
                let args = serde_json::json!({"handle": tag, "detail_level": "brief", "limit": 20});
                let mut out = Vec::new();
                if let Ok(v) = crate::attach::call_tool_blocking(dir, "exhume", args) {
                    collect_ids(&v, &mut out);
                }
                out
            }
            ReceiptStore::Local(storage) => storage.resolve_handle(tag).ids,
        }
    }
}

pub(super) fn git_hex_rev(repo: &Path, args: &[&str]) -> Option<String> {
    git(repo, args)
        .map(|t| t.trim().to_string())
        .filter(|t| is_hex(t))
}

pub(super) fn tree_witness_fallback(
    store: &ReceiptStore,
    repo: &Path,
) -> (Option<String>, Vec<String>) {
    let Some(tree) = git_hex_rev(repo, &["rev-parse", "HEAD^{tree}"]) else {
        return (None, Vec::new());
    };
    let mut ids = store.tag_ids(&format!("tree-{tree}"));
    ids.sort();
    ids.dedup();
    if ids.is_empty() {
        return (None, Vec::new());
    }
    let short_tree = prefix_str(&tree, 12);
    let listed: Vec<&str> = ids.iter().take(6).map(String::as_str).collect();
    let summary = format!(
        "witnessed on tree {short_tree}: {} signed Reflex test witness(es) [{}]",
        ids.len(),
        listed.join(", ")
    );
    (Some(summary), ids)
}

pub fn post_commit(
    store: &ReceiptStore,
    repo: &Path,
    gate_output: Option<&str>,
) -> Result<(CommitFacts, String), String> {
    let facts = read(repo, "HEAD").ok_or_else(|| "git could not read HEAD".to_string())?;
    let (auto_gate, witness_ids) = tree_witness_fallback(store, repo);
    let effective_gate = gate_output
        .filter(|g| !g.trim().is_empty())
        .or(auto_gate.as_deref());
    let file_paths: Vec<String> = facts.files.iter().map(|f| f.path.clone()).collect();
    let mut args = serde_json::json!({
        "content": facts.receipt_text(effective_gate),
        "tags": facts.tags(true),
        "node_type": "event",
        "source": format!("vestige hook post-commit {}", facts.short()),
        "repo_path": repo.display().to_string(),
        "files": file_paths,
    });
    if !witness_ids.is_empty()
        && let Some(obj) = args.as_object_mut()
    {
        let links: Vec<serde_json::Value> = witness_ids
            .iter()
            .take(8)
            .map(|wid| serde_json::json!({ "kind": "derived_from", "to": wid }))
            .collect();
        obj.insert("links".to_string(), serde_json::Value::Array(links));
    }
    let value = store.remember(args)?;
    let mut ids = Vec::new();
    collect_ids(&value, &mut ids);
    let id = ids
        .into_iter()
        .next()
        .ok_or_else(|| format!("remember returned no id: {value}"))?;
    Ok((facts, id))
}

pub(super) fn parse_item_ts_secs(item: &serde_json::Value) -> Option<i64> {
    if let Some(secs) = item.get("ts_unix").and_then(serde_json::Value::as_i64) {
        return Some(secs);
    }
    let ts_str = item.get("ts").and_then(serde_json::Value::as_str)?;
    chrono::DateTime::parse_from_rfc3339(ts_str)
        .ok()
        .map(|dt| dt.timestamp())
}

pub(super) fn normalize_repo_cwd(repo: &Path) -> String {
    let raw = repo.display().to_string().replace('\\', "/");
    let stripped = raw.strip_prefix("//?/").unwrap_or(&raw);
    stripped.trim_end_matches('/').to_string()
}

pub fn open_stops(repo: &Path, window: &str) -> Vec<String> {
    let session = std::env::var("VESTIGE_SESSION_ID")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    open_stops_for_session(repo, window, session.as_deref())
}

pub fn open_stops_for_session(
    repo: &Path,
    window: &str,
    target_session: Option<&str>,
) -> Vec<String> {
    let cwd = normalize_repo_cwd(repo);
    let out = match crate::tools::precedent::execute_wide(
        Some(serde_json::json!({"since": window, "cwd": cwd, "decision": "all", "limit": 500})),
        500,
    ) {
        Ok(v) => v,
        Err(err) => {
            return vec![format!(
                "operator stop ledger unreadable (fail-closed): {err}"
            )];
        }
    };
    let items = out
        .get("items")
        .and_then(serde_json::Value::as_array)
        .cloned()
        .unwrap_or_default();
    let now_secs = chrono::Utc::now().timestamp();
    let mut seen: Vec<String> = Vec::new();
    let mut sessions_with_newer_allow: HashSet<String> = HashSet::new();
    let mut saw_any_newer_allow = false;
    let mut open = Vec::new();

    for item in items {
        let decision = item
            .get("decision")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        let session = item
            .get("session")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();

        if let Some(target) = target_session
            && !session.is_empty()
            && session != target
        {
            continue;
        }

        if matches!(decision, "ALLOW" | "PASS") {
            let preview = item
                .get("action_preview")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("");
            if !preview.contains("git commit") {
                saw_any_newer_allow = true;
                if !session.is_empty() {
                    sessions_with_newer_allow.insert(session.clone());
                }
            }
        }

        let key = item
            .get("action_digest")
            .or_else(|| item.get("action_preview"))
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .to_string();
        if key.is_empty() || seen.contains(&key) {
            continue;
        }
        seen.push(key);

        if decision == "STOP" {
            // Abandoned stopped commands: if the agent abandoned the blocked command and
            // moved on to subsequent allowed actions in the session/repo, or the stop
            // aged past the active turn TTL, do not lock git commit for 1 hour.
            let superseded_by_progress = if session.is_empty() {
                saw_any_newer_allow
            } else {
                sessions_with_newer_allow.contains(&session)
            };
            let expired = parse_item_ts_secs(&item)
                .is_some_and(|ts| now_secs.saturating_sub(ts) > ABANDONED_STOP_TTL_SECS);
            if superseded_by_progress || expired {
                continue;
            }
            let rule = item
                .get("rule")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("STOP");
            let digest = item
                .get("digest")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("");
            open.push(format!(
                "{rule} (recall handle op-receipt-{})",
                prefix_str(digest, 16)
            ));
        }
    }
    open
}

pub(super) fn is_docs_or_non_code_path(path: &str) -> bool {
    let norm = path.trim().replace('\\', "/");
    if norm.is_empty() {
        return true;
    }
    let lower = norm.to_ascii_lowercase();
    let file_name = lower.rsplit('/').next().unwrap_or(lower.as_str());
    if matches!(
        file_name,
        "license"
            | "notice"
            | "authors"
            | "contributors"
            | "owners"
            | "codeowners"
            | ".gitignore"
            | ".gitattributes"
            | ".editorconfig"
            | ".markdownlint.json"
            | ".prettierrc"
    ) || file_name.starts_with("license.")
        || file_name.starts_with("readme.")
        || file_name.starts_with("changelog.")
    {
        return true;
    }
    let ext = Path::new(file_name)
        .extension()
        .and_then(std::ffi::OsStr::to_str)
        .unwrap_or("");
    matches!(
        ext,
        "md" | "mdx"
            | "markdown"
            | "txt"
            | "rst"
            | "adoc"
            | "asciidoc"
            | "org"
            | "png"
            | "jpg"
            | "jpeg"
            | "gif"
            | "svg"
            | "webp"
            | "pdf"
    )
}

pub(super) fn staged_is_docs_only(repo: &Path) -> bool {
    let Some(out) = git(repo, &["diff", "--cached", "--name-only"]) else {
        return false;
    };
    let paths: Vec<&str> = out
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    paths.is_empty() || paths.into_iter().all(is_docs_or_non_code_path)
}
