//! Commit receipts: deterministic commit facts, pre-commit gates, and post-commit Strata receipts read from git plumbing.

use std::collections::HashSet;
use std::path::Path;
use std::process::{Command, Stdio};

pub const AUTO_TAG: &str = "commit-receipt-auto";
pub const RECEIPT_TAG: &str = "commit-receipt";
pub const MAX_FILES: usize = 64;

const HOOK_MARK: &str = "# vestige-git-hook v1";
const ABANDONED_STOP_TTL_SECS: i64 = 300;
const DIFF_CACHED_FLAGS: &[&str] = &[
    "-c",
    "diff.mnemonicPrefix=false",
    "-c",
    "diff.noprefix=false",
    "diff",
    "--cached",
    "--no-ext-diff",
    "--no-color",
    "--src-prefix=a/",
    "--dst-prefix=b/",
];

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct FileRanges {
    pub path: String,
    pub ranges: Vec<(u32, u32)>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct CommitFacts {
    pub sha: String,
    pub parents: Vec<String>,
    pub branch: Option<String>,
    pub author: String,
    pub subject: String,
    pub files: Vec<FileRanges>,
}

fn prefix_str(s: &str, max: usize) -> &str {
    s.get(..s.len().min(max)).unwrap_or(s)
}

fn git(repo: &Path, args: &[&str]) -> Option<String> {
    let out = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args(["-c", "core.fsmonitor=false", "-c", "color.ui=false"])
        .args(args)
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

fn is_hex(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn parse_hunk_header_counts(line: &str) -> Option<(u32, u32, u32)> {
    let rest = line.strip_prefix("@@ ")?;
    let (header_part, _) = rest.split_once(" @@")?;
    let mut old_count: Option<u32> = None;
    let mut new_start: Option<u32> = None;
    let mut new_count: Option<u32> = None;
    for token in header_part.split_whitespace() {
        if let Some(old_spec) = token.strip_prefix('-') {
            old_count = match old_spec.split_once(',') {
                Some((_, c)) => c.parse::<u32>().ok(),
                None => old_spec.parse::<u32>().ok().map(|_| 1),
            };
        } else if let Some(new_spec) = token.strip_prefix('+') {
            if let Some((s, c)) = new_spec.split_once(',') {
                new_start = s.parse::<u32>().ok();
                new_count = c.parse::<u32>().ok();
            } else {
                new_start = new_spec.parse::<u32>().ok();
                new_count = Some(1);
            }
        }
    }
    Some((old_count?, new_start?, new_count?))
}

/// Parse `git diff -U0` (or unified diff) output into per-file new-side ranges,
/// tracking exact hunk line counts so added `++x` or deleted `-- sql` lines inside
/// hunk bodies never masquerade as `+++ ` / `--- ` file headers.
pub fn parse_unified_zero(diff: &str) -> Vec<FileRanges> {
    let mut files: Vec<FileRanges> = Vec::new();
    let mut minus_path: Option<String> = None;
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
            if new_rem > 0 && line.starts_with('+') {
                new_rem -= 1;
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
            minus_path = None;
            continue;
        }
        if let Some(rest) = line.strip_prefix("--- ") {
            minus_path = rest.strip_prefix("a/").map(str::to_string);
            continue;
        }
        if let Some(rest) = line.strip_prefix("+++ ") {
            let path = rest
                .strip_prefix("b/")
                .map_or_else(|| minus_path.clone().unwrap_or_default(), str::to_string);
            if !path.is_empty() && path != "/dev/null" {
                files.push(FileRanges {
                    path,
                    ranges: Vec::new(),
                });
            }
            continue;
        }
        if let Some((old_c, start, count)) = parse_hunk_header_counts(line) {
            old_rem = old_c;
            new_rem = count;
            if let Some(file) = files.last_mut() {
                let end = start.saturating_add(count).saturating_sub(1);
                file.ranges.push((start, end.max(start.saturating_sub(1))));
            }
        }
    }
    files
}

/// Read the facts of `rev` (normally `HEAD`) in `repo`.
pub fn read(repo: &Path, rev: &str) -> Option<CommitFacts> {
    let line = git(repo, &["rev-list", "--parents", "-n", "1", rev, "--"])?;
    let mut ids = line.split_whitespace().map(str::to_string);
    let sha = ids.next().filter(|s| is_hex(s))?;
    let parents: Vec<String> = ids.filter(|s| is_hex(s)).collect();
    let head = git(repo, &["rev-parse", "HEAD"]).unwrap_or_default();
    let branch = (head.trim() == sha)
        .then(|| git(repo, &["symbolic-ref", "--short", "-q", "HEAD"]))
        .flatten()
        .map(|b| b.trim().to_string())
        .filter(|b| !b.is_empty());
    let meta = git(repo, &["show", "-s", "--format=%an <%ae>%n%s", &sha])?;
    let mut meta = meta.lines();
    let author = meta.next().unwrap_or("").trim().to_string();
    let subject = meta.next().unwrap_or("").trim().to_string();
    let diff = git(
        repo,
        &[
            "show",
            "-U0",
            "--format=",
            "--no-ext-diff",
            "--no-renames",
            "--first-parent",
            &sha,
        ],
    )
    .unwrap_or_default();
    Some(CommitFacts {
        sha,
        parents,
        branch,
        author,
        subject,
        files: parse_unified_zero(&diff),
    })
}

fn listed_ranges(text: &str, path: &str) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    if path.is_empty() {
        return out;
    }
    let key = format!("{path}:");
    let mut from = 0;
    while let Some(sub) = text.get(from..) {
        let Some(i) = sub.find(&key) else {
            break;
        };
        let start = from + i + key.len();
        let list: String = text
            .get(start..)
            .unwrap_or("")
            .chars()
            .take_while(|c| c.is_ascii_digit() || *c == '-' || *c == ',')
            .collect();
        for item in list.split(',').filter(|s| !s.is_empty()) {
            let pair = match item.split_once('-') {
                Some((a, b)) => (a.parse::<u32>().ok(), b.parse::<u32>().ok()),
                None => (item.parse::<u32>().ok(), item.parse::<u32>().ok()),
            };
            if let (Some(a), Some(b)) = pair {
                out.push((a, b));
            }
        }
        from = start;
    }
    out
}

fn contains_ci(hay: &str, needle: &str) -> bool {
    !needle.is_empty()
        && hay
            .to_ascii_lowercase()
            .contains(&needle.to_ascii_lowercase())
}

fn cached_rustc_version() -> Option<&'static str> {
    static VER: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    VER.get_or_init(|| {
        let out = Command::new("rustc")
            .arg("--version")
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let text = String::from_utf8_lossy(&out.stdout);
        let ver = text.split_whitespace().nth(1)?;
        (!ver.is_empty()
            && ver
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'-'))
        .then(|| ver.to_string())
    })
    .as_deref()
}

fn detect_actor_tag() -> &'static str {
    const AGENT_SESSION_VARS: &[&str] = &[
        "VESTIGE_AGENT_SESSION",
        "CLAUDE_SESSION_ID",
        "CODEX_SESSION_ID",
        "ANTIGRAVITY_SESSION",
    ];
    if AGENT_SESSION_VARS
        .iter()
        .any(|k| std::env::var_os(k).is_some_and(|v| !v.is_empty()))
    {
        "actor:agent-mcp"
    } else {
        "actor:human-git"
    }
}

impl CommitFacts {
    pub fn short(&self) -> &str {
        prefix_str(&self.sha, 12)
    }

    pub fn file_lines(&self) -> Vec<String> {
        self.files
            .iter()
            .map(|f| {
                let ranges: Vec<String> =
                    f.ranges.iter().map(|(a, b)| format!("{a}-{b}")).collect();
                if ranges.is_empty() {
                    f.path.clone()
                } else {
                    format!("{}:{}", f.path, ranges.join(","))
                }
            })
            .collect()
    }

    pub fn missing_in(&self, text: &str, gates: &[String]) -> Vec<String> {
        let mut missing = Vec::new();
        if !contains_ci(text, &self.sha) {
            missing.push(format!("SHA {}", self.sha));
        }
        for p in &self.parents {
            if !contains_ci(text, prefix_str(p, 7)) {
                missing.push(format!("parent {}", prefix_str(p, 12)));
            }
        }
        if let Some(b) = &self.branch
            && !text.contains(b.as_str())
        {
            missing.push(format!("branch {b}"));
        }
        let name = self
            .author
            .split(" <")
            .next()
            .unwrap_or(&self.author)
            .trim();
        if !name.is_empty() && !text.contains(name) {
            missing.push(format!("author {name}"));
        }
        for (f, line) in self.files.iter().zip(self.file_lines()).take(MAX_FILES) {
            let listed = listed_ranges(text, &f.path);
            let ranged = f
                .ranges
                .iter()
                .all(|r| text.contains(&format!("{}-{}", r.0, r.1)) || listed.contains(r));
            if !text.contains(f.path.as_str()) || !ranged {
                missing.push(format!("file {line}"));
            }
        }
        for g in gates {
            if !text.contains(g.as_str()) {
                missing.push(format!("gate `{g}`"));
            }
        }
        missing
    }

    pub fn tags(&self, auto: bool) -> Vec<String> {
        let mut tags = vec![
            format!("commit:{}", self.sha),
            format!("commit:{}", prefix_str(&self.sha, 7)),
            RECEIPT_TAG.to_string(),
        ];
        if auto {
            tags.push(AUTO_TAG.to_string());
        }
        if let Some(b) = &self.branch {
            tags.push(format!("branch:{b}"));
        }
        tags.push(format!(
            "env:os:{}-{}",
            std::env::consts::OS,
            std::env::consts::ARCH
        ));
        if let Some(ver) = cached_rustc_version() {
            tags.push(format!("env:rustc:{ver}"));
        }
        tags.push(detect_actor_tag().to_string());
        tags
    }

    pub fn receipt_text(&self, gate_output: Option<&str>) -> String {
        let parents = if self.parents.is_empty() {
            "none (root commit)".to_string()
        } else {
            self.parents.join(", ")
        };
        let gates = gate_output
            .map(str::trim)
            .filter(|g| !g.is_empty())
            .map_or_else(
                || "not captured by the git hook".to_string(),
                |g| g.chars().take(4000).collect::<String>(),
            );
        format!(
            "COMMIT RECEIPT, written by the Vestige post-commit hook.\n\
             SHA: {}\nParent(s): {parents}\nBranch: {}\nAuthor: {}\nSubject: {}\n\
             Files (git diff -U0 new-side ranges):\n{}\nGate output: {gates}",
            self.sha,
            self.branch.as_deref().unwrap_or("(detached HEAD)"),
            self.author,
            self.subject,
            self.file_lines()
                .iter()
                .map(|l| format!("- {l}"))
                .collect::<Vec<_>>()
                .join("\n"),
        )
    }
}

/// Added lines of the staged change, per file, for the pre-commit secret scan,
/// respecting hunk line counts so added `++ foo` lines never overwrite the current file header.
pub fn staged_added_lines(repo: &Path) -> Vec<(String, String)> {
    staged_added_lines_checked(repo).unwrap_or_default()
}

fn staged_added_lines_checked(repo: &Path) -> Result<Vec<(String, String)>, String> {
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

fn collect_ids(v: &serde_json::Value, out: &mut Vec<String>) {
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
                crate::attach::call_tool_blocking(dir, "remember", args).map_err(|e| e.to_string())
            }
            ReceiptStore::Local(storage) => {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .map_err(|e| e.to_string())?;
                let cognitive = std::sync::Arc::new(tokio::sync::Mutex::new(
                    crate::cognitive::CognitiveEngine::new(),
                ));
                rt.block_on(crate::tools::remember_unified::execute_with_authority(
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
                if let Ok(v) = crate::attach::call_tool_blocking(dir, "recall", args) {
                    collect_ids(&v, &mut out);
                }
                out
            }
            ReceiptStore::Local(storage) => storage.resolve_handle(tag).ids,
        }
    }
}

fn git_hex_rev(repo: &Path, args: &[&str]) -> Option<String> {
    git(repo, args)
        .map(|t| t.trim().to_string())
        .filter(|t| is_hex(t))
}

fn tree_witness_fallback(store: &ReceiptStore, repo: &Path) -> (Option<String>, Vec<String>) {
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

fn parse_item_ts_secs(item: &serde_json::Value) -> Option<i64> {
    if let Some(secs) = item.get("ts_unix").and_then(serde_json::Value::as_i64) {
        return Some(secs);
    }
    let ts_str = item.get("ts").and_then(serde_json::Value::as_str)?;
    chrono::DateTime::parse_from_rfc3339(ts_str)
        .ok()
        .map(|dt| dt.timestamp())
}

pub fn open_stops(repo: &Path, window: &str) -> Vec<String> {
    let cwd = repo.display().to_string();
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

fn is_docs_or_non_code_path(path: &str) -> bool {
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

fn staged_is_docs_only(repo: &Path) -> bool {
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

pub fn pre_commit(
    store: Option<&ReceiptStore>,
    data_dir: &Path,
    repo: &Path,
    window: &str,
) -> Vec<String> {
    let mut problems = Vec::new();
    let mut diff_failed = false;
    match staged_added_lines_checked(repo) {
        Ok(added) => {
            for (path, text) in added {
                let mut kinds: Vec<&'static str> = Vec::new();
                for f in vestige_core::scan_secrets(&text) {
                    if f.blocks_ingestion() && !kinds.contains(&f.kind.as_str()) {
                        kinds.push(f.kind.as_str());
                    }
                }
                for kind in kinds {
                    problems.push(format!("secret scan: a {kind} is staged in {path}"));
                }
            }
        }
        Err(err) => {
            diff_failed = true;
            problems.push(format!("staged diff check failed (fail-closed): {err}"));
        }
    }
    for stop in open_stops(repo, window) {
        problems.push(format!("open Operator stop: {stop}"));
    }
    match git(repo, DIFF_CACHED_FLAGS) {
        Some(staged_diff) if !staged_diff.trim().is_empty() => {
            let (_, zombies) =
                crate::tools::causal_frontier::git_native_zombie_matches(repo, &staged_diff);
            for z in zombies {
                let rev = z
                    .get("reverted_commit")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("?");
                let by = z
                    .get("reverted_by_commit")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("?");
                problems.push(format!(
                    "zombie regression: staged diff matches canonical git patch-id of reverted commit {} (reverted by {})",
                    prefix_str(rev, 8),
                    prefix_str(by, 8)
                ));
            }
        }
        Some(_) => {}
        None if !diff_failed => {
            problems.push(
                "staged diff check failed (fail-closed): git diff --cached returned an error"
                    .to_string(),
            );
        }
        None => {}
    }
    let cfg = crate::tools::reflex::config_for(data_dir, Some(repo));
    if !cfg.commands.is_empty() && !staged_is_docs_only(repo) {
        let tree = git_hex_rev(repo, &["write-tree"]);
        let witnessed = match (store, tree.as_deref()) {
            (Some(store), Some(t)) => !store.tag_ids(&format!("tree-{t}")).is_empty(),
            _ => false,
        };
        if !witnessed {
            problems.push(format!(
                "no prove witness for the staged tree {}: run one of [{}] on exactly this change first",
                tree.as_deref().unwrap_or("?"),
                cfg.commands.join(", ")
            ));
        }
    }
    problems
}

fn is_rfc822_git_trailer(line: &str) -> bool {
    let Some((key, val)) = line.split_once(':') else {
        return false;
    };
    !key.is_empty()
        && !val.trim().is_empty()
        && key.contains('-')
        && key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
}

pub fn commit_msg_problems(msg_file: &Path) -> Vec<String> {
    let Ok(raw) = std::fs::read_to_string(msg_file) else {
        return vec![format!(
            "cannot read commit message file `{}`",
            msg_file.display()
        )];
    };
    let mut trimmed_lines: Vec<&str> = Vec::new();
    for raw_line in raw.lines() {
        let t = raw_line.trim();
        if t.starts_with("# ------------------------ >8 ------------------------") {
            break;
        }
        if !t.is_empty() && !t.starts_with('#') {
            trimmed_lines.push(t);
        }
    }
    // Strip trailing RFC-822 git trailers only from lines after line 0 so single-line
    // subjects like `ENG-1423: fix race` or `vestige-mcp: fix` are NEVER stripped.
    while trimmed_lines.len() > 1
        && trimmed_lines
            .last()
            .is_some_and(|l| is_rfc822_git_trailer(l))
    {
        trimmed_lines.pop();
    }
    let Some(&subject) = trimmed_lines.first() else {
        return vec!["empty commit message: explain what changed and why".to_string()];
    };
    if !subject.chars().any(char::is_alphanumeric) {
        return vec!["empty commit message: subject must contain alphanumeric text".to_string()];
    }
    let is_real_merge = msg_file
        .parent()
        .is_some_and(|p| p.join("MERGE_HEAD").exists());
    if !is_real_merge && subject.starts_with("Merge ") {
        return vec!["fake merge commit message rejected: no MERGE_HEAD present".to_string()];
    }
    let word_count: usize = trimmed_lines
        .iter()
        .map(|l| l.split_whitespace().count())
        .sum();
    if !is_real_merge && word_count < 3 {
        return vec!["commit message too brief: explain what changed and why (at least 3 words after stripping trailers/scissors)".to_string()];
    }
    Vec::new()
}

fn hook_script(kind: &str, exe: &Path, data_dir: Option<&Path>) -> String {
    let exe = exe.display().to_string().replace('\'', "'\\''");
    let data_dir_line = data_dir
        .map(|d| {
            let escaped = d.display().to_string().replace('\'', "'\\''");
            format!("VESTIGE_HOOK_DATA_DIR='{escaped}'\n")
        })
        .unwrap_or_default();
    let data_dir_flag = if data_dir.is_some() {
        " --data-dir \"$VESTIGE_HOOK_DATA_DIR\""
    } else {
        ""
    };
    let chain_pre_vestige = format!(
        "PRE_VESTIGE=\"$(dirname \"$0\")/{kind}.pre-vestige\"\n\
         if [ -x \"$PRE_VESTIGE\" ]; then\n\
         \x20 \"$PRE_VESTIGE\" \"$@\" || exit $?\n\
         elif [ -f \"$PRE_VESTIGE\" ]; then\n\
         \x20 sh \"$PRE_VESTIGE\" \"$@\" || exit $?\n\
         fi\n"
    );
    let tail = match kind {
        "pre-commit" => format!(
            "if [ ! -x \"$VESTIGE_BIN\" ]; then\n  echo \"vestige pre-commit: $VESTIGE_BIN not found; commit refused\" >&2\n  exit 1\nfi\nexec \"$VESTIGE_BIN\"{data_dir_flag} hook pre-commit --repo \"$(git rev-parse --show-toplevel)\"\n"
        ),
        "commit-msg" | "applypatch-msg" => format!(
            "if [ ! -x \"$VESTIGE_BIN\" ]; then\n  echo \"vestige commit-msg: $VESTIGE_BIN not found; commit refused\" >&2\n  exit 1\nfi\nexec \"$VESTIGE_BIN\"{data_dir_flag} hook commit-msg --file \"$1\" --repo \"$(git rev-parse --show-toplevel)\"\n"
        ),
        _ => format!(
            "[ -x \"$VESTIGE_BIN\" ] || exit 0\n\"$VESTIGE_BIN\"{data_dir_flag} hook post-commit --repo \"$(git rev-parse --show-toplevel)\" || true\n"
        ),
    };
    format!(
        "#!/bin/sh\n{HOOK_MARK} ({kind}), installed by `vestige init --git-hooks`.\n{chain_pre_vestige}VESTIGE_BIN='{exe}'\n{data_dir_line}{tail}"
    )
}

fn current_install_data_dir() -> Option<std::path::PathBuf> {
    std::env::var_os("VESTIGE_DATA_DIR")
        .filter(|v| !v.is_empty())
        .map(std::path::PathBuf::from)
        .or_else(vestige_core::data_dir::default_data_dir)
}

pub fn install_git_hooks(repo: &Path, exe: &Path, force: bool) -> Result<Vec<String>, String> {
    let data_dir = current_install_data_dir();
    install_git_hooks_for_data_dir(repo, exe, data_dir.as_deref(), force)
}

pub fn install_git_hooks_for_data_dir(
    repo: &Path,
    exe: &Path,
    data_dir: Option<&Path>,
    _force: bool,
) -> Result<Vec<String>, String> {
    let hooks = git(repo, &["rev-parse", "--git-path", "hooks"])
        .map(|p| p.trim().to_string())
        .filter(|p| !p.is_empty())
        .ok_or_else(|| format!("{} is not a git repository", repo.display()))?;
    let hooks = if Path::new(&hooks).is_absolute() {
        std::path::PathBuf::from(hooks)
    } else {
        repo.join(hooks)
    };
    std::fs::create_dir_all(&hooks).map_err(|e| e.to_string())?;
    let mut done = Vec::new();
    for kind in [
        "pre-commit",
        "commit-msg",
        "applypatch-msg",
        "post-commit",
        "post-rewrite",
    ] {
        let path = hooks.join(kind);
        let backup = hooks.join(format!("{kind}.pre-vestige"));
        let body = hook_script(kind, exe, data_dir);
        if let Ok(existing) = std::fs::read_to_string(&path) {
            if existing == body {
                done.push(format!("{} unchanged", path.display()));
                continue;
            }
            if !existing.contains(HOOK_MARK) && !backup.exists() {
                std::fs::rename(&path, &backup).map_err(|e| e.to_string())?;
            }
        }
        std::fs::write(&path, &body).map_err(|e| e.to_string())?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))
                .map_err(|e| e.to_string())?;
        }
        done.push(format!("{} installed", path.display()));
    }
    Ok(done)
}
