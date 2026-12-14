//! Commit receipts: the facts a commit receipt must carry, read from git.
//!
//! One source for three callers: the Reflex Stop invariant (an agent's
//! receipt must name these facts), `vestige hook post-commit` (writes the
//! machine receipt into Strata on every commit), and `vestige hook
//! pre-commit` (secret scan, open stops, witness for the staged tree).
//! Everything is read from git plumbing. No word lists, no LLM.

use std::path::Path;
use std::process::{Command, Stdio};

/// Tag on every machine-written receipt. An agent's own receipt does not
/// carry it, so the Stop invariant can tell the two apart.
pub const AUTO_TAG: &str = "commit-receipt-auto";
/// Tag on every commit receipt, machine or agent.
pub const RECEIPT_TAG: &str = "commit-receipt";
/// Largest number of files a receipt is required to name.
pub const MAX_FILES: usize = 64;

/// Changed line ranges of one file, from `git diff -U0` (new side).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct FileRanges {
    pub path: String,
    /// Inclusive `(start, end)` on the new side. A pure deletion is `(n, n-1)`
    /// and prints as `n-0`.
    pub ranges: Vec<(u32, u32)>,
}

/// What git says about one commit.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct CommitFacts {
    pub sha: String,
    pub parents: Vec<String>,
    /// `None` on a detached HEAD.
    pub branch: Option<String>,
    pub author: String,
    pub subject: String,
    pub files: Vec<FileRanges>,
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

/// Parse `git diff -U0` output into per-file new-side ranges.
pub fn parse_unified_zero(diff: &str) -> Vec<FileRanges> {
    let mut files: Vec<FileRanges> = Vec::new();
    let mut minus_path: Option<String> = None;
    for line in diff.lines() {
        if let Some(rest) = line.strip_prefix("--- ") {
            minus_path = rest.strip_prefix("a/").map(str::to_string);
            continue;
        }
        if let Some(rest) = line.strip_prefix("+++ ") {
            let path = match rest.strip_prefix("b/") {
                Some(p) => p.to_string(),
                // Deleted file: the new side is /dev/null.
                None => minus_path.clone().unwrap_or_default(),
            };
            if !path.is_empty() {
                files.push(FileRanges {
                    path,
                    ranges: Vec::new(),
                });
            }
            continue;
        }
        let Some(rest) = line.strip_prefix("@@ ") else {
            continue;
        };
        let Some(plus) = rest.split_whitespace().find(|w| w.starts_with('+')) else {
            continue;
        };
        let spec = &plus[1..];
        let (start, count) = match spec.split_once(',') {
            Some((a, b)) => (a.parse::<u32>().ok(), b.parse::<u32>().ok()),
            None => (spec.parse::<u32>().ok(), Some(1)),
        };
        if let (Some(start), Some(count), Some(file)) = (start, count, files.last_mut()) {
            let end = start.saturating_add(count).saturating_sub(1);
            file.ranges.push((start, end.max(start.saturating_sub(1))));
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
    let branch = if head.trim() == sha {
        git(repo, &["symbolic-ref", "--short", "-q", "HEAD"])
            .map(|b| b.trim().to_string())
            .filter(|b| !b.is_empty())
    } else {
        None
    };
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

/// Ranges written right after `path:` in a receipt, as `12-30,41,50-52`.
/// A bare number `n` is the one-line range `n-n`.
fn listed_ranges(text: &str, path: &str) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    if path.is_empty() {
        return out;
    }
    let key = format!("{path}:");
    let mut from = 0;
    while let Some(i) = text[from..].find(&key) {
        let start = from + i + key.len();
        let list: String = text[start..]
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

/// Process-cached non-secret `rustc` semantic version (e.g. `1.86.0`) for OOM-RL II
/// environment-drift anchors on commit receipts. Never reads or stores secret values.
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
        // `rustc 1.86.0 (hash date)` -> `1.86.0`
        let ver = text.split_whitespace().nth(1)?;
        (!ver.is_empty()
            && ver
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'-'))
        .then(|| ver.to_string())
    })
    .as_deref()
}

/// Deterministic actor provenance tag distinguishing automated agent sessions from
/// manual human git commits (`actor:agent-mcp` vs `actor:human-git`). Checks only
/// presence of non-secret session marker env vars — never stores values.
fn detect_actor_tag() -> &'static str {
    // hardcode-scan: protocol (standard agent session marker env-var names for actor provenance)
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
        &self.sha[..self.sha.len().min(12)]
    }

    /// `path:12-30,41-41` per file.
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

    /// The facts a receipt `text` leaves out. A receipt names the full SHA,
    /// each parent (7+ hex prefix), the branch, the author, every changed
    /// file (up to [`MAX_FILES`]) with its `git diff -U0` ranges, and every
    /// gate command `gates` lists.
    pub fn missing_in(&self, text: &str, gates: &[String]) -> Vec<String> {
        let mut missing = Vec::new();
        if !contains_ci(text, &self.sha) {
            missing.push(format!("SHA {}", self.sha));
        }
        for p in &self.parents {
            if !contains_ci(text, &p[..p.len().min(7)]) {
                missing.push(format!("parent {}", &p[..p.len().min(12)]));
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
        // Each file with its `git diff -U0` ranges: the path and every
        // `start-end` must appear. A one-line range may also be written as
        // its single line number in the file's own list (`a.txt:2`).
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

    /// Tags for a receipt: `commit:<sha>`, its short form, the branch, non-secret
    /// environment fingerprints (`env:os:...`, `env:rustc:...`), and signed actor provenance.
    pub fn tags(&self, auto: bool) -> Vec<String> {
        let mut tags = vec![
            format!("commit:{}", self.sha),
            format!("commit:{}", &self.sha[..self.sha.len().min(7)]),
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

    /// The machine receipt body. `gate_output` is what the caller captured
    /// (a post-commit hook has none unless the owner points it at a file).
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
             SHA: {}\nParent(s): {}\nBranch: {}\nAuthor: {}\nSubject: {}\n\
             Files (git diff -U0 new-side ranges):\n{}\nGate output: {}",
            self.sha,
            parents,
            self.branch.as_deref().unwrap_or("(detached HEAD)"),
            self.author,
            self.subject,
            self.file_lines()
                .iter()
                .map(|l| format!("- {l}"))
                .collect::<Vec<_>>()
                .join("\n"),
            gates,
        )
    }
}

/// Added lines of the staged change, per file, for the pre-commit secret
/// scan. Lines are returned as written; callers never print them.
pub fn staged_added_lines(repo: &Path) -> Vec<(String, String)> {
    let diff = git(
        repo,
        &[
            "-c",
            "diff.mnemonicPrefix=false",
            "-c",
            "diff.noprefix=false",
            "diff",
            "--cached",
            "-U0",
            "--no-ext-diff",
            "--no-color",
            "--src-prefix=a/",
            "--dst-prefix=b/",
        ],
    )
    .unwrap_or_default();
    let mut out: Vec<(String, String)> = Vec::new();
    let mut current = String::new();
    for line in diff.lines() {
        if let Some(rest) = line.strip_prefix("+++ ") {
            current = rest.strip_prefix("b/").unwrap_or("").to_string();
            continue;
        }
        if line.starts_with('+') && !current.is_empty() {
            match out.last_mut() {
                Some((p, body)) if *p == current => {
                    body.push_str(&line[1..]);
                    body.push('\n');
                }
                _ => out.push((current.clone(), format!("{}\n", &line[1..]))),
            }
        }
    }
    out
}

/// Where a git hook reads and writes: the server that owns the store, or the
/// log opened in this process when no server holds it.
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
    /// Save one memory through the same gate `remember` uses.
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

    /// Ids of the memories carrying an exact tag.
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

fn head_tree_oid(repo: &Path) -> Option<String> {
    git(repo, &["rev-parse", "HEAD^{tree}"])
        .map(|t| t.trim().to_string())
        .filter(|t| is_hex(t))
}

/// Look up any signed Reflex test witness memories already recorded for the
/// committed tree (`tree-<oid>`), returning `(summary, witness_ids)`.
fn tree_witness_fallback(store: &ReceiptStore, repo: &Path) -> (Option<String>, Vec<String>) {
    let Some(tree) = head_tree_oid(repo) else {
        return (None, Vec::new());
    };
    let mut ids = store.tag_ids(&format!("tree-{tree}"));
    ids.sort();
    ids.dedup();
    if ids.is_empty() {
        return (None, Vec::new());
    }
    let short_tree = &tree[..tree.len().min(12)];
    let listed: Vec<&str> = ids.iter().take(6).map(String::as_str).collect();
    let summary = format!(
        "witnessed on tree {short_tree}: {} signed Reflex test witness(es) [{}]",
        ids.len(),
        listed.join(", ")
    );
    (Some(summary), ids)
}

/// `vestige hook post-commit`: write the machine commit receipt into Strata.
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
    if !witness_ids.is_empty() {
        let links: Vec<serde_json::Value> = witness_ids
            .iter()
            .take(8)
            .map(|wid| serde_json::json!({ "kind": "derived_from", "to": wid }))
            .collect();
        if let Some(obj) = args.as_object_mut() {
            obj.insert("links".to_string(), serde_json::Value::Array(links));
        }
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

/// Open Operator STOPs for this repository: a STOP whose action has no
/// later ALLOW in the receipts window.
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
    // Items arrive newest first. The newest decision per action wins.
    let mut seen: Vec<String> = Vec::new();
    let mut open = Vec::new();
    for item in items {
        let key = item
            .get("action_digest")
            .and_then(serde_json::Value::as_str)
            .or_else(|| {
                item.get("action_preview")
                    .and_then(serde_json::Value::as_str)
            })
            .unwrap_or("")
            .to_string();
        if key.is_empty() || seen.contains(&key) {
            continue;
        }
        seen.push(key);
        if item.get("decision").and_then(serde_json::Value::as_str) == Some("STOP") {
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
                &digest[..digest.len().min(16)]
            ));
        }
    }
    open
}

fn staged_tree(repo: &Path) -> Option<String> {
    git(repo, &["write-tree"])
        .map(|t| t.trim().to_string())
        .filter(|t| is_hex(t))
}

/// `vestige hook pre-commit`: every reason the staged change may not land.
/// Secret findings name the pattern and file only, never the value.
pub fn pre_commit(
    store: Option<&ReceiptStore>,
    data_dir: &Path,
    repo: &Path,
    window: &str,
) -> Vec<String> {
    let mut problems = Vec::new();
    for (path, text) in staged_added_lines(repo) {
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
    for stop in open_stops(repo, window) {
        problems.push(format!("open Operator stop: {stop}"));
    }
    if let Some(staged_diff) = git(
        repo,
        &[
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
        ],
    ) && !staged_diff.trim().is_empty()
    {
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
            let short_rev = &rev[..rev.len().min(8)];
            let short_by = &by[..by.len().min(8)];
            problems.push(format!(
                "zombie regression: staged diff matches canonical git patch-id of reverted commit {short_rev} (reverted by {short_by})"
            ));
        }
    }
    let cfg = crate::tools::reflex::config_for(data_dir, Some(repo));
    if !cfg.commands.is_empty() {
        let tree = staged_tree(repo);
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

const HOOK_MARK: &str = "# vestige-git-hook v1";

fn is_rfc822_git_trailer(line: &str) -> bool {
    let Some((key, val)) = line.split_once(':') else {
        return false;
    };
    !key.is_empty()
        && !val.trim().is_empty()
        && key.contains('-')
        && key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
}

/// Validate that every commit message explains what changed and why.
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
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        trimmed_lines.push(t);
    }
    while trimmed_lines.len() > 1
        && trimmed_lines
            .last()
            .is_some_and(|l| is_rfc822_git_trailer(l))
    {
        trimmed_lines.pop();
    }
    let meaningful_lines: Vec<&str> = trimmed_lines
        .into_iter()
        .filter(|line| !is_rfc822_git_trailer(line))
        .collect();
    let Some(&subject) = meaningful_lines.first() else {
        return vec!["empty commit message: explain what changed and why".to_string()];
    };
    let git_dir = msg_file.parent();
    let real_merge = subject.starts_with("Merge ")
        && (git_dir.is_some_and(|d| d.join("MERGE_HEAD").is_file())
            || subject.starts_with("Merge branch ")
            || subject.starts_with("Merge pull request #")
            || subject.starts_with("Merge remote-tracking branch "));
    let real_revert = subject.starts_with("Revert ")
        && (git_dir.is_some_and(|d| d.join("REVERT_HEAD").is_file())
            || (subject.starts_with("Revert \"") && subject.ends_with('\"')));
    if real_merge || real_revert {
        return Vec::new();
    }
    if subject.starts_with("Merge ") {
        return vec![format!(
            "spoofed Merge commit subject `{subject}` without MERGE_HEAD or canonical branch/PR merge header"
        )];
    }
    let effective_subject = subject
        .strip_prefix("fixup! ")
        .or_else(|| subject.strip_prefix("squash! "))
        .unwrap_or(subject)
        .trim();
    let body_text = meaningful_lines.join(" ");
    let alnum_words = body_text
        .split_whitespace()
        .filter(|w| w.chars().any(char::is_alphanumeric))
        .count();
    let alnum_chars = effective_subject
        .chars()
        .filter(|c| c.is_alphanumeric())
        .count();
    if alnum_chars < 8 || body_text.len() < 12 || alnum_words < 3 {
        return vec![format!(
            "commit message `{subject}` does not explain what changed and why (minimum 3 alphanumeric words and 12 characters)"
        )];
    }
    Vec::new()
}

fn hook_script(kind: &str, exe: &Path) -> String {
    let exe = exe.display().to_string().replace('\'', "'\\''");
    let tail = match kind {
        // Fail closed: a commit cannot land without Vestige checking it.
        "pre-commit" => {
            "if [ ! -x \"$VESTIGE_BIN\" ]; then\n  echo \"vestige pre-commit: $VESTIGE_BIN not found; commit refused\" >&2\n  exit 1\nfi\nexec \"$VESTIGE_BIN\" hook pre-commit --repo \"$(git rev-parse --show-toplevel)\"\n"
        }
        // Fail closed: every commit or patch must carry an explanatory message.
        "commit-msg" | "applypatch-msg" => {
            "if [ ! -x \"$VESTIGE_BIN\" ]; then\n  echo \"vestige commit-msg: $VESTIGE_BIN not found; commit refused\" >&2\n  exit 1\nfi\nexec \"$VESTIGE_BIN\" hook commit-msg --file \"$1\" --repo \"$(git rev-parse --show-toplevel)\"\n"
        }
        // Post-commit and post-rewrite record receipts for the new HEAD without undoing git history.
        _ => {
            "[ -x \"$VESTIGE_BIN\" ] || exit 0\n\"$VESTIGE_BIN\" hook post-commit --repo \"$(git rev-parse --show-toplevel)\" || true\n"
        }
    };
    format!(
        "#!/bin/sh\n{HOOK_MARK} ({kind}), installed by `vestige init --git-hooks`.\nVESTIGE_BIN='{exe}'\n{tail}"
    )
}

/// Install `pre-commit` and `post-commit` into the repository's hooks
/// directory (`core.hooksPath` respected). A foreign hook is kept unless
/// `force`, which moves it to `<name>.pre-vestige`. Installing twice is a
/// no-op.
pub fn install_git_hooks(repo: &Path, exe: &Path, force: bool) -> Result<Vec<String>, String> {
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
        let body = hook_script(kind, exe);
        if let Ok(existing) = std::fs::read_to_string(&path) {
            if existing == body {
                done.push(format!("{} unchanged", path.display()));
                continue;
            }
            if !existing.contains(HOOK_MARK) {
                if !force {
                    return Err(format!(
                        "{} already exists and is not a Vestige hook; rerun with --force to move it to {kind}.pre-vestige",
                        path.display()
                    ));
                }
                std::fs::rename(&path, hooks.join(format!("{kind}.pre-vestige")))
                    .map_err(|e| e.to_string())?;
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
