//! Commit receipts: deterministic commit facts, pre-commit gates, and post-commit Strata receipts read from git plumbing.

use std::path::Path;
use std::process::{Command, Stdio};

pub const AUTO_TAG: &str = "commit-receipt-auto";
pub const RECEIPT_TAG: &str = "commit-receipt";
pub const MAX_FILES: usize = 64;

const HOOK_MARK: &str = "# vestige-git-hook v1";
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
            let path = rest
                .strip_prefix("b/")
                .map_or_else(|| minus_path.clone().unwrap_or_default(), str::to_string);
            if !path.is_empty() {
                files.push(FileRanges {
                    path,
                    ranges: Vec::new(),
                });
            }
            continue;
        }
        let Some(spec) = line
            .strip_prefix("@@ ")
            .and_then(|rest| rest.split_whitespace().find_map(|w| w.strip_prefix('+')))
        else {
            continue;
        };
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

/// Added lines of the staged change, per file, for the pre-commit secret scan.
pub fn staged_added_lines(repo: &Path) -> Vec<(String, String)> {
    let mut args = DIFF_CACHED_FLAGS.to_vec();
    args.push("-U0");
    let diff = git(repo, &args).unwrap_or_default();
    let mut out: Vec<(String, String)> = Vec::new();
    let mut current = String::new();
    for line in diff.lines() {
        if let Some(rest) = line.strip_prefix("+++ ") {
            current = rest.strip_prefix("b/").unwrap_or("").to_string();
            continue;
        }
        if let Some(added) = line.strip_prefix('+')
            && !current.is_empty()
        {
            match out.last_mut() {
                Some((p, body)) if *p == current => {
                    body.push_str(added);
                    body.push('\n');
                }
                _ => out.push((current.clone(), format!("{added}\n"))),
            }
        }
    }
    out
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
    let mut seen: Vec<String> = Vec::new();
    let mut open = Vec::new();
    for item in items {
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
                prefix_str(digest, 16)
            ));
        }
    }
    open
}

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
    if let Some(staged_diff) = git(repo, DIFF_CACHED_FLAGS)
        && !staged_diff.trim().is_empty()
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
            problems.push(format!(
                "zombie regression: staged diff matches canonical git patch-id of reverted commit {} (reverted by {})",
                prefix_str(rev, 8),
                prefix_str(by, 8)
            ));
        }
    }
    let cfg = crate::tools::reflex::config_for(data_dir, Some(repo));
    if !cfg.commands.is_empty() {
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
        "pre-commit" => {
            "if [ ! -x \"$VESTIGE_BIN\" ]; then\n  echo \"vestige pre-commit: $VESTIGE_BIN not found; commit refused\" >&2\n  exit 1\nfi\nexec \"$VESTIGE_BIN\" hook pre-commit --repo \"$(git rev-parse --show-toplevel)\"\n"
        }
        "commit-msg" | "applypatch-msg" => {
            "if [ ! -x \"$VESTIGE_BIN\" ]; then\n  echo \"vestige commit-msg: $VESTIGE_BIN not found; commit refused\" >&2\n  exit 1\nfi\nexec \"$VESTIGE_BIN\" hook commit-msg --file \"$1\" --repo \"$(git rev-parse --show-toplevel)\"\n"
        }
        _ => {
            "[ -x \"$VESTIGE_BIN\" ] || exit 0\n\"$VESTIGE_BIN\" hook post-commit --repo \"$(git rev-parse --show-toplevel)\" || true\n"
        }
    };
    format!(
        "#!/bin/sh\n{HOOK_MARK} ({kind}), installed by `vestige init --git-hooks`.\nVESTIGE_BIN='{exe}'\n{tail}"
    )
}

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
