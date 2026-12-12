//! `vestige hook session-start`: rules that survive the compact.
//!
//! A Claude Code `SessionStart` command hook runs on `startup`, `resume`,
//! `clear` and `compact`. This module turns its stdin payload into the hook's
//! stdout: the decision and correction memories recorded under a few exact
//! tags, each line carrying its memory id, as `additionalContext`.
//!
//! The tags are fixed by rule, never guessed from text:
//!
//! - `pinned`;
//! - each line of an optional `.vestige-rules` file in `cwd` (or the
//!   repository root), one exact tag per line, `#` for comments;
//! - only when asked for (`--repo-tag`): the git repository name of the
//!   payload's `cwd` (the `origin` remote's name, else the main checkout's
//!   folder name, else the folder name), plus its lowercase spelling when
//!   that differs. It is off by default because a store that tags every
//!   memory with its project holds far more than rules under that tag.
//!
//! Each tag is resolved as an exact handle (`recall` `handle`): a memory is
//! listed only when it carries that tag byte for byte. Nothing is searched,
//! ranked by similarity or matched by words. The caller (the CLI) does the
//! store access, through the running owner or the log directly; this module
//! is pure apart from reading the repository's `.git` and `.vestige-rules`
//! files.
//!
//! Fail open: a payload this module cannot use gives `None`, and the hook
//! prints nothing and exits 0, so a broken store never blocks a session.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};

/// The fixed tag every session gets, whatever the repository.
pub const PINNED_TAG: &str = "pinned";

/// The per-repository rules file: one exact tag per line.
pub const RULES_FILE: &str = ".vestige-rules";

/// Node types a session gets reminded of.
pub const RULE_TYPES: [&str; 3] = ["rule", "decision", "correction"];

/// Most tags read from a rules file.
const MAX_FILE_TAGS: usize = 32;

/// Longest tag accepted from a rules file, in bytes.
const MAX_TAG_BYTES: usize = 200;

/// Largest rules file read, in bytes.
const MAX_RULES_FILE_BYTES: u64 = 16 * 1024;

/// Longest memory content shown on one line, in characters.
const MAX_LINE_CHARS: usize = 600;

/// Defaults for the rendered context, bounded by the host `additionalContext` cap (10,000 chars)
/// and overridable via `VESTIGE_RULES_MAX_ITEMS` / `VESTIGE_RULES_MAX_BYTES`.
pub const DEFAULT_MAX_ITEMS: usize = 64;
pub const DEFAULT_MAX_BYTES: usize = 9_600;

/// What a `SessionStart` hook receives on stdin. Unknown fields are ignored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionStartInput {
    pub session_id: Option<String>,
    pub cwd: Option<PathBuf>,
    /// `startup`, `resume`, `clear`, `compact` (or `fork`). `startup` when
    /// the payload names none.
    pub source: String,
    pub hook_event_name: Option<String>,
}

/// Parse the hook payload. `None` when it is not a JSON object, or when it
/// names an event other than `SessionStart` (the hook's output would be
/// wrong for that event).
pub fn parse_input(raw: &str) -> Option<SessionStartInput> {
    let value: Value = serde_json::from_str(raw.trim()).ok()?;
    let object = value.as_object()?;
    let text = |key: &str| {
        object
            .get(key)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .map(str::to_string)
    };
    let hook_event_name = text("hook_event_name");
    if hook_event_name
        .as_deref()
        .is_some_and(|name| name != "SessionStart")
    {
        return None;
    }
    Some(SessionStartInput {
        session_id: text("session_id"),
        cwd: text("cwd").map(PathBuf::from),
        source: text("source").unwrap_or_else(|| "startup".to_string()),
        hook_event_name,
    })
}

/// The exact tags a session in `cwd` is given, in order, without duplicates:
/// the repository name and its lowercase spelling (only when `repo_tag` is
/// set), `pinned`, then the rules file's tags.
pub fn rule_tags(cwd: &Path, repo_tag: bool) -> Vec<String> {
    let mut tags: Vec<String> = Vec::new();
    let mut push = |tag: String| {
        if !tag.is_empty() && !tags.contains(&tag) {
            tags.push(tag);
        }
    };
    let checkout = find_checkout(cwd);
    if repo_tag && let Some(name) = repo_name(cwd, checkout.as_ref()) {
        let lower = name.to_ascii_lowercase();
        push(name);
        push(lower);
    }
    push(PINNED_TAG.to_string());
    let mut files = vec![cwd.join(RULES_FILE)];
    if let Some(checkout) = &checkout
        && checkout.toplevel != cwd
    {
        files.push(checkout.toplevel.join(RULES_FILE));
    }
    for file in files {
        for tag in read_rules_file(&file) {
            push(tag);
        }
    }
    tags
}

/// Tags listed in a rules file: one per line, trimmed, `#` starts a comment
/// line, blank lines skipped. A missing or unreadable file lists none.
pub fn read_rules_file(path: &Path) -> Vec<String> {
    let Ok(meta) = std::fs::metadata(path) else {
        return Vec::new();
    };
    if !meta.is_file() || meta.len() > MAX_RULES_FILE_BYTES {
        return Vec::new();
    }
    let Ok(text) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    parse_rules_text(&text)
}

/// [`read_rules_file`] on text already read.
pub fn parse_rules_text(text: &str) -> Vec<String> {
    text.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .filter(|line| line.len() <= MAX_TAG_BYTES)
        .map(str::to_string)
        .take(MAX_FILE_TAGS)
        .collect()
}

/// A git checkout found above a directory.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Checkout {
    /// The working tree's root (the directory holding `.git`).
    toplevel: PathBuf,
    /// The repository's common git directory (for a linked worktree, the
    /// main checkout's `.git`).
    common_dir: Option<PathBuf>,
}

fn find_checkout(cwd: &Path) -> Option<Checkout> {
    for dir in cwd.ancestors() {
        let dot_git = dir.join(".git");
        if dot_git.is_dir() {
            return Some(Checkout {
                toplevel: dir.to_path_buf(),
                common_dir: Some(dot_git),
            });
        }
        if dot_git.is_file() {
            return Some(Checkout {
                toplevel: dir.to_path_buf(),
                common_dir: linked_common_dir(dir, &dot_git),
            });
        }
    }
    None
}

/// The common git directory of a linked worktree or submodule, from its
/// `.git` file (`gitdir: <path>`) and that directory's `commondir` file.
fn linked_common_dir(toplevel: &Path, dot_git_file: &Path) -> Option<PathBuf> {
    let text = std::fs::read_to_string(dot_git_file).ok()?;
    let gitdir = text
        .lines()
        .find_map(|line| line.trim().strip_prefix("gitdir:"))?
        .trim();
    let gitdir = toplevel.join(gitdir);
    match std::fs::read_to_string(gitdir.join("commondir")) {
        Ok(common) => Some(gitdir.join(common.trim())),
        Err(_) => Some(gitdir),
    }
}

/// The repository's name: the `origin` remote's last path segment (without
/// `.git`), else the main checkout's folder name, else the working tree's
/// folder name; outside git, the folder name of `cwd`.
fn repo_name(cwd: &Path, checkout: Option<&Checkout>) -> Option<String> {
    let Some(checkout) = checkout else {
        return folder_name(cwd);
    };
    if let Some(common) = &checkout.common_dir {
        if let Some(name) = origin_name(&common.join("config")) {
            return Some(name);
        }
        let common = normalize(common);
        if common.file_name().is_some_and(|name| name == ".git")
            && let Some(name) = common.parent().and_then(folder_name)
        {
            return Some(name);
        }
    }
    folder_name(&checkout.toplevel)
}

/// `a/b/../c` as `a/c`, without touching the filesystem.
fn normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            std::path::Component::ParentDir => {
                out.pop();
            }
            std::path::Component::CurDir => {}
            other => out.push(other),
        }
    }
    out
}

fn folder_name(path: &Path) -> Option<String> {
    path.file_name()
        .and_then(|name| name.to_str())
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .map(str::to_string)
}

/// The name in `[remote "origin"] url = ...` of a git config file.
fn origin_name(config: &Path) -> Option<String> {
    let text = std::fs::read_to_string(config).ok()?;
    let mut in_origin = false;
    for line in text.lines() {
        let line = line.trim();
        if line.starts_with('[') {
            in_origin = line == "[remote \"origin\"]";
            continue;
        }
        if !in_origin {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        if key.trim() != "url" {
            continue;
        }
        let url = value.trim().trim_end_matches('/');
        let last = url.rsplit(['/', ':', '\\']).next()?;
        let name = last.strip_suffix(".git").unwrap_or(last).trim();
        if !name.is_empty() {
            return Some(name.to_string());
        }
    }
    None
}

/// One memory a tag resolved to, as the `recall` handle payload gives it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuleNode {
    pub id: String,
    pub node_type: String,
    pub content: String,
    /// RFC 3339, when the recall payload carries it.
    pub created_at: Option<String>,
}

/// The memories an exact-tag `recall` returned. Only a `kind: "tag"` answer
/// counts: an id or id-prefix match, an ambiguity or a miss gives nothing,
/// because the hook asked for a tag.
pub fn nodes_from_recall(value: &Value) -> Vec<RuleNode> {
    if value.get("kind").and_then(Value::as_str) != Some("tag") {
        return Vec::new();
    }
    value
        .get("nodes")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|node| !is_uncompiled_auto_reflex_noise(node))
        .filter_map(|node| {
            Some(RuleNode {
                id: node.get("id")?.as_str()?.to_string(),
                node_type: node
                    .get("type")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
                content: node
                    .get("content")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
                created_at: node
                    .get("createdAt")
                    .and_then(Value::as_str)
                    .map(str::to_string),
            })
        })
        .collect()
}

fn is_uncompiled_auto_reflex_noise(node: &Value) -> bool {
    let node_type = node.get("type").and_then(Value::as_str).unwrap_or_default();
    if node_type.eq_ignore_ascii_case("rule") {
        return false;
    }
    let tags: Vec<String> = node
        .get("tags")
        .and_then(Value::as_array)
        .map_or_default(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        });
    if !tags.iter().any(|t| t == "auto-reflex-directive") {
        return false;
    }
    if tags.iter().any(|t| {
        matches!(
            t.as_str(),
            "writing-style" | "standing-rule" | "hard-constraint"
        )
    }) {
        return false;
    }
    let id = node.get("id").and_then(Value::as_str).unwrap_or("noise");
    let content = node
        .get("content")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let compiled =
        vestige_hook::rules::compile_memory_to_rules(id, content, node_type, &tags, "user", 0);
    compiled.is_empty() && !vestige_hook::rules::is_imperative_directive_prompt(content)
}

/// Limits on the rendered context.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    pub max_items: usize,
    pub max_bytes: usize,
}

impl Default for Limits {
    fn default() -> Self {
        let max_items = std::env::var("VESTIGE_RULES_MAX_ITEMS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(DEFAULT_MAX_ITEMS);
        let max_bytes = std::env::var("VESTIGE_RULES_MAX_BYTES")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n >= 512)
            .unwrap_or(DEFAULT_MAX_BYTES);
        Self {
            max_items,
            max_bytes,
        }
    }
}

/// The context text for the resolved tags, or `None` when no decision or
/// correction memory carries any of them.
///
/// `resolved` pairs each tag with the memories it resolved to. A memory
/// under several tags is listed once, with each tag. Newest first: by
/// `createdAt` when the payload carries it, then by id (Strata ids are
/// `mem-<log sequence>`, so a later id is a later write).
pub fn render_context(
    resolved: &[(String, Vec<RuleNode>)],
    source: &str,
    limits: Limits,
) -> Option<String> {
    let mut by_id: BTreeMap<String, (RuleNode, Vec<String>)> = BTreeMap::new();
    for (tag, nodes) in resolved {
        for node in nodes {
            if !RULE_TYPES
                .iter()
                .any(|t| t.eq_ignore_ascii_case(&node.node_type))
            {
                continue;
            }
            let entry = by_id
                .entry(node.id.clone())
                .or_insert_with(|| (node.clone(), Vec::new()));
            if !entry.1.contains(tag) {
                entry.1.push(tag.clone());
            }
        }
    }
    if by_id.is_empty() {
        return None;
    }
    let mut keyed_rules: Vec<_> = by_id
        .into_values()
        .map(|(node, matched)| {
            let p = if matched
                .iter()
                .any(|t| t == "owner-directive" || t.starts_with("forbid:"))
            {
                2
            } else {
                i32::from(node.node_type == "correction")
            };
            let ts = node
                .created_at
                .as_deref()
                .and_then(|at| chrono::DateTime::parse_from_rfc3339(at).ok());
            (p, ts, node, matched)
        })
        .collect();
    keyed_rules.sort_by(|(pa, ta, a, _), (pb, tb, b, _)| {
        pb.cmp(pa)
            .then_with(|| tb.cmp(ta))
            .then_with(|| b.id.cmp(&a.id))
    });
    let rules: Vec<(RuleNode, Vec<String>)> = keyed_rules
        .into_iter()
        .map(|(_, _, node, matched)| (node, matched))
        .collect();

    let tags: Vec<&str> = resolved.iter().map(|(tag, _)| tag.as_str()).collect();
    let total = rules.len();
    let header = format!(
        "Vestige rules for this session (source: {source}). These are the decision and \
         correction memories recorded under the exact tags [{}], newest first. They were \
         resolved by exact tag through recall(handle=...), not by search or similarity. \
         Each line starts with its memory id; recall(handle='<id>') returns the full memory \
         and receipt(action='get', receipt_id='<id>') its receipt on the hash-chained log.{}",
        tags.join(", "),
        if source == "compact" {
            " The conversation was just compacted: these rules are restated from the log, \
             whatever the summary kept."
        } else {
            ""
        }
    );
    // Room kept for the closing line that names what was left out.
    let reserve = 240;
    let mut text = header;
    let mut shown = 0usize;
    for (node, matched) in &rules {
        if shown >= limits.max_items {
            break;
        }
        let line = rule_line(node, matched);
        if text.len() + 1 + line.len() + reserve > limits.max_bytes {
            if shown == 0 {
                // Always show the newest rule, cut to what fits.
                let room = limits.max_bytes.saturating_sub(text.len() + 1 + reserve);
                let cut = cut_to_bytes(&line, room);
                if !cut.is_empty() {
                    text.push('\n');
                    text.push_str(&cut);
                    shown = 1;
                }
            }
            break;
        }
        text.push('\n');
        text.push_str(&line);
        shown += 1;
    }
    if shown == 0 {
        return None;
    }
    if shown < total {
        let _ = std::fmt::Write::write_fmt(
            &mut text,
            format_args!(
                "\n{} more under these tags left out (limit {} entries, {} bytes); \
                 recall(handle='<tag>') lists every one.",
                total - shown,
                limits.max_items,
                limits.max_bytes
            ),
        );
    }
    Some(text)
}

fn rule_line(node: &RuleNode, matched: &[String]) -> String {
    let content: String = node
        .content
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let content = if content.chars().count() > MAX_LINE_CHARS {
        let mut cut: String = content.chars().take(MAX_LINE_CHARS).collect();
        cut.push_str(" [...]");
        cut
    } else {
        content
    };
    let date = node
        .created_at
        .as_deref()
        .and_then(|at| at.get(..10))
        .map_or_default(|day| format!(", {day}"));
    format!(
        "- {} [{}, tag {}{}] {}",
        node.id,
        node.node_type,
        matched.join(" + "),
        date,
        content
    )
}

/// The longest prefix of `text` within `max` bytes, on a char boundary.
fn cut_to_bytes(text: &str, max: usize) -> String {
    if text.len() <= max {
        return text.to_string();
    }
    let mut end = max;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    text[..end].to_string()
}

/// The hook's stdout for `context`.
pub fn hook_output(context: &str) -> Value {
    json!({
        "hookSpecificOutput": {
            "hookEventName": "SessionStart",
            "additionalContext": context,
        }
    })
}

/// Rules files one repository may carry. The project tool writes the same
/// fenced block into each of them.
pub const RULES_FILENAMES: [&str; 4] = ["CLAUDE.md", "AGENTS.md", "GEMINI.md", ".cursorrules"];

/// Flags for a missing path or a command whose recorded runs failed.
/// `failed` pairs a command line with the memory id that recorded the failure.
/// A path that exists, and a command with no failure record, stay quiet.
pub fn rules_file_flags(cwd: &Path, failed: &[(String, String)]) -> Vec<String> {
    let mut out = Vec::new();
    for name in RULES_FILENAMES {
        let path = cwd.join(name);
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        out.extend(flags_in(name, cwd, &text, failed));
    }
    out.sort();
    out.dedup();
    out
}

fn flags_in(name: &str, cwd: &Path, text: &str, failed: &[(String, String)]) -> Vec<String> {
    let mut failed_map: std::collections::HashMap<&str, &str> =
        std::collections::HashMap::with_capacity(failed.len());
    for (command, receipt) in failed {
        failed_map
            .entry(command.as_str())
            .or_insert(receipt.as_str());
    }
    let mut out = Vec::new();
    let mut fenced = false;
    for (number, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.starts_with("```") {
            fenced = !fenced;
            continue;
        }
        if fenced {
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            if let Some(receipt) = failed_map.get(trimmed) {
                out.push(format!(
                    "{name}:{} command `{trimmed}` failed, receipt `{receipt}`",
                    number + 1
                ));
            }
            continue;
        }
        for token in backtick_tokens(line) {
            if !path_token(&token) {
                continue;
            }
            let candidate = if Path::new(&token).is_absolute() {
                PathBuf::from(&token)
            } else {
                cwd.join(&token)
            };
            if !candidate.exists() {
                out.push(format!(
                    "{name}:{} path `{token}` is not in the tree",
                    number + 1
                ));
            }
        }
    }
    out
}

fn backtick_tokens(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = line;
    while let Some(start) = rest.find('`') {
        let after = &rest[start + 1..];
        let Some(end) = after.find('`') else {
            break;
        };
        out.push(after[..end].to_string());
        rest = &after[end + 1..];
    }
    out
}

fn path_token(token: &str) -> bool {
    if token.is_empty()
        || token.len() > 240
        || token.contains([' ', '\t', ':', '*', '?', '`'])
        || token.starts_with("http")
        || token.starts_with("vst")
        || token.starts_with('$')
    {
        return false;
    }
    token.contains('/') || token.contains('.')
}
