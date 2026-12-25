//! Deterministic Strata session capsule (#395).
//!
//! Pure projection by exact handle, scope, node type, tag, anchor path, and deadline.
//! `vestige capsule` fails open: missing/legacy stores or malformed input exit 0 with empty stdout.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use serde_json::{Value, json};
use strata::store::effect_receipt_id;

use crate::rulebook;
use crate::strata_memory::{self, read_store};

pub const CONTEXT_CAP: usize = 10_000;
pub const COMMAND: &str = "vestige capsule --harness claude-code --event session-start";
pub const SOURCES: [&str; 5] = ["startup", "resume", "clear", "compact", "fork"];
pub const MATCHER: &str = "startup|resume|clear|compact|fork";

const ATTACH_BUDGET: Duration = Duration::from_secs(8);
const HEX_DIGITS: &[u8; 16] = b"0123456789abcdef";

pub fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        if let Some(&hi) = HEX_DIGITS.get(usize::from(byte >> 4)) {
            out.push(hi as char);
        }
        if let Some(&lo) = HEX_DIGITS.get(usize::from(byte & 0xf)) {
            out.push(lo as char);
        }
    }
    out
}

pub fn head_token(
    seq: u64,
    frame_hash: &[u8; 32],
    prev_segment: &[u8; 32],
    checkpoint: Option<[u8; 32]>,
) -> String {
    let segment = if *prev_segment == strata::GENESIS_PREV_SEGMENT_HASH {
        "unsealed".to_string()
    } else {
        hex(prev_segment)
    };
    let ckpt = checkpoint.map_or_else(|| "none".into(), |hash| hex(&hash));
    format!("vst:head:{seq:016x}:{}:{segment}:{ckpt}", hex(frame_hash))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Request {
    pub source: String,
    pub mode: String,
    pub scope: String,
    pub codebase: Option<String>,
    pub branch: Option<String>,
    pub head_commit: Option<String>,
    pub changed_files: Vec<String>,
    pub since: Option<u64>,
}

impl Request {
    pub fn from_value(value: &Value) -> Self {
        let trim_nonempty = |v: Option<&Value>| {
            v.and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
        };
        let text = |key: &str| trim_nonempty(value.get(key));
        let codebase =
            text("codebase").or_else(|| trim_nonempty(value.pointer("/context/codebase")));
        let mut changed_files: Vec<String> = value
            .get("changed_files")
            .or_else(|| value.get("changedFiles"))
            .and_then(Value::as_array)
            .map_or_else(Vec::new, |rows| {
                rows.iter()
                    .filter_map(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .collect()
            });
        changed_files.sort();
        changed_files.dedup();
        Self {
            source: text("source").unwrap_or_default(),
            mode: text("mode").unwrap_or_else(|| "normal".into()),
            scope: text("scope").unwrap_or_else(|| "user".into()),
            codebase,
            branch: text("branch"),
            head_commit: text("head_commit").or_else(|| text("headCommit")),
            changed_files,
            since: value.get("since").and_then(Value::as_u64),
        }
    }

    fn full(&self) -> bool {
        matches!(self.source.as_str(), "startup" | "clear") || self.since.is_none()
    }
}

pub fn accepted_source(source: &str) -> bool {
    SOURCES.contains(&source)
}

fn skipped_capsule(reason: &str) -> Value {
    json!({
        "format": "capsule",
        "body": "",
        "handles": [],
        "skipped": reason,
        "appended": false,
    })
}

pub fn session_tool(
    storage: &vestige_core::Storage,
    args: Option<&Value>,
) -> Result<Value, String> {
    if !strata_memory::is_strata_backend(storage) {
        return Ok(skipped_capsule("legacy_store"));
    }
    let request = Request::from_value(args.unwrap_or(&Value::Null));
    if !accepted_source(&request.source) {
        return Ok(skipped_capsule("refused_source"));
    }
    let before = read_store(storage, |store| store.log().head());
    let body = read_store(storage, |store| render(store, &request)).unwrap_or_default();
    let after = read_store(storage, |store| store.log().head());
    if before != after {
        return Err("capsule render appended a frame".into());
    }
    let handles = handles_in(&body);
    Ok(json!({
        "format": "capsule",
        "body": body,
        "handles": handles,
        "appended": false,
    }))
}

fn origin_receipt(store: &strata::store::StrataStore, id: &str) -> String {
    store
        .origin_seq(id)
        .map(effect_receipt_id)
        .map_or_else(String::new, |rid| format!(" receipt `vst:{rid}`"))
}

fn opening_line(content: &str) -> String {
    content.chars().filter(|c| *c != '\n').take(80).collect()
}

fn render(store: &strata::store::StrataStore, request: &Request) -> String {
    let head = store.log().head();
    let checkpoint = store
        .checkpoints()
        .last()
        .map(strata::kernel::checkpoint::checkpoint_hash);
    let token = head_token(
        head.last_acked_seq,
        &head.last_frame_hash,
        &head.prev_segment_hash,
        checkpoint,
    );
    let clock = store.head_clock_ms();
    let digest = hex(&store.state_digest());
    let mut created: BTreeMap<String, u64> = BTreeMap::new();
    for write in store.node_writes() {
        created
            .entry(write.record.id.clone())
            .or_insert(write.frame_seq);
    }
    let since = if request.full() {
        None
    } else {
        request.since.filter(|&bound| bound <= head.last_acked_seq)
    };
    let keep = |id: &str| since.is_none_or(|bound| created.get(id).is_some_and(|seq| *seq > bound));

    let mut owner = Vec::new();
    let mut decisions = Vec::new();
    let mut changed = Vec::new();
    let mut retired = Vec::new();
    for record in store.nodes() {
        if !in_scope(&record.scope, &request.scope) {
            continue;
        }
        if record.tags.iter().any(|tag| tag == rulebook::OWNER_TAG) && record.is_live() {
            owner.push(record.content.clone());
        }
        if !record.is_live() {
            if let Some(bound) = since
                && let Some(next) = record.superseded_by.as_deref()
            {
                let old_seq = created.get(&record.id).copied().unwrap_or(0);
                let new_seq = created.get(next).copied().unwrap_or(u64::MAX);
                if old_seq <= bound && new_seq > bound {
                    retired.push(format!("- `vst:{}` retired by `vst:{next}`", record.id));
                }
            }
            continue;
        }
        if record.valid_from_ms > clock || clock >= record.valid_until_ms {
            continue;
        }
        let is_pinned = record
            .tags
            .iter()
            .any(|tag| vestige_hook::rules::is_authority_tag(tag));
        if (is_pinned || (record.node_type == "decision" && keep(&record.id)))
            && codebase_ok(&record.tags, request.codebase.as_deref())
        {
            decisions.push(decision_line(store, &record));
        }
        if keep(&record.id) && !request.changed_files.is_empty() {
            for anchor in store.anchors_for(&record.id) {
                if request
                    .changed_files
                    .iter()
                    .any(|path| path == &anchor.file_path)
                {
                    changed.push(anchor_line(store, &record.id, &anchor));
                }
            }
        }
    }
    decisions.sort();
    changed.sort();
    retired.sort();
    owner.sort();

    let mut due = Vec::new();
    for intention in store.intentions() {
        if intention.status != "active"
            || !in_scope(
                intention.scope.as_deref().unwrap_or("").trim(),
                &request.scope,
            )
        {
            continue;
        }
        let Some(deadline) = intention.deadline_ms.filter(|&d| d <= clock) else {
            continue;
        };
        let receipt = origin_receipt(store, &intention.id);
        let opening = opening_line(&intention.content);
        due.push(format!(
            "- `vst:intention:{}`{receipt} deadline={deadline} {opening}",
            intention.id
        ));
    }
    due.sort();

    let dropped = if request.source == "compact" {
        dropped_lines(store, &request.scope)
    } else {
        Vec::new()
    };

    let book = rulebook::apply_owner(
        rulebook::default_rulebook(),
        owner.iter().map(String::as_str),
    );
    let mut lines = vec![
        format!("capsule version={}:{}", rulebook::VERSION, rulebook::HANDLE),
        format!("head `{token}` clock={clock:020} digest={digest}"),
        format!(
            "source {} mode {} scope {}",
            request.source, request.mode, request.scope
        ),
    ];
    if let Some(branch) = &request.branch {
        lines.push(format!("branch {branch}"));
    }
    if let Some(commit) = &request.head_commit {
        lines.push(format!("commit {commit}"));
    }
    if let Some(bound) = since {
        lines.push(format!("delta since={bound:016x}"));
    }
    lines.push("## rulebook".into());
    lines.push(book);
    for (title, rows) in [
        ("pinned decisions", &decisions),
        ("changed files", &changed),
        ("due obligations", &due),
        ("retired", &retired),
        ("dropped", &dropped),
    ] {
        lines.push(format!("## {title}"));
        if rows.is_empty() {
            lines.push("none".into());
        } else {
            lines.extend(rows.iter().cloned());
        }
    }
    lines.join("\n")
}

fn in_scope(record_scope: &str, want: &str) -> bool {
    (if record_scope.is_empty() {
        "user"
    } else {
        record_scope
    }) == want
}

fn codebase_ok(tags: &[String], codebase: Option<&str>) -> bool {
    codebase.is_none_or(|name| {
        let want = format!("codebase:{name}");
        tags.iter().any(|tag| tag == &want)
    })
}

fn decision_line(store: &strata::store::StrataStore, record: &strata::store::NodeRecord) -> String {
    let receipt = origin_receipt(store, &record.id);
    let mut anchors: Vec<String> = store
        .anchors_for(&record.id)
        .into_iter()
        .map(|anchor| {
            let status = anchor.last_status.as_deref().unwrap_or("unchecked");
            let place = match &anchor.symbol {
                Some(symbol) if !symbol.is_empty() => format!("{}#{symbol}", anchor.file_path),
                _ => anchor.file_path.clone(),
            };
            format!(" `vst:anchor:{}` {place} {status}", anchor.id)
        })
        .collect();
    anchors.sort();
    format!(
        "- `vst:{}`{receipt}{} {}",
        record.id,
        anchors.join(""),
        opening_line(&record.content)
    )
}

fn anchor_line(
    store: &strata::store::StrataStore,
    node_id: &str,
    anchor: &strata::store::AnchorRecord,
) -> String {
    let receipt = origin_receipt(store, node_id);
    let status = anchor.last_status.as_deref().unwrap_or("unchecked");
    format!(
        "- `{}` `vst:{node_id}`{receipt} `vst:anchor:{}` {status}",
        anchor.file_path, anchor.id
    )
}

fn dropped_lines(store: &strata::store::StrataStore, scope: &str) -> Vec<String> {
    let nodes = store.nodes();
    let Some(audit) = nodes
        .iter()
        .filter(|r| {
            r.is_live()
                && in_scope(&r.scope, scope)
                && r.tags.iter().any(|tag| tag == "compaction-audit")
        })
        .max_by(|a, b| a.id.cmp(&b.id))
    else {
        return Vec::new();
    };
    let mut dropped: Vec<String> = audit
        .tags
        .iter()
        .filter_map(|tag| tag.strip_prefix("dropped:"))
        .filter(|id| id.strip_prefix("mem-").is_some_and(|rest| is_hex(rest, 16)))
        .map(|id| format!("- `vst:{id}`"))
        .collect();
    dropped.sort();
    dropped.dedup();
    dropped
}

/// Backtick tokens that match the `vst:` grammar, in order, once each.
pub fn handles_in(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes.get(i).copied() != Some(b'`') {
            i += 1;
            continue;
        }
        let start = i + 1;
        let Some(end) = text.get(start..).and_then(|s| s.find('`')) else {
            break;
        };
        let Some(token) = text.get(start..start + end) else {
            break;
        };
        if accept_handle(token) && !out.iter().any(|seen| seen == token) {
            out.push(token.to_string());
        }
        i = start + end + 1;
    }
    out
}

fn accept_handle(token: &str) -> bool {
    let Some(rest) = token.strip_prefix("vst:") else {
        return false;
    };
    if rest == "rulebook:1" {
        return true;
    }
    if let Some(hex16) = rest.strip_prefix("head:") {
        let mut parts = hex16.split(':');
        let (seq, frame, segment, ckpt) = (
            parts.next().unwrap_or(""),
            parts.next().unwrap_or(""),
            parts.next().unwrap_or(""),
            parts.next().unwrap_or(""),
        );
        return parts.next().is_none()
            && is_hex(seq, 16)
            && is_hex(frame, 64)
            && (segment == "unsealed" || is_hex(segment, 64))
            && (ckpt == "none" || is_hex(ckpt, 64));
    }
    if let Some(id) = rest
        .strip_prefix("eff-")
        .or_else(|| rest.strip_prefix("mem-"))
    {
        return is_hex(id, 16);
    }
    if let Some(id) = rest
        .strip_prefix("anchor:")
        .or_else(|| rest.strip_prefix("intention:"))
    {
        return !id.is_empty() && !id.contains(|c: char| c.is_whitespace() || c == '`');
    }
    false
}

fn is_hex(text: &str, len: usize) -> bool {
    text.len() == len && text.bytes().all(|b| b.is_ascii_hexdigit())
}

pub fn adapt(harness: &str, body: &str) -> String {
    let body = fit(harness, body);
    match harness {
        "plain" => {
            if body.is_empty() {
                String::new()
            } else {
                format!("{body}\n")
            }
        }
        "claude-code" | "codex" => serde_json::to_string(&json!({
            "hookSpecificOutput": {
                "hookEventName": "SessionStart",
                "additionalContext": body,
            }
        }))
        .unwrap_or_default(),
        _ => String::new(),
    }
}

fn fit(harness: &str, body: &str) -> String {
    let cap = match harness {
        "claude-code" | "codex" => CONTEXT_CAP,
        "plain" => usize::MAX,
        _ => 0,
    };
    if body.len() <= cap {
        return body.to_string();
    }
    let mut kept: Vec<&str> = Vec::new();
    let mut omitted_count = 0usize;
    let mut used = 0usize;
    for line in body.lines() {
        let extra = line.len() + usize::from(!kept.is_empty());
        if used + extra > cap {
            if !line.trim().is_empty() {
                omitted_count += 1;
            }
            continue;
        }
        used += extra;
        kept.push(line);
    }
    let mut text = kept.join("\n");
    if omitted_count == 0 {
        return text;
    }
    loop {
        let note = format!("+{omitted_count} older decisions omitted");
        let extra = note.len() + usize::from(!text.is_empty());
        if text.len() + extra <= cap {
            if !text.is_empty() {
                text.push('\n');
            }
            text.push_str(&note);
            return text;
        }
        let Some(dropped) = kept.pop() else {
            return if note.len() <= cap {
                note
            } else {
                String::new()
            };
        };
        if !dropped.trim().is_empty() {
            omitted_count += 1;
        }
        text = kept.join("\n");
    }
}

pub struct RunOutput {
    pub stdout: String,
    pub stderr: String,
}

pub fn execute(
    data_dir: &Path,
    harness: &str,
    event: &str,
    mode_flag: Option<&str>,
    stdin: &str,
) -> RunOutput {
    match execute_inner(data_dir, harness, event, mode_flag, stdin) {
        Ok(stdout) => RunOutput {
            stdout,
            stderr: String::new(),
        },
        Err(err) => {
            let notice =
                format!("[VESTIGE-MEMORY-UNAVAILABLE]: failed to load memory capsule ({err})");
            let adapted = adapt(harness, &notice);
            let stdout = if adapted.is_empty() {
                format!("{notice}\n")
            } else if adapted.ends_with('\n') {
                adapted
            } else {
                format!("{adapted}\n")
            };
            RunOutput {
                stdout,
                stderr: format!("capsule: {err}\n"),
            }
        }
    }
}

fn execute_inner(
    data_dir: &Path,
    harness: &str,
    event: &str,
    mode_flag: Option<&str>,
    stdin: &str,
) -> Result<String, String> {
    if event != "session-start" {
        return Err(format!("refused event {event}"));
    }
    if !matches!(harness, "claude-code" | "codex" | "plain") {
        return Err(format!("refused harness {harness}"));
    }
    let payload: Value =
        serde_json::from_str(stdin.trim()).map_err(|_| "malformed stdin".to_string())?;
    if !payload.is_object() {
        return Err("malformed stdin".into());
    }
    let mut request = Request::from_value(&payload);
    if !accepted_source(&request.source) {
        return Err(format!("refused source {}", request.source));
    }
    let cwd = payload
        .get("cwd")
        .and_then(Value::as_str)
        .map(PathBuf::from)
        .or_else(|| std::env::current_dir().ok())
        .ok_or_else(|| "no cwd".to_string())?;
    if request.since.is_none()
        && matches!(request.source.as_str(), "resume" | "fork")
        && let Some(path) = payload.get("transcript_path").and_then(Value::as_str)
    {
        request.since = since_from_transcript(Path::new(path));
    }
    let (mode, branch, commit, files) = git_facts(&cwd);
    if let Some(flag) = mode_flag {
        request.mode = flag.to_string();
    } else if request.mode == "normal" {
        request.mode = mode;
    }
    if request.branch.is_none() {
        request.branch = branch;
    }
    if request.head_commit.is_none() {
        request.head_commit = commit;
    }
    if request.changed_files.is_empty() {
        request.changed_files = files;
    }
    if !data_dir.join("log").is_dir() {
        return Err("no strata log".into());
    }
    let body = match crate::attach::try_serve_lock(data_dir) {
        Ok(None) => body_through_owner(data_dir, &request)?,
        Ok(Some(lock)) => {
            let lock = std::sync::Arc::new(lock);
            let storage =
                strata_memory::open_with_serve_lock(data_dir, std::sync::Arc::clone(&lock))
                    .map_err(|err| err.to_string())?;
            let value = session_tool(storage.as_ref(), Some(&request_value(&request)))?;
            drop(storage);
            drop(lock);
            value
                .get("body")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string()
        }
        Err(err) => return Err(err.to_string()),
    };
    if body.is_empty() {
        return Err("empty capsule".into());
    }
    let stdout = adapt(harness, &body);
    if stdout.is_empty() {
        return Err("adapter produced nothing".into());
    }
    Ok(if stdout.ends_with('\n') {
        stdout
    } else {
        format!("{stdout}\n")
    })
}

fn request_value(request: &Request) -> Value {
    json!({
        "format": "capsule",
        "source": request.source,
        "mode": request.mode,
        "scope": request.scope,
        "codebase": request.codebase,
        "branch": request.branch,
        "head_commit": request.head_commit,
        "changed_files": request.changed_files,
        "since": request.since,
    })
}

fn body_through_owner(data_dir: &Path, request: &Request) -> Result<String, String> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|err| err.to_string())?;
    let value = rt
        .block_on(async {
            tokio::time::timeout(
                ATTACH_BUDGET,
                crate::attach::call_tool(data_dir, "session_start", request_value(request)),
            )
            .await
        })
        .map_err(|_| "owner did not answer before the hook budget".to_string())?
        .map_err(|err| err.to_string())?;
    Ok(value
        .get("body")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string())
}

pub fn run_cli(data_dir: &Path, harness: &str, event: &str, mode: Option<&str>) -> ! {
    let mut stdin = String::new();
    let _ = std::io::stdin().take(1 << 20).read_to_string(&mut stdin);
    let output = execute(data_dir, harness, event, mode, &stdin);
    if !output.stderr.is_empty() {
        let _ = std::io::stderr().write_all(output.stderr.as_bytes());
    }
    if !output.stdout.is_empty() {
        let _ = std::io::stdout().write_all(output.stdout.as_bytes());
        let _ = std::io::stdout().flush();
    }
    std::process::exit(0);
}

fn is_untrusted_transcript_record(val: &Value) -> bool {
    let is_untrusted_role = |s: &str| {
        matches!(
            s.trim().to_ascii_lowercase().as_str(),
            "assistant" | "user" | "tool_result" | "tool_use"
        )
    };
    val.get("type")
        .and_then(Value::as_str)
        .is_some_and(is_untrusted_role)
        || val
            .get("role")
            .and_then(Value::as_str)
            .is_some_and(is_untrusted_role)
        || val
            .pointer("/message/role")
            .and_then(Value::as_str)
            .is_some_and(is_untrusted_role)
}

fn since_from_transcript(path: &Path) -> Option<u64> {
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() || meta.len() > 8 * 1024 * 1024 {
        return None;
    }
    let text = std::fs::read_to_string(path).ok()?;
    let mut last = None;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        // Never trust `vst:head:` tokens spoofed inside assistant/user transcript messages.
        if let Ok(parsed) = serde_json::from_str::<Value>(trimmed) {
            if is_untrusted_transcript_record(&parsed) {
                continue;
            }
            let is_system_hook = parsed.get("type").and_then(Value::as_str).is_some_and(|t| {
                t.eq_ignore_ascii_case("system") || t.eq_ignore_ascii_case("hook")
            });
            if !is_system_hook {
                continue;
            }
        } else {
            let low = trimmed.to_ascii_lowercase();
            if low.starts_with("assistant:") || low.starts_with("user:") {
                continue;
            }
        }
        for handle in handles_in(trimmed) {
            if let Some(rest) = handle.strip_prefix("vst:head:")
                && let Some((seq_hex, _)) = rest.split_once(':')
                && is_hex(seq_hex, 16)
                && let Ok(seq) = u64::from_str_radix(seq_hex, 16)
            {
                last = Some(seq);
            }
        }
    }
    last
}

fn extend_trimmed_lines(files: &mut Vec<String>, text: &str) {
    files.extend(
        text.lines()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string),
    );
}

fn git_facts(cwd: &Path) -> (String, Option<String>, Option<String>, Vec<String>) {
    let mode = git_mode(cwd);
    let branch = git_out(cwd, &["rev-parse", "--abbrev-ref", "HEAD"]);
    let commit = git_out(cwd, &["rev-parse", "HEAD"]);
    let mut files = Vec::new();
    for args in [
        ["diff", "--name-only"].as_slice(),
        ["diff", "--name-only", "--cached"].as_slice(),
        ["ls-files", "--others", "--exclude-standard"].as_slice(),
    ] {
        if let Some(text) = git_out(cwd, args) {
            extend_trimmed_lines(&mut files, &text);
        }
    }
    if mode == "merge"
        && let Some(text) = git_out(cwd, &["diff", "--name-only", "--diff-filter=U"])
    {
        extend_trimmed_lines(&mut files, &text);
    }
    files.sort();
    files.dedup();
    (mode, branch, commit, files)
}

fn git_out(cwd: &Path, args: &[&str]) -> Option<String> {
    let output = Command::new("git")
        .arg("-C")
        .arg(cwd)
        .args(args)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?;
    let text = text.trim();
    (!text.is_empty()).then(|| text.to_string())
}

fn git_mode(cwd: &Path) -> String {
    let Some(git) = git_dir(cwd) else {
        return "normal".into();
    };
    if git.join("MERGE_HEAD").is_file() {
        "merge".into()
    } else if git.join("rebase-merge").is_dir() || git.join("rebase-apply").is_dir() {
        "rebase".into()
    } else if git.join("BISECT_LOG").is_file() {
        "bisect".into()
    } else {
        "normal".into()
    }
}

fn git_dir(cwd: &Path) -> Option<PathBuf> {
    for dir in cwd.ancestors() {
        let dot = dir.join(".git");
        if dot.is_dir() {
            return Some(dot);
        }
        if dot.is_file() {
            let text = std::fs::read_to_string(&dot).ok()?;
            let gitdir = text
                .lines()
                .find_map(|line| line.trim().strip_prefix("gitdir:"))?
                .trim();
            return Some(dir.join(gitdir));
        }
    }
    None
}

pub fn is_capsule_command(command: &str) -> bool {
    command == COMMAND
}

pub fn append_fragment(settings: &mut Value, fragment: &Value) -> bool {
    let Some(groups) = fragment
        .pointer("/hooks/SessionStart")
        .and_then(Value::as_array)
    else {
        return false;
    };
    let Some(event) = settings
        .as_object_mut()
        .and_then(|root| {
            root.entry("hooks")
                .or_insert_with(|| json!({}))
                .as_object_mut()
        })
        .and_then(|hooks| {
            hooks
                .entry("SessionStart")
                .or_insert_with(|| json!([]))
                .as_array_mut()
        })
    else {
        return false;
    };
    let mut added = false;
    for group in groups {
        if !event.iter().any(|existing| existing == group) {
            event.push(group.clone());
            added = true;
        }
    }
    added
}

pub fn load_fragment(path: &Path) -> Result<Value, String> {
    let text = std::fs::read_to_string(path).map_err(|err| err.to_string())?;
    serde_json::from_str(&text).map_err(|err| err.to_string())
}
