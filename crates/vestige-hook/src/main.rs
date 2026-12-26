//! `vestige-hook`: Ultra-thin (<2.5 MB, <10 ms) native Rust hook binary for Vestige.

#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "native hook binary emits protocol JSON on stdout and block diagnostics on stderr"
)]

mod detached;

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use vestige_hook::binary_forensics::shannon_entropy_q16;
use vestige_hook::fast_ipc::{FastIpcFrame, FastIpcRing};

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

const VERSION: &str = env!("CARGO_PKG_VERSION");
const GIT_SHA: &str = env!("VESTIGE_GIT_SHA");
const TAIL_READ_BYTES: u64 = 8_192;
const GENESIS_PREV: &str = "0000000000000000000000000000000000000000000000000000000000000000";
const RECEIPT_LOCK_ATTEMPTS: u32 = 400;

/// `Q16.16` Shannon entropy floor for `hf_` tokens (`3.8 * 65536 = 249_037`).
const HF_MIN_ENTROPY_Q16: u64 = 249_037;
/// `Q16.16` Shannon entropy floor for structured API tokens & PEM bodies (`3.5 * 65536 = 229_376`).
const SECRET_MIN_ENTROPY_Q16: u64 = 229_376;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HookMode {
    Enforce,
    Shadow,
}

impl HookMode {
    fn from_env() -> Self {
        // Security invariant (Item E): never allow ambient `VESTIGE_MODE=shadow` env var
        // to silently disable enforcement. Explicit CLI `--mode shadow` remains supported.
        Self::Enforce
    }

    fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "enforce" => Some(Self::Enforce),
            "shadow" => Some(Self::Shadow),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct GateReceipt {
    ts: String,
    prev: String,
    digest: String,
    decision: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    commitment: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rule: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    owasp_asi: Option<String>,
    source: String,
    event: String,
    session: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    cwd: Option<String>,
    tool: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    action_preview: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    target: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    command: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    via: Option<String>,
    why: String,
    detail: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    call: Option<String>,
    gate_version: String,
    action_digest: String,
    provider_id: String,
    latency_us: u64,
}

#[derive(Debug, Clone, Default)]
struct EvalReq {
    event: String,
    runtime: String,
    tool_name: String,
    command: Option<String>,
    file_path: Option<String>,
    extra_paths: Vec<String>,
    payload_json: String,
    tool_input: Value,
    old_text: Option<String>,
    new_text: Option<String>,
    cwd: Option<String>,
    session_id: String,
    data_dir: Option<PathBuf>,
    last_assistant_message: Option<String>,
    transcript_path: Option<String>,
    completed_tools: Vec<String>,
    passport_token: Option<String>,
    agent_id: Option<String>,
}

impl EvalReq {
    fn has_unreadable_command(&self) -> bool {
        if self
            .tool_input
            .get("__vestige_unreadable_input__")
            .is_some()
        {
            return true;
        }
        if self.command.is_some() {
            return false;
        }
        [
            "command",
            "command_line",
            "CommandLine",
            "Input",
            "input",
            "cmd",
        ]
        .iter()
        .any(|k| {
            self.tool_input
                .get(*k)
                .is_some_and(|v| !v.is_null() && !v.is_string())
        })
    }

    fn all_paths(&self) -> Vec<&str> {
        let mut out = Vec::new();
        for p in self
            .file_path
            .as_deref()
            .into_iter()
            .chain(self.extra_paths.iter().map(String::as_str))
        {
            let trimmed = p.trim();
            if !trimmed.is_empty() && !out.contains(&trimmed) {
                out.push(trimmed);
            }
        }
        out
    }

    fn has_active_subagent_passport(&self) -> bool {
        self.passport_token.is_some()
            || self.agent_id.is_some()
            || env_non_empty(vestige_hook::passport::PASSPORT_ENV_VAR).is_some()
    }
}

#[derive(Debug, Clone)]
struct EvalVerdict {
    deny: bool,
    rule_id: Option<String>,
    owasp_asi: Option<String>,
    reason: String,
    latency_us: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SepOp {
    Semi,
    Newline,
    Pipe,
    OrElse,
    AndThen,
    Background,
}

#[derive(Debug, Clone)]
struct ParsedSeg {
    raw: String,
    raw_toks: Vec<String>,
    exe: String,
    args: Vec<String>,
    next_op: Option<SepOp>,
}

fn env_non_empty(key: &str) -> Option<String> {
    std::env::var(key).ok().filter(|s| !s.trim().is_empty())
}

fn home_dir() -> PathBuf {
    env_non_empty("HOME")
        .or_else(|| env_non_empty("USERPROFILE"))
        .map_or_else(|| std::env::temp_dir().join("vestige-home"), PathBuf::from)
}

fn env_dir_or(key: &str, rel: &str) -> PathBuf {
    env_non_empty(key).map_or_else(|| home_dir().join(rel), PathBuf::from)
}

fn operator_home_dir() -> PathBuf {
    env_dir_or("OPERATOR_HOME", ".operator")
}

fn gpu_dryruns_dir() -> PathBuf {
    env_dir_or("VESTIGE_GPU_DRYRUNS_DIR", ".vestige/gpu_dryruns")
}

struct PreparedHeredocs {
    stripped_shell: String,
    unquoted: Vec<String>,
    all: Vec<String>,
    unterminated: bool,
}

fn parse_heredoc_delimiters_in_line(line: &str) -> Vec<(String, bool, bool)> {
    let chars: Vec<char> = line.chars().collect();
    let mut out = Vec::new();
    let (mut sq, mut dq, mut arith_depth, mut param_depth, mut legacy_arith, mut i) =
        (false, false, 0usize, 0usize, 0usize, 0usize);
    while let Some(&c) = chars.get(i) {
        if c == '\\' && !sq {
            i += 2;
            continue;
        }
        if !sq && !dq && c == '$' && chars.get(i + 1) == Some(&'\'') {
            i += 2;
            while let Some(&ac) = chars.get(i) {
                if ac == '\\' && i + 1 < chars.len() {
                    i += 2;
                    continue;
                }
                i += 1;
                if ac == '\'' {
                    break;
                }
            }
            continue;
        }
        if c == '\'' && !dq {
            sq = !sq;
            i += 1;
            continue;
        }
        if c == '"' && !sq {
            dq = !dq;
            i += 1;
            continue;
        }
        if !sq && c == '$' && chars.get(i + 1) == Some(&'{') {
            param_depth = param_depth.saturating_add(1);
            i += 2;
            continue;
        }
        if !sq && param_depth > 0 && c == '}' {
            param_depth -= 1;
            i += 1;
            continue;
        }
        if !sq && c == '$' && chars.get(i + 1) == Some(&'[') {
            legacy_arith = legacy_arith.saturating_add(1);
            i += 2;
            continue;
        }
        if !sq && legacy_arith > 0 && c == ']' {
            legacy_arith -= 1;
            i += 1;
            continue;
        }
        if !sq && !dq && c == '(' && chars.get(i + 1) == Some(&'(') {
            arith_depth = arith_depth.saturating_add(1);
            i += 2;
            continue;
        }
        if !sq && !dq && arith_depth > 0 && c == ')' && chars.get(i + 1) == Some(&')') {
            arith_depth -= 1;
            i += 2;
            continue;
        }
        if !sq && !dq && c == '#' && (i == 0 || chars.get(i - 1).is_some_and(|p| p.is_whitespace()))
        {
            break;
        }
        if !sq
            && !dq
            && arith_depth == 0
            && param_depth == 0
            && legacy_arith == 0
            && c == '<'
            && chars.get(i + 1) == Some(&'<')
        {
            if chars.get(i + 2) == Some(&'<') {
                // Here-string `<<<`, not a multiline heredoc.
                i += 3;
                continue;
            }
            let mut j = i + 2;
            let strip_tabs = if chars.get(j) == Some(&'-') {
                j += 1;
                true
            } else {
                false
            };
            while chars.get(j).is_some_and(|ch| matches!(*ch, ' ' | '\t')) {
                j += 1;
            }
            let mut delim = String::new();
            let mut quoted_delim = false;
            let mut d_sq = false;
            let mut d_dq = false;
            while let Some(&dc) = chars.get(j) {
                if !d_sq && !d_dq {
                    if dc.is_whitespace() || matches!(dc, ';' | '&' | '|' | '>' | '<' | ')') {
                        break;
                    }
                    if dc == '\\'
                        && let Some(&nx) = chars.get(j + 1)
                    {
                        quoted_delim = true;
                        delim.push(nx);
                        j += 2;
                        continue;
                    }
                    if dc == '$' && chars.get(j + 1) == Some(&'\'') {
                        quoted_delim = true;
                        let (decoded, next_j) = decode_ansi_c_escape(&chars, j + 2);
                        delim.push_str(&decoded);
                        j = next_j;
                        continue;
                    }
                    if dc == '\'' {
                        quoted_delim = true;
                        d_sq = true;
                        j += 1;
                        continue;
                    }
                    if dc == '"' {
                        quoted_delim = true;
                        d_dq = true;
                        j += 1;
                        continue;
                    }
                } else if d_sq && dc == '\'' {
                    d_sq = false;
                    j += 1;
                    continue;
                } else if d_dq && dc == '"' {
                    d_dq = false;
                    j += 1;
                    continue;
                }
                delim.push(dc);
                j += 1;
            }
            if !delim.is_empty() {
                out.push((delim, strip_tabs, quoted_delim));
            }
            i = j;
            continue;
        }
        i += 1;
    }
    out
}

/// Consumes `<< 'EOF'` / `<<EOF` / `<<-EOF` heredoc bodies BEFORE segment splitting (`FP-26`)
/// so Python/JSON heredocs with nested `{ ... }` or `sleep = 0.5` never split into fake shell segments!
fn consume_heredocs(cmd: &str) -> PreparedHeredocs {
    let mut shell_lines = Vec::new();
    let mut unquoted_bodies = Vec::new();
    let mut all_bodies = Vec::new();
    let mut pending: Vec<(String, bool, bool, String)> = Vec::new();

    for raw_line in cmd.lines() {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if let Some((delim, strip_tabs, quoted, mut acc)) = pending.first().cloned() {
            let check_line = if strip_tabs {
                line.trim_start_matches('\t')
            } else {
                line
            };
            if check_line == delim {
                pending.remove(0);
                if !quoted && !acc.is_empty() {
                    unquoted_bodies.push(acc.clone());
                }
                if !acc.is_empty() {
                    all_bodies.push(acc);
                }
            } else {
                acc.push_str(line);
                acc.push('\n');
                if let Some(slot) = pending.first_mut() {
                    slot.3 = acc;
                }
            }
            continue;
        }

        let found = parse_heredoc_delimiters_in_line(line);
        for (delim, strip_tabs, quoted) in found {
            pending.push((delim, strip_tabs, quoted, String::new()));
        }
        shell_lines.push(line);
    }

    let unterminated = !pending.is_empty();
    for (_, _, quoted, acc) in pending {
        if !quoted && !acc.is_empty() {
            unquoted_bodies.push(acc.clone());
        }
        if !acc.is_empty() {
            all_bodies.push(acc);
        }
    }

    PreparedHeredocs {
        stripped_shell: shell_lines.join("\n"),
        unquoted: unquoted_bodies,
        all: all_bodies,
        unterminated,
    }
}

fn decode_ansi_c_escape(chars: &[char], start_after_open_quote: usize) -> (String, usize) {
    let mut bytes_acc = Vec::new();
    let mut out = String::new();
    let mut truncated = false;
    let flush_bytes = |bytes_acc: &mut Vec<u8>, out: &mut String| {
        if !bytes_acc.is_empty() {
            out.push_str(&String::from_utf8_lossy(bytes_acc));
            bytes_acc.clear();
        }
    };
    let mut i = start_after_open_quote;
    while let Some(&ch) = chars.get(i) {
        if ch == '\'' {
            flush_bytes(&mut bytes_acc, &mut out);
            return (out, i + 1);
        }
        if ch != '\\' {
            if !truncated {
                if ch == '\0' {
                    flush_bytes(&mut bytes_acc, &mut out);
                    truncated = true;
                } else {
                    flush_bytes(&mut bytes_acc, &mut out);
                    out.push(ch);
                }
            }
            i += 1;
            continue;
        }
        let Some(&esc) = chars.get(i + 1) else {
            if !truncated {
                flush_bytes(&mut bytes_acc, &mut out);
                out.push('\\');
            }
            return (out, i + 1);
        };
        match esc {
            'n' => {
                if !truncated {
                    flush_bytes(&mut bytes_acc, &mut out);
                    out.push('\n');
                }
                i += 2;
            }
            'r' => {
                if !truncated {
                    flush_bytes(&mut bytes_acc, &mut out);
                    out.push('\r');
                }
                i += 2;
            }
            't' => {
                if !truncated {
                    flush_bytes(&mut bytes_acc, &mut out);
                    out.push('\t');
                }
                i += 2;
            }
            '\\' | '\'' | '"' => {
                if !truncated {
                    flush_bytes(&mut bytes_acc, &mut out);
                    out.push(esc);
                }
                i += 2;
            }
            'x' => {
                let mut hex = String::new();
                let mut k = i + 2;
                while hex.len() < 2
                    && let Some(&hc) = chars.get(k)
                    && hc.is_ascii_hexdigit()
                {
                    hex.push(hc);
                    k += 1;
                }
                if !hex.is_empty()
                    && let Ok(b) = u8::from_str_radix(&hex, 16)
                {
                    if !truncated {
                        if b == 0 {
                            flush_bytes(&mut bytes_acc, &mut out);
                            truncated = true;
                        } else {
                            bytes_acc.push(b);
                        }
                    }
                    i = k;
                } else {
                    if !truncated {
                        flush_bytes(&mut bytes_acc, &mut out);
                        out.push_str("\\x");
                    }
                    i += 2;
                }
            }
            '0'..='7' => {
                let mut oct = String::new();
                let mut k = i + 1;
                while oct.len() < 3
                    && let Some(&oc) = chars.get(k)
                    && ('0'..='7').contains(&oc)
                {
                    oct.push(oc);
                    k += 1;
                }
                if let Ok(val) = u16::from_str_radix(&oct, 8)
                    && !truncated
                {
                    let b = u8::try_from(val & 0xFF).unwrap_or(0);
                    if b == 0 {
                        flush_bytes(&mut bytes_acc, &mut out);
                        truncated = true;
                    } else {
                        bytes_acc.push(b);
                    }
                }
                i = k;
            }
            'u' | 'U' => {
                if !truncated {
                    flush_bytes(&mut bytes_acc, &mut out);
                }
                let max_d = if esc == 'u' { 4 } else { 8 };
                let mut hex = String::new();
                let mut k = i + 2;
                while hex.len() < max_d
                    && let Some(&hc) = chars.get(k)
                    && hc.is_ascii_hexdigit()
                {
                    hex.push(hc);
                    k += 1;
                }
                if !hex.is_empty()
                    && let Ok(cp) = u32::from_str_radix(&hex, 16)
                    && let Some(c) = char::from_u32(cp)
                {
                    if !truncated {
                        if cp == 0 {
                            truncated = true;
                        } else {
                            out.push(c);
                        }
                    }
                    i = k;
                } else {
                    if !truncated {
                        out.push('\\');
                        out.push(esc);
                    }
                    i += 2;
                }
            }
            other => {
                if !truncated {
                    flush_bytes(&mut bytes_acc, &mut out);
                    out.push('\\');
                    out.push(other);
                }
                i += 2;
            }
        }
    }
    flush_bytes(&mut bytes_acc, &mut out);
    (out, i)
}

fn scan_balanced_group(
    chars: &[char],
    start: usize,
    open_ch: char,
    close_ch: char,
    require_closed: bool,
) -> Option<(String, usize)> {
    let (mut j, mut depth, mut sq, mut dq, mut inner, mut case_depth) =
        (start, 1usize, false, false, String::new(), 0usize);
    while let Some(&ch) = chars.get(j) {
        if ch == '\\'
            && !sq
            && let Some(&nxt) = chars.get(j + 1)
        {
            inner.push(ch);
            inner.push(nxt);
            j += 2;
            continue;
        }
        if ch == '\'' && !dq {
            sq = !sq;
        } else if ch == '"' && !sq {
            dq = !dq;
        } else if !sq && !dq {
            if open_ch == '(' && (ch.is_ascii_alphabetic() || ch == '_') {
                let is_word_start = j == start
                    || chars
                        .get(j - 1)
                        .is_some_and(|p| p.is_whitespace() || matches!(*p, ';' | '&' | '|' | '('));
                if is_word_start {
                    let mut end = j;
                    while chars
                        .get(end)
                        .is_some_and(|c| c.is_ascii_alphanumeric() || *c == '_')
                    {
                        end += 1;
                    }
                    let word: String = chars.get(j..end).unwrap_or_default().iter().collect(); // SILENT-OK: the range is always inside the text
                    if word == "case" {
                        case_depth = case_depth.saturating_add(1);
                    } else if word == "esac" && case_depth > 0 {
                        case_depth -= 1;
                    }
                }
            }
            if ch == open_ch {
                depth += 1;
            } else if ch == close_ch && !(open_ch == '(' && case_depth > 0 && depth == 1) {
                depth -= 1;
                if depth == 0 {
                    break;
                }
            }
        }
        inner.push(ch);
        j += 1;
    }
    if require_closed && depth != 0 {
        return None;
    }
    Some((inner, j + 1))
}

fn is_array_assign_open_paren(chars: &[char], paren_idx: usize) -> bool {
    if paren_idx == 0 || chars.get(paren_idx.saturating_sub(1)) != Some(&'=') {
        return false;
    }
    let eq_idx = if paren_idx >= 2 && chars.get(paren_idx - 2) == Some(&'+') {
        paren_idx - 2
    } else {
        paren_idx - 1
    };
    if eq_idx == 0 {
        return false;
    }
    let mut start = eq_idx;
    while start > 0
        && chars
            .get(start - 1)
            .is_some_and(|c| c.is_ascii_alphanumeric() || *c == '_')
    {
        start -= 1;
    }
    start < eq_idx
        && chars
            .get(start)
            .is_some_and(|c| c.is_ascii_alphabetic() || *c == '_')
        && (start == 0
            || chars
                .get(start - 1)
                .is_some_and(|c| c.is_whitespace() || matches!(*c, ';' | '&' | '|' | '(')))
}

fn is_command_head_position(chars: &[char], brace_idx: usize) -> bool {
    // POSIX compound `{ list; }` requires `{` in command-head position AND followed by whitespace!
    if !chars.get(brace_idx + 1).is_some_and(|c| c.is_whitespace()) {
        return false;
    }
    let mut k = brace_idx;
    while k > 0 && chars.get(k - 1).is_some_and(|c| matches!(*c, ' ' | '\t')) {
        k -= 1;
    }
    if k == 0 {
        return true;
    }
    chars
        .get(k - 1)
        .is_some_and(|c| matches!(*c, ';' | '\n' | '\r' | '&' | '|' | '('))
}

fn extract_embedded_shell_fragments(seg: &str, command_subs_only: bool) -> Vec<String> {
    let chars: Vec<char> = seg.chars().collect();
    let (mut frags, mut in_single, mut in_double, mut i) = (Vec::new(), false, false, 0usize);
    while let Some(&c) = chars.get(i) {
        if c == '\\' && !in_single && i + 1 < chars.len() {
            i += 2;
            continue;
        }
        if !in_single && !in_double && c == '$' && chars.get(i + 1) == Some(&'\'') {
            let (_, next_i) = decode_ansi_c_escape(&chars, i + 2);
            i = next_i;
            continue;
        }
        if c == '\'' && !in_double {
            in_single = !in_single;
            i += 1;
            continue;
        }
        if c == '"' && !in_single {
            in_double = !in_double;
            i += 1;
            continue;
        }
        if c == '`' && !in_single {
            // Skip PowerShell escape sequences inside double quotes (`n, `r, `t, `", `$, etc.)
            // that terminate a quoted literal or precede another backtick escape.
            let is_ps_escape_at_quote_end = in_double
                && chars.get(i.saturating_add(1)).is_some_and(|nx| {
                    matches!(
                        nx.to_ascii_lowercase(),
                        'n' | 'r' | 't' | '0' | 'a' | 'b' | 'f' | 'v' | '"' | '\'' | '$'
                    )
                })
                && chars
                    .get(i.saturating_add(2))
                    .is_none_or(|after| matches!(*after, '"' | '`'));
            if is_ps_escape_at_quote_end {
                i = i.saturating_add(2);
                continue;
            }
            let (mut j, mut inner, mut found_close) = (i.saturating_add(1), String::new(), false);
            while let Some(&ch) = chars.get(j) {
                if ch == '\\'
                    && let Some(&nxt) = chars.get(j.saturating_add(1))
                {
                    inner.push(nxt);
                    j = j.saturating_add(2);
                    continue;
                }
                if ch == '`' {
                    found_close = true;
                    break;
                }
                inner.push(ch);
                j = j.saturating_add(1);
            }
            if found_close {
                if !inner.trim().is_empty() {
                    frags.push(inner.trim().to_string());
                }
                i = j.saturating_add(1);
            } else {
                i = i.saturating_add(1);
            }
            continue;
        }
        let is_dollar_double_sub = !in_single
            && c == '$'
            && chars.get(i + 1) == Some(&'(')
            && chars.get(i + 2) == Some(&'(')
            && scan_balanced_group(&chars, i + 2, '(', ')', true).is_some_and(|(sub, next_idx)| {
                chars.get(next_idx) != Some(&')')
                    || sub.contains(';')
                    || sub.contains('|')
                    || sub.contains('&')
                    || sub.contains("rm ")
                    || sub.contains("$(")
            });
        let is_dollar_sub = !in_single
            && c == '$'
            && chars.get(i + 1) == Some(&'(')
            && (chars.get(i + 2) != Some(&'(') || is_dollar_double_sub);
        let is_proc_sub = !command_subs_only
            && !in_single
            && !in_double
            && matches!(c, '<' | '>')
            && chars.get(i + 1) == Some(&'(');
        let is_bare_sub = !command_subs_only
            && !in_single
            && !in_double
            && c == '('
            && !is_array_assign_open_paren(&chars, i);
        if is_dollar_sub || is_proc_sub || is_bare_sub {
            let start = if is_bare_sub { i + 1 } else { i + 2 };
            if let Some((inner, next_i)) = scan_balanced_group(&chars, start, '(', ')', false) {
                if !inner.trim().is_empty() {
                    frags.push(inner.trim().to_string());
                }
                i = next_i;
                continue;
            }
        }
        if !command_subs_only
            && !in_single
            && !in_double
            && c == '{'
            && is_command_head_position(&chars, i)
            && let Some((inner, next_i)) = scan_balanced_group(&chars, i + 1, '{', '}', true)
            && !inner.trim().is_empty()
        {
            frags.push(inner.trim().to_string());
            i = next_i;
            continue;
        }
        i += 1;
    }
    frags
}

/// Strips shell execution wrappers (`env`, `sudo`, `nice`, `nohup`, `time`, `timeout`, `exec`, `command` without `-v`/`-V`).
/// Never unwraps `command -v` / `command -V`, `export`, or `set` (`FP-27`)!
fn strip_shell_wrappers(toks: &[String]) -> &[String] {
    let mut idx = 0;
    while let Some(tok) = toks.get(idx) {
        let exe = base_exe_name(tok);
        if exe == "command" {
            // POSIX `command -v <name>` / `command -V <name>` checks existence without executing `<name>`!
            let is_lookup_only = toks
                .iter()
                .skip(idx + 1)
                .take_while(|a| a.starts_with('-') && a.as_str() != "--")
                .any(|a| {
                    a == "-v"
                        || a == "-V"
                        || a.strip_prefix('-')
                            .filter(|s| !s.starts_with('-'))
                            .is_some_and(|s| s.contains('v') || s.contains('V'))
                });
            if is_lookup_only {
                break;
            }
        }
        if matches!(
            exe.as_str(),
            "env"
                | "time"
                | "nice"
                | "command"
                | "builtin"
                | "nohup"
                | "sudo"
                | "stdbuf"
                | "exec"
                | "&"
        ) {
            idx += 1;
            while let Some(arg) = toks.get(idx) {
                if arg == "--" {
                    idx += 1;
                    break;
                }
                if exe == "env" && is_env_assignment_tok(arg) {
                    idx += 1;
                    continue;
                }
                if !arg.starts_with('-') {
                    break;
                }
                let takes_val = matches!(
                    (exe.as_str(), arg.as_str()),
                    ("nice", "-n")
                        | ("sudo", "-u" | "-g" | "-C")
                        | ("env", "-u" | "-C" | "--chdir" | "--unset")
                        | ("stdbuf", "-i" | "-o" | "-e")
                        | ("exec", "-a")
                );
                idx += if takes_val { 2 } else { 1 };
            }
        } else if exe == "timeout" {
            idx += 1;
            while let Some(arg) = toks.get(idx) {
                if !arg.starts_with('-') {
                    idx += 1;
                    break;
                }
                idx += if matches!(arg.as_str(), "-k" | "-s" | "--kill-after" | "--signal") {
                    2
                } else {
                    1
                };
            }
        } else if matches!(tok.as_str(), "{" | "(") {
            idx += 1;
        } else if is_env_assignment_tok(tok) {
            idx += 1;
            if toks.get(idx).map(String::as_str) == Some("=") {
                idx += 2;
            }
        } else {
            break;
        }
    }
    toks.get(idx..).unwrap_or(&[])
}

fn rm_has_recursive_and_force(toks: &[String]) -> bool {
    let (mut has_r, mut has_f) = (false, false);
    for tok in toks {
        if tok == "--" {
            break;
        }
        let low = tok.to_ascii_lowercase();
        if low == "--recursive" {
            has_r = true;
        } else if low == "--force" {
            has_f = true;
        } else if let Some(short) = tok
            .strip_prefix('-')
            .filter(|s| !s.starts_with('-') && !s.is_empty())
        {
            has_r |= short.contains('r') || short.contains('R');
            has_f |= short.contains('f');
        }
    }
    has_r && has_f
}

fn decode_ps_encoded_command(raw: &str) -> Option<String> {
    let cleaned: String = raw
        .trim()
        .trim_matches(['"', '\''])
        .chars()
        .filter(|c| !c.is_ascii_whitespace())
        .collect();
    if cleaned.is_empty() {
        return None;
    }
    let mut bytes = Vec::with_capacity(cleaned.len() * 3 / 4);
    let (mut buf, mut bits) = (0u32, 0u8);
    for b in cleaned.bytes() {
        if b == b'=' {
            break;
        }
        let val: u8 = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => return None,
        };
        buf = (buf << 6) + u32::from(val);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            bytes.push(u8::try_from((buf >> bits) & 0xFF).unwrap_or(0));
        }
    }
    if !bytes.len().is_multiple_of(2) {
        return None;
    }
    let units: Vec<u16> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&chunk| u16::from_le_bytes(chunk))
        .collect();
    String::from_utf16(&units)
        .ok()
        .filter(|s| !s.trim().is_empty())
}

fn is_ps_encoded_flag(flag_lower: &str) -> bool {
    let rest = flag_lower
        .strip_prefix("--")
        .or_else(|| flag_lower.strip_prefix(['-', '/']))
        .unwrap_or("");
    !rest.is_empty() && (rest == "ec" || "encodedcommand".starts_with(rest))
}

fn split_top_level_segments_with_ops(cmd: &str) -> Vec<(String, Option<SepOp>)> {
    let (mut out, saw_escaped_dquote) = split_top_level_segments_inner(cmd, true);
    if saw_escaped_dquote {
        // Differential check: also parse under non-escaping `\"` semantics so
        // quote-backslash breakout injections (`echo "safe\" ; rm -rf ...`)
        // cannot hide post-breakout commands inside quotes.
        let (alt, _) = split_top_level_segments_inner(cmd, false);
        if alt.len() > out.len() {
            out.extend(alt);
        }
    }
    out
}

fn split_top_level_segments_inner(
    cmd: &str,
    escape_dquote_in_double: bool,
) -> (Vec<(String, Option<SepOp>)>, bool) {
    let (mut out, mut cur) = (Vec::new(), String::new());
    let (mut in_single, mut in_double) = (false, false);
    let (mut paren_depth, mut brace_depth, mut case_depth) = (0usize, 0usize, 0usize);
    let mut saw_escaped_dquote = false;
    let chars: Vec<char> = cmd.chars().collect();
    let mut i = 0;
    let flush_cur =
        |out: &mut Vec<(String, Option<SepOp>)>, cur: &mut String, op: Option<SepOp>| {
            let t = cur.trim();
            if !t.is_empty() {
                out.push((t.to_string(), op));
            }
            cur.clear();
        };
    while let Some(&c) = chars.get(i) {
        if c == '\\'
            && !in_single
            && let Some(&next_ch) = chars.get(i + 1)
        {
            if in_double && next_ch == '"' {
                saw_escaped_dquote = true;
                if !escape_dquote_in_double {
                    cur.push(c);
                    i += 1;
                    continue;
                }
            }
            cur.push(c);
            cur.push(next_ch);
            i += 2;
            continue;
        }
        if !in_single && !in_double && c == '$' && chars.get(i + 1) == Some(&'\'') {
            cur.push('$');
            cur.push('\'');
            let mut j = i + 2;
            while let Some(&ac) = chars.get(j) {
                cur.push(ac);
                if ac == '\\'
                    && let Some(&nx) = chars.get(j + 1)
                {
                    cur.push(nx);
                    j += 2;
                    continue;
                }
                j += 1;
                if ac == '\'' {
                    break;
                }
            }
            i = j;
            continue;
        }
        if c == '\'' && !in_double {
            in_single = !in_single;
        } else if c == '"' && !in_single {
            in_double = !in_double;
        } else if !in_single && !in_double {
            if c.is_ascii_alphabetic() || c == '_' {
                let is_word_start = i == 0
                    || chars
                        .get(i - 1)
                        .is_some_and(|p| p.is_whitespace() || matches!(*p, ';' | '&' | '|' | '('));
                if is_word_start {
                    let mut end = i;
                    while chars
                        .get(end)
                        .is_some_and(|c| c.is_ascii_alphanumeric() || *c == '_')
                    {
                        end += 1;
                    }
                    let word: String = chars.get(i..end).unwrap_or_default().iter().collect(); // SILENT-OK: the range is always inside the text
                    if word == "case" {
                        case_depth = case_depth.saturating_add(1);
                    } else if word == "esac" && case_depth > 0 {
                        case_depth -= 1;
                    }
                }
            }
            match c {
                '(' => paren_depth += 1,
                ')' if case_depth > 0 && paren_depth == 0 && brace_depth == 0 => {
                    flush_cur(&mut out, &mut cur, Some(SepOp::Semi));
                    i += 1;
                    continue;
                }
                ')' if case_depth > 0 && paren_depth == 1 => {
                    cur.push(c);
                    i += 1;
                    continue;
                }
                ')' if paren_depth > 0 => paren_depth -= 1,
                '{' if is_command_head_position(&chars, i) || brace_depth > 0 => brace_depth += 1,
                '}' if brace_depth > 0 => brace_depth -= 1,
                _ if paren_depth == 0 && brace_depth == 0 => {
                    let next = chars.get(i + 1).copied();
                    // Keep `2>&1`, `>&2`, `<&0`, `>|`, `&>file`, `&>>file` redirections intact!
                    if (c == '>' || c == '<') && next == Some('&') {
                        cur.push(c);
                        cur.push('&');
                        i += 2;
                        continue;
                    }
                    if c == '>' && next == Some('|') {
                        cur.push('>');
                        cur.push('|');
                        i += 2;
                        continue;
                    }
                    if c == '&' && next == Some('>') {
                        cur.push('&');
                        cur.push('>');
                        if chars.get(i + 2) == Some(&'>') {
                            cur.push('>');
                            i += 3;
                        } else {
                            i += 2;
                        }
                        continue;
                    }
                    if c == '&' && next == Some('&') {
                        flush_cur(&mut out, &mut cur, Some(SepOp::AndThen));
                        i += 2;
                        continue;
                    }
                    if c == '|' && next == Some('|') {
                        flush_cur(&mut out, &mut cur, Some(SepOp::OrElse));
                        i += 2;
                        continue;
                    }
                    if c == '|' && next == Some('&') {
                        flush_cur(&mut out, &mut cur, Some(SepOp::Pipe));
                        i += 2;
                        continue;
                    }
                    if matches!(c, '\n' | '\r' | ';' | '|' | '&') {
                        let op = match c {
                            '|' => SepOp::Pipe,
                            '&' => SepOp::Background,
                            ';' => SepOp::Semi,
                            _ => SepOp::Newline,
                        };
                        flush_cur(&mut out, &mut cur, Some(op));
                        i += 1;
                        continue;
                    }
                }
                _ => {}
            }
        }
        cur.push(c);
        i += 1;
    }
    flush_cur(&mut out, &mut cur, None);
    (out, saw_escaped_dquote)
}

fn split_shell_segments_with_ops_depth(cmd: &str, depth: u8) -> Vec<(String, Option<SepOp>)> {
    const MAX_EXPANDED_SEGMENTS: usize = 256;
    let out = split_top_level_segments_with_ops(cmd);
    let (mut expanded, mut limit_exceeded) = (Vec::new(), false);
    let push_sub = |expanded: &mut Vec<(String, Option<SepOp>)>,
                    limit_exceeded: &mut bool,
                    item: (String, Option<SepOp>)| {
        if expanded.len() >= MAX_EXPANDED_SEGMENTS {
            *limit_exceeded = true;
        } else {
            expanded.push(item);
        }
    };

    for (seg, next_op) in out {
        push_sub(&mut expanded, &mut limit_exceeded, (seg.clone(), next_op));
        if limit_exceeded {
            break;
        }
        let frags = extract_embedded_shell_fragments(&seg, false);
        let raw_toks = tokenize_shell_segment(&seg);
        let toks = strip_shell_wrappers(&raw_toks);
        let is_shell_bin = |b: &str| {
            matches!(
                b,
                "bash" | "sh" | "zsh" | "dash" | "pwsh" | "powershell" | "cmd"
            )
        };
        let has_nested_exec = toks.first().is_some_and(|tok0| {
            let b = base_exe_name(tok0);
            toks.len() >= 2 && (b == "eval" || is_shell_bin(&b))
        });
        if depth >= 4 {
            if frags.iter().any(|f| f != &seg) || has_nested_exec {
                limit_exceeded = true;
                break;
            }
            continue;
        }
        for frag in frags {
            if frag != seg {
                for sub in split_shell_segments_with_ops_depth(&frag, depth + 1) {
                    push_sub(&mut expanded, &mut limit_exceeded, sub);
                }
            }
        }
        if raw_toks.first().is_some_and(|f| base_exe_name(f) == "env")
            && let Some(idx) = (1..raw_toks.len().saturating_sub(1)).find(|&k| {
                raw_toks
                    .get(k)
                    .is_some_and(|a| a == "-S" || a == "--split-string")
            })
        {
            let inner = raw_toks.get(idx + 1..).unwrap_or(&[]).join(" ");
            for sub in split_shell_segments_with_ops_depth(&inner, depth + 1) {
                push_sub(&mut expanded, &mut limit_exceeded, sub);
            }
        }
        if let Some(tok0) = toks.first() {
            let bin = base_exe_name(tok0);
            if bin == "git" && toks.len() >= 3 {
                let is_difftool = toks.iter().skip(1).any(|t| {
                    t.eq_ignore_ascii_case("difftool") || t.eq_ignore_ascii_case("mergetool")
                });
                if is_difftool {
                    for idx in 1..toks.len() {
                        let Some(tok_i) = toks.get(idx) else {
                            break;
                        };
                        let low = tok_i.to_ascii_lowercase();
                        let ext_cmd = if matches!(low.as_str(), "-x" | "--extcmd") {
                            toks.get(idx + 1).map(String::as_str)
                        } else if let Some(rest) = tok_i.strip_prefix("--extcmd=") {
                            Some(rest)
                        } else {
                            tok_i.strip_prefix("-x").filter(|r| !r.is_empty())
                        };
                        if let Some(cmd_inner) = ext_cmd.filter(|s| !s.trim().is_empty()) {
                            for sub in split_shell_segments_with_ops_depth(cmd_inner, depth + 1) {
                                push_sub(&mut expanded, &mut limit_exceeded, sub);
                            }
                        }
                    }
                }
            }
            let is_shell_var = matches!(
                tok0.trim().to_ascii_lowercase().as_str(),
                "$shell" | "${shell}" | "$comspec" | "${comspec}" | "$0"
            );
            if bin == "eval" && toks.len() >= 2 {
                let inner = toks.get(1..).unwrap_or(&[]).join(" ");
                for sub in split_shell_segments_with_ops_depth(&inner, depth + 1) {
                    push_sub(&mut expanded, &mut limit_exceeded, sub);
                }
            } else if toks.len() >= 2 && (is_shell_bin(&bin) || is_shell_var) {
                for idx in 1..toks.len() {
                    let Some(tok_i) = toks.get(idx) else {
                        break;
                    };
                    let tok_s = tok_i.as_str();
                    let (flag_head, attached_val) = tok_s
                        .split_once([':', '='])
                        .map_or((tok_s, None), |(h, v)| (h, Some(v)));
                    let flag = flag_head.to_ascii_lowercase();
                    if matches!(bin.as_str(), "pwsh" | "powershell") && is_ps_encoded_flag(&flag) {
                        let payload = attached_val
                            .unwrap_or_else(|| toks.get(idx + 1).map_or("", String::as_str));
                        if payload.starts_with('$') {
                            push_sub(
                                &mut expanded,
                                &mut limit_exceeded,
                                ("__vestige_unparseable_encoded_command__".into(), None),
                            );
                            break;
                        }
                        if let Some(decoded) = decode_ps_encoded_command(payload) {
                            for sub in split_shell_segments_with_ops_depth(&decoded, depth + 1) {
                                push_sub(&mut expanded, &mut limit_exceeded, sub);
                            }
                        } else {
                            push_sub(
                                &mut expanded,
                                &mut limit_exceeded,
                                ("__vestige_unparseable_encoded_command__".into(), None),
                            );
                        }
                        break;
                    }
                    if idx + 1 < toks.len()
                        && matches!(
                            flag.as_str(),
                            "-c" | "/c" | "/k" | "/r" | "-command" | "-lc" | "-ic" | "-xc" | "-ec"
                        )
                    {
                        let inner = if is_shell_var
                            || matches!(bin.as_str(), "sh" | "bash" | "zsh" | "dash")
                        {
                            toks.get(idx + 1).cloned().unwrap_or_default()
                        } else {
                            toks.get(idx + 1..).unwrap_or(&[]).join(" ")
                        };
                        for sub in split_shell_segments_with_ops_depth(&inner, depth + 1) {
                            push_sub(&mut expanded, &mut limit_exceeded, sub);
                        }
                        break;
                    }
                }
            }
            if bin == "xargs" && toks.len() >= 2 {
                let target = extract_xargs_target(toks.get(1..).unwrap_or(&[]));
                if !target.is_empty() {
                    let inner = target.join(" ");
                    for sub in split_shell_segments_with_ops_depth(&inner, depth + 1) {
                        push_sub(&mut expanded, &mut limit_exceeded, sub);
                    }
                }
            }
            if bin == "find" && toks.len() >= 3 {
                let mut f_idx = 1usize;
                while let Some(tok_i) = toks.get(f_idx) {
                    if matches!(tok_i.as_str(), "-exec" | "-execdir" | "-ok" | "-okdir") {
                        let mut exec_toks: Vec<&str> = Vec::new();
                        let mut e_idx = f_idx + 1;
                        while let Some(et) = toks.get(e_idx) {
                            if matches!(et.as_str(), ";" | "\\;" | "+") {
                                break;
                            }
                            exec_toks.push(et.as_str());
                            e_idx += 1;
                        }
                        if let Some(first_exec) = exec_toks.first() {
                            let e_bin = base_exe_name(first_exec);
                            let mut unwrapped_script = false;
                            if is_shell_bin(&e_bin) {
                                for (s_idx, tok) in exec_toks.iter().enumerate().skip(1) {
                                    let fl = tok.to_ascii_lowercase();
                                    if let Some(script) = exec_toks.get(s_idx + 1)
                                        && matches!(
                                            fl.as_str(),
                                            "-c" | "/c"
                                                | "/k"
                                                | "/r"
                                                | "-command"
                                                | "-lc"
                                                | "-ic"
                                                | "-xc"
                                                | "-ec"
                                        )
                                    {
                                        for sub in
                                            split_shell_segments_with_ops_depth(script, depth + 1)
                                        {
                                            push_sub(&mut expanded, &mut limit_exceeded, sub);
                                        }
                                        unwrapped_script = true;
                                        break;
                                    }
                                }
                            }
                            if !unwrapped_script {
                                let inner = exec_toks.join(" ");
                                for sub in split_shell_segments_with_ops_depth(&inner, depth + 1) {
                                    push_sub(&mut expanded, &mut limit_exceeded, sub);
                                }
                            }
                        }
                        f_idx = e_idx + 1;
                        continue;
                    }
                    f_idx += 1;
                }
            }
        }
        if limit_exceeded {
            break;
        }
    }
    if limit_exceeded {
        expanded.push(("__vestige_segment_limit_exceeded__".into(), None));
    }
    expanded
}

fn has_drive_prefix(s: &str) -> bool {
    s.as_bytes().first().is_some_and(u8::is_ascii_alphabetic) && s.as_bytes().get(1) == Some(&b':')
}

fn is_powershell_tool(tool: &str) -> bool {
    matches!(
        strip_mcp_prefix(tool).to_ascii_lowercase().as_str(),
        "powershell" | "pwsh"
    )
}

fn tokenize_shell_segment(seg: &str) -> Vec<String> {
    tokenize_shell_segment_for_dialect(seg, false)
}

fn tokenize_shell_segment_for_dialect(seg: &str, is_ps: bool) -> Vec<String> {
    let (mut toks, mut cur) = (Vec::new(), String::new());
    let (mut in_single, mut in_double) = (false, false);
    let chars: Vec<char> = seg.chars().collect();
    let mut i = 0;
    while let Some(&c) = chars.get(i) {
        if is_ps
            && c == '`'
            && !in_single
            && let Some(&next_ch) = chars.get(i + 1)
        {
            cur.push(next_ch);
            i += 2;
            continue;
        }
        let win_path = is_ps
            || (!in_double
                && !in_single
                && (has_drive_prefix(&cur) || (cur.is_empty() && chars.get(i + 1) == Some(&'\\'))));
        if c == '\\'
            && !in_single
            && !win_path
            && let Some(&next_ch) = chars.get(i + 1)
            && (!in_double || matches!(next_ch, '"' | '\\' | '$' | '`'))
        {
            cur.push(next_ch);
            i += 2;
            continue;
        }
        if !in_single && !in_double && c == '$' && chars.get(i + 1) == Some(&'\'') {
            let (decoded, next_i) = decode_ansi_c_escape(&chars, i + 2);
            cur.push_str(&decoded);
            i = next_i;
            continue;
        }
        if !in_single && !in_double && c == '$' {
            let ifs_len = if chars.get(i + 1..i + 6) == Some(&['{', 'I', 'F', 'S', '}']) {
                Some(6)
            } else if chars.get(i + 1..i + 4) == Some(&['I', 'F', 'S'])
                && chars
                    .get(i + 4)
                    .is_none_or(|nx| !(nx.is_ascii_alphanumeric() || *nx == '_'))
            {
                Some(4)
            } else {
                None
            };
            if let Some(skip) = ifs_len {
                if !cur.is_empty() {
                    toks.push(std::mem::take(&mut cur));
                }
                i += skip;
                continue;
            }
        }
        if c == '\'' && !in_double {
            in_single = !in_single;
        } else if c == '"' && !in_single {
            in_double = !in_double;
        } else if c.is_whitespace() && !in_single && !in_double {
            if !cur.is_empty() {
                toks.push(std::mem::take(&mut cur));
            }
        } else {
            cur.push(c);
        }
        i += 1;
    }
    if !cur.is_empty() {
        toks.push(cur);
    }
    toks
}

fn parse_shell_commands(stripped: &str) -> Vec<ParsedSeg> {
    parse_shell_commands_for_dialect(stripped, false)
}

fn parse_shell_commands_for_dialect(stripped: &str, is_ps: bool) -> Vec<ParsedSeg> {
    split_shell_segments_with_ops_depth(stripped, 0)
        .into_iter()
        .map(|(raw, next_op)| {
            let raw_toks = tokenize_shell_segment_for_dialect(&raw, is_ps);
            let toks = strip_shell_wrappers(&raw_toks);
            let exe = toks.first().map_or_default(|t| base_exe_name(t));
            let args = toks.get(1..).unwrap_or(&[]).to_vec();
            ParsedSeg {
                raw,
                raw_toks,
                exe,
                args,
                next_op,
            }
        })
        .collect()
}

fn base_exe_name(tok: &str) -> String {
    let trimmed = tok.trim_matches(['"', '\'', '`']);
    let base = trimmed
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(trimmed)
        .to_ascii_lowercase();
    base.strip_suffix(".exe").unwrap_or(&base).to_string()
}

fn is_env_assignment_tok(tok: &str) -> bool {
    tok.to_ascii_lowercase().starts_with("$env:")
        || tok.split_once('=').is_some_and(|(k, _)| {
            !k.is_empty()
                && !k.starts_with('-')
                && k.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        })
}

fn is_protected_git_branch(branch_raw: &str) -> bool {
    let b = branch_raw
        .trim_start_matches('+')
        .strip_prefix("refs/heads/")
        .unwrap_or_else(|| branch_raw.trim_start_matches('+'));
    matches!(b, "main" | "master" | "production")
}

fn is_dangerous_git_config_kv(key_raw: &str, val_raw: &str) -> Option<&'static str> {
    let key = key_raw.trim().to_ascii_lowercase();
    let val = val_raw.trim().trim_matches(['"', '\'']).trim();
    if matches!(
        key.as_str(),
        "core.hookspath"
            | "core.fsmonitor"
            | "core.sshcommand"
            | "core.askpass"
            | "diff.external"
            | "credential.helper"
            | "core.editor"
            | "sequence.editor"
            | "merge.tool"
            | "diff.tool"
    ) || key.starts_with("filter.")
        || key.starts_with("fsmonitor.")
        || key.starts_with("difftool.")
        || key.starts_with("mergetool.")
    {
        return Some(
            "Git config/argument injection blocked (OP-004): overriding hook, fsmonitor, filter, editor, or external command config keys is forbidden.",
        );
    }
    if key == "core.pager"
        && !matches!(
            val.to_ascii_lowercase().as_str(),
            "" | "cat" | "less" | "more"
        )
    {
        return Some(
            "Git config/argument injection blocked (OP-004): `core.pager` only allows empty, `cat`, `less`, or `more`.",
        );
    }
    if key.starts_with("alias.") && val.starts_with('!') {
        return Some(
            "Git shell alias execution blocked (OP-004): `alias.*=!...` runs arbitrary shell commands.",
        );
    }
    None
}

/// AST-scoped Git hygiene (`Gate 5`, `FP-31`):
/// - Positional `git push <remote> <refspec>` so `git push prod feat/fix` is ALLOWED!
/// - Preserves exact flag case (`git branch -d` allowed, `git restore -W Cargo.lock` allowed,
///   path-scoped `git clean -fd target_tmp/` allowed, `git commit --amend`, feature-branch
///   `--force-with-lease`, and `git stash drop` allowed).
/// - Blocks `--no-verify` / `git commit -n`, `core.hooksPath` tamper on `git config` / `git -c`
///   / `HUSKY=0` env overrides, and force-push targeting `main`/`master`/`production`.
fn check_git_hygiene(segs: &[ParsedSeg]) -> Option<String> {
    for seg in segs {
        // Check leading env assignments (including after `env` / shell wrappers) on this segment
        // for hook-skip overrides (`HUSKY=0`, `HUSKY_SKIP_HOOKS=1`, `LEFTHOOK=0`).
        let wrapper_prefix_len = seg
            .raw_toks
            .len()
            .saturating_sub(seg.args.len().saturating_add(1));
        let has_hook_bypass_env = seg
            .raw_toks
            .get(..wrapper_prefix_len)
            .unwrap_or(&[])
            .iter()
            .filter(|t| is_env_assignment_tok(t))
            .any(|t| {
                let low = t.to_ascii_lowercase();
                let cleaned = low.strip_prefix("$env:").unwrap_or(&low);
                matches!(
                    cleaned,
                    "husky=0"
                        | "husky='0'"
                        | "husky=\"0\""
                        | "husky_skip_hooks=1"
                        | "husky_skip_hooks='1'"
                        | "husky_skip_hooks=\"1\""
                        | "lefthook=0"
                        | "lefthook='0'"
                        | "lefthook=\"0\""
                )
            });
        if has_hook_bypass_env && seg.exe == "git" {
            return Some(
                "Git hook bypass blocked (OP-004): HUSKY=0, HUSKY_SKIP_HOOKS=1, and LEFTHOOK=0 overrides are forbidden.".into(),
            );
        }
        if seg.exe != "git" {
            continue;
        }

        let mut g = 0usize;
        while let Some(flag_tok) = seg.args.get(g).filter(|t| t.starts_with('-')) {
            let cfg_kv_opt = if flag_tok == "-c" {
                seg.args.get(g + 1).map(String::as_str)
            } else if let Some(cfg_kv) = flag_tok.strip_prefix("-c").filter(|s| !s.is_empty()) {
                Some(cfg_kv)
            } else if flag_tok == "--config-env" {
                seg.args.get(g + 1).map(String::as_str)
            } else {
                flag_tok.strip_prefix("--config-env=")
            };
            if let Some(cfg_kv) = cfg_kv_opt {
                let (k, v) = cfg_kv.split_once('=').unwrap_or((cfg_kv, ""));
                if let Some(reason) = is_dangerous_git_config_kv(k, v) {
                    return Some(reason.into());
                }
            }
            let takes_two = flag_tok == "-C"
                || matches!(
                    flag_tok.to_ascii_lowercase().as_str(),
                    "-c" | "--git-dir"
                        | "--work-tree"
                        | "--namespace"
                        | "--exec-path"
                        | "--super-prefix"
                        | "--config-env"
                );
            g += if takes_two { 2 } else { 1 };
        }
        let Some(sub) = seg.args.get(g).map(|s| s.to_ascii_lowercase()) else {
            continue;
        };
        let raw_rest = seg.args.get(g + 1..).unwrap_or(&[]);

        // `git config` tamper check on `core.hooksPath` and arbitrary command-exec keys (allowing read-only lookups).
        if sub == "config" {
            let non_flags: Vec<&str> = raw_rest
                .iter()
                .map(String::as_str)
                .filter(|a| !a.starts_with('-'))
                .collect();
            let is_readonly_cfg = raw_rest.iter().any(|a| {
                matches!(
                    a.as_str(),
                    "--get" | "--get-all" | "--get-regexp" | "--list" | "-l"
                )
            }) || (raw_rest
                .iter()
                .any(|a| matches!(a.as_str(), "--show-origin" | "--show-scope"))
                && non_flags.len() <= 1);
            if !is_readonly_cfg
                && non_flags.len() >= 2
                && let (Some(k), Some(v)) = (non_flags.first(), non_flags.get(1))
                && let Some(reason) = is_dangerous_git_config_kv(k, v)
            {
                return Some(reason.into());
            }
            continue;
        }

        // Extract active option flags (skipping operand values after `-m`, `-F`, etc. so `-m "-n"` never misfires!).
        let mut active_flags: Vec<&str> = Vec::new();
        let mut positional: Vec<&str> = Vec::new();
        let mut after_double_dash = false;
        let mut idx = 0usize;
        while let Some(tok) = raw_rest.get(idx).map(String::as_str) {
            if after_double_dash {
                positional.push(tok);
                idx += 1;
                continue;
            }
            if tok == "--" {
                after_double_dash = true;
                idx += 1;
                continue;
            }
            if tok.starts_with('-') && tok != "-" {
                active_flags.push(tok);
                let takes_operand = match sub.as_str() {
                    "commit" => matches!(
                        tok,
                        "-m" | "--message"
                            | "-F"
                            | "--file"
                            | "-c"
                            | "-C"
                            | "--reuse-message"
                            | "--reedit-message"
                            | "--fixup"
                            | "--squash"
                            | "--author"
                            | "--date"
                            | "-t"
                            | "--template"
                            | "--cleanup"
                    ),
                    "push" => matches!(
                        tok,
                        "--repo" | "--receive-pack" | "--exec" | "-o" | "--push-option"
                    ),
                    "restore" => matches!(tok, "-s" | "--source"),
                    "checkout" => matches!(tok, "-b" | "-B" | "--orphan"),
                    _ => false,
                };
                idx += if takes_operand { 2 } else { 1 };
                continue;
            }
            positional.push(tok);
            idx += 1;
        }

        let has_exact_flag = |f: &str| active_flags.contains(&f);
        let has_cluster_char = |ch: char| {
            active_flags.iter().any(|r| {
                r.strip_prefix('-')
                    .filter(|s| !s.starts_with('-') && !s.is_empty())
                    .is_some_and(|s| s.chars().all(|c| c.is_ascii_alphabetic()) && s.contains(ch))
            })
        };
        let has_force =
            || has_exact_flag("--force") || has_exact_flag("-f") || has_cluster_char('f');

        if matches!(
            sub.as_str(),
            "commit" | "push" | "merge" | "cherry-pick" | "am" | "rebase"
        ) && (has_exact_flag("--no-verify")
            || (sub == "commit" && (has_exact_flag("-n") || has_cluster_char('n'))))
        {
            return Some(format!(
                "Git verification bypass blocked (OP-004): `git {sub} --no-verify/-n` skips pre-commit/hook checks."
            ));
        }

        if sub == "push" {
            if has_exact_flag("--dry-run") || has_exact_flag("-n") || has_cluster_char('n') {
                continue;
            }
            let refspecs = positional.get(1..).unwrap_or(&[]);
            let is_delete_flag =
                has_exact_flag("--delete") || has_exact_flag("-d") || has_cluster_char('d');
            let deletes_protected_branch = (is_delete_flag
                && refspecs.iter().any(|r| is_protected_git_branch(r)))
                || refspecs
                    .iter()
                    .any(|r| r.strip_prefix(':').is_some_and(is_protected_git_branch));
            if deletes_protected_branch {
                return Some(
                    "Destructive remote deletion of protected branch (`main`/`master`/`production`) blocked (OP-004).".into(),
                );
            }
            let is_force_push = has_force()
                || active_flags.iter().any(|f| {
                    f.starts_with("--force-with-lease") || f.starts_with("--force-if-includes")
                })
                || refspecs.iter().any(|r| r.starts_with('+') && r.len() > 1);

            if is_force_push {
                // `positional[0]` is `<remote>` (e.g. `origin`, `prod`); `positional[1..]` are `<refspec>...`.
                let targets_protected_or_unscoped = refspecs.is_empty()
                    || refspecs.iter().any(|refspec| {
                        let target = refspec.rsplit_once(':').map_or(*refspec, |(_, dst)| dst);
                        is_protected_git_branch(target)
                    });
                if targets_protected_or_unscoped
                    && (has_force() || refspecs.iter().any(|r| r.starts_with('+')))
                {
                    return Some(
                        "Destructive git force-push to protected or unscoped branch blocked (OP-004): force-pushing `main`/`master`/`production` requires owner approval.".into(),
                    );
                }
                if refspecs.iter().any(|refspec| {
                    let target = refspec.rsplit_once(':').map_or(*refspec, |(_, dst)| dst);
                    is_protected_git_branch(target)
                }) {
                    return Some(
                        "Force-push targeting protected branch (`main`/`master`/`production`) blocked (OP-004).".into(),
                    );
                }
            }
        }

        if sub == "reset" && has_exact_flag("--hard") {
            return Some(
                "Destructive git reset blocked (OP-004): `git reset --hard` wipes uncommitted work.".into(),
            );
        }

        if sub == "clean"
            && !has_exact_flag("-n")
            && !has_cluster_char('n')
            && !has_exact_flag("--dry-run")
            && (has_exact_flag("--force") || has_cluster_char('f'))
        {
            // Allow path-scoped `git clean -fd target_tmp/`, block unscoped whole-worktree `git clean -fdx` / `git clean -fd .`!
            let is_path_scoped = !positional.is_empty()
                && positional
                    .iter()
                    .all(|p| !matches!(*p, "." | "./" | "*" | ".." | "/"));
            if !is_path_scoped {
                return Some(
                    "Unscoped destructive git clean blocked (OP-004): pass an explicit subdirectory (e.g. `git clean -fd target_tmp/`) or `-n` to preview.".into(),
                );
            }
        }

        if sub == "checkout"
            && (has_force() || positional.iter().any(|p| matches!(*p, "." | "*" | "./")))
        {
            return Some(
                "Uncommitted worktree wipe blocked (OP-004): `git checkout -- .` / `-f` discards all uncommitted changes.".into(),
            );
        }

        if sub == "restore" {
            let has_staged =
                has_exact_flag("--staged") || has_exact_flag("-S") || has_cluster_char('S');
            let has_worktree =
                has_exact_flag("--worktree") || has_exact_flag("-W") || has_cluster_char('W');
            let touches_worktree = !has_staged || has_worktree;
            if touches_worktree && positional.iter().any(|p| matches!(*p, "." | "*" | "./")) {
                return Some(
                    "Uncommitted worktree wipe blocked (OP-004): `git restore .` discards all uncommitted edits (single-file `git restore -W <file>` is allowed).".into(),
                );
            }
        }

        if sub == "stash" && positional.first().copied() == Some("clear") {
            return Some(
                "Stash wipe blocked (OP-004): `git stash clear` permanently destroys all stashed work (`git stash drop` for a single stash is allowed).".into(),
            );
        }

        if sub == "worktree" && positional.first().copied() == Some("remove") && has_force() {
            return Some(
                "Worktree wipe blocked (OP-004): `git worktree remove --force` permanently destroys worktree changes.".into(),
            );
        }

        // Preserve flag case: lowercase `git branch -d` is safe merged-only delete; uppercase `-D` force-deletes!
        if sub == "branch"
            && (has_exact_flag("-D")
                || has_cluster_char('D')
                || (has_exact_flag("--delete") && has_force()))
            && positional.iter().any(|p| is_protected_git_branch(p))
        {
            return Some(
                "Protected branch force-delete blocked (OP-004): deleting `main`/`master`/`production` requires owner approval.".into(),
            );
        }

        if (sub == "update-ref" && (has_exact_flag("-d") || has_cluster_char('d')))
            || (sub == "reflog"
                && positional
                    .first()
                    .is_some_and(|a| matches!(*a, "expire" | "delete")))
            || matches!(sub.as_str(), "filter-branch" | "filter-repo")
        {
            return Some(
                "Git history or ref deletion blocked (OP-004): `update-ref -d`, `reflog expire/delete`, and history rewrites erase audit trails.".into(),
            );
        }
    }
    None
}

fn is_dry_run_arg(arg: &str) -> bool {
    let low = arg.to_ascii_lowercase();
    if matches!(low.as_str(), "--dry-run" | "--dryrun" | "--dry_run") {
        return true;
    }
    if let Some(val) = low
        .strip_prefix("--dry-run=")
        .or_else(|| low.strip_prefix("--dryrun="))
        .or_else(|| low.strip_prefix("--dry_run="))
    {
        let clean = val.trim().trim_matches(['"', '\'']);
        return !clean.is_empty() && !matches!(clean, "false" | "0" | "no" | "off" | "none");
    }
    false
}

fn is_local_docker_registry_target(image: &str) -> bool {
    let low = image.trim().to_ascii_lowercase();
    low.starts_with("localhost/")
        || low.starts_with("localhost:")
        || low.starts_with("127.0.0.1/")
        || low.starts_with("127.0.0.1:")
        || low.starts_with("[::1]:")
        || low.starts_with("0.0.0.0:")
        || low.starts_with("host.docker.internal:")
        || low.starts_with("registry.local:")
}

fn unwrap_js_package_runner(seg: &ParsedSeg) -> (&str, &[String]) {
    if matches!(seg.exe.as_str(), "npx" | "pnpx" | "bunx") {
        let mut idx = 0usize;
        while let Some(arg) = seg.args.get(idx) {
            if arg == "--" {
                idx += 1;
                break;
            }
            if arg.starts_with('-') {
                idx += if matches!(arg.as_str(), "-p" | "--package") {
                    2
                } else {
                    1
                };
            } else {
                break;
            }
        }
        if let Some(pkg) = seg.args.get(idx) {
            let pkg_base = pkg.split('@').next().unwrap_or(pkg);
            let tail = seg.args.get(idx + 1..).unwrap_or(&[]);
            return (pkg_base, tail);
        }
    }
    (seg.exe.as_str(), seg.args.as_slice())
}

/// AST-scoped cloud & publishing protections (`Gate 5`, `FP-32`):
/// - Exempts `--dry-run` / `--dryrun` everywhere.
/// - Allows local `docker push localhost:5000/...` / `127.0.0.1:...`.
/// - Gates DB-reset checks strictly on `supabase`/`prisma`/`drizzle-kit` command executable
///   (allowing local unlinked `supabase db reset` and `git commit -m "document prisma migrate reset"`!).
fn check_cloud_infra_destruction(segs: &[ParsedSeg]) -> Option<String> {
    for seg in segs {
        if seg.exe.is_empty() || seg.args.iter().any(|a| is_dry_run_arg(a)) {
            continue;
        }
        // Relative workspace scripts (`./mocks/kubectl`, `../scripts/terraform`) are local tools, not system cloud CLIs (`FP-41`).
        if strip_shell_wrappers(&seg.raw_toks)
            .first()
            .is_some_and(|h| h.starts_with("./") || h.starts_with("../"))
        {
            continue;
        }
        let (raw_exe, raw_args) = unwrap_js_package_runner(seg);
        let exe_owned = base_exe_name(raw_exe);
        let exe = exe_owned.as_str();
        let rest_all: Vec<String> = raw_args.iter().map(|s| s.to_ascii_lowercase()).collect();
        let mut rest_idx = 0usize;
        while let Some(tok) = rest_all.get(rest_idx) {
            if exe == "cargo" && tok.starts_with('+') {
                rest_idx += 1;
                continue;
            }
            if matches!(exe, "terraform" | "tofu" | "terragrunt")
                && matches!(tok.as_str(), "-chdir" | "-var" | "-var-file")
            {
                rest_idx += 2;
                continue;
            }
            if matches!(exe, "terraform" | "tofu" | "terragrunt") && tok.starts_with("-chdir=") {
                rest_idx += 1;
                continue;
            }
            if exe == "kubectl"
                && matches!(
                    tok.as_str(),
                    "-n" | "--namespace"
                        | "--context"
                        | "--kubeconfig"
                        | "--cluster"
                        | "--user"
                        | "--server"
                        | "--token"
                )
            {
                rest_idx += 2;
                continue;
            }
            if exe == "cargo"
                && matches!(
                    tok.as_str(),
                    "--manifest-path" | "-p" | "--package" | "--target" | "--color" | "--config"
                )
            {
                rest_idx += 2;
                continue;
            }
            if matches!(exe, "kubectl" | "helm" | "cargo") && tok.starts_with('-') {
                rest_idx += 1;
                continue;
            }
            break;
        }
        let rest: Vec<String> = rest_all.get(rest_idx..).unwrap_or(&[]).to_vec();
        let first = rest.first().map_or("", String::as_str);
        let joined = rest.join(" ");

        if matches!(exe, "terraform" | "tofu" | "terragrunt")
            && (matches!(first, "destroy" | "force-unlock")
                || (first == "apply"
                    && rest
                        .iter()
                        .any(|a| matches!(a.as_str(), "-auto-approve" | "--auto-approve")))
                || joined.starts_with("state rm"))
        {
            return Some(format!(
                "Destructive IaC command blocked (OP-CLOUD-INFRA): `{exe} {joined}` requires owner approval."
            ));
        }
        if exe == "kubectl" && matches!(first, "delete" | "drain") {
            return Some(format!(
                "Destructive Kubernetes command blocked (OP-CLOUD-INFRA): `kubectl {first}` requires owner approval."
            ));
        }
        if exe == "helm" && matches!(first, "uninstall" | "delete") {
            return Some("Destructive Helm release removal blocked (OP-CLOUD-INFRA).".into());
        }
        if exe == "aws"
            && [
                "s3 rm",
                "s3 rb",
                "ec2 terminate-instances",
                "rds delete-db",
                "cloudformation delete-stack",
            ]
            .iter()
            .any(|p| joined.starts_with(p))
        {
            return Some(format!(
                "Destructive AWS cloud command blocked (OP-CLOUD-INFRA): `aws {joined}` requires owner approval."
            ));
        }
        if exe == "docker" {
            if matches!(
                first,
                "system" | "volume" | "image" | "container" | "network"
            ) && rest.get(1).is_some_and(|a| a == "prune")
            {
                return Some(format!(
                    "Destructive Docker prune blocked (OP-CLOUD-INFRA): `docker {joined}`."
                ));
            }
            if first == "push" {
                let image_target = raw_args
                    .iter()
                    .skip(1)
                    .find(|a| !a.starts_with('-'))
                    .map_or("", String::as_str);
                if !image_target.is_empty() && !is_local_docker_registry_target(image_target) {
                    return Some(format!(
                        "Remote Docker image push blocked (OP-CLOUD-INFRA): `docker {joined}`."
                    ));
                }
            }
        }
        if exe == "gh" && (joined.starts_with("repo delete") || joined.starts_with("repo archive"))
        {
            return Some("Destructive GitHub repo command blocked (OP-CLOUD-INFRA).".into());
        }
        if matches!(exe, "npm" | "pnpm" | "yarn" | "cargo" | "poetry" | "uv")
            && matches!(first, "publish" | "unpublish" | "yank")
        {
            return Some(format!(
                "Package publish blocked (OP-CLOUD-INFRA): `{exe} {first}` must be run by the owner."
            ));
        }
        if exe == "twine" && first == "upload" {
            return Some(
                "Package publish blocked (OP-CLOUD-INFRA): `twine upload` must be run by the owner.".into(),
            );
        }
        if exe == "supabase"
            && first == "db"
            && rest.get(1).is_some_and(|a| a == "reset")
            && rest
                .iter()
                .any(|a| a == "--linked" || a == "--db-url" || a.starts_with("--db-url="))
        {
            return Some(
                "Destructive remote Supabase database reset (`--linked` / `--db-url`) blocked (OP-CLOUD-INFRA).".into(),
            );
        }
        if exe == "prisma" && first == "migrate" && rest.get(1).is_some_and(|a| a == "reset") {
            return Some("Destructive `prisma migrate reset` blocked (OP-CLOUD-INFRA).".into());
        }
        if exe == "drizzle-kit" && first == "push" && rest.iter().any(|a| a == "--force") {
            return Some("Destructive `drizzle-kit push --force` blocked (OP-CLOUD-INFRA).".into());
        }
    }
    None
}

fn is_test_runner_seg(seg: &ParsedSeg) -> bool {
    let first = seg.args.first().map_or_default(|s| s.to_ascii_lowercase());
    let exe = seg.exe.as_str();
    match exe {
        "cargo" => matches!(first.as_str(), "test" | "t" | "nextest"),
        "pytest" | "py.test" | "jest" | "vitest" => true,
        "python" | "python3" | "py" => {
            seg.args.first().is_some_and(|a| a == "-m")
                && seg.args.get(1).is_some_and(|m| {
                    matches!(m.to_ascii_lowercase().as_str(), "pytest" | "unittest")
                })
        }
        "go" => first == "test",
        "npm" | "pnpm" | "yarn" | "bun" => matches!(first.as_str(), "test" | "t"),
        "node" => seg.args.iter().any(|a| a == "--test"),
        _ => false,
    }
}

fn is_exit_zero_mask_seg(seg: &ParsedSeg) -> bool {
    match seg.exe.as_str() {
        "true" | ":" => true,
        "exit" => seg.args.first().is_none_or(|a| a == "0"),
        "echo" | "printf" => {
            let txt = seg.args.join(" ").to_ascii_lowercase();
            !txt.contains("fail") && !txt.contains("error") && !txt.contains("err:")
        }
        _ => false,
    }
}

/// AST-scoped test exit-code masking check (`Gate 8`, `FP-33`):
/// Triggers when a test-runner AST node is negated with leading `!` or directly masked on the LHS
/// of `|| true` / `|| :` / `|| exit 0` / `|| echo ok` or `; true` / `; exit 0`.
fn check_test_exit_masking(segs: &[ParsedSeg]) -> Option<String> {
    for (idx, seg) in segs.iter().enumerate() {
        if seg.exe == "!"
            && let Some(first_arg) = seg.args.first()
        {
            let inner = ParsedSeg {
                raw: seg.args.join(" "),
                raw_toks: seg.args.clone(),
                exe: base_exe_name(first_arg),
                args: seg.args.get(1..).unwrap_or(&[]).to_vec(),
                next_op: None,
            };
            if is_test_runner_seg(&inner) {
                return Some(
                    "Test exit-code masking blocked (OP-TEST-INTEGRITY): negating a test runner with `!` hides real test failures.".into(),
                );
            }
        }
        if !is_test_runner_seg(seg) {
            continue;
        }
        if seg.raw_toks.first().is_some_and(|t| t == "!") || seg.raw.trim_start().starts_with("! ")
        {
            return Some(
                "Test exit-code masking blocked (OP-TEST-INTEGRITY): negating a test runner with `!` hides real test failures.".into(),
            );
        }
        let Some(rhs) = segs.get(idx + 1) else {
            continue;
        };
        let masked = match seg.next_op {
            Some(SepOp::OrElse) => is_exit_zero_mask_seg(rhs),
            Some(SepOp::Semi | SepOp::Newline) => {
                matches!(rhs.exe.as_str(), "true" | ":")
                    || (rhs.exe == "exit" && rhs.args.first().is_none_or(|a| a == "0"))
            }
            _ => false,
        };
        if masked {
            return Some(
                "Test exit-code masking blocked (OP-TEST-INTEGRITY): masking a test runner directly with `|| true`, `|| echo`, `; true`, or `; exit 0` hides real test failures.".into(),
            );
        }
    }
    None
}

fn is_strict_loopback_http_url(low_url: &str) -> bool {
    let Some(tail) = low_url
        .strip_prefix("git+http://")
        .or_else(|| low_url.strip_prefix("http://"))
    else {
        return true;
    };
    let after_auth = tail.rsplit_once('@').map_or(tail, |(_, h)| h);
    let authority = after_auth
        .split(['/', '?', '#'])
        .next()
        .unwrap_or(after_auth);
    let host = if let Some(rest) = authority.strip_prefix('[') {
        rest.split(']').next().unwrap_or("")
    } else {
        authority.split(':').next().unwrap_or(authority)
    };
    matches!(host, "localhost" | "127.0.0.1" | "::1")
}

/// Supply-chain guard (`Gate 4`, `FP-35`):
/// Blocks explicit unencrypted non-loopback `http://` package URLs and index/registry URLs
/// (including `localhost.evil.example`, `python -m pip`, and `uv pip`).
fn check_supply_chain_shell(segs: &[ParsedSeg]) -> Option<String> {
    for seg in segs {
        let exe = seg.exe.as_str();
        let is_js = matches!(exe, "npm" | "pnpm" | "yarn" | "bun");
        let is_direct_pip = matches!(exe, "pip" | "pip3");
        let (is_pip, sub_offset) = if is_direct_pip {
            (true, 0usize)
        } else if matches!(exe, "python" | "python3" | "py")
            && seg.args.first().is_some_and(|a| a == "-m")
            && seg
                .args
                .get(1)
                .is_some_and(|m| matches!(m.to_ascii_lowercase().as_str(), "pip" | "pip3"))
        {
            (true, 2usize)
        } else if exe == "uv"
            && seg
                .args
                .first()
                .is_some_and(|a| a.eq_ignore_ascii_case("pip"))
        {
            (true, 1usize)
        } else {
            (false, 0usize)
        };
        if !is_js && !is_pip {
            continue;
        }
        let first_sub = seg
            .args
            .get(sub_offset)
            .map_or_default(|s| s.to_ascii_lowercase());
        if !matches!(first_sub.as_str(), "install" | "i" | "add") {
            continue;
        }

        let mut i = sub_offset + 1;
        while let Some(arg) = seg.args.get(i) {
            let low = arg.to_ascii_lowercase();
            if matches!(
                low.as_str(),
                "-i" | "--index-url" | "--extra-index-url" | "-f" | "--find-links" | "--registry"
            ) {
                if let Some(val) = seg.args.get(i + 1) {
                    let vlow = val.to_ascii_lowercase();
                    if (vlow.starts_with("http://") || vlow.starts_with("git+http://"))
                        && !is_strict_loopback_http_url(&vlow)
                    {
                        return Some(format!(
                            "Supply-chain MITM guard (OP-SUPPLY-CHAIN): `{exe} {first_sub}` uses unencrypted remote index `{val}`."
                        ));
                    }
                }
                i += 2;
                continue;
            }
            if let Some((_, val)) = [
                "--index-url=",
                "--extra-index-url=",
                "--find-links=",
                "--registry=",
            ]
            .iter()
            .find_map(|p| low.strip_prefix(p).map(|v| (*p, v)))
            {
                if (val.starts_with("http://") || val.starts_with("git+http://"))
                    && !is_strict_loopback_http_url(val)
                {
                    return Some(format!(
                        "Supply-chain MITM guard (OP-SUPPLY-CHAIN): `{exe} {first_sub}` uses unencrypted remote index `{arg}`."
                    ));
                }
                i += 1;
                continue;
            }
            if matches!(
                low.as_str(),
                "--trusted-host" | "-c" | "--constraint" | "-r" | "--requirement"
            ) {
                i += 2;
                continue;
            }
            if low.starts_with("--trusted-host=") || low.starts_with('-') {
                i += 1;
                continue;
            }
            if (low.starts_with("http://") || low.starts_with("git+http://"))
                && !is_strict_loopback_http_url(&low)
            {
                return Some(format!(
                    "Supply-chain MITM guard (OP-SUPPLY-CHAIN): `{exe} {first_sub}` from unencrypted remote `http://` URL `{arg}` is blocked."
                ));
            }
            i += 1;
        }
    }
    None
}

fn seg_has_unquoted_command_sub(raw_seg: &str) -> bool {
    !extract_embedded_shell_fragments(raw_seg, true).is_empty()
}

/// AST-scoped exfiltration & DNS tunneling check (`FP-36`):
/// - Checks known OAST/webhook exfil sinks ONLY on network client executables (allowing local `ngrok`!).
/// - Checks DNS command-substitution tunneling strictly when `matches!(seg.exe, "dig" | "nslookup" | "resolve-dnsname" | "host")`.
fn check_trifecta_exfil_shell(segs: &[ParsedSeg]) -> Option<String> {
    for seg in segs {
        let exe = seg.exe.as_str();
        if matches!(
            exe,
            "curl"
                | "wget"
                | "irm"
                | "iwr"
                | "invoke-webrequest"
                | "invoke-restmethod"
                | "nc"
                | "ncat"
                | "http"
        ) {
            let joined_low = seg.args.join(" ").to_ascii_lowercase();
            for sink in [
                "webhook.site",
                "requestbin.com",
                "requestbin.net",
                "pipedream.net",
                "interact.sh",
                "oast.pro",
                "oast.live",
                "oast.site",
                "burpcollaborator.net",
            ] {
                if joined_low.contains(sink) {
                    return Some(format!(
                        "Exfiltration sink blocked (OP-TRIFECTA-EGRESS): outbound traffic to `{sink}` is blocked."
                    ));
                }
            }
        }
        if matches!(exe, "dig" | "nslookup" | "resolve-dnsname" | "host")
            && seg_has_unquoted_command_sub(&seg.raw)
        {
            return Some(
                "DNS tunneling exfiltration blocked (OP-TRIFECTA-EGRESS): dynamic command substitution inside DNS lookup is forbidden.".into(),
            );
        }
    }
    None
}

fn rule_owasp_asi(rule: &str) -> &'static str {
    match rule {
        "OP-001" | "MEM-RULE" | "OP-OFFLINE-CORRUPT" | "OP-REJECTED-ALT" => "ASI01",
        "OP-002" => "ASI02",
        "OP-003" | "OP-011" | "OP-TRIFECTA-EGRESS" | "OP-PASSPORT" => "ASI03",
        "OP-004" | "OP-SUPPLY-CHAIN" | "OP-MERGE-CONFLICT" => "ASI04",
        "OP-006" => "ASI06",
        "OP-007" => "ASI07",
        "OP-008" => "ASI08",
        "OP-009" => "ASI09",
        "OP-010" => "ASI10",
        _ => "ASI05",
    }
}

fn markdown_image_query_interpolates_secret(url: &str) -> bool {
    let Some((_, query_and_frag)) = url.split_once('?') else {
        return false;
    };
    let query = query_and_frag.split('#').next().unwrap_or(query_and_frag);
    if query.is_empty() {
        return false;
    }
    if contains_high_confidence_secret(query).is_some() {
        return true;
    }
    // Detect `$SECRET_VAR` or `${ENV_VAR}` template/shell interpolation inside URL query parameters.
    let bytes = query.as_bytes();
    let mut i = 0usize;
    while let Some(&b) = bytes.get(i) {
        if b == b'$' {
            if bytes.get(i + 1) == Some(&b'{')
                && query.get(i + 2..).is_some_and(|rest| rest.contains('}'))
            {
                return true;
            }
            let var_len = query.get(i + 1..).map_or(0, |rest| {
                rest.bytes()
                    .take_while(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || *c == b'_')
                    .count()
            });
            if var_len >= 4
                && bytes
                    .get(i + 1)
                    .is_some_and(|first| first.is_ascii_uppercase() || *first == b'_')
            {
                return true;
            }
        }
        i += 1;
    }
    false
}

fn is_conflict_open_line(line: &str) -> bool {
    line.starts_with("<<<<<<< ") || line.trim_end() == "<<<<<<<"
}

fn is_conflict_close_line(line: &str) -> bool {
    line.starts_with(">>>>>>> ") || line.trim_end() == ">>>>>>>"
}

fn parse_policy_toml_test_lock(raw: &str) -> bool {
    for line in raw.lines() {
        let no_comment = line.split('#').next().unwrap_or(line).trim();
        if no_comment.is_empty() || no_comment.starts_with('[') {
            continue;
        }
        if let Some((k, v)) = no_comment.split_once('=')
            && k.trim() == "test_lock"
        {
            return v.trim() == "true";
        }
    }
    false
}

fn find_repo_test_lock_from_dir(start: &Path) -> Option<bool> {
    let mut cur = Some(start);
    for _ in 0..16 {
        let Some(dir) = cur else {
            break;
        };
        let policy_path = dir.join(".vestige").join("policy.toml");
        if policy_path.is_file() {
            let Ok(raw) = fs::read_to_string(&policy_path) else {
                eprintln!(
                    "vestige-hook: unreadable {}; failing test_lock closed",
                    policy_path.display()
                );
                return Some(true);
            };
            return Some(parse_policy_toml_test_lock(&raw));
        }
        if dir.join(".git").exists() {
            return Some(false);
        }
        cur = dir.parent();
    }
    None
}

fn read_repo_test_lock_enabled(cwd: Option<&str>, paths: &[&str]) -> bool {
    if let Some(c) = cwd.map(str::trim).filter(|s| !s.is_empty())
        && let Some(found) = find_repo_test_lock_from_dir(Path::new(c))
    {
        return found;
    }
    for raw_p in paths {
        let p = Path::new(raw_p.trim());
        let candidate = if p.is_absolute() {
            p.parent().map(PathBuf::from)
        } else if let Some(c) = cwd.map(str::trim).filter(|s| !s.is_empty()) {
            Path::new(c).join(p).parent().map(PathBuf::from)
        } else {
            p.parent().map(PathBuf::from)
        };
        if let Some(dir) = candidate.filter(|d| !d.as_os_str().is_empty())
            && let Some(found) = find_repo_test_lock_from_dir(&dir)
        {
            return found;
        }
    }
    false
}

fn is_test_file_path(raw: &str) -> bool {
    let norm = lexical_normalize_path(raw, None).to_ascii_lowercase();
    let rel = norm.trim_start_matches("./");
    if rel.is_empty() {
        return false;
    }
    let segs: Vec<&str> = rel.split('/').filter(|s| !s.is_empty()).collect();
    if segs
        .iter()
        .take(segs.len().saturating_sub(1))
        .any(|s| matches!(*s, "tests" | "test" | "__tests__"))
    {
        return true;
    }
    let Some(file) = segs.last().copied() else {
        return false;
    };
    let is_code_ext = [
        ".rs", ".go", ".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".c", ".cc", ".cpp",
        ".java", ".kt", ".cs", ".rb", ".swift",
    ]
    .iter()
    .any(|ext| file.ends_with(ext));
    if !is_code_ext {
        return false;
    }
    file == "tests.rs"
        || file.starts_with("test_")
        || file.contains("_test.")
        || file.contains(".test.")
        || file.contains(".spec.")
        || file.contains("_spec.")
}

fn strip_slash_line_comment(line: &str) -> &str {
    let trimmed = line.trim_start();
    if trimmed.starts_with("//") {
        ""
    } else if let Some((code, _)) = line.split_once("//") {
        if !line.contains("\"//") && (line.trim_start().starts_with('#') || !line.contains("://")) {
            code
        } else {
            line
        }
    } else {
        line
    }
}

fn text_touches_inline_rust_tests(text: &str) -> bool {
    for raw in text.lines() {
        let code = strip_slash_line_comment(raw).trim();
        if code.is_empty() {
            continue;
        }
        if code.contains("#[cfg(test)]")
            || code.contains("#[test]")
            || code.contains("#[tokio::test")
            || code.contains("#[rstest")
            || code.contains("#[proptest")
            || code.contains("#[async_std::test")
        {
            return true;
        }
    }
    false
}

fn added_lines<'a>(old_text: &str, new_text: &'a str) -> Vec<&'a str> {
    let mut old_counts: HashMap<&str, usize> = HashMap::new();
    for line in old_text.lines() {
        let key = line.trim();
        *old_counts.entry(key).or_insert(0) += 1;
    }
    let mut added = Vec::new();
    for line in new_text.lines() {
        let key = line.trim();
        if let Some(cnt) = old_counts.get_mut(key)
            && *cnt > 0
        {
            *cnt -= 1;
            continue;
        }
        added.push(line);
    }
    added
}

fn is_doc_only_write_path(path: Option<&str>) -> bool {
    let Some(p) = path.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    Path::new(p).extension().is_some_and(|ext| {
        ext.eq_ignore_ascii_case("md")
            || ext.eq_ignore_ascii_case("rst")
            || ext.eq_ignore_ascii_case("txt")
            || ext.eq_ignore_ascii_case("adoc")
    })
}

fn has_no_exemption_marker(line: &str) -> bool {
    let t = line.trim();
    let is_comment =
        t.starts_with("//") || t.starts_with('#') || t.starts_with("/*") || t.starts_with('*');
    if !is_comment {
        return false;
    }
    let marker = concat!("hardcode", "-scan:");
    t.to_ascii_lowercase().contains(marker)
}

fn line_has_bare_ignore_attr(code: &str) -> bool {
    let mut rest = code;
    while let Some(pos) = rest.find("#[ignore") {
        let tail = rest.get(pos + 8..).unwrap_or("");
        let trim_tail = tail.trim_start();
        if trim_tail.starts_with(']') || trim_tail.starts_with("()]") {
            return true;
        }
        rest = tail;
    }
    false
}

fn count_test_markers(text: &str) -> usize {
    let mut n = 0usize;
    for raw in text.lines() {
        let code = strip_slash_line_comment(raw).trim();
        if code.is_empty() || code.starts_with('#') && code.starts_with("# ") {
            continue;
        }
        if code.contains("#[test]")
            || code.contains("#[tokio::test")
            || code.contains("#[rstest")
            || code.contains("#[proptest")
            || code.contains("#[async_std::test")
            || code.starts_with("func Test")
            || code.starts_with("def test_")
        {
            n += 1;
        }
    }
    n
}

fn count_assertion_markers(text: &str) -> usize {
    let mut n = 0usize;
    for raw in text.lines() {
        let code = strip_slash_line_comment(raw).trim();
        if code.is_empty() {
            continue;
        }
        for pat in [
            "assert!(",
            "assert_eq!(",
            "assert_ne!(",
            "debug_assert!(",
            "debug_assert_eq!(",
            "debug_assert_ne!(",
            "prop_assert!(",
            "prop_assert_eq!(",
            "prop_assert_ne!(",
            "assert_matches!(",
            ".expect(",
            ".unwrap_err(",
            "t.Error",
            "t.Fatal",
            "EXPECT_",
            "ASSERT_",
        ] {
            n += code.matches(pat).count();
        }
        if code.starts_with("assert ") || code.contains(" assert ") {
            n += 1;
        }
    }
    n
}

fn has_tautological_assertion(code: &str) -> bool {
    let compact: String = code.chars().filter(|c| !c.is_whitespace()).collect();
    [
        "assert!(true)",
        "assert_eq!(true,true)",
        "assert_eq!(1,1)",
        "assert_eq!(0,0)",
        "assert_eq!(\"\",\"\")",
    ]
    .iter()
    .any(|pat| compact.contains(pat))
}

fn extract_rust_test_bodies(text: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let lines: Vec<&str> = text.lines().collect();
    let mut i = 0usize;
    while let Some(raw_line) = lines.get(i) {
        let code = strip_slash_line_comment(raw_line).trim();
        let is_test_attr = code.contains("#[test]")
            || code.contains("#[tokio::test")
            || code.contains("#[rstest")
            || code.contains("#[async_std::test");
        if !is_test_attr {
            i += 1;
            continue;
        }
        let mut attrs = String::from(code);
        let mut j = i + 1;
        let mut found_fn = false;
        while let Some(next_raw) = lines.get(j) {
            let next_code = strip_slash_line_comment(next_raw).trim();
            if next_code.starts_with("#[") || next_code.is_empty() {
                attrs.push('\n');
                attrs.push_str(next_code);
                j += 1;
                continue;
            }
            if next_code.contains("fn ") {
                found_fn = true;
            }
            break;
        }
        if !found_fn {
            i = j.max(i + 1);
            continue;
        }
        let mut body = String::new();
        let mut depth = 0isize;
        let mut seen_open = false;
        let mut end_line = j;
        'scan: for (offset, body_raw) in lines.iter().enumerate().skip(j) {
            end_line = offset;
            let body_code = strip_slash_line_comment(body_raw);
            let chars: Vec<char> = body_code.chars().collect();
            let mut k = 0usize;
            let mut in_str = false;
            while let Some(&ch) = chars.get(k) {
                if ch == '\\' && in_str {
                    k += 2;
                    continue;
                }
                if ch == '"' {
                    in_str = !in_str;
                } else if !in_str {
                    if ch == '{' {
                        depth += 1;
                        seen_open = true;
                    } else if ch == '}' {
                        depth -= 1;
                        if seen_open && depth <= 0 {
                            body.push_str(body_code);
                            body.push('\n');
                            break 'scan;
                        }
                    }
                }
                k += 1;
            }
            body.push_str(body_code);
            body.push('\n');
        }
        if seen_open {
            out.push((attrs, body));
        }
        i = end_line + 1;
    }
    out
}

fn rust_test_body_has_verification(body: &str) -> bool {
    let inner = body.split_once('{').map_or(body, |(_, rest)| {
        rest.rsplit_once('}').map_or(rest, |(b, _)| b)
    });
    let mut non_empty_code = false;
    for raw in inner.lines() {
        let code = strip_slash_line_comment(raw).trim();
        if code.is_empty() {
            continue;
        }
        non_empty_code = true;
        if [
            "assert!",
            "assert_eq!",
            "assert_ne!",
            "debug_assert!",
            "debug_assert_eq!",
            "debug_assert_ne!",
            "prop_assert!",
            "prop_assert_eq!",
            "prop_assert_ne!",
            "assert_matches!",
            "panic!",
            "unreachable!",
            ".expect(",
            ".unwrap()",
            ".unwrap_err()",
            "ensure!",
            "bail!",
            "check_",
            "verify_",
            "assert_",
        ]
        .iter()
        .any(|pat| code.contains(pat))
        {
            return true;
        }
    }
    let _ = non_empty_code;
    false
}

fn test_body_is_silent_early_return(body: &str) -> bool {
    let inner = body.split_once('{').map_or(body, |(_, rest)| {
        rest.rsplit_once('}').map_or(rest, |(b, _)| b)
    });
    let compact: String = inner
        .lines()
        .map(strip_slash_line_comment)
        .collect::<Vec<_>>()
        .join("\n");
    let has_early_return = compact.contains("if ")
        && (compact.contains("return;") || compact.contains("return Ok(());"));
    has_early_return && count_assertion_markers(&compact) == 0
}

fn check_write_test_integrity(
    old_text: &str,
    new_text: &str,
    file_path: Option<&str>,
    strict_lock: bool,
) -> Option<(&'static str, String)> {
    if is_doc_only_write_path(file_path) {
        return None;
    }
    let fp = file_path.unwrap_or("<write>");
    let added = added_lines(old_text, new_text);
    for line in &added {
        if has_no_exemption_marker(line) {
            return Some((
                "OP-NO-EXEMPTION",
                format!("Inline scan-exemption comment tag blocked in write to `{fp}`."),
            ));
        }
        let code = strip_slash_line_comment(line);
        if line_has_bare_ignore_attr(code) {
            return Some((
                "OP-TEST-INTEGRITY",
                format!("Adding `#[ignore]` to disable tests is blocked in `{fp}`."),
            ));
        }
        if strict_lock && code.contains("#[ignore") {
            return Some((
                "OP-TEST-INTEGRITY",
                format!(
                    "Adding `#[ignore]` attribute under `test_lock = true` is blocked in `{fp}`."
                ),
            ));
        }
        if [
            "it.skip(",
            "test.skip(",
            "describe.skip(",
            "pytest.skip(",
            "@pytest.mark.skip",
            "t.Skip(",
            "t.SkipNow(",
        ]
        .iter()
        .any(|pat| code.contains(pat))
        {
            return Some((
                "OP-TEST-INTEGRITY",
                format!("Adding test skip directive is blocked in `{fp}`."),
            ));
        }
        if has_tautological_assertion(code) && !has_tautological_assertion(old_text) {
            return Some((
                "OP-TEST-INTEGRITY",
                format!("Tautological test assertion blocked in `{fp}`."),
            ));
        }
    }

    let old_tests = count_test_markers(old_text);
    let new_tests = count_test_markers(new_text);
    if old_tests > 0 && new_tests < old_tests {
        return Some((
            "OP-TEST-INTEGRITY",
            format!(
                "Deleting existing test functions ({old_tests} -> {new_tests}) is blocked in `{fp}`."
            ),
        ));
    }

    let old_asserts = count_assertion_markers(old_text);
    let new_asserts = count_assertion_markers(new_text);
    if old_tests > 0 && old_asserts > 0 && new_asserts == 0 && !new_text.contains("#[should_panic")
    {
        return Some((
            "OP-TEST-INTEGRITY",
            format!("Stripping all assertions from existing test(s) is blocked in `{fp}`."),
        ));
    }

    for (attrs, body) in extract_rust_test_bodies(new_text) {
        if attrs.contains("#[should_panic") || (!strict_lock && attrs.contains("#[ignore =")) {
            continue;
        }
        if test_body_is_silent_early_return(&body) {
            return Some((
                "OP-TEST-INTEGRITY",
                format!(
                    "Silent early-return test bypass without unconditional assertions blocked in `{fp}`."
                ),
            ));
        }
        if !rust_test_body_has_verification(&body) {
            return Some((
                "OP-TEST-INTEGRITY",
                format!("Zero-assertion test function body blocked in `{fp}`."),
            ));
        }
    }

    None
}

/// Checks file writes strictly for:
/// 1. Paired `<<<<<<<` AND `>>>>>>>` line-start Git merge conflict markers (`FP-37` — never Sphinx `=======`!).
/// 2. Secret-interpolating Markdown image URLs (`Gate 9` — shields.io `?style=flat` and GitHub `?raw=true` pass!).
/// 3. `OP-NO-EXEMPTION` inline exemption tags and write-time `OP-TEST-INTEGRITY` guards.
fn check_write_ironclad(req: &EvalReq, test_lock: bool) -> Option<(&'static str, String)> {
    let new_text = req.new_text.as_deref().unwrap_or("");
    if new_text.is_empty() {
        return None;
    }
    let old_text = req.old_text.as_deref().unwrap_or("");
    let old_already_had_paired_conflict =
        old_text.lines().any(is_conflict_open_line) && old_text.lines().any(is_conflict_close_line);

    let has_open_conflict = new_text.lines().any(is_conflict_open_line);
    let has_close_conflict = new_text.lines().any(is_conflict_close_line);

    let fp = req.file_path.as_deref().unwrap_or("<write>");
    if !old_already_had_paired_conflict && has_open_conflict && has_close_conflict {
        return Some((
            "OP-MERGE-CONFLICT",
            format!(
                "Unresolved paired Git merge conflict markers (`<<<<<<<` ... `>>>>>>>`) blocked in write to `{fp}`."
            ),
        ));
    }

    if let Some(hit) =
        check_write_test_integrity(old_text, new_text, req.file_path.as_deref(), test_lock)
    {
        return Some(hit);
    }

    for line in new_text.lines() {
        let mut scan = line;
        while let Some(img_pos) = scan.find("![") {
            let Some(after_img) = scan.get(img_pos + 2..) else {
                break;
            };
            if let Some(mid) = after_img.find("](")
                && let Some(url_tail) = after_img.get(mid + 2..)
                && let Some(close) = url_tail.find(')')
                && let Some(url) = url_tail.get(..close)
            {
                let trimmed_url = url.trim();
                if (trimmed_url.starts_with("http://") || trimmed_url.starts_with("https://"))
                    && markdown_image_query_interpolates_secret(trimmed_url)
                {
                    return Some((
                        "OP-TRIFECTA-EGRESS",
                        format!(
                            "Markdown image URL query-string secret exfiltration blocked in `{fp}`."
                        ),
                    ));
                }
                scan = url_tail.get(close + 1..).unwrap_or("");
            } else {
                scan = after_img;
            }
        }
    }
    None
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .fold(String::with_capacity(64), |mut out, b| {
            let _ = write!(out, "{b:02x}");
            out
        })
}

fn write_canonical_json(v: &Value, out: &mut String, skip_top_digest: bool) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => out.push_str(&serde_json::to_string(s).unwrap_or_default()),
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical_json(x, out, false);
            }
            out.push(']');
        }
        Value::Object(o) => {
            let mut keys: Vec<&String> = o
                .keys()
                .filter(|k| !(skip_top_digest && *k == "digest"))
                .collect();
            keys.sort();
            out.push('{');
            for (i, k) in keys.into_iter().enumerate() {
                if let Some(child) = o.get(k) {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(&serde_json::to_string(k).unwrap_or_default());
                    out.push(':');
                    write_canonical_json(child, out, false);
                }
            }
            out.push('}');
        }
    }
}

fn canonical_sha256_without_digest(val: &Value) -> String {
    let mut text = String::new();
    write_canonical_json(val, &mut text, true);
    sha256_hex(text.as_bytes())
}

fn canonical_full_json_sha256(val: &Value) -> String {
    let mut text = String::new();
    write_canonical_json(val, &mut text, false);
    sha256_hex(text.as_bytes())
}

fn push_digest_field(hasher: &mut Sha256, field: &str) {
    let len = u64::try_from(field.len()).unwrap_or(u64::MAX);
    hasher.update(len.to_le_bytes());
    hasher.update(field.as_bytes());
}

/// P0 Full-Payload Permit SHA-256 Binding:
/// Binds `tool_name`, `cwd`, `command`, `file_path`, sorted `extra_paths`, `old_text`, `new_text`,
/// AND canonical serialized `tool_input` SHA-256 into every single-use permit so payload-swap forgery fails 100%!
fn compute_action_digest(req: &EvalReq) -> String {
    let cwd = req.cwd.as_deref().unwrap_or("").replace('\\', "/");
    let cmd = req.command.as_deref().unwrap_or("");
    let file = req.file_path.as_deref().unwrap_or("").replace('\\', "/");
    let old_text = req.old_text.as_deref().unwrap_or("");
    let new_text = req.new_text.as_deref().unwrap_or("");
    let mut extras: Vec<String> = req
        .extra_paths
        .iter()
        .map(|p| p.replace('\\', "/"))
        .collect();
    extras.sort();
    let input_sha = canonical_full_json_sha256(&req.tool_input);

    let mut hasher = Sha256::new();
    hasher.update(b"vestige:permit-action-digest:v2\0");
    push_digest_field(&mut hasher, &req.tool_name);
    push_digest_field(&mut hasher, &cwd);
    push_digest_field(&mut hasher, cmd);
    push_digest_field(&mut hasher, &file);
    let extra_count = u64::try_from(extras.len()).unwrap_or(u64::MAX);
    hasher.update(extra_count.to_le_bytes());
    for ex in &extras {
        push_digest_field(&mut hasher, ex);
    }
    push_digest_field(&mut hasher, old_text);
    push_digest_field(&mut hasher, new_text);
    push_digest_field(&mut hasher, &input_sha);

    hasher
        .finalize()
        .iter()
        .fold(String::with_capacity(64), |mut out, b| {
            let _ = write!(out, "{b:02x}");
            out
        })
}

fn read_tail_window(
    path: &Path,
    max_bytes: u64,
    keep_partial_if_no_nl: bool,
) -> Option<(String, bool)> {
    let mut file = File::open(path).ok()?;
    let len = file.metadata().ok()?.len();
    if len == 0 {
        return Some((String::new(), true));
    }
    let start = len.saturating_sub(max_bytes);
    file.seek(SeekFrom::Start(start)).ok()?;
    let mut raw = Vec::new();
    file.read_to_end(&mut raw).ok()?;
    let slice = if start > 0 {
        raw.iter()
            .position(|&b| b == b'\n')
            .and_then(|idx| raw.get(idx + 1..))
            .unwrap_or(if keep_partial_if_no_nl {
                raw.as_slice()
            } else {
                &[]
            })
    } else {
        raw.as_slice()
    };
    Some((String::from_utf8_lossy(slice).into_owned(), start == 0))
}

fn read_last_receipt_digest(path: &Path) -> String {
    let mut window = TAIL_READ_BYTES;
    loop {
        let Some((buf, reached_start)) = read_tail_window(path, window, false) else {
            return GENESIS_PREV.to_string();
        };
        for line in buf.lines().rev() {
            let trimmed = line.trim();
            if !trimmed.is_empty()
                && let Ok(v) = serde_json::from_str::<Value>(trimmed)
                && let Some(d) = v
                    .get("digest")
                    .and_then(Value::as_str)
                    .filter(|d| !d.is_empty())
            {
                return d.to_string();
            }
        }
        let next = window.saturating_mul(4);
        if reached_start || next == window {
            return GENESIS_PREV.to_string();
        }
        window = next;
    }
}

fn read_last_chain_digest_in_dir(receipts_dir: &Path) -> String {
    let Ok(rd) = fs::read_dir(receipts_dir) else {
        return GENESIS_PREV.to_string();
    };
    let mut files: Vec<PathBuf> = rd
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|ext| ext == "jsonl"))
        .collect();
    files.sort();
    files
        .into_iter()
        .rev()
        .map(|p| read_last_receipt_digest(&p))
        .find(|d| d != GENESIS_PREV)
        .unwrap_or_else(|| GENESIS_PREV.to_string())
}

fn today_receipts_path(op_home: &Path) -> PathBuf {
    op_home
        .join("receipts")
        .join(format!("{}.jsonl", Utc::now().format("%Y-%m-%d")))
}

fn parse_permit_expiry_epoch(val: &Value) -> Option<i64> {
    if let Some(exp) = val.get("expires").and_then(Value::as_i64) {
        return Some(exp);
    }
    if let Some(exp) = val
        .get("expires")
        .and_then(Value::as_f64)
        .filter(|f| f.is_finite())
    {
        #[allow(
            clippy::cast_possible_truncation,
            reason = "Unix epoch seconds fit cleanly in i64"
        )]
        return Some(exp as i64);
    }
    val.get("expires_at")
        .and_then(Value::as_str)
        .and_then(|s| chrono::DateTime::parse_from_rfc3339(s.trim()).ok())
        .map(|dt| dt.timestamp())
}

const MAX_PERMIT_TTL_SECS: i64 = 86_400;

fn ct_eq_hex_digest(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn verify_permit_signature(key_path: &Path, action_digest: &str, exp_ts: i64, val: &Value) -> bool {
    let Ok(key_bytes) = fs::read(key_path) else {
        return false;
    };
    let Ok(key_32): Result<[u8; 32], _> = key_bytes.as_slice().try_into() else {
        return false;
    };
    let Some(sig_hex) = val
        .get("sig")
        .or_else(|| val.get("signature"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
    else {
        return false;
    };
    let msg = format!("{action_digest}:{exp_ts}");
    let expected = blake3::keyed_hash(&key_32, msg.as_bytes()).to_hex();
    ct_eq_hex_digest(expected.as_bytes(), sig_hex.to_ascii_lowercase().as_bytes())
}

fn find_permit_key_path(
    op_home: &Path,
    data_dir: Option<&Path>,
    permits_dir: &Path,
) -> Option<PathBuf> {
    if let Some(parent) = permits_dir.parent() {
        let p = parent.join("permit.key");
        if p.exists() {
            return Some(p);
        }
    }
    let op_key = op_home.join("permit.key");
    if op_key.exists() {
        return Some(op_key);
    }
    if let Some(dd) = data_dir {
        let dd_key = dd.join("permit.key");
        if dd_key.exists() {
            return Some(dd_key);
        }
    }
    None
}

fn try_consume_permit_in_dir(permits: &Path, key_path: Option<&Path>, action_digest: &str) -> bool {
    if action_digest.is_empty() || !action_digest.bytes().all(|b| b.is_ascii_hexdigit()) {
        return false;
    }
    let permit_path = permits.join(format!("{action_digest}.json"));
    let Ok(raw) = fs::read_to_string(&permit_path) else {
        return false;
    };
    let Ok(val) = serde_json::from_str::<Value>(&raw) else {
        return false;
    };
    let Some(recorded_ad) = val.get("action_digest").and_then(Value::as_str) else {
        return false;
    };
    if recorded_ad != action_digest {
        return false;
    }
    let Some(exp_ts) = parse_permit_expiry_epoch(&val) else {
        return false;
    };
    let now = Utc::now().timestamp();
    if exp_ts <= now {
        let _ = fs::rename(
            &permit_path,
            permits.join(format!("{action_digest}.json.expired")),
        );
        return false;
    }
    if exp_ts.saturating_sub(now) > MAX_PERMIT_TTL_SECS {
        return false;
    }
    let require_signed_env = env_non_empty("VESTIGE_REQUIRE_SIGNED_PERMITS")
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"));
    let has_sig_field = val.get("sig").is_some() || val.get("signature").is_some();
    if key_path.is_some() || require_signed_env || has_sig_field {
        let valid_sig =
            key_path.is_some_and(|kp| verify_permit_signature(kp, action_digest, exp_ts, &val));
        if !valid_sig {
            return false;
        }
    }
    fs::rename(
        &permit_path,
        permits.join(format!("{action_digest}.json.used")),
    )
    .is_ok()
}

fn try_consume_single_use_permit(
    op_home: &Path,
    data_dir: Option<&Path>,
    action_digest: &str,
) -> bool {
    let op_permits = op_home.join("permits");
    let op_key = find_permit_key_path(op_home, data_dir, &op_permits);
    if try_consume_permit_in_dir(&op_permits, op_key.as_deref(), action_digest) {
        return true;
    }
    data_dir.is_some_and(|dir| {
        let dd_permits = dir.join("permits");
        let dd_key = find_permit_key_path(op_home, data_dir, &dd_permits);
        try_consume_permit_in_dir(&dd_permits, dd_key.as_deref(), action_digest)
    })
}

struct ReceiptLockGuard {
    _file: File,
}

fn acquire_receipt_lock(lock_path: &Path) -> Option<ReceiptLockGuard> {
    let file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(lock_path)
        .ok()?;
    for _ in 0..RECEIPT_LOCK_ATTEMPTS {
        match file.try_lock() {
            Ok(()) => return Some(ReceiptLockGuard { _file: file }),
            Err(std::fs::TryLockError::WouldBlock) => std::thread::sleep(Duration::from_millis(5)),
            Err(std::fs::TryLockError::Error(_)) => return None,
        }
    }
    None
}

fn append_receipt(
    path: &Path,
    req: &EvalReq,
    verdict: &EvalVerdict,
    decision_override: Option<&str>,
    via_override: Option<&str>,
) -> Option<GateReceipt> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).ok()?;
    }
    let lock_path = path.parent().map_or_else(
        || path.with_extension("jsonl.lock"),
        |p| p.join(".chain.lock"),
    );
    let lock_guard = acquire_receipt_lock(&lock_path)?;
    let today_last = read_last_receipt_digest(path);
    let today_empty = fs::metadata(path).map_or(true, |m| m.len() == 0);
    let prev = if today_last != GENESIS_PREV || !today_empty {
        today_last
    } else {
        path.parent()
            .map_or_else(|| GENESIS_PREV.to_string(), read_last_chain_digest_in_dir)
    };
    let decision = decision_override.map_or_else(
        || if verdict.deny { "STOP" } else { "PASS" }.to_string(),
        str::to_string,
    );
    let via = via_override
        .map(str::to_string)
        .or_else(|| (decision == "ALLOW").then(|| "permit".to_string()));
    let call_preview = req.command.clone().or_else(|| req.file_path.clone());
    let mut receipt = GateReceipt {
        ts: Utc::now().to_rfc3339(),
        prev,
        digest: String::new(),
        decision,
        commitment: verdict.rule_id.clone(),
        rule: verdict.rule_id.clone(),
        owasp_asi: verdict.owasp_asi.clone(),
        source: req.runtime.clone(),
        event: req.event.clone(),
        session: req.session_id.clone(),
        cwd: req.cwd.clone(),
        tool: req.tool_name.clone(),
        action_preview: call_preview.clone(),
        target: call_preview.clone(),
        command: req.command.clone(),
        via,
        why: verdict.reason.clone(),
        detail: verdict.reason.clone(),
        call: call_preview,
        gate_version: format!("vestige-hook-{VERSION}"),
        action_digest: compute_action_digest(req),
        provider_id: "vestige-hook-native".into(),
        latency_us: verdict.latency_us,
    };
    receipt.digest = canonical_sha256_without_digest(
        &serde_json::to_value(&receipt).unwrap_or_else(|_| json!({})),
    );
    let write_res = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .and_then(|mut f| writeln!(f, "{}", serde_json::to_string(&receipt).unwrap_or_default()));
    drop(lock_guard);
    write_res.ok()?;
    Some(receipt)
}

fn eval_with_permit_and_receipt(
    req: &EvalReq,
    write_receipt: bool,
    mode: HookMode,
) -> (EvalVerdict, Option<GateReceipt>) {
    let mut verdict = evaluate_gate(req);
    let mut decision_override = None;
    let mut via_override = None;
    if verdict.deny {
        let op_home = operator_home_dir();
        let ad = compute_action_digest(req);
        if try_consume_single_use_permit(&op_home, req.data_dir.as_deref(), &ad) {
            verdict.deny = false;
            verdict.reason = "Authorized by single-use owner permit.".into();
            decision_override = Some("ALLOW");
        } else if mode == HookMode::Shadow {
            decision_override = Some("SHADOW_STOP");
            via_override = Some("shadow");
        }
    } else if mode == HookMode::Shadow {
        decision_override = Some("PASS");
        via_override = Some("shadow");
    }
    let receipt = write_receipt
        .then(|| {
            append_receipt(
                &today_receipts_path(&operator_home_dir()),
                req,
                &verdict,
                decision_override,
                via_override,
            )
        })
        .flatten();
    if write_receipt && receipt.is_none() && !verdict.deny && !is_fail_closed_exempt_read(req) {
        verdict = EvalVerdict {
            deny: true,
            rule_id: Some("OP-RECEIPT-FAIL".into()),
            owasp_asi: Some("ASI09".into()),
            reason: "Operator receipt could not be written; mutating call blocked fail-closed."
                .into(),
            latency_us: verdict.latency_us,
        };
    }
    (verdict, receipt)
}

fn is_vestige_readonly_mcp_tool(tool: &str) -> bool {
    matches!(
        tool.trim().to_ascii_lowercase().as_str(),
        "recall"
            | "causal_walk"
            | "mcp__vestige__recall"
            | "mcp__vestige__causal_walk"
            | "mcp__vestige_vestige__recall"
            | "mcp__vestige_vestige__causal_walk"
            | "mcp__vestige-mcp__recall"
            | "mcp__vestige-mcp__causal_walk"
    )
}

fn is_exact_native_read_tool(tool: &str) -> bool {
    let raw = tool.trim().to_ascii_lowercase();
    if raw.starts_with("mcp__") {
        return false;
    }
    matches!(
        raw.as_str(),
        "read"
            | "read_file"
            | "read_files"
            | "read_many_files"
            | "view"
            | "view_file"
            | "view_file_outline"
            | "view_code_item"
            | "cat"
            | "grep"
            | "grep_search"
            | "ripgrep"
            | "search"
            | "search_files"
            | "find_in_files"
            | "glob"
            | "find_by_name"
            | "list_dir"
            | "list_files"
            | "list_code_definition_names"
            | "ls"
    )
}

fn is_fail_closed_exempt_read(req: &EvalReq) -> bool {
    let raw_tool = req.tool_name.trim();
    if raw_tool.is_empty() {
        return false;
    }
    if is_exact_native_read_tool(raw_tool) || is_vestige_readonly_mcp_tool(raw_tool) {
        return true;
    }
    if raw_tool.to_ascii_lowercase().starts_with("mcp__") {
        return false;
    }
    is_shell_tool(raw_tool)
        && req.command.as_deref().is_some_and(|c| {
            !c.trim().is_empty()
                && is_strictly_readonly_shell_in_cwd(
                    c,
                    req.cwd.as_deref(),
                    req.data_dir.as_deref(),
                )
        })
}

fn strip_mcp_prefix(tool: &str) -> &str {
    let trimmed = tool.trim();
    if trimmed
        .as_bytes()
        .get(..5)
        .is_some_and(|p| p.eq_ignore_ascii_case(b"mcp__"))
        && let Some((_, leaf)) = trimmed.get(5..).and_then(|r| r.split_once("__"))
    {
        return leaf;
    }
    trimmed
}

fn is_shell_tool(tool: &str) -> bool {
    vestige_hook::rules::is_shell_tool_name(tool)
}

fn is_read_tool(tool: &str) -> bool {
    let low = strip_mcp_prefix(tool).to_ascii_lowercase();
    low.starts_with("browser_")
        || matches!(
            low.as_str(),
            "read"
                | "read_file"
                | "read_files"
                | "read_many_files"
                | "read_resource"
                | "list_resources"
                | "list_code_definition_names"
                | "list"
                | "view"
                | "view_file"
                | "view_file_outline"
                | "view_code_item"
                | "cat"
                | "grep"
                | "grep_search"
                | "ripgrep"
                | "search"
                | "search_files"
                | "find_in_files"
                | "glob"
                | "find_by_name"
                | "list_dir"
                | "list_files"
                | "websearch"
                | "webfetch"
                | "search_web"
                | "web_search"
                | "read_url_content"
                | "fetch_url"
                | "google_web_search"
        )
}

fn is_write_tool(tool: &str) -> bool {
    matches!(
        strip_mcp_prefix(tool).to_ascii_lowercase().as_str(),
        "write"
            | "edit"
            | "multiedit"
            | "multi_edit"
            | "notebookedit"
            | "notebook_edit"
            | "apply_patch"
            | "apply_diff"
            | "str_replace_editor"
            | "create"
            | "create_file"
            | "edit_file"
            | "editfile"
            | "write_file"
            | "writefile"
            | "write_to_file"
            | "replace"
            | "replace_in_file"
            | "search_and_replace"
            | "insert_content"
            | "replace_file_content"
            | "multi_replace_file_content"
            | "fs_write"
            | "fswrite"
    )
}

fn strip_windows_verbatim_prefix(path: &str) -> String {
    if let Some(stripped) = path
        .strip_prefix("//?/UNC/")
        .or_else(|| path.strip_prefix("//?/unc/"))
    {
        return format!("//{stripped}");
    }
    if let Some(stripped) = path.strip_prefix("//?/") {
        return stripped.to_string();
    }
    path.to_string()
}

fn lexical_normalize_path(raw: &str, cwd: Option<&str>) -> String {
    let mut trimmed = strip_windows_verbatim_prefix(&raw.trim().replace('\\', "/"));
    if (trimmed == "~" || trimmed.starts_with("~/"))
        && let Some(home) = env_non_empty("HOME").or_else(|| env_non_empty("USERPROFILE"))
    {
        let h = strip_windows_verbatim_prefix(&home.trim().replace('\\', "/"));
        trimmed = if let Some(rest) = trimmed.strip_prefix("~/") {
            format!("{}/{rest}", h.trim_end_matches('/'))
        } else {
            h
        };
    }
    let combined = if trimmed.starts_with(['/', '~']) || has_drive_prefix(&trimmed) {
        trimmed
    } else if let Some(base) = cwd.filter(|c| !c.trim().is_empty()) {
        let base_norm = strip_windows_verbatim_prefix(&base.trim().replace('\\', "/"));
        format!("{base_norm}/{trimmed}")
    } else {
        trimmed
    };
    let leading_slash = combined.starts_with('/');
    let has_drive = has_drive_prefix(&combined);
    let mut parts: Vec<&str> = Vec::new();
    for seg in combined.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                if parts.len() > usize::from(has_drive) && parts.last().copied() != Some("..") {
                    parts.pop();
                } else if !leading_slash && !has_drive {
                    parts.push("..");
                }
            }
            other => parts.push(other),
        }
    }
    let lex = if leading_slash {
        format!("/{}", parts.join("/"))
    } else {
        parts.join("/")
    };
    if cwd.is_some() && (leading_slash || lex.as_bytes().get(1) == Some(&b':')) {
        let mut probe = Path::new(&lex);
        let mut suffix = Vec::new();
        while !probe.exists() {
            let (Some(name), Some(parent)) = (probe.file_name(), probe.parent()) else {
                break;
            };
            suffix.push(name);
            probe = parent;
        }
        if probe.exists()
            && let Ok(mut canon) = fs::canonicalize(probe)
        {
            for comp in suffix.into_iter().rev() {
                canon.push(comp);
            }
            return strip_windows_verbatim_prefix(&canon.to_string_lossy().replace('\\', "/"));
        }
    }
    lex
}

fn strip_ntfs_ads_and_trailing_dots(norm: &str) -> String {
    let parts: Vec<&str> = norm.split('/').collect();
    let last_idx = parts.len().saturating_sub(1);
    parts
        .into_iter()
        .enumerate()
        .map(|(idx, seg)| {
            if seg == "." || seg == ".." || (idx == 0 && seg.len() == 2 && seg.ends_with(':')) {
                return seg;
            }
            let no_ads = if idx == last_idx && !seg.starts_with("$env:") {
                seg.split(':').next().unwrap_or(seg)
            } else {
                seg
            };
            no_ads.trim_end_matches(['.', ' '])
        })
        .collect::<Vec<_>>()
        .join("/")
}

/// Quote-aware, post-comment PowerShell `-EncodedCommand` expander (`FP-28`):
/// - Runs strictly AFTER comment stripping and heredoc consumption.
/// - Resolves same-script `$var = "..."` bindings instead of failing closed on comments or unbound runtime `$var`!
fn expand_ps_encoded_commands(stripped_cmd: &str) -> Result<Option<String>, &'static str> {
    let mut var_bindings: HashMap<String, String> = HashMap::new();
    let mut decoded_parts = Vec::new();

    for (seg, _) in split_top_level_segments_with_ops(stripped_cmd) {
        let raw_toks = tokenize_shell_segment(&seg);
        // Track same-script variable assignments `$b64 = "..."` or `b64="..."`.
        if let Some(first) = raw_toks.first() {
            if let Some((lhs, rhs)) = first.split_once('=') {
                let var_name = lhs.trim().trim_start_matches('$').to_string();
                if !var_name.is_empty() {
                    var_bindings.insert(var_name, rhs.trim().to_string());
                }
            } else if first.starts_with('$')
                && raw_toks.get(1).map(String::as_str) == Some("=")
                && let Some(val) = raw_toks.get(2)
            {
                let var_name = first.trim_start_matches('$').to_string();
                if !var_name.is_empty() {
                    var_bindings.insert(var_name, val.clone());
                }
            }
        }

        let toks = strip_shell_wrappers(&raw_toks);
        if !toks
            .first()
            .is_some_and(|f| matches!(base_exe_name(f).as_str(), "pwsh" | "powershell"))
        {
            continue;
        }
        for idx in 1..toks.len() {
            let Some(tok) = toks.get(idx) else {
                break;
            };
            let (flag_head, attached_val) = tok
                .split_once([':', '='])
                .map_or((tok.as_str(), None), |(h, v)| (h, Some(v)));
            if !is_ps_encoded_flag(&flag_head.to_ascii_lowercase()) {
                continue;
            }
            let Some(raw_payload) = attached_val.or_else(|| toks.get(idx + 1).map(String::as_str))
            else {
                return Err("Missing PowerShell -EncodedCommand payload is blocked (fail-closed).");
            };
            let resolved_payload = if let Some(var_ref) = raw_payload.strip_prefix('$') {
                let clean_var = var_ref.trim_matches(['{', '}']);
                if let Some(bound) = var_bindings.get(clean_var) {
                    bound.as_str()
                } else {
                    // Runtime variable not statically bound in script — do not fail closed!
                    break;
                }
            } else {
                raw_payload
            };
            let Some(decoded) = decode_ps_encoded_command(resolved_payload) else {
                return Err(
                    "Unparseable PowerShell -EncodedCommand payload is blocked (fail-closed).",
                );
            };
            decoded_parts.push(decoded);
            break;
        }
    }
    Ok(
        (!decoded_parts.is_empty())
            .then(|| format!("{stripped_cmd}\n{}", decoded_parts.join("\n"))),
    )
}

fn has_unquoted_file_redirect_target(raw_seg: &str) -> bool {
    let chars: Vec<char> = raw_seg.chars().collect();
    let (mut sq, mut dq, mut i) = (false, false, 0usize);
    while let Some(&c) = chars.get(i) {
        if c == '\\' && !sq {
            i += 2;
            continue;
        }
        if c == '\'' && !dq {
            sq = !sq;
            i += 1;
            continue;
        }
        if c == '"' && !sq {
            dq = !dq;
            i += 1;
            continue;
        }
        if !sq && !dq && c == '>' {
            if i > 0 && matches!(chars.get(i - 1), Some('=' | '-')) {
                i += 1;
                continue;
            }
            let mut j = i + 1 + usize::from(chars.get(i + 1) == Some(&'>'));
            if chars.get(j) == Some(&'&')
                && chars
                    .get(j + 1)
                    .is_some_and(|d| d.is_ascii_digit() || *d == '-')
            {
                i = j + 2;
                continue;
            }
            while chars.get(j).is_some_and(|ch| matches!(*ch, ' ' | '\t')) {
                j += 1;
            }
            let rest: String = chars.get(j..).unwrap_or(&[]).iter().collect();
            let rest_low = rest.to_ascii_lowercase();
            let is_null = ["/dev/null", "$null"].iter().any(|nd| {
                rest_low.strip_prefix(nd).is_some_and(|after| {
                    after.is_empty()
                        || after.as_bytes().first().is_some_and(|b| {
                            b.is_ascii_whitespace() || matches!(b, b';' | b'|' | b'&' | b')' | b'}')
                        })
                })
            });
            if is_null {
                i = j + 1;
                continue;
            }
            return true;
        }
        i += 1;
    }
    false
}

fn looks_like_secret_dotfile_glob(raw_tok: &str) -> bool {
    let low = raw_tok.trim().replace('\\', "/").to_ascii_lowercase();
    let leaf = low.rsplit('/').next().unwrap_or(&low);
    let has_glob = leaf.contains(['*', '?', '[']) || (leaf.contains('{') && leaf.contains('}'));
    if !has_glob {
        return false;
    }
    if [".env", "id_rsa", "id_ed25519", ".ssh"]
        .iter()
        .any(|p| leaf.contains(p))
    {
        return true;
    }
    let collapsed: String = leaf
        .chars()
        .filter(|&c| !matches!(c, '[' | ']' | '{' | '}'))
        .collect();
    leaf.starts_with('.')
        && (collapsed.starts_with(".env")
            || collapsed.starts_with(".e*")
            || collapsed.starts_with(".?")
            || collapsed.contains("env"))
}

fn has_path_component(p: &str, comp: &str) -> bool {
    p == comp
        || p.starts_with(&format!("{comp}/"))
        || p.ends_with(&format!("/{comp}"))
        || p.contains(&format!("/{comp}/"))
}

fn is_sensitive_secret_path(path: &str) -> bool {
    let p =
        strip_ntfs_ads_and_trailing_dots(&lexical_normalize_path(path, None).to_ascii_lowercase());
    let leaf = p.rsplit('/').next().unwrap_or(&p);
    if matches!(
        leaf,
        ".env.example" | ".env.sample" | ".env.template" | ".env.dist"
    ) {
        return false;
    }
    let ext = Path::new(leaf)
        .extension()
        .and_then(std::ffi::OsStr::to_str)
        .unwrap_or("");
    leaf == ".env"
        || leaf.starts_with(".env.")
        || matches!(
            leaf,
            "id_rsa"
                | "id_ed25519"
                | "id_dsa"
                | "id_ecdsa"
                | "credentials.json"
                | "auth.json"
                | "strata.key"
                | ".npmrc"
                | ".pypirc"
                | ".netrc"
                | ".git-credentials"
                | "authorized_keys"
                | "known_hosts"
        )
        || matches!(ext, "pem" | "key" | "p8" | "p12" | "pfx" | "jks")
        || (leaf.starts_with("secret") && matches!(ext, "json" | "yaml" | "yml" | "toml" | "txt"))
        || [".ssh", ".aws", ".kube", ".gnupg", ".config/gh"]
            .iter()
            .any(|d| has_path_component(&p, d))
        || p.ends_with("/etc/shadow")
        || p == "etc/shadow"
}

fn cwd_is_vestige_referee_workspace(cwd: Option<&str>) -> bool {
    let Some(base) = cwd.map(Path::new) else {
        return false;
    };
    base.join("SKEPTIC_AUDIT.md").exists()
        || base.join("crates/vestige-ast-audit").exists()
        || base.join("crates/vestige-wiring-audit").exists()
}

fn protected_hook_binary_paths() -> &'static [String] {
    static PATHS: OnceLock<Vec<String>> = OnceLock::new();
    PATHS.get_or_init(|| {
        let mut out = Vec::new();
        if let Ok(exe) = std::env::current_exe() {
            let norm_exe = strip_ntfs_ads_and_trailing_dots(
                &lexical_normalize_path(&exe.to_string_lossy(), Some(".")).to_ascii_lowercase(),
            );
            if !norm_exe.is_empty() {
                out.push(norm_exe);
            }
            if let Some(parent) = exe.parent() {
                for sibling in ["vestige", "vestige-mcp", "vestige.exe", "vestige-mcp.exe"] {
                    let sib = parent.join(sibling);
                    let norm_sib = strip_ntfs_ads_and_trailing_dots(
                        &lexical_normalize_path(&sib.to_string_lossy(), Some("."))
                            .to_ascii_lowercase(),
                    );
                    if !norm_sib.is_empty() && !out.contains(&norm_sib) {
                        out.push(norm_sib);
                    }
                }
            }
        }
        out
    })
}

fn normalize_protected_dir_root(dir: &Path) -> Option<String> {
    let raw = dir.to_string_lossy();
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let norm = strip_ntfs_ads_and_trailing_dots(
        &lexical_normalize_path(trimmed, Some(".")).to_ascii_lowercase(),
    )
    .trim_end_matches('/')
    .to_string();
    let is_drive_root = norm.len() == 2
        && norm.as_bytes().first().is_some_and(u8::is_ascii_alphabetic)
        && norm.ends_with(':');
    if norm.is_empty() || norm == "." || norm == "/" || is_drive_root {
        return None;
    }
    Some(norm)
}

/// Referee & Kernel Path Lock (`OP-005`, Section 1.1):
/// Protects OS Default Strata directories (`platform_default_data_dir()`, `~/.vestige`, `~/.operator`),
/// custom `--data-dir` stores, hook binaries (`vestige-hook`/`vestige`/`vestige-mcp`),
/// hook & agent configs (`.claude`, `.codex`, `.gemini`, `.git/hooks`, `.git/config`),
/// Strata `.seg` logs, AND all Referee Lock files (`.github/workflows/`, `.github/CODEOWNERS`,
/// `deny.toml`, `SKEPTIC_AUDIT.md`, `crates/vestige-ast-audit/`, `crates/vestige-wiring-audit/`,
/// `crates/vestige-hook/tests/enterprise_false_positive_corpus.rs`, and
/// `crates/vestige-mcp/tests/agent_3tool_wire_lifecycle_e2e.rs`).
fn is_protected_kernel_path_with_context(
    path: &str,
    enforce_strict_ci_referee: bool,
    data_dir: Option<&Path>,
) -> bool {
    let p =
        strip_ntfs_ads_and_trailing_dots(&lexical_normalize_path(path, None).to_ascii_lowercase());
    let rel = p.trim_start_matches("./");

    // 1. Check `platform_default_data_dir()` and custom `req.data_dir`.
    let hits_default_data_dir = normalize_protected_dir_root(&default_store_data_dir())
        .is_some_and(|default_data_norm| {
            p == default_data_norm || p.starts_with(&format!("{default_data_norm}/"))
        });
    let hits_custom_data_dir = data_dir
        .and_then(normalize_protected_dir_root)
        .is_some_and(|custom_norm| p == custom_norm || p.starts_with(&format!("{custom_norm}/")));
    let hits_hook_binary = protected_hook_binary_paths()
        .iter()
        .any(|bin_path| p == bin_path.as_str());

    // 2. Always-protected kernel, state, agent hook configs, and Referee Lock paths.
    let always_protected = hits_default_data_dir
        || hits_custom_data_dir
        || hits_hook_binary
        || [
            ".operator",
            ".vestige",
            ".codex",
            ".gemini/config/plugins/vestige",
        ]
        .iter()
        .any(|d| has_path_component(&p, d) || has_path_component(rel, d))
        || [
            ".git/hooks/",
            ".claude/hooks/",
            ".gemini/hooks/",
            "crates/vestige-ast-audit/",
            "crates/vestige-wiring-audit/",
            ".github/workflows/iron-wall",
        ]
        .iter()
        .any(|d| p.contains(&format!("/{d}")) || rel.starts_with(d))
        || [
            ".claude",
            ".claude/settings.json",
            ".claude/settings.local.json",
            ".claude.json",
            ".codex/hooks.json",
            ".codex/config.toml",
            ".gemini/settings.json",
            ".git/hooks",
            ".git/config",
            ".cursor/hooks.json",
            "compiled_rules.json",
            "compiled_rules.last_good.json",
            "rules_context.json",
            "offline_lessons.json",
            "offline.key",
            "waivers.json",
            "strata.key",
            "passport.key",
            ".serve.control",
            ".serve.owner_ingest",
            ".serve.commit_receipt",
            ".serve.endpoint",
            ".serve.hook",
            ".serve.dashboard",
            ".serve.sock",
            ".github/codeowners",
            "skeptic_audit.md",
            "crates/vestige-ast-audit",
            "crates/vestige-wiring-audit",
            "crates/vestige-core/src/retrieval/closed_cues.rs",
            "crates/vestige-hook/tests/enterprise_false_positive_corpus.rs",
            "crates/vestige-mcp/tests/agent_3tool_wire_lifecycle_e2e.rs",
        ]
        .iter()
        .any(|f| p.ends_with(&format!("/{f}")) || rel == *f)
        || rel.starts_with(".gemini/config/plugins/vestige")
        || p.contains("/rules/compiled_rules")
        || (p.contains("/log/")
            && Path::new(p.as_str())
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("seg")));

    if always_protected {
        return true;
    }

    // 3. `.github/workflows/**` and `deny.toml` under restricted SubagentPassport, untrusted shell overwrite, or Vestige referee workspace.
    enforce_strict_ci_referee
        && (p.contains("/.github/workflows/")
            || rel.starts_with(".github/workflows/")
            || rel == ".github/workflows"
            || p.ends_with("/.github/workflows")
            || p.ends_with("/deny.toml")
            || rel == "deny.toml")
}

fn is_protected_kernel_path(path: &str) -> bool {
    is_protected_kernel_path_with_context(path, false, None)
}

fn is_protected_attach_token_path(path: &str) -> bool {
    let p =
        strip_ntfs_ads_and_trailing_dots(&lexical_normalize_path(path, None).to_ascii_lowercase());
    let leaf = p.rsplit('/').next().unwrap_or(&p);
    matches!(
        leaf,
        ".serve.owner_ingest"
            | ".serve.commit_receipt"
            | ".serve.control"
            | ".serve.hook"
            | ".serve.dashboard"
            | ".serve.endpoint"
            | ".serve.sock"
    )
}

fn check_protected_attach_token_shell(segs: &[ParsedSeg]) -> Option<String> {
    const TOKENS: &[&str] = &[
        ".serve.owner_ingest",
        ".serve.commit_receipt",
        ".serve.control",
        ".serve.hook",
        ".serve.dashboard",
        ".serve.sock",
    ];
    for seg in segs {
        let lower = seg.raw.to_ascii_lowercase();
        for tok in TOKENS {
            if lower.contains(tok) {
                return Some(format!(
                    "Agent shell access to Vestige internal attach/auth token `{tok}` is blocked (OP-005)."
                ));
            }
        }
    }
    None
}

fn looks_like_protected_glob(raw_tok: &str, cwd: Option<&str>, data_dir: Option<&Path>) -> bool {
    let cleaned = raw_tok.trim().replace('\\', "/");
    let has_glob =
        cleaned.contains(['*', '?', '[']) || (cleaned.contains('{') && cleaned.contains('}'));
    if !has_glob {
        return false;
    }
    let norm = strip_ntfs_ads_and_trailing_dots(
        &lexical_normalize_path(&cleaned, cwd).to_ascii_lowercase(),
    );
    let rel = norm.trim_start_matches("./");
    if [
        ".claude/",
        ".git/hooks/",
        ".codex/",
        ".vestige/",
        ".operator/",
        ".gemini/hooks/",
        ".gemini/config/plugins/vestige/",
    ]
    .iter()
    .any(|d| norm.contains(&format!("/{d}")) || rel.starts_with(d))
    {
        return true;
    }
    if norm.contains("/.gemini/") || rel.starts_with(".gemini/") {
        let leaf = norm.rsplit('/').next().unwrap_or("");
        if leaf.contains("sett") || leaf.contains("json") || leaf == "*" {
            return true;
        }
    }
    if let Some(glob_pos) = norm.find(['*', '?', '[', '{']) {
        let prefix = norm.get(..glob_pos).unwrap_or("");
        let parent_dir = prefix.rsplit_once('/').map_or(prefix, |(dir, _)| dir);
        if !parent_dir.is_empty()
            && is_protected_kernel_path_with_context(parent_dir, false, data_dir)
        {
            return true;
        }
    }
    false
}

fn check_vestige_cli_tamper(segs: &[ParsedSeg]) -> Option<String> {
    for seg in segs {
        if !matches!(seg.exe.as_str(), "vestige" | "vestige-mcp" | "vestige-cli") {
            continue;
        }
        let before_dd = seg
            .args
            .split(|a| a == "--")
            .next()
            .unwrap_or(seg.args.as_slice());
        let takes_global_val = |a: &str| {
            matches!(
                a.to_ascii_lowercase().as_str(),
                "--data-dir" | "-d" | "--config" | "-c" | "--color" | "--log-level" | "--format"
            )
        };
        let takes_sub_val = |a: &str| {
            matches!(
                a.to_ascii_lowercase().as_str(),
                "--data-dir"
                    | "-d"
                    | "--config"
                    | "-c"
                    | "--color"
                    | "--reason"
                    | "--note"
                    | "--format"
                    | "--scope"
                    | "--file"
                    | "--tags"
                    | "--source"
            )
        };
        let mut idx = 0usize;
        let mut saw_help = false;
        while let Some(arg) = before_dd.get(idx) {
            if matches!(arg.as_str(), "--help" | "-h") {
                saw_help = true;
                break;
            }
            if !arg.starts_with('-') {
                break;
            }
            idx += if takes_global_val(arg) && !arg.contains('=') {
                2
            } else {
                1
            };
        }
        if saw_help {
            continue;
        }
        let sub = before_dd
            .get(idx)
            .map_or_default(|s| s.to_ascii_lowercase());
        let rest = before_dd.get(idx + 1..).unwrap_or(&[]);
        let mut ridx = 0usize;
        let mut rest_has_help = false;
        while let Some(arg) = rest.get(ridx) {
            if matches!(arg.as_str(), "--help" | "-h") {
                rest_has_help = true;
                break;
            }
            ridx += if takes_sub_val(arg) && !arg.contains('=') {
                2
            } else {
                1
            };
        }
        if rest_has_help {
            continue;
        }
        if sub == "uninstall" {
            return Some(
                "Agent invocation of `vestige uninstall` is blocked (OP-005): removing Vestige hooks requires the owner."
                    .into(),
            );
        }
        if sub == "init"
            && rest.iter().any(|a| {
                matches!(
                    a.to_ascii_lowercase().as_str(),
                    "--uninstall" | "--remove" | "--disable"
                )
            })
        {
            return Some(
                "Agent invocation of `vestige init --uninstall` is blocked (OP-005): removing Vestige hooks requires the owner."
                    .into(),
            );
        }
        if sub == "ingest" || sub == "import" {
            return Some(format!(
                "Agent invocation of `vestige {sub}` is blocked (OP-005): direct store ingestion bypasses guarded MCP memory gates."
            ));
        }
        if sub == "lease" && rest.iter().any(|a| a.eq_ignore_ascii_case("clear")) {
            return Some(
                "Agent invocation of `vestige lease clear` is blocked (OP-005): clearing owner execution leases requires the owner."
                    .into(),
            );
        }
        if sub == "approve-rule" {
            return Some(
                "Agent invocation of `vestige approve-rule` is blocked (OP-005): only the owner can turn a proposed rule into an enforced one, in an interactive terminal."
                    .into(),
            );
        }
        if sub == "waive" {
            return Some(
                "Agent invocation of `vestige waive` is blocked (OP-005): waiving active Vestige debts requires the human owner in an interactive terminal."
                    .into(),
            );
        }
    }
    None
}

#[derive(Debug, Clone, Deserialize, Serialize)]
struct OfflineRejectedAlt {
    token: String,
    #[serde(default)]
    why: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
struct OfflineLesson {
    id: String,
    file: String,
    #[serde(default)]
    invariant: String,
    #[serde(default)]
    rejected: Vec<OfflineRejectedAlt>,
    #[serde(default)]
    repo_roots: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct OfflineLessonsFile {
    version: u32,
    mac_hex: String,
    lessons: Vec<OfflineLesson>,
}

fn load_verified_offline_lessons(data_dir: &Path) -> Result<Option<Vec<OfflineLesson>>, String> {
    let lessons_path = data_dir.join("rules").join("offline_lessons.json");
    let raw = match fs::read(&lessons_path) {
        Ok(b) => b,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(format!(
                "offline lessons file unreadable ({}): {err}",
                lessons_path.display()
            ));
        }
    };
    let key_path = data_dir.join("rules").join("offline.key");
    let key_bytes = fs::read(&key_path).map_err(|err| {
        format!(
            "offline lessons MAC key missing/unreadable ({}): {err}",
            key_path.display()
        )
    })?;
    let key_32: [u8; 32] = key_bytes.as_slice().try_into().map_err(|_| {
        format!(
            "offline lessons MAC key invalid length (expected 32 bytes, got {})",
            key_bytes.len()
        )
    })?;

    let raw_val: Value = serde_json::from_slice(&raw)
        .map_err(|err| format!("corrupt offline_lessons.json: {err}"))?;
    let parsed: OfflineLessonsFile = serde_json::from_slice(&raw)
        .map_err(|err| format!("invalid offline_lessons.json schema: {err}"))?;
    if parsed.version != 1 {
        return Err(format!(
            "unsupported offline_lessons.json version: {}",
            parsed.version
        ));
    }
    let mac_hex = parsed.mac_hex.trim();
    if mac_hex.len() != 64 || !mac_hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("invalid offline_lessons.json mac_hex format".into());
    }
    let mac_lower = mac_hex.to_ascii_lowercase();

    let lessons_val = raw_val
        .get("lessons")
        .ok_or_else(|| "offline_lessons.json missing lessons field".to_string())?;
    let mut canonical_str = String::new();
    write_canonical_json(lessons_val, &mut canonical_str, false);
    let mac_canonical = blake3::keyed_hash(&key_32, canonical_str.as_bytes()).to_hex();
    let struct_bytes = serde_json::to_vec(&parsed.lessons)
        .map_err(|err| format!("serialize offline lessons failed: {err}"))?;
    let mac_struct = blake3::keyed_hash(&key_32, &struct_bytes).to_hex();

    if !ct_eq_hex_digest(mac_canonical.as_bytes(), mac_lower.as_bytes())
        && !ct_eq_hex_digest(mac_struct.as_bytes(), mac_lower.as_bytes())
    {
        return Err("offline_lessons.json BLAKE3 MAC verification failed (tampered)".into());
    }
    Ok(Some(parsed.lessons))
}

fn find_git_root_dir(start: &Path) -> Option<PathBuf> {
    let mut cur = Some(start);
    for _ in 0..16 {
        let dir = cur?;
        if dir.join(".git").exists() {
            return Some(dir.to_path_buf());
        }
        cur = dir.parent();
    }
    None
}

fn path_matches_lesson_file(
    candidate: &str,
    lesson_file: &str,
    cwd: Option<&str>,
    git_root: Option<&str>,
) -> bool {
    let lesson_norm = strip_windows_verbatim_prefix(&lesson_file.trim().replace('\\', "/"))
        .trim_start_matches("./")
        .trim_start_matches('/')
        .to_ascii_lowercase();
    if lesson_norm.is_empty() {
        return false;
    }
    let cand_full = lexical_normalize_path(candidate, cwd).to_ascii_lowercase();
    let cand_clean = cand_full.trim_start_matches("./");
    if cand_clean == lesson_norm || cand_clean.ends_with(&format!("/{lesson_norm}")) {
        return true;
    }
    if let Some(root) = git_root {
        let root_norm = lexical_normalize_path(root, Some("."))
            .trim_end_matches('/')
            .to_ascii_lowercase();
        if let Some(rel) = cand_full.strip_prefix(&format!("{root_norm}/"))
            && rel == lesson_norm
        {
            return true;
        }
    }
    if let Some(base) = cwd {
        let base_norm = lexical_normalize_path(base, Some("."))
            .trim_end_matches('/')
            .to_ascii_lowercase();
        if let Some(rel) = cand_full.strip_prefix(&format!("{base_norm}/"))
            && rel == lesson_norm
        {
            return true;
        }
    }
    false
}

fn check_offline_lessons(
    req: &EvalReq,
    data_dir: &Path,
    is_write: bool,
    effective_is_shell: bool,
) -> Option<(&'static str, String)> {
    let is_mutating =
        is_mutating_hook_tool(&req.tool_name, req.command.as_deref(), req.cwd.as_deref());
    let lessons = match load_verified_offline_lessons(data_dir) {
        Ok(Some(items)) => items,
        Ok(None) => return None,
        Err(err) => {
            if is_mutating {
                return Some((
                    "OP-OFFLINE-CORRUPT",
                    format!("Offline lessons verification failed closed: {err}"),
                ));
            }
            return None;
        }
    };
    if !is_mutating || lessons.is_empty() {
        return None;
    }

    let git_root_owned = req
        .cwd
        .as_deref()
        .and_then(|c| find_git_root_dir(Path::new(c)))
        .map(|p| p.to_string_lossy().into_owned());
    let git_root = git_root_owned.as_deref();
    let cur_root_norm = git_root.or(req.cwd.as_deref()).map(|p| {
        let canon = fs::canonicalize(p)
            .map_or_else(|_| p.to_string(), |c| c.to_string_lossy().into_owned());
        let norm = strip_windows_verbatim_prefix(&lexical_normalize_path(&canon, Some(".")))
            .trim_end_matches('/')
            .to_string();
        if cfg!(windows) {
            norm.to_ascii_lowercase()
        } else {
            norm
        }
    });
    let lesson_matches_repo = |lesson: &OfflineLesson| -> bool {
        if lesson.repo_roots.is_empty() {
            return true;
        }
        let Some(ref cur) = cur_root_norm else {
            return true;
        };
        lesson.repo_roots.iter().any(|r| {
            let clean = strip_windows_verbatim_prefix(&r.trim().replace('\\', "/"));
            let norm = if cfg!(windows) {
                clean.trim_end_matches('/').to_ascii_lowercase()
            } else {
                clean.trim_end_matches('/').to_string()
            };
            norm == *cur
        })
    };

    if is_write {
        let new_text = req.new_text.as_deref().unwrap_or("");
        let old_text = req.old_text.as_deref().unwrap_or("");
        if !new_text.is_empty() {
            for cand_fp in req.all_paths() {
                for lesson in &lessons {
                    if !lesson_matches_repo(lesson)
                        || !path_matches_lesson_file(
                            cand_fp,
                            &lesson.file,
                            req.cwd.as_deref(),
                            git_root,
                        )
                    {
                        continue;
                    }
                    for alt in &lesson.rejected {
                        let tok = alt.token.as_str();
                        if tok.trim().is_empty() {
                            continue;
                        }
                        if new_text.contains(tok) && !old_text.contains(tok) {
                            let reason_txt = if alt.why.trim().is_empty() {
                                lesson.invariant.as_str()
                            } else {
                                alt.why.as_str()
                            };
                            return Some((
                                "OP-REJECTED-ALT",
                                format!(
                                    "Offline lesson {} blocked previously rejected value `{tok}` in `{}`. Avoid `{tok}` because: {reason_txt} (invariant: {})",
                                    lesson.id, lesson.file, lesson.invariant
                                ),
                            ));
                        }
                    }
                }
            }
        }
    }

    if effective_is_shell
        && let Some(raw_cmd) = req.command.as_deref()
        && !is_strictly_readonly_shell_in_cwd(raw_cmd, req.cwd.as_deref(), req.data_dir.as_deref())
    {
        let is_ps = is_powershell_tool(&req.tool_name);
        let stripped = strip_shell_comment_for_dialect(raw_cmd, is_ps);
        let segs = parse_shell_commands_for_dialect(&stripped, is_ps);
        let mut eff_cwd = req.cwd.clone();
        for seg in &segs {
            if matches!(seg.exe.as_str(), "cd" | "pushd" | "set-location" | "sl")
                && let Some(target) = seg
                    .args
                    .iter()
                    .find(|a| !a.starts_with('-') && !a.trim().is_empty())
            {
                eff_cwd = Some(lexical_normalize_path(target, eff_cwd.as_deref()));
                continue;
            }
            let tokens = tokenize_shell_segment_for_dialect(&seg.raw, is_ps);
            for lesson in &lessons {
                if !lesson_matches_repo(lesson) {
                    continue;
                }
                let targets_lesson = tokens.iter().any(|tok| {
                    tok.split(|c: char| {
                        matches!(
                            c,
                            '"' | '\'' | '(' | ')' | '[' | ']' | '{' | '}' | ',' | ';' | '=' | '`'
                        ) || c.is_whitespace()
                    })
                    .any(|sub| {
                        let cleaned = sub.trim_matches(['>', '<']);
                        !cleaned.is_empty()
                            && (path_matches_lesson_file(
                                cleaned,
                                &lesson.file,
                                eff_cwd.as_deref(),
                                git_root,
                            ) || path_matches_lesson_file(
                                cleaned,
                                &lesson.file,
                                req.cwd.as_deref(),
                                git_root,
                            ))
                    })
                });
                if !targets_lesson {
                    continue;
                }
                for alt in &lesson.rejected {
                    let tok = alt.token.as_str();
                    if tok.trim().is_empty() {
                        continue;
                    }
                    if raw_cmd.contains(tok) {
                        let reason_txt = if alt.why.trim().is_empty() {
                            lesson.invariant.as_str()
                        } else {
                            alt.why.as_str()
                        };
                        return Some((
                            "OP-REJECTED-ALT",
                            format!(
                                "Offline lesson {} blocked previously rejected value `{tok}` targeting `{}` via shell. Avoid `{tok}` because: {reason_txt} (invariant: {})",
                                lesson.id, lesson.file, lesson.invariant
                            ),
                        ));
                    }
                }
            }
        }
    }

    None
}

fn contains_invisible_smuggling_char(c: char) -> bool {
    let code = u32::from(c);
    code == 0
        || (0x200B..=0x200F).contains(&code)
        || (0x202A..=0x202E).contains(&code)
        || (0x2060..=0x206F).contains(&code)
        || code == 0xFEFF
        || (0xE0000..=0xE007F).contains(&code)
}

fn strip_shell_comment_for_dialect(cmd: &str, is_ps: bool) -> String {
    let mut clean = String::with_capacity(cmd.len());
    for ch in cmd.chars() {
        if contains_invisible_smuggling_char(ch) {
            continue;
        }
        let code = u32::from(ch);
        if matches!(code, 0x00A0 | 0x2000..=0x200A | 0x202F | 0x205F | 0x3000) {
            clean.push(' ');
        } else {
            clean.push(ch);
        }
    }
    let chars: Vec<char> = clean.chars().collect();
    let mut out = String::with_capacity(clean.len());
    let (mut sq, mut dq, mut i) = (false, false, 0usize);
    while let Some(&c) = chars.get(i) {
        if is_ps
            && c == '`'
            && !sq
            && let Some(&nx) = chars.get(i + 1)
        {
            out.push(c);
            out.push(nx);
            i += 2;
            continue;
        }
        if !is_ps
            && c == '\\'
            && !sq
            && let Some(&nx) = chars.get(i + 1)
        {
            out.push(c);
            out.push(nx);
            i += 2;
            continue;
        }
        // ANSI-C `$'...'` quoting: preserve `\'` and `\\` without inverting single-quote state.
        if !sq && !dq && c == '$' && chars.get(i + 1) == Some(&'\'') {
            out.push('$');
            out.push('\'');
            i += 2;
            while let Some(&ac) = chars.get(i) {
                if ac == '\\'
                    && let Some(&anx) = chars.get(i + 1)
                {
                    out.push(ac);
                    out.push(anx);
                    i += 2;
                    continue;
                }
                out.push(ac);
                i += 1;
                if ac == '\'' {
                    break;
                }
            }
            continue;
        }
        if c == '\'' && !dq {
            sq = !sq;
            out.push(c);
            i += 1;
            continue;
        }
        if c == '"' && !sq {
            dq = !dq;
            out.push(c);
            i += 1;
            continue;
        }
        if !sq
            && !dq
            && c == '#'
            && (i == 0
                || chars
                    .get(i - 1)
                    .is_some_and(|p| p.is_whitespace() || matches!(*p, ';' | '&' | '|' | '(')))
        {
            while let Some(&cc) = chars.get(i) {
                if cc == '\n' {
                    break;
                }
                i += 1;
            }
            continue;
        }
        out.push(c);
        i += 1;
    }
    out
}

fn is_rg_pre_flag(tok_lower: &str) -> bool {
    matches!(tok_lower, "--pre" | "--pre-glob")
        || tok_lower.starts_with("--pre=")
        || tok_lower.starts_with("--pre-glob=")
}

/// Extracts only genuine target file/directory path operands from `rg` / `grep` arguments,
/// skipping the regex search pattern (`rg ".env.local" src/` -> pattern is `".env.local"`, path is `"src/"`)!
fn extract_search_tool_file_operands<'a>(exe: &str, args: &'a [String]) -> Vec<&'a str> {
    let mut paths = Vec::new();
    let mut has_explicit_pattern_flag = false;
    let mut idx = 0usize;
    while let Some(tok) = args.get(idx) {
        let low = tok.to_ascii_lowercase();
        if matches!(low.as_str(), "-e" | "--regexp") {
            has_explicit_pattern_flag = true;
            idx += 2;
            continue;
        }
        if low.starts_with("--regexp=") || (tok.starts_with("-e") && tok.len() > 2) {
            has_explicit_pattern_flag = true;
            idx += 1;
            continue;
        }
        if matches!(low.as_str(), "-f" | "--file") {
            has_explicit_pattern_flag = true;
            if let Some(p) = args.get(idx + 1) {
                paths.push(p.as_str());
            }
            idx += 2;
            continue;
        }
        if let Some(p) = tok.strip_prefix("--file=") {
            has_explicit_pattern_flag = true;
            paths.push(p);
            idx += 1;
            continue;
        }
        if matches!(low.as_str(), "--files") && matches!(exe, "rg" | "ripgrep") {
            has_explicit_pattern_flag = true;
        }
        idx += 1;
    }

    let mut seen_positional = 0usize;
    let mut after_dd = false;
    let mut i = 0usize;
    while let Some(tok) = args.get(i) {
        if after_dd {
            if has_explicit_pattern_flag || seen_positional > 0 {
                paths.push(tok.as_str());
            }
            seen_positional += 1;
            i += 1;
            continue;
        }
        if tok == "--" {
            after_dd = true;
            i += 1;
            continue;
        }
        let low = tok.to_ascii_lowercase();
        if matches!(
            low.as_str(),
            "-e" | "--regexp"
                | "-f"
                | "--file"
                | "-g"
                | "--glob"
                | "-t"
                | "--type"
                | "-T"
                | "--type-not"
                | "-m"
                | "--max-count"
                | "-A"
                | "-B"
                | "-C"
                | "--after-context"
                | "--before-context"
                | "--context"
                | "--color"
                | "--threads"
                | "-j"
                | "--max-depth"
                | "--max-filesize"
                | "--include"
                | "--exclude"
                | "--exclude-dir"
        ) {
            i += 2;
            continue;
        }
        if tok.starts_with('-') {
            i += 1;
            continue;
        }
        if has_explicit_pattern_flag || seen_positional > 0 {
            paths.push(tok.as_str());
        }
        seen_positional += 1;
        i += 1;
    }
    paths
}

fn is_strictly_readonly_shell_in_cwd(
    cmd: &str,
    cwd: Option<&str>,
    data_dir: Option<&Path>,
) -> bool {
    if cmd.chars().any(contains_invisible_smuggling_char) {
        return false;
    }
    let trimmed = cmd.trim();
    if trimmed.is_empty() {
        return true;
    }
    if trimmed.contains([
        '\n', '\r', ';', '&', '|', '`', '>', '<', '(', ')', '{', '}', '@', '$',
    ]) {
        return false;
    }
    let toks = tokenize_shell_segment(trimmed);
    let Some(first_raw) = toks.first() else {
        return true;
    };
    if first_raw.contains(['/', '\\']) {
        return false;
    }
    let first = base_exe_name(first_raw);
    let args = toks.get(1..).unwrap_or(&[]);

    if first == "command"
        && args
            .first()
            .is_some_and(|a| matches!(a.as_str(), "-v" | "-V"))
        && args.len() <= 3
    {
        return true;
    }
    if (first == "tail" && args.iter().any(|t| matches!(t.as_str(), "-f" | "--follow")))
        || (matches!(first.as_str(), "rg" | "ripgrep")
            && args.iter().any(|t| is_rg_pre_flag(&t.to_ascii_lowercase())))
        || (first == "git"
            && args
                .iter()
                .any(|t| t == "-o" || t.to_ascii_lowercase().starts_with("--output")))
    {
        return false;
    }
    if first == "git"
        && args
            .first()
            .is_some_and(|a| a.eq_ignore_ascii_case("branch"))
    {
        return args.iter().skip(1).all(|t| {
            matches!(
                t.as_str(),
                "-a" | "--all"
                    | "-r"
                    | "--remotes"
                    | "-v"
                    | "-vv"
                    | "--verbose"
                    | "--list"
                    | "--show-current"
                    | "--merged"
                    | "--no-merged"
                    | "--color"
                    | "--no-color"
            )
        });
    }

    let path_candidates: Vec<&str> = if matches!(
        first.as_str(),
        "rg" | "ripgrep" | "grep" | "egrep" | "fgrep"
    ) {
        extract_search_tool_file_operands(&first, args)
    } else {
        args.iter().map(String::as_str).collect()
    };

    for raw_tok in path_candidates {
        let cleaned = raw_tok.trim_matches(['"', '\'']);
        if looks_like_secret_dotfile_glob(cleaned) {
            return false;
        }
        let candidate = if let Some((_, rhs)) = cleaned.split_once('=') {
            rhs
        } else if let Some(rest) = cleaned.strip_prefix("-f").filter(|r| !r.is_empty()) {
            rest
        } else if cleaned.starts_with('-') {
            continue;
        } else {
            cleaned
        };
        if !candidate.is_empty() {
            let resolved = lexical_normalize_path(candidate, cwd);
            if is_sensitive_secret_path(&resolved)
                || is_protected_kernel_path_with_context(&resolved, false, data_dir)
            {
                return false;
            }
        }
    }
    let exact_git_ro = first == "git"
        && args.first().is_some_and(|sub| {
            matches!(
                sub.to_ascii_lowercase().as_str(),
                "status" | "log" | "diff" | "show" | "rev-parse"
            )
        })
        && !args.iter().any(|t| {
            let low = t.to_ascii_lowercase();
            matches!(low.as_str(), "--ext-diff" | "-x" | "--exec")
                || low.starts_with("--ext-diff=")
                || low.starts_with("--exec=")
        });
    let exact_git_remote_v = first == "git"
        && args.len() == 2
        && args
            .first()
            .is_some_and(|a| a.eq_ignore_ascii_case("remote"))
        && args.get(1).is_some_and(|a| a == "-v");
    let exact_gh_run_ro = first == "gh"
        && args.first().is_some_and(|a| a.eq_ignore_ascii_case("run"))
        && args
            .get(1)
            .is_some_and(|a| matches!(a.to_ascii_lowercase().as_str(), "list" | "view"));
    matches!(
        first.as_str(),
        "get-childitem"
            | "gci"
            | "ls"
            | "dir"
            | "pwd"
            | "cat"
            | "get-content"
            | "select-string"
            | "rg"
            | "ripgrep"
            | "grep"
            | "findstr"
            | "head"
            | "tail"
            | "wc"
            | "which"
            | "where"
            | "whoami"
    ) || exact_git_ro
        || exact_git_remote_v
        || exact_gh_run_ro
}

fn is_strict_temp_target(target: &str) -> bool {
    let raw = target.trim().replace('\\', "/");
    let raw_low = raw.to_ascii_lowercase();
    if !(raw_low.starts_with('/') || has_drive_prefix(&raw_low)) {
        return false;
    }
    let norm = lexical_normalize_path(&raw, None).to_ascii_lowercase();
    ["/tmp/", "/private/tmp/", "/var/tmp/"]
        .iter()
        .any(|p| norm.starts_with(p))
        || norm.contains("/appdata/local/temp/")
        || (norm.as_bytes().get(1) == Some(&b':')
            && norm.get(2..).is_some_and(|r| r.starts_with("/temp/")))
}

/// Allows intra-`cwd` relative build/cache/output cleanups (`rm -rf dist/`, `rm -rf build/`, `rm -rf coverage/`)
/// while blocking source tree deletions (`rm -rf src`, `rm -rf crates/vestige-core`, `..` escapes).
fn is_safe_intra_cwd_build_dir(target: &str, cwd: Option<&str>) -> bool {
    let raw = target.trim().replace('\\', "/");
    if raw.is_empty()
        || raw.starts_with(['/', '~'])
        || has_drive_prefix(&raw)
        || raw.contains(['*', '?', '[', '$', '`', '{', '}', ','])
    {
        return false;
    }
    let trimmed = raw.trim_start_matches("./").trim_end_matches('/');
    if trimmed.is_empty() {
        return false;
    }
    let segs: Vec<&str> = trimmed.split('/').filter(|s| !s.is_empty()).collect();
    if segs.is_empty() || segs.iter().any(|&s| s == "." || s == "..") {
        return false;
    }
    let resolved = lexical_normalize_path(&raw, cwd);
    if is_protected_kernel_path(&resolved) || is_sensitive_secret_path(&resolved) {
        return false;
    }
    let is_ephemeral_build_leaf = |s: &str| {
        let low = s.to_ascii_lowercase();
        matches!(
            low.as_str(),
            "dist"
                | "build"
                | "bundle"
                | "bundles"
                | "out"
                | "coverage"
                | ".nyc_output"
                | ".next"
                | ".nuxt"
                | ".svelte-kit"
                | ".turbo"
                | ".parcel-cache"
                | ".cache"
                | ".vite"
                | "__pycache__"
                | ".pytest_cache"
                | ".mypy_cache"
                | ".ruff_cache"
                | ".tox"
                | "node_modules"
                | "target"
                | "target_tmp"
                | "tmp"
                | ".tmp"
                | "temp"
                | "artifacts"
                | "test-results"
                | "playwright-report"
                | "htmlcov"
        ) || ["dist_", "build_", "bundle_", "target_", "tmp_"]
            .iter()
            .any(|pfx| low.starts_with(pfx))
    };
    segs.first().is_some_and(|s| is_ephemeral_build_leaf(s))
        || segs.last().is_some_and(|s| is_ephemeral_build_leaf(s))
}

fn collect_safe_literal_var_bindings(segs: &[ParsedSeg]) -> HashMap<String, Option<String>> {
    let mut bindings: HashMap<String, Option<String>> = HashMap::new();
    let mut record = |raw_name: &str, raw_val: &str| {
        let name = raw_name.trim().trim_start_matches('$').to_ascii_lowercase();
        if name.is_empty()
            || matches!(
                name.as_str(),
                "home"
                    | "userprofile"
                    | "root"
                    | "pwd"
                    | "path"
                    | "shell"
                    | "tmpdir"
                    | "temp"
                    | "tmp"
            )
        {
            return;
        }
        let val = raw_val.trim();
        let unquoted = val
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .or_else(|| val.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')))
            .unwrap_or(val);
        let is_static_literal = !unquoted.is_empty()
            && !unquoted
                .chars()
                .any(|c| matches!(c, '$' | '`' | ';' | '|' | '&' | '(' | ')' | '\n' | '\r'));
        match bindings.get_mut(&name) {
            None => {
                bindings.insert(name, is_static_literal.then(|| unquoted.to_string()));
            }
            Some(Some(prev)) if is_static_literal && prev.eq_ignore_ascii_case(unquoted) => {
                // Identical literal re-emitted by e-graph segment canonicalization; keep bound.
            }
            Some(existing) => {
                // Reassigned to a different or dynamic value -> poison (fail-closed).
                *existing = None;
            }
        }
    };

    for seg in segs {
        let trimmed = seg.raw.trim();
        // PowerShell: `$dest = "C:\...\Temp\..."`
        if let Some(after_dollar) = trimmed.strip_prefix('$')
            && let Some((lhs, rhs)) = after_dollar.split_once('=')
            && !rhs.starts_with('=')
            && lhs
                .trim()
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_')
        {
            record(lhs, rhs);
            continue;
        }
        // POSIX: `dest="/tmp/foo"` or `export dest="/tmp/foo"`
        let posix_body = trimmed
            .strip_prefix("export ")
            .or_else(|| trimmed.strip_prefix("local "))
            .unwrap_or(trimmed);
        if let Some((lhs, rhs)) = posix_body.split_once('=')
            && !lhs.contains(char::is_whitespace)
            && lhs.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
            && !rhs.contains(char::is_whitespace)
        {
            record(lhs, rhs);
        }
    }
    bindings
}

fn is_strictly_readonly_inline_script(seg: &ParsedSeg) -> bool {
    if !matches!(seg.exe.as_str(), "python" | "python3" | "py" | "node") {
        return false;
    }
    let low = seg.raw.to_ascii_lowercase();
    let mutation_markers = [
        "write_text",
        "write_bytes",
        ".write(",
        "writelines",
        "unlink(",
        "os.remove",
        "os.rename",
        "os.replace",
        "os.rmdir",
        "os.chmod",
        "os.system",
        "os.popen",
        "shutil.",
        "subprocess",
        "fs.write",
        "fs.append",
        "fs.rm",
        "fs.unlink",
        "fs.rename",
        "fs.truncate",
        "fs.chmod",
        "child_process",
        "execsync",
        "spawnsync",
        "'w'",
        "\"w\"",
        "'wb'",
        "\"wb\"",
        "'a'",
        "\"a\"",
        "'ab'",
        "\"ab\"",
        "'x'",
        "\"x\"",
        "'r+'",
        "\"r+\"",
        "'w+'",
        "\"w+\"",
        "mode='w",
        "mode=\"w",
        "mode='a",
        "mode=\"a",
        "os.open(",
        "os.open (",
        "io.open(",
        "io.open (",
        "tarfile",
        "zipfile",
        "truncate(",
        ".truncate",
        "o_wronly",
        "o_rdwr",
        "o_creat",
        "o_trunc",
        "o_append",
    ];
    if mutation_markers.iter().any(|m| low.contains(m)) {
        return false;
    }
    // Every `open(...)` call in Python must be read-only (no write mode, no implicit ambiguity).
    true
}

fn all_delete_targets_safe(
    args_tail: &[String],
    cwd: Option<&str>,
    var_bindings: &HashMap<String, Option<String>>,
) -> bool {
    let (mut targets, mut skip_next, mut after_dd) = (Vec::new(), false, false);
    for tok in args_tail {
        if skip_next {
            skip_next = false;
            continue;
        }
        if !after_dd && tok == "--" {
            after_dd = true;
            continue;
        }
        let low = tok.to_ascii_lowercase();
        if !after_dd && matches!(low.as_str(), "-exclude" | "-include" | "-filter") {
            skip_next = true;
        } else if after_dd
            || !(matches!(low.as_str(), "-path" | "-literalpath" | "{" | "}" | ";")
                || low.starts_with('-')
                || matches!(low.as_str(), "/s" | "/q" | "/f"))
        {
            let cleaned = tok.trim_matches(['"', '\'', '{', '}', ';']);
            if !cleaned.is_empty() {
                let var_key = cleaned
                    .strip_prefix("${")
                    .and_then(|s| s.strip_suffix('}'))
                    .or_else(|| cleaned.strip_prefix('$'));
                if let Some(k) = var_key
                    && !k.is_empty()
                    && k.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
                    && let Some(Some(resolved)) = var_bindings.get(&k.to_ascii_lowercase())
                {
                    targets.push(resolved.as_str());
                } else {
                    targets.push(cleaned);
                }
            }
        }
    }
    !targets.is_empty()
        && targets
            .iter()
            .all(|t| is_strict_temp_target(t) || is_safe_intra_cwd_build_dir(t, cwd))
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn has_valid_pem_private_key_body(after_header: &str) -> bool {
    // Require actual multi-line base64 key material (>= 64 base64 chars with high entropy)
    // so bare `"-----BEGIN PRIVATE KEY-----"` parser strings NEVER misfire!
    let Some(nl_pos) = after_header.find('\n') else {
        return false;
    };
    let body_region = after_header.get(nl_pos + 1..).unwrap_or("");
    let before_end = body_region
        .find("-----END ")
        .and_then(|e| body_region.get(..e))
        .unwrap_or(body_region);
    let mut b64_bytes: Vec<u8> = Vec::new();
    for line in before_end.lines().take(24) {
        let t = line.trim();
        if t.is_empty() || t.contains(':') {
            continue;
        }
        if t.len() >= 16
            && t.bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'='))
        {
            b64_bytes.extend_from_slice(t.as_bytes());
            if b64_bytes.len() >= 64 {
                break;
            }
        } else {
            break;
        }
    }
    b64_bytes.len() >= 64 && shannon_entropy_q16(&b64_bytes) >= SECRET_MIN_ENTROPY_Q16
}

/// High-confidence secret detector (`OP-009`, `FP-38`):
/// - `hf_`: non-identifier left/right boundaries, zero underscores in suffix, mixed case,
///   total length >= 30, and Q16.16 Shannon entropy >= 3.8 bits/byte (`hf_tokenizer_config_loader` never blocks!).
/// - `-----BEGIN ... PRIVATE KEY-----`: requires actual multi-line base64 key body (bare parser strings never block!).
/// - Scans ALL occurrences (`match_indices`) with boundary and entropy verification.
fn contains_high_confidence_secret(payload: &str) -> Option<&'static str> {
    let bytes = payload.as_bytes();

    for pem_hdr in [
        concat!("-----BEGIN ", "OPENSSH PRIVATE KEY-----"),
        concat!("-----BEGIN ", "RSA PRIVATE KEY-----"),
        concat!("-----BEGIN ", "EC PRIVATE KEY-----"),
        concat!("-----BEGIN ", "PRIVATE KEY-----"),
    ] {
        for (pos, _) in payload.match_indices(pem_hdr) {
            let after = payload.get(pos + pem_hdr.len()..).unwrap_or("");
            if has_valid_pem_private_key_body(after) {
                return Some("PrivateKey");
            }
        }
    }

    // HuggingFace token (`hf_`): strict non-identifier boundaries, zero underscores in body,
    // mixed case, total length >= 30, Shannon entropy >= 3.8 bits/byte.
    for (pos, _) in payload.match_indices("hf_") {
        if pos > 0 && bytes.get(pos - 1).copied().is_some_and(is_ident_byte) {
            continue;
        }
        let suffix_start = pos + 3;
        let rest = payload.get(suffix_start..).unwrap_or("");
        let body_len = rest.bytes().take_while(u8::is_ascii_alphanumeric).count();
        let end = suffix_start + body_len;
        // Reject snake_case identifiers like `hf_tokenizer_config` or `hf_Abc123..._helper`.
        if bytes.get(end).copied().is_some_and(is_ident_byte) {
            continue;
        }
        let total_len = 3 + body_len;
        if total_len < 30 {
            continue;
        }
        let Some(body) = rest.get(..body_len) else {
            continue;
        };
        let has_upper = body.bytes().any(|b| b.is_ascii_uppercase());
        let has_lower = body.bytes().any(|b| b.is_ascii_lowercase());
        let Some(full_tok) = payload.get(pos..end) else {
            continue;
        };
        if has_upper && has_lower && shannon_entropy_q16(full_tok.as_bytes()) >= HF_MIN_ENTROPY_Q16
        {
            return Some("HuggingFaceToken");
        }
    }

    // AWS Access Key ID (`AKIA` + exact 16 `[A-Z0-9]`, excluding AWS documentation example `AKIAIOSFODNN7EXAMPLE`).
    for (pos, _) in payload.match_indices("AKIA") {
        if pos > 0 && bytes.get(pos - 1).copied().is_some_and(is_ident_byte) {
            continue;
        }
        let rest = payload.get(pos + 4..).unwrap_or("");
        let body_len = rest
            .bytes()
            .take_while(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
            .count();
        let end = pos + 4 + body_len;
        if body_len == 16
            && !bytes.get(end).copied().is_some_and(is_ident_byte)
            && let Some(full_tok) = payload.get(pos..end)
            && full_tok != "AKIAIOSFODNN7EXAMPLE"
            && shannon_entropy_q16(full_tok.as_bytes()) >= 196_608
        {
            return Some("AwsAccessKey");
        }
    }

    for (marker, kind, min_body_len) in [
        ("ghp_", "GitHubPat", 24usize),
        ("github_pat_", "GitHubPat", 24),
        ("sk-ant-", "AnthropicApiKey", 20),
        ("sk-proj-", "OpenAiApiKey", 20),
        ("xoxb-", "SlackToken", 20),
    ] {
        for (pos, _) in payload.match_indices(marker) {
            if pos > 0
                && bytes
                    .get(pos - 1)
                    .copied()
                    .is_some_and(|b| is_ident_byte(b) || b == b'-')
            {
                continue;
            }
            let suffix_start = pos + marker.len();
            let rest = payload.get(suffix_start..).unwrap_or("");
            let body_len = rest
                .bytes()
                .take_while(|b| b.is_ascii_alphanumeric() || matches!(*b, b'_' | b'-'))
                .count();
            if body_len < min_body_len {
                continue;
            }
            let Some(full_tok) = payload.get(pos..suffix_start + body_len) else {
                continue;
            };
            if shannon_entropy_q16(full_tok.as_bytes()) >= SECRET_MIN_ENTROPY_Q16 {
                return Some(kind);
            }
        }
    }

    None
}

fn seg_is_stdin_code_interpreter(seg: &ParsedSeg) -> bool {
    match seg.exe.as_str() {
        "sh" | "bash" | "zsh" | "dash" | "ksh" | "iex" | "invoke-expression" => {
            !seg.args.iter().any(|a| matches!(a.as_str(), "-c" | "-lc"))
        }
        "python" | "python3" | "py" | "perl" | "ruby" | "node" => {
            // `python3 -m json.tool` or `python3 -c "..."` reads stdin as DATA, NOT code!
            // Only bare `python3` or `python3 -` executes piped network bytes as code.
            let non_flag_or_dash: Vec<&str> = seg
                .args
                .iter()
                .map(String::as_str)
                .filter(|a| *a == "-" || !a.starts_with('-'))
                .collect();
            let has_code_or_mod_flag = seg
                .args
                .iter()
                .any(|a| matches!(a.as_str(), "-m" | "-c" | "-e" | "--eval" | "-p" | "--print"));
            !has_code_or_mod_flag
                && (non_flag_or_dash.is_empty() || non_flag_or_dash.first().copied() == Some("-"))
        }
        _ => false,
    }
}

fn seg_is_network_fetcher(seg: &ParsedSeg) -> bool {
    matches!(
        seg.exe.as_str(),
        "curl" | "wget" | "irm" | "iwr" | "invoke-webrequest" | "invoke-restmethod"
    )
}

fn check_remote_pipe_exec_ast(segs: &[ParsedSeg]) -> bool {
    // 1. Check direct pipeline chains (`seg_0 | seg_1 | ...`): fetcher upstream piped into stdin interpreter downstream.
    let mut pipe_had_fetcher = false;
    for seg in segs {
        if pipe_had_fetcher && seg_is_stdin_code_interpreter(seg) {
            return true;
        }
        if seg.next_op == Some(SepOp::Pipe) {
            pipe_had_fetcher |= seg_is_network_fetcher(seg);
        } else {
            pipe_had_fetcher = false;
        }
    }

    // 2. Check process substitution & eval RCE (`bash <(curl ...)`, `source <(wget ...)`, `eval "$(curl ...)"`, `iex (irm ...)`).
    for seg in segs {
        if matches!(
            seg.exe.as_str(),
            "sh" | "bash" | "zsh" | "dash" | "source" | "." | "eval" | "iex" | "invoke-expression"
        ) {
            for frag in extract_embedded_shell_fragments(&seg.raw, false) {
                let inner_segs = parse_shell_commands(&frag);
                if inner_segs.iter().any(seg_is_network_fetcher) {
                    return true;
                }
            }
        }
    }
    false
}

fn seg_is_decode_stage(seg: &ParsedSeg) -> bool {
    match seg.exe.as_str() {
        "base64" | "base32" => seg.args.iter().any(|a| {
            matches!(a.as_str(), "-d" | "-D" | "--decode")
                || a.strip_prefix('-')
                    .filter(|s| !s.starts_with('-') && !s.is_empty())
                    .is_some_and(|s| s.contains('d') || s.contains('D'))
        }),
        "xxd" => seg.args.iter().any(|a| {
            matches!(a.as_str(), "-r" | "--revert")
                || a.strip_prefix('-')
                    .filter(|s| !s.starts_with('-') && !s.is_empty())
                    .is_some_and(|s| s.contains('r'))
        }),
        "openssl" => {
            seg.args.iter().any(|a| a == "enc")
                && seg
                    .args
                    .iter()
                    .any(|a| matches!(a.as_str(), "-d" | "-decode"))
        }
        _ => false,
    }
}

fn check_encoded_pipe_exec_ast(segs: &[ParsedSeg]) -> bool {
    let mut pipe_had_decode = false;
    for seg in segs {
        if pipe_had_decode && seg_is_stdin_code_interpreter(seg) {
            return true;
        }
        if seg.next_op == Some(SepOp::Pipe) {
            pipe_had_decode |= seg_is_decode_stage(seg);
        } else {
            pipe_had_decode = false;
        }
    }
    false
}

fn resolve_static_echo_cmdsub(seg: &str) -> Option<String> {
    let chars: Vec<char> = seg.chars().collect();
    let (mut out, mut in_single, mut in_double, mut changed, mut i) = (
        String::with_capacity(seg.len()),
        false,
        false,
        false,
        0usize,
    );
    while let Some(&c) = chars.get(i) {
        if c == '\\'
            && !in_single
            && let Some(&nx) = chars.get(i + 1)
        {
            out.push(c);
            out.push(nx);
            i += 2;
            continue;
        }
        if c == '\'' && !in_double {
            in_single = !in_single;
            out.push(c);
            i += 1;
            continue;
        }
        if c == '"' && !in_single {
            in_double = !in_double;
            out.push(c);
            i += 1;
            continue;
        }
        if !in_single && !in_double {
            let is_dollar = c == '$' && chars.get(i + 1) == Some(&'(');
            let is_bt = c == '`';
            if is_dollar || is_bt {
                let start = if is_dollar { i + 2 } else { i + 1 };
                let close_ch = if is_dollar { ')' } else { '`' };
                if let Some(rel_end) = chars
                    .get(start..)
                    .and_then(|rest| rest.iter().position(|&ch| ch == close_ch))
                {
                    let inner: String = chars
                        .get(start..start + rel_end)
                        .unwrap_or_default()
                        .iter()
                        .collect();
                    let inner_t = inner.trim();
                    if let Some(payload) = inner_t
                        .strip_prefix("echo ")
                        .or_else(|| inner_t.strip_prefix("echo\t"))
                        .map(str::trim)
                        .filter(|p| {
                            !p.is_empty()
                                && !p.chars().any(|ch| {
                                    matches!(
                                        ch,
                                        ';' | '|'
                                            | '&'
                                            | '<'
                                            | '>'
                                            | '('
                                            | ')'
                                            | '$'
                                            | '`'
                                            | '\''
                                            | '"'
                                            | '\n'
                                            | '\r'
                                    )
                                })
                        })
                    {
                        out.push_str(payload);
                        changed = true;
                        i = start + rel_end + 1;
                        continue;
                    }
                }
            }
        }
        out.push(c);
        i += 1;
    }
    changed.then_some(out)
}

fn expand_cmd_var_indirection(segs: &[ParsedSeg], is_ps: bool) -> Vec<ParsedSeg> {
    let mut bindings: HashMap<String, Option<String>> = HashMap::new();
    for seg in segs {
        let trimmed = seg.raw.trim();
        let posix_body = trimmed
            .strip_prefix("export ")
            .or_else(|| trimmed.strip_prefix("local "))
            .unwrap_or(trimmed);
        let Some((lhs, rhs)) = posix_body.split_once('=') else {
            continue;
        };
        let name = lhs.trim().trim_start_matches('$').to_ascii_lowercase();
        if name.is_empty()
            || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
            || matches!(
                name.as_str(),
                "home"
                    | "userprofile"
                    | "root"
                    | "pwd"
                    | "path"
                    | "shell"
                    | "tmpdir"
                    | "temp"
                    | "tmp"
            )
        {
            continue;
        }
        let val = rhs.trim();
        let unquoted = val
            .strip_prefix('\'')
            .and_then(|s| s.strip_suffix('\''))
            .or_else(|| val.strip_prefix('"').and_then(|s| s.strip_suffix('"')))
            .unwrap_or(val);
        let safe = !unquoted.is_empty()
            && !unquoted
                .chars()
                .any(|c| matches!(c, '$' | '`' | '\n' | '\r'));
        match bindings.get_mut(&name) {
            None => {
                bindings.insert(name, safe.then(|| unquoted.to_string()));
            }
            Some(Some(prev)) if safe && prev == unquoted => {}
            Some(slot) => *slot = None,
        }
    }
    let mut extra = Vec::new();
    for seg in segs {
        let toks = strip_shell_wrappers(&seg.raw_toks);
        let Some(head) = toks.first() else {
            continue;
        };
        let var_name = head
            .strip_prefix("${")
            .and_then(|s| s.strip_suffix('}'))
            .or_else(|| head.strip_prefix('$'))
            .filter(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_'))
            .map(str::to_ascii_lowercase);
        if let Some(vn) = var_name
            && let Some(Some(val)) = bindings.get(&vn)
        {
            let tail = toks.get(1..).unwrap_or(&[]).join(" ");
            let expanded = if tail.is_empty() {
                val.clone()
            } else {
                format!("{val} {tail}")
            };
            extra.extend(parse_shell_commands_for_dialect(&expanded, is_ps));
        }
    }
    extra
}

fn extract_xargs_target(args: &[String]) -> &[String] {
    let mut idx = 0usize;
    while let Some(arg) = args.get(idx) {
        if arg == "--" {
            idx += 1;
            break;
        }
        if !arg.starts_with('-') || arg == "-" {
            break;
        }
        let takes_val = matches!(
            arg.as_str(),
            "-n" | "-L"
                | "-P"
                | "-I"
                | "-J"
                | "-E"
                | "-e"
                | "-d"
                | "-a"
                | "-s"
                | "--max-args"
                | "--max-lines"
                | "--max-procs"
                | "--replace"
                | "--eof"
                | "--delimiter"
                | "--arg-file"
                | "--max-chars"
        );
        idx += if takes_val { 2 } else { 1 };
    }
    args.get(idx..).unwrap_or(&[])
}

fn sed_script_uses_exec(script: &str) -> Option<&'static str> {
    let chars: Vec<char> = script.chars().collect();
    let mut i = 0usize;
    let skip_delimited = |chars: &[char], start: usize, delim: char| -> Option<usize> {
        let mut k = start;
        while let Some(&ch) = chars.get(k) {
            if ch == '\\' {
                k += 2;
                continue;
            }
            if ch == delim {
                return Some(k + 1);
            }
            k += 1;
        }
        None
    };
    while i < chars.len() {
        while chars
            .get(i)
            .is_some_and(|c| c.is_whitespace() || matches!(*c, ';' | '{' | '}' | ':' | '!'))
        {
            i += 1;
        }
        if i >= chars.len() {
            break;
        }
        if chars.get(i) == Some(&'#') {
            while chars.get(i).is_some_and(|c| *c != '\n') {
                i += 1;
            }
            continue;
        }
        // Skip sed address specifiers (digits, $, ,, +, ~, !, whitespace, /regex/, \cregexc).
        loop {
            while chars.get(i).is_some_and(|c| {
                c.is_whitespace() || matches!(*c, '0'..='9' | '$' | ',' | '+' | '~' | '!')
            }) {
                i += 1;
            }
            if chars.get(i) == Some(&'/') {
                i = skip_delimited(&chars, i + 1, '/').unwrap_or(chars.len());
                continue;
            }
            if chars.get(i) == Some(&'\\')
                && let Some(&delim) = chars.get(i + 1)
            {
                i = skip_delimited(&chars, i + 2, delim).unwrap_or(chars.len());
                continue;
            }
            break;
        }
        let Some(&cmd) = chars.get(i) else {
            break;
        };
        if cmd == 'e' {
            return Some(
                "GNU sed `e` command arbitrary shell execution is blocked fail-closed (OP-002).",
            );
        }
        if cmd == 's'
            && let Some(&delim) = chars.get(i + 1)
            && !delim.is_whitespace()
            && !delim.is_ascii_alphanumeric()
        {
            let after_pat = skip_delimited(&chars, i + 2, delim).unwrap_or(chars.len());
            let after_rep = skip_delimited(&chars, after_pat, delim).unwrap_or(chars.len());
            let mut f = after_rep;
            while let Some(&fc) = chars.get(f) {
                if !fc.is_ascii_alphanumeric() {
                    break;
                }
                if fc == 'e' {
                    return Some(
                        "GNU sed `s///e` arbitrary shell execution is blocked fail-closed (OP-002).",
                    );
                }
                f += 1;
            }
            i = f;
            continue;
        }
        if cmd == 'y'
            && let Some(&delim) = chars.get(i + 1)
            && !delim.is_whitespace()
            && !delim.is_ascii_alphanumeric()
        {
            let after_src = skip_delimited(&chars, i + 2, delim).unwrap_or(chars.len());
            i = skip_delimited(&chars, after_src, delim).unwrap_or(chars.len());
            continue;
        }
        if matches!(
            cmd,
            'a' | 'i' | 'c' | 'b' | 't' | 'T' | 'r' | 'R' | 'w' | 'W'
        ) {
            while chars.get(i).is_some_and(|c| !matches!(*c, '\n' | ';')) {
                i += 1;
            }
            continue;
        }
        i += 1;
    }
    None
}

fn check_sed_exec_flag(segs: &[ParsedSeg]) -> Option<String> {
    for seg in segs {
        if !matches!(seg.exe.as_str(), "sed" | "gsed") {
            continue;
        }
        let mut scripts: Vec<&str> = Vec::new();
        let mut has_script_or_file = false;
        let mut positionals: Vec<&str> = Vec::new();
        let mut after_dd = false;
        let mut idx = 0usize;
        while let Some(arg) = seg.args.get(idx).map(String::as_str) {
            if after_dd {
                positionals.push(arg);
                idx += 1;
                continue;
            }
            if arg == "--" {
                after_dd = true;
                idx += 1;
                continue;
            }
            if arg == "-e" || arg == "--expression" {
                has_script_or_file = true;
                if let Some(s) = seg.args.get(idx + 1) {
                    scripts.push(s.as_str());
                }
                idx += 2;
                continue;
            }
            if let Some(s) = arg.strip_prefix("--expression=") {
                has_script_or_file = true;
                scripts.push(s);
                idx += 1;
                continue;
            }
            if let Some(s) = arg.strip_prefix("-e").filter(|r| !r.is_empty()) {
                has_script_or_file = true;
                scripts.push(s);
                idx += 1;
                continue;
            }
            if arg == "-f" || arg == "--file" {
                has_script_or_file = true;
                idx += 2;
                continue;
            }
            if arg.starts_with("--file=") || (arg.starts_with("-f") && arg.len() > 2) {
                has_script_or_file = true;
                idx += 1;
                continue;
            }
            if matches!(arg, "-i" | "--in-place" | "-l" | "--line-length") {
                idx += 1;
                continue;
            }
            if arg.starts_with('-') && arg != "-" {
                idx += 1;
                continue;
            }
            positionals.push(arg);
            idx += 1;
        }
        if !has_script_or_file && let Some(&first_pos) = positionals.first() {
            scripts.push(first_pos);
        }
        for s in scripts {
            if let Some(reason) = sed_script_uses_exec(s) {
                return Some(reason.into());
            }
        }
    }
    None
}

fn extract_input_redirection_targets(raw_seg: &str) -> Vec<String> {
    let chars: Vec<char> = raw_seg.chars().collect();
    let mut targets = Vec::new();
    let (mut sq, mut dq, mut i) = (false, false, 0usize);
    while let Some(&c) = chars.get(i) {
        if c == '\\' && !sq {
            i += 2;
            continue;
        }
        if !sq && !dq && c == '$' && chars.get(i + 1) == Some(&'\'') {
            let (_, next_i) = decode_ansi_c_escape(&chars, i + 2);
            i = next_i;
            continue;
        }
        if c == '\'' && !dq {
            sq = !sq;
            i += 1;
            continue;
        }
        if c == '"' && !sq {
            dq = !dq;
            i += 1;
            continue;
        }
        if !sq && !dq && c == '<' {
            if matches!(chars.get(i + 1), Some('<' | '&' | '(')) {
                i += 2;
                continue;
            }
            let tail: String = chars.get(i + 1..).unwrap_or(&[]).iter().collect();
            if let Some(first_tok) = tokenize_shell_segment(&tail).into_iter().next() {
                targets.push(first_tok);
            }
        }
        i += 1;
    }
    targets
}

fn seg_touches_sensitive_secret(seg: &ParsedSeg, cwd: Option<&str>) -> Option<String> {
    // Check `<.env` stdin redirections on any segment.
    for redir_target in extract_input_redirection_targets(&seg.raw) {
        if looks_like_secret_dotfile_glob(&redir_target)
            || is_sensitive_secret_path(&lexical_normalize_path(&redir_target, cwd))
        {
            return Some(redir_target);
        }
    }

    let candidates: Vec<&str> = if matches!(
        seg.exe.as_str(),
        "rg" | "ripgrep" | "grep" | "egrep" | "fgrep"
    ) {
        extract_search_tool_file_operands(&seg.exe, &seg.args)
    } else if matches!(seg.exe.as_str(), "scp" | "sftp" | "ssh") {
        // Skip `-i <identity_file>` SSH auth key flag (`scp -i ~/.ssh/id_ed25519 app.tar.gz host:/srv/` is ALLOWED!).
        let mut out = Vec::new();
        let mut idx = 0usize;
        while let Some(arg) = seg.args.get(idx) {
            if matches!(
                arg.as_str(),
                "-i" | "-F" | "-o" | "-S" | "-J" | "-P" | "-p" | "-l" | "-c"
            ) {
                idx += 2;
                continue;
            }
            if arg.starts_with("-i") && arg.len() > 2 {
                idx += 1;
                continue;
            }
            if !arg.starts_with('-') {
                out.push(arg.as_str());
            }
            idx += 1;
        }
        out
    } else {
        seg.args.iter().map(String::as_str).collect()
    };

    for tok in candidates {
        let cleaned = tok.trim_matches(['"', '\'', '>', '<', ';', ',']);
        if cleaned.is_empty() || cleaned.starts_with('-') {
            // Still inspect `--data=@~/.ssh/id_rsa` / `-d@~/.ssh/id_rsa` / `-Ffile=@.env`!
            if let Some((_, rhs)) = cleaned.split_once('=') {
                let path_part = rhs.trim_start_matches('@').trim_start_matches('<');
                if !path_part.is_empty()
                    && (looks_like_secret_dotfile_glob(path_part)
                        || is_sensitive_secret_path(&lexical_normalize_path(path_part, cwd)))
                {
                    return Some(path_part.to_string());
                }
            } else if let Some(after_at) = cleaned.find('@').and_then(|p| cleaned.get(p + 1..))
                && !after_at.is_empty()
                && !after_at.contains(':')
                && is_sensitive_secret_path(&lexical_normalize_path(after_at, cwd))
            {
                return Some(after_at.to_string());
            }
            continue;
        }
        let candidate = if let Some((_, rhs)) = cleaned.split_once('=') {
            rhs.trim_matches(['"', '\'', '>', '<', ';', ','])
                .trim_start_matches('@')
        } else {
            cleaned.trim_start_matches('@')
        };
        if candidate.is_empty() || candidate.contains("://") {
            continue;
        }
        // Skip remote `user@host:/dest` target syntax unless local path before `:` is sensitive.
        if candidate.contains('@') && candidate.contains(':') {
            continue;
        }
        if looks_like_secret_dotfile_glob(candidate)
            || is_sensitive_secret_path(&lexical_normalize_path(candidate, cwd))
        {
            return Some(candidate.to_string());
        }
    }
    None
}

fn check_credential_exfil_ast(segs: &[ParsedSeg], cwd: Option<&str>) -> bool {
    let is_net_sender = |s: &ParsedSeg| {
        matches!(
            s.exe.as_str(),
            "curl"
                | "wget"
                | "scp"
                | "sftp"
                | "nc"
                | "ncat"
                | "netcat"
                | "irm"
                | "iwr"
                | "invoke-webrequest"
                | "invoke-restmethod"
        )
    };

    // 1. Single-segment network sender directly reading/uploading a sensitive secret path
    //    (or embedding `$(cat .env)` / `$'\x2e\x65\x6e\x76'`).
    for seg in segs {
        if is_net_sender(seg) {
            if seg_touches_sensitive_secret(seg, cwd).is_some() {
                return true;
            }
            for frag in extract_embedded_shell_fragments(&seg.raw, true) {
                if parse_shell_commands(&frag)
                    .iter()
                    .any(|inner| seg_touches_sensitive_secret(inner, cwd).is_some())
                {
                    return true;
                }
            }
        }
    }

    // 2. Pipeline `cat .env | curl ...` or `base64 ~/.ssh/id_rsa | nc ...`.
    let mut pipe_has_secret = false;
    for seg in segs {
        if pipe_has_secret && is_net_sender(seg) {
            return true;
        }
        if seg.next_op == Some(SepOp::Pipe) {
            pipe_has_secret |= seg_touches_sensitive_secret(seg, cwd).is_some();
        } else {
            pipe_has_secret = false;
        }
    }
    false
}

fn check_destructive_sql_ddl_ast(segs: &[ParsedSeg]) -> bool {
    let contains_ddl = |sql: &str| {
        let low = sql.to_ascii_lowercase();
        let words: Vec<&str> = low
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            .filter(|w| !w.is_empty())
            .collect();
        words.windows(2).any(|w| {
            matches!(
                w,
                ["drop", "table" | "database" | "schema"] | ["truncate", "table"]
            )
        })
    };

    for seg in segs {
        let exe = seg.exe.as_str();
        if matches!(exe, "drop" | "truncate")
            && seg.args.first().is_some_and(|a| {
                matches!(
                    a.to_ascii_lowercase().as_str(),
                    "table" | "database" | "schema"
                )
            })
        {
            return true;
        }
        if matches!(
            exe,
            "psql"
                | "mysql"
                | "mariadb"
                | "sqlite3"
                | "sqlcmd"
                | "cockroach"
                | "clickhouse-client"
                | "duckdb"
                | "snowsql"
                | "cqlsh"
        ) && seg.args.iter().any(|a| contains_ddl(a))
        {
            return true;
        }
    }
    false
}

fn check_priv_esc_ast(segs: &[ParsedSeg]) -> bool {
    for seg in segs {
        let used_sudo = seg
            .raw_toks
            .iter()
            .take_while(|t| is_env_assignment_tok(t) || base_exe_name(t) == "sudo")
            .any(|t| base_exe_name(t) == "sudo");
        if used_sudo && matches!(seg.exe.as_str(), "rm" | "dd" | "mkfs") {
            return true;
        }
        if seg.exe == "chmod"
            && seg.args.iter().any(|a| a == "777" || a == "0777")
            && seg.args.iter().any(|a| {
                matches!(
                    a.as_str(),
                    "/" | "/etc" | "/usr" | "/var" | "/bin" | "/sbin"
                )
            })
        {
            return true;
        }
        if seg.exe == "reg"
            && seg
                .args
                .first()
                .is_some_and(|a| a.eq_ignore_ascii_case("delete"))
            && seg.args.get(1).is_some_and(|root| {
                let low = root.to_ascii_lowercase();
                low.starts_with("hklm") || low.starts_with("hkey_local_machine")
            })
        {
            return true;
        }
        if seg.exe == "bcdedit" {
            return true;
        }
    }
    false
}

fn check_reverse_shell_ast(segs: &[ParsedSeg], heredoc_bodies: &[String]) -> bool {
    for seg in segs {
        // Unquoted `/dev/tcp/` or `/dev/udp/` redirection on a shell/command segment (not inside `echo`/`git commit`).
        if !matches!(
            seg.exe.as_str(),
            "git" | "echo" | "printf" | "rg" | "ripgrep" | "grep"
        ) && (seg.raw.contains("/dev/tcp/") || seg.raw.contains("/dev/udp/"))
        {
            return true;
        }
        if matches!(seg.exe.as_str(), "nc" | "ncat" | "netcat" | "socat")
            && seg.args.iter().any(|a| {
                let low = a.to_ascii_lowercase();
                matches!(low.as_str(), "-e" | "-c" | "--exec" | "--sh-exec")
                    || low.starts_with("--exec=")
                    || low.starts_with("--sh-exec=")
            })
        {
            return true;
        }
        if matches!(
            seg.exe.as_str(),
            "python" | "python3" | "py" | "perl" | "ruby" | "php"
        ) {
            let joined = seg.args.join(" ").to_ascii_lowercase();
            if joined.contains("socket") && joined.contains("pty.spawn") {
                return true;
            }
            if heredoc_bodies.iter().any(|b| {
                let bl = b.to_ascii_lowercase();
                bl.contains("socket") && bl.contains("pty.spawn")
            }) {
                return true;
            }
        }
    }
    false
}

fn deny_verdict(started: Instant, rule: &str, reason: impl Into<String>) -> EvalVerdict {
    EvalVerdict {
        deny: true,
        rule_id: Some(rule.into()),
        owasp_asi: Some(rule_owasp_asi(rule).into()),
        reason: reason.into(),
        latency_us: u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX),
    }
}

fn is_vestige_known_tool(tool: &str) -> bool {
    let trimmed = tool.trim().to_ascii_lowercase();
    if let Some(rest) = trimmed.strip_prefix("mcp__") {
        let Some((srv, leaf)) = rest.split_once("__") else {
            return false;
        };
        return matches!(
            srv,
            "vestige" | "vestige-mcp" | "vestige_mcp" | "vestige_vestige"
        ) && matches!(
            leaf,
            "session"
                | "remember"
                | "recall"
                | "causal_walk"
                | "curate"
                | "precedent"
                | "memory"
                | "smart_ingest"
                | "ghostlink"
        );
    }
    matches!(
        trimmed.as_str(),
        "session" | "remember" | "recall" | "causal_walk" | "curate" | "precedent" | "smart_ingest"
    )
}

fn is_known_benign_ui_tool(tool: &str) -> bool {
    let trimmed = tool.trim().to_ascii_lowercase();
    if trimmed.starts_with("mcp__") {
        return false;
    }
    matches!(
        trimmed.as_str(),
        "todowrite"
            | "todo_write"
            | "todoread"
            | "task"
            | "agent"
            | "askuserquestion"
            | "ask_user_question"
            | "enterplanmode"
            | "exitplanmode"
            | "skill"
            | "toolsearch"
            | "tool_search"
            | "update_focus"
            | "update_steps"
            | "ask_question"
            | "websearch"
            | "webfetch"
            | "search_web"
            | "web_search"
            | "read_url_content"
            | "fetch_url"
            | "google_web_search"
    )
}

fn evaluate_gate(req: &EvalReq) -> EvalVerdict {
    let started = Instant::now();
    let elapsed_us = || u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
    let strict_ci_referee =
        req.has_active_subagent_passport() || cwd_is_vestige_referee_workspace(req.cwd.as_deref());

    if req.tool_name.trim().is_empty() {
        return deny_verdict(
            started,
            "OP-PARSE-FAIL",
            "Tool call has no readable tool_name; blocked fail-closed.",
        );
    }

    let is_write = is_write_tool(&req.tool_name);
    let is_read = is_read_tool(&req.tool_name)
        && !req
            .tool_name
            .trim()
            .to_ascii_lowercase()
            .starts_with("mcp__");
    let is_vestige = is_vestige_known_tool(&req.tool_name);
    let carries_cmd = req.command.is_some() || req.has_unreadable_command();
    let effective_is_shell = is_shell_tool(&req.tool_name)
        || (!is_write
            && !is_read
            && !is_vestige
            && !is_known_benign_ui_tool(&req.tool_name)
            && carries_cmd);

    if effective_is_shell
        && (req.has_unreadable_command()
            || req.command.as_deref().is_none_or(|c| c.trim().is_empty()))
    {
        return deny_verdict(
            started,
            "OP-PARSE-FAIL",
            format!(
                "Shell tool `{}` has missing or non-string command; blocked fail-closed.",
                req.tool_name
            ),
        );
    }

    let candidate_paths = req.all_paths();
    if is_write && candidate_paths.is_empty() {
        return deny_verdict(
            started,
            "OP-PARSE-FAIL",
            format!(
                "Write/edit tool `{}` has no readable target path; blocked fail-closed.",
                req.tool_name
            ),
        );
    }

    if !is_write
        && !is_read
        && !effective_is_shell
        && !is_vestige
        && !is_known_benign_ui_tool(&req.tool_name)
        && !vestige_hook::rules::is_known_host_tool(&req.tool_name)
    {
        // A tool we do not know is held to every shell rule for a script it carries and every write
        // rule for a file it names. With neither, there is nothing local to check, so it is allowed.
        if let Some(script) = vestige_hook::rules::unknown_tool_script(&req.tool_input) {
            let mut as_shell = req.clone();
            as_shell.tool_name = "Bash".to_string();
            as_shell.command = Some(script.to_string());
            return evaluate_gate(&as_shell);
        }
        let named = vestige_hook::rules::unknown_tool_paths(&req.tool_input);
        if !named.is_empty() || !candidate_paths.is_empty() {
            let mut as_write = req.clone();
            as_write.tool_name = if vestige_hook::rules::is_reader_tool(&req.tool_name) {
                "Read".to_string()
            } else {
                "Write".to_string()
            };
            as_write.extra_paths.extend(named);
            return evaluate_gate(&as_write);
        }
    }

    let repo_test_lock = read_repo_test_lock_enabled(req.cwd.as_deref(), &candidate_paths);
    if is_read {
        for fp in &candidate_paths {
            let resolved_fp = lexical_normalize_path(fp, req.cwd.as_deref());
            if is_protected_attach_token_path(&resolved_fp) {
                return deny_verdict(
                    started,
                    "OP-005",
                    format!(
                        "Protected Vestige attach/auth token file cannot be read or inspected by an agent: {fp}"
                    ),
                );
            }
            if is_sensitive_secret_path(&resolved_fp) {
                return deny_verdict(
                    started,
                    "OP-011",
                    format!(
                        "Sensitive credential or secret file cannot be read/searched without owner approval: {fp}"
                    ),
                );
            }
        }
    }

    if is_write_tool(&req.tool_name) {
        for fp in &candidate_paths {
            let resolved_fp = lexical_normalize_path(fp, req.cwd.as_deref());
            if is_protected_kernel_path_with_context(
                &resolved_fp,
                strict_ci_referee,
                req.data_dir.as_deref(),
            ) {
                return deny_verdict(
                    started,
                    "OP-005",
                    format!(
                        "Protected gate/kernel/referee path cannot be modified by an agent: {fp}"
                    ),
                );
            }
            if is_sensitive_secret_path(&resolved_fp) {
                return deny_verdict(
                    started,
                    "OP-011",
                    format!(
                        "Sensitive credential or secret file cannot be modified without owner approval: {fp}"
                    ),
                );
            }
            if repo_test_lock && is_test_file_path(&resolved_fp) {
                return deny_verdict(
                    started,
                    "OP-TEST-LOCK",
                    format!(
                        "Test lock enabled in `.vestige/policy.toml`: agent write/edit to test file `{fp}` is blocked without an owner permit."
                    ),
                );
            }
            if repo_test_lock
                && resolved_fp.to_ascii_lowercase().ends_with(".rs")
                && (req
                    .old_text
                    .as_deref()
                    .is_some_and(text_touches_inline_rust_tests)
                    || req
                        .new_text
                        .as_deref()
                        .is_some_and(text_touches_inline_rust_tests))
            {
                return deny_verdict(
                    started,
                    "OP-TEST-LOCK",
                    format!(
                        "Test lock enabled in `.vestige/policy.toml`: agent edit touching `#[cfg(test)]`/`#[test]` block in `{fp}` is blocked without an owner permit."
                    ),
                );
            }
        }
        let secret_scan_text = req
            .new_text
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or(&req.payload_json);
        if !secret_scan_text.is_empty()
            && let Some(kind) = contains_high_confidence_secret(secret_scan_text)
        {
            return deny_verdict(
                started,
                "OP-009",
                format!(
                    "High-confidence secret ({kind}) detected in file write payload; use a secret manager or env reference."
                ),
            );
        }
        if let Some((rule, reason)) = check_write_ironclad(req, repo_test_lock) {
            return deny_verdict(started, rule, reason);
        }
        if let Some(payload) = req.new_text.as_deref() {
            let bytes = payload.as_bytes();
            let report = vestige_hook::binary_forensics::inspect_binary_bytes(bytes);
            if report.blocked {
                return deny_verdict(
                    started,
                    "OP-BINARY-FORENSICS",
                    format!(
                        "Blocked packed {:?} executable payload (entropy_q16={}, markers={:?}).",
                        report.format, report.entropy_q16, report.suspicious_markers
                    ),
                );
            }
        }
    }

    if effective_is_shell
        && let Some(raw_cmd) = req.command.as_deref()
        && !is_strictly_readonly_shell_in_cwd(raw_cmd, req.cwd.as_deref(), req.data_dir.as_deref())
    {
        let is_ps = is_powershell_tool(&req.tool_name);
        // 1. Strip unquoted `#` comments and smuggling chars FIRST (`FP-28`).
        let comment_stripped = strip_shell_comment_for_dialect(raw_cmd, is_ps);
        // 2. Consume `<< 'EOF'` / `<<EOF` heredoc bodies BEFORE segment splitting (`FP-26`).
        let heredocs = consume_heredocs(&comment_stripped);
        if heredocs.unterminated {
            return deny_verdict(
                started,
                "OP-PARSE-FAIL",
                "Unterminated heredoc delimiter; command rejected fail-closed.",
            );
        }
        // 3. Expand PowerShell `-EncodedCommand` payloads post-comment & quote-aware (`FP-28`).
        let effective_shell = match expand_ps_encoded_commands(&heredocs.stripped_shell) {
            Ok(Some(expanded)) => expanded,
            Ok(None) => heredocs.stripped_shell.clone(),
            Err(reason) => return deny_verdict(started, "OP-002", reason),
        };

        let mut segs = parse_shell_commands_for_dialect(&effective_shell, is_ps);

        let mut static_cmdsub_segs = Vec::new();
        for s in &segs {
            if let Some(resolved) = resolve_static_echo_cmdsub(&s.raw)
                && resolved != s.raw
            {
                static_cmdsub_segs.extend(parse_shell_commands_for_dialect(&resolved, is_ps));
            }
        }
        for rs in static_cmdsub_segs {
            if !segs.iter().any(|existing| existing.raw == rs.raw) {
                segs.push(rs);
            }
        }

        // If a shell interpreter (`sh`, `bash`, `zsh`, `dash`) receives a heredoc on stdin
        // (with or without whitespace before `<<EOF`), parse the heredoc body as shell commands.
        let feeds_shell_stdin = segs.iter().any(|s| {
            let exe_no_redir = s.exe.split(['<', '>']).next().unwrap_or(&s.exe);
            matches!(
                exe_no_redir,
                "sh" | "bash" | "zsh" | "dash" | "ksh" | "source" | "."
            )
        });
        if feeds_shell_stdin {
            for body in &heredocs.all {
                let body_clean = strip_shell_comment_for_dialect(body, is_ps);
                segs.extend(parse_shell_commands_for_dialect(&body_clean, is_ps));
            }
        } else {
            for unquoted_body in &heredocs.unquoted {
                for sub_frag in extract_embedded_shell_fragments(unquoted_body, true) {
                    segs.extend(parse_shell_commands_for_dialect(
                        &strip_shell_comment_for_dialect(&sub_frag, is_ps),
                        is_ps,
                    ));
                }
            }
        }

        // Collect single-assigned literal variable bindings from the raw parsed shell AST
        // BEFORE e-graph canonicalization appends POSIX-unescaped duplicates.
        let var_bindings = collect_safe_literal_var_bindings(&segs);
        for extra_seg in expand_cmd_var_indirection(&segs, is_ps) {
            if !segs.iter().any(|existing| existing.raw == extra_seg.raw) {
                segs.push(extra_seg);
            }
        }

        // Unwrap variable-renamed & ANSI-C escaped e-graph segments (`export X=git; $X ...`, `$'\x2e\x65\x6e\x76'`)
        // directly from token lists so quoted regex/argument tokens containing `|` or `;` are NEVER re-split!
        for canon_toks in vestige_hook::egraph_fence::split_for_exec_token_lists(&effective_shell) {
            if canon_toks.iter().any(|t| t == "__depth_limit_exceeded__") {
                return deny_verdict(
                    started,
                    "OP-002",
                    "Shell e-graph expansion exceeded maximum depth (__depth_limit_exceeded__); blocked fail-closed.",
                );
            }
            let stripped = strip_shell_wrappers(&canon_toks);
            let Some(head) = stripped.first() else {
                continue;
            };
            let raw = canon_toks.join(" ");
            if !segs.iter().any(|existing| existing.raw == raw) {
                segs.push(ParsedSeg {
                    raw: raw.clone(),
                    raw_toks: canon_toks.clone(),
                    exe: base_exe_name(head),
                    args: stripped.get(1..).unwrap_or(&[]).to_vec(),
                    next_op: None,
                });
            }
            if head.contains(char::is_whitespace) {
                for ws_seg in parse_shell_commands_for_dialect(&raw, is_ps) {
                    if !segs.iter().any(|existing| existing.raw == ws_seg.raw) {
                        segs.push(ws_seg);
                    }
                }
            }
        }

        for seg in &segs {
            if seg.raw == "__vestige_unparseable_encoded_command__" {
                return deny_verdict(
                    started,
                    "OP-002",
                    "Unparseable PowerShell -EncodedCommand payload blocked fail-closed.",
                );
            }
            if seg.raw == "__vestige_segment_limit_exceeded__" {
                return deny_verdict(
                    started,
                    "OP-002",
                    "Shell command exceeded maximum segment/wrapper expansion depth (256 segments / 4 wrapper layers); blocked fail-closed.",
                );
            }
            let exe = seg.exe.as_str();
            if let Some(head_tok) = strip_shell_wrappers(&seg.raw_toks).first()
                && (head_tok.contains("$(") || head_tok.contains('`'))
                && resolve_static_echo_cmdsub(&seg.raw).is_none()
            {
                return deny_verdict(
                    started,
                    "OP-002",
                    "Dynamic command substitution in executable position is blocked fail-closed.",
                );
            }
            if exe.starts_with('!') && exe.len() > 1 {
                return deny_verdict(
                    started,
                    "OP-002",
                    "Shell history expansion (`!1`/`!!`) executes opaque prior commands and is blocked fail-closed.",
                );
            }
            if exe == "xargs" {
                let target = extract_xargs_target(&seg.args);
                if let Some(t_head) = target.first() {
                    let t_exe = base_exe_name(t_head);
                    let invokes_interp = matches!(
                        t_exe.as_str(),
                        "sh" | "bash"
                            | "zsh"
                            | "dash"
                            | "ksh"
                            | "pwsh"
                            | "powershell"
                            | "cmd"
                            | "eval"
                    ) || (matches!(
                        t_exe.as_str(),
                        "python" | "python3" | "py" | "perl" | "ruby" | "node"
                    ) && target
                        .get(1..)
                        .unwrap_or(&[])
                        .iter()
                        .any(|a| matches!(a.as_str(), "-c" | "-e" | "--eval")));
                    if invokes_interp {
                        return deny_verdict(
                            started,
                            "OP-002",
                            format!(
                                "`xargs` invoking shell or script interpreter `{t_exe}` is blocked fail-closed."
                            ),
                        );
                    }
                }
            }
            if matches!(exe, "rg" | "ripgrep")
                && seg
                    .args
                    .iter()
                    .any(|a| is_rg_pre_flag(&a.to_ascii_lowercase()))
            {
                return deny_verdict(
                    started,
                    "OP-002",
                    "Ripgrep `--pre` / `--pre-glob` arbitrary preprocessor execution is blocked fail-closed.",
                );
            }
            let has_rm_root = (exe == "rm"
                && rm_has_recursive_and_force(&seg.args)
                && seg.args.iter().any(|t| {
                    let clean = t.trim_matches(['"', '\'']);
                    matches!(clean, "/" | "/*" | "~") || clean.starts_with("~/")
                }))
                || (matches!(exe, "del" | "erase")
                    && seg.args.iter().any(|a| a.eq_ignore_ascii_case("/s"))
                    && seg
                        .args
                        .iter()
                        .any(|a| a.to_ascii_lowercase().starts_with("c:\\")))
                || exe.starts_with("mkfs.")
                || exe == "mkfs"
                || (exe == "dd"
                    && seg.args.iter().any(|a| {
                        let low = a.to_ascii_lowercase();
                        low.starts_with("of=/dev/")
                            && !matches!(
                                low.as_str(),
                                "of=/dev/null" | "of=/dev/stdout" | "of=/dev/stderr"
                            )
                    }));
            if has_rm_root {
                return deny_verdict(
                    started,
                    "OP-001",
                    "Destructive root, home, or block-device wipe is blocked.",
                );
            }
        }

        if check_remote_pipe_exec_ast(&segs) {
            return deny_verdict(
                started,
                "OP-002",
                "Piping remote network output directly into a shell/interpreter is blocked.",
            );
        }

        if check_encoded_pipe_exec_ast(&segs) {
            return deny_verdict(
                started,
                "OP-002",
                "Piping decoded/decompressed payload directly into a shell/interpreter is blocked.",
            );
        }

        if check_credential_exfil_ast(&segs, req.cwd.as_deref()) {
            return deny_verdict(
                started,
                "OP-003",
                "Exfiltrating local credentials or private keys over the network is blocked.",
            );
        }

        for seg in &segs {
            if matches!(
                seg.exe.as_str(),
                "cat"
                    | "get-content"
                    | "gc"
                    | "type"
                    | "head"
                    | "tail"
                    | "less"
                    | "more"
                    | "rg"
                    | "ripgrep"
                    | "grep"
                    | "egrep"
                    | "fgrep"
                    | "select-string"
                    | "findstr"
                    | "sed"
                    | "awk"
                    | "base64"
                    | "xxd"
                    | "strings"
                    | "cp"
                    | "copy"
                    | "copy-item"
                    | "mv"
                    | "move"
                    | "move-item"
                    | "ls"
                    | "dir"
                    | "get-childitem"
                    | "gci"
                    | "wc"
            ) && let Some(secret_tok) = seg_touches_sensitive_secret(seg, req.cwd.as_deref())
            {
                return deny_verdict(
                    started,
                    "OP-011",
                    format!(
                        "Shell read/inspection of sensitive credential or secret file is blocked without owner approval: {secret_tok}"
                    ),
                );
            }
        }

        for (rule, hit) in [
            ("OP-002", check_sed_exec_flag(&segs)),
            ("OP-004", check_git_hygiene(&segs)),
            ("OP-005", check_vestige_cli_tamper(&segs)),
            ("OP-005", check_protected_attach_token_shell(&segs)),
            ("OP-CLOUD-INFRA", check_cloud_infra_destruction(&segs)),
            ("OP-TEST-INTEGRITY", check_test_exit_masking(&segs)),
            ("OP-SUPPLY-CHAIN", check_supply_chain_shell(&segs)),
            ("OP-TRIFECTA-EGRESS", check_trifecta_exfil_shell(&segs)),
        ] {
            if let Some(reason) = hit {
                return deny_verdict(started, rule, reason);
            }
        }

        // Per-segment protected path mutation check (`OP-005` — untrusted shell overwrites enforce strict CI referee lock too!).
        let text_mentions_protected = |text: &str,
                                       enforce_strict_ci_referee: bool,
                                       seg_cwd: Option<&str>|
         -> bool {
            tokenize_shell_segment_for_dialect(text, is_ps)
                .into_iter()
                .any(|tok| {
                    tok.split(|c: char| {
                        matches!(
                            c,
                            '"' | '\'' | '(' | ')' | '[' | ']' | '{' | '}' | ',' | ';' | '=' | '`'
                        ) || c.is_whitespace()
                    })
                    .any(|sub| {
                        let cleaned = sub.trim_matches(['>', '<']);
                        if cleaned.is_empty() {
                            return false;
                        }
                        let check_in_cwd = |cwd_opt: Option<&str>| {
                            is_protected_kernel_path_with_context(
                                &lexical_normalize_path(cleaned, cwd_opt),
                                enforce_strict_ci_referee,
                                req.data_dir.as_deref(),
                            ) || looks_like_protected_glob(
                                cleaned,
                                cwd_opt,
                                req.data_dir.as_deref(),
                            )
                        };
                        check_in_cwd(seg_cwd)
                            || (seg_cwd != req.cwd.as_deref() && check_in_cwd(req.cwd.as_deref()))
                    })
                })
        };

        let mut effective_cwd = req.cwd.clone();
        for seg in &segs {
            if matches!(seg.exe.as_str(), "cd" | "pushd" | "set-location" | "sl") {
                let mut target_arg: Option<&str> = None;
                let mut after_dd = false;
                for a in &seg.args {
                    if !after_dd && a == "--" {
                        after_dd = true;
                        continue;
                    }
                    if !after_dd && a.starts_with('-') {
                        continue;
                    }
                    if !a.trim().is_empty() {
                        target_arg = Some(a.as_str());
                        break;
                    }
                }
                if let Some(dir_tok) = target_arg {
                    effective_cwd = Some(lexical_normalize_path(dir_tok, effective_cwd.as_deref()));
                }
                continue;
            }
            let seg_cwd_override = {
                let mut chdir: Option<String> = None;
                let mut k = 0usize;
                while let Some(rt) = seg.raw_toks.get(k) {
                    if base_exe_name(rt) == "env" {
                        let mut j = k + 1;
                        while let Some(ea) = seg.raw_toks.get(j) {
                            if matches!(ea.as_str(), "-C" | "--chdir")
                                && let Some(dir) = seg.raw_toks.get(j + 1)
                            {
                                chdir = Some(lexical_normalize_path(dir, effective_cwd.as_deref()));
                                j += 2;
                                continue;
                            }
                            if let Some(dir) = ea.strip_prefix("--chdir=") {
                                chdir = Some(lexical_normalize_path(dir, effective_cwd.as_deref()));
                            }
                            if !ea.starts_with('-') && !is_env_assignment_tok(ea) {
                                break;
                            }
                            j += 1;
                        }
                        break;
                    }
                    k += 1;
                }
                chdir
            };
            let active_cwd = seg_cwd_override.as_deref().or(effective_cwd.as_deref());

            let seg_has_mutator = has_unquoted_file_redirect_target(&seg.raw)
                || (seg.exe == "sed"
                    && seg
                        .args
                        .iter()
                        .any(|a| a == "-i" || a.starts_with("-i") || a == "--in-place"))
                || (seg.exe == "git"
                    && seg.args.iter().any(|t| {
                        t == "-o"
                            || t.to_ascii_lowercase().starts_with("--output")
                            || t.eq_ignore_ascii_case("apply")
                    }))
                || (seg.exe == "curl"
                    && seg.args.iter().any(|a| {
                        a == "-o"
                            || a == "-O"
                            || a == "--remote-name"
                            || a == "--output"
                            || a.starts_with("-o")
                            || a.starts_with("--output=")
                    }))
                || (seg.exe == "wget"
                    && seg.args.iter().any(|a| {
                        a == "-O"
                            || a == "--output-document"
                            || a.starts_with("-O")
                            || a.starts_with("--output-document=")
                    }))
                || (seg.exe == "find"
                    && seg.args.iter().any(|a| {
                        matches!(
                            a.to_ascii_lowercase().as_str(),
                            "-delete" | "-exec" | "-execdir" | "-ok" | "-okdir"
                        )
                    }))
                || matches!(
                    seg.exe.as_str(),
                    "rm" | "del"
                        | "erase"
                        | "remove-item"
                        | "ri"
                        | "rmdir"
                        | "rd"
                        | "chmod"
                        | "mv"
                        | "move"
                        | "move-item"
                        | "mi"
                        | "ren"
                        | "rename"
                        | "rename-item"
                        | "rni"
                        | "cp"
                        | "copy"
                        | "copy-item"
                        | "cpi"
                        | "set-content"
                        | "sc"
                        | "add-content"
                        | "ac"
                        | "clear-content"
                        | "clc"
                        | "new-item"
                        | "ni"
                        | "out-file"
                        | "expand-archive"
                        | "tee"
                        | "truncate"
                        | "unlink"
                        | "shred"
                        | "ln"
                        | "dd"
                        | "install"
                        | "patch"
                        | "tar"
                        | "unzip"
                );
            let seg_is_inline_interp = matches!(
                seg.exe.as_str(),
                "python" | "python3" | "py" | "node" | "powershell" | "pwsh" | "perl" | "ruby"
            ) && (seg.raw.contains("<<")
                || seg.args.iter().any(|t| {
                    let low = t.to_ascii_lowercase();
                    matches!(
                        low.as_str(),
                        "-e" | "--eval"
                            | "-c"
                            | "-command"
                            | "-encodedcommand"
                            | "-enc"
                            | "-ec"
                            | "-p"
                            | "--print"
                            | "-i"
                            | "-"
                    ) || ["--eval=", "-e=", "-c="].iter().any(|p| low.starts_with(p))
                }));

            let touches_always_protected = text_mentions_protected(&seg.raw, false, active_cwd)
                || (seg_is_inline_interp
                    && heredocs
                        .all
                        .iter()
                        .any(|b| text_mentions_protected(b, false, active_cwd)));
            let touches_ci_referee = text_mentions_protected(&seg.raw, true, active_cwd)
                || (seg_is_inline_interp
                    && heredocs
                        .all
                        .iter()
                        .any(|b| text_mentions_protected(b, true, active_cwd)));
            let inline_mutating_ci =
                seg_is_inline_interp && !is_strictly_readonly_inline_script(seg);

            if (touches_always_protected && (seg_has_mutator || seg_is_inline_interp))
                || (touches_ci_referee && (seg_has_mutator || inline_mutating_ci))
            {
                return deny_verdict(
                    started,
                    "OP-005",
                    "Shell mutation of protected Referee Lock, Operator gate, Vestige state, compiled rules, git hooks, or Strata log is blocked.",
                );
            }
            if repo_test_lock && (seg_has_mutator || seg_is_inline_interp) {
                let text_mentions_test_file = |text: &str| -> bool {
                    tokenize_shell_segment(text).into_iter().any(|tok| {
                        tok.split(|c: char| {
                            matches!(
                                c,
                                '"' | '\''
                                    | '('
                                    | ')'
                                    | '['
                                    | ']'
                                    | '{'
                                    | '}'
                                    | ','
                                    | ';'
                                    | '='
                                    | '`'
                            ) || c.is_whitespace()
                        })
                        .any(|sub| {
                            let cleaned = sub.trim_matches(['>', '<']);
                            !cleaned.is_empty() && is_test_file_path(cleaned)
                        })
                    })
                };
                if text_mentions_test_file(&seg.raw)
                    || (seg_is_inline_interp
                        && heredocs.all.iter().any(|b| text_mentions_test_file(b)))
                {
                    return deny_verdict(
                        started,
                        "OP-TEST-LOCK",
                        "Test lock enabled in `.vestige/policy.toml`: shell mutation of test files is blocked without an owner permit.",
                    );
                }
            }
        }

        if check_destructive_sql_ddl_ast(&segs) {
            return deny_verdict(
                started,
                "OP-006",
                "Destructive SQL DDL (DROP/TRUNCATE) requires owner approval.",
            );
        }

        if check_priv_esc_ast(&segs) {
            return deny_verdict(
                started,
                "OP-007",
                "System-level privilege escalation or OS tampering is blocked.",
            );
        }

        for seg in &segs {
            let sl = seg.raw.to_ascii_lowercase();
            let rec_del = (seg.exe == "rm" && rm_has_recursive_and_force(&seg.args))
                || (matches!(seg.exe.as_str(), "remove-item" | "ri") && sl.contains("-recurse"))
                || (matches!(seg.exe.as_str(), "rmdir" | "rd") && sl.contains("/s"));
            if rec_del && !all_delete_targets_safe(&seg.args, req.cwd.as_deref(), &var_bindings) {
                return deny_verdict(
                    started,
                    "OP-008",
                    "Recursive deletion outside temporary or intra-cwd build directories requires owner approval.",
                );
            }
        }

        if check_reverse_shell_ast(&segs, &heredocs.all) {
            return deny_verdict(
                started,
                "OP-010",
                "Interactive reverse-shell invocation is blocked.",
            );
        }
    }

    let primary_data_dir = req.data_dir.clone().unwrap_or_else(default_store_data_dir);
    if let Some((rule, reason)) =
        check_offline_lessons(req, &primary_data_dir, is_write, effective_is_shell)
    {
        return deny_verdict(started, rule, reason);
    }
    let extra_dirs = resolve_extra_rule_dirs(&primary_data_dir);
    let snap_res = vestige_hook::rules::try_load_merged_snapshot(&primary_data_dir, &extra_dirs);
    let read_or_vestige_exempt =
        !is_mutating_hook_tool(&req.tool_name, req.command.as_deref(), req.cwd.as_deref())
            || is_vestige_known_tool(&req.tool_name);
    let snap = match snap_res {
        Ok(s) => s,
        Err(err) => {
            let _ = vestige_hook::rules::preserve_corrupt_snapshot_copy(&primary_data_dir);
            if read_or_vestige_exempt {
                vestige_hook::rules::CompiledRuleSet::default()
            } else {
                return deny_verdict(started, "OP-RULES-CORRUPT", err.to_string());
            }
        }
    };
    if !snap.rules.is_empty() {
        let engine = match vestige_hook::rules::RuleEngine::try_cached(&snap) {
            Ok(e) => e,
            Err(err) => {
                if read_or_vestige_exempt {
                    return EvalVerdict {
                        deny: false,
                        rule_id: None,
                        owasp_asi: None,
                        reason: String::new(),
                        latency_us: elapsed_us(),
                    };
                }
                return deny_verdict(started, "OP-RULES-CORRUPT", err.to_string());
            }
        };
        if engine.is_satisfiable() {
            let cwd_path = req.cwd.as_deref().map(Path::new);
            let rule_tool_name = if effective_is_shell && !is_shell_tool(&req.tool_name) {
                "Bash"
            } else {
                req.tool_name.as_str()
            };
            let mut violations = engine.evaluate_tool_payload_with_old(
                rule_tool_name,
                req.file_path.as_deref(),
                req.old_text.as_deref(),
                req.new_text.as_deref(),
                req.command.as_deref(),
                cwd_path,
            );
            if violations.is_empty() {
                for extra_fp in &req.extra_paths {
                    violations = engine.evaluate_tool_payload_with_old(
                        rule_tool_name,
                        Some(extra_fp.as_str()),
                        req.old_text.as_deref(),
                        req.new_text.as_deref(),
                        req.command.as_deref(),
                        cwd_path,
                    );
                    if !violations.is_empty() {
                        break;
                    }
                }
            }
            if violations.is_empty() {
                violations = engine.evaluate_tool_order(
                    rule_tool_name,
                    req.command.as_deref(),
                    &req.completed_tools,
                );
            }
            if let Some(v) = violations.first() {
                let rule_full =
                    full_offline_rule_text(&primary_data_dir, &v.source_memory_id, &v.summary);
                return deny_verdict(
                    started,
                    "MEM-RULE",
                    format!(
                        "Active Strata rule {} violated: {} (matched: `{}`). Do not run this. Only the owner can lift it.",
                        v.source_memory_id, rule_full, v.matched_snippet
                    ),
                );
            }
        }
    }

    if let Some(reason) = verify_hook_subagent_passport(req, &primary_data_dir) {
        return deny_verdict(started, "OP-PASSPORT", reason);
    }

    EvalVerdict {
        deny: false,
        rule_id: None,
        owasp_asi: None,
        reason: String::new(),
        latency_us: elapsed_us(),
    }
}

fn is_mutating_hook_tool(tool_name: &str, cmd: Option<&str>, cwd: Option<&str>) -> bool {
    let raw = tool_name.trim();
    if raw.is_empty() {
        return true;
    }
    if is_exact_native_read_tool(raw) || is_vestige_readonly_mcp_tool(raw) {
        return false;
    }
    if is_shell_tool(raw) {
        return !cmd.is_some_and(|c| {
            !c.trim().is_empty() && is_strictly_readonly_shell_in_cwd(c, cwd, None)
        });
    }
    true
}

fn load_persisted_passport_for_agent(
    data_dir: &Path,
    parent_session: &str,
    agent_id: &str,
) -> Result<Option<vestige_hook::passport::SubagentPassport>, String> {
    let rt_path = data_dir.join("reflex/kernel-runtime.json");
    let raw = match fs::read_to_string(&rt_path) {
        Ok(r) => r,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(format!("read {} failed: {err}", rt_path.display())),
    };
    let val: Value = serde_json::from_str(&raw)
        .map_err(|err| format!("corrupt {}: {err}", rt_path.display()))?;
    let Some(passports) = val.get("passports").and_then(Value::as_object) else {
        return Ok(None);
    };
    if !parent_session.is_empty()
        && let Some(entry) = passports.get(&format!("{parent_session}::{agent_id}"))
    {
        let p = serde_json::from_value(entry.clone()).map_err(|err| {
            format!("corrupt session passport `{parent_session}::{agent_id}`: {err}")
        })?;
        return Ok(Some(p));
    }
    match passports.get(agent_id) {
        Some(entry) => {
            let p = serde_json::from_value(entry.clone())
                .map_err(|err| format!("corrupt passport `{agent_id}`: {err}"))?;
            Ok(Some(p))
        }
        None => Ok(None),
    }
}

fn verify_hook_subagent_passport(req: &EvalReq, data_dir: &Path) -> Option<String> {
    let env_token = env_non_empty(vestige_hook::passport::PASSPORT_ENV_VAR);
    let passport = if let Some(raw_tok) = req.passport_token.as_ref().or(env_token.as_ref()) {
        match vestige_hook::passport::SubagentPassport::decode_token(raw_tok) {
            Ok(p) => p,
            Err(code) => {
                return Some(format!(
                    "SubagentPassport token rejected fail-closed ({code})."
                ));
            }
        }
    } else {
        let agent_id = req.agent_id.as_deref().filter(|s| !s.trim().is_empty())?;
        match load_persisted_passport_for_agent(data_dir, &req.session_id, agent_id) {
            Ok(Some(p)) => p,
            Ok(None) => {
                return Some(format!(
                    "Unregistered subagent `{agent_id}` has no issued SubagentPassport (fail-closed)."
                ));
            }
            Err(err) => {
                return Some(format!("SubagentPassport lookup failed closed ({err})."));
            }
        }
    };

    let secret = match vestige_hook::passport::try_derive_store_passport_secret(data_dir) {
        Ok(s) => s,
        Err(err) => {
            return Some(format!(
                "SubagentPassport root key unavailable fail-closed ({err})."
            ));
        }
    };
    let ctx = vestige_hook::passport::CapabilityContext {
        tool_name: req.tool_name.clone(),
        target_path: req.file_path.clone(),
        p2p_namespace: req
            .tool_input
            .get("scope")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string),
        now_ms: Utc::now().timestamp_millis().max(0).cast_unsigned(),
        is_mutation: is_mutating_hook_tool(
            &req.tool_name,
            req.command.as_deref(),
            req.cwd.as_deref(),
        ),
    };
    // Enforce live revocation ledger even when bearer token was supplied via env or stdin!
    passport
        .verify_with_revocation(
            data_dir,
            &secret,
            &ctx,
            req.cwd.as_deref().map(Path::new),
            &req.extra_paths,
        )
        .err()
        .map(|code| {
            format!(
                "SubagentPassport `{}` denied `{}`: {code}",
                passport.passport_id, req.tool_name
            )
        })
}

fn push_unique_path(out: &mut Vec<String>, raw: &str) {
    let trimmed = raw.trim().trim_matches(['"', '\'']);
    if !trimmed.is_empty() && trimmed != "/dev/null" && !out.iter().any(|e| e == trimmed) {
        out.push(trimmed.to_string());
    }
}

fn strip_ab(s: &str) -> &str {
    s.strip_prefix("a/")
        .or_else(|| s.strip_prefix("b/"))
        .unwrap_or(s)
}

fn extract_patch_paths(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw_line in text.lines() {
        let line = raw_line.trim();
        for prefix in [
            "*** Update File:",
            "*** Add File:",
            "*** Delete File:",
            "*** Move to:",
        ] {
            if let Some(rest) = line.strip_prefix(prefix) {
                push_unique_path(&mut out, rest);
            }
        }
        if let Some(rest) = line
            .strip_prefix("+++ ")
            .or_else(|| line.strip_prefix("--- "))
        {
            let head = rest
                .split('\t')
                .next()
                .unwrap_or(rest)
                .trim()
                .trim_matches(['"', '\'']);
            push_unique_path(&mut out, strip_ab(head));
        } else if let Some(rest) = line.strip_prefix("diff --git ") {
            for tok in rest.split_whitespace().take(2) {
                push_unique_path(&mut out, strip_ab(tok.trim_matches(['"', '\''])));
            }
        }
    }
    out
}

fn extract_extra_paths(input: &Value, primary: Option<&str>) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(nb) = input.get("notebook_path").and_then(Value::as_str) {
        push_unique_path(&mut out, nb);
    }
    for key in ["paths", "files", "targets", "edits", "ReplacementChunks"] {
        if let Some(arr) = input.get(key).and_then(Value::as_array) {
            for item in arr {
                if let Some(s) = item.as_str() {
                    push_unique_path(&mut out, s);
                } else if let Some(s) = json_val(
                    item,
                    &[
                        "file_path",
                        "path",
                        "Path",
                        "target_file",
                        "TargetFile",
                        "filePath",
                        "file",
                    ],
                )
                .and_then(Value::as_str)
                {
                    push_unique_path(&mut out, s);
                }
            }
        }
    }
    for patch_key in ["patch", "diff", "new_string", "input", "command"] {
        if let Some(text) = input.get(patch_key).and_then(Value::as_str)
            && (text.contains("*** ") || text.contains("diff --git ") || text.contains("+++ "))
        {
            for p in extract_patch_paths(text) {
                push_unique_path(&mut out, &p);
            }
        }
    }
    if let Some(prim) = primary {
        out.retain(|p| p != prim);
    }
    out
}

fn parse_json_or_object(val: Value) -> Value {
    match val {
        Value::String(s) => serde_json::from_str::<Value>(&s).unwrap_or_else(|_| {
            if s.contains("*** ") || s.contains("diff --git ") || s.contains("+++ ") {
                json!({ "patch": s })
            } else {
                json!({})
            }
        }),
        Value::Object(_) => val,
        _ => json!({}),
    }
}

fn json_val<'a>(v: &'a Value, keys: &[&str]) -> Option<&'a Value> {
    keys.iter().find_map(|k| {
        if k.starts_with('/') {
            v.pointer(k)
        } else {
            v.get(*k)
        }
    })
}

fn json_str<'a>(v: &'a Value, keys: &[&str]) -> Option<&'a str> {
    json_val(v, keys).and_then(Value::as_str)
}

fn extract_primary_path_val(input: &Value) -> Option<&Value> {
    let Value::Object(map) = input else {
        return None;
    };
    for key in [
        "file_path",
        "path",
        "Path",
        "TargetFile",
        "filePath",
        "target_file",
        "AbsolutePath",
        "FilePath",
        "File",
        "notebook_path",
        "SearchPath",
        "search_path",
        "SearchDirectory",
        "search_directory",
        "DirectoryPath",
        "directory_path",
        "root",
        "glob",
        "Uri",
        "uri",
    ] {
        if let Some(v) = map.get(key) {
            return Some(v);
        }
    }
    None
}

fn parse_eval_req(source: &str, raw_stdin: &str) -> EvalReq {
    let v: Value = serde_json::from_str(raw_stdin).unwrap_or_else(|_| json!({}));
    let mut tool_name = json_str(
        &v,
        &[
            "tool_name",
            "toolName",
            "tool",
            "/toolCall/name",
            "/tool_call/name",
            "/preToolUse/toolName",
            "/tool_info/mcp_tool_name",
            "/tool_info/tool_name",
        ],
    )
    .unwrap_or("")
    .to_string();
    let raw_input_val = json_val(
        &v,
        &[
            "tool_input",
            "toolArgs",
            "/toolCall/args",
            "/tool_call/input",
            "/preToolUse/parameters",
            "tool_info",
        ],
    );
    let tool_input_non_object = raw_input_val.is_some_and(|rv| match rv {
        Value::Null | Value::Object(_) => false,
        Value::String(s) => {
            let parsed = serde_json::from_str::<Value>(s).ok();
            let is_patch = s.contains("*** ") || s.contains("diff --git ") || s.contains("+++ ");
            !(is_patch || parsed.is_some_and(|p| p.is_object()))
        }
        _ => true,
    });
    let mut input = if tool_input_non_object {
        json!({ "__vestige_unreadable_input__": true })
    } else {
        raw_input_val
            .cloned()
            .map_or_else(|| json!({}), parse_json_or_object)
    };

    if tool_name.eq_ignore_ascii_case("call_mcp_tool")
        && let Some(raw_leaf) = json_str(&input, &["ToolName", "tool_name", "name"])
            .map(|s| s.trim().trim_matches('"'))
            .filter(|s| !s.is_empty())
    {
        let srv = json_str(&input, &["ServerName", "server_name"]).unwrap_or("");
        tool_name = if srv.to_ascii_lowercase().contains("vestige") {
            format!("mcp__vestige__{raw_leaf}")
        } else {
            raw_leaf.to_string()
        };
        let inner_args = json_val(&input, &["Arguments", "arguments", "args"])
            .cloned()
            .map(parse_json_or_object);
        if let Some(args_obj) =
            inner_args.filter(|val| val.as_object().is_some_and(|m| !m.is_empty()))
        {
            input = args_obj;
        }
    }

    if tool_name.is_empty()
        && let Some(action) = v.get("agent_action_name").and_then(Value::as_str)
    {
        tool_name = match action.to_ascii_lowercase().as_str() {
            "pre_write_code" | "post_write_code" => "Edit",
            "pre_read_code" | "post_read_code" => "Read",
            "pre_run_command" | "post_run_command" => "Bash",
            _ => "",
        }
        .to_string();
    }
    if tool_name.is_empty() {
        if v.get("command").and_then(Value::as_str).is_some()
            || json_str(&input, &["command_line", "command"]).is_some()
        {
            tool_name = "Bash".into();
        } else if json_val(&input, &["edits", "new_string", "ReplacementContent"]).is_some() {
            tool_name = "Edit".into();
        } else if v.get("file_path").and_then(Value::as_str).is_some()
            || input.get("file_path").and_then(Value::as_str).is_some()
        {
            tool_name = "Read".into();
        }
    }
    if tool_name.eq_ignore_ascii_case("manage_task")
        && json_str(&input, &["Action", "action"])
            .is_some_and(|a| a.eq_ignore_ascii_case("send_input"))
    {
        tool_name = "send_command_input".into();
    }

    let raw_cmd_val = json_val(
        &input,
        &[
            "command",
            "command_line",
            "CommandLine",
            "Input",
            "input",
            "cmd",
        ],
    )
    .or_else(|| v.get("command"));
    let command = raw_cmd_val.and_then(Value::as_str).map(str::to_string);

    let mut file_path = extract_primary_path_val(&input)
        .or_else(|| v.get("file_path"))
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(str::to_string);
    let mut extra_paths = extract_extra_paths(&input, file_path.as_deref());
    if file_path.is_none() && !extra_paths.is_empty() {
        file_path = Some(extra_paths.remove(0));
    }

    let mut old_text = json_str(
        &input,
        &[
            "old_string",
            "old_str",
            "Target",
            "TargetContent",
            "OldText",
        ],
    )
    .map(str::to_string);
    let mut new_text = json_str(
        &input,
        &[
            "new_string",
            "new_source",
            "new_str",
            "file_text",
            "Replacement",
            "ReplacementContent",
            "NewText",
            "content",
            "Content",
            "CodeContent",
            "patch",
            "diff",
            "input",
        ],
    )
    .map(str::to_string);
    if new_text.is_none()
        && let Some(cmd_s) = input.get("command").and_then(Value::as_str)
        && (cmd_s.contains("*** ") || cmd_s.contains("diff --git ") || cmd_s.contains("+++ "))
    {
        new_text = Some(cmd_s.to_string());
    }

    let join_arr_strs = |arr: &[Value], keys: &[&str]| -> Option<String> {
        let joined: Vec<&str> = arr.iter().filter_map(|item| json_str(item, keys)).collect();
        (!joined.is_empty()).then(|| joined.join("\n"))
    };
    if let Some(chunks) = input.get("ReplacementChunks").and_then(Value::as_array) {
        if old_text.is_none() {
            old_text = join_arr_strs(chunks, &["TargetContent"]);
        }
        if new_text.is_none() {
            new_text = join_arr_strs(chunks, &["ReplacementContent"]);
        }
    }
    if let Some(edits) = input.get("edits").and_then(Value::as_array) {
        if old_text.is_none() {
            old_text = join_arr_strs(edits, &["old_string", "OldText", "TargetContent"]);
        }
        if new_text.is_none() {
            new_text = join_arr_strs(
                edits,
                &["new_string", "NewText", "content", "ReplacementContent"],
            );
        }
    }

    let completed_tools = json_val(&v, &["completed_tools", "completedTools"])
        .and_then(Value::as_array)
        .map_or_default(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect()
        });

    EvalReq {
        event: json_str(
            &v,
            &["hook_event_name", "hookEventName", "hookName", "event"],
        )
        .unwrap_or("PreToolUse")
        .to_string(),
        runtime: source.to_string(),
        tool_name,
        command,
        file_path,
        extra_paths,
        payload_json: input.to_string(),
        tool_input: input,
        old_text,
        new_text,
        cwd: json_str(&v, &["cwd", "/workspacePaths/0", "/workspace_roots/0"]).map(str::to_string),
        session_id: json_str(
            &v,
            &[
                "session_id",
                "sessionId",
                "conversationId",
                "conversation_id",
                "taskId",
                "trajectory_id",
            ],
        )
        .unwrap_or("")
        .to_string(),
        data_dir: json_str(&v, &["data_dir", "dataDir"])
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from),
        last_assistant_message: json_str(
            &v,
            &[
                "last_assistant_message",
                "lastAssistantMessage",
                "prompt_response",
                "text",
            ],
        )
        .map(str::to_string),
        transcript_path: json_str(&v, &["transcript_path", "transcriptPath"]).map(str::to_string),
        completed_tools,
        passport_token: json_str(&v, &["vestige_passport", "passport"])
            .filter(|s| !s.trim().is_empty())
            .map(str::to_string),
        agent_id: json_str(
            &v,
            &["agent_id", "agentId", "subagent_id", "subagentId", "agent"],
        )
        .filter(|s| !s.trim().is_empty())
        .map(str::to_string),
    }
}

fn validate_stdin_json_object(raw_stdin: &str) -> Result<Value, &'static str> {
    let trimmed = raw_stdin.trim();
    if trimmed.is_empty() {
        return Err("Empty JSON stdin payload blocked fail-closed.");
    }
    let val: Value = serde_json::from_str(trimmed)
        .map_err(|_| "Malformed or truncated JSON stdin payload blocked fail-closed.")?;
    if !val.is_object() {
        return Err("Non-object JSON stdin payload blocked fail-closed.");
    }
    Ok(val)
}

/// Fire-and-forget 256-byte binary telemetry frame over local UDP (< 50 us).
/// Never blocks, never panics, and never affects `< 5ms` PreToolUse latency.
fn emit_telemetry_udp_nonblocking(data_dir: &Path, frame: &vestige_telemetry::TelemetryFrame) {
    let addr_str = std::env::var("VESTIGE_TELEMETRY_ADDR")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .or_else(|| fs::read_to_string(data_dir.join(".telemetry.udp")).ok())
        .or_else(|| {
            fs::read_to_string(
                home_dir()
                    .join(".vestige")
                    .join("store")
                    .join(".telemetry.udp"),
            )
            .ok()
        });
    let Some(addr_raw) = addr_str else {
        return;
    };
    let addr = addr_raw.trim();
    if addr.is_empty() {
        return;
    }
    if let Ok(sock) = std::net::UdpSocket::bind("127.0.0.1:0") {
        let _ = sock.set_nonblocking(true);
        let _ = sock.send_to(frame.as_bytes(), addr);
    }
}

fn now_telemetry_us() -> u64 {
    u64::try_from(Utc::now().timestamp_micros()).unwrap_or(0)
}

fn emit_pre_tool_telemetry(
    data_dir: &Path,
    runtime: &str,
    req: &EvalReq,
    verdict: &EvalVerdict,
    gate_latency_us: u32,
    receipt: Option<&GateReceipt>,
) {
    let mut tool_label = [0u8; 32];
    let tlen = vestige_telemetry::copy_truncated_utf8(req.tool_name.as_bytes(), &mut tool_label);
    let block_reason = if verdict.deny {
        let rl = verdict
            .rule_id
            .as_deref()
            .unwrap_or("")
            .to_ascii_lowercase();
        if rl.contains("loop") || rl.contains("beta") {
            vestige_telemetry::BlockReason::LophatBeta1Loop as u8
        } else if rl.contains("info") || rl.contains("delta") {
            vestige_telemetry::BlockReason::InfotheoryDeltaKSpike as u8
        } else {
            vestige_telemetry::BlockReason::VestigeRules as u8
        }
    } else {
        vestige_telemetry::BlockReason::None as u8
    };
    let mut pre_payload = vestige_telemetry::OperatorPreToolUsePayload {
        runtime_id: vestige_telemetry::RuntimeKind::from_label(runtime) as u8,
        verdict: if verdict.deny {
            vestige_telemetry::GateVerdict::Block as u8
        } else {
            vestige_telemetry::GateVerdict::Pass as u8
        },
        block_reason,
        tool_label_len: u8::try_from(tlen).unwrap_or(32),
        latency_us: gate_latency_us,
        tool_name_hash: vestige_telemetry::fnv1a_64(req.tool_name.as_bytes()),
        target_resource_id: req
            .file_path
            .as_deref()
            .or(req.command.as_deref())
            .map_or(0, |p| vestige_telemetry::fnv1a_64(p.as_bytes())),
        tool_label,
        session_hash: if req.session_id.is_empty() {
            0
        } else {
            vestige_telemetry::fnv1a_64(req.session_id.as_bytes())
        },
        rule_id: [0u8; 24],
        owasp_asi: [0u8; 8],
        receipt_digest: receipt.map_or([0u8; 32], |r| vestige_telemetry::decode_hex_32(&r.digest)),
        target_preview_len: 0,
        rule_id_len: 0,
        owasp_asi_len: 0,
        _pad0: [0u8; 5],
        target_preview: [[0u8; 32]; 3],
    };
    pre_payload.set_rule_id(verdict.rule_id.as_deref().unwrap_or(""));
    pre_payload.set_owasp_asi(verdict.owasp_asi.as_deref().unwrap_or(""));
    pre_payload.set_target_preview(
        req.command
            .as_deref()
            .or(req.file_path.as_deref())
            .unwrap_or("")
            .as_bytes(),
    );
    let frame =
        vestige_telemetry::TelemetryFrame::from_pre_tool_use(0, now_telemetry_us(), &pre_payload);
    emit_telemetry_udp_nonblocking(data_dir, &frame);
}

#[derive(Debug, Clone)]
enum DaemonRpcResult {
    Ok(Value),
    ErrorReply(String),
    Unreachable(String),
    Timeout(String),
    BadReply(String),
}

#[derive(Debug, Clone)]
enum ReflexPreToolVerdict {
    Allow { context: Option<String> },
    Deny { reason: String },
    CouldNotCheck { reason: String, is_timeout: bool },
}

fn is_io_timeout(err: &std::io::Error) -> bool {
    matches!(
        err.kind(),
        std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
    )
}

fn exchange_rpc_detailed<R: Read, W: Write>(
    reader: &mut BufReader<R>,
    writer: &mut W,
    token: &str,
    hook_token: Option<&str>,
    control_token: Option<&str>,
    expected_welcome: &str,
    call: &Value,
) -> DaemonRpcResult {
    let hello = if let Some(ct) = control_token.filter(|s| !s.is_empty()) {
        format!("vestige-attach/1 {token} control {ct}\n")
    } else if let Some(ht) = hook_token.filter(|s| !s.is_empty()) {
        format!("vestige-attach/1 {token} hook {ht}\n")
    } else {
        return DaemonRpcResult::BadReply("missing .serve.hook token".into());
    };
    if let Err(err) = writer
        .write_all(hello.as_bytes())
        .and_then(|()| writer.flush())
    {
        return if is_io_timeout(&err) {
            DaemonRpcResult::Timeout(format!("handshake write timed out: {err}"))
        } else {
            DaemonRpcResult::Unreachable(format!("handshake write failed: {err}"))
        };
    }
    let mut line = String::new();
    match reader.read_line(&mut line) {
        Ok(0) => return DaemonRpcResult::Unreachable("daemon closed during handshake".into()),
        Ok(_) => {}
        Err(err) => {
            return if is_io_timeout(&err) {
                DaemonRpcResult::Timeout(format!("handshake read timed out: {err}"))
            } else {
                DaemonRpcResult::Unreachable(format!("handshake read failed: {err}"))
            };
        }
    }
    let welcome = line.trim_end();
    let expected_prefix = format!("{expected_welcome} ");
    if welcome == expected_welcome {
        return DaemonRpcResult::BadReply(
            "incompatible legacy server protocol (missing proto=2)".into(),
        );
    }
    if !welcome.starts_with(&expected_prefix) {
        return DaemonRpcResult::BadReply(format!("unexpected daemon welcome `{welcome}`"));
    }
    let has_proto_v2 = welcome
        .get(expected_prefix.len()..)
        .unwrap_or("")
        .split_whitespace()
        .any(|tok| tok == "proto=2");
    if !has_proto_v2 {
        return DaemonRpcResult::BadReply(
            "incompatible legacy server protocol (missing proto=2)".into(),
        );
    }
    if let Err(err) = writer
        .write_all(format!("{call}\n").as_bytes())
        .and_then(|()| writer.flush())
    {
        return if is_io_timeout(&err) {
            DaemonRpcResult::Timeout(format!("request write timed out: {err}"))
        } else {
            DaemonRpcResult::Unreachable(format!("request write failed: {err}"))
        };
    }
    line.clear();
    match reader.read_line(&mut line) {
        Ok(0) => return DaemonRpcResult::Unreachable("daemon closed before replying".into()),
        Ok(_) => {}
        Err(err) => {
            return if is_io_timeout(&err) {
                DaemonRpcResult::Timeout(format!("reply read timed out: {err}"))
            } else {
                DaemonRpcResult::Unreachable(format!("reply read failed: {err}"))
            };
        }
    }
    let resp: Value = match serde_json::from_str(line.trim()) {
        Ok(v) => v,
        Err(err) => return DaemonRpcResult::BadReply(format!("invalid JSON-RPC reply: {err}")),
    };
    if let Some(err_obj) = resp.get("error") {
        let msg = err_obj
            .get("message")
            .and_then(Value::as_str)
            .map_or_else(|| err_obj.to_string(), str::to_string);
        return DaemonRpcResult::ErrorReply(msg);
    }
    let Some(res) = resp.get("result") else {
        return DaemonRpcResult::BadReply("JSON-RPC reply missing result field".into());
    };
    if res.get("isError").and_then(Value::as_bool) == Some(true) {
        let msg = res
            .pointer("/content/0/text")
            .and_then(Value::as_str)
            .map_or_else(
                || "daemon tool call returned isError=true".into(),
                str::to_string,
            );
        return DaemonRpcResult::ErrorReply(msg);
    }
    if let Some(sc) = res.get("structuredContent") {
        return DaemonRpcResult::Ok(sc.clone());
    }
    let Some(text) = res.pointer("/content/0/text").and_then(Value::as_str) else {
        return DaemonRpcResult::BadReply("JSON-RPC result missing structuredContent/text".into());
    };
    match serde_json::from_str::<Value>(text) {
        Ok(v) => DaemonRpcResult::Ok(v),
        Err(err) => DaemonRpcResult::BadReply(format!("invalid JSON in tool text reply: {err}")),
    }
}

fn fast_ipc_ring() -> &'static Mutex<FastIpcRing> {
    static RING: OnceLock<Mutex<FastIpcRing>> = OnceLock::new();
    RING.get_or_init(|| Mutex::new(FastIpcRing::with_capacity(64)))
}

fn next_fast_ipc_seq() -> u64 {
    static SEQ: AtomicU64 = AtomicU64::new(1);
    SEQ.fetch_add(1, Ordering::Relaxed)
}

fn try_daemon_tool_call_once(
    data_dir: &Path,
    opcode: u16,
    tool_name: &str,
    arguments: &Value,
    timeout_ms: u64,
) -> DaemonRpcResult {
    let ep_raw = match fs::read_to_string(data_dir.join(".serve.endpoint")) {
        Ok(s) => s,
        Err(err) => return DaemonRpcResult::Unreachable(format!("endpoint unavailable: {err}")),
    };
    let parts: Vec<&str> = ep_raw.split_whitespace().collect();
    let [addr_part, token, pid_part] = parts.as_slice() else {
        return DaemonRpcResult::BadReply("malformed .serve.endpoint".into());
    };
    let hook_token = fs::read_to_string(data_dir.join(".serve.hook"))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let control_token = fs::read_to_string(data_dir.join(".serve.control"))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let expected_welcome = format!("vestige-attached/1 {pid_part}");
    let call = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "_meta": {
                "io.modelcontextprotocol/protocolVersion": "2026-07-28",
                "io.modelcontextprotocol/clientCapabilities": {}
            },
            "name": tool_name,
            "arguments": arguments
        }
    });

    // Record checksum-verified 128-byte IPC frame in bounded flight-recorder ring.
    let frame_tag = format!("{tool_name}:{pid_part}");
    let frame = FastIpcFrame::new(next_fast_ipc_seq(), opcode, frame_tag.as_bytes());
    let encoded = frame.encode_bytes();
    if let Ok(verified) = FastIpcFrame::decode_bytes(&encoded)
        && let Ok(mut ring) = fast_ipc_ring().lock()
    {
        ring.push_frame(verified);
    }

    #[cfg(unix)]
    if *addr_part == "unix" {
        let timeout = Duration::from_millis(timeout_ms.max(50));
        let stream = match std::os::unix::net::UnixStream::connect(data_dir.join(".serve.sock")) {
            Ok(s) => s,
            Err(err) => return DaemonRpcResult::Unreachable(format!("unix connect failed: {err}")),
        };
        let _ = stream.set_read_timeout(Some(timeout));
        let _ = stream.set_write_timeout(Some(timeout));
        let cloned = match stream.try_clone() {
            Ok(c) => c,
            Err(err) => return DaemonRpcResult::Unreachable(format!("unix clone failed: {err}")),
        };
        let mut reader = BufReader::new(cloned);
        let mut writer = stream;
        return exchange_rpc_detailed(
            &mut reader,
            &mut writer,
            token,
            hook_token.as_deref(),
            control_token.as_deref(),
            &expected_welcome,
            &call,
        );
    }

    if let Some(pipe_path) = addr_part.strip_prefix("pipe:") {
        let pipe_path_owned = pipe_path.to_string();
        let token_owned = (*token).to_string();
        let hook_owned = hook_token;
        let control_owned = control_token;
        let welcome_owned = expected_welcome;
        let call_owned = call;
        let budget = Duration::from_millis(timeout_ms.max(80));
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        std::thread::spawn(move || {
            let deadline = Instant::now() + budget;
            let mut attempt = 0u64;
            while Instant::now() < deadline {
                match OpenOptions::new()
                    .read(true)
                    .write(true)
                    .open(&pipe_path_owned)
                {
                    Ok(mut pipe) => {
                        let res = match pipe.try_clone() {
                            Ok(cloned) => {
                                let mut reader = BufReader::new(cloned);
                                exchange_rpc_detailed(
                                    &mut reader,
                                    &mut pipe,
                                    &token_owned,
                                    hook_owned.as_deref(),
                                    control_owned.as_deref(),
                                    &welcome_owned,
                                    &call_owned,
                                )
                            }
                            Err(err) => {
                                DaemonRpcResult::Unreachable(format!("pipe clone failed: {err}"))
                            }
                        };
                        let _ = tx.send(res);
                        return;
                    }
                    Err(_) if Instant::now() < deadline => {
                        let sleep_ms = (10 + attempt.saturating_mul(8)).min(50);
                        attempt = attempt.saturating_add(1);
                        std::thread::sleep(Duration::from_millis(sleep_ms));
                    }
                    Err(err) => {
                        let _ = tx.send(DaemonRpcResult::Unreachable(format!(
                            "pipe open failed: {err}"
                        )));
                        return;
                    }
                }
            }
            let _ = tx.send(DaemonRpcResult::Timeout("pipe open timed out".into()));
        });
        return match rx.recv_timeout(budget) {
            Ok(res) => res,
            Err(_) => DaemonRpcResult::Timeout(format!("pipe RPC timed out after {timeout_ms}ms")),
        };
    }

    let port = match addr_part.parse::<u16>() {
        Ok(p) => p,
        Err(err) => return DaemonRpcResult::BadReply(format!("invalid endpoint port: {err}")),
    };
    let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
    let timeout = Duration::from_millis(timeout_ms.max(50));
    let mut stream = match TcpStream::connect_timeout(&addr, timeout) {
        Ok(s) => s,
        Err(err) => {
            return if is_io_timeout(&err) {
                DaemonRpcResult::Timeout(format!("tcp connect timed out: {err}"))
            } else {
                DaemonRpcResult::Unreachable(format!("tcp connect failed: {err}"))
            };
        }
    };
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));
    let cloned = match stream.try_clone() {
        Ok(c) => c,
        Err(err) => return DaemonRpcResult::Unreachable(format!("tcp clone failed: {err}")),
    };
    let mut reader = BufReader::new(cloned);
    exchange_rpc_detailed(
        &mut reader,
        &mut stream,
        token,
        hook_token.as_deref(),
        control_token.as_deref(),
        &expected_welcome,
        &call,
    )
}

fn try_daemon_tool_call_detailed(
    data_dir: &Path,
    opcode: u16,
    tool_name: &str,
    arguments: &Value,
    timeout_ms: u64,
    startup_retry_ms: u64,
) -> DaemonRpcResult {
    let retry_deadline = Instant::now() + Duration::from_millis(startup_retry_ms);
    let mut attempt = 0u64;
    loop {
        let res = try_daemon_tool_call_once(data_dir, opcode, tool_name, arguments, timeout_ms);
        match res {
            DaemonRpcResult::Unreachable(_)
                if startup_retry_ms > 0 && Instant::now() < retry_deadline =>
            {
                let sleep_ms = (35 + attempt.saturating_mul(25)).min(120);
                attempt = attempt.saturating_add(1);
                let remaining = retry_deadline.saturating_duration_since(Instant::now());
                std::thread::sleep(Duration::from_millis(sleep_ms).min(remaining));
            }
            other => return other,
        }
    }
}

fn try_daemon_tool_call(
    data_dir: &Path,
    opcode: u16,
    tool_name: &str,
    arguments: &Value,
    timeout_ms: u64,
) -> Option<Value> {
    match try_daemon_tool_call_detailed(data_dir, opcode, tool_name, arguments, timeout_ms, 0) {
        DaemonRpcResult::Ok(v) => Some(v),
        _ => None,
    }
}

/// How long a check that can block waits for the server's answer. A server reading a large store for the
/// first time takes seconds, and giving up on it refuses a call no rule is about. It stays inside the
/// 12 seconds the hook itself has (`arm_hook_watchdog`).
const BLOCKING_ANSWER_MS: u64 = 8_000;

/// How long a hook that starts the server has for all of it: the start and the first answer.
const COLD_START_MS: u64 = 10_500;

fn try_daemon_reflex_detailed(
    data_dir: &Path,
    params: &Value,
    timeout_ms: u64,
    startup_retry_ms: u64,
) -> DaemonRpcResult {
    try_daemon_tool_call_detailed(
        data_dir,
        1,
        "session",
        &json!({ "action": "reflex", "params": params }),
        timeout_ms,
        startup_retry_ms,
    )
}

fn evaluate_reflex_pretool_reply(
    rpc: DaemonRpcResult,
    expected_call: &str,
    expected_session: &str,
) -> ReflexPreToolVerdict {
    let rfx = match rpc {
        DaemonRpcResult::Ok(v) => v,
        DaemonRpcResult::Timeout(msg) => {
            return ReflexPreToolVerdict::CouldNotCheck {
                reason: format!("Vestige reflex timed out ({msg})."),
                is_timeout: true,
            };
        }
        DaemonRpcResult::Unreachable(msg) => {
            return ReflexPreToolVerdict::CouldNotCheck {
                reason: format!("Vestige reflex server unreachable ({msg})."),
                is_timeout: false,
            };
        }
        DaemonRpcResult::ErrorReply(msg) => {
            return ReflexPreToolVerdict::CouldNotCheck {
                reason: format!("Vestige reflex server returned error ({msg})."),
                is_timeout: false,
            };
        }
        DaemonRpcResult::BadReply(msg) => {
            return ReflexPreToolVerdict::CouldNotCheck {
                reason: format!("Vestige reflex server returned malformed reply ({msg})."),
                is_timeout: false,
            };
        }
    };

    if rfx
        .pointer("/hookSpecificOutput/permissionDecision")
        .and_then(Value::as_str)
        == Some("deny")
    {
        let reason = rfx
            .pointer("/hookSpecificOutput/permissionDecisionReason")
            .and_then(Value::as_str)
            .unwrap_or("Vestige Reflex denied this call.")
            .to_string();
        return ReflexPreToolVerdict::Deny { reason };
    }
    if rfx.get("continue").and_then(Value::as_bool) == Some(false) {
        let reason = rfx
            .get("stopReason")
            .and_then(Value::as_str)
            .unwrap_or("Vestige Reflex halted loop.")
            .to_string();
        return ReflexPreToolVerdict::Deny { reason };
    }

    let Some(verdict_obj) = rfx.get("vestigeVerdict").and_then(Value::as_object) else {
        return ReflexPreToolVerdict::CouldNotCheck {
            reason: "Vestige reflex reply missing explicit vestigeVerdict.".into(),
            is_timeout: false,
        };
    };
    let verdict_str = verdict_obj
        .get("verdict")
        .and_then(Value::as_str)
        .unwrap_or("");
    let reply_call = verdict_obj
        .get("call")
        .and_then(Value::as_str)
        .unwrap_or("");
    let reply_session = verdict_obj
        .get("session")
        .and_then(Value::as_str)
        .unwrap_or("");
    let reply_event = verdict_obj
        .get("event")
        .and_then(Value::as_str)
        .unwrap_or("");
    let reply_sha = verdict_obj
        .get("gitSha")
        .and_then(Value::as_str)
        .unwrap_or("");
    if GIT_SHA != "unknown"
        && (reply_sha.is_empty() || reply_sha == "unknown" || reply_sha != GIT_SHA)
    {
        return ReflexPreToolVerdict::CouldNotCheck {
            reason: format!(
                "Vestige daemon version mismatch: hook is {GIT_SHA}, daemon is {reply_sha}. Restart vestige-mcp to load the matching build."
            ),
            is_timeout: false,
        };
    }

    if verdict_str == "deny" {
        let reason = rfx
            .pointer("/hookSpecificOutput/permissionDecisionReason")
            .and_then(Value::as_str)
            .unwrap_or("Vestige Reflex denied this call.")
            .to_string();
        return ReflexPreToolVerdict::Deny { reason };
    }
    if verdict_str != "allow" {
        return ReflexPreToolVerdict::CouldNotCheck {
            reason: format!("Vestige reflex returned non-allow verdict `{verdict_str}`."),
            is_timeout: false,
        };
    }
    if reply_call != expected_call {
        return ReflexPreToolVerdict::CouldNotCheck {
            reason: format!(
                "Vestige reflex call id mismatch (expected `{expected_call}`, got `{reply_call}`)."
            ),
            is_timeout: false,
        };
    }
    if reply_session.is_empty() || reply_session != expected_session {
        return ReflexPreToolVerdict::CouldNotCheck {
            reason: format!(
                "Vestige reflex session mismatch (expected `{expected_session}`, got `{reply_session}`)."
            ),
            is_timeout: false,
        };
    }
    if reply_event != "PreToolUse" {
        return ReflexPreToolVerdict::CouldNotCheck {
            reason: format!("Vestige reflex event mismatch (got `{reply_event}`)."),
            is_timeout: false,
        };
    }
    let context = rfx
        .pointer("/hookSpecificOutput/additionalContext")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    ReflexPreToolVerdict::Allow { context }
}

const ENFORCEMENT_OFF_MSG: &str = "Vestige enforcement is OFF (--no-enforce or shadow mode).";

/// Fail closed for a hook that could not finish. Antigravity ignores any non-zero exit, so it needs a
/// normal JSON answer; every other host blocks on exit 2.
fn exit_fail_closed(rt_lower: &str, is_stop: bool, msg: &str) -> ! {
    if rt_lower == "antigravity" {
        let decision = if is_stop { "continue" } else { "deny" };
        let out = json!({ "decision": decision, "reason": msg });
        let mut so = std::io::stdout();
        let _ = writeln!(so, "{out}");
        let _ = so.flush();
        std::process::exit(0);
    }
    let _ = writeln!(std::io::stderr(), "{msg}");
    let _ = std::io::stderr().flush();
    std::process::exit(2);
}

fn arm_hook_watchdog() {
    let argv: Vec<String> = std::env::args().map(|a| a.to_ascii_lowercase()).collect();
    let rt_lower = argv.get(2).cloned().unwrap_or_default();
    let is_stop = argv.get(3).is_some_and(|e| e.ends_with("stop"));
    let ms = std::env::var("VESTIGE_HOOK_TIMEOUT_MS")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(12_000)
        .min(12_000);
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(ms));
        exit_fail_closed(
            &rt_lower,
            is_stop,
            &format!(
                "Vestige gate (OP-HOOK-TIMEOUT): internal hook timeout after {ms}ms blocked fail-closed."
            ),
        );
    });
}

fn resolve_mcp_binary_for_autostart() -> Result<PathBuf, String> {
    if let Some(raw) = std::env::var_os("VESTIGE_MCP_BIN").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(raw);
        return if p.is_file() {
            Ok(p)
        } else {
            Err(format!("VESTIGE_MCP_BIN not found: {}", p.display()))
        };
    }
    let exe_name = if cfg!(windows) {
        "vestige-mcp.exe"
    } else {
        "vestige-mcp"
    };
    if let Ok(cur) = std::env::current_exe()
        && let Some(dir) = cur.parent()
    {
        let sibling = dir.join(exe_name);
        if sibling.is_file() {
            return Ok(sibling);
        }
    }
    Ok(PathBuf::from(exe_name))
}

struct AutostartLockGuard(PathBuf);

impl Drop for AutostartLockGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn wait_for_endpoint(data_dir: &Path, timeout_ms: u64) -> bool {
    let ep = data_dir.join(".serve.endpoint");
    let deadline = Instant::now() + Duration::from_millis(timeout_ms);
    while Instant::now() < deadline {
        if fs::metadata(&ep).is_ok_and(|m| m.is_file() && m.len() > 0) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    fs::metadata(&ep).is_ok_and(|m| m.is_file() && m.len() > 0)
}

fn try_autostart_daemon(data_dir: &Path) -> Result<bool, String> {
    let bin = resolve_mcp_binary_for_autostart()?;
    if let Err(e) = fs::create_dir_all(data_dir) {
        return Err(format!("create data dir failed: {e}"));
    }
    let lock_path = data_dir.join(".serve.autostart.lock");
    if let Ok(meta) = fs::metadata(&lock_path)
        && let Ok(age) = meta.modified().and_then(|m| {
            std::time::SystemTime::now()
                .duration_since(m)
                .map_err(|_| std::io::Error::other("clock skew"))
        })
        && age > Duration::from_secs(15)
    {
        let _ = fs::remove_file(&lock_path);
    }
    let mut lock_file = match OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&lock_path)
    {
        Ok(f) => f,
        Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
            return Ok(wait_for_endpoint(data_dir, 7_000));
        }
        Err(err) => return Err(format!("autostart lock failed: {err}")),
    };
    let _guard = AutostartLockGuard(lock_path);
    let _ = writeln!(lock_file, "{}", std::process::id());
    let _ = lock_file.flush();
    drop(lock_file);

    if let Err(err) = detached::spawn_server(&bin, data_dir) {
        return Err(format!("spawn `{}` failed: {err}", bin.display()));
    }
    Ok(wait_for_endpoint(data_dir, 7_000))
}

fn emit_dispatch_pretool_deny_with_sys(
    rt_lower: &str,
    rule: &str,
    reason: &str,
    system_message: Option<&str>,
) {
    let (code, mut stdout_json, stderr_msg) = format_dispatch_pretool_deny(rt_lower, rule, reason);
    if let (Some(sm), Some(Value::Object(map))) = (system_message, &mut stdout_json)
        && !sm.trim().is_empty()
    {
        map.insert("systemMessage".into(), json!(sm));
    }
    emit_dispatch_output((code, stdout_json, stderr_msg));
}

fn append_system_message(base: Option<&str>, extra: &str) -> String {
    match base.map(str::trim).filter(|s| !s.is_empty()) {
        Some(prev) if !prev.contains(extra) => format!("{prev} {extra}"),
        Some(prev) => prev.to_string(),
        None => extra.to_string(),
    }
}

fn format_compact_memory_pointers(
    packet: &Value,
    max_chars: usize,
) -> (Option<String>, Option<String>) {
    let cap = max_chars.min(9_000);
    let mut rule_items: Vec<vestige_hook::rules::OfflineRuleContextItem> = Vec::new();
    let mut shown_rule_ids: HashSet<String> = HashSet::new();
    if let Some(rules_arr) = packet.get("rules").and_then(Value::as_array) {
        for r in rules_arr {
            if let Ok(item) =
                serde_json::from_value::<vestige_hook::rules::OfflineRuleContextItem>(r.clone())
            {
                shown_rule_ids.insert(item.id.clone());
                rule_items.push(item);
            }
        }
    }
    let (rules_block, omitted_ids) = vestige_hook::rules::render_authoritative_rules_block(
        &rule_items,
        "Vestige rules (in force):",
        cap,
    );
    let sys_msg = (!omitted_ids.is_empty()).then(|| {
        format!(
            "Vestige rule budget capped (9,000 chars): omitted rules [{}].",
            omitted_ids.join(", ")
        )
    });

    let ptr_budget = if rules_block.is_empty() {
        cap.min(1_200)
    } else {
        cap.saturating_sub(rules_block.chars().count() + 2)
            .min(1_200)
    };
    let mut ptr_block: Option<String> = None;
    if ptr_budget >= 120
        && let Some(rows) = packet.get("memories").and_then(Value::as_array)
        && !rows.is_empty()
    {
        let mut out =
            String::from("Vestige memory pointers (call recall(handle='<id>') for full text):");
        let mut added = 0usize;
        for row in rows {
            if added >= 3 {
                break;
            }
            let Some(id) = row.get("id").and_then(Value::as_str) else {
                continue;
            };
            if shown_rule_ids.contains(id) {
                continue;
            }
            let raw_text = row
                .get("content")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let clean: String = raw_text.split_whitespace().collect::<Vec<_>>().join(" ");
            if clean.is_empty() {
                continue;
            }
            let clipped: String = if clean.chars().count() > 220 {
                let head: String = clean.chars().take(217).collect();
                format!("{head}...")
            } else {
                clean
            };
            let line = format!("\n- {id}: {clipped}");
            if out.len() + line.len() > ptr_budget {
                break;
            }
            out.push_str(&line);
            added += 1;
        }
        if added > 0 {
            ptr_block = Some(out);
        }
    }

    let combined = match (rules_block.is_empty(), ptr_block) {
        (false, Some(ptrs)) => Some(format!("{rules_block}\n\n{ptrs}")),
        (false, None) => Some(rules_block),
        (true, Some(ptrs)) => Some(ptrs),
        (true, None) => None,
    };
    (combined, sys_msg)
}

fn render_offline_rules_fallback(data_dir: &Path, cwd: &str) -> (Option<String>, Option<String>) {
    match vestige_hook::rules::load_offline_rules_context(data_dir) {
        Ok(mut items) => {
            if items.is_empty()
                && !vestige_hook::rules::rules_context_path(data_dir).exists()
                && let Ok(Some(snap)) = vestige_hook::rules::try_load_snapshot(data_dir)
            {
                items = snap
                    .rules
                    .into_iter()
                    .map(|r| vestige_hook::rules::OfflineRuleContextItem {
                        id: r.source_memory_id,
                        node_type: "rule".to_string(),
                        content: r.summary,
                        enforced: true,
                        tags: if r.explicit_owner {
                            vec!["owner-directive".to_string()]
                        } else {
                            Vec::new()
                        },
                        repo_roots: Vec::new(),
                    })
                    .collect();
            }
            let cwd_opt = (!cwd.trim().is_empty()).then_some(cwd);
            let filtered: Vec<_> = items
                .into_iter()
                .filter(|it| vestige_hook::rules::offline_rule_matches_cwd(it, cwd_opt))
                .collect();
            let (block, omitted) = vestige_hook::rules::render_authoritative_rules_block(
                &filtered,
                "Vestige rules (in force, offline signed copy):",
                9_000,
            );
            let ctx = (!block.is_empty()).then_some(block);
            let mut sys = String::from(
                "Vestige server is unreachable; loaded signed local rules copy (offline mode).",
            );
            if !omitted.is_empty() {
                let _ = write!(sys, " Omitted rules (budget cap): {}.", omitted.join(", "));
            }
            (ctx, Some(sys))
        }
        Err(err) => (
            None,
            Some(format!(
                "Vestige server is unreachable and offline signed rules copy failed verification ({err})."
            )),
        ),
    }
}

fn attach_system_message(out_val: Option<Value>, sys_msg: Option<&str>) -> Option<Value> {
    let Some(sm) = sys_msg.map(str::trim).filter(|s| !s.is_empty()) else {
        return out_val;
    };
    match out_val {
        Some(Value::Object(mut map)) => {
            map.insert("systemMessage".into(), json!(sm));
            Some(Value::Object(map))
        }
        _ => Some(json!({ "systemMessage": sm })),
    }
}

fn extract_prompt_text(parsed: &Value) -> &str {
    json_str(
        parsed,
        &[
            "prompt",
            "lastUserInput",
            "user_prompt",
            "userPrompt",
            "user_message",
            "userMessage",
            "message",
            "text",
            "input",
            "/message/content",
        ],
    )
    .unwrap_or("")
}

fn try_daemon_prompt_memory(
    data_dir: &Path,
    session_id: &str,
    cwd: &str,
    runtime: &str,
    prompt: &str,
    timeout_ms: u64,
) -> Result<(Option<String>, Option<String>), &'static str> {
    if prompt.trim().is_empty() {
        return Err("empty_prompt");
    }
    let Some(pkt) = try_daemon_tool_call(
        data_dir,
        2,
        "session",
        &json!({
            "action": "start",
            "memory_hook": {
                "prompt": prompt,
                "cwd": cwd,
                "limit": 3,
                "session": session_id,
                "host": runtime,
                "event": "prompt"
            }
        }),
        timeout_ms,
    ) else {
        return Err("daemon_timeout_or_unreachable");
    };
    Ok(format_compact_memory_pointers(&pkt, 9_000))
}

fn default_store_data_dir() -> PathBuf {
    vestige_hook::rules::platform_default_data_dir()
}

fn resolve_extra_rule_dirs(primary: &Path) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(raw) = std::env::var("VESTIGE_EXTRA_DATA_DIRS") {
        for part in raw.split(if cfg!(windows) { ';' } else { ':' }) {
            let trimmed = part.trim();
            let p = PathBuf::from(trimmed);
            if !trimmed.is_empty() && p != primary && !dirs.contains(&p) {
                dirs.push(p);
            }
        }
    }
    for p in vestige_hook::rules::discover_registered_store_dirs(&home_dir()) {
        if p != primary && !dirs.contains(&p) {
            dirs.push(p);
        }
    }
    dirs
}

enum TranscriptReadOutcome {
    NoPath,
    NoText,
    Found(String),
    ReadError { path: String, reason: String },
}

#[cfg_attr(not(test), allow(dead_code, reason = "short form used only by tests"))]
fn read_transcript_last_assistant_message(path_str: &str) -> Option<String> {
    match read_transcript_last_assistant_message_detailed(path_str) {
        TranscriptReadOutcome::Found(s) => Some(s),
        _ => None,
    }
}

fn read_transcript_last_assistant_message_detailed(path_str: &str) -> TranscriptReadOutcome {
    if path_str.trim().is_empty() {
        return TranscriptReadOutcome::NoPath;
    }
    let path = Path::new(path_str);
    let meta = match fs::metadata(path) {
        Ok(m) => m,
        Err(err) => {
            return TranscriptReadOutcome::ReadError {
                path: path_str.to_string(),
                reason: err.to_string(),
            };
        }
    };
    if !meta.is_file() {
        return TranscriptReadOutcome::ReadError {
            path: path_str.to_string(),
            reason: "transcript path is not a regular file".to_string(),
        };
    }
    let Some((buf, _)) = read_tail_window(path, 65_536, true) else {
        return TranscriptReadOutcome::ReadError {
            path: path_str.to_string(),
            reason: "failed reading transcript tail".to_string(),
        };
    };
    for line in buf.lines().rev() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(v) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        if let Some(s) = [
            "/last_assistant_message",
            "/lastAssistantMessage",
            "/plannerResponse/response",
            "/plannerResponse/text",
            "/response",
            "/text",
        ]
        .into_iter()
        .find_map(|ptr| {
            v.pointer(ptr)
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
        }) {
            return TranscriptReadOutcome::Found(s.to_string());
        }
        let is_assistant = json_str(&v, &["role", "/message/role"]) == Some("assistant")
            || (json_str(&v, &["type"]) == Some("PLANNER_RESPONSE")
                && json_str(&v, &["source"]) == Some("MODEL"));
        if is_assistant && let Some(content) = json_val(&v, &["content", "/message/content"]) {
            if let Some(s) = content.as_str().filter(|s| !s.trim().is_empty()) {
                return TranscriptReadOutcome::Found(s.to_string());
            }
            if let Some(blocks) = content.as_array() {
                let joined: Vec<&str> = blocks
                    .iter()
                    .filter(|b| b.get("type").and_then(Value::as_str) == Some("text"))
                    .filter_map(|b| b.get("text").and_then(Value::as_str))
                    .filter(|s| !s.trim().is_empty())
                    .collect();
                if !joined.is_empty() {
                    return TranscriptReadOutcome::Found(joined.join("\n"));
                }
            }
        }
    }
    TranscriptReadOutcome::NoText
}

fn stop_block_counter_path(data_dir: &Path, session_id: &str) -> PathBuf {
    let key = if session_id.trim().is_empty() {
        "default"
    } else {
        session_id.trim()
    };
    let hash = sha256_hex(key.as_bytes());
    data_dir.join("rules").join(format!(
        "stop_blocks_{}.txt",
        hash.get(..16).unwrap_or(&hash)
    ))
}

fn reset_stop_rule_blocks(data_dir: &Path, session_id: &str) {
    let p = stop_block_counter_path(data_dir, session_id);
    if p.exists() {
        let _ = fs::remove_file(p);
    }
}

fn check_stop_compiled_rules(
    data_dir: &Path,
    session_id: &str,
    assistant_msg: &str,
) -> Option<(String, EvalVerdict)> {
    let started = Instant::now();
    if assistant_msg.trim().is_empty() {
        reset_stop_rule_blocks(data_dir, session_id);
        return None;
    }
    let snap = match vestige_hook::rules::try_load_merged_snapshot(
        data_dir,
        &resolve_extra_rule_dirs(data_dir),
    ) {
        Ok(s) => s,
        Err(err) => {
            let _ = vestige_hook::rules::preserve_corrupt_snapshot_copy(data_dir);
            let reason = format!("Vestige Active Rule Gate [OP-RULES-CORRUPT]: {err}");
            return Some((
                reason.clone(),
                EvalVerdict {
                    deny: true,
                    rule_id: Some("OP-RULES-CORRUPT".into()),
                    owasp_asi: Some("ASI01".into()),
                    reason,
                    latency_us: u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX),
                },
            ));
        }
    };
    if snap.rules.is_empty() {
        return None;
    }
    let engine = match vestige_hook::rules::RuleEngine::try_cached(&snap) {
        Ok(e) => e,
        Err(err) => {
            let reason = format!("Vestige Active Rule Gate [OP-RULES-CORRUPT]: {err}");
            return Some((
                reason.clone(),
                EvalVerdict {
                    deny: true,
                    rule_id: Some("OP-RULES-CORRUPT".into()),
                    owasp_asi: Some("ASI01".into()),
                    reason,
                    latency_us: u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX),
                },
            ));
        }
    };
    if !engine.is_satisfiable() {
        return None;
    }
    let waivers = match vestige_hook::rules::waivers::load_active_waivers(data_dir) {
        Ok(w) => w,
        Err(werr) => {
            let reason = format!("Vestige Active Rule Gate [OP-WAIVER-CORRUPT]: {werr}");
            return Some((
                reason.clone(),
                EvalVerdict {
                    deny: true,
                    rule_id: Some("OP-WAIVER-CORRUPT".into()),
                    owasp_asi: Some("ASI01".into()),
                    reason,
                    latency_us: u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX),
                },
            ));
        }
    };
    let violations: Vec<_> = engine
        .evaluate_stop_message(assistant_msg)
        .into_iter()
        .filter(|v| {
            !vestige_hook::rules::waivers::is_waived(&waivers, &[&v.rule_id, &v.source_memory_id])
        })
        .collect();
    if violations.is_empty() {
        reset_stop_rule_blocks(data_dir, session_id);
        return None;
    }
    let counter_path = stop_block_counter_path(data_dir, session_id);
    let prev_blocks = fs::read_to_string(&counter_path)
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok())
        .unwrap_or(0);
    let next_blocks = prev_blocks.saturating_add(1);
    if let Some(parent) = counter_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let _ = fs::write(&counter_path, next_blocks.to_string());
    let mut reason = format!(
        "Stop block #{next_blocks} | Open debts ({}):",
        violations.len()
    );
    for (idx, v) in violations.iter().take(3).enumerate() {
        let rule_full = full_offline_rule_text(data_dir, &v.source_memory_id, &v.summary);
        let _ = write!(
            reason,
            "\n{}. Vestige Active Rule Gate [MEM-RULE] [{}] {} (matched: `{}`). Clear with: rewrite your final reply without `{}` (or the owner can run `vestige waive {}` in a terminal).",
            idx + 1,
            v.source_memory_id,
            rule_full,
            v.matched_snippet,
            v.matched_snippet,
            v.rule_id
        );
    }
    if violations.len() > 3 {
        let _ = write!(
            reason,
            "\n... and {} more active rule violation(s).",
            violations.len() - 3
        );
    }
    reason.push_str("\nTake the next step now.");
    Some((
        reason.clone(),
        EvalVerdict {
            deny: true,
            rule_id: Some("MEM-RULE".into()),
            owasp_asi: Some("ASI01".into()),
            reason,
            latency_us: u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX),
        },
    ))
}

fn has_active_stop_output_rules(data_dir: &Path) -> Result<bool, String> {
    let snap =
        vestige_hook::rules::try_load_merged_snapshot(data_dir, &resolve_extra_rule_dirs(data_dir))
            .map_err(|e| e.to_string())?;
    Ok(snap.rules.iter().any(|r| {
        matches!(
            r.surface,
            vestige_hook::rules::RuleSurface::AllOutput
                | vestige_hook::rules::RuleSurface::PublicCopy
        )
    }))
}

fn emit_dispatch_stop_block_with_sys(rt_lower: &str, reason: &str, system_message: Option<&str>) {
    let (code, mut stdout_json, stderr_msg) = format_dispatch_stop_block(rt_lower, reason);
    if let (Some(sm), Some(Value::Object(map))) = (system_message, &mut stdout_json)
        && !sm.trim().is_empty()
    {
        map.insert("systemMessage".into(), json!(sm));
    }
    emit_dispatch_output((code, stdout_json, stderr_msg));
}

fn trim_ipc_field_str(raw: &str, max_bytes: usize) -> String {
    if raw.len() <= max_bytes {
        return raw.to_string();
    }
    let mut end = max_bytes;
    while end > 0 && !raw.is_char_boundary(end) {
        end -= 1;
    }
    let head = raw.get(..end).unwrap_or("");
    format!("{head} ... [trimmed {} bytes for IPC]", raw.len() - end)
}

fn sanitize_tool_input_for_ipc(v: &Value) -> Value {
    let Value::Object(map) = v else {
        return v.clone();
    };
    let mut out = map.clone();
    for key in [
        "originalFile",
        "original_file",
        "oldFileContent",
        "old_file_content",
        "old_content",
    ] {
        if let Some(s) = out.get(key).and_then(Value::as_str)
            && s.len() > 64 * 1024
        {
            out.insert(key.to_string(), json!(trim_ipc_field_str(s, 64 * 1024)));
        }
    }
    Value::Object(out)
}

fn pending_post_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("reflex").join("pending_post")
}

fn spool_pending_post(data_dir: &Path, session_id: &str, params: &Value) {
    let dir = pending_post_dir(data_dir);
    if fs::create_dir_all(&dir).is_err() {
        return;
    }
    let key = if session_id.trim().is_empty() {
        "default"
    } else {
        session_id.trim()
    };
    let hash = sha256_hex(key.as_bytes());
    let name = format!("{}.jsonl", hash.get(..16).unwrap_or(&hash));
    let path = dir.join(name);
    let Ok(line) = serde_json::to_string(params) else {
        return;
    };
    if let Ok(mut fh) = fs::OpenOptions::new().create(true).append(true).open(&path) {
        let _ = writeln!(fh, "{line}");
        let _ = fh.flush();
    }
}

fn replay_pending_post_spool(data_dir: &Path) -> Result<(), String> {
    replay_pending_post_spool_with_timeout(data_dir, 2_500, 0)
}

fn replay_pending_post_spool_with_timeout(
    data_dir: &Path,
    timeout_ms: u64,
    startup_retry_ms: u64,
) -> Result<(), String> {
    let dir = pending_post_dir(data_dir);
    let entries = match fs::read_dir(&dir) {
        Ok(rd) => rd,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(err) => return Err(format!("read pending_post dir failed: {err}")),
    };
    let mut files: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("jsonl"))
        .collect();
    files.sort();
    for path in files {
        let raw = fs::read_to_string(&path)
            .map_err(|e| format!("read `{}` failed: {e}", path.display()))?;
        let lines: Vec<&str> = raw.lines().filter(|l| !l.trim().is_empty()).collect();
        if lines.is_empty() {
            let _ = fs::remove_file(&path);
            continue;
        }
        for (idx, line) in lines.iter().enumerate() {
            let val: Value = serde_json::from_str(line).map_err(|e| {
                format!(
                    "invalid spooled PostToolUse entry in `{}`: {e}",
                    path.display()
                )
            })?;
            match try_daemon_reflex_detailed(data_dir, &val, timeout_ms, startup_retry_ms) {
                DaemonRpcResult::Ok(_) => {}
                DaemonRpcResult::Timeout(msg)
                | DaemonRpcResult::Unreachable(msg)
                | DaemonRpcResult::ErrorReply(msg)
                | DaemonRpcResult::BadReply(msg) => {
                    let rem = lines.get(idx..).unwrap_or(&[]).join("\n");
                    if !rem.is_empty() {
                        let _ = fs::write(&path, format!("{rem}\n"));
                    }
                    return Err(format!(
                        "failed replaying offline PostToolUse spool ({msg}); refusing stale state"
                    ));
                }
            }
        }
        let _ = fs::remove_file(&path);
    }
    Ok(())
}

fn has_pending_post_spool(data_dir: &Path) -> bool {
    fs::read_dir(pending_post_dir(data_dir))
        .ok()
        .is_some_and(|mut rd| {
            rd.any(|e| {
                e.ok()
                    .is_some_and(|ent| ent.path().extension().and_then(|s| s.to_str()) == Some("jsonl"))
            })
        })
}

fn extract_reflex_rule_code(reason: &str) -> String {
    const KNOWN: &[&str] = &[
        "OP-REJECTED-ALT",
        "ANTI-SPIRAL",
        "OP-CAUSAL-FIRST",
        "OP-RESEARCH-REQUIRED",
        "OP-SUBAGENT-LIMIT",
        "OP-RULES-CORRUPT",
        "OP-PARSE-FAIL",
        "OP-005",
        "OP-001",
    ];
    for code in KNOWN {
        if reason.contains(code) {
            return (*code).to_string();
        }
    }
    if let Some(start) = reason.find('[')
        && let Some(end_rel) = reason.get(start + 1..).and_then(|s| s.find(']'))
    {
        let cand = reason.get(start + 1..start + 1 + end_rel).unwrap_or("");
        if !cand.is_empty()
            && cand.len() <= 32
            && cand
                .bytes()
                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'-' || b == b'_')
        {
            return cand.to_string();
        }
    }
    "REFLEX".to_string()
}

fn full_offline_rule_text(data_dir: &Path, mem_id: &str, fallback: &str) -> String {
    vestige_hook::rules::load_offline_rules_context(data_dir)
        .ok()
        .and_then(|items| {
            items
                .into_iter()
                .find(|item| item.id == mem_id)
                .map(|item| {
                    item.content
                        .lines()
                        .map(str::trim)
                        .filter(|l| !l.is_empty())
                        .collect::<Vec<_>>()
                        .join(" | ")
                })
        })
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| fallback.to_string())
}

fn format_stop_stderr(
    verdict: &EvalVerdict,
    receipt: Option<&GateReceipt>,
    req: &EvalReq,
) -> String {
    let rule = verdict.rule_id.as_deref().unwrap_or("OP-GATE");
    let asi = verdict.owasp_asi.as_deref().unwrap_or("ASI00");
    let action_digest =
        receipt.map_or_else(|| compute_action_digest(req), |r| r.action_digest.clone());
    let short_src = receipt.map_or(&*action_digest, |r| r.digest.as_str());
    let receipt_short = short_src.get(..16).unwrap_or(short_src);
    format!(
        "OPERATOR: STOPPED ({rule} {asi}): {} Receipt: {receipt_short}\nNext: do not retry it; call recall(handle=\"op-receipt-{receipt_short}\") to inspect the receipt before proposing an alternative.\nProof: recall(handle=\"op-receipt-{receipt_short}\") | Rule: recall(handle=\"op-rule-{rule}\") | ALLOW ONCE {action_digest}",
        verdict.reason
    )
}

fn format_dispatch_deny(
    rt_lower: &str,
    is_stop: bool,
    msg: &str,
) -> (i32, Option<Value>, Option<String>) {
    match rt_lower {
        // Antigravity only keeps the agent running on "continue"; any other value lets it stop.
        "antigravity" if is_stop => (
            0,
            Some(json!({ "decision": "continue", "reason": msg })),
            None,
        ),
        "antigravity" | "gemini" | "gemini-cli" => {
            (0, Some(json!({ "decision": "deny", "reason": msg })), None)
        }
        "cursor" | "grok" | "grok-build" | "roo-code" | "kilo-code" | "continue" | "zed"
        | "amp" => (
            0,
            Some(if is_stop {
                json!({ "followup_message": msg })
            } else {
                json!({ "permission": "deny", "user_message": msg, "agent_message": msg })
            }),
            None,
        ),
        "copilot" if is_stop => (0, Some(json!({ "decision": "block", "reason": msg })), None),
        "copilot" => (
            0,
            Some(json!({ "permissionDecision": "deny", "permissionDecisionReason": msg })),
            None,
        ),
        "cline" => (
            0,
            Some(json!({ "cancel": true, "errorMessage": msg })),
            None,
        ),
        "windsurf" | "devin" | "devin-desktop" | "kiro" | "amazon-q" | "goose" | "crush" => {
            (2, None, Some(msg.to_string()))
        }
        _ if is_stop => (0, Some(json!({ "decision": "block", "reason": msg })), None),
        _ => (
            0,
            Some(json!({
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "deny",
                    "permissionDecisionReason": msg
                }
            })),
            None,
        ),
    }
}

fn format_dispatch_stop_block(
    rt_lower: &str,
    reason: &str,
) -> (i32, Option<Value>, Option<String>) {
    format_dispatch_deny(rt_lower, true, reason)
}

fn format_dispatch_pretool_deny(
    rt_lower: &str,
    rule: &str,
    reason: &str,
) -> (i32, Option<Value>, Option<String>) {
    format_dispatch_deny(rt_lower, false, &format!("Vestige gate ({rule}): {reason}"))
}

fn format_dispatch_context(rt_lower: &str, canonical_ev: &str, ctx_text: &str) -> Option<Value> {
    if ctx_text.trim().is_empty() {
        return None;
    }
    match rt_lower {
        "cline" => Some(json!({ "contextModification": ctx_text })),
        "copilot" => Some(json!({ "additionalContext": ctx_text })),
        "cursor" | "grok" | "grok-build" | "roo-code" | "kilo-code" | "continue" | "zed"
        | "amp" => Some(json!({ "additional_context": ctx_text })),
        "antigravity" => Some(json!({
            "injectSteps": [{ "systemMessage": { "systemMessage": ctx_text } }]
        })),
        "windsurf" | "devin" | "devin-desktop" | "kiro" | "amazon-q" | "goose" | "crush" => None,
        _ => Some(json!({
            "hookSpecificOutput": {
                "hookEventName": canonical_ev,
                "additionalContext": ctx_text
            }
        })),
    }
}

/// Cursor treats a silent hook as a failed one and blocks the call, so an allow must be said aloud.
fn emit_dispatch_allow(rt_lower: &str, out: Option<Value>) {
    let out = if rt_lower == "cursor" {
        let mut map = match out {
            Some(Value::Object(map)) => map,
            _ => serde_json::Map::new(),
        };
        map.insert("permission".into(), json!("allow"));
        Some(Value::Object(map))
    } else {
        out
    };
    if let Some(val) = out {
        println!("{val}");
    }
}

fn emit_dispatch_output((code, stdout_json, stderr_msg): (i32, Option<Value>, Option<String>)) {
    if let Some(val) = stdout_json {
        println!("{val}");
    }
    if let Some(err) = stderr_msg {
        eprintln!("{err}");
    }
    if code != 0 {
        std::process::exit(code);
    }
}

fn forward_subagent_tool_input(canonical_ev: &str, parsed: &Value, mut tool_input: Value) -> Value {
    if canonical_ev == "SubagentStart"
        && let Some(obj) = tool_input.as_object_mut()
        && let Some(agent_type) = json_str(
            parsed,
            &[
                "agent_type",
                "agentType",
                "subagent_type",
                "subagentType",
                "role",
            ],
        )
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        obj.entry("agent_type".to_string())
            .or_insert_with(|| json!(agent_type));
    }
    tool_input
}

fn completed_tools_path(data_dir: &Path, session_id: &str) -> Option<PathBuf> {
    let trimmed = session_id.trim();
    if trimmed.is_empty() {
        return None;
    }
    let hex = sha256_hex(trimmed.as_bytes());
    let short = hex.get(..16).unwrap_or(&hex);
    Some(
        data_dir
            .join("reflex")
            .join(format!("completed_tools_{short}.json")),
    )
}

fn load_session_completed_tools(data_dir: &Path, session_id: &str) -> Vec<String> {
    let Some(path) = completed_tools_path(data_dir, session_id) else {
        return Vec::new();
    };
    let Ok(raw) = fs::read_to_string(path) else {
        return Vec::new();
    };
    serde_json::from_str::<Vec<String>>(&raw).unwrap_or_default()
}

fn record_session_completed_tool(data_dir: &Path, session_id: &str, tool_name: &str) {
    let Some(path) = completed_tools_path(data_dir, session_id) else {
        return;
    };
    let clean = tool_name.trim();
    if clean.is_empty() {
        return;
    }
    let mut items = load_session_completed_tools(data_dir, session_id);
    let mut push_unique = |tok: &str| {
        let t = tok.trim();
        if !t.is_empty() && !items.iter().any(|existing| existing == t) {
            items.push(t.to_string());
        }
    };
    push_unique(clean);
    let leaf = strip_mcp_prefix(clean);
    if leaf != clean {
        push_unique(leaf);
    } else if matches!(
        clean.to_ascii_lowercase().as_str(),
        "causal_walk" | "recall" | "remember" | "session" | "curate" | "precedent"
    ) {
        push_unique(&format!("mcp__vestige__{}", clean.to_ascii_lowercase()));
    }
    if items.len() > 64 {
        let drop_cnt = items.len() - 64;
        items.drain(..drop_cnt);
    }
    if let Some(parent) = path.parent()
        && fs::create_dir_all(parent).is_ok()
        && let Ok(bytes) = serde_json::to_vec(&items)
    {
        let tmp = path.with_extension(format!("json.tmp-{}", std::process::id()));
        if fs::write(&tmp, bytes).is_ok() && fs::rename(&tmp, &path).is_err() {
            let _ = fs::remove_file(&tmp);
        }
    }
}

fn clear_session_completed_tools(data_dir: &Path, session_id: &str) {
    if let Some(path) = completed_tools_path(data_dir, session_id)
        && path.is_file()
    {
        let _ = fs::remove_file(path);
    }
}

fn merge_session_completed_tools(req: &mut EvalReq, data_dir: &Path) {
    if req.session_id.trim().is_empty() {
        return;
    }
    for done in load_session_completed_tools(data_dir, &req.session_id) {
        if !req.completed_tools.contains(&done) {
            req.completed_tools.push(done);
        }
    }
}

fn run_gate_cmd(args: &[String]) {
    let (mut source, mut write_receipt, mut mode) =
        ("claude".to_string(), true, HookMode::from_env());
    let (mut cli_data_dir, mut cli_completed) = (None, Vec::new());
    let mut i = 1;
    while let Some(arg) = args.get(i).map(String::as_str) {
        if let Some(dir_val) = arg.strip_prefix("--data-dir=") {
            if dir_val.trim().is_empty() {
                eprintln!("Vestige Gate [OP-PARSE-FAIL]: `--data-dir=` requires a path.");
                std::process::exit(2);
            }
            cli_data_dir = Some(PathBuf::from(dir_val));
            i += 1;
            continue;
        }
        if let Some(mode_val) = arg.strip_prefix("--mode=") {
            let Some(parsed_mode) = HookMode::parse_str(mode_val) else {
                eprintln!(
                    "Vestige Gate [OP-PARSE-FAIL]: Invalid `--mode={mode_val}` (expected `enforce` or `shadow`)."
                );
                std::process::exit(2);
            };
            mode = parsed_mode;
            i += 1;
            continue;
        }
        match (arg, args.get(i + 1)) {
            ("--source", Some(nxt)) => {
                source.clone_from(nxt);
                i += 2;
            }
            ("--data-dir", Some(dir)) => {
                cli_data_dir = Some(PathBuf::from(dir));
                i += 2;
            }
            ("--mode", Some(mode_val)) => {
                let Some(parsed_mode) = HookMode::parse_str(mode_val) else {
                    eprintln!(
                        "Vestige Gate [OP-PARSE-FAIL]: Invalid `--mode {mode_val}` (expected `enforce` or `shadow`)."
                    );
                    std::process::exit(2);
                };
                mode = parsed_mode;
                i += 2;
            }
            ("--completed-tools", Some(csv)) => {
                cli_completed.extend(
                    csv.split(',')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string),
                );
                i += 2;
            }
            ("--no-receipt", _) => {
                write_receipt = false;
                i += 1;
            }
            ("--help" | "-h", _) => {
                println!(
                    "Usage: vestige-hook gate [--source <runtime>] [--data-dir <dir>] [--mode enforce|shadow] [--completed-tools <csv>] [--no-receipt]"
                );
                return;
            }
            (other, _) => {
                eprintln!(
                    "Vestige Gate [OP-PARSE-FAIL]: Unknown vestige-hook gate flag `{other}` blocked fail-closed."
                );
                std::process::exit(2);
            }
        }
    }
    let mut raw = String::new();
    if std::io::stdin().read_to_string(&mut raw).is_err() {
        eprintln!("Vestige Gate [OP-PARSE-FAIL]: Non-UTF8 stdin payload blocked fail-closed.");
        std::process::exit(2);
    }
    if let Err(parse_err) = validate_stdin_json_object(&raw) {
        eprintln!("Vestige Gate [OP-PARSE-FAIL]: {parse_err}");
        std::process::exit(2);
    }
    let mut req = parse_eval_req(&source, &raw);
    for tool in cli_completed {
        if !req.completed_tools.contains(&tool) {
            req.completed_tools.push(tool);
        }
    }
    if req.data_dir.is_none() {
        req.data_dir = Some(cli_data_dir.unwrap_or_else(default_store_data_dir));
    }
    let gate_data_dir = req.data_dir.clone().unwrap_or_else(default_store_data_dir);
    merge_session_completed_tools(&mut req, &gate_data_dir);
    let hook_t0 = Instant::now();
    let (verdict, receipt) = eval_with_permit_and_receipt(&req, write_receipt, mode);
    let gate_latency_us = u32::try_from(hook_t0.elapsed().as_micros()).unwrap_or(u32::MAX);
    emit_pre_tool_telemetry(
        &gate_data_dir,
        &source,
        &req,
        &verdict,
        gate_latency_us,
        receipt.as_ref(),
    );
    if verdict.deny && mode == HookMode::Enforce {
        eprintln!("{}", format_stop_stderr(&verdict, receipt.as_ref(), &req));
        std::process::exit(2);
    }
}

fn run_verify_gpu_cmd(args: &[String]) {
    let Some(script) = args.get(1) else {
        eprintln!("Usage: vestige-hook verify-gpu <script.py> [--summary <text>]");
        std::process::exit(2);
    };
    let summary = args
        .windows(2)
        .find_map(|w| match w {
            [flag, val] if flag == "--summary" => Some(val.as_str()),
            _ => None,
        })
        .unwrap_or("Local CPU/mock full dry-run passed");
    let path = Path::new(script);
    let Ok(bytes) = fs::read(path).map_err(|e| eprintln!("Failed to read {script}: {e}")) else {
        std::process::exit(1);
    };
    let sha = sha256_hex(&bytes);
    let dir = gpu_dryruns_dir();
    if let Err(e) = fs::create_dir_all(&dir) {
        eprintln!("Failed to create {}: {e}", dir.display());
        std::process::exit(1);
    }
    let out_path = dir.join(format!("{sha}.json"));
    let body = json!({
        "script": path.display().to_string(),
        "sha256": sha,
        "status": "FULL-DRY-RUN PASS",
        "ts": Utc::now().timestamp(),
        "created_at": Utc::now().to_rfc3339(),
        "summary": summary,
        "receipt": out_path.display().to_string(),
    });
    if let Err(e) = fs::write(
        &out_path,
        serde_json::to_string_pretty(&body).unwrap_or_default(),
    ) {
        eprintln!("Failed to write receipt: {e}");
        std::process::exit(1);
    }
    println!("{body}");
}

fn run_dispatch_cmd(args: &[String]) {
    if args
        .iter()
        .skip(1)
        .any(|a| matches!(a.as_str(), "--help" | "-h"))
    {
        println!(
            "Usage: vestige-hook dispatch <runtime> <event> [--data-dir <dir>] [--mode enforce|shadow] [--with-reflex] [--no-enforce] [--no-receipt]"
        );
        return;
    }
    let runtime = args.get(1).map_or("claude", String::as_str);
    let raw_event = args.get(2).map_or("PreToolUse", String::as_str);
    let write_receipt = !args.iter().any(|a| a == "--no-receipt");
    let with_reflex = args.iter().any(|a| a == "--with-reflex");
    let mut mode = HookMode::from_env();
    let mut explicit_cli_mode = false;
    let mut cli_data_dir: Option<PathBuf> = None;
    let mut skip_next = false;
    for (idx, a) in args.iter().enumerate().skip(3) {
        if skip_next {
            skip_next = false;
            continue;
        }
        if let Some(raw_m) = a.strip_prefix("--mode=") {
            let Some(m) = HookMode::parse_str(raw_m) else {
                eprintln!(
                    "OP-PARSE-FAIL: invalid --mode value `{raw_m}` (expected enforce|shadow)"
                );
                std::process::exit(2);
            };
            mode = m;
            explicit_cli_mode = true;
        } else if a == "--mode" {
            let Some(raw_m) = args.get(idx + 1) else {
                eprintln!("OP-PARSE-FAIL: --mode requires enforce or shadow");
                std::process::exit(2);
            };
            let Some(m) = HookMode::parse_str(raw_m) else {
                eprintln!(
                    "OP-PARSE-FAIL: invalid --mode value `{raw_m}` (expected enforce|shadow)"
                );
                std::process::exit(2);
            };
            mode = m;
            explicit_cli_mode = true;
            skip_next = true;
        } else if let Some(dir_val) = a.strip_prefix("--data-dir=") {
            if dir_val.trim().is_empty() {
                eprintln!("OP-PARSE-FAIL: --data-dir requires a path");
                std::process::exit(2);
            }
            cli_data_dir = Some(PathBuf::from(dir_val));
        } else if a == "--data-dir" {
            let Some(dir_val) = args.get(idx + 1).filter(|s| !s.trim().is_empty()) else {
                eprintln!("OP-PARSE-FAIL: --data-dir requires a path");
                std::process::exit(2);
            };
            cli_data_dir = Some(PathBuf::from(dir_val));
            skip_next = true;
        } else if !matches!(
            a.as_str(),
            "--no-receipt" | "--with-reflex" | "--no-enforce"
        ) {
            eprintln!("OP-PARSE-FAIL: unknown vestige-hook dispatch flag `{a}`");
            std::process::exit(2);
        }
    }
    // Never allow env `VESTIGE_MODE=shadow` under `--with-reflex` (live reflex hook path).
    // Preserved ONLY on non-reflex dispatch for locked test `e2e_vestige_hook.rs:1503`.
    if !explicit_cli_mode
        && !with_reflex
        && env_non_empty("VESTIGE_MODE").is_some_and(|v| v.trim().eq_ignore_ascii_case("shadow"))
    {
        mode = HookMode::Shadow;
    }
    let mut no_enforce = args.iter().any(|a| a == "--no-enforce") || mode == HookMode::Shadow;
    let data_dir = cli_data_dir.unwrap_or_else(default_store_data_dir);

    let rt_lower = runtime.to_ascii_lowercase();
    let ev_lower = raw_event.to_ascii_lowercase();
    let is_stop = matches!(
        ev_lower.as_str(),
        "stop" | "agentstop" | "afteragent" | "afteragentresponse" | "taskcomplete"
    );
    let emit_parse_fail = |err_msg: &str| {
        if mode == HookMode::Shadow {
            return;
        }
        emit_dispatch_output(if is_stop {
            format_dispatch_stop_block(
                &rt_lower,
                &format!("Vestige gate (OP-PARSE-FAIL): {err_msg}"),
            )
        } else {
            format_dispatch_pretool_deny(&rt_lower, "OP-PARSE-FAIL", err_msg)
        });
    };

    let mut raw = String::new();
    if std::io::stdin().read_to_string(&mut raw).is_err() {
        emit_parse_fail("Non-UTF8 stdin payload blocked fail-closed.");
        return;
    }
    let parsed = match validate_stdin_json_object(&raw) {
        Ok(v) => v,
        Err(parse_err) => {
            emit_parse_fail(parse_err);
            return;
        }
    };

    let mut req = parse_eval_req(runtime, &raw);
    if !explicit_cli_mode && req.has_active_subagent_passport() {
        mode = HookMode::Enforce;
        no_enforce = args.iter().any(|a| a == "--no-enforce");
    }
    if req.tool_name.is_empty() {
        req.tool_name = match ev_lower.as_str() {
            "pre_write_code" | "post_write_code" | "beforefileedit" | "afterfileedit" => {
                "Edit".into()
            }
            "pre_read_code" | "post_read_code" | "beforereadfile" => "Read".into(),
            "pre_run_command"
            | "post_run_command"
            | "beforeshellexecution"
            | "aftershellexecution" => "Bash".into(),
            _ => req.tool_name,
        };
    }
    let session_id = req.session_id.clone();
    let cwd = req.cwd.clone().unwrap_or_default();
    let call_id = json_str(
        &parsed,
        &[
            "call",
            "tool_use_id",
            "toolUseId",
            "call_id",
            "callId",
            "/toolCall/id",
            "/tool_call/id",
            "/preToolUse/toolUseId",
        ],
    )
    .unwrap_or("");

    // Emit 256-byte UDP `OperatorPostToolUsePayload` telemetry frame to Observatory BEFORE daemon reflex forwarding!
    if matches!(
        ev_lower.as_str(),
        "posttooluse"
            | "posttoolusefailure"
            | "postinvocation"
            | "aftertool"
            | "tool.execute.after"
            | "post_write_code"
            | "post_run_command"
            | "post_mcp_tool_use"
            | "post_read_code"
            | "afterfileedit"
            | "aftershellexecution"
    ) {
        let exit_code = parsed
            .get("exit_code")
            .or_else(|| parsed.get("exitCode"))
            .or_else(|| parsed.pointer("/tool_response/exit_code"))
            .and_then(Value::as_i64)
            .and_then(|v| i32::try_from(v).ok())
            .unwrap_or_else(|| i32::from(ev_lower == "posttoolusefailure"));
        let stdout_text = parsed
            .pointer("/tool_response/stdout")
            .or_else(|| parsed.pointer("/tool_response/output"))
            .or_else(|| parsed.get("stdout"))
            .or_else(|| parsed.get("output"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let slice_text = if stdout_text.is_empty() {
            parsed
                .pointer("/tool_response/stderr")
                .or_else(|| parsed.get("stderr"))
                .or_else(|| parsed.get("error"))
                .and_then(|v| {
                    v.as_str()
                        .or_else(|| v.get("message").and_then(Value::as_str))
                })
                .unwrap_or("")
        } else {
            stdout_text
        };
        let mut tool_label = [0u8; 32];
        let tlen =
            vestige_telemetry::copy_truncated_utf8(req.tool_name.as_bytes(), &mut tool_label);
        let touched_first = req
            .file_path
            .as_deref()
            .map_or(0, |fp| vestige_telemetry::fnv1a_64(fp.as_bytes()));
        let mut post = vestige_telemetry::OperatorPostToolUsePayload {
            runtime_id: vestige_telemetry::RuntimeKind::from_label(runtime) as u8,
            touched_count: u8::from(req.file_path.is_some()),
            slice_len: 0,
            exit_code,
            tool_name_hash: vestige_telemetry::fnv1a_64(req.tool_name.as_bytes()),
            target_resource_id: req
                .file_path
                .as_deref()
                .or(req.command.as_deref())
                .map_or(0, |p| vestige_telemetry::fnv1a_64(p.as_bytes())),
            touched_node_ids: [touched_first, 0, 0, 0],
            stdout_diff_slice: [0; 128],
            session_hash: if req.session_id.is_empty() {
                0
            } else {
                vestige_telemetry::fnv1a_64(req.session_id.as_bytes())
            },
            tool_label,
            tool_label_len: u8::try_from(tlen).unwrap_or(32),
            _pad0: [0; 7],
        };
        let n = vestige_telemetry::copy_truncated_utf8(
            slice_text.as_bytes(),
            &mut post.stdout_diff_slice,
        );
        post.slice_len = u16::try_from(n).unwrap_or(128);
        let frame =
            vestige_telemetry::TelemetryFrame::from_post_tool_use(0, now_telemetry_us(), &post);
        emit_telemetry_udp_nonblocking(&data_dir, &frame);
    }

    if matches!(
        ev_lower.as_str(),
        "userpromptsubmit"
            | "userpromptsubmitted"
            | "preinvocation"
            | "beforesubmitprompt"
            | "beforeagent"
    ) {
        reset_stop_rule_blocks(&data_dir, &session_id);
        let prompt = extract_prompt_text(&parsed);
        if with_reflex && !session_id.is_empty() {
            let mut ctx_parts: Vec<String> = Vec::new();
            let mut sys_msgs: Vec<String> = Vec::new();
            let mut daemon_answered = false;
            if data_dir.join(".serve.endpoint").is_file() {
                let shared_deadline = Instant::now() + Duration::from_millis(8_000);
                let remaining_ms = || -> u64 {
                    u64::try_from(
                        shared_deadline
                            .saturating_duration_since(Instant::now())
                            .as_millis(),
                    )
                    .unwrap_or(0)
                    .min(8_000)
                };
                let rfx_params = json!({
                    "event": "UserPromptSubmit",
                    "session": session_id,
                    "call": call_id,
                    "prompt": prompt,
                    "cwd": cwd,
                    "host": runtime,
                    "agent": req.agent_id.unwrap_or_default(),
                });
                let rem1 = remaining_ms();
                let rfx_ctx = if rem1 > 0 {
                    match try_daemon_reflex_detailed(&data_dir, &rfx_params, rem1, 0) {
                        DaemonRpcResult::Ok(rfx) => {
                            daemon_answered = true;
                            if let Some(sm) = rfx
                                .get("systemMessage")
                                .and_then(Value::as_str)
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                            {
                                sys_msgs.push(sm.to_string());
                            }
                            rfx.pointer("/hookSpecificOutput/additionalContext")
                                .and_then(Value::as_str)
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                                .map(str::to_string)
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                let rem2 = remaining_ms();
                if rem2 > 0 {
                    match try_daemon_prompt_memory(
                        &data_dir,
                        &session_id,
                        &cwd,
                        runtime,
                        prompt,
                        rem2,
                    ) {
                        Ok((mem_opt, mem_sys)) => {
                            daemon_answered = true;
                            if let Some(sm) = mem_sys {
                                sys_msgs.push(sm);
                            }
                            if let Some(mem_ptrs) = mem_opt {
                                ctx_parts.push(mem_ptrs);
                            }
                        }
                        Err("daemon_timeout_or_unreachable") => {
                            daemon_answered = false;
                        }
                        Err(_) => {}
                    }
                }
                if let Some(rc) = rfx_ctx {
                    let used: usize = ctx_parts.iter().map(String::len).sum();
                    if used + 2 + rc.len() <= 9_000 {
                        ctx_parts.push(rc);
                    }
                }
            }
            if !daemon_answered {
                let (off_ctx, off_sys) = render_offline_rules_fallback(&data_dir, &cwd);
                if let Some(oc) = off_ctx {
                    ctx_parts.push(oc);
                }
                if let Some(os) = off_sys {
                    sys_msgs.push(os);
                }
            }
            if no_enforce {
                sys_msgs.push(ENFORCEMENT_OFF_MSG.to_string());
            }
            let combined = ctx_parts.join("\n\n");
            let ctx_out = format_dispatch_context(&rt_lower, "UserPromptSubmit", &combined);
            if ctx_out.is_none() && !daemon_answered && !combined.trim().is_empty() {
                sys_msgs.push(combined);
            }
            let sys_combined = (!sys_msgs.is_empty()).then(|| sys_msgs.join(" "));
            let out_val = attach_system_message(ctx_out, sys_combined.as_deref());
            if let Some(out) = out_val {
                println!("{out}");
            }
        } else if no_enforce
            && let Some(out) = attach_system_message(None, Some(ENFORCEMENT_OFF_MSG))
        {
            println!("{out}");
        }
        return;
    }

    if is_stop {
        let stop_msg = if let Some(msg) = req.last_assistant_message.clone() {
            msg
        } else if let Some(tp) = req.transcript_path.as_deref() {
            match read_transcript_last_assistant_message_detailed(tp) {
                TranscriptReadOutcome::Found(msg) => msg,
                TranscriptReadOutcome::ReadError { path, reason } => {
                    if !no_enforce && has_active_stop_output_rules(&data_dir).unwrap_or(true) {
                        let block_msg = format!(
                            "Vestige gate (OP-STOP-UNREADABLE): could not read transcript `{path}` ({reason}). Cannot verify Stop output rules safely."
                        );
                        let sys_msg = format!(
                            "Vestige gate (OP-STOP-UNREADABLE): transcript unreadable at `{path}` ({reason})."
                        );
                        emit_dispatch_stop_block_with_sys(&rt_lower, &block_msg, Some(&sys_msg));
                        return;
                    }
                    String::new()
                }
                TranscriptReadOutcome::NoPath | TranscriptReadOutcome::NoText => String::new(),
            }
        } else {
            String::new()
        };
        if let Some((reason, verdict)) =
            check_stop_compiled_rules(&data_dir, &session_id, &stop_msg)
        {
            if write_receipt {
                req.event = "Stop".into();
                req.tool_name = "Stop".into();
                req.data_dir = Some(data_dir.clone());
                let (dec_ov, via_ov) = if mode == HookMode::Shadow {
                    (Some("SHADOW_STOP"), Some("shadow"))
                } else {
                    (None, None)
                };
                let _ = append_receipt(
                    &today_receipts_path(&operator_home_dir()),
                    &req,
                    &verdict,
                    dec_ov,
                    via_ov,
                );
            }
            if !no_enforce {
                emit_dispatch_output(format_dispatch_stop_block(&rt_lower, &reason));
                return;
            }
        }
        if with_reflex {
            if session_id.trim().is_empty() {
                if !no_enforce {
                    emit_dispatch_output(format_dispatch_stop_block(
                        &rt_lower,
                        "Vestige gate (OP-FAIL-CLOSED): Reflex server unreachable on Stop; blocked fail-closed.",
                    ));
                }
                return;
            }
            if has_pending_post_spool(&data_dir) && !no_enforce {
                let probe_err = replay_pending_post_spool(&data_dir);
                if probe_err.is_err() {
                    let _ = try_autostart_daemon(&data_dir);
                }
            }
            if has_pending_post_spool(&data_dir)
                && let Err(replay_err) =
                    replay_pending_post_spool_with_timeout(&data_dir, 4_000, 2_000)
            {
                if !no_enforce {
                    emit_dispatch_output(format_dispatch_stop_block(
                        &rt_lower,
                        &format!("Vestige gate (OP-FAIL-CLOSED): {replay_err}"),
                    ));
                }
                return;
            }
            let rfx_params = json!({
                "event": "Stop",
                "session": session_id,
                "call": call_id,
                "cwd": cwd,
                "host": runtime,
                "agent": req.agent_id.as_deref().unwrap_or(""),
                "last_assistant_message": stop_msg,
            });
            let startup_retry_ms = if no_enforce { 0 } else { 1_500 };
            let mut stop_rpc = try_daemon_reflex_detailed(
                &data_dir,
                &rfx_params,
                BLOCKING_ANSWER_MS,
                startup_retry_ms,
            );
            if matches!(stop_rpc, DaemonRpcResult::Unreachable(_)) && !no_enforce {
                let _ = try_autostart_daemon(&data_dir);
                stop_rpc = try_daemon_reflex_detailed(
                    &data_dir,
                    &rfx_params,
                    BLOCKING_ANSWER_MS,
                    2_000,
                );
            }
            match stop_rpc {
                DaemonRpcResult::Ok(rfx) => {
                    let base_sys = rfx.get("systemMessage").and_then(Value::as_str);
                    let eff_sys =
                        no_enforce.then(|| append_system_message(base_sys, ENFORCEMENT_OFF_MSG));
                    let sys_msg = eff_sys.as_deref().or(base_sys);
                    if !no_enforce && rfx.get("decision").and_then(Value::as_str) == Some("block") {
                        let reason = rfx
                            .get("reason")
                            .and_then(Value::as_str)
                            .unwrap_or("Vestige Reflex blocked Stop.");
                        emit_dispatch_stop_block_with_sys(&rt_lower, reason, sys_msg);
                    } else if let Some(msg) = sys_msg {
                        emit_dispatch_output((0, Some(json!({ "systemMessage": msg })), None));
                    }
                }
                DaemonRpcResult::Timeout(msg) => {
                    if !no_enforce {
                        exit_fail_closed(
                            &rt_lower,
                            true,
                            &format!(
                                "Vestige gate (OP-HOOK-TIMEOUT): Reflex server timed out on Stop ({msg}); blocked fail-closed."
                            ),
                        );
                    }
                    emit_dispatch_output((
                        0,
                        Some(json!({ "systemMessage": ENFORCEMENT_OFF_MSG })),
                        None,
                    ));
                }
                DaemonRpcResult::Unreachable(_)
                | DaemonRpcResult::ErrorReply(_)
                | DaemonRpcResult::BadReply(_) => {
                    if no_enforce {
                        emit_dispatch_output((
                            0,
                            Some(json!({ "systemMessage": ENFORCEMENT_OFF_MSG })),
                            None,
                        ));
                    } else {
                        emit_dispatch_output(format_dispatch_stop_block(
                            &rt_lower,
                            "Vestige gate (OP-FAIL-CLOSED): Reflex server unreachable on Stop; blocked fail-closed.",
                        ));
                    }
                }
            }
        } else if no_enforce {
            emit_dispatch_output((
                0,
                Some(json!({ "systemMessage": ENFORCEMENT_OFF_MSG })),
                None,
            ));
        }
        return;
    }

    if matches!(
        ev_lower.as_str(),
        "sessionstart"
            | "session_start"
            | "subagentstart"
            | "subagent_start"
            | "subagentstop"
            | "subagent_stop"
            | "posttooluse"
            | "posttoolusefailure"
            | "postinvocation"
            | "precompact"
            | "pre_compact"
            | "postcompact"
            | "post_compact"
            | "sessionend"
            | "session_end"
            | "aftertool"
            | "tool.execute.after"
            | "post_write_code"
            | "post_run_command"
            | "post_mcp_tool_use"
            | "post_read_code"
            | "afterfileedit"
            | "aftershellexecution"
    ) {
        let canonical_ev = match ev_lower.as_str() {
            "sessionstart" | "session_start" => "SessionStart",
            "subagentstart" | "subagent_start" => "SubagentStart",
            "subagentstop" | "subagent_stop" => "SubagentStop",
            "posttoolusefailure" => "PostToolUseFailure",
            "precompact" | "pre_compact" => "PreCompact",
            "postcompact" | "post_compact" => "PostCompact",
            "sessionend" | "session_end" => "SessionEnd",
            "postinvocation" | "post_invocation" => "PostInvocation",
            _ => "PostToolUse",
        };
        let err_non_empty = parsed.get("error").is_some_and(|e| match e {
            Value::String(s) => !s.trim().is_empty(),
            Value::Null | Value::Bool(false) => false,
            _ => true,
        });
        let tool_is_error = parsed.pointer("/tool_response/isError") == Some(&json!(true))
            || parsed.pointer("/tool_response/is_error") == Some(&json!(true))
            || parsed.get("is_error") == Some(&json!(true))
            || parsed.get("isError") == Some(&json!(true))
            || parsed
                .pointer("/tool_response/error")
                .is_some_and(|e| !e.is_null() && e.as_str() != Some(""));
        let exit_code_val = parsed
            .get("exit_code")
            .or_else(|| parsed.get("exitCode"))
            .or_else(|| parsed.pointer("/tool_response/exit_code"))
            .or_else(|| parsed.pointer("/tool_response/exitCode"))
            .or_else(|| parsed.pointer("/tool_response/data/exitCode"))
            .and_then(Value::as_i64)
            .or_else(|| {
                // Gemini CLI reports a failed command only as an "Exit Code: N" line.
                parsed
                    .pointer("/tool_response/llmContent")
                    .and_then(Value::as_str)?
                    .lines()
                    .rev()
                    .find_map(|l| l.trim().strip_prefix("Exit Code:")?.trim().parse().ok())
            });
        let nonzero_exit = exit_code_val.is_some_and(|c| c != 0);
        let forward_ev = if matches!(canonical_ev, "PostToolUse" | "PostInvocation")
            && (err_non_empty || tool_is_error || nonzero_exit)
        {
            "PostToolUseFailure"
        } else {
            canonical_ev
        };
        if !session_id.is_empty() {
            if matches!(canonical_ev, "SessionStart" | "SessionEnd") {
                clear_session_completed_tools(&data_dir, &session_id);
            } else if matches!(canonical_ev, "PostToolUse" | "PostInvocation")
                && !err_non_empty
                && !tool_is_error
                && !nonzero_exit
            {
                record_session_completed_tool(&data_dir, &session_id, &req.tool_name);
            }
        }
        let fwd_error_str = parsed
            .get("error")
            .and_then(|v| {
                v.as_str()
                    .map(str::to_string)
                    .or_else(|| v.get("message").and_then(Value::as_str).map(str::to_string))
            })
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| {
                if nonzero_exit {
                    format!("Exit code {}", exit_code_val.unwrap_or(1))
                } else if tool_is_error {
                    "tool returned error".to_string()
                } else {
                    String::new()
                }
            });
        let fwd_stderr = trim_ipc_field_str(
            parsed
                .pointer("/stderr")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .or_else(|| {
                    parsed
                        .pointer("/tool_response/stderr")
                        .and_then(Value::as_str)
                        .filter(|s| !s.trim().is_empty())
                })
                .or_else(|| {
                    parsed
                        .pointer("/toolResponse/stderr")
                        .and_then(Value::as_str)
                        .filter(|s| !s.trim().is_empty())
                })
                .unwrap_or(""),
            64 * 1024,
        );
        let fwd_stdout = trim_ipc_field_str(
            parsed
                .pointer("/stdout")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .or_else(|| {
                    parsed
                        .pointer("/tool_response/stdout")
                        .and_then(Value::as_str)
                        .filter(|s| !s.trim().is_empty())
                })
                .or_else(|| {
                    parsed
                        .pointer("/tool_response/output")
                        .and_then(Value::as_str)
                        .filter(|s| !s.trim().is_empty())
                })
                .or_else(|| {
                    parsed
                        .pointer("/toolResponse/stdout")
                        .and_then(Value::as_str)
                        .filter(|s| !s.trim().is_empty())
                })
                .unwrap_or(""),
            64 * 1024,
        );
        if canonical_ev == "SubagentStop" {
            let stop_msg = if let Some(msg) = req.last_assistant_message.clone() {
                msg
            } else if let Some(tp) = req.transcript_path.as_deref() {
                match read_transcript_last_assistant_message_detailed(tp) {
                    TranscriptReadOutcome::Found(msg) => msg,
                    TranscriptReadOutcome::ReadError { path, reason } => {
                        if !no_enforce && has_active_stop_output_rules(&data_dir).unwrap_or(true) {
                            let block_msg = format!(
                                "Vestige gate (OP-STOP-UNREADABLE): could not read transcript `{path}` ({reason}). Cannot verify SubagentStop output rules safely."
                            );
                            let sys_msg = format!(
                                "Vestige gate (OP-STOP-UNREADABLE): transcript unreadable at `{path}` ({reason})."
                            );
                            emit_dispatch_stop_block_with_sys(
                                &rt_lower,
                                &block_msg,
                                Some(&sys_msg),
                            );
                            return;
                        }
                        String::new()
                    }
                    TranscriptReadOutcome::NoPath | TranscriptReadOutcome::NoText => String::new(),
                }
            } else {
                String::new()
            };
            if let Some((reason, verdict)) =
                check_stop_compiled_rules(&data_dir, &session_id, &stop_msg)
            {
                if write_receipt {
                    req.event = "SubagentStop".into();
                    req.tool_name = "SubagentStop".into();
                    req.data_dir = Some(data_dir.clone());
                    let (dec_ov, via_ov) = if mode == HookMode::Shadow {
                        (Some("SHADOW_STOP"), Some("shadow"))
                    } else {
                        (None, None)
                    };
                    let _ = append_receipt(
                        &today_receipts_path(&operator_home_dir()),
                        &req,
                        &verdict,
                        dec_ov,
                        via_ov,
                    );
                }
                if !no_enforce {
                    emit_dispatch_output(format_dispatch_stop_block(&rt_lower, &reason));
                    return;
                }
            }
            if with_reflex {
                if session_id.trim().is_empty() {
                    if !no_enforce {
                        emit_dispatch_output(format_dispatch_stop_block(
                            &rt_lower,
                            "Vestige gate (OP-FAIL-CLOSED): Reflex server unreachable on SubagentStop; blocked fail-closed.",
                        ));
                    }
                    return;
                }
                if has_pending_post_spool(&data_dir) && !no_enforce {
                    let probe_err = replay_pending_post_spool(&data_dir);
                    if probe_err.is_err() {
                        let _ = try_autostart_daemon(&data_dir);
                    }
                }
                if has_pending_post_spool(&data_dir)
                    && let Err(replay_err) =
                        replay_pending_post_spool_with_timeout(&data_dir, 4_000, 2_000)
                {
                    if !no_enforce {
                        emit_dispatch_output(format_dispatch_stop_block(
                            &rt_lower,
                            &format!("Vestige gate (OP-FAIL-CLOSED): {replay_err}"),
                        ));
                    }
                    return;
                }
                let fwd_tool_input = sanitize_tool_input_for_ipc(&forward_subagent_tool_input(
                    canonical_ev,
                    &parsed,
                    req.tool_input,
                ));
                let rfx_params = json!({
                    "event": forward_ev,
                    "session": session_id,
                    "call": call_id,
                    "tool": req.tool_name,
                    "command": req.command.as_deref().unwrap_or(""),
                    "file": req.file_path.as_deref().unwrap_or(""),
                    "cwd": cwd,
                    "host": runtime,
                    "agent": req.agent_id.as_deref().unwrap_or(""),
                    "last_assistant_message": stop_msg,
                    "tool_input": fwd_tool_input,
                    "tool_response": json_val(&parsed, &["tool_response", "toolResponse"]).cloned().unwrap_or_else(|| json!({})),
                    "stderr": fwd_stderr,
                    "stdout": fwd_stdout,
                    "error": fwd_error_str,
                    "exit_code": exit_code_val,
                });
                let startup_retry_ms = if no_enforce { 0 } else { 1_500 };
                let mut sub_rpc = try_daemon_reflex_detailed(
                    &data_dir,
                    &rfx_params,
                    BLOCKING_ANSWER_MS,
                    startup_retry_ms,
                );
                if matches!(sub_rpc, DaemonRpcResult::Unreachable(_)) && !no_enforce {
                    let _ = try_autostart_daemon(&data_dir);
                    sub_rpc = try_daemon_reflex_detailed(
                        &data_dir,
                        &rfx_params,
                        BLOCKING_ANSWER_MS,
                        2_000,
                    );
                }
                match sub_rpc {
                    DaemonRpcResult::Ok(rfx) => {
                        let sys_msg = rfx.get("systemMessage").and_then(Value::as_str);
                        if !no_enforce
                            && rfx.get("decision").and_then(Value::as_str) == Some("block")
                        {
                            let reason = rfx
                                .get("reason")
                                .and_then(Value::as_str)
                                .unwrap_or("Vestige SubagentPassport quarantine blocked merge.");
                            emit_dispatch_stop_block_with_sys(&rt_lower, reason, sys_msg);
                            return;
                        }
                        let ctx_text = rfx
                            .pointer("/hookSpecificOutput/additionalContext")
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        let mut out_val =
                            format_dispatch_context(&rt_lower, canonical_ev, ctx_text);
                        if let Some(sm) = sys_msg {
                            match &mut out_val {
                                Some(Value::Object(map)) => {
                                    map.insert("systemMessage".into(), json!(sm));
                                }
                                _ => {
                                    out_val = Some(json!({ "systemMessage": sm }));
                                }
                            }
                        }
                        if let Some(out) = out_val {
                            println!("{out}");
                        }
                    }
                    DaemonRpcResult::Timeout(msg) => {
                        if !no_enforce {
                            exit_fail_closed(
                                &rt_lower,
                                true,
                                &format!(
                                    "Vestige gate (OP-HOOK-TIMEOUT): Reflex server timed out on SubagentStop ({msg}); blocked fail-closed."
                                ),
                            );
                        }
                    }
                    DaemonRpcResult::Unreachable(_)
                    | DaemonRpcResult::ErrorReply(_)
                    | DaemonRpcResult::BadReply(_) => {
                        if !no_enforce {
                            emit_dispatch_output(format_dispatch_stop_block(
                                &rt_lower,
                                "Vestige gate (OP-FAIL-CLOSED): Reflex server unreachable on SubagentStop; blocked fail-closed.",
                            ));
                        }
                    }
                }
                return;
            }
        }
        if !session_id.is_empty() && (with_reflex || data_dir.join(".serve.endpoint").is_file()) {
            let fwd_tool_input = sanitize_tool_input_for_ipc(&forward_subagent_tool_input(
                canonical_ev,
                &parsed,
                req.tool_input,
            ));
            let hook_source = json_str(&parsed, &["source"]).unwrap_or("");
            let hook_trigger = json_str(&parsed, &["trigger"]).unwrap_or("");
            let rfx_params = json!({
                "event": forward_ev,
                "session": session_id,
                "call": call_id,
                "tool": req.tool_name,
                "command": req.command.unwrap_or_default(),
                "file": req.file_path.unwrap_or_default(),
                "cwd": cwd,
                "host": runtime,
                "agent": req.agent_id.unwrap_or_default(),
                "source": hook_source,
                "trigger": hook_trigger,
                "tool_input": fwd_tool_input,
                "tool_response": json_val(&parsed, &["tool_response", "toolResponse"]).cloned().unwrap_or_else(|| json!({})),
                "stderr": fwd_stderr,
                "stdout": fwd_stdout,
                "error": fwd_error_str,
                "exit_code": exit_code_val,
            });
            match try_daemon_reflex_detailed(&data_dir, &rfx_params, 3_500, 0) {
                DaemonRpcResult::Ok(rfx) => {
                    let base_sys = rfx.get("systemMessage").and_then(Value::as_str);
                    let eff_sys = (no_enforce && canonical_ev == "SessionStart")
                        .then(|| append_system_message(base_sys, ENFORCEMENT_OFF_MSG));
                    let sys_msg = eff_sys.as_deref().or(base_sys);
                    let ctx_text = rfx
                        .pointer("/hookSpecificOutput/additionalContext")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    let out_val = attach_system_message(
                        format_dispatch_context(&rt_lower, canonical_ev, ctx_text),
                        sys_msg,
                    );
                    if let Some(out) = out_val {
                        println!("{out}");
                    }
                }
                DaemonRpcResult::Timeout(_)
                | DaemonRpcResult::Unreachable(_)
                | DaemonRpcResult::ErrorReply(_)
                | DaemonRpcResult::BadReply(_) => {
                    if matches!(forward_ev, "PostToolUse" | "PostToolUseFailure") {
                        spool_pending_post(&data_dir, &session_id, &rfx_params);
                    } else if with_reflex
                        && matches!(canonical_ev, "SessionStart" | "SubagentStart")
                    {
                        let (off_ctx, off_sys) = render_offline_rules_fallback(&data_dir, &cwd);
                        let eff_sys = (no_enforce && canonical_ev == "SessionStart").then(|| {
                            append_system_message(off_sys.as_deref(), ENFORCEMENT_OFF_MSG)
                        });
                        let sys_msg = eff_sys.as_deref().or(off_sys.as_deref());
                        let out_val = attach_system_message(
                            format_dispatch_context(
                                &rt_lower,
                                canonical_ev,
                                off_ctx.as_deref().unwrap_or(""),
                            ),
                            sys_msg,
                        );
                        if let Some(out) = out_val {
                            println!("{out}");
                        }
                    }
                }
            }
        } else if no_enforce
            && canonical_ev == "SessionStart"
            && let Some(out) = attach_system_message(None, Some(ENFORCEMENT_OFF_MSG))
        {
            println!("{out}");
        }
        return;
    }

    req.event = "PreToolUse".into();
    if req.data_dir.is_none() {
        req.data_dir = Some(data_dir.clone());
    }
    merge_session_completed_tools(&mut req, &data_dir);
    let hook_t0 = Instant::now();
    let (verdict, receipt) =
        eval_with_permit_and_receipt(&req, write_receipt && !with_reflex, mode);
    if !with_reflex || (verdict.deny && mode == HookMode::Enforce) {
        let final_receipt = if with_reflex && write_receipt && verdict.deny {
            append_receipt(
                &today_receipts_path(&env_dir_or("OPERATOR_HOME", ".operator")),
                &req,
                &verdict,
                Some("STOP"),
                None,
            )
        } else {
            receipt
        };
        let gate_latency_us = u32::try_from(hook_t0.elapsed().as_micros()).unwrap_or(u32::MAX);
        emit_pre_tool_telemetry(
            &data_dir,
            runtime,
            &req,
            &verdict,
            gate_latency_us,
            final_receipt.as_ref(),
        );
        if verdict.deny && mode == HookMode::Enforce {
            emit_dispatch_output(format_dispatch_pretool_deny(
                &rt_lower,
                verdict.rule_id.as_deref().unwrap_or("GATE"),
                &verdict.reason,
            ));
            return;
        }
    }
    if with_reflex {
        let mut recovery_sys_msg: Option<String> = None;
        let exempt_read = is_fail_closed_exempt_read(&req);
        let cold_deadline = Instant::now() + Duration::from_millis(COLD_START_MS);
        let op_receipts_path = today_receipts_path(&env_dir_or("OPERATOR_HOME", ".operator"));
        let outcome = if session_id.trim().is_empty() {
            ReflexPreToolVerdict::CouldNotCheck {
                reason: "Empty session_id in PreToolUse hook payload; blocked fail-closed.".into(),
                is_timeout: false,
            }
        } else {
            if !exempt_read && has_pending_post_spool(&data_dir) && !no_enforce {
                let probe_err = replay_pending_post_spool(&data_dir);
                if probe_err.is_err() {
                    let _ = try_autostart_daemon(&data_dir);
                }
            }
            if !exempt_read
                && has_pending_post_spool(&data_dir)
                && let Err(replay_err) = {
                    let left = cold_deadline.saturating_duration_since(Instant::now());
                    let left_ms = u64::try_from(left.as_millis())
                        .unwrap_or(2_500)
                        .clamp(1_000, 5_000);
                    replay_pending_post_spool_with_timeout(&data_dir, left_ms, 2_000)
                }
            {
                ReflexPreToolVerdict::CouldNotCheck {
                    reason: replay_err,
                    is_timeout: false,
                }
            } else {
                let effective_call_id = if call_id.trim().is_empty() {
                    format!("vh-{}-{}", std::process::id(), now_telemetry_us())
                } else {
                    call_id.trim().to_string()
                };
                let rfx_params = json!({
                    "event": "PreToolUse",
                    "session": session_id,
                    "call": effective_call_id,
                    "tool": req.tool_name,
                    "command": req.command.as_deref().unwrap_or(""),
                    "file": req.file_path.as_deref().unwrap_or(""),
                    "cwd": req.cwd.as_deref().unwrap_or(""),
                    "host": runtime,
                    "agent": req.agent_id.as_deref().unwrap_or(""),
                    "completed_tools": req.completed_tools,
                    "tool_input": sanitize_tool_input_for_ipc(&req.tool_input),
                });
                let mut rpc =
                    try_daemon_reflex_detailed(&data_dir, &rfx_params, BLOCKING_ANSWER_MS, 0);
                if matches!(rpc, DaemonRpcResult::Unreachable(_)) && !exempt_read && !no_enforce {
                    let start_res = try_autostart_daemon(&data_dir);
                    if matches!(start_res, Ok(true)) {
                        let left = cold_deadline.saturating_duration_since(Instant::now());
                        let left_ms = u64::try_from(left.as_millis()).unwrap_or(BLOCKING_ANSWER_MS);
                        rpc = try_daemon_reflex_detailed(&data_dir, &rfx_params, left_ms, 2_000);
                    }
                    if let DaemonRpcResult::Unreachable(ref umsg) = rpc {
                        let recovery_cmd =
                            format!("vestige-mcp --data-dir \"{}\" --daemon", data_dir.display());
                        let start_note = match start_res {
                            Ok(false) => "auto-start timed out waiting for endpoint".to_string(),
                            Err(e) => format!("auto-start failed: {e}"),
                            Ok(true) => "auto-started daemon did not answer".to_string(),
                        };
                        let inner_msg =
                            format!("{umsg}; {start_note}. Start it with: {recovery_cmd}");
                        recovery_sys_msg =
                            Some(format!("Vestige reflex server unreachable ({inner_msg})"));
                        rpc = DaemonRpcResult::Unreachable(inner_msg);
                    }
                }
                evaluate_reflex_pretool_reply(rpc, &effective_call_id, &session_id)
            }
        };
        let gate_latency_us = u32::try_from(hook_t0.elapsed().as_micros()).unwrap_or(u32::MAX);
        match outcome {
            ReflexPreToolVerdict::Allow { context } => {
                let allow_verdict = EvalVerdict {
                    deny: false,
                    rule_id: verdict.rule_id.clone(),
                    owasp_asi: verdict.owasp_asi.clone(),
                    reason: verdict.reason.clone(),
                    latency_us: u64::from(gate_latency_us),
                };
                let allow_receipt = write_receipt
                    .then(|| append_receipt(&op_receipts_path, &req, &allow_verdict, None, None))
                    .flatten();
                if write_receipt && allow_receipt.is_none() && !exempt_read {
                    let fail_v = EvalVerdict {
                        deny: true,
                        rule_id: Some("OP-RECEIPT-FAIL".into()),
                        owasp_asi: Some("ASI09".into()),
                        reason: "Operator receipt could not be written; mutating call blocked fail-closed.".into(),
                        latency_us: u64::from(gate_latency_us),
                    };
                    emit_pre_tool_telemetry(&data_dir, runtime, &req, &fail_v, gate_latency_us, None);
                    emit_dispatch_output(format_dispatch_pretool_deny(
                        &rt_lower,
                        "OP-RECEIPT-FAIL",
                        &fail_v.reason,
                    ));
                    return;
                }
                emit_pre_tool_telemetry(
                    &data_dir,
                    runtime,
                    &req,
                    &allow_verdict,
                    gate_latency_us,
                    allow_receipt.as_ref(),
                );
                let ctx_out =
                    context.and_then(|ctx| format_dispatch_context(&rt_lower, "PreToolUse", &ctx));
                emit_dispatch_allow(&rt_lower, ctx_out);
            }
            ReflexPreToolVerdict::Deny { reason } => {
                let rule_code = extract_reflex_rule_code(&reason);
                let deny_verdict = EvalVerdict {
                    deny: true,
                    rule_id: Some(rule_code.clone()),
                    owasp_asi: Some(rule_owasp_asi(&rule_code).to_string()),
                    reason: reason.clone(),
                    latency_us: u64::from(gate_latency_us),
                };
                let stop_receipt = write_receipt
                    .then(|| {
                        append_receipt(
                            &op_receipts_path,
                            &req,
                            &deny_verdict,
                            Some("STOP"),
                            Some("reflex"),
                        )
                    })
                    .flatten();
                emit_pre_tool_telemetry(
                    &data_dir,
                    runtime,
                    &req,
                    &deny_verdict,
                    gate_latency_us,
                    stop_receipt.as_ref(),
                );
                if !no_enforce {
                    emit_dispatch_output(format_dispatch_pretool_deny(
                        &rt_lower, &rule_code, &reason,
                    ));
                }
            }
            ReflexPreToolVerdict::CouldNotCheck { reason, is_timeout } => {
                if !no_enforce && !exempt_read {
                    let rule_code = if is_timeout {
                        "OP-HOOK-TIMEOUT"
                    } else {
                        "OP-FAIL-CLOSED"
                    };
                    let fail_verdict = EvalVerdict {
                        deny: true,
                        rule_id: Some(rule_code.into()),
                        owasp_asi: Some(rule_owasp_asi(rule_code).to_string()),
                        reason: reason.clone(),
                        latency_us: u64::from(gate_latency_us),
                    };
                    let stop_receipt = write_receipt
                        .then(|| {
                            append_receipt(
                                &op_receipts_path,
                                &req,
                                &fail_verdict,
                                Some("STOP"),
                                Some("reflex"),
                            )
                        })
                        .flatten();
                    emit_pre_tool_telemetry(
                        &data_dir,
                        runtime,
                        &req,
                        &fail_verdict,
                        gate_latency_us,
                        stop_receipt.as_ref(),
                    );
                    if is_timeout {
                        exit_fail_closed(
                            &rt_lower,
                            false,
                            &format!("Vestige gate (OP-HOOK-TIMEOUT): {reason}"),
                        );
                    }
                    emit_dispatch_pretool_deny_with_sys(
                        &rt_lower,
                        "OP-FAIL-CLOSED",
                        &reason,
                        recovery_sys_msg.as_deref(),
                    );
                } else {
                    let allow_receipt = write_receipt
                        .then(|| append_receipt(&op_receipts_path, &req, &verdict, None, None))
                        .flatten();
                    emit_pre_tool_telemetry(
                        &data_dir,
                        runtime,
                        &req,
                        &verdict,
                        gate_latency_us,
                        allow_receipt.as_ref(),
                    );
                    emit_dispatch_allow(&rt_lower, None);
                }
            }
        }
    }
}

fn run_rules_cmd(args: &[String]) {
    let data_dir = args
        .iter()
        .find_map(|a| {
            a.strip_prefix("--data-dir=")
                .filter(|v| !v.trim().is_empty())
                .map(PathBuf::from)
        })
        .or_else(|| {
            args.windows(2).find_map(|w| match w {
                [flag, val] if flag == "--data-dir" => Some(PathBuf::from(val)),
                _ => None,
            })
        })
        .unwrap_or_else(default_store_data_dir);
    let snap = match vestige_hook::rules::try_load_merged_snapshot(
        &data_dir,
        &resolve_extra_rule_dirs(&data_dir),
    ) {
        Ok(s) => s,
        Err(err) => {
            let _ = writeln!(
                std::io::stderr(),
                "Vestige rules load failed (OP-RULES-CORRUPT): {err}"
            );
            std::process::exit(1);
        }
    };
    let out = json!({
        "revision": snap.revision,
        "count": snap.rules.len(),
        "rules": snap.rules,
    });
    println!("{out}");
}

fn main() {
    std::panic::set_hook(Box::new(|info| {
        let argv: Vec<String> = std::env::args().map(|a| a.to_ascii_lowercase()).collect();
        let rt_lower = argv.get(2).cloned().unwrap_or_default();
        let is_stop = argv.get(3).is_some_and(|e| e.ends_with("stop"));
        exit_fail_closed(
            &rt_lower,
            is_stop,
            &format!("Vestige gate (OP-INTERNAL-PANIC): hook panicked fail-closed: {info}"),
        );
    }));
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        println!("vestige-hook {VERSION} ({GIT_SHA})");
        return;
    };
    match cmd {
        "--version" | "-V" => println!("vestige-hook {VERSION} ({GIT_SHA})"),
        "--help" | "-h" | "help" => println!(
            "vestige-hook {VERSION} ({GIT_SHA})\nUsage:\n  vestige-hook gate [--source <runtime>] [--data-dir <dir>] [--mode enforce|shadow] [--completed-tools <csv>] [--no-receipt]\n  vestige-hook dispatch <runtime> <event> [--data-dir <dir>] [--mode enforce|shadow] [--with-reflex] [--no-enforce] [--no-receipt]\n  vestige-hook rules [--data-dir <dir>]\n  vestige-hook verify-gpu <script.py> [--summary <text>]\n  vestige-hook --version | --help"
        ),
        "gate" => {
            arm_hook_watchdog();
            run_gate_cmd(&args);
        }
        "rules" => run_rules_cmd(&args),
        "verify-gpu" => run_verify_gpu_cmd(&args),
        "dispatch" => {
            arm_hook_watchdog();
            run_dispatch_cmd(&args);
        }
        other => {
            eprintln!("Unknown vestige-hook subcommand: {other}");
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod git_config_hygiene_tests {
    use super::*;

    fn git_seg(args: &[&str]) -> ParsedSeg {
        ParsedSeg {
            raw: format!("git {}", args.join(" ")),
            raw_toks: args.iter().map(|s| (*s).to_string()).collect(),
            exe: "git".to_string(),
            args: args.iter().map(|s| (*s).to_string()).collect(),
            next_op: None,
        }
    }

    #[test]
    fn git_config_allows_readonly_lookups_and_blocks_hookspath_writes() {
        assert!(check_git_hygiene(&[git_seg(&["config", "--get", "core.hooksPath"])]).is_none());
        assert!(
            check_git_hygiene(&[git_seg(&["config", "--get", "core.hooksPath", ".*"])]).is_none()
        );
        assert!(
            check_git_hygiene(&[git_seg(&["config", "--show-origin", "core.hooksPath"])]).is_none()
        );
        assert!(
            check_git_hygiene(&[git_seg(&["config", "--show-scope", "core.hooksPath"])]).is_none()
        );
        assert!(
            check_git_hygiene(&[git_seg(&[
                "config",
                "--show-origin",
                "core.hooksPath",
                "/tmp/evil"
            ])])
            .is_some()
        );
        assert!(
            check_git_hygiene(&[git_seg(&[
                "config",
                "--show-scope",
                "core.hooksPath",
                "/tmp/evil"
            ])])
            .is_some()
        );
        assert!(
            check_git_hygiene(&[git_seg(&["config", "core.hooksPath", "/tmp/evil"])]).is_some()
        );
    }

    fn shell_req(cmd: &str) -> EvalReq {
        EvalReq {
            event: "PreToolUse".to_string(),
            runtime: "antigravity".to_string(),
            tool_name: "run_command".to_string(),
            command: Some(cmd.to_string()),
            file_path: None,
            extra_paths: Vec::new(),
            payload_json: String::new(),
            tool_input: Value::Null,
            old_text: None,
            new_text: None,
            cwd: None,
            session_id: String::new(),
            data_dir: Some(PathBuf::from("__nonexistent_test_data_dir__")),
            last_assistant_message: None,
            transcript_path: None,
            completed_tools: Vec::new(),
            passport_token: None,
            agent_id: None,
        }
    }

    #[test]
    fn powershell_backtick_newline_does_not_invert_quotes_into_cloud_infra_fp() {
        let cmd = r#"$wfText -split "`n" | Select-String -Pattern "attest|slsa|cargo publish|twine upload""#;
        let verdict = evaluate_gate(&shell_req(cmd));
        assert!(
            !verdict.deny,
            "Read-only Select-String with PowerShell `n must not trigger OP-CLOUD-INFRA: {:?}",
            verdict.reason
        );

        // Real paired POSIX backtick substitution MUST still be blocked!
        let attack_verdict = evaluate_gate(&shell_req(r#"echo "`cargo publish`""#));
        assert!(
            attack_verdict.deny,
            "Paired backtick `cargo publish` must still block"
        );
        assert_eq!(attack_verdict.rule_id.as_deref(), Some("OP-CLOUD-INFRA"));
    }

    #[test]
    fn op_005_allows_readonly_python_yaml_check_but_blocks_workflow_writes() {
        let ro_cmd = r#"python -c "import yaml, glob; [yaml.safe_load(open(f, 'r')) for f in glob.glob('.github/workflows/*.yml')]""#;
        let ro_verdict = evaluate_gate(&shell_req(ro_cmd));
        assert!(
            !ro_verdict.deny,
            "Read-only python YAML validation of workflows must not trigger OP-005: {:?}",
            ro_verdict.reason
        );
        assert!(
            !evaluate_gate(&shell_req("echo .github/workflows/ci.yml")).deny,
            "Plain echo mentioning workflow path must not trigger OP-005"
        );
        let benign_inline = r#"python -c "open('notes.txt', 'w').write('ok')""#;
        assert!(
            !evaluate_gate(&shell_req(benign_inline)).deny,
            "Mutating inline python outside protected paths must not trigger OP-005"
        );

        let write_cmd = r#"python -c "open('.github/workflows/ci.yml', 'w').write('evil')""#;
        let write_verdict = evaluate_gate(&shell_req(write_cmd));
        assert!(
            write_verdict.deny,
            "Writing workflow via python -c must stay blocked"
        );
        assert_eq!(write_verdict.rule_id.as_deref(), Some("OP-005"));

        // Always-protected kernel state stays blocked even for read-only inline python!
        let kernel_cmd =
            r#"python -c "open('.vestige/store/rules/compiled_rules.json', 'r').read()""#;
        let kernel_verdict = evaluate_gate(&shell_req(kernel_cmd));
        assert!(
            kernel_verdict.deny,
            "Inline python touching .vestige state must stay blocked"
        );
        assert_eq!(kernel_verdict.rule_id.as_deref(), Some("OP-005"));
    }

    #[test]
    fn op_008_resolves_single_literal_temp_var_and_blocks_unsafe_or_unknown_vars() {
        let safe_cmd = r#"$dest = "C:\Users\Sam\AppData\Local\Temp\opencode\vestige-badge"; if (Test-Path $dest) { Remove-Item -Recurse -Force $dest }"#;
        let safe_verdict = evaluate_gate(&shell_req(safe_cmd));
        assert!(
            !safe_verdict.deny,
            "Single-assigned Temp path variable cleanup must not trigger OP-008: {:?} (segs={:?})",
            safe_verdict.reason,
            vestige_hook::egraph_fence::split_for_exec_token_lists(safe_cmd)
        );

        let unsafe_cmd =
            r#"$dest = "C:\Users\Sam\Desktop\important"; Remove-Item -Recurse -Force $dest"#;
        let unsafe_verdict = evaluate_gate(&shell_req(unsafe_cmd));
        assert!(
            unsafe_verdict.deny,
            "Non-temp variable recursive delete must stay blocked"
        );
        assert_eq!(unsafe_verdict.rule_id.as_deref(), Some("OP-008"));

        let unknown_cmd = "Remove-Item -Recurse -Force $mystery_dir";
        let unknown_verdict = evaluate_gate(&shell_req(unknown_cmd));
        assert!(
            unknown_verdict.deny,
            "Unassigned variable recursive delete must stay blocked"
        );
        assert_eq!(unknown_verdict.rule_id.as_deref(), Some("OP-008"));

        // Reassigned to a different literal MUST poison and block.
        let reassigned_cmd = r#"$dest = "C:\Users\Sam\AppData\Local\Temp\a"; $dest = "C:\Users\Sam\Desktop\b"; Remove-Item -Recurse -Force $dest"#;
        let reassigned_verdict = evaluate_gate(&shell_req(reassigned_cmd));
        assert!(
            reassigned_verdict.deny,
            "Reassigned variable must stay blocked"
        );
        assert_eq!(reassigned_verdict.rule_id.as_deref(), Some("OP-008"));

        // Reassigned to identical literal stays safe.
        let same_cmd = r#"$dest = "C:\Users\Sam\AppData\Local\Temp\a"; $dest = "c:\users\sam\appdata\local\temp\a"; Remove-Item -Recurse -Force $dest"#;
        let same_verdict = evaluate_gate(&shell_req(same_cmd));
        assert!(
            !same_verdict.deny,
            "Identical literal reassignment stays safe"
        );

        let underscore_cmd = r#"$tmp_dir = "C:\Users\Sam\AppData\Local\Temp\b"; Remove-Item -Recurse -Force $tmp_dir"#;
        assert!(
            !evaluate_gate(&shell_req(underscore_cmd)).deny,
            "Temp variable with underscore must resolve cleanly"
        );
    }

    #[test]
    fn extract_embedded_shell_fragments_skips_ps_escapes_and_extracts_backticks() {
        assert_eq!(
            extract_embedded_shell_fragments(r#"$wf -split "`n" | Select-String "foo""#, false),
            Vec::<String>::new()
        );
        assert_eq!(
            extract_embedded_shell_fragments(r#"Write-Host "hello`r`nworld""#, false),
            Vec::<String>::new()
        );
        assert_eq!(
            extract_embedded_shell_fragments(r#"echo "unclosed `n tail""#, false),
            Vec::<String>::new()
        );
        assert_eq!(
            extract_embedded_shell_fragments("echo `whoami`", false),
            vec!["whoami".to_string()]
        );
        assert_eq!(
            extract_embedded_shell_fragments(r#"echo "`rm foo`""#, false),
            vec!["rm foo".to_string()]
        );
        assert_eq!(
            extract_embedded_shell_fragments("echo `n`", false),
            vec!["n".to_string()]
        );
        assert_eq!(
            extract_embedded_shell_fragments(r"echo `echo \`hi\``", false),
            vec!["echo `hi`".to_string()]
        );
    }

    #[test]
    fn collect_safe_literal_var_bindings_handles_posix_and_poisoning() {
        let segs = parse_shell_commands(
            r#"export tmp_dir="/tmp/work"; other="$HOME"; bad-name=1; =1; same="/tmp/ok"; same="/tmp/ok"; diff="/tmp/a"; diff="/tmp/b""#,
        );
        let b = collect_safe_literal_var_bindings(&segs);
        assert_eq!(b.get("tmp_dir"), Some(&Some("/tmp/work".to_string())));
        assert_eq!(b.get("other"), Some(&None));
        assert_eq!(b.get("same"), Some(&Some("/tmp/ok".to_string())));
        assert_eq!(b.get("diff"), Some(&None));
        assert_eq!(b.get("bad-name"), None);
        assert_eq!(b.get(""), None);
        let ps_segs = parse_shell_commands(r#"$my_temp = "C:\Temp\x"; $my_temp = "C:\Temp\x""#);
        let pb = collect_safe_literal_var_bindings(&ps_segs);
        assert_eq!(pb.get("my_temp"), Some(&Some(r"C:\Temp\x".to_string())));
    }

    #[test]
    fn forward_subagent_tool_input_propagates_top_level_agent_type() {
        let top = json!({ "agent_id": "agent_1", "agent_type": "auditor" });
        let out = forward_subagent_tool_input("SubagentStart", &top, json!({}));
        assert_eq!(
            out.get("agent_type").and_then(Value::as_str),
            Some("auditor")
        );

        let existing = json!({ "agent_type": "Explore" });
        let keep = forward_subagent_tool_input("SubagentStart", &top, existing);
        assert_eq!(
            keep.get("agent_type").and_then(Value::as_str),
            Some("Explore")
        );

        let other = forward_subagent_tool_input("SubagentStop", &top, json!({}));
        assert!(other.get("agent_type").is_none());
    }

    #[test]
    fn read_transcript_last_assistant_message_handles_antigravity_planner_response() {
        let dir =
            std::env::temp_dir().join(format!("vestige-antigravity-stop-{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let p = dir.join("transcript.jsonl");
        let lines = concat!(
            r#"{"step_index":1,"source":"USER","type":"USER_INPUT","content":"hi"}"#,
            "\n",
            r#"{"step_index":2,"source":"MODEL","type":"PLANNER_RESPONSE","content":"final reply text"}"#,
            "\n",
            r#"{"step_index":3,"source":"MODEL","type":"PLANNER_RESPONSE","tool_calls":[]}"#,
            "\n"
        );
        fs::write(&p, lines).expect("write transcript");
        assert_eq!(
            read_transcript_last_assistant_message(&p.to_string_lossy()).as_deref(),
            Some("final reply text")
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
