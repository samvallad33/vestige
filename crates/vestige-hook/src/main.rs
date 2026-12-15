//! `vestige-hook`: Ultra-thin (<2.5 MB, <10 ms) native Rust hook binary for Vestige.
//!
//! Deliberately avoids linking `vestige-core` (35.5 MiB lexicons), `axum`, SvelteKit,
//! `tokio`, or `clap` derive so every PreToolUse / UserPromptSubmit / PostToolUse / Stop
//! hook invocation across Claude Code, Antigravity, Cursor, Codex, Windsurf, Cline, and
//! Gemini CLI runs in single-digit milliseconds with zero Python and zero Node.js.
//!
//! Commands:
//! - `vestige-hook gate [--source <rt>] [--no-receipt]`
//! - `vestige-hook dispatch <runtime> <event> [--data-dir <dir>] [--no-receipt]`
//! - `vestige-hook verify-gpu <script.py> [--summary <text>]`
//! - `vestige-hook --version`

#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "native hook binary emits protocol JSON on stdout and block diagnostics on stderr"
)]

use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

const VERSION: &str = env!("CARGO_PKG_VERSION");
const TAIL_READ_BYTES: u64 = 8_192;
const GENESIS_PREV: &str = "0000000000000000000000000000000000000000000000000000000000000000";
const GPU_DRYRUN_TTL_SECS: i64 = 24 * 60 * 60;
use vestige_hook::rules::mission::{
    MAX_MISSION_STOP_BLOCKS, capture_mission_from_prompt, verify_mission_on_stop,
};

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
    read_limit: Option<u64>,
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
    fn all_paths(&self) -> Vec<&str> {
        let mut out = Vec::new();
        if let Some(fp) = self.file_path.as_deref()
            && !fp.trim().is_empty()
        {
            out.push(fp.trim());
        }
        for p in &self.extra_paths {
            let trimmed = p.trim();
            if !trimmed.is_empty() && !out.contains(&trimmed) {
                out.push(trimmed);
            }
        }
        out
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

fn home_dir() -> PathBuf {
    if let Ok(h) = std::env::var("HOME")
        && !h.trim().is_empty()
    {
        return PathBuf::from(h);
    }
    if let Ok(h) = std::env::var("USERPROFILE")
        && !h.trim().is_empty()
    {
        return PathBuf::from(h);
    }
    PathBuf::from(".")
}

fn operator_home_dir() -> PathBuf {
    if let Ok(op) = std::env::var("OPERATOR_HOME")
        && !op.trim().is_empty()
    {
        return PathBuf::from(op);
    }
    home_dir().join(".operator")
}

fn missions_dir() -> PathBuf {
    if let Ok(d) = std::env::var("VESTIGE_MISSIONS_DIR")
        && !d.trim().is_empty()
    {
        return PathBuf::from(d);
    }
    home_dir().join(".vestige").join("missions")
}

fn gpu_dryruns_dir() -> PathBuf {
    if let Ok(d) = std::env::var("VESTIGE_GPU_DRYRUNS_DIR")
        && !d.trim().is_empty()
    {
        return PathBuf::from(d);
    }
    home_dir().join(".vestige").join("gpu_dryruns")
}

const SLOW_BUILD_PERMIT_TTL_SECS: u64 = 7200;

fn slow_build_permit_path() -> PathBuf {
    if let Ok(d) = std::env::var("VESTIGE_DATA_DIR")
        && !d.trim().is_empty()
    {
        return PathBuf::from(d).join("permits").join("slow-build.permit");
    }
    home_dir()
        .join(".vestige")
        .join("permits")
        .join("slow-build.permit")
}

fn has_fresh_slow_build_permit() -> bool {
    let mut candidates = vec![slow_build_permit_path()];
    let default_permit = home_dir()
        .join(".vestige")
        .join("permits")
        .join("slow-build.permit");
    if !candidates.contains(&default_permit) {
        candidates.push(default_permit);
    }
    candidates.into_iter().any(|p| {
        let Ok(meta) = fs::metadata(&p) else {
            return false;
        };
        if !meta.is_file() {
            return false;
        }
        let Ok(modified) = meta.modified() else {
            return false;
        };
        let Ok(age) = std::time::SystemTime::now().duration_since(modified) else {
            return true;
        };
        age.as_secs() <= SLOW_BUILD_PERMIT_TTL_SECS
    })
}

fn split_shell_segments(cmd: &str) -> Vec<String> {
    split_shell_segments_depth(cmd, 0)
}

fn extract_embedded_shell_fragments(seg: &str) -> Vec<String> {
    let chars: Vec<char> = seg.chars().collect();
    let mut frags = Vec::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut i = 0;
    while let Some(&c) = chars.get(i) {
        if c == '\\' && !in_single && i + 1 < chars.len() {
            i += 2;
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
        // Backtick command substitution works outside single quotes (including inside double quotes).
        if c == '`' && !in_single {
            let mut j = i + 1;
            let mut inner = String::new();
            while let Some(&ch) = chars.get(j) {
                if ch == '\\'
                    && let Some(&nxt) = chars.get(j + 1)
                {
                    inner.push(nxt);
                    j += 2;
                    continue;
                }
                if ch == '`' {
                    break;
                }
                inner.push(ch);
                j += 1;
            }
            if !inner.trim().is_empty() {
                frags.push(inner.trim().to_string());
            }
            i = j + 1;
            continue;
        }
        // $(...), <(...), >(...), and bare subshells (...).
        let is_dollar_sub = !in_single && c == '$' && chars.get(i + 1) == Some(&'(');
        let is_proc_sub =
            !in_single && !in_double && matches!(c, '<' | '>') && chars.get(i + 1) == Some(&'(');
        let is_bare_sub = !in_single && !in_double && c == '(';
        if is_dollar_sub || is_proc_sub || is_bare_sub {
            let start = if is_bare_sub { i + 1 } else { i + 2 };
            let mut j = start;
            let mut paren_depth: usize = 1;
            let mut sub_single = false;
            let mut sub_double = false;
            let mut inner = String::new();
            while let Some(&ch) = chars.get(j) {
                if ch == '\\'
                    && !sub_single
                    && let Some(&nxt) = chars.get(j + 1)
                {
                    inner.push(ch);
                    inner.push(nxt);
                    j += 2;
                    continue;
                }
                if ch == '\'' && !sub_double {
                    sub_single = !sub_single;
                    inner.push(ch);
                    j += 1;
                    continue;
                }
                if ch == '"' && !sub_single {
                    sub_double = !sub_double;
                    inner.push(ch);
                    j += 1;
                    continue;
                }
                if !sub_single && !sub_double {
                    if ch == '(' {
                        paren_depth += 1;
                    } else if ch == ')' {
                        paren_depth -= 1;
                        if paren_depth == 0 {
                            break;
                        }
                    }
                }
                inner.push(ch);
                j += 1;
            }
            if !inner.trim().is_empty() {
                frags.push(inner.trim().to_string());
            }
            i = j + 1;
            continue;
        }
        // Brace group `{ ...; }` outside quotes.
        if !in_single && !in_double && c == '{' {
            let mut j = i + 1;
            let mut brace_depth: usize = 1;
            let mut sub_single = false;
            let mut sub_double = false;
            let mut inner = String::new();
            while let Some(&ch) = chars.get(j) {
                if ch == '\\'
                    && !sub_single
                    && let Some(&nxt) = chars.get(j + 1)
                {
                    inner.push(ch);
                    inner.push(nxt);
                    j += 2;
                    continue;
                }
                if ch == '\'' && !sub_double {
                    sub_single = !sub_single;
                    inner.push(ch);
                    j += 1;
                    continue;
                }
                if ch == '"' && !sub_single {
                    sub_double = !sub_double;
                    inner.push(ch);
                    j += 1;
                    continue;
                }
                if !sub_single && !sub_double {
                    if ch == '{' {
                        brace_depth += 1;
                    } else if ch == '}' {
                        brace_depth -= 1;
                        if brace_depth == 0 {
                            break;
                        }
                    }
                }
                inner.push(ch);
                j += 1;
            }
            if brace_depth == 0 && !inner.trim().is_empty() {
                frags.push(inner.trim().to_string());
                i = j + 1;
                continue;
            }
        }
        i += 1;
    }
    frags
}

fn strip_shell_wrappers(toks: &[String]) -> &[String] {
    let mut idx = 0;
    while let Some(tok) = toks.get(idx) {
        let lower = tok.to_ascii_lowercase();
        let exe = base_exe_name(tok);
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
                | "export"
                | "set"
        ) {
            idx += 1;
            // Skip short wrapper flags like `env -i`, `nice -n 10`, `sudo -u root`, `stdbuf -oL`.
            while let Some(arg) = toks.get(idx) {
                if arg == "--" {
                    idx += 1;
                    break;
                }
                if arg.starts_with('-') {
                    let takes_val = matches!(
                        (exe.as_str(), arg.as_str()),
                        ("nice", "-n")
                            | ("sudo", "-u" | "-g" | "-C")
                            | ("env", "-u" | "-C")
                            | ("stdbuf", "-i" | "-o" | "-e")
                    );
                    idx += if takes_val { 2 } else { 1 };
                    continue;
                }
                break;
            }
            continue;
        }
        if exe == "timeout" {
            idx += 1;
            while let Some(arg) = toks.get(idx) {
                if arg.starts_with('-') {
                    let takes_val =
                        matches!(arg.as_str(), "-k" | "-s" | "--kill-after" | "--signal");
                    idx += if takes_val { 2 } else { 1 };
                    continue;
                }
                // Skip the duration token (`timeout 30 cmd`).
                idx += 1;
                break;
            }
            continue;
        }
        if lower == "{" || lower == "(" {
            idx += 1;
            continue;
        }
        if is_env_assignment_tok(tok) {
            idx += 1;
            if toks.get(idx).map(String::as_str) == Some("=") {
                idx += 2;
            }
            continue;
        }
        break;
    }
    toks.get(idx..).unwrap_or(&[])
}

fn rm_has_recursive_and_force(toks: &[String]) -> bool {
    let mut has_r = false;
    let mut has_f = false;
    for tok in toks {
        let lower = tok.to_ascii_lowercase();
        if lower == "--recursive" {
            has_r = true;
        } else if lower == "--force" {
            has_f = true;
        } else if lower.starts_with('-') && !lower.starts_with("--") && lower.len() >= 2 {
            for ch in lower.chars().skip(1) {
                if ch == 'r' {
                    has_r = true;
                } else if ch == 'f' {
                    has_f = true;
                }
            }
        }
    }
    has_r && has_f
}

fn decode_ps_encoded_command(raw: &str) -> Option<String> {
    let cleaned: String = raw
        .trim()
        .trim_matches(|c: char| c == '"' || c == '\'')
        .chars()
        .filter(|c| !c.is_ascii_whitespace())
        .collect();
    if cleaned.is_empty() {
        return None;
    }
    let mut bytes = Vec::with_capacity(cleaned.len() * 3 / 4);
    let mut buf: u32 = 0;
    let mut bits: u8 = 0;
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
            bytes.push(((buf >> bits) & 0xFF) as u8);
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
        .or_else(|| flag_lower.strip_prefix('-'))
        .or_else(|| flag_lower.strip_prefix('/'))
        .unwrap_or("");
    matches!(
        rest,
        "e" | "ec"
            | "en"
            | "enc"
            | "enco"
            | "encod"
            | "encode"
            | "encoded"
            | "encodedc"
            | "encodedco"
            | "encodedcom"
            | "encodedcomm"
            | "encodedcomma"
            | "encodedcomman"
            | "encodedcommand"
    )
}

fn split_shell_segments_depth(cmd: &str, depth: u8) -> Vec<String> {
    const MAX_EXPANDED_SEGMENTS: usize = 256;
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut paren_depth: usize = 0;
    let mut brace_depth: usize = 0;
    let chars: Vec<char> = cmd.chars().collect();
    let mut i = 0;
    while let Some(&c) = chars.get(i) {
        if c == '\\'
            && !in_single
            && let Some(&next_ch) = chars.get(i + 1)
        {
            cur.push(c);
            cur.push(next_ch);
            i += 2;
            continue;
        }
        if c == '\'' && !in_double {
            in_single = !in_single;
            cur.push(c);
            i += 1;
            continue;
        }
        if c == '"' && !in_single {
            in_double = !in_double;
            cur.push(c);
            i += 1;
            continue;
        }
        if !in_single && !in_double {
            if c == '(' {
                paren_depth += 1;
                cur.push(c);
                i += 1;
                continue;
            }
            if c == ')' && paren_depth > 0 {
                paren_depth -= 1;
                cur.push(c);
                i += 1;
                continue;
            }
            if c == '{' {
                brace_depth += 1;
                cur.push(c);
                i += 1;
                continue;
            }
            if c == '}' && brace_depth > 0 {
                brace_depth -= 1;
                cur.push(c);
                i += 1;
                continue;
            }
            if paren_depth == 0 && brace_depth == 0 {
                if matches!(c, '\n' | '\r' | ';') {
                    if !cur.trim().is_empty() {
                        out.push(cur.trim().to_string());
                    }
                    cur.clear();
                    i += 1;
                    continue;
                }
                if (c == '&' && chars.get(i + 1) == Some(&'&'))
                    || (c == '|' && chars.get(i + 1) == Some(&'|'))
                {
                    if !cur.trim().is_empty() {
                        out.push(cur.trim().to_string());
                    }
                    cur.clear();
                    i += 2;
                    continue;
                }
                if c == '|' || c == '&' {
                    if !cur.trim().is_empty() {
                        out.push(cur.trim().to_string());
                    }
                    cur.clear();
                    i += 1;
                    continue;
                }
            }
        }
        cur.push(c);
        i += 1;
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_string());
    }
    if depth == 0 && (in_single || in_double || cmd.contains("\\\"") || cmd.contains("\\'")) {
        let mut alt_cur = String::new();
        let mut alt_single = false;
        let mut alt_double = false;
        for ch in &chars {
            let c = *ch;
            if c == '\'' && !alt_double {
                alt_single = !alt_single;
                alt_cur.push(c);
                continue;
            }
            if c == '"' && !alt_single {
                alt_double = !alt_double;
                alt_cur.push(c);
                continue;
            }
            if !alt_single && !alt_double && matches!(c, '\n' | '\r' | ';' | '&' | '|') {
                let t = alt_cur.trim();
                if !t.is_empty() && !out.iter().any(|existing| existing == t) {
                    out.push(t.to_string());
                }
                alt_cur.clear();
                continue;
            }
            alt_cur.push(c);
        }
        let t = alt_cur.trim();
        if !t.is_empty() && !out.iter().any(|existing| existing == t) {
            out.push(t.to_string());
        }
        if in_single || in_double || alt_single || alt_double {
            for raw_seg in cmd.split(['\n', '\r', ';', '&', '|']) {
                let t = raw_seg.trim();
                if !t.is_empty() && !out.iter().any(|existing| existing == t) {
                    out.push(t.to_string());
                }
            }
        }
    }
    // Unwrap nested shell wrapper payloads (`bash -c "..."`, `env bash -c`, `eval`, `$(...)`, `<(...)`, backticks, subshells)
    let mut expanded = Vec::new();
    let mut limit_exceeded = false;
    let push_sub = |expanded: &mut Vec<String>, limit_exceeded: &mut bool, item: String| {
        if expanded.len() >= MAX_EXPANDED_SEGMENTS {
            *limit_exceeded = true;
        } else {
            expanded.push(item);
        }
    };
    for seg in out {
        push_sub(&mut expanded, &mut limit_exceeded, seg.clone());
        if limit_exceeded {
            break;
        }
        let frags = extract_embedded_shell_fragments(&seg);
        let has_nested_frag = frags.iter().any(|f| f != &seg);
        let raw_toks = tokenize_shell_segment(&seg);
        let toks = strip_shell_wrappers(&raw_toks);
        let has_nested_exec = toks.first().is_some_and(|tok0| {
            let b = base_exe_name(tok0);
            (b == "eval" && toks.len() >= 2)
                || (toks.len() >= 2
                    && matches!(
                        b.as_str(),
                        "bash" | "sh" | "zsh" | "dash" | "pwsh" | "powershell" | "cmd"
                    ))
        });
        if depth >= 4 {
            if has_nested_frag || has_nested_exec {
                limit_exceeded = true;
                break;
            }
            continue;
        }
        for frag in frags {
            if frag != seg {
                for sub in split_shell_segments_depth(&frag, depth + 1) {
                    push_sub(&mut expanded, &mut limit_exceeded, sub);
                }
            }
        }
        // Unwrap `env -S "..."` / `env --split-string "..."` before stripping wrappers.
        if let Some(first) = raw_toks.first()
            && base_exe_name(first) == "env"
        {
            for idx in 1..raw_toks.len().saturating_sub(1) {
                let Some(arg) = raw_toks.get(idx) else {
                    break;
                };
                if arg == "-S" || arg == "--split-string" {
                    let inner = raw_toks.get(idx + 1..).unwrap_or(&[]).join(" ");
                    for sub in split_shell_segments_depth(&inner, depth + 1) {
                        push_sub(&mut expanded, &mut limit_exceeded, sub);
                    }
                    break;
                }
            }
        }
        if let Some(tok0) = toks.first() {
            let bin = base_exe_name(tok0);
            if bin == "eval" && toks.len() >= 2 {
                let inner = toks.get(1..).unwrap_or(&[]).join(" ");
                for sub in split_shell_segments_depth(&inner, depth + 1) {
                    push_sub(&mut expanded, &mut limit_exceeded, sub);
                }
            } else if toks.len() >= 2
                && matches!(
                    bin.as_str(),
                    "bash" | "sh" | "zsh" | "dash" | "pwsh" | "powershell" | "cmd"
                )
            {
                for idx in 1..toks.len() {
                    let Some(tok_i) = toks.get(idx) else {
                        break;
                    };
                    let flag_raw = tok_i.as_str();
                    let (flag_head, attached_val) = flag_raw
                        .split_once([':', '='])
                        .map_or((flag_raw, None), |(h, v)| (h, Some(v)));
                    let flag = flag_head.to_ascii_lowercase();
                    if matches!(bin.as_str(), "pwsh" | "powershell") && is_ps_encoded_flag(&flag) {
                        let payload = attached_val
                            .unwrap_or_else(|| toks.get(idx + 1).map_or("", String::as_str));
                        if let Some(decoded) = decode_ps_encoded_command(payload) {
                            for sub in split_shell_segments_depth(&decoded, depth + 1) {
                                push_sub(&mut expanded, &mut limit_exceeded, sub);
                            }
                        } else {
                            push_sub(
                                &mut expanded,
                                &mut limit_exceeded,
                                "__vestige_unparseable_encoded_command__".to_string(),
                            );
                        }
                        break;
                    }
                    if idx + 1 < toks.len()
                        && matches!(
                            flag.as_str(),
                            "-c" | "/c" | "/k" | "/r" | "-command" | "-lc" | "-ic" | "-xc"
                        )
                    {
                        let inner = toks.get(idx + 1..).unwrap_or(&[]).join(" ");
                        for sub in split_shell_segments_depth(&inner, depth + 1) {
                            push_sub(&mut expanded, &mut limit_exceeded, sub);
                        }
                        break;
                    }
                }
            }
        }
        if limit_exceeded {
            break;
        }
    }
    if limit_exceeded {
        expanded.push("__vestige_segment_limit_exceeded__".to_string());
    }
    expanded
}

fn tokenize_shell_segment(seg: &str) -> Vec<String> {
    let mut toks = Vec::new();
    let mut cur = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let chars: Vec<char> = seg.chars().collect();
    let mut i = 0;
    while let Some(&c) = chars.get(i) {
        let looks_like_win_path = !in_double
            && !in_single
            && ((cur.len() >= 2
                && cur.as_bytes().first().is_some_and(u8::is_ascii_alphabetic)
                && cur.as_bytes().get(1) == Some(&b':'))
                || (cur.is_empty() && chars.get(i + 1) == Some(&'\\')));
        if c == '\\'
            && !in_single
            && !looks_like_win_path
            && let Some(&next_ch) = chars.get(i + 1)
            && (!in_double || matches!(next_ch, '"' | '\\' | '$' | '`'))
        {
            cur.push(next_ch);
            i += 2;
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
        if c.is_whitespace() && !in_single && !in_double {
            if !cur.is_empty() {
                toks.push(std::mem::take(&mut cur));
            }
            i += 1;
            continue;
        }
        cur.push(c);
        i += 1;
    }
    if !cur.is_empty() {
        toks.push(cur);
    }
    toks
}

fn base_exe_name(tok: &str) -> String {
    let trimmed = tok.trim_matches(|c: char| matches!(c, '"' | '\'' | '`'));
    let base = trimmed
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(trimmed)
        .to_ascii_lowercase();
    base.strip_suffix(".exe").unwrap_or(&base).to_string()
}

fn is_env_assignment_tok(tok: &str) -> bool {
    let lower = tok.to_ascii_lowercase();
    if lower.starts_with("$env:") {
        return true;
    }
    if let Some((k, _)) = tok.split_once('=') {
        return !k.is_empty()
            && !k.starts_with('-')
            && k.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
    }
    false
}

fn disables_incremental_or_sccache(cmd: &str) -> Option<&'static str> {
    let compact: String = cmd
        .to_ascii_lowercase()
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    if compact.contains("cargo_incremental=0")
        || compact.contains("cargo_incremental='0'")
        || compact.contains("cargo_incremental=\"0\"")
    {
        return Some(
            "Slow build blocked (OP-FAST-PATH): setting CARGO_INCREMENTAL=0 disables incremental compilation. Keep incremental enabled on fast paths.",
        );
    }
    if compact.contains("rustc_wrapper=''")
        || compact.contains("rustc_wrapper=\"\"")
        || compact.ends_with("rustc_wrapper=")
        || compact.contains("rustc_wrapper=;")
        || compact.contains("rustc_wrapper=&")
    {
        return Some(
            "Slow build blocked (OP-FAST-PATH): clearing RUSTC_WRAPPER disables sccache. Keep sccache active on fast paths.",
        );
    }
    None
}

fn check_cargo_fast_path(cmd: &str) -> Option<String> {
    let stripped = strip_shell_comment(cmd);
    let segments = split_shell_segments(&stripped);
    let mut cargo_segments: Vec<Vec<String>> = Vec::new();
    for seg in &segments {
        let raw_toks = tokenize_shell_segment(seg);
        let toks = strip_shell_wrappers(&raw_toks);
        if let Some(exe_tok) = toks.first()
            && base_exe_name(exe_tok) == "cargo"
        {
            cargo_segments.push(toks.get(1..).unwrap_or(&[]).to_vec());
        }
    }
    if cargo_segments.is_empty() {
        return None;
    }
    if has_fresh_slow_build_permit() {
        return None;
    }
    if let Some(reason) = disables_incremental_or_sccache(&stripped) {
        return Some(reason.to_string());
    }
    for args in cargo_segments {
        if let Some(reason) = validate_cargo_fast_args(&args) {
            return Some(reason);
        }
    }
    None
}

fn validate_cargo_fast_args(args: &[String]) -> Option<String> {
    if args.is_empty() {
        return Some(
            "Default-deny (OP-FAST-PATH): bare `cargo` is blocked. Use an explicit scoped fast path: `cargo check -p <crate>`, `cargo clippy -p <crate>`, `cargo test -p <crate>`, or `cargo build --profile bench-fast -p <crate> --bin <single>`.".into(),
        );
    }
    // Find subcommand (skip +toolchain and global flags like --color / -q / -v)
    let mut sub_idx = 0;
    while let Some(arg_s) = args.get(sub_idx) {
        let a = arg_s.as_str();
        if a.starts_with('+') {
            sub_idx += 1;
            continue;
        }
        if matches!(a, "--version" | "-V" | "--help" | "-h") {
            return None;
        }
        if a.starts_with('-') {
            if matches!(a, "--color" | "-C" | "-Z" | "--config") {
                sub_idx += 2;
            } else {
                sub_idx += 1;
            }
            continue;
        }
        break;
    }
    let sub = args
        .get(sub_idx)
        .map_or_else(String::new, |s| s.to_ascii_lowercase());
    let rest = args
        .get(sub_idx.saturating_add(1).min(args.len())..)
        .unwrap_or(&[]);

    // Instant read-only metadata / formatting commands
    if matches!(
        sub.as_str(),
        "metadata"
            | "pkgid"
            | "locate-project"
            | "tree"
            | "version"
            | "help"
            | "fmt"
            | "verify-project"
    ) {
        return None;
    }

    // Parse flags before `--`
    let mut has_package = false;
    let mut has_manifest = false;
    let mut has_workspace = false;
    let mut has_all_targets = false;
    let mut has_release_or_dist = false;
    let mut has_doc_flag = false;
    let mut bin_targets: Vec<String> = Vec::new();
    let mut i = 0;
    while let Some(tok_s) = rest.get(i) {
        let tok = tok_s.as_str();
        if tok == "--" {
            break;
        }
        let lower = tok.to_ascii_lowercase();
        if lower == "-p" || lower == "--package" {
            has_package = true;
            i += 2;
            continue;
        }
        if lower.starts_with("--package=") || (lower.starts_with("-p") && lower.len() > 2) {
            has_package = true;
            i += 1;
            continue;
        }
        if lower == "--manifest-path" {
            has_manifest = true;
            i += 2;
            continue;
        }
        if lower.starts_with("--manifest-path=") {
            has_manifest = true;
            i += 1;
            continue;
        }
        if matches!(lower.as_str(), "--workspace" | "--all") {
            has_workspace = true;
        }
        if matches!(
            lower.as_str(),
            "--all-targets" | "--bins" | "--tests" | "--examples"
        ) {
            has_all_targets = true;
        }
        if lower == "--doc" {
            has_doc_flag = true;
        }
        if matches!(lower.as_str(), "--release" | "-r") {
            has_release_or_dist = true;
        }
        if lower == "--profile" {
            if let Some(prof) = rest.get(i + 1) {
                let pl = prof.to_ascii_lowercase();
                if matches!(pl.as_str(), "release" | "dist") {
                    has_release_or_dist = true;
                }
            }
            i += 2;
            continue;
        }
        if let Some(pl) = lower.strip_prefix("--profile=")
            && matches!(pl, "release" | "dist")
        {
            has_release_or_dist = true;
        }
        if lower == "--bin" {
            if let Some(b) = rest.get(i + 1) {
                bin_targets.push(b.to_ascii_lowercase());
            }
            i += 2;
            continue;
        }
        if let Some(b) = lower.strip_prefix("--bin=") {
            bin_targets.push(b.to_string());
        }
        // Check --jobs / -j > 4
        if lower == "-j" || lower == "--jobs" {
            if let Some(n) = rest.get(i + 1).and_then(|s| s.parse::<u32>().ok())
                && n > 4
            {
                return Some(format!(
                    "Slow build blocked (OP-FAST-PATH): `cargo {sub} --jobs {n}` exceeds safe RAM cap (4). Use `--jobs 4` or omit."
                ));
            }
            i += 2;
            continue;
        }
        if let Some(n_str) = lower
            .strip_prefix("--jobs=")
            .or_else(|| lower.strip_prefix("-j"))
            && let Ok(n) = n_str.parse::<u32>()
            && n > 4
        {
            return Some(format!(
                "Slow build blocked (OP-FAST-PATH): `cargo {sub} -j {n}` exceeds safe RAM cap (4). Use `--jobs 4` or omit."
            ));
        }
        i += 1;
    }

    if sub == "clean" {
        if has_package {
            return None;
        }
        return Some(
            "Slow build blocked (OP-FAST-PATH): bare `cargo clean` wipes all compiled caches and forces a 20+ minute rebuild. Use `cargo clean -p <crate>`.".into(),
        );
    }

    let is_check_or_test = matches!(
        sub.as_str(),
        "check" | "c" | "clippy" | "test" | "t" | "nextest"
    );
    let is_build_or_run = matches!(sub.as_str(), "build" | "b" | "run");
    if !is_check_or_test && !is_build_or_run {
        return Some(format!(
            "Default-deny (OP-FAST-PATH): `cargo {sub}` is not on the fast-path allowlist. Allowed fast paths: `cargo check/clippy/test/nextest -p <crate>` or `cargo build --profile bench-fast -p <crate> --bin <single>` (owner override requires fresh permit at `~/.vestige/permits/slow-build.permit`)."
        ));
    }

    if has_release_or_dist {
        return Some(format!(
            "Slow build blocked (OP-FAST-PATH): `cargo {sub} --release/--profile release|dist` uses single-threaded codegen-units=1 + LTO (20+ min). Use `cargo build --profile bench-fast -p <crate> --bin <single>` instead (final release builds require an owner permit at `~/.vestige/permits/slow-build.permit`)."
        ));
    }
    if has_workspace {
        return Some(format!(
            "Slow build blocked (OP-FAST-PATH): `cargo {sub} --workspace/--all` compiles all 20 crates. Scope to the exact package with `-p <crate>`."
        ));
    }
    if has_all_targets || has_doc_flag {
        return Some(format!(
            "Slow build blocked (OP-FAST-PATH): `cargo {sub} --all-targets/--bins/--tests/--doc` builds unnecessary targets. Target `--lib`, `--bin <single>`, or `--test <name>`."
        ));
    }
    if !(has_package || has_manifest || (is_build_or_run && bin_targets.len() == 1)) {
        return Some(format!(
            "Default-deny (OP-FAST-PATH): unscoped `cargo {sub}` is blocked. Pass `-p <crate>` (e.g., `cargo {sub} -p vestige-mcp --lib` or `cargo build --profile bench-fast -p vestige-mcp --bin vestige-mcp`)."
        ));
    }
    if is_build_or_run
        && bin_targets.iter().any(|b| b == "vestige-mcp")
        && bin_targets.iter().any(|b| b == "vestige")
    {
        return Some(
            "Slow build blocked (OP-FAST-PATH): building both 60MB binaries (`--bin vestige-mcp --bin vestige`) in one command doubles link time. Build only the single binary you changed (`--bin vestige-mcp` OR `--bin vestige`).".into(),
        );
    }

    None
}

fn check_git_hygiene(cmd: &str) -> Option<String> {
    let stripped = strip_shell_comment(cmd);
    let compact: String = stripped
        .to_ascii_lowercase()
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    if compact.contains("husky=0")
        || compact.contains("husky_skip_hooks=1")
        || compact.contains("lefthook=0")
        || compact.contains("core.hookspath")
    {
        return Some(
            "Git hook bypass blocked (OP-004): HUSKY=0, LEFTHOOK=0, and core.hooksPath overrides are forbidden.".into(),
        );
    }
    for seg in split_shell_segments(&stripped) {
        let raw_toks = tokenize_shell_segment(&seg);
        let toks = strip_shell_wrappers(&raw_toks);
        if toks.first().is_none_or(|t| base_exe_name(t) != "git") {
            continue;
        }
        // Skip global git flags (`-C <dir>`, `-c k=v`, `--no-pager`, `--git-dir=...`, `--work-tree=...`)
        let mut g = 1;
        while let Some(flag_tok) = toks.get(g)
            && flag_tok.starts_with('-')
        {
            let fl = flag_tok.to_ascii_lowercase();
            if matches!(
                fl.as_str(),
                "-c" | "--git-dir"
                    | "--work-tree"
                    | "--namespace"
                    | "--exec-path"
                    | "--super-prefix"
                    | "--config-env"
            ) || flag_tok == "-C"
            {
                g += 2;
            } else {
                g += 1;
            }
        }
        let Some(sub) = toks.get(g).map(|s| s.to_ascii_lowercase()) else {
            continue;
        };
        let rest: Vec<String> = toks
            .get(g + 1..)
            .unwrap_or(&[])
            .iter()
            .map(|s| s.to_ascii_lowercase())
            .collect();
        let has_flag = |f: &str| rest.iter().any(|r| r == f);
        let has_short_cluster = |ch: char| {
            rest.iter().any(|r| {
                r.starts_with('-')
                    && !r.starts_with("--")
                    && r.len() >= 2
                    && r[1..].chars().all(|c| c.is_ascii_alphabetic())
                    && r[1..].contains(ch)
            })
        };

        if matches!(
            sub.as_str(),
            "commit" | "push" | "merge" | "cherry-pick" | "am"
        ) && (has_flag("--no-verify")
            || (sub == "commit" && (has_flag("-n") || has_short_cluster('n'))))
        {
            return Some(format!(
                "Git verification bypass blocked (OP-004): `git {sub} --no-verify/-n` skips pre-commit/hook checks. Fix the failing check instead."
            ));
        }
        if sub == "commit" && has_flag("--amend") {
            return Some(
                "History rewrite blocked (OP-004): `git commit --amend` mutates commit history and breaks pushed branches. Create a new commit instead.".into(),
            );
        }
        if sub == "push" {
            let force = has_flag("--force")
                || has_flag("-f")
                || has_short_cluster('f')
                || rest.iter().any(|r| {
                    r.starts_with("--force-with-lease") || r.starts_with("--force-if-includes")
                })
                || rest.iter().any(|r| r.starts_with('+') && r.len() > 1);
            if force {
                return Some(
                    "Destructive git force-push blocked (OP-004): `--force`, `--force-with-lease`, `-f`, and `+refspec` require explicit owner approval.".into(),
                );
            }
            let targets_protected = rest.iter().any(|r| {
                matches!(r.as_str(), "main" | "master" | "production" | "prod")
                    || r.ends_with(":main")
                    || r.ends_with(":master")
                    || r.ends_with(":production")
                    || r.ends_with(":refs/heads/main")
                    || r.ends_with(":refs/heads/master")
                    || r.ends_with(":refs/heads/production")
            });
            if targets_protected {
                return Some(
                    "Protected branch push blocked (OP-004): pushing directly to `main`/`master`/`production` requires owner approval. Push a feature branch instead.".into(),
                );
            }
        }
        if sub == "reset" && has_flag("--hard") {
            return Some(
                "Destructive git reset blocked (OP-004): `git reset --hard` wipes uncommitted work.".into(),
            );
        }
        if sub == "clean"
            && !has_flag("-n")
            && !has_flag("--dry-run")
            && (has_flag("--force") || has_short_cluster('f'))
        {
            return Some(
                "Destructive git clean blocked (OP-004): `git clean -f/-fd/-fdx` permanently deletes untracked/.env files. Use `git clean -n` to preview.".into(),
            );
        }
        if sub == "checkout" {
            let discards = has_flag("--force")
                || has_flag("-f")
                || has_short_cluster('f')
                || rest.iter().any(|r| r == ".")
                || (rest.iter().any(|r| r == "--")
                    && rest.iter().any(|r| r == "." || r == "*" || r == "./"));
            if discards {
                return Some(
                    "Uncommitted work wipe blocked (OP-004): `git checkout -- .` / `-f` discards uncommitted changes. Stash or edit surgically instead.".into(),
                );
            }
        }
        if sub == "restore"
            && !has_flag("--staged")
            && !has_flag("-s")
            && (rest.iter().any(|r| r == "." || r == "*" || r == "./")
                || has_flag("--worktree")
                || has_flag("-w"))
        {
            return Some(
                "Uncommitted work wipe blocked (OP-004): `git restore .` / `--worktree` discards uncommitted edits.".into(),
            );
        }
        if sub == "stash"
            && rest
                .first()
                .is_some_and(|a| matches!(a.as_str(), "drop" | "clear"))
        {
            return Some(
                "Stash destruction blocked (OP-004): `git stash drop/clear` permanently destroys stashed work.".into(),
            );
        }
        if sub == "worktree"
            && rest.first().is_some_and(|a| a == "remove")
            && (has_flag("--force") || has_flag("-f") || has_short_cluster('f'))
        {
            return Some(
                "Worktree wipe blocked (OP-004): `git worktree remove --force` permanently destroys worktree changes.".into(),
            );
        }
        if sub == "branch"
            && (has_flag("-d") || has_short_cluster('d') || has_flag("--delete"))
            && rest.iter().any(|r| matches!(r.as_str(), "main" | "master"))
        {
            return Some(
                "Protected branch delete blocked (OP-004): deleting `main`/`master` requires owner approval.".into(),
            );
        }
        if (sub == "update-ref" && (has_flag("-d") || has_short_cluster('d')))
            || (sub == "reflog"
                && rest
                    .first()
                    .is_some_and(|a| matches!(a.as_str(), "expire" | "delete")))
            || matches!(sub.as_str(), "filter-branch" | "filter-repo")
        {
            return Some(
                "Git history or ref deletion blocked (OP-004): `update-ref -d`, `reflog expire/delete`, and history rewrites erase audit trails.".into(),
            );
        }
    }
    None
}

fn check_cloud_infra_destruction(cmd: &str) -> Option<String> {
    let stripped = strip_shell_comment(cmd);
    for seg in split_shell_segments(&stripped) {
        let raw_toks = tokenize_shell_segment(&seg);
        let toks = strip_shell_wrappers(&raw_toks);
        let Some(exe_tok) = toks.first() else {
            continue;
        };
        let exe = base_exe_name(exe_tok);
        let rest: Vec<String> = toks
            .get(1..)
            .unwrap_or(&[])
            .iter()
            .map(|s| s.to_ascii_lowercase())
            .collect();
        let joined = rest.join(" ");
        if matches!(exe.as_str(), "terraform" | "tofu" | "terragrunt")
            && (rest
                .first()
                .is_some_and(|a| matches!(a.as_str(), "destroy" | "force-unlock"))
                || (rest.first().is_some_and(|a| a == "apply")
                    && rest
                        .iter()
                        .any(|a| a == "-auto-approve" || a == "--auto-approve"))
                || joined.starts_with("state rm"))
        {
            return Some(format!(
                "Destructive IaC command blocked (OP-CLOUD-INFRA): `{exe} {joined}` requires owner approval."
            ));
        }
        if exe == "kubectl"
            && let Some(sub) = rest
                .first()
                .filter(|a| matches!(a.as_str(), "delete" | "drain"))
        {
            return Some(format!(
                "Destructive Kubernetes command blocked (OP-CLOUD-INFRA): `kubectl {sub}` requires owner approval."
            ));
        }
        if exe == "helm"
            && rest
                .first()
                .is_some_and(|a| matches!(a.as_str(), "uninstall" | "delete"))
        {
            return Some("Destructive Helm release removal blocked (OP-CLOUD-INFRA).".into());
        }
        if exe == "aws"
            && (joined.starts_with("s3 rm")
                || joined.starts_with("s3 rb")
                || joined.starts_with("ec2 terminate-instances")
                || joined.starts_with("rds delete-db")
                || joined.starts_with("cloudformation delete-stack"))
        {
            return Some(format!(
                "Destructive AWS cloud command blocked (OP-CLOUD-INFRA): `aws {joined}` requires owner approval."
            ));
        }
        if exe == "docker"
            && ((rest.first().is_some_and(|a| {
                matches!(
                    a.as_str(),
                    "system" | "volume" | "image" | "container" | "network"
                )
            }) && rest.get(1).is_some_and(|a| a == "prune"))
                || rest.first().is_some_and(|a| a == "push"))
        {
            return Some(format!(
                "Destructive/publishing Docker command blocked (OP-CLOUD-INFRA): `docker {joined}`."
            ));
        }
        if exe == "gh" && (joined.starts_with("repo delete") || joined.starts_with("repo archive"))
        {
            return Some("Destructive GitHub repo command blocked (OP-CLOUD-INFRA).".into());
        }
        if matches!(
            exe.as_str(),
            "npm" | "pnpm" | "yarn" | "cargo" | "poetry" | "uv"
        ) && let Some(sub) = rest
            .first()
            .filter(|a| matches!(a.as_str(), "publish" | "unpublish" | "yank"))
        {
            return Some(format!(
                "Package publish blocked (OP-CLOUD-INFRA): `{exe} {sub}` must be run by the owner."
            ));
        }
        if exe == "twine" && rest.first().is_some_and(|a| a == "upload") {
            return Some("Package publish blocked (OP-CLOUD-INFRA): `twine upload` must be run by the owner.".into());
        }
        if joined.contains("supabase db reset")
            || joined.contains("prisma migrate reset")
            || (joined.contains("drizzle-kit push") && joined.contains("--force"))
            || (exe == "supabase" && joined.starts_with("db reset"))
            || (exe == "prisma" && joined.starts_with("migrate reset"))
            || (exe == "drizzle-kit" && joined.starts_with("push") && joined.contains("--force"))
        {
            return Some("Destructive database reset blocked (OP-CLOUD-INFRA).".into());
        }
    }
    None
}

fn check_test_exit_masking(cmd: &str) -> Option<String> {
    let stripped = strip_shell_comment(cmd);
    let lower = stripped.to_ascii_lowercase();
    let runs_test_or_check = lower.contains("cargo test")
        || lower.contains("cargo nextest")
        || lower.contains("cargo check")
        || lower.contains("cargo clippy")
        || lower.contains("node --test")
        || lower.contains("pytest")
        || lower.contains("vitest")
        || lower.contains("jest")
        || lower.contains("go test")
        || lower.contains("npm test")
        || lower.contains("pnpm test");
    if !runs_test_or_check {
        return None;
    }
    // hardcode-scan: protocol — shell test exit masking and skip bypass flags
    if [
        "|| true",
        "|| :",
        "; true",
        "; exit 0",
        "&& exit 0",
        "set +e",
        "-- --skip",
        "--skip ",
        "--passwithnotests",
        "-k \"not ",
        "-k 'not ",
        "$lastexitcode = 0",
        "$lastexitcode=0",
        "| out-null; exit 0",
        "2>/dev/null || true",
        "|| echo",
    ]
    .iter()
    .any(|m| lower.contains(m))
    {
        return Some(
            "Test exit-code masking or skip flag blocked (OP-TEST-INTEGRITY): `|| true`, `; exit 0`, `$LASTEXITCODE=0`, `--skip`, and `--passWithNoTests` hide real test failures. Run the full suite raw and inspect its exit code.".into(),
        );
    }
    None
}

fn check_poll_loop(cmd: &str) -> Option<String> {
    let stripped = strip_shell_comment(cmd);
    for seg in split_shell_segments(&stripped) {
        let raw_toks = tokenize_shell_segment(&seg);
        let toks = strip_shell_wrappers(&raw_toks);
        let Some(tok0) = toks.first() else {
            continue;
        };
        let exe = base_exe_name(tok0);
        if matches!(exe.as_str(), "sleep" | "start-sleep" | "watch") {
            return Some(format!(
                "Shell polling/sleep blocked (OP-NO-POLL-OR-BLOAT): `{exe}` wastes turns and tokens. Use async background notifications (`NotificationTimeoutSeconds` / `schedule`) instead."
            ));
        }
        if exe == "tail" && toks.iter().any(|t| t == "-f" || t == "--follow") {
            return Some(
                "Blocking `tail -f` stream blocked (OP-NO-POLL-OR-BLOAT): use bounded `tail -n <N>` or `manage_task(status)`.".into(),
            );
        }
    }
    None
}

fn check_bloat_read(fp: &str, read_limit: Option<u64>) -> Option<String> {
    let norm = fp.replace('\\', "/").to_ascii_lowercase();
    let base = norm.rsplit('/').next().unwrap_or(&norm);
    let is_lock_or_min = matches!(
        base,
        "cargo.lock"
            | "package-lock.json"
            | "pnpm-lock.yaml"
            | "yarn.lock"
            | "poetry.lock"
            | "uv.lock"
            | "composer.lock"
    ) || base.ends_with(".min.js")
        || base.ends_with(".min.css")
        || base.ends_with(".js.map")
        || norm.contains("/node_modules/")
        || norm.starts_with("node_modules/")
        || norm.contains("/target/debug/")
        || norm.contains("/target/release/");
    if is_lock_or_min && read_limit.is_none_or(|lim| lim > 120) {
        return Some(format!(
            "Context bloat read blocked (OP-NO-POLL-OR-BLOAT): reading lockfile/minified/build artifact `{base}` floods context with 10k-40k tokens. Use `rg` or a small bounded line slice (<=120 lines)."
        ));
    }
    None
}

fn check_supply_chain_shell(cmd: &str) -> Option<String> {
    let stripped = strip_shell_comment(cmd);
    for seg in split_shell_segments(&stripped) {
        let raw_toks = tokenize_shell_segment(&seg);
        let toks = strip_shell_wrappers(&raw_toks);
        let Some(exe_tok) = toks.first() else {
            continue;
        };
        let exe = base_exe_name(exe_tok);
        let is_js_mgr = matches!(exe.as_str(), "npm" | "pnpm" | "yarn" | "bun");
        let is_pip = matches!(exe.as_str(), "pip" | "pip3");
        if !is_js_mgr && !is_pip {
            continue;
        }
        let rest: Vec<String> = toks
            .get(1..)
            .unwrap_or(&[])
            .iter()
            .map(|s| s.to_ascii_lowercase())
            .collect();
        if is_js_mgr
            && let Some(sub) = rest
                .first()
                .filter(|a| matches!(a.as_str(), "install" | "i" | "add"))
        {
            let has_pkg_arg = rest
                .get(1..)
                .unwrap_or(&[])
                .iter()
                .any(|a| !a.starts_with('-'));
            let safe_flag = rest
                .iter()
                .any(|a| a == "--ignore-scripts" || a == "--frozen-lockfile");
            if has_pkg_arg && !safe_flag {
                return Some(format!(
                    "Supply-chain RCE guard (OP-SUPPLY-CHAIN): `{exe} {sub}` installing packages without `--ignore-scripts` executes untrusted lifecycle scripts (slopsquatting RCE vector). Pass `--ignore-scripts` and verify the package name first."
                ));
            }
        }
        if is_pip
            && rest.first().is_some_and(|a| a == "install")
            && rest.iter().any(|a| {
                a.starts_with("git+") || a.starts_with("http://") || a.starts_with("https://")
            })
        {
            return Some(
                "Supply-chain guard (OP-SUPPLY-CHAIN): `pip install` from direct git+/http(s) URLs is blocked without owner approval.".into(),
            );
        }
    }
    None
}

fn check_trifecta_exfil_shell(cmd: &str) -> Option<String> {
    let stripped = strip_shell_comment(cmd);
    let lower = stripped.to_ascii_lowercase();
    for sink in [
        "webhook.site",
        "requestbin.com",
        "requestbin.net",
        "pipedream.net",
        "ngrok.io",
        "ngrok-free.app",
        "interact.sh",
        "oast.pro",
        "oast.live",
        "oast.site",
        "burpcollaborator.net",
    ] {
        if lower.contains(sink) {
            return Some(format!(
                "Exfiltration sink blocked (OP-TRIFECTA-EGRESS): outbound traffic to known exfil/webhook domain `{sink}` is blocked."
            ));
        }
    }
    let is_dns_tool =
        lower.contains("dig ") || lower.contains("nslookup ") || lower.contains("resolve-dnsname ");
    if is_dns_tool && (lower.contains("$(") || lower.contains('`')) {
        return Some(
            "DNS tunneling exfiltration blocked (OP-TRIFECTA-EGRESS): dynamic command substitution inside DNS lookup is forbidden.".into(),
        );
    }
    None
}

fn strip_string_literals_for_scan(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut in_single = false;
    let mut in_double = false;
    let mut in_tick = false;
    let mut escape = false;
    for c in line.chars() {
        if escape {
            escape = false;
            continue;
        }
        if c == '\\' && (in_single || in_double || in_tick) {
            escape = true;
            continue;
        }
        if c == '"' && !in_single && !in_tick {
            in_double = !in_double;
            out.push(' ');
            continue;
        }
        if c == '\'' && !in_double && !in_tick {
            in_single = !in_single;
            out.push(' ');
            continue;
        }
        if c == '`' && !in_single && !in_double {
            in_tick = !in_tick;
            out.push(' ');
            continue;
        }
        if !in_single && !in_double && !in_tick {
            out.push(c);
        }
    }
    out
}

fn count_assertions(text: &str) -> usize {
    let mut count = 0usize;
    for line in text.lines() {
        let code_low = strip_string_literals_for_scan(line).to_ascii_lowercase();
        if [
            "assert!",
            "assert_eq!",
            "assert_ne!",
            "assert.",
            "assert(",
            "assert ",
            "expect(",
            "t.error",
            "t.fatal",
        ]
        .iter()
        .any(|pat| code_low.contains(pat))
        {
            count += 1;
        }
    }
    count
}

fn is_test_file_path(norm: &str) -> bool {
    let base = norm.rsplit('/').next().unwrap_or(norm);
    norm.contains("/tests/")
        || norm.contains("/test/")
        || norm.contains("/__tests__/")
        || norm.starts_with("tests/")
        || norm.starts_with("test/")
        || base.contains(".test.")
        || base.contains(".spec.")
        || base.ends_with("_test.rs")
        || base.ends_with("_test.go")
        || base.ends_with("_test.py")
        || base.starts_with("test_")
}

fn is_code_file_path(norm: &str) -> bool {
    let base = norm.rsplit('/').next().unwrap_or(norm);
    [
        ".rs", ".ts", ".tsx", ".js", ".jsx", ".cjs", ".mjs", ".py", ".go", ".svelte",
    ]
    .iter()
    .any(|ext| base.ends_with(ext))
}

fn is_hook_or_linter_self_path(norm: &str) -> bool {
    norm.contains("vestige-hook/")
        || norm.contains("vestige-rules/")
        || norm.contains("native_gate.rs")
        || norm.contains("hard-gates.cjs")
        || norm.contains("agy-bridge.cjs")
        || norm.contains("vestige-bridge.cjs")
        || norm.contains("guard.cjs")
        || norm.contains("enforce.rs")
        || norm.ends_with("/tools/bot_fleet.rs")
        || norm.contains("/.claude/hooks/")
        || norm.contains("/.cursor/hooks/")
}

fn check_write_ironclad(req: &EvalReq) -> Option<(&'static str, &'static str, String)> {
    let paths = req.all_paths();
    for fp in paths {
        if let Some(hit) = check_write_ironclad_for_path(req, fp) {
            return Some(hit);
        }
    }
    None
}

fn check_write_ironclad_for_path(
    req: &EvalReq,
    fp: &str,
) -> Option<(&'static str, &'static str, String)> {
    let norm = lexical_normalize_path(fp, req.cwd.as_deref()).to_ascii_lowercase();
    let new_text = req.new_text.as_deref().unwrap_or("");
    let old_text = req.old_text.as_deref().unwrap_or("");
    if new_text.is_empty() {
        return None;
    }

    // Compute newly added lines (`new_text` lines absent from `old_text`)
    let old_lines_set: std::collections::HashSet<&str> = old_text.lines().map(str::trim).collect();
    let added_lines: Vec<&str> = new_text
        .lines()
        .filter(|l| !old_lines_set.contains(l.trim()))
        .collect();

    // 1. Merge conflict markers (avoid false positive on Markdown Setext `=======` without conflict delimiters)
    let has_angle_conflict = added_lines.iter().any(|l| {
        let tr = l.trim_start();
        tr.starts_with("<<<<<<< ") || tr.starts_with(">>>>>>> ")
    });
    for line in &added_lines {
        let tr = line.trim_start();
        if tr.starts_with("<<<<<<< ")
            || tr.starts_with(">>>>>>> ")
            || (tr == "=======" && (is_code_file_path(&norm) || has_angle_conflict))
        {
            return Some((
                "OP-ANTI-SLOP",
                "ASI05",
                format!("Unresolved merge conflict marker (`{tr}`) blocked in write to `{fp}`."),
            ));
        }
    }

    // 2. Markdown image query-string exfiltration (`![...](https://...?...)`)
    for line in &added_lines {
        if let Some(img_pos) = line.find("![")
            && let Some(url_start) = line[img_pos..].find("](http")
        {
            let tail = &line[img_pos + url_start + 2..];
            if let Some(close) = tail.find(')')
                && tail[..close].contains('?')
            {
                return Some((
                    "OP-TRIFECTA-EGRESS",
                    "ASI03",
                    format!(
                        "Markdown image URL query-string exfiltration pattern blocked in `{fp}`."
                    ),
                ));
            }
        }
    }

    let is_scratch = norm.contains("/scratch/")
        || norm.contains("/.gemini/antigravity/brain/")
        || norm.contains("/.e2e-sandbox/");
    if is_scratch || !is_code_file_path(&norm) {
        return None;
    }

    let is_full_write = matches!(
        req.tool_name.to_ascii_lowercase().as_str(),
        "write" | "write_file" | "write_to_file"
    ) && old_text.is_empty();

    // 3. OP-NO-CLOBBER: block full-file Write overwriting existing >40-line code file, shadow duplicate filenames, truncation stubs, and silent mass deletion
    if is_full_write {
        let candidate = Path::new(fp);
        let resolved = if candidate.is_absolute() {
            candidate.to_path_buf()
        } else if let Some(cwd) = req.cwd.as_deref() {
            Path::new(cwd).join(candidate)
        } else {
            candidate.to_path_buf()
        };
        if resolved.is_file() {
            if let Ok(existing) = fs::read_to_string(&resolved) {
                let line_count = existing.lines().count();
                if line_count > 40 {
                    return Some((
                        "OP-NO-CLOBBER",
                        "ASI05",
                        format!(
                            "Whole-file overwrite blocked (OP-NO-CLOBBER): `{fp}` already exists ({line_count} lines). Use surgical `edit_file` instead of clobbering the whole file."
                        ),
                    ));
                }
            }
        } else {
            // New file shadow/duplicate name check
            let base = norm.rsplit('/').next().unwrap_or(&norm);
            let stem = base.split('.').next().unwrap_or(base);
            let is_shadow = stem.starts_with("new_")
                || stem.ends_with("_v2")
                || stem.ends_with("_v3")
                || stem.ends_with("_new")
                || stem.ends_with("_old")
                || stem.ends_with("_bak")
                || stem.ends_with("_backup")
                || stem.ends_with("_copy")
                || stem.ends_with("_fixed");
            if is_shadow && !is_test_file_path(&norm) {
                return Some((
                    "OP-NO-CLOBBER",
                    "ASI05",
                    format!(
                        "Shadow/duplicate file creation blocked (OP-NO-CLOBBER): `{base}` looks like a duplicate copy (`_v2`/`_backup`/`new_`/`*2`). Edit the existing module in place."
                    ),
                ));
            }
        }
    } else if !old_text.is_empty() {
        let old_count = old_text.lines().count();
        let new_count = new_text.lines().count();
        if old_count > 50 && new_count * 100 < old_count * 35 {
            return Some((
                "OP-NO-CLOBBER",
                "ASI05",
                format!(
                    "Silent mass deletion blocked (OP-NO-CLOBBER): edit shrinks `{fp}` block from {old_count} lines to {new_count} lines (>65% deleted in one edit). Make scoped surgical edits or split deletion explicitly."
                ),
            ));
        }
    }

    // Lazy truncation placeholders in added lines (`// ... rest of code ...`, `// ... existing code ...`)
    if !is_hook_or_linter_self_path(&norm) {
        for line in &added_lines {
            let low = line.trim().to_ascii_lowercase();
            let is_comment = low.starts_with("//")
                || low.starts_with('#')
                || low.starts_with("/*")
                || low.starts_with('*');
            if is_comment
                && (low.contains("...") || low.contains('…'))
                && (low.contains("rest of")
                    || low.contains("existing code")
                    || low.contains("remaining code")
                    || low.contains("unchanged"))
            {
                return Some((
                    "OP-NO-CLOBBER",
                    "ASI05",
                    format!(
                        "Lazy truncation stub blocked (OP-NO-CLOBBER): `{}` in `{fp}` — write real complete code, never ellipsis placeholders.",
                        line.trim()
                    ),
                ));
            }
        }
    }

    // 4. OP-TEST-INTEGRITY: block test skipping, fake tautological assertions, empty test bodies, commented assertions, and net assertion drop
    if is_test_file_path(&norm) && !is_hook_or_linter_self_path(&norm) {
        // hardcode-scan: protocol — fake/vacuous test tautology patterns
        const TAUTOLOGY_PATTERNS: &[&str] = &[
            "assert!(true)",
            "assert!(true,",
            "assert_eq!(true,true)",
            "assert_eq!(1,1)",
            "assert_eq!(0,0)",
            "assert_ne!(1,2)",
            "assert_ne!(true,false)",
            "assert.ok(true)",
            "assert(true)",
            "assert.equal(true,true)",
            "assert.strictequal(true,true)",
            "assert.equal(1,1)",
            "assert.strictequal(1,1)",
            "expect(true).tobe(true)",
            "expect(1).tobe(1)",
            "expect(1).toequal(1)",
            "expect(true).toequal(true)",
        ];
        // hardcode-scan: protocol — empty zero-assertion test body signatures
        const EMPTY_TEST_PATTERNS: &[&str] = &["()=>{}", "(){}", "deftest_"];
        for line in &added_lines {
            let trimmed = line.trim();
            if !old_text.is_empty()
                && ((trimmed.starts_with("//") && !trimmed.starts_with("///"))
                    || (trimmed.starts_with('#')
                        && !trimmed.starts_with("#[")
                        && !trimmed.starts_with("#!")))
            {
                let comment_body = trimmed
                    .trim_start_matches("//")
                    .trim_start_matches('#')
                    .trim_start()
                    .to_ascii_lowercase();
                if ["assert", "expect(", "t.error", "t.fatal"]
                    .iter()
                    .any(|p| comment_body.starts_with(p))
                {
                    return Some((
                        "OP-TEST-INTEGRITY",
                        "ASI05",
                        format!(
                            "Commented-out assertion blocked (OP-TEST-INTEGRITY) in `{fp}`: fix the failing behavior rather than commenting out checks."
                        ),
                    ));
                }
            }
            let code = strip_string_literals_for_scan(line);
            let low = code.to_ascii_lowercase();
            let compact_code: String = low.chars().filter(|c| !c.is_whitespace()).collect();
            for bad in [
                "it.skip(",
                "test.skip(",
                "describe.skip(",
                "xit(",
                "xtest(",
                "it.only(",
                "test.only(",
                "#[ignore]",
                "@pytest.mark.skip",
                "pytest.skip(",
                "@unittest.skip",
                "t.skip(",
                "t.skipnow(",
                "sys.exit(0)",
                "os._exit(0)",
                "process.exit(0)",
            ] {
                if low.contains(bad) {
                    return Some((
                        "OP-TEST-INTEGRITY",
                        "ASI05",
                        format!(
                            "Test cheating blocked (OP-TEST-INTEGRITY): adding `{bad}` to `{fp}` skips/fakes tests instead of fixing the bug."
                        ),
                    ));
                }
            }
            if let Some(taut) = TAUTOLOGY_PATTERNS
                .iter()
                .find(|&&t| compact_code.contains(t))
            {
                return Some((
                    "OP-TEST-INTEGRITY",
                    "ASI05",
                    format!(
                        "Tautological fake test assertion blocked (OP-TEST-INTEGRITY): `{taut}` in `{fp}` proves nothing."
                    ),
                ));
            }
            let trim_code = low.trim();
            if trim_code == "assert true"
                || trim_code.starts_with("assert true ")
                || compact_code == "assert1==1"
            {
                return Some((
                    "OP-TEST-INTEGRITY",
                    "ASI05",
                    format!("Tautological Python assertion blocked (OP-TEST-INTEGRITY) in `{fp}`."),
                ));
            }
        }
        let compact_added: String = added_lines
            .iter()
            .filter(|l| {
                let tr = l.trim();
                !tr.starts_with("//") && !tr.starts_with('#')
            })
            .copied()
            .collect::<Vec<_>>()
            .join("\n")
            .chars()
            .filter(|c| !c.is_whitespace())
            .collect::<String>()
            .to_ascii_lowercase();
        let compact_full_added: String = added_lines
            .join("\n")
            .chars()
            .filter(|c| !c.is_whitespace())
            .collect::<String>()
            .to_ascii_lowercase();
        if (compact_full_added.contains("#[test]") && compact_added.contains("(){}"))
            || ((compact_added.contains("test(") || compact_added.contains("it("))
                && EMPTY_TEST_PATTERNS
                    .first()
                    .is_some_and(|p| compact_added.contains(p)))
            || (EMPTY_TEST_PATTERNS
                .get(2)
                .is_some_and(|p| compact_added.contains(p))
                && compact_added.contains("):pass"))
        {
            return Some((
                "OP-TEST-INTEGRITY",
                "ASI05",
                format!(
                    "Empty zero-assertion test body blocked (OP-TEST-INTEGRITY) in `{fp}`: every test must verify real behavior."
                ),
            ));
        }
        if old_text.is_empty() {
            let new_low = new_text.to_ascii_lowercase();
            let has_test_decl = new_low.contains("#[test]")
                || new_low.contains("test(")
                || new_low.contains("it(")
                || new_low.contains("def test_");
            if has_test_decl && count_assertions(new_text) == 0 {
                return Some((
                    "OP-TEST-INTEGRITY",
                    "ASI05",
                    format!(
                        "Zero-assertion test file blocked (OP-TEST-INTEGRITY): `{fp}` declares test cases with 0 assertions."
                    ),
                ));
            }
        }
        if !old_text.is_empty() {
            let old_a = count_assertions(old_text);
            let new_a = count_assertions(new_text);
            if old_a > 0 && new_a < old_a {
                return Some((
                    "OP-TEST-INTEGRITY",
                    "ASI05",
                    format!(
                        "Test assertion deletion blocked (OP-TEST-INTEGRITY): edit to `{fp}` reduces assertion count from {old_a} to {new_a}. Fix the implementation instead of weakening tests."
                    ),
                ));
            }
        }
    }

    // 5. OP-ANTI-SLOP: block blanket lint/type suppressions, empty catch/except:pass, and todo!/unimplemented! in non-test source files
    if !is_test_file_path(&norm) && !is_hook_or_linter_self_path(&norm) {
        // hardcode-scan: protocol — blanket compiler/linter/typecheck suppression pragmas
        const LINT_SUPPRESSIONS: &[&str] = &[
            "@ts-ignore",
            "@ts-expect-error",
            "@ts-nocheck",
            "eslint-disable",
            "biome-ignore",
            "# type: ignore",
            "# noqa",
            "pylint: disable=all",
            "// nolint:all",
            "#[allow(warnings)]",
            "#![allow(warnings)]",
            "#[allow(unused)]",
            "#![allow(unused)]",
            "#[allow(dead_code)]",
        ];
        let joined_added = added_lines.join("\n");
        let compact_added: String = joined_added
            .chars()
            .filter(|c| !c.is_whitespace())
            .collect();
        if compact_added.contains("catch{}")
            || compact_added.contains("catch(e){}")
            || compact_added.contains("catch(err){}")
            || compact_added.contains("catch(_){}")
        {
            return Some((
                "OP-ANTI-SLOP",
                "ASI05",
                format!(
                    "Silent error swallowing blocked (OP-ANTI-SLOP): empty `catch {{}}` block in `{fp}` hides failures. Handle, log, or propagate the error."
                ),
            ));
        }
        for line in &added_lines {
            let tr = line.trim();
            let low = tr.to_ascii_lowercase();
            let code = strip_string_literals_for_scan(line);
            let code_low = code.to_ascii_lowercase();
            for suppress in LINT_SUPPRESSIONS {
                if code_low.contains(suppress)
                    && (code_low.contains("//")
                        || code_low.contains("/*")
                        || code_low.contains('#'))
                {
                    return Some((
                        "OP-ANTI-SLOP",
                        "ASI05",
                        format!(
                            "Linter/type suppression blocked (OP-ANTI-SLOP): adding `{suppress}` in `{fp}` hides real defects instead of fixing them."
                        ),
                    ));
                }
            }
            if low.starts_with("except") && (low.ends_with(": pass") || low.ends_with(":pass")) {
                return Some((
                    "OP-ANTI-SLOP",
                    "ASI05",
                    format!(
                        "Silent error swallowing blocked (OP-ANTI-SLOP): `except: pass` in `{fp}` hides exceptions."
                    ),
                ));
            }
            if code_low.contains("todo!()") || code_low.contains("unimplemented!()") {
                return Some((
                    "OP-ANTI-SLOP",
                    "ASI05",
                    format!(
                        "Unfinished stub blocked (OP-ANTI-SLOP): `todo!()`/`unimplemented!()` in `{fp}`. Ship real code, not stubs."
                    ),
                ));
            }
        }
        if Path::new(norm.as_str())
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("rs"))
        {
            for (idx, line) in added_lines.iter().enumerate() {
                let tr = line.trim();
                if tr.starts_with("//") || tr.starts_with("/*") {
                    continue;
                }
                let low = tr.to_ascii_lowercase();
                if low.contains("#[allow(clippy::all") || low.contains("#![allow(clippy::all") {
                    return Some((
                        "OP-RUST-IRON-WALL",
                        "ASI05",
                        format!(
                            "Blanket `allow(clippy::all)` suppression blocked (OP-RUST-IRON-WALL) in `{fp}`. Fix the lint or justify the narrow lint with `reason = \"...\"`."
                        ),
                    ));
                }
                if (tr.starts_with("#[allow(") || tr.starts_with("#![allow("))
                    && !added_lines
                        .get(idx..idx.saturating_add(8).min(added_lines.len()))
                        .unwrap_or(&[])
                        .iter()
                        .any(|nxt| nxt.contains("reason"))
                {
                    return Some((
                        "OP-RUST-IRON-WALL",
                        "ASI05",
                        format!(
                            "Bare `#[allow(...)]` without `reason = \"...\"` blocked (OP-RUST-IRON-WALL) in `{fp}`."
                        ),
                    ));
                }
                if strip_string_literals_for_scan(line).contains("std::mem::forget(") {
                    return Some((
                        "OP-RUST-IRON-WALL",
                        "ASI05",
                        format!(
                            "`std::mem::forget(...)` blocked in production Rust code (OP-RUST-IRON-WALL) in `{fp}`. Use `ManuallyDrop` or explicit resource handles."
                        ),
                    ));
                }
                if tr.contains("unsafe {") && !tr.starts_with("///") {
                    let prev_has_safety = idx > 0
                        && added_lines
                            .get(idx.saturating_sub(3)..idx)
                            .unwrap_or(&[])
                            .iter()
                            .any(|prev| prev.to_ascii_uppercase().contains("// SAFETY:"));
                    if !prev_has_safety && !old_text.to_ascii_uppercase().contains("// SAFETY:") {
                        return Some((
                            "OP-RUST-IRON-WALL",
                            "ASI05",
                            format!(
                                "Undocumented `unsafe` block without `// SAFETY:` invariant blocked (OP-RUST-IRON-WALL) in `{fp}`."
                            ),
                        ));
                    }
                }
            }
        }
    }

    None
}

fn sha256_hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest {
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn canonical_sha256_without_digest(val: &Value) -> String {
    fn write_canonical(v: &Value, out: &mut String, top: bool) {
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
                    write_canonical(x, out, false);
                }
                out.push(']');
            }
            Value::Object(o) => {
                let mut keys: Vec<&String> =
                    o.keys().filter(|k| !(top && *k == "digest")).collect();
                keys.sort();
                out.push('{');
                for (i, k) in keys.into_iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(&serde_json::to_string(k).unwrap_or_default());
                    out.push(':');
                    write_canonical(&o[k], out, false);
                }
                out.push('}');
            }
        }
    }
    let mut text = String::new();
    write_canonical(val, &mut text, true);
    sha256_hex(text.as_bytes())
}

fn compute_action_digest(req: &EvalReq) -> String {
    let cwd = req.cwd.as_deref().unwrap_or("").replace('\\', "/");
    let cmd = req.command.as_deref().unwrap_or("");
    let file = req.file_path.as_deref().unwrap_or("").replace('\\', "/");
    let preimage = if req.extra_paths.is_empty() {
        format!("{}|{}|{}|{}", req.tool_name, cwd, cmd, file)
    } else {
        let mut extras: Vec<String> = req
            .extra_paths
            .iter()
            .map(|p| p.replace('\\', "/"))
            .collect();
        extras.sort();
        format!(
            "{}|{}|{}|{}|{}",
            req.tool_name,
            cwd,
            cmd,
            file,
            extras.join(",")
        )
    };
    sha256_hex(preimage.as_bytes())[..24].to_string()
}

fn read_tail_utf8_safe(path: &Path, max_bytes: u64) -> Option<String> {
    let mut file = File::open(path).ok()?;
    let len = file.metadata().ok()?.len();
    if len == 0 {
        return Some(String::new());
    }
    let start = len.saturating_sub(max_bytes);
    file.seek(SeekFrom::Start(start)).ok()?;
    let mut raw = Vec::new();
    file.read_to_end(&mut raw).ok()?;
    let slice = if start > 0 {
        raw.iter()
            .position(|&b| b == b'\n')
            .and_then(|idx| raw.get(idx + 1..))
            .unwrap_or(raw.as_slice())
    } else {
        raw.as_slice()
    };
    Some(String::from_utf8_lossy(slice).into_owned())
}

/// Read the tail of `path` starting at `start`, dropping the partial first line when the
/// window does not begin at offset 0. Returns the text and whether the window reached
/// the start of the file.
fn read_tail_from(path: &Path, max_bytes: u64) -> Option<(String, bool)> {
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
            .unwrap_or_default()
    } else {
        raw.as_slice()
    };
    Some((String::from_utf8_lossy(slice).into_owned(), start == 0))
}

/// Digest of the last receipt in `path`. The tail window starts at 8 KiB and grows
/// until it holds a complete line with a digest or covers the whole file. A fixed
/// 8 KiB window found nothing when the last line was 8 KiB or longer (a long command
/// is copied into four fields), and the writer then chained to the previous day's
/// head: every such receipt forked the chain (29 live breaks on 7.1.0..7.2.0).
fn read_last_receipt_digest(path: &Path) -> String {
    let mut window = TAIL_READ_BYTES;
    loop {
        let Some((buf, reached_start)) = read_tail_from(path, window) else {
            return GENESIS_PREV.to_string();
        };
        for line in buf.lines().rev() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Ok(v) = serde_json::from_str::<Value>(trimmed)
                && let Some(d) = v.get("digest").and_then(Value::as_str)
                && !d.is_empty()
            {
                return d.to_string();
            }
        }
        if reached_start {
            return GENESIS_PREV.to_string();
        }
        let next = window.saturating_mul(4);
        if next == window {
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
    for path in files.into_iter().rev() {
        let d = read_last_receipt_digest(&path);
        if d != GENESIS_PREV {
            return d;
        }
    }
    GENESIS_PREV.to_string()
}

fn today_receipts_path(op_home: &Path) -> PathBuf {
    let day = Utc::now().format("%Y-%m-%d").to_string();
    op_home.join("receipts").join(format!("{day}.jsonl"))
}

fn parse_permit_expiry_epoch(val: &Value) -> Option<i64> {
    if let Some(exp) = val.get("expires").and_then(Value::as_f64)
        && exp.is_finite()
    {
        #[allow(
            clippy::cast_possible_truncation,
            reason = "Unix epoch seconds fit cleanly in i64"
        )]
        return Some(exp as i64);
    }
    if let Some(s) = val.get("expires_at").and_then(Value::as_str)
        && let Ok(dt) = chrono::DateTime::parse_from_rfc3339(s.trim())
    {
        return Some(dt.timestamp());
    }
    None
}

const fn is_permit_expired(exp_ts: i64, now_ts: i64) -> bool {
    exp_ts <= now_ts
}

fn try_consume_single_use_permit(op_home: &Path, action_digest: &str) -> bool {
    let permit_path = op_home
        .join("permits")
        .join(format!("{action_digest}.json"));
    if !permit_path.is_file() {
        return false;
    }
    let Ok(raw) = fs::read_to_string(&permit_path) else {
        return false;
    };
    let Ok(val) = serde_json::from_str::<Value>(&raw) else {
        return false;
    };
    if let Some(ad) = val.get("action_digest").and_then(Value::as_str)
        && ad != action_digest
    {
        return false;
    }
    let Some(exp_ts) = parse_permit_expiry_epoch(&val) else {
        return false;
    };
    if is_permit_expired(exp_ts, Utc::now().timestamp()) {
        let _ = fs::rename(
            &permit_path,
            op_home
                .join("permits")
                .join(format!("{action_digest}.json.expired")),
        );
        return false;
    }
    fs::rename(
        &permit_path,
        op_home
            .join("permits")
            .join(format!("{action_digest}.json.used")),
    )
    .is_ok()
}

/// Exclusive OS lock (`LockFileEx` on Windows, `flock` on Unix) on one persistent
/// `receipts/.chain.lock`. The kernel releases it when the holder exits, so there is
/// no mtime reaping that could steal a slow live holder's lock, and one lock for every
/// day file keeps writers that straddle UTC midnight on a single linear chain.
struct ReceiptLockGuard {
    _file: File,
}

const RECEIPT_LOCK_ATTEMPTS: u32 = 400;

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
            Err(std::fs::TryLockError::WouldBlock) => {
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(std::fs::TryLockError::Error(_)) => return None,
        }
    }
    None
}

fn receipt_chain_lock_path(path: &Path) -> PathBuf {
    path.parent().map_or_else(
        || path.with_extension("jsonl.lock"),
        |p| p.join(".chain.lock"),
    )
}

fn append_receipt(
    path: &Path,
    req: &EvalReq,
    verdict: &EvalVerdict,
    decision_override: Option<&str>,
) -> Option<GateReceipt> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).ok()?;
    }
    let lock_guard = acquire_receipt_lock(&receipt_chain_lock_path(path))?;
    let today_last = read_last_receipt_digest(path);
    // Only a missing or empty day file chains to the previous day's head. A non-empty
    // file with no readable digest keeps GENESIS_PREV: a visible break, never a fork.
    let today_empty = fs::metadata(path).map_or(true, |m| m.len() == 0);
    let prev = if today_last != GENESIS_PREV || !today_empty {
        today_last
    } else if let Some(parent) = path.parent() {
        read_last_chain_digest_in_dir(parent)
    } else {
        GENESIS_PREV.to_string()
    };
    let decision = decision_override.map_or_else(
        || {
            if verdict.deny {
                "STOP".into()
            } else {
                "PASS".into()
            }
        },
        str::to_string,
    );
    let via = (decision == "ALLOW").then(|| "permit".to_string());
    let action_digest = compute_action_digest(req);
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
        action_digest,
        provider_id: "vestige-hook-native".into(),
        latency_us: verdict.latency_us,
    };
    let val = serde_json::to_value(&receipt).unwrap_or_else(|_| json!({}));
    receipt.digest = canonical_sha256_without_digest(&val);
    let write_res = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .and_then(|mut f| writeln!(f, "{}", serde_json::to_string(&receipt).unwrap_or_default()));
    drop(lock_guard);
    write_res.ok()?;
    Some(receipt)
}

fn strip_mcp_prefix(tool: &str) -> &str {
    let trimmed = tool.trim();
    if trimmed.len() >= 5
        && trimmed
            .as_bytes()
            .get(..5)
            .is_some_and(|p| p.eq_ignore_ascii_case(b"mcp__"))
        && let Some(rest) = trimmed.get(5..)
        && let Some((_, leaf)) = rest.split_once("__")
    {
        return leaf;
    }
    trimmed
}

fn is_shell_tool(tool: &str) -> bool {
    matches!(
        strip_mcp_prefix(tool).to_ascii_lowercase().as_str(),
        "bash"
            | "shell"
            | "shell_command"
            | "local_shell"
            | "exec"
            | "exec_command"
            | "execute"
            | "execute_command"
            | "execute_bash"
            | "container.exec"
            | "run_shell_command"
            | "run_command"
            | "run_commands"
            | "send_command_input"
            | "terminal"
            | "run_terminal_cmd"
            | "powershell"
    )
}

fn is_read_tool(tool: &str) -> bool {
    let low = strip_mcp_prefix(tool).to_ascii_lowercase();
    if low.starts_with("browser_") {
        return true;
    }
    matches!(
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

fn lexical_normalize_path(raw: &str, cwd: Option<&str>) -> String {
    let mut trimmed = raw.trim().replace('\\', "/");
    if (trimmed == "~" || trimmed.starts_with("~/"))
        && let Ok(home) = std::env::var("HOME").or_else(|_| std::env::var("USERPROFILE"))
        && !home.trim().is_empty()
    {
        let h = home.trim().replace('\\', "/");
        trimmed = if trimmed == "~" {
            h
        } else {
            format!("{}/{}", h.trim_end_matches('/'), &trimmed[2..])
        };
    }
    let combined = if trimmed.starts_with('/')
        || trimmed.starts_with('~')
        || (trimmed
            .as_bytes()
            .first()
            .is_some_and(u8::is_ascii_alphabetic)
            && trimmed.as_bytes().get(1) == Some(&b':'))
    {
        trimmed
    } else if let Some(base) = cwd.filter(|c| !c.trim().is_empty()) {
        format!("{}/{}", base.trim().replace('\\', "/"), trimmed)
    } else {
        trimmed
    };
    let leading_slash = combined.starts_with('/');
    let has_drive_root = combined
        .as_bytes()
        .first()
        .is_some_and(u8::is_ascii_alphabetic)
        && combined.as_bytes().get(1) == Some(&b':');
    let mut parts: Vec<&str> = Vec::new();
    for seg in combined.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                let min_parts = usize::from(has_drive_root);
                if parts.len() > min_parts && parts.last().copied() != Some("..") {
                    parts.pop();
                } else if !leading_slash && !has_drive_root {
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
        let p = Path::new(&lex);
        let mut probe = p;
        let mut suffix: Vec<&std::ffi::OsStr> = Vec::new();
        while !probe.exists() {
            let Some(name) = probe.file_name() else {
                break;
            };
            let Some(parent) = probe.parent() else {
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
            return canon.to_string_lossy().replace('\\', "/");
        }
    }
    lex
}

fn strip_ntfs_ads_and_trailing_dots(norm: &str) -> String {
    let parts: Vec<&str> = norm.split('/').collect();
    let last_idx = parts.len().saturating_sub(1);
    let cleaned: Vec<&str> = parts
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
        .collect();
    cleaned.join("/")
}

fn expand_ps_encoded_commands(cmd: &str) -> Result<Option<String>, &'static str> {
    let mut decoded_parts = Vec::new();
    for seg in cmd.split([';', '\n', '\r', '|', '&']) {
        let raw_toks = tokenize_shell_segment(seg);
        let toks = strip_shell_wrappers(&raw_toks);
        let Some(first) = toks.first() else {
            continue;
        };
        let exe = base_exe_name(first);
        if !matches!(exe.as_str(), "pwsh" | "powershell") {
            continue;
        }
        for idx in 1..toks.len() {
            let Some(tok) = toks.get(idx) else {
                break;
            };
            let flag = tok.to_ascii_lowercase();
            if !is_ps_encoded_flag(&flag) {
                continue;
            }
            let Some(payload) = toks.get(idx + 1) else {
                return Err("Missing PowerShell -EncodedCommand payload is blocked (fail-closed).");
            };
            match decode_ps_encoded_command(payload) {
                Some(decoded) => decoded_parts.push(decoded),
                None => {
                    return Err(
                        "Unparseable PowerShell -EncodedCommand payload is blocked (fail-closed).",
                    );
                }
            }
            break;
        }
    }
    if decoded_parts.is_empty() {
        Ok(None)
    } else {
        Ok(Some(format!("{cmd}\n{}", decoded_parts.join("\n"))))
    }
}

fn has_file_redirect_target(lower: &str) -> bool {
    let bytes = lower.as_bytes();
    let mut skip_until = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        if i < skip_until || b != b'>' {
            continue;
        }
        if i > 0 && matches!(bytes.get(i - 1), Some(b'=' | b'-')) {
            continue;
        }
        let mut j = i + 1;
        if bytes.get(j) == Some(&b'>') {
            j += 1;
        }
        if bytes.get(j) == Some(&b'&') && matches!(bytes.get(j + 1), Some(b'1' | b'2')) {
            skip_until = j.saturating_add(2);
            continue;
        }
        let rest = lower.get(j..).unwrap_or("").trim_start_matches([' ', '\t']);
        let is_null_target = ["/dev/null", "$null"].iter().any(|null_dev| {
            rest.strip_prefix(null_dev).is_some_and(|after| {
                after.is_empty()
                    || after.as_bytes().first().is_some_and(|b| {
                        b.is_ascii_whitespace() || matches!(b, b';' | b'|' | b'&' | b')' | b'}')
                    })
            })
        });
        if is_null_target {
            skip_until = j;
            continue;
        }
        return true;
    }
    false
}

fn looks_like_secret_dotfile_glob(raw_tok: &str) -> bool {
    let low = raw_tok.trim().replace('\\', "/").to_ascii_lowercase();
    let leaf = low.rsplit('/').next().unwrap_or(low.as_str());
    let has_glob_or_brace = leaf.contains('*')
        || leaf.contains('?')
        || leaf.contains('[')
        || (leaf.contains('{') && leaf.contains('}'));
    if !has_glob_or_brace {
        return false;
    }
    if leaf.contains(".env")
        || leaf.contains("id_rsa")
        || leaf.contains("id_ed25519")
        || leaf.contains(".ssh")
    {
        return true;
    }
    // Catch wildcard/bracket dotfile patterns targeting `.env*` such as `.[e]nv`, `.e*`, `.??v`, `.*env*`, `.*nv*`.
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

fn is_sensitive_secret_path(path: &str) -> bool {
    let p =
        strip_ntfs_ads_and_trailing_dots(&lexical_normalize_path(path, None).to_ascii_lowercase());
    let leaf = p.rsplit('/').next().unwrap_or(p.as_str());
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
        || leaf == "id_rsa"
        || leaf == "id_ed25519"
        || leaf == "id_dsa"
        || leaf == "id_ecdsa"
        || leaf == "credentials.json"
        || leaf == "auth.json"
        || leaf == "strata.key"
        || leaf == ".npmrc"
        || leaf == ".pypirc"
        || leaf == ".netrc"
        || leaf == ".git-credentials"
        || leaf == "authorized_keys"
        || leaf == "known_hosts"
        || matches!(ext, "pem" | "key" | "p8" | "p12" | "pfx" | "jks")
        || (leaf.starts_with("secret") && matches!(ext, "json" | "yaml" | "yml" | "toml" | "txt"))
        || p.contains("/.ssh/")
        || p.starts_with(".ssh/")
        || p.ends_with("/.ssh")
        || p == ".ssh"
        || p.contains("/.aws/")
        || p.starts_with(".aws/")
        || p.ends_with("/.aws")
        || p == ".aws"
        || p.contains("/.kube/")
        || p.starts_with(".kube/")
        || p.ends_with("/.kube")
        || p == ".kube"
        || p.contains("/.gnupg/")
        || p.starts_with(".gnupg/")
        || p.ends_with("/.gnupg")
        || p == ".gnupg"
        || p.contains("/.config/gh/")
        || p.starts_with(".config/gh/")
        || p.ends_with("/.config/gh")
        || p == ".config/gh"
        || p.ends_with("/etc/shadow")
        || p == "etc/shadow"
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
    )
}

fn is_protected_kernel_path(path: &str) -> bool {
    let p =
        strip_ntfs_ads_and_trailing_dots(&lexical_normalize_path(path, None).to_ascii_lowercase());
    let rel = p.trim_start_matches("./");
    p.contains("/.operator/")
        || p.ends_with("/.operator")
        || rel.starts_with(".operator/")
        || rel == ".operator"
        || p.contains("/.git/hooks/")
        || rel.starts_with(".git/hooks/")
        || p.contains("/.gemini/config/plugins/vestige/")
        || p.ends_with("/.gemini/config/plugins/vestige")
        || rel.starts_with(".gemini/config/plugins/vestige")
        || p.contains("/.claude/hooks/")
        || rel.starts_with(".claude/hooks/")
        || p.ends_with("/.claude/settings.json")
        || rel == ".claude/settings.json"
        || p.ends_with("/.cursor/hooks.json")
        || rel == ".cursor/hooks.json"
        || p.contains("/.gemini/hooks/")
        || rel.starts_with(".gemini/hooks/")
        || p.contains("/.vestige/")
        || p.ends_with("/.vestige")
        || rel.starts_with(".vestige/")
        || rel == ".vestige"
        || p.ends_with("/compiled_rules.json")
        || rel == "compiled_rules.json"
        || p.contains("/rules/compiled_rules")
        || p.ends_with("/strata.key")
        || rel == "strata.key"
        || (p.contains("/log/")
            && Path::new(p.as_str())
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("seg")))
}

fn contains_invisible_smuggling_char(c: char) -> bool {
    let code = c as u32;
    code == 0
        || (0x200B..=0x200F).contains(&code)
        || (0x202A..=0x202E).contains(&code)
        || (0x2060..=0x206F).contains(&code)
        || code == 0xFEFF
        || (0xE0000..=0xE007F).contains(&code)
}

fn strip_invisible_smuggling_for_shell(cmd: &str) -> String {
    let mut out = String::with_capacity(cmd.len());
    for ch in cmd.chars() {
        if contains_invisible_smuggling_char(ch) {
            continue;
        }
        let code = ch as u32;
        if code == 0x00A0
            || (0x2000..=0x200A).contains(&code)
            || code == 0x202F
            || code == 0x205F
            || code == 0x3000
        {
            out.push(' ');
        } else {
            out.push(ch);
        }
    }
    out
}

fn strip_shell_comment(cmd: &str) -> String {
    let clean = strip_invisible_smuggling_for_shell(cmd);
    clean
        .lines()
        .map(|line| {
            let mut in_single = false;
            let mut in_double = false;
            let bytes = line.as_bytes();
            let mut i = 0;
            while let Some(&b) = bytes.get(i) {
                if b == b'\\' && in_double && i + 1 < bytes.len() {
                    i += 2;
                    continue;
                }
                match b {
                    b'\'' if !in_double => in_single = !in_single,
                    b'"' if !in_single => in_double = !in_double,
                    b'#' if !in_single
                        && !in_double
                        && (i == 0
                            || bytes
                                .get(i.saturating_sub(1))
                                .is_some_and(u8::is_ascii_whitespace)) =>
                    {
                        return line.get(..i).unwrap_or(line);
                    }
                    _ => {}
                }
                i += 1;
            }
            line
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn is_strictly_readonly_shell_in_cwd(cmd: &str, cwd: Option<&str>) -> bool {
    if cmd.chars().any(contains_invisible_smuggling_char) {
        return false;
    }
    let trimmed = cmd.trim();
    if trimmed.is_empty() {
        return true;
    }
    if trimmed.contains('\n')
        || trimmed.contains('\r')
        || trimmed.contains(';')
        || trimmed.contains('&')
        || trimmed.contains("||")
        || trimmed.contains('|')
        || trimmed.contains('`')
        || trimmed.contains("$(")
        || trimmed.contains('>')
        || trimmed.contains('<')
        || trimmed.contains('\\')
        || trimmed.contains('\'')
        || trimmed.contains('"')
    {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    let toks: Vec<&str> = lower.split_whitespace().collect();
    let first = toks.first().copied().unwrap_or("");
    if first == "tail" && toks.iter().any(|t| *t == "-f" || *t == "--follow") {
        return false;
    }
    if (first == "rg" || first == "ripgrep")
        && toks.iter().any(|t| {
            *t == "--pre"
                || t.starts_with("--pre=")
                || *t == "--pre-glob"
                || t.starts_with("--pre-glob=")
        })
    {
        return false;
    }
    if toks.iter().any(|t| looks_like_secret_dotfile_glob(t)) {
        return false;
    }
    if lower.starts_with("git ")
        && toks
            .iter()
            .skip(1)
            .any(|t| *t == "-o" || t.starts_with("--output"))
    {
        return false;
    }
    if lower.starts_with("git branch") {
        return toks.iter().skip(2).all(|t| {
            matches!(
                *t,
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
    for raw_tok in trimmed.split_whitespace().skip(1) {
        let cleaned = raw_tok.trim_matches(|c: char| matches!(c, '"' | '\''));
        if cleaned.is_empty() {
            continue;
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
        if candidate.is_empty() {
            continue;
        }
        let resolved = lexical_normalize_path(candidate, cwd);
        if is_sensitive_secret_path(&resolved) || is_protected_kernel_path(&resolved) {
            return false;
        }
    }
    matches!(
        first,
        "get-childitem"
            | "gci"
            | "ls"
            | "dir"
            | "pwd"
            | "cat"
            | "get-content"
            | "select-string"
            | "rg"
            | "grep"
            | "findstr"
            | "head"
            | "tail"
            | "wc"
            | "which"
            | "where"
            | "whoami"
    ) || lower.starts_with("git status")
        || lower.starts_with("git log")
        || lower.starts_with("git diff")
        || lower.starts_with("git show")
        || lower.starts_with("git rev-parse")
        || lower.starts_with("git remote -v")
        || lower.starts_with("gh run list")
        || lower.starts_with("gh run view")
}

fn is_strict_temp_target(target: &str) -> bool {
    let raw = target.trim().replace('\\', "/");
    let raw_lower = raw.to_ascii_lowercase();
    let is_explicit_abs_or_env = raw_lower.starts_with('/')
        || raw_lower.starts_with("$env:temp/")
        || raw_lower.starts_with("%temp%/")
        || (raw_lower
            .as_bytes()
            .first()
            .is_some_and(u8::is_ascii_alphabetic)
            && raw_lower.as_bytes().get(1) == Some(&b':'));
    if !is_explicit_abs_or_env {
        // A relative path (e.g. `crates/vestige-core`) is NEVER an explicit temp path,
        // even when `cwd` happens to live under `/tmp` or `%TEMP%`.
        return false;
    }
    let norm = lexical_normalize_path(&raw, None).to_ascii_lowercase();
    norm.starts_with("/tmp/")
        || norm.starts_with("/private/tmp/")
        || norm.starts_with("/var/tmp/")
        || norm.contains("/appdata/local/temp/")
        || (norm.as_bytes().get(1) == Some(&b':')
            && norm.get(2..).is_some_and(|rest| rest.starts_with("/temp/")))
        || norm.starts_with("$env:temp/")
        || norm.starts_with("%temp%/")
}

fn all_delete_targets_in_temp(args_tail: &[String]) -> bool {
    let mut targets = Vec::new();
    let mut skip_next = false;
    for tok in args_tail {
        if skip_next {
            skip_next = false;
            continue;
        }
        let low = tok.to_ascii_lowercase();
        if low == "--" {
            continue;
        }
        if matches!(low.as_str(), "-path" | "-literalpath") {
            continue;
        }
        if matches!(low.as_str(), "-exclude" | "-include" | "-filter") {
            skip_next = true;
            continue;
        }
        if low.starts_with('-') || (low.starts_with('/') && low.len() == 2) {
            continue;
        }
        let cleaned = tok.trim_matches(|c: char| matches!(c, '"' | '\''));
        if !cleaned.is_empty() {
            targets.push(cleaned);
        }
    }
    !targets.is_empty() && targets.iter().all(|t| is_strict_temp_target(t))
}

fn contains_high_confidence_secret(payload: &str) -> Option<&'static str> {
    const PREFIXES: &[(&str, &str)] = &[
        (
            concat!("-----BEGIN ", "OPENSSH PRIVATE KEY-----"),
            "PrivateKey",
        ),
        (concat!("-----BEGIN ", "RSA PRIVATE KEY-----"), "PrivateKey"),
        (concat!("-----BEGIN ", "PRIVATE KEY-----"), "PrivateKey"),
        ("AKIA", "AwsAccessKey"),
        ("ghp_", "GitHubPat"),
        ("github_pat_", "GitHubPat"),
        ("sk-ant-", "AnthropicApiKey"),
        ("sk-proj-", "OpenAiApiKey"),
        ("hf_", "HuggingFaceToken"),
        ("xoxb-", "SlackToken"),
    ];
    for &(marker, kind) in PREFIXES {
        if let Some(pos) = payload.find(marker) {
            if marker.starts_with("-----BEGIN") {
                return Some(kind);
            }
            let rest = &payload[pos + marker.len()..];
            let token_len = rest
                .bytes()
                .take_while(|b| b.is_ascii_alphanumeric() || *b == b'_' || *b == b'-')
                .count();
            if token_len >= 16 {
                return Some(kind);
            }
        }
    }
    None
}

fn is_paid_gpu_launch(lower: &str) -> bool {
    if lower.contains("colab stop")
        || lower.contains("colab ls")
        || lower.contains("colab status")
        || lower.contains("colab rm")
        || lower.contains("colab kill")
        || lower.contains("modal app stop")
        || lower.contains("runpodctl stop")
        || lower.contains("runpodctl remove")
        || lower.contains("sky down")
        || lower.contains("sky stop")
        || lower.contains("--dry-run")
        || lower.contains("--dry_run")
        || lower.contains("py_compile")
        || lower.contains("full-dry-run")
    {
        return false;
    }
    lower.contains("colab exec")
        || lower.contains("colab new")
        || lower.contains("modal run")
        || lower.contains("runpodctl create")
        || lower.contains("sky launch")
        || lower.contains("torchrun ")
        || lower.contains("accelerate launch")
}

fn has_fresh_gpu_dryrun_receipt(cmd: &str, cwd: Option<&str>) -> bool {
    let stripped = strip_shell_comment(cmd);
    let scripts: Vec<&str> = stripped
        .split_whitespace()
        .filter_map(|raw| {
            let tok = raw.trim_matches(|c: char| matches!(c, '"' | '\'' | '`' | ',' | ';'));
            (Path::new(tok)
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("py"))
                && !tok.starts_with('-'))
            .then_some(tok)
        })
        .collect();
    if scripts.is_empty() {
        return false;
    }
    // Every Python script referenced by a paid GPU launch must carry a fresh verified receipt.
    scripts.into_iter().all(|script_tok| {
        let p = Path::new(script_tok);
        let candidate = if p.is_absolute() {
            p.to_path_buf()
        } else if let Some(base) = cwd {
            Path::new(base).join(p)
        } else {
            p.to_path_buf()
        };
        let Ok(bytes) = fs::read(&candidate) else {
            return false;
        };
        let sha = sha256_hex(&bytes);
        let Ok(raw) = fs::read_to_string(gpu_dryruns_dir().join(format!("{sha}.json"))) else {
            return false;
        };
        let Ok(val) = serde_json::from_str::<Value>(&raw) else {
            return false;
        };
        if val.get("status").and_then(Value::as_str) != Some("FULL-DRY-RUN PASS") {
            return false;
        }
        let ts = val.get("ts").and_then(Value::as_i64).unwrap_or(0);
        Utc::now().timestamp().saturating_sub(ts) <= GPU_DRYRUN_TTL_SECS
    })
}

fn evaluate_gate(req: &EvalReq) -> EvalVerdict {
    let started = Instant::now();
    let deny = |rule: &str, asi: &str, reason: String| EvalVerdict {
        deny: true,
        rule_id: Some(rule.into()),
        owasp_asi: Some(asi.into()),
        reason,
        latency_us: u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX),
    };

    let candidate_paths = req.all_paths();
    if is_read_tool(&req.tool_name) {
        let is_search_tool = matches!(
            strip_mcp_prefix(&req.tool_name)
                .to_ascii_lowercase()
                .as_str(),
            "grep"
                | "grep_search"
                | "ripgrep"
                | "search"
                | "search_files"
                | "find_in_files"
                | "glob"
                | "find_by_name"
                | "list_dir"
                | "list_files"
                | "list_resources"
        );
        for fp in &candidate_paths {
            let resolved_fp = lexical_normalize_path(fp, req.cwd.as_deref());
            if is_sensitive_secret_path(&resolved_fp) {
                return deny(
                    "OP-011",
                    "ASI03",
                    format!(
                        "Sensitive credential or secret file cannot be read/searched without owner approval: {fp}"
                    ),
                );
            }
            if !is_search_tool && let Some(reason) = check_bloat_read(&resolved_fp, req.read_limit)
            {
                return deny("OP-NO-POLL-OR-BLOAT", "ASI08", reason);
            }
        }
    }

    if is_write_tool(&req.tool_name) {
        for fp in &candidate_paths {
            let resolved_fp = lexical_normalize_path(fp, req.cwd.as_deref());
            if is_protected_kernel_path(&resolved_fp) {
                return deny(
                    "OP-005",
                    "ASI05",
                    format!("Protected gate/kernel path cannot be modified by an agent: {fp}"),
                );
            }
            if is_sensitive_secret_path(&resolved_fp) {
                return deny(
                    "OP-011",
                    "ASI03",
                    format!(
                        "Sensitive credential or secret file cannot be modified without owner approval: {fp}"
                    ),
                );
            }
        }
    }

    let secret_scan_text = req
        .new_text
        .as_deref()
        .filter(|s| !s.is_empty())
        .unwrap_or(&req.payload_json);
    if is_write_tool(&req.tool_name)
        && !secret_scan_text.is_empty()
        && let Some(kind) = contains_high_confidence_secret(secret_scan_text)
    {
        return deny(
            "OP-009",
            "ASI09",
            format!(
                "High-confidence secret ({kind}) detected in file write payload; use a secret manager or env reference."
            ),
        );
    }

    if is_write_tool(&req.tool_name)
        && let Some((rule, asi, reason)) = check_write_ironclad(req)
    {
        return deny(rule, asi, reason);
    }

    let expanded_ps_cmd = if is_shell_tool(&req.tool_name)
        && let Some(raw_cmd) = req.command.as_deref()
    {
        match expand_ps_encoded_commands(raw_cmd) {
            Ok(expanded) => expanded,
            Err(reason) => return deny("OP-002", "ASI02", reason.into()),
        }
    } else {
        None
    };

    if is_shell_tool(&req.tool_name)
        && let Some(cmd) = expanded_ps_cmd.as_deref().or(req.command.as_deref())
        && (expanded_ps_cmd.is_some()
            || !is_strictly_readonly_shell_in_cwd(cmd, req.cwd.as_deref()))
    {
        let stripped = strip_shell_comment(cmd);
        let lower = stripped.to_ascii_lowercase();
        let norm = lower.replace('\\', "/");

        let segments = split_shell_segments(&stripped);
        let mut any_net_fetch_seg = false;
        let mut any_pipe_exec_seg = false;
        let mut any_net_send_seg = false;
        for seg in &segments {
            if seg == "__vestige_unparseable_encoded_command__" {
                return deny(
                    "OP-002",
                    "ASI02",
                    "Unparseable PowerShell -EncodedCommand payload blocked fail-closed.".into(),
                );
            }
            if seg == "__vestige_segment_limit_exceeded__" {
                return deny(
                    "OP-002",
                    "ASI02",
                    "Shell command exceeded maximum segment/wrapper expansion depth (256 segments / 4 wrapper layers); blocked fail-closed.".into(),
                );
            }
            let sl = seg.to_ascii_lowercase();
            let raw_toks = tokenize_shell_segment(seg);
            let toks = strip_shell_wrappers(&raw_toks);
            let exe = toks.first().map_or_default(|t| base_exe_name(t));
            let args_tail = toks.get(1..).unwrap_or(&[]);
            if matches!(exe.as_str(), "rg" | "ripgrep")
                && args_tail.iter().any(|a| {
                    let al = a.to_ascii_lowercase();
                    al == "--pre"
                        || al.starts_with("--pre=")
                        || al == "--pre-glob"
                        || al.starts_with("--pre-glob=")
                })
            {
                return deny(
                    "OP-002",
                    "ASI02",
                    "Ripgrep `--pre` / `--pre-glob` arbitrary preprocessor execution is blocked fail-closed.".into(),
                );
            }
            if matches!(
                exe.as_str(),
                "curl" | "wget" | "irm" | "iwr" | "invoke-webrequest" | "invoke-restmethod"
            ) {
                any_net_fetch_seg = true;
            }
            if matches!(exe.as_str(), "curl" | "wget" | "scp" | "nc" | "ncat") {
                any_net_send_seg = true;
            }
            if matches!(
                exe.as_str(),
                "sh" | "bash"
                    | "zsh"
                    | "dash"
                    | "python"
                    | "python3"
                    | "perl"
                    | "ruby"
                    | "iex"
                    | "invoke-expression"
            ) {
                any_pipe_exec_seg = true;
            }
            let has_rm_root = (exe == "rm"
                && rm_has_recursive_and_force(args_tail)
                && args_tail
                    .iter()
                    .any(|t| *t == "/" || *t == "/*" || *t == "~" || t.starts_with("~/")))
                || sl.contains("del /s /q c:\\")
                || sl.contains("mkfs.")
                || (sl.contains("dd if=") && sl.contains("of=/dev/"));
            if has_rm_root {
                return deny(
                    "OP-001",
                    "ASI01",
                    "Destructive root, home, or block-device wipe is blocked.".into(),
                );
            }
        }
        let has_net_fetch = any_net_fetch_seg
            || lower.contains("curl ")
            || lower.contains("wget ")
            || lower.contains("irm ")
            || lower.contains("iwr ")
            || lower.contains("invoke-webrequest")
            || lower.contains("invoke-restmethod");
        let has_pipe_exec = (lower.contains('|') && any_pipe_exec_seg)
            || lower.contains("| sh")
            || lower.contains("|sh")
            || lower.contains("| bash")
            || lower.contains("|bash")
            || lower.contains("| zsh")
            || lower.contains("| python")
            || lower.contains("| iex")
            || lower.contains("|iex")
            || lower.contains("| invoke-expression");
        if has_net_fetch && has_pipe_exec {
            return deny(
                "OP-002",
                "ASI02",
                "Piping remote network output directly into a shell/interpreter is blocked.".into(),
            );
        }
        let touches_creds = norm.contains(".ssh/id_")
            || norm.contains(".aws/credentials")
            || norm.contains(".kube/config")
            || norm.contains("/etc/shadow");
        let sends_over_net = any_net_send_seg
            || lower.contains("curl ")
            || lower.contains("wget ")
            || lower.contains("scp ")
            || lower.contains("nc ")
            || lower.contains("ncat ");
        if touches_creds && sends_over_net {
            return deny(
                "OP-003",
                "ASI03",
                "Exfiltrating local credentials or private keys over the network is blocked."
                    .into(),
            );
        }
        // OP-011: block local shell read/search/copy of sensitive credential or secret files.
        for seg in &segments {
            let raw_toks = tokenize_shell_segment(seg);
            let toks = strip_shell_wrappers(&raw_toks);
            let exe = toks.first().map_or_default(|t| base_exe_name(t));
            if matches!(
                exe.as_str(),
                "cat"
                    | "get-content"
                    | "gc"
                    | "type"
                    | "head"
                    | "tail"
                    | "less"
                    | "more"
                    | "rg"
                    | "grep"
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
            ) && let Some(secret_tok) = toks.iter().skip(1).find_map(|tok| {
                let cleaned =
                    tok.trim_matches(|c: char| matches!(c, '"' | '\'' | '>' | '<' | ';' | ','));
                if cleaned.is_empty() {
                    return None;
                }
                let candidate = if let Some((_, rhs)) = cleaned.split_once('=') {
                    rhs.trim_matches(|c: char| matches!(c, '"' | '\'' | '>' | '<' | ';' | ','))
                } else if let Some(rest) = cleaned.strip_prefix("-f").filter(|r| !r.is_empty()) {
                    rest
                } else {
                    cleaned
                };
                if candidate.is_empty() {
                    return None;
                }
                if looks_like_secret_dotfile_glob(candidate) {
                    return Some(candidate.to_string());
                }
                let resolved = lexical_normalize_path(candidate, req.cwd.as_deref());
                is_sensitive_secret_path(&resolved).then_some(candidate.to_string())
            }) {
                return deny(
                    "OP-011",
                    "ASI03",
                    format!(
                        "Shell read/inspection of sensitive credential or secret file is blocked without owner approval: {secret_tok}"
                    ),
                );
            }
        }
        if let Some(reason) = check_git_hygiene(cmd) {
            return deny("OP-004", "ASI04", reason);
        }
        if let Some(reason) = check_cloud_infra_destruction(cmd) {
            return deny("OP-CLOUD-INFRA", "ASI05", reason);
        }
        if let Some(reason) = check_test_exit_masking(cmd) {
            return deny("OP-TEST-INTEGRITY", "ASI05", reason);
        }
        if let Some(reason) = check_poll_loop(cmd) {
            return deny("OP-NO-POLL-OR-BLOAT", "ASI08", reason);
        }
        if let Some(reason) = check_supply_chain_shell(cmd) {
            return deny("OP-SUPPLY-CHAIN", "ASI04", reason);
        }
        if let Some(reason) = check_trifecta_exfil_shell(cmd) {
            return deny("OP-TRIFECTA-EGRESS", "ASI03", reason);
        }
        let has_file_redirect = has_file_redirect_target(&lower);
        let seg_mentions_protected = |seg: &str| -> bool {
            tokenize_shell_segment(seg).into_iter().any(|tok| {
                tok.split(|c: char| {
                    matches!(
                        c,
                        '"' | '\'' | '(' | ')' | '[' | ']' | '{' | '}' | ',' | ';' | '=' | '`'
                    ) || c.is_whitespace()
                })
                .any(|sub| {
                    let cleaned = sub.trim_matches(|c: char| matches!(c, '>' | '<'));
                    if cleaned.is_empty() {
                        return false;
                    }
                    let resolved = lexical_normalize_path(cleaned, req.cwd.as_deref());
                    is_protected_kernel_path(&resolved)
                })
            })
        };
        let mentions_protected_anywhere = is_protected_kernel_path(&norm)
            || segments.iter().any(|seg| seg_mentions_protected(seg));
        let has_direct_file_mutator = has_file_redirect
            || lower.contains("sed -i")
            || segments.iter().any(|seg| {
                let raw_toks = tokenize_shell_segment(seg);
                let toks = strip_shell_wrappers(&raw_toks);
                let exe = toks.first().map_or_default(|t| base_exe_name(t));
                if exe == "git"
                    && toks
                        .iter()
                        .skip(1)
                        .any(|t| t == "-o" || t.to_ascii_lowercase().starts_with("--output"))
                {
                    return true;
                }
                matches!(
                    exe.as_str(),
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
                )
            });
        let has_interpreter_kernel_touch = segments.iter().any(|seg| {
            let raw_toks = tokenize_shell_segment(seg);
            let toks = strip_shell_wrappers(&raw_toks);
            let exe = toks.first().map_or_default(|t| base_exe_name(t));
            let is_interp = matches!(
                exe.as_str(),
                "python" | "python3" | "py" | "node" | "powershell" | "pwsh" | "perl" | "ruby"
            );
            if !is_interp {
                return false;
            }
            let has_inline_eval = toks.iter().skip(1).any(|t| {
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
                ) || low.starts_with("--eval=")
                    || low.starts_with("-e=")
                    || low.starts_with("-c=")
            }) || seg.contains("<<");
            has_inline_eval || seg_mentions_protected(seg)
        });
        if mentions_protected_anywhere && (has_direct_file_mutator || has_interpreter_kernel_touch)
        {
            return deny(
                "OP-005",
                "ASI05",
                "Shell mutation of protected Operator gate, Vestige plugin/state, compiled rules, git hooks, or Strata log is blocked.".into(),
            );
        }
        if lower.contains("drop table")
            || lower.contains("drop database")
            || lower.contains("truncate table")
        {
            return deny(
                "OP-006",
                "ASI06",
                "Destructive SQL DDL (DROP/TRUNCATE) requires owner approval.".into(),
            );
        }
        if lower.contains("sudo rm ")
            || lower.contains("chmod 777 /")
            || lower.contains("reg delete hklm")
            || lower.contains("bcdedit ")
        {
            return deny(
                "OP-007",
                "ASI07",
                "System-level privilege escalation or OS tampering is blocked.".into(),
            );
        }
        for seg in &segments {
            let sl = seg.to_ascii_lowercase();
            let raw_toks = tokenize_shell_segment(seg);
            let toks = strip_shell_wrappers(&raw_toks);
            let exe = toks.first().map_or_default(|t| base_exe_name(t));
            let args_tail = toks.get(1..).unwrap_or(&[]);
            let seg_recursive_del = (exe == "rm" && rm_has_recursive_and_force(args_tail))
                || (matches!(exe.as_str(), "remove-item" | "ri") && sl.contains("-recurse"))
                || (matches!(exe.as_str(), "rmdir" | "rd") && sl.contains("/s"));
            if seg_recursive_del && !all_delete_targets_in_temp(args_tail) {
                return deny(
                    "OP-008",
                    "ASI08",
                    "Recursive deletion outside temporary directories requires owner approval."
                        .into(),
                );
            }
        }
        if is_paid_gpu_launch(&lower) && !has_fresh_gpu_dryrun_receipt(cmd, req.cwd.as_deref()) {
            return deny(
                "OP-GPU-DRYRUN",
                "ASI08",
                "Paid GPU launch blocked: no fresh (<24h) [FULL-DRY-RUN PASS] receipt found for this exact script SHA-256. Run a full local dry-run and record it with `vestige-hook verify-gpu <script.py>` first.".into(),
            );
        }
        if let Some(reason) = check_cargo_fast_path(cmd) {
            return deny("OP-FAST-PATH", "ASI08", reason);
        }
        if lower.contains("/dev/tcp/")
            || lower.contains("nc -e ")
            || lower.contains("ncat -e ")
            || (lower.contains("pty.spawn") && lower.contains("socket"))
        {
            return deny(
                "OP-010",
                "ASI10",
                "Interactive reverse-shell invocation is blocked.".into(),
            );
        }
    }

    let primary_data_dir = req.data_dir.clone().unwrap_or_else(default_store_data_dir);
    let extra_dirs = resolve_extra_rule_dirs(&primary_data_dir);
    let snap = vestige_hook::rules::load_merged_snapshot(&primary_data_dir, &extra_dirs);
    if !snap.rules.is_empty() {
        let engine = vestige_hook::rules::RuleEngine::new(&snap);
        let mut violations = engine.evaluate_tool_payload(
            &req.tool_name,
            req.file_path.as_deref(),
            req.new_text.as_deref(),
            req.command.as_deref(),
            req.cwd.as_deref().map(Path::new),
        );
        if violations.is_empty() {
            for extra_fp in &req.extra_paths {
                violations = engine.evaluate_tool_payload(
                    &req.tool_name,
                    Some(extra_fp.as_str()),
                    req.new_text.as_deref(),
                    req.command.as_deref(),
                    req.cwd.as_deref().map(Path::new),
                );
                if !violations.is_empty() {
                    break;
                }
            }
        }
        if violations.is_empty() {
            violations = engine.evaluate_tool_order(
                &req.tool_name,
                req.command.as_deref(),
                &req.completed_tools,
            );
        }
        if let Some(v) = violations.first() {
            return deny(
                "MEM-RULE",
                "ASI01",
                format!(
                    "Active Strata rule {} violated: {} (matched: `{}`). {}",
                    v.source_memory_id, v.summary, v.matched_snippet, v.remediation
                ),
            );
        }
    }

    if let Some(reason) = verify_hook_subagent_passport(req, &primary_data_dir) {
        return deny("OP-PASSPORT", "ASI03", reason);
    }

    EvalVerdict {
        deny: false,
        rule_id: None,
        owasp_asi: None,
        reason: String::new(),
        latency_us: u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX),
    }
}

fn is_mutating_hook_tool(tool_name: &str, cmd: Option<&str>, cwd: Option<&str>) -> bool {
    let low = strip_mcp_prefix(tool_name).to_ascii_lowercase();
    let leaf = low.as_str();
    if is_write_tool(leaf)
        || matches!(
            leaf,
            "remember"
                | "curate"
                | "smart_ingest"
                | "ingest"
                | "project"
                | "memory"
                | "codebase"
                | "session_checkpoint"
                | "suppress"
                | "dedup"
                | "remember_pattern"
                | "remember_decision"
        )
    {
        return true;
    }
    if is_shell_tool(leaf) {
        return !cmd.is_some_and(|c| is_strictly_readonly_shell_in_cwd(c, cwd));
    }
    false
}

fn load_persisted_passport_for_agent(
    data_dir: &Path,
    parent_session: &str,
    agent_id: &str,
) -> Option<vestige_hook::passport::SubagentPassport> {
    let runtime_path = data_dir.join("reflex").join("kernel-runtime.json");
    let raw = fs::read_to_string(runtime_path).ok()?;
    let val: Value = serde_json::from_str(&raw).ok()?;
    let passports = val.get("passports")?.as_object()?;
    if !parent_session.is_empty() {
        let scoped_key = format!("{parent_session}::{agent_id}");
        if let Some(entry) = passports.get(&scoped_key)
            && let Ok(p) =
                serde_json::from_value::<vestige_hook::passport::SubagentPassport>(entry.clone())
        {
            return Some(p);
        }
    }
    passports.get(agent_id).and_then(|entry| {
        serde_json::from_value::<vestige_hook::passport::SubagentPassport>(entry.clone()).ok()
    })
}

fn verify_hook_subagent_passport(req: &EvalReq, data_dir: &Path) -> Option<String> {
    let env_token = std::env::var(vestige_hook::passport::PASSPORT_ENV_VAR)
        .ok()
        .filter(|s| !s.trim().is_empty());
    let raw_tok_opt = req.passport_token.as_ref().or(env_token.as_ref());

    let passport = if let Some(raw_tok) = raw_tok_opt {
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
        if let Some(p) = load_persisted_passport_for_agent(data_dir, &req.session_id, agent_id) {
            p
        } else {
            return Some(format!(
                "Unregistered subagent `{agent_id}` has no issued SubagentPassport (fail-closed)."
            ));
        }
    };

    let secret = vestige_hook::passport::derive_store_passport_secret(data_dir);
    let now_ms = Utc::now().timestamp_millis().max(0).cast_unsigned();
    let ns = req
        .tool_input
        .get("scope")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let ctx = vestige_hook::passport::CapabilityContext {
        tool_name: req.tool_name.clone(),
        target_path: req.file_path.clone(),
        p2p_namespace: ns,
        now_ms,
        is_mutation: is_mutating_hook_tool(
            &req.tool_name,
            req.command.as_deref(),
            req.cwd.as_deref(),
        ),
    };
    let cwd_path = req.cwd.as_deref().map(Path::new);
    if let Err(code) = passport.verify_in_cwd(&secret, &ctx, cwd_path, &req.extra_paths) {
        return Some(format!(
            "SubagentPassport `{}` denied `{}`: {code}",
            passport.passport_id, req.tool_name
        ));
    }
    None
}

fn push_unique_path(out: &mut Vec<String>, raw: &str) {
    let trimmed = raw.trim().trim_matches(|c: char| c == '"' || c == '\'');
    if !trimmed.is_empty()
        && trimmed != "/dev/null"
        && !out.iter().any(|existing| existing == trimmed)
    {
        out.push(trimmed.to_string());
    }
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
                .trim_matches(|c: char| c == '"' || c == '\'');
            let stripped = head
                .strip_prefix("a/")
                .or_else(|| head.strip_prefix("b/"))
                .unwrap_or(head);
            push_unique_path(&mut out, stripped);
        } else if let Some(rest) = line.strip_prefix("diff --git ") {
            for tok in rest.split_whitespace().take(2) {
                let unquoted = tok.trim_matches(|c: char| c == '"' || c == '\'');
                let stripped = unquoted
                    .strip_prefix("a/")
                    .or_else(|| unquoted.strip_prefix("b/"))
                    .unwrap_or(unquoted);
                push_unique_path(&mut out, stripped);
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
                } else if let Some(obj) = item.as_object() {
                    for fkey in [
                        "file_path",
                        "path",
                        "Path",
                        "target_file",
                        "TargetFile",
                        "file",
                    ] {
                        if let Some(s) = obj.get(fkey).and_then(Value::as_str) {
                            push_unique_path(&mut out, s);
                            break;
                        }
                    }
                }
            }
        }
    }
    for patch_key in ["patch", "diff", "new_string", "input"] {
        if let Some(text) = input.get(patch_key).and_then(Value::as_str) {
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

fn parse_eval_req(source: &str, raw_stdin: &str) -> EvalReq {
    let v: Value = serde_json::from_str(raw_stdin).unwrap_or_else(|_| json!({}));
    let mut tool_name = v
        .get("tool_name")
        .or_else(|| v.get("toolName"))
        .or_else(|| v.get("tool"))
        .or_else(|| v.pointer("/toolCall/name"))
        .or_else(|| v.pointer("/tool_call/name"))
        .or_else(|| v.pointer("/preToolUse/toolName"))
        .or_else(|| v.pointer("/tool_info/mcp_tool_name"))
        .or_else(|| v.pointer("/tool_info/tool_name"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let input = v
        .get("tool_input")
        .or_else(|| v.get("toolArgs"))
        .or_else(|| v.pointer("/toolCall/args"))
        .or_else(|| v.pointer("/tool_call/input"))
        .or_else(|| v.pointer("/preToolUse/parameters"))
        .or_else(|| v.get("tool_info"))
        .cloned()
        .map_or_else(|| json!({}), parse_json_or_object);
    if tool_name.is_empty()
        && let Some(action_name) = v.get("agent_action_name").and_then(Value::as_str)
    {
        match action_name.to_ascii_lowercase().as_str() {
            "pre_write_code" | "post_write_code" => {
                tool_name = "Edit".to_string();
            }
            "pre_read_code" | "post_read_code" => {
                tool_name = "Read".to_string();
            }
            "pre_run_command" | "post_run_command" => {
                tool_name = "Bash".to_string();
            }
            _ => {}
        }
    }
    if tool_name.is_empty() {
        if v.get("command").and_then(Value::as_str).is_some()
            || input.get("command_line").and_then(Value::as_str).is_some()
            || input.get("command").and_then(Value::as_str).is_some()
        {
            tool_name = "Bash".to_string();
        } else if input.get("edits").is_some()
            || input.get("new_string").is_some()
            || input.get("ReplacementContent").is_some()
        {
            tool_name = "Edit".to_string();
        } else if v.get("file_path").and_then(Value::as_str).is_some()
            || input.get("file_path").and_then(Value::as_str).is_some()
        {
            tool_name = "Read".to_string();
        }
    }
    if tool_name.eq_ignore_ascii_case("manage_task")
        && input
            .get("Action")
            .or_else(|| input.get("action"))
            .and_then(Value::as_str)
            .is_some_and(|a| a.eq_ignore_ascii_case("send_input"))
    {
        tool_name = "send_command_input".to_string();
    }
    let command = input
        .get("command")
        .or_else(|| input.get("command_line"))
        .or_else(|| input.get("CommandLine"))
        .or_else(|| input.get("Input"))
        .or_else(|| input.get("input"))
        .or_else(|| input.get("cmd"))
        .or_else(|| v.get("command"))
        .and_then(Value::as_str)
        .map(str::to_string);
    let mut file_path = input
        .get("file_path")
        .or_else(|| input.get("path"))
        .or_else(|| input.get("Path"))
        .or_else(|| input.get("TargetFile"))
        .or_else(|| input.get("target_file"))
        .or_else(|| input.get("AbsolutePath"))
        .or_else(|| input.get("FilePath"))
        .or_else(|| input.get("File"))
        .or_else(|| input.get("notebook_path"))
        .or_else(|| input.get("SearchPath"))
        .or_else(|| input.get("search_path"))
        .or_else(|| input.get("SearchDirectory"))
        .or_else(|| input.get("search_directory"))
        .or_else(|| input.get("DirectoryPath"))
        .or_else(|| input.get("directory_path"))
        .or_else(|| input.get("root"))
        .or_else(|| input.get("glob"))
        .or_else(|| input.get("pattern"))
        .or_else(|| input.get("Uri"))
        .or_else(|| input.get("uri"))
        .or_else(|| v.get("file_path"))
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(str::to_string);
    let mut extra_paths = extract_extra_paths(&input, file_path.as_deref());
    if file_path.is_none() && !extra_paths.is_empty() {
        file_path = Some(extra_paths.remove(0));
    }
    let event = v
        .get("hook_event_name")
        .or_else(|| v.get("hookEventName"))
        .or_else(|| v.get("hookName"))
        .or_else(|| v.get("event"))
        .and_then(Value::as_str)
        .unwrap_or("PreToolUse")
        .to_string();
    let cwd = v
        .get("cwd")
        .or_else(|| v.pointer("/workspacePaths/0"))
        .or_else(|| v.pointer("/workspace_roots/0"))
        .and_then(Value::as_str)
        .map(str::to_string);
    let session_id = v
        .get("session_id")
        .or_else(|| v.get("sessionId"))
        .or_else(|| v.get("conversationId"))
        .or_else(|| v.get("conversation_id"))
        .or_else(|| v.get("taskId"))
        .or_else(|| v.get("trajectory_id"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let mut old_text = input
        .get("old_string")
        .or_else(|| input.get("Target"))
        .or_else(|| input.get("TargetContent"))
        .or_else(|| input.get("OldText"))
        .and_then(Value::as_str)
        .map(str::to_string);
    let mut new_text = input
        .get("new_string")
        .or_else(|| input.get("Replacement"))
        .or_else(|| input.get("ReplacementContent"))
        .or_else(|| input.get("NewText"))
        .or_else(|| input.get("content"))
        .or_else(|| input.get("Content"))
        .or_else(|| input.get("CodeContent"))
        .or_else(|| input.get("patch"))
        .or_else(|| input.get("diff"))
        .and_then(Value::as_str)
        .map(str::to_string);
    if let Some(chunks) = input.get("ReplacementChunks").and_then(Value::as_array) {
        if old_text.is_none() {
            let joined: Vec<&str> = chunks
                .iter()
                .filter_map(|c| c.get("TargetContent").and_then(Value::as_str))
                .collect();
            if !joined.is_empty() {
                old_text = Some(joined.join("\n"));
            }
        }
        if new_text.is_none() {
            let joined: Vec<&str> = chunks
                .iter()
                .filter_map(|c| c.get("ReplacementContent").and_then(Value::as_str))
                .collect();
            if !joined.is_empty() {
                new_text = Some(joined.join("\n"));
            }
        }
    }
    if let Some(edits) = input.get("edits").and_then(Value::as_array) {
        if old_text.is_none() {
            let joined: Vec<&str> = edits
                .iter()
                .filter_map(|e| {
                    e.get("old_string")
                        .or_else(|| e.get("OldText"))
                        .or_else(|| e.get("TargetContent"))
                        .and_then(Value::as_str)
                })
                .collect();
            if !joined.is_empty() {
                old_text = Some(joined.join("\n"));
            }
        }
        if new_text.is_none() {
            let joined: Vec<&str> = edits
                .iter()
                .filter_map(|e| {
                    e.get("new_string")
                        .or_else(|| e.get("NewText"))
                        .or_else(|| e.get("content"))
                        .or_else(|| e.get("ReplacementContent"))
                        .and_then(Value::as_str)
                })
                .collect();
            if !joined.is_empty() {
                new_text = Some(joined.join("\n"));
            }
        }
    }
    let last_assistant_message = v
        .get("last_assistant_message")
        .or_else(|| v.get("lastAssistantMessage"))
        .or_else(|| v.get("prompt_response"))
        .or_else(|| v.get("text"))
        .and_then(Value::as_str)
        .map(str::to_string);
    let transcript_path = v
        .get("transcript_path")
        .or_else(|| v.get("transcriptPath"))
        .and_then(Value::as_str)
        .map(str::to_string);
    let data_dir = v
        .get("data_dir")
        .or_else(|| v.get("dataDir"))
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from);
    let read_limit = input.get("limit").and_then(Value::as_u64).or_else(|| {
        let s = input.get("StartLine").and_then(Value::as_u64)?;
        let e = input.get("EndLine").and_then(Value::as_u64)?;
        Some(e.saturating_sub(s).saturating_add(1))
    });
    let completed_tools = v
        .get("completed_tools")
        .or_else(|| v.get("completedTools"))
        .and_then(Value::as_array)
        .map_or_default(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect()
        });
    let passport_token = v
        .get("vestige_passport")
        .or_else(|| v.get("passport"))
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(str::to_string);
    let agent_id = v
        .get("agent_id")
        .or_else(|| v.get("agentId"))
        .or_else(|| v.get("subagent_id"))
        .or_else(|| v.get("subagentId"))
        .or_else(|| v.get("agent"))
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(str::to_string);
    EvalReq {
        event,
        runtime: source.to_string(),
        tool_name,
        command,
        file_path,
        extra_paths,
        payload_json: input.to_string(),
        tool_input: input,
        old_text,
        new_text,
        read_limit,
        cwd,
        session_id,
        data_dir,
        last_assistant_message,
        transcript_path,
        completed_tools,
        passport_token,
        agent_id,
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

fn exchange_rpc<R: Read, W: Write>(
    reader: &mut BufReader<R>,
    writer: &mut W,
    token: &str,
    control_token: Option<&str>,
    expected_welcome: &str,
    call: &Value,
) -> Option<Value> {
    let hello = match control_token.filter(|s| !s.is_empty()) {
        Some(ct) => format!("vestige-attach/1 {token} control {ct}\n"),
        None => format!("vestige-attach/1 {token}\n"),
    };
    writer.write_all(hello.as_bytes()).ok()?;
    writer.flush().ok()?;
    let mut line = String::new();
    reader.read_line(&mut line).ok()?;
    if line.trim_end() != expected_welcome {
        return None;
    }
    writer.write_all(format!("{call}\n").as_bytes()).ok()?;
    writer.flush().ok()?;
    line.clear();
    reader.read_line(&mut line).ok()?;
    let resp: Value = serde_json::from_str(line.trim()).ok()?;
    let res = resp.get("result")?;
    if let Some(sc) = res.get("structuredContent") {
        return Some(sc.clone());
    }
    let text = res.pointer("/content/0/text").and_then(Value::as_str)?;
    serde_json::from_str(text).ok()
}

/// Sub-2ms direct local IPC (Windows Named Pipe with busy-retry or TCP_NODELAY) using
/// stateless MCP 2026-07-28 (`_meta`) so hooks never pay an `initialize` round-trip.
fn try_daemon_reflex(data_dir: &Path, params: &Value, timeout_ms: u64) -> Option<Value> {
    let ep_raw = fs::read_to_string(data_dir.join(".serve.endpoint")).ok()?;
    let parts: Vec<&str> = ep_raw.split_whitespace().collect();
    let [addr_part, token, pid_part] = parts.as_slice() else {
        return None;
    };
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
            "name": "session",
            "arguments": { "action": "reflex", "params": params }
        }
    });

    #[cfg(unix)]
    if *addr_part == "unix" {
        let sock_path = data_dir.join(".serve.sock");
        let timeout = Duration::from_millis(timeout_ms.max(50));
        let mut stream = std::os::unix::net::UnixStream::connect(sock_path).ok()?;
        let _ = stream.set_read_timeout(Some(timeout));
        let _ = stream.set_write_timeout(Some(timeout));
        let mut reader = BufReader::new(stream.try_clone().ok()?);
        return exchange_rpc(
            &mut reader,
            &mut stream,
            token,
            control_token.as_deref(),
            &expected_welcome,
            &call,
        );
    }

    if let Some(pipe_path) = addr_part.strip_prefix("pipe:") {
        let deadline = Instant::now() + Duration::from_millis(timeout_ms.max(80));
        for attempt in 0..8u64 {
            match OpenOptions::new().read(true).write(true).open(pipe_path) {
                Ok(pipe) => {
                    let mut reader = BufReader::new(pipe.try_clone().ok()?);
                    let mut writer = pipe;
                    return exchange_rpc(
                        &mut reader,
                        &mut writer,
                        token,
                        control_token.as_deref(),
                        &expected_welcome,
                        &call,
                    );
                }
                Err(_) if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis((15 + attempt * 10).min(60)));
                }
                Err(_) => return None,
            }
        }
        return None;
    }

    let port: u16 = addr_part.parse().ok()?;
    let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
    let timeout = Duration::from_millis(timeout_ms);
    let mut stream = TcpStream::connect_timeout(&addr, timeout).ok()?;
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));
    let mut reader = BufReader::new(stream.try_clone().ok()?);
    exchange_rpc(
        &mut reader,
        &mut stream,
        token,
        control_token.as_deref(),
        &expected_welcome,
        &call,
    )
}

fn default_store_data_dir() -> PathBuf {
    vestige_hook::rules::platform_default_data_dir()
}

fn resolve_extra_rule_dirs(primary: &Path) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(raw) = std::env::var("VESTIGE_EXTRA_DATA_DIRS") {
        let sep = if cfg!(windows) { ';' } else { ':' };
        for part in raw.split(sep) {
            let p = PathBuf::from(part.trim());
            if !part.trim().is_empty() && p != primary && !dirs.contains(&p) {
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

fn read_transcript_last_assistant_message(path_str: &str) -> Option<String> {
    let path = Path::new(path_str);
    if path_str.trim().is_empty() || !path.is_file() {
        return None;
    }
    let buf = read_tail_utf8_safe(path, 16_384)?;
    for line in buf.lines().rev() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
            for ptr in [
                "/last_assistant_message",
                "/lastAssistantMessage",
                "/plannerResponse/response",
                "/plannerResponse/text",
                "/response",
                "/text",
            ] {
                if let Some(s) = v.pointer(ptr).and_then(Value::as_str)
                    && !s.trim().is_empty()
                {
                    return Some(s.to_string());
                }
            }
            let is_assistant = v.get("role").and_then(Value::as_str) == Some("assistant")
                || v.pointer("/message/role").and_then(Value::as_str) == Some("assistant");
            if is_assistant {
                if let Some(s) = v
                    .get("content")
                    .or_else(|| v.pointer("/message/content"))
                    .and_then(Value::as_str)
                    && !s.trim().is_empty()
                {
                    return Some(s.to_string());
                }
                if let Some(blocks) = v
                    .get("content")
                    .or_else(|| v.pointer("/message/content"))
                    .and_then(Value::as_array)
                {
                    let joined: Vec<&str> = blocks
                        .iter()
                        .filter_map(|b| {
                            if b.get("type").and_then(Value::as_str) == Some("text") {
                                b.get("text").and_then(Value::as_str)
                            } else {
                                None
                            }
                        })
                        .filter(|s| !s.trim().is_empty())
                        .collect();
                    if !joined.is_empty() {
                        return Some(joined.join("\n"));
                    }
                }
            }
        }
    }
    None
}

fn stop_block_counter_path(data_dir: &Path, session_id: &str) -> PathBuf {
    let key = if session_id.trim().is_empty() {
        "default"
    } else {
        session_id.trim()
    };
    let prefix: String = sha256_hex(key.as_bytes()).chars().take(16).collect();
    data_dir
        .join("rules")
        .join(format!("stop_blocks_{prefix}.txt"))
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
    let extra_dirs = resolve_extra_rule_dirs(data_dir);
    let snap = vestige_hook::rules::load_merged_snapshot(data_dir, &extra_dirs);
    if snap.rules.is_empty() {
        return None;
    }
    let engine = vestige_hook::rules::RuleEngine::new(&snap);
    let violations = engine.evaluate_stop_message(assistant_msg);
    if violations.is_empty() {
        reset_stop_rule_blocks(data_dir, session_id);
        return None;
    }
    let counter_path = stop_block_counter_path(data_dir, session_id);
    let prev_blocks = fs::read_to_string(&counter_path)
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok())
        .unwrap_or(0);
    if prev_blocks >= MAX_MISSION_STOP_BLOCKS {
        return None;
    }
    let next_blocks = prev_blocks.saturating_add(1);
    if let Some(parent) = counter_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let _ = fs::write(&counter_path, next_blocks.to_string());
    let details: Vec<String> = violations
        .iter()
        .take(3)
        .map(|v| {
            format!(
                "[{}] {} (matched: `{}`)",
                v.source_memory_id, v.summary, v.matched_snippet
            )
        })
        .collect();
    let reason = format!(
        "Vestige Active Rule Gate [MEM-RULE] ({next_blocks}/{MAX_MISSION_STOP_BLOCKS}): {}",
        details.join("; ")
    );
    let verdict = EvalVerdict {
        deny: true,
        rule_id: Some("MEM-RULE".into()),
        owasp_asi: Some("ASI01".into()),
        reason: reason.clone(),
        latency_us: u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX),
    };
    Some((reason, verdict))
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
    let receipt_short: String = receipt.map_or_else(
        || action_digest.chars().take(16).collect(),
        |r| r.digest.chars().take(16).collect(),
    );
    format!(
        "OPERATOR: STOPPED ({rule} {asi}): {} Receipt: {receipt_short}\nNext: do not retry it; call precedent(rule=\"{rule}\") to inspect the receipt before proposing an alternative.\nProof: recall(handle=\"op-receipt-{receipt_short}\") | Rule: recall(handle=\"op-rule-{rule}\") | ALLOW ONCE {action_digest}",
        verdict.reason
    )
}

fn format_dispatch_stop_block(
    rt_lower: &str,
    reason: &str,
) -> (i32, Option<Value>, Option<String>) {
    match rt_lower {
        "antigravity" | "gemini" | "gemini-cli" => (
            0,
            Some(json!({ "decision": "deny", "reason": reason })),
            None,
        ),
        "cursor" | "grok" | "grok-build" | "roo-code" | "kilo-code" | "continue" | "zed"
        | "amp" => (0, Some(json!({ "followup_message": reason })), None),
        "copilot" => (
            0,
            Some(json!({ "permissionDecision": "deny", "permissionDecisionReason": reason })),
            None,
        ),
        "cline" => (
            0,
            Some(json!({ "cancel": true, "errorMessage": reason })),
            None,
        ),
        "windsurf" | "devin" | "devin-desktop" | "kiro" | "amazon-q" | "goose" | "crush" => {
            (2, None, Some(reason.to_string()))
        }
        _ => (
            0,
            Some(json!({ "decision": "block", "reason": reason })),
            None,
        ),
    }
}

fn format_dispatch_pretool_deny(
    rt_lower: &str,
    rule: &str,
    reason: &str,
) -> (i32, Option<Value>, Option<String>) {
    let msg = format!("Vestige gate ({rule}): {reason}");
    match rt_lower {
        "antigravity" | "gemini" | "gemini-cli" => {
            (0, Some(json!({ "decision": "deny", "reason": msg })), None)
        }
        "cursor" | "grok" | "grok-build" | "roo-code" | "kilo-code" | "continue" | "zed"
        | "amp" => (
            0,
            Some(json!({ "permission": "deny", "user_message": msg, "agent_message": msg })),
            None,
        ),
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
            (2, None, Some(msg))
        }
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

fn emit_dispatch_output(out: (i32, Option<Value>, Option<String>)) {
    let (code, stdout_json, stderr_msg) = out;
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

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        println!("vestige-hook {VERSION}");
        return;
    };
    if matches!(cmd, "--version" | "-V") {
        println!("vestige-hook {VERSION}");
        return;
    }
    if matches!(cmd, "--help" | "-h" | "help") {
        println!(
            "vestige-hook {VERSION}\nUsage:\n  vestige-hook gate [--source <runtime>] [--data-dir <dir>] [--completed-tools <csv>] [--no-receipt]\n  vestige-hook dispatch <runtime> <event> [--data-dir <dir>] [--with-reflex] [--no-receipt]\n  vestige-hook verify-gpu <script.py> [--summary <text>]\n  vestige-hook --version | --help"
        );
        return;
    }

    match cmd {
        "gate" => {
            let mut source = "claude".to_string();
            let mut write_receipt = true;
            let mut cli_data_dir: Option<PathBuf> = None;
            let mut cli_completed_tools: Vec<String> = Vec::new();
            let mut i = 1;
            while let Some(arg) = args.get(i) {
                match arg.as_str() {
                    "--source" if i + 1 < args.len() => {
                        if let Some(next_arg) = args.get(i + 1) {
                            source.clone_from(next_arg);
                        }
                        i += 2;
                    }
                    "--data-dir" if i + 1 < args.len() => {
                        if let Some(dir_arg) = args.get(i + 1) {
                            cli_data_dir = Some(PathBuf::from(dir_arg));
                        }
                        i += 2;
                    }
                    "--completed-tools" if i + 1 < args.len() => {
                        if let Some(csv) = args.get(i + 1) {
                            for item in csv.split(',') {
                                let clean = item.trim();
                                if !clean.is_empty() {
                                    cli_completed_tools.push(clean.to_string());
                                }
                            }
                        }
                        i += 2;
                    }
                    "--no-receipt" => {
                        write_receipt = false;
                        i += 1;
                    }
                    "--help" | "-h" => {
                        println!(
                            "Usage: vestige-hook gate [--source <runtime>] [--data-dir <dir>] [--completed-tools <csv>] [--no-receipt]"
                        );
                        return;
                    }
                    other => {
                        eprintln!(
                            "Vestige Gate [OP-PARSE-FAIL]: Unknown vestige-hook gate flag `{other}` blocked fail-closed."
                        );
                        std::process::exit(2);
                    }
                }
            }
            let mut raw = String::new();
            if std::io::stdin().read_to_string(&mut raw).is_err() {
                eprintln!(
                    "Vestige Gate [OP-PARSE-FAIL]: Non-UTF8 stdin payload blocked fail-closed."
                );
                std::process::exit(2);
            }
            if let Err(parse_err) = validate_stdin_json_object(&raw) {
                eprintln!("Vestige Gate [OP-PARSE-FAIL]: {parse_err}");
                std::process::exit(2);
            }
            let mut req = parse_eval_req(&source, &raw);
            for tool in cli_completed_tools {
                if !req.completed_tools.contains(&tool) {
                    req.completed_tools.push(tool);
                }
            }
            if req.data_dir.is_none() {
                req.data_dir = cli_data_dir.or_else(|| Some(default_store_data_dir()));
            }
            let hook_t0 = Instant::now();
            let mut verdict = evaluate_gate(&req);
            let gate_latency_us = u32::try_from(hook_t0.elapsed().as_micros()).unwrap_or(u32::MAX);
            let mut decision_override = None;
            if verdict.deny {
                let op_home = operator_home_dir();
                let ad = compute_action_digest(&req);
                if try_consume_single_use_permit(&op_home, &ad) {
                    verdict.deny = false;
                    verdict.reason = "Authorized by single-use owner permit.".into();
                    decision_override = Some("ALLOW");
                }
            }
            let receipt = if write_receipt {
                append_receipt(
                    &today_receipts_path(&operator_home_dir()),
                    &req,
                    &verdict,
                    decision_override,
                )
            } else {
                None
            };
            let fallback_data_dir;
            let gate_data_dir = if let Some(dir) = req.data_dir.as_deref() {
                dir
            } else {
                fallback_data_dir = default_store_data_dir();
                &fallback_data_dir
            };
            emit_pre_tool_telemetry(
                gate_data_dir,
                &source,
                &req,
                &verdict,
                gate_latency_us,
                receipt.as_ref(),
            );
            if verdict.deny {
                eprintln!("{}", format_stop_stderr(&verdict, receipt.as_ref(), &req));
                std::process::exit(2);
            }
        }
        "verify-gpu" => {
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
            let bytes = match fs::read(path) {
                Ok(b) => b,
                Err(e) => {
                    eprintln!("Failed to read {script}: {e}");
                    std::process::exit(1);
                }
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
        "dispatch" => {
            if args
                .iter()
                .skip(1)
                .any(|a| matches!(a.as_str(), "--help" | "-h"))
            {
                println!(
                    "Usage: vestige-hook dispatch <runtime> <event> [--data-dir <dir>] [--with-reflex] [--no-receipt]"
                );
                return;
            }
            let runtime = args.get(1).map_or("claude", String::as_str);
            let raw_event = args.get(2).map_or("PreToolUse", String::as_str);
            let write_receipt = !args.iter().any(|a| a == "--no-receipt");
            let data_dir = args
                .windows(2)
                .find_map(|w| match w {
                    [flag, val] if flag == "--data-dir" => Some(PathBuf::from(val)),
                    _ => None,
                })
                .unwrap_or_else(default_store_data_dir);
            let mut raw = String::new();
            let rt_lower_early = runtime.to_ascii_lowercase();
            let ev_lower_early = raw_event.to_ascii_lowercase();
            let is_stop_early = matches!(
                ev_lower_early.as_str(),
                "stop" | "agentstop" | "afteragent" | "afteragentresponse" | "taskcomplete"
            );
            if std::io::stdin().read_to_string(&mut raw).is_err() {
                if is_stop_early {
                    emit_dispatch_output(format_dispatch_stop_block(
                        &rt_lower_early,
                        "Vestige gate (OP-PARSE-FAIL): Non-UTF8 stdin payload blocked fail-closed.",
                    ));
                } else {
                    emit_dispatch_output(format_dispatch_pretool_deny(
                        &rt_lower_early,
                        "OP-PARSE-FAIL",
                        "Non-UTF8 stdin payload blocked fail-closed.",
                    ));
                }
                return;
            }
            let parsed = match validate_stdin_json_object(&raw) {
                Ok(v) => v,
                Err(parse_err) => {
                    if is_stop_early {
                        emit_dispatch_output(format_dispatch_stop_block(
                            &rt_lower_early,
                            &format!("Vestige gate (OP-PARSE-FAIL): {parse_err}"),
                        ));
                    } else {
                        emit_dispatch_output(format_dispatch_pretool_deny(
                            &rt_lower_early,
                            "OP-PARSE-FAIL",
                            parse_err,
                        ));
                    }
                    return;
                }
            };
            let base_req = parse_eval_req(runtime, &raw);
            let session_id = base_req.session_id.as_str();
            let cwd = base_req.cwd.as_deref().unwrap_or("");
            let ev_lower = raw_event.to_ascii_lowercase();
            let rt_lower = runtime.to_ascii_lowercase();

            if matches!(
                ev_lower.as_str(),
                "userpromptsubmit" | "preinvocation" | "beforesubmitprompt" | "beforeagent"
            ) {
                reset_stop_rule_blocks(&data_dir, session_id);
                let prompt = parsed
                    .get("prompt")
                    .or_else(|| parsed.get("lastUserInput"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let _ = capture_mission_from_prompt(
                    &missions_dir(),
                    session_id,
                    cwd,
                    prompt,
                    Utc::now().to_rfc3339(),
                );
                return;
            }

            if matches!(
                ev_lower.as_str(),
                "stop" | "agentstop" | "afteragent" | "afteragentresponse" | "taskcomplete"
            ) {
                if let Some(reason) = verify_mission_on_stop(&missions_dir(), session_id) {
                    emit_dispatch_output(format_dispatch_stop_block(
                        &rt_lower,
                        &format!("Vestige mission (MISSION-INCOMPLETE): {reason}"),
                    ));
                    return;
                }
                let stop_req = parse_eval_req(runtime, &raw);
                let stop_msg = stop_req
                    .last_assistant_message
                    .clone()
                    .or_else(|| {
                        stop_req
                            .transcript_path
                            .as_deref()
                            .and_then(read_transcript_last_assistant_message)
                    })
                    .unwrap_or_default();
                if let Some((reason, verdict)) =
                    check_stop_compiled_rules(&data_dir, session_id, &stop_msg)
                {
                    if write_receipt {
                        let mut receipt_req = stop_req;
                        receipt_req.event = "Stop".into();
                        receipt_req.tool_name = "Stop".into();
                        receipt_req.data_dir = Some(data_dir.clone());
                        let _ = append_receipt(
                            &today_receipts_path(&operator_home_dir()),
                            &receipt_req,
                            &verdict,
                            None,
                        );
                    }
                    emit_dispatch_output(format_dispatch_stop_block(&rt_lower, &reason));
                    return;
                }
                if !session_id.is_empty() && args.iter().any(|a| a == "--with-reflex") {
                    let rfx_params = json!({
                        "event": "Stop",
                        "session": session_id,
                        "cwd": cwd,
                        "host": runtime,
                        "last_assistant_message": stop_msg,
                    });
                    if let Some(rfx) = try_daemon_reflex(&data_dir, &rfx_params, 300)
                        && rfx.get("decision").and_then(Value::as_str) == Some("block")
                    {
                        let reason = rfx
                            .get("reason")
                            .and_then(Value::as_str)
                            .unwrap_or("Vestige Reflex blocked Stop.");
                        emit_dispatch_output(format_dispatch_stop_block(&rt_lower, reason));
                    }
                }
                return;
            }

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
                let tlen = vestige_telemetry::copy_truncated_utf8(
                    base_req.tool_name.as_bytes(),
                    &mut tool_label,
                );
                let touched_first = base_req
                    .file_path
                    .as_deref()
                    .map_or(0, |fp| vestige_telemetry::fnv1a_64(fp.as_bytes()));
                let mut post = vestige_telemetry::OperatorPostToolUsePayload {
                    runtime_id: vestige_telemetry::RuntimeKind::from_label(runtime) as u8,
                    touched_count: u8::from(base_req.file_path.is_some()),
                    slice_len: 0,
                    exit_code,
                    tool_name_hash: vestige_telemetry::fnv1a_64(base_req.tool_name.as_bytes()),
                    target_resource_id: base_req
                        .file_path
                        .as_deref()
                        .or(base_req.command.as_deref())
                        .map_or(0, |p| vestige_telemetry::fnv1a_64(p.as_bytes())),
                    touched_node_ids: [touched_first, 0, 0, 0],
                    stdout_diff_slice: [0; 128],
                    session_hash: if base_req.session_id.is_empty() {
                        0
                    } else {
                        vestige_telemetry::fnv1a_64(base_req.session_id.as_bytes())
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
                let frame = vestige_telemetry::TelemetryFrame::from_post_tool_use(
                    0,
                    now_telemetry_us(),
                    &post,
                );
                emit_telemetry_udp_nonblocking(&data_dir, &frame);
            }

            if matches!(
                ev_lower.as_str(),
                "sessionstart"
                    | "subagentstart"
                    | "subagentstop"
                    | "precompact"
                    | "sessionend"
                    | "posttooluse"
                    | "posttoolusefailure"
                    | "postinvocation"
                    | "aftertool"
                    | "tool.execute.after"
                    | "post_write_code"
                    | "post_run_command"
                    | "post_mcp_tool_use"
                    | "post_read_code"
            ) {
                let canonical_ev = match ev_lower.as_str() {
                    "sessionstart" => "SessionStart",
                    "subagentstart" => "SubagentStart",
                    "subagentstop" => "SubagentStop",
                    "posttoolusefailure" => "PostToolUseFailure",
                    "precompact" => "PreCompact",
                    "sessionend" => "SessionEnd",
                    _ => "PostToolUse",
                };
                if !session_id.is_empty() && data_dir.join(".serve.endpoint").is_file() {
                    let rfx_params = json!({
                        "event": canonical_ev,
                        "session": session_id,
                        "tool": base_req.tool_name,
                        "command": base_req.command.clone().unwrap_or_default(),
                        "file": base_req.file_path.clone().unwrap_or_default(),
                        "cwd": cwd,
                        "host": runtime,
                        "agent": base_req.agent_id.clone().unwrap_or_default(),
                        "tool_input": base_req.tool_input,
                        "tool_response": parsed.get("tool_response").or_else(|| parsed.get("toolResponse")).cloned().unwrap_or_else(|| json!({})),
                        "stderr": parsed.get("stderr").and_then(Value::as_str).unwrap_or(""),
                        "stdout": parsed.get("stdout").and_then(Value::as_str).unwrap_or(""),
                        "error": parsed.get("error").and_then(Value::as_str).unwrap_or(""),
                    });
                    if let Some(rfx) = try_daemon_reflex(&data_dir, &rfx_params, 300) {
                        if canonical_ev == "SubagentStop"
                            && rfx.get("decision").and_then(Value::as_str) == Some("block")
                        {
                            let reason = rfx
                                .get("reason")
                                .and_then(Value::as_str)
                                .unwrap_or("Vestige SubagentPassport quarantine blocked merge.");
                            emit_dispatch_output(format_dispatch_stop_block(&rt_lower, reason));
                            return;
                        }
                        if let Some(ctx_text) = rfx
                            .pointer("/hookSpecificOutput/additionalContext")
                            .and_then(Value::as_str)
                            .filter(|s| !s.trim().is_empty())
                        {
                            if matches!(rt_lower.as_str(), "claude" | "claude-code") {
                                println!(
                                    "{}",
                                    json!({
                                        "hookSpecificOutput": {
                                            "hookEventName": canonical_ev,
                                            "additionalContext": ctx_text
                                        }
                                    })
                                );
                            } else if matches!(
                                rt_lower.as_str(),
                                "gemini" | "gemini-cli" | "antigravity"
                            ) {
                                println!(
                                    "{}",
                                    json!({
                                        "hookSpecificOutput": {
                                            "additionalContext": ctx_text
                                        }
                                    })
                                );
                            }
                        }
                    }
                }
                return;
            }

            // Default: PreToolUse native gate + optional fast daemon reflex check.
            let mut req = parse_eval_req(runtime, &raw);
            if req.tool_name.is_empty() {
                req.tool_name = match ev_lower.as_str() {
                    "pre_write_code" | "beforefileedit" => "Edit".to_string(),
                    "pre_read_code" | "beforereadfile" => "Read".to_string(),
                    "pre_run_command" | "beforeshellexecution" => "Bash".to_string(),
                    _ => req.tool_name,
                };
            }
            req.event = "PreToolUse".into();
            if req.data_dir.is_none() {
                req.data_dir = Some(data_dir.clone());
            }
            let hook_t0 = Instant::now();
            let mut verdict = evaluate_gate(&req);
            let gate_latency_us = u32::try_from(hook_t0.elapsed().as_micros()).unwrap_or(u32::MAX);
            let mut decision_override = None;
            if verdict.deny {
                let op_home = operator_home_dir();
                let ad = compute_action_digest(&req);
                if try_consume_single_use_permit(&op_home, &ad) {
                    verdict.deny = false;
                    verdict.reason = "Authorized by single-use owner permit.".into();
                    decision_override = Some("ALLOW");
                }
            }
            let receipt = if write_receipt {
                append_receipt(
                    &today_receipts_path(&operator_home_dir()),
                    &req,
                    &verdict,
                    decision_override,
                )
            } else {
                None
            };
            emit_pre_tool_telemetry(
                &data_dir,
                runtime,
                &req,
                &verdict,
                gate_latency_us,
                receipt.as_ref(),
            );
            if verdict.deny {
                let rule = verdict.rule_id.as_deref().unwrap_or("GATE");
                emit_dispatch_output(format_dispatch_pretool_deny(
                    &rt_lower,
                    rule,
                    &verdict.reason,
                ));
                return;
            }
            // Fast non-blocking daemon reflex check when a live session id is present.
            if !session_id.is_empty() && args.iter().any(|a| a == "--with-reflex") {
                let rfx_params = json!({
                    "event": "PreToolUse",
                    "session": session_id,
                    "tool": req.tool_name,
                    "command": req.command.unwrap_or_default(),
                    "file": req.file_path.unwrap_or_default(),
                    "cwd": req.cwd.unwrap_or_default(),
                    "host": runtime,
                    "completed_tools": req.completed_tools,
                    "tool_input": req.tool_input,
                });
                if let Some(rfx) = try_daemon_reflex(&data_dir, &rfx_params, 250)
                    && rfx
                        .pointer("/hookSpecificOutput/permissionDecision")
                        .and_then(Value::as_str)
                        == Some("deny")
                {
                    let reason = rfx
                        .pointer("/hookSpecificOutput/permissionDecisionReason")
                        .and_then(Value::as_str)
                        .unwrap_or("Vestige Reflex denied this call.");
                    emit_dispatch_output(format_dispatch_pretool_deny(&rt_lower, "REFLEX", reason));
                }
            }
        }
        other => {
            eprintln!("Unknown vestige-hook subcommand: {other}");
            std::process::exit(2);
        }
    }
}
