//! `vestige-hook`: Ultra-thin (<2.5 MB, <10 ms) native Rust hook binary for Vestige.

#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "native hook binary emits protocol JSON on stdout and block diagnostics on stderr"
)]

use std::collections::HashSet;
use std::fmt::Write as _;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime};

use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use vestige_hook::fast_ipc::{FastIpcFrame, FastIpcRing};
use vestige_hook::rules::mission::{
    MAX_MISSION_STOP_BLOCKS, capture_mission_from_prompt, verify_mission_on_stop,
};

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

const VERSION: &str = env!("CARGO_PKG_VERSION");
const TAIL_READ_BYTES: u64 = 8_192;
const GENESIS_PREV: &str = "0000000000000000000000000000000000000000000000000000000000000000";
const GPU_DRYRUN_TTL_SECS: i64 = 24 * 60 * 60;
const SLOW_BUILD_PERMIT_TTL_SECS: u64 = 7200;
const RECEIPT_LOCK_ATTEMPTS: u32 = 400;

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
}

#[derive(Debug, Clone)]
struct EvalVerdict {
    deny: bool,
    rule_id: Option<String>,
    owasp_asi: Option<String>,
    reason: String,
    latency_us: u64,
}

#[derive(Debug)]
struct ParsedSeg {
    raw: String,
    exe: String,
    args: Vec<String>,
}

fn env_non_empty(key: &str) -> Option<String> {
    std::env::var(key).ok().filter(|s| !s.trim().is_empty())
}

fn home_dir() -> PathBuf {
    env_non_empty("HOME")
        .or_else(|| env_non_empty("USERPROFILE"))
        .map_or_else(|| PathBuf::from("."), PathBuf::from)
}

fn env_dir_or(key: &str, rel: &str) -> PathBuf {
    env_non_empty(key).map_or_else(|| home_dir().join(rel), PathBuf::from)
}

fn operator_home_dir() -> PathBuf {
    env_dir_or("OPERATOR_HOME", ".operator")
}

fn missions_dir() -> PathBuf {
    env_dir_or("VESTIGE_MISSIONS_DIR", ".vestige/missions")
}

fn gpu_dryruns_dir() -> PathBuf {
    env_dir_or("VESTIGE_GPU_DRYRUNS_DIR", ".vestige/gpu_dryruns")
}

fn has_fresh_slow_build_permit() -> bool {
    let default_permit = home_dir().join(".vestige/permits/slow-build.permit");
    let primary = env_non_empty("VESTIGE_DATA_DIR").map_or_else(
        || default_permit.clone(),
        |d| PathBuf::from(d).join("permits/slow-build.permit"),
    );
    [primary, default_permit].into_iter().any(|p| {
        fs::metadata(&p).is_ok_and(|m| {
            m.is_file()
                && m.modified().is_ok_and(|t| {
                    SystemTime::now()
                        .duration_since(t)
                        .map_or(true, |age| age.as_secs() <= SLOW_BUILD_PERMIT_TTL_SECS)
                })
        })
    })
}

fn scan_balanced_group(
    chars: &[char],
    start: usize,
    open_ch: char,
    close_ch: char,
    require_closed: bool,
) -> Option<(String, usize)> {
    let (mut j, mut depth, mut sq, mut dq, mut inner) =
        (start, 1usize, false, false, String::new());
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
            if ch == open_ch {
                depth += 1;
            } else if ch == close_ch {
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

fn extract_embedded_shell_fragments(seg: &str) -> Vec<String> {
    let chars: Vec<char> = seg.chars().collect();
    let (mut frags, mut in_single, mut in_double, mut i) = (Vec::new(), false, false, 0usize);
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
        if c == '`' && !in_single {
            let (mut j, mut inner) = (i + 1, String::new());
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
        let is_dollar_sub = !in_single && c == '$' && chars.get(i + 1) == Some(&'(');
        let is_proc_sub =
            !in_single && !in_double && matches!(c, '<' | '>') && chars.get(i + 1) == Some(&'(');
        let is_bare_sub = !in_single && !in_double && c == '(';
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
        if !in_single
            && !in_double
            && c == '{'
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

fn strip_shell_wrappers(toks: &[String]) -> &[String] {
    let mut idx = 0;
    while let Some(tok) = toks.get(idx) {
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
            while let Some(arg) = toks.get(idx) {
                if arg == "--" {
                    idx += 1;
                    break;
                }
                if !arg.starts_with('-') {
                    break;
                }
                let takes_val = matches!(
                    (exe.as_str(), arg.as_str()),
                    ("nice", "-n")
                        | ("sudo", "-u" | "-g" | "-C")
                        | ("env", "-u" | "-C")
                        | ("stdbuf", "-i" | "-o" | "-e")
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
        let low = tok.to_ascii_lowercase();
        if low == "--recursive" {
            has_r = true;
        } else if low == "--force" {
            has_f = true;
        } else if let Some(short) = low
            .strip_prefix('-')
            .filter(|s| !s.starts_with('-') && !s.is_empty())
        {
            has_r |= short.contains('r');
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

fn split_shell_segments(cmd: &str) -> Vec<String> {
    split_shell_segments_depth(cmd, 0)
}

fn split_shell_segments_depth(cmd: &str, depth: u8) -> Vec<String> {
    const MAX_EXPANDED_SEGMENTS: usize = 256;
    let (mut out, mut cur) = (Vec::new(), String::new());
    let (mut in_single, mut in_double) = (false, false);
    let (mut paren_depth, mut brace_depth) = (0usize, 0usize);
    let chars: Vec<char> = cmd.chars().collect();
    let mut i = 0;
    let flush_cur = |out: &mut Vec<String>, cur: &mut String| {
        let t = cur.trim();
        if !t.is_empty() {
            out.push(t.to_string());
        }
        cur.clear();
    };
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
        } else if c == '"' && !in_single {
            in_double = !in_double;
        } else if !in_single && !in_double {
            match c {
                '(' => paren_depth += 1,
                ')' if paren_depth > 0 => paren_depth -= 1,
                '{' => brace_depth += 1,
                '}' if brace_depth > 0 => brace_depth -= 1,
                _ if paren_depth == 0 && brace_depth == 0 => {
                    let double_op = (c == '&' && chars.get(i + 1) == Some(&'&'))
                        || (c == '|' && chars.get(i + 1) == Some(&'|'));
                    if double_op || matches!(c, '\n' | '\r' | ';' | '|' | '&') {
                        flush_cur(&mut out, &mut cur);
                        i += if double_op { 2 } else { 1 };
                        continue;
                    }
                }
                _ => {}
            }
        }
        cur.push(c);
        i += 1;
    }
    flush_cur(&mut out, &mut cur);

    if depth == 0 && (in_single || in_double || cmd.contains("\\\"") || cmd.contains("\\'")) {
        let (mut alt_cur, mut alt_sq, mut alt_dq) = (String::new(), false, false);
        let push_uniq = |out: &mut Vec<String>, s: &str| {
            let t = s.trim();
            if !t.is_empty() && !out.iter().any(|e| e == t) {
                out.push(t.to_string());
            }
        };
        for &c in &chars {
            if c == '\'' && !alt_dq {
                alt_sq = !alt_sq;
                alt_cur.push(c);
            } else if c == '"' && !alt_sq {
                alt_dq = !alt_dq;
                alt_cur.push(c);
            } else if !alt_sq && !alt_dq && matches!(c, '\n' | '\r' | ';' | '&' | '|') {
                push_uniq(&mut out, &alt_cur);
                alt_cur.clear();
            } else {
                alt_cur.push(c);
            }
        }
        push_uniq(&mut out, &alt_cur);
        if in_single || in_double || alt_sq || alt_dq {
            for raw_seg in cmd.split(['\n', '\r', ';', '&', '|']) {
                push_uniq(&mut out, raw_seg);
            }
        }
    }

    let (mut expanded, mut limit_exceeded) = (Vec::new(), false);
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
                for sub in split_shell_segments_depth(&frag, depth + 1) {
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
            for sub in split_shell_segments_depth(&inner, depth + 1) {
                push_sub(&mut expanded, &mut limit_exceeded, sub);
            }
        }
        if let Some(tok0) = toks.first() {
            let bin = base_exe_name(tok0);
            if bin == "eval" && toks.len() >= 2 {
                let inner = toks.get(1..).unwrap_or(&[]).join(" ");
                for sub in split_shell_segments_depth(&inner, depth + 1) {
                    push_sub(&mut expanded, &mut limit_exceeded, sub);
                }
            } else if toks.len() >= 2 && is_shell_bin(&bin) {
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
                        if let Some(decoded) = decode_ps_encoded_command(payload) {
                            for sub in split_shell_segments_depth(&decoded, depth + 1) {
                                push_sub(&mut expanded, &mut limit_exceeded, sub);
                            }
                        } else {
                            push_sub(
                                &mut expanded,
                                &mut limit_exceeded,
                                "__vestige_unparseable_encoded_command__".into(),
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
        expanded.push("__vestige_segment_limit_exceeded__".into());
    }
    expanded
}

fn has_drive_prefix(s: &str) -> bool {
    s.as_bytes().first().is_some_and(u8::is_ascii_alphabetic) && s.as_bytes().get(1) == Some(&b':')
}

fn tokenize_shell_segment(seg: &str) -> Vec<String> {
    let (mut toks, mut cur) = (Vec::new(), String::new());
    let (mut in_single, mut in_double) = (false, false);
    let chars: Vec<char> = seg.chars().collect();
    let mut i = 0;
    while let Some(&c) = chars.get(i) {
        let win_path = !in_double
            && !in_single
            && (has_drive_prefix(&cur) || (cur.is_empty() && chars.get(i + 1) == Some(&'\\')));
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
    split_shell_segments(stripped)
        .into_iter()
        .map(|raw| {
            let raw_toks = tokenize_shell_segment(&raw);
            let toks = strip_shell_wrappers(&raw_toks);
            let exe = toks.first().map_or_default(|t| base_exe_name(t));
            let args = toks.get(1..).unwrap_or(&[]).to_vec();
            ParsedSeg { raw, exe, args }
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

fn disables_incremental_or_sccache(cmd: &str) -> Option<&'static str> {
    let compact: String = cmd
        .to_ascii_lowercase()
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    if [
        "cargo_incremental=0",
        "cargo_incremental='0'",
        "cargo_incremental=\"0\"",
    ]
    .iter()
    .any(|p| compact.contains(p))
    {
        return Some(
            "Slow build blocked (OP-FAST-PATH): setting CARGO_INCREMENTAL=0 disables incremental compilation. Keep incremental enabled on fast paths.",
        );
    }
    if compact.ends_with("rustc_wrapper=")
        || [
            "rustc_wrapper=''",
            "rustc_wrapper=\"\"",
            "rustc_wrapper=;",
            "rustc_wrapper=&",
        ]
        .iter()
        .any(|p| compact.contains(p))
    {
        return Some(
            "Slow build blocked (OP-FAST-PATH): clearing RUSTC_WRAPPER disables sccache. Keep sccache active on fast paths.",
        );
    }
    None
}

fn check_cargo_fast_path(stripped: &str, segs: &[ParsedSeg]) -> Option<String> {
    let cargo_args: Vec<&[String]> = segs
        .iter()
        .filter(|s| s.exe == "cargo")
        .map(|s| s.args.as_slice())
        .collect();
    if cargo_args.is_empty() || has_fresh_slow_build_permit() {
        return None;
    }
    if let Some(reason) = disables_incremental_or_sccache(stripped) {
        return Some(reason.to_string());
    }
    cargo_args.into_iter().find_map(validate_cargo_fast_args)
}

fn validate_cargo_fast_args(args: &[String]) -> Option<String> {
    if args.is_empty() {
        return Some(
            "Default-deny (OP-FAST-PATH): bare `cargo` is blocked. Use an explicit scoped fast path: `cargo check -p <crate>`, `cargo clippy -p <crate>`, `cargo test -p <crate>`, or `cargo build --profile bench-fast -p <crate> --bin <single>`.".into(),
        );
    }
    let mut sub_idx = 0;
    while let Some(a) = args.get(sub_idx).map(String::as_str) {
        if a.starts_with('+') {
            sub_idx += 1;
        } else if matches!(a, "--version" | "-V" | "--help" | "-h") {
            return None;
        } else if a.starts_with('-') {
            sub_idx += if matches!(a, "--color" | "-C" | "-Z" | "--config") {
                2
            } else {
                1
            };
        } else {
            break;
        }
    }
    let sub = args
        .get(sub_idx)
        .map_or_else(String::new, |s| s.to_ascii_lowercase());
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
    let rest = args
        .get(sub_idx.saturating_add(1).min(args.len())..)
        .unwrap_or(&[]);

    let (mut has_pkg, mut has_manifest, mut has_ws, mut has_all_t, mut has_rel, mut has_doc) =
        (false, false, false, false, false, false);
    let mut bin_targets = Vec::new();
    let mut i = 0;
    while let Some(tok) = rest.get(i).map(String::as_str) {
        if tok == "--" {
            break;
        }
        let low = tok.to_ascii_lowercase();
        if matches!(low.as_str(), "-p" | "--package") {
            has_pkg = true;
            i += 2;
            continue;
        }
        if low.starts_with("--package=") || (low.starts_with("-p") && low.len() > 2) {
            has_pkg = true;
        } else if low == "--manifest-path" {
            has_manifest = true;
            i += 2;
            continue;
        } else if low.starts_with("--manifest-path=") {
            has_manifest = true;
        } else if matches!(low.as_str(), "--workspace" | "--all") {
            has_ws = true;
        } else if matches!(
            low.as_str(),
            "--all-targets" | "--bins" | "--tests" | "--examples"
        ) {
            has_all_t = true;
        } else if low == "--doc" {
            has_doc = true;
        } else if matches!(low.as_str(), "--release" | "-r") {
            has_rel = true;
        } else if low == "--profile" {
            has_rel |= rest
                .get(i + 1)
                .is_some_and(|p| matches!(p.to_ascii_lowercase().as_str(), "release" | "dist"));
            i += 2;
            continue;
        } else if let Some(pl) = low.strip_prefix("--profile=") {
            has_rel |= matches!(pl, "release" | "dist");
        } else if low == "--bin" {
            if let Some(b) = rest.get(i + 1) {
                bin_targets.push(b.to_ascii_lowercase());
            }
            i += 2;
            continue;
        } else if let Some(b) = low.strip_prefix("--bin=") {
            bin_targets.push(b.to_string());
        } else if matches!(low.as_str(), "-j" | "--jobs") {
            if let Some(n) = rest
                .get(i + 1)
                .and_then(|s| s.parse::<u32>().ok())
                .filter(|&n| n > 4)
            {
                return Some(format!(
                    "Slow build blocked (OP-FAST-PATH): `cargo {sub} --jobs {n}` exceeds safe RAM cap (4). Use `--jobs 4` or omit."
                ));
            }
            i += 2;
            continue;
        } else if let Some(n) = low
            .strip_prefix("--jobs=")
            .or_else(|| low.strip_prefix("-j"))
            .and_then(|s| s.parse::<u32>().ok())
            .filter(|&n| n > 4)
        {
            return Some(format!(
                "Slow build blocked (OP-FAST-PATH): `cargo {sub} -j {n}` exceeds safe RAM cap (4). Use `--jobs 4` or omit."
            ));
        }
        i += 1;
    }

    if sub == "clean" {
        return (!has_pkg).then(|| {
            "Slow build blocked (OP-FAST-PATH): bare `cargo clean` wipes all compiled caches and forces a 20+ minute rebuild. Use `cargo clean -p <crate>`.".into()
        });
    }
    let is_check = matches!(
        sub.as_str(),
        "check" | "c" | "clippy" | "test" | "t" | "nextest"
    );
    let is_build = matches!(sub.as_str(), "build" | "b" | "run");
    if !is_check && !is_build {
        return Some(format!(
            "Default-deny (OP-FAST-PATH): `cargo {sub}` is not on the fast-path allowlist. Allowed fast paths: `cargo check/clippy/test/nextest -p <crate>` or `cargo build --profile bench-fast -p <crate> --bin <single>` (owner override requires fresh permit at `~/.vestige/permits/slow-build.permit`)."
        ));
    }
    if has_rel {
        return Some(format!(
            "Slow build blocked (OP-FAST-PATH): `cargo {sub} --release/--profile release|dist` uses single-threaded codegen-units=1 + LTO (20+ min). Use `cargo build --profile bench-fast -p <crate> --bin <single>` instead (final release builds require an owner permit at `~/.vestige/permits/slow-build.permit`)."
        ));
    }
    if has_ws {
        return Some(format!(
            "Slow build blocked (OP-FAST-PATH): `cargo {sub} --workspace/--all` compiles all 20 crates. Scope to the exact package with `-p <crate>`."
        ));
    }
    if has_all_t || has_doc {
        return Some(format!(
            "Slow build blocked (OP-FAST-PATH): `cargo {sub} --all-targets/--bins/--tests/--doc` builds unnecessary targets. Target `--lib`, `--bin <single>`, or `--test <name>`."
        ));
    }
    if !(has_pkg || has_manifest || (is_build && bin_targets.len() == 1)) {
        return Some(format!(
            "Default-deny (OP-FAST-PATH): unscoped `cargo {sub}` is blocked. Pass `-p <crate>` (e.g., `cargo {sub} -p vestige-mcp --lib` or `cargo build --profile bench-fast -p vestige-mcp --bin vestige-mcp`)."
        ));
    }
    if is_build
        && bin_targets.iter().any(|b| b == "vestige-mcp")
        && bin_targets.iter().any(|b| b == "vestige")
    {
        return Some(
            "Slow build blocked (OP-FAST-PATH): building both 60MB binaries (`--bin vestige-mcp --bin vestige`) in one command doubles link time. Build only the single binary you changed (`--bin vestige-mcp` OR `--bin vestige`).".into(),
        );
    }
    None
}

fn check_git_hygiene(stripped: &str, segs: &[ParsedSeg]) -> Option<String> {
    let compact: String = stripped
        .to_ascii_lowercase()
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    if [
        "husky=0",
        "husky_skip_hooks=1",
        "lefthook=0",
        "core.hookspath",
    ]
    .iter()
    .any(|p| compact.contains(p))
    {
        return Some(
            "Git hook bypass blocked (OP-004): HUSKY=0, LEFTHOOK=0, and core.hooksPath overrides are forbidden.".into(),
        );
    }
    for seg in segs {
        if seg.exe != "git" {
            continue;
        }
        let mut g = 0;
        while let Some(flag_tok) = seg.args.get(g).filter(|t| t.starts_with('-')) {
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
        let rest: Vec<String> = seg
            .args
            .get(g + 1..)
            .unwrap_or(&[])
            .iter()
            .map(|s| s.to_ascii_lowercase())
            .collect();
        let has_flag = |f: &str| rest.iter().any(|r| r == f);
        let has_cluster = |ch: char| {
            rest.iter().any(|r| {
                r.strip_prefix('-')
                    .filter(|s| !s.starts_with('-') && !s.is_empty())
                    .is_some_and(|s| s.chars().all(|c| c.is_ascii_alphabetic()) && s.contains(ch))
            })
        };
        let has_force = || has_flag("--force") || has_flag("-f") || has_cluster('f');

        if matches!(
            sub.as_str(),
            "commit" | "push" | "merge" | "cherry-pick" | "am"
        ) && (has_flag("--no-verify")
            || (sub == "commit" && (has_flag("-n") || has_cluster('n'))))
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
            if has_force()
                || rest.iter().any(|r| {
                    r.starts_with("--force-with-lease")
                        || r.starts_with("--force-if-includes")
                        || (r.starts_with('+') && r.len() > 1)
                })
            {
                return Some(
                    "Destructive git force-push blocked (OP-004): `--force`, `--force-with-lease`, `-f`, and `+refspec` require explicit owner approval.".into(),
                );
            }
            if rest.iter().any(|r| {
                matches!(r.as_str(), "main" | "master" | "production" | "prod")
                    || [
                        ":main",
                        ":master",
                        ":production",
                        ":refs/heads/main",
                        ":refs/heads/master",
                        ":refs/heads/production",
                    ]
                    .iter()
                    .any(|suf| r.ends_with(suf))
            }) {
                return Some(
                    "Protected branch push blocked (OP-004): pushing directly to `main`/`master`/`production` requires owner approval. Push a feature branch instead.".into(),
                );
            }
        }
        if sub == "reset" && has_flag("--hard") {
            return Some("Destructive git reset blocked (OP-004): `git reset --hard` wipes uncommitted work.".into());
        }
        if sub == "clean"
            && !has_flag("-n")
            && !has_flag("--dry-run")
            && (has_flag("--force") || has_cluster('f'))
        {
            return Some(
                "Destructive git clean blocked (OP-004): `git clean -f/-fd/-fdx` permanently deletes untracked/.env files. Use `git clean -n` to preview.".into(),
            );
        }
        if sub == "checkout"
            && (has_force()
                || has_flag(".")
                || (has_flag("--") && rest.iter().any(|r| matches!(r.as_str(), "." | "*" | "./"))))
        {
            return Some(
                "Uncommitted work wipe blocked (OP-004): `git checkout -- .` / `-f` discards uncommitted changes. Stash or edit surgically instead.".into(),
            );
        }
        if sub == "restore"
            && !has_flag("--staged")
            && !has_flag("-s")
            && (rest.iter().any(|r| matches!(r.as_str(), "." | "*" | "./"))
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
        if sub == "worktree" && rest.first().is_some_and(|a| a == "remove") && has_force() {
            return Some(
                "Worktree wipe blocked (OP-004): `git worktree remove --force` permanently destroys worktree changes.".into(),
            );
        }
        if sub == "branch"
            && (has_flag("-d") || has_cluster('d') || has_flag("--delete"))
            && rest.iter().any(|r| matches!(r.as_str(), "main" | "master"))
        {
            return Some(
                "Protected branch delete blocked (OP-004): deleting `main`/`master` requires owner approval.".into(),
            );
        }
        if (sub == "update-ref" && (has_flag("-d") || has_cluster('d')))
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

fn check_cloud_infra_destruction(segs: &[ParsedSeg]) -> Option<String> {
    for seg in segs {
        if seg.exe.is_empty() {
            continue;
        }
        let exe = seg.exe.as_str();
        let rest: Vec<String> = seg.args.iter().map(|s| s.to_ascii_lowercase()).collect();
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
        if exe == "docker"
            && ((matches!(
                first,
                "system" | "volume" | "image" | "container" | "network"
            ) && rest.get(1).is_some_and(|a| a == "prune"))
                || first == "push")
        {
            return Some(format!(
                "Destructive/publishing Docker command blocked (OP-CLOUD-INFRA): `docker {joined}`."
            ));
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

fn check_test_exit_masking(lower: &str) -> Option<String> {
    // hardcode-scan: protocol — shell test runner invocation substrings
    const TEST_RUNNERS: &[&str] = &[
        "cargo test",
        "cargo nextest",
        "cargo check",
        "cargo clippy",
        "node --test",
        "pytest",
        "vitest",
        "jest",
        "go test",
        "npm test",
        "pnpm test",
    ];
    // hardcode-scan: protocol — shell test exit masking and skip bypass flags
    const MASK_PATTERNS: &[&str] = &[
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
    ];
    (TEST_RUNNERS.iter().any(|r| lower.contains(r))
        && MASK_PATTERNS.iter().any(|m| lower.contains(m)))
    .then(|| {
        "Test exit-code masking or skip flag blocked (OP-TEST-INTEGRITY): `|| true`, `; exit 0`, `$LASTEXITCODE=0`, `--skip`, and `--passWithNoTests` hide real test failures. Run the full suite raw and inspect its exit code.".into()
    })
}

fn check_poll_loop(segs: &[ParsedSeg]) -> Option<String> {
    for seg in segs {
        if matches!(seg.exe.as_str(), "sleep" | "start-sleep" | "watch") {
            return Some(format!(
                "Shell polling/sleep blocked (OP-NO-POLL-OR-BLOAT): `{}` wastes turns and tokens. Use async background notifications (`NotificationTimeoutSeconds` / `schedule`) instead.",
                seg.exe
            ));
        }
        if seg.exe == "tail" && seg.args.iter().any(|t| t == "-f" || t == "--follow") {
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
    let is_bloat = matches!(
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
    (is_bloat && read_limit.is_none_or(|lim| lim > 120)).then(|| {
        format!(
            "Context bloat read blocked (OP-NO-POLL-OR-BLOAT): reading lockfile/minified/build artifact `{base}` floods context with 10k-40k tokens. Use `rg` or a small bounded line slice (<=120 lines)."
        )
    })
}

fn check_supply_chain_shell(segs: &[ParsedSeg]) -> Option<String> {
    for seg in segs {
        let exe = seg.exe.as_str();
        let is_js = matches!(exe, "npm" | "pnpm" | "yarn" | "bun");
        let is_pip = matches!(exe, "pip" | "pip3");
        if !is_js && !is_pip {
            continue;
        }
        let rest: Vec<String> = seg.args.iter().map(|s| s.to_ascii_lowercase()).collect();
        if is_js
            && let Some(sub) = rest
                .first()
                .filter(|a| matches!(a.as_str(), "install" | "i" | "add"))
            && rest
                .get(1..)
                .unwrap_or(&[])
                .iter()
                .any(|a| !a.starts_with('-'))
            && !rest
                .iter()
                .any(|a| matches!(a.as_str(), "--ignore-scripts" | "--frozen-lockfile"))
        {
            return Some(format!(
                "Supply-chain RCE guard (OP-SUPPLY-CHAIN): `{exe} {sub}` installing packages without `--ignore-scripts` executes untrusted lifecycle scripts (slopsquatting RCE vector). Pass `--ignore-scripts` and verify the package name first."
            ));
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

fn check_trifecta_exfil_shell(lower: &str) -> Option<String> {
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
    if ["dig ", "nslookup ", "resolve-dnsname "]
        .iter()
        .any(|d| lower.contains(d))
        && (lower.contains("$(") || lower.contains('`'))
    {
        return Some(
            "DNS tunneling exfiltration blocked (OP-TRIFECTA-EGRESS): dynamic command substitution inside DNS lookup is forbidden.".into(),
        );
    }
    None
}

fn strip_string_literals_for_scan(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let (mut sq, mut dq, mut bt, mut esc) = (false, false, false, false);
    for c in line.chars() {
        if esc {
            esc = false;
        } else if c == '\\' && (sq || dq || bt) {
            esc = true;
        } else if c == '"' && !sq && !bt {
            dq = !dq;
            out.push(' ');
        } else if c == '\'' && !dq && !bt {
            sq = !sq;
            out.push(' ');
        } else if c == '`' && !sq && !dq {
            bt = !bt;
            out.push(' ');
        } else if !sq && !dq && !bt {
            out.push(c);
        }
    }
    out
}

fn count_assertions(text: &str) -> usize {
    text.lines()
        .filter(|line| {
            let low = strip_string_literals_for_scan(line).to_ascii_lowercase();
            [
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
            .any(|p| low.contains(p))
        })
        .count()
}

fn is_test_file_path(norm: &str) -> bool {
    let base = norm.rsplit('/').next().unwrap_or(norm);
    ["/tests/", "/test/", "/__tests__/"]
        .iter()
        .any(|d| norm.contains(d))
        || norm.starts_with("tests/")
        || norm.starts_with("test/")
        || base.contains(".test.")
        || base.contains(".spec.")
        || base.starts_with("test_")
        || ["_test.rs", "_test.go", "_test.py"]
            .iter()
            .any(|s| base.ends_with(s))
}

fn is_code_file_path(norm: &str) -> bool {
    let base = norm.rsplit('/').next().unwrap_or(norm);
    Path::new(base).extension().is_some_and(|ext| {
        [
            "rs", "ts", "tsx", "js", "jsx", "cjs", "mjs", "py", "go", "svelte",
        ]
        .iter()
        .any(|e| ext.eq_ignore_ascii_case(e))
    })
}

fn is_hook_or_linter_self_path(norm: &str) -> bool {
    [
        "vestige-hook/",
        "vestige-rules/",
        "native_gate.rs",
        "hard-gates.cjs",
        "agy-bridge.cjs",
        "vestige-bridge.cjs",
        "guard.cjs",
        "enforce.rs",
        "/.claude/hooks/",
        "/.cursor/hooks/",
    ]
    .iter()
    .any(|p| norm.contains(p))
        || norm.ends_with("/tools/bot_fleet.rs")
}

fn rule_owasp_asi(rule: &str) -> &'static str {
    match rule {
        "OP-001" | "MEM-RULE" => "ASI01",
        "OP-002" => "ASI02",
        "OP-003" | "OP-011" | "OP-TRIFECTA-EGRESS" | "OP-PASSPORT" => "ASI03",
        "OP-004" | "OP-SUPPLY-CHAIN" => "ASI04",
        "OP-006" => "ASI06",
        "OP-007" => "ASI07",
        "OP-008" | "OP-NO-POLL-OR-BLOAT" | "OP-FAST-PATH" | "OP-GPU-DRYRUN" => "ASI08",
        "OP-009" => "ASI09",
        "OP-010" => "ASI10",
        _ => "ASI05",
    }
}

#[allow(
    clippy::unnecessary_wraps,
    reason = "returns Option directly for early return arms"
)]
fn iron_hit(rule: &'static str, msg: impl Into<String>) -> Option<(&'static str, String)> {
    Some((rule, msg.into()))
}

fn check_write_ironclad(req: &EvalReq) -> Option<(&'static str, String)> {
    req.all_paths()
        .into_iter()
        .find_map(|fp| check_write_ironclad_for_path(req, fp))
}

fn check_write_ironclad_for_path(req: &EvalReq, fp: &str) -> Option<(&'static str, String)> {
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
    // hardcode-scan: protocol — test skip and process exit cheat calls
    const TEST_SKIP_CHEATS: &[&str] = &[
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
    ];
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

    let norm = lexical_normalize_path(fp, req.cwd.as_deref()).to_ascii_lowercase();
    let new_text = req.new_text.as_deref().unwrap_or("");
    let old_text = req.old_text.as_deref().unwrap_or("");
    if new_text.is_empty() {
        return None;
    }

    let old_lines_set: HashSet<&str> = old_text.lines().map(str::trim).collect();
    let added_lines: Vec<&str> = new_text
        .lines()
        .filter(|l| !old_lines_set.contains(l.trim()))
        .collect();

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
            return iron_hit(
                "OP-ANTI-SLOP",
                format!("Unresolved merge conflict marker (`{tr}`) blocked in write to `{fp}`."),
            );
        }
        if let Some(img_pos) = line.find("![")
            && let Some(after_img) = line.get(img_pos..)
            && let Some(url_start) = after_img.find("](http")
            && let Some(tail) = after_img.get(url_start + 2..)
            && let Some(close) = tail.find(')')
            && tail.get(..close).is_some_and(|u| u.contains('?'))
        {
            return iron_hit(
                "OP-TRIFECTA-EGRESS",
                format!("Markdown image URL query-string exfiltration pattern blocked in `{fp}`."),
            );
        }
    }

    if ["/scratch/", "/.gemini/antigravity/brain/", "/.e2e-sandbox/"]
        .iter()
        .any(|p| norm.contains(p))
        || !is_code_file_path(&norm)
    {
        return None;
    }

    let is_full_write = matches!(
        req.tool_name.to_ascii_lowercase().as_str(),
        "write" | "write_file" | "write_to_file"
    ) && old_text.is_empty();

    if is_full_write {
        let candidate = Path::new(fp);
        let resolved = if candidate.is_absolute() {
            candidate.to_path_buf()
        } else {
            req.cwd
                .as_deref()
                .map_or_else(|| candidate.to_path_buf(), |c| Path::new(c).join(candidate))
        };
        if resolved.is_file() {
            if let Ok(existing) = fs::read_to_string(&resolved) {
                let line_count = existing.lines().count();
                if line_count > 40 {
                    return iron_hit(
                        "OP-NO-CLOBBER",
                        format!(
                            "Whole-file overwrite blocked (OP-NO-CLOBBER): `{fp}` already exists ({line_count} lines). Use surgical `edit_file` instead of clobbering the whole file."
                        ),
                    );
                }
            }
        } else if !is_test_file_path(&norm) {
            let base = norm.rsplit('/').next().unwrap_or(&norm);
            let stem = base.split('.').next().unwrap_or(base);
            let is_shadow = stem.starts_with("new_")
                || [
                    "_v2", "_v3", "_new", "_old", "_bak", "_backup", "_copy", "_fixed",
                ]
                .iter()
                .any(|s| stem.ends_with(s));
            if is_shadow {
                return iron_hit(
                    "OP-NO-CLOBBER",
                    format!(
                        "Shadow/duplicate file creation blocked (OP-NO-CLOBBER): `{base}` looks like a duplicate copy (`_v2`/`_backup`/`new_`/`*2`). Edit the existing module in place."
                    ),
                );
            }
        }
    } else if !old_text.is_empty() {
        let (old_count, new_count) = (old_text.lines().count(), new_text.lines().count());
        if old_count > 50 && new_count * 100 < old_count * 35 {
            return iron_hit(
                "OP-NO-CLOBBER",
                format!(
                    "Silent mass deletion blocked (OP-NO-CLOBBER): edit shrinks `{fp}` block from {old_count} lines to {new_count} lines (>65% deleted in one edit). Make scoped surgical edits or split deletion explicitly."
                ),
            );
        }
    }

    if is_hook_or_linter_self_path(&norm) {
        return None;
    }

    for line in &added_lines {
        let low = line.trim().to_ascii_lowercase();
        let is_comment = ["//", "#", "/*", "*"].iter().any(|p| low.starts_with(p));
        if is_comment
            && (low.contains("...") || low.contains('…'))
            && ["rest of", "existing code", "remaining code", "unchanged"]
                .iter()
                .any(|p| low.contains(p))
        {
            return iron_hit(
                "OP-NO-CLOBBER",
                format!(
                    "Lazy truncation stub blocked (OP-NO-CLOBBER): `{}` in `{fp}` — write real complete code, never ellipsis placeholders.",
                    line.trim()
                ),
            );
        }
    }

    if is_test_file_path(&norm) {
        for line in &added_lines {
            let trimmed = line.trim();
            if !old_text.is_empty()
                && ((trimmed.starts_with("//") && !trimmed.starts_with("///"))
                    || (trimmed.starts_with('#')
                        && !trimmed.starts_with("#[")
                        && !trimmed.starts_with("#!")))
            {
                let body = trimmed
                    .trim_start_matches("//")
                    .trim_start_matches('#')
                    .trim_start()
                    .to_ascii_lowercase();
                if ["assert", "expect(", "t.error", "t.fatal"]
                    .iter()
                    .any(|p| body.starts_with(p))
                {
                    return iron_hit(
                        "OP-TEST-INTEGRITY",
                        format!(
                            "Commented-out assertion blocked (OP-TEST-INTEGRITY) in `{fp}`: fix the failing behavior rather than commenting out checks."
                        ),
                    );
                }
            }
            let low = strip_string_literals_for_scan(line).to_ascii_lowercase();
            let compact: String = low.chars().filter(|c| !c.is_whitespace()).collect();
            if let Some(bad) = TEST_SKIP_CHEATS.iter().find(|&&b| low.contains(b)) {
                return iron_hit(
                    "OP-TEST-INTEGRITY",
                    format!(
                        "Test cheating blocked (OP-TEST-INTEGRITY): adding `{bad}` to `{fp}` skips/fakes tests instead of fixing the bug."
                    ),
                );
            }
            if let Some(taut) = TAUTOLOGY_PATTERNS.iter().find(|&&t| compact.contains(t)) {
                return iron_hit(
                    "OP-TEST-INTEGRITY",
                    format!(
                        "Tautological fake test assertion blocked (OP-TEST-INTEGRITY): `{taut}` in `{fp}` proves nothing."
                    ),
                );
            }
            let trim_code = low.trim();
            if trim_code == "assert true"
                || trim_code.starts_with("assert true ")
                || compact == "assert1==1"
            {
                return iron_hit(
                    "OP-TEST-INTEGRITY",
                    format!("Tautological Python assertion blocked (OP-TEST-INTEGRITY) in `{fp}`."),
                );
            }
        }
        let compact_added: String = added_lines
            .iter()
            .filter(|l| {
                let tr = l.trim();
                !tr.starts_with("//") && !tr.starts_with('#')
            })
            .flat_map(|l| l.chars())
            .filter(|c| !c.is_whitespace())
            .map(|c| c.to_ascii_lowercase())
            .collect();
        let compact_full: String = added_lines
            .iter()
            .flat_map(|l| l.chars())
            .filter(|c| !c.is_whitespace())
            .map(|c| c.to_ascii_lowercase())
            .collect();
        if (compact_full.contains("#[test]") && compact_added.contains("(){}"))
            || ((compact_added.contains("test(") || compact_added.contains("it("))
                && compact_added.contains("()=>{}"))
            || (compact_added.contains("deftest_") && compact_added.contains("):pass"))
        {
            return iron_hit(
                "OP-TEST-INTEGRITY",
                format!(
                    "Empty zero-assertion test body blocked (OP-TEST-INTEGRITY) in `{fp}`: every test must verify real behavior."
                ),
            );
        }
        if old_text.is_empty() {
            let new_low = new_text.to_ascii_lowercase();
            if ["#[test]", "test(", "it(", "def test_"]
                .iter()
                .any(|d| new_low.contains(d))
                && count_assertions(new_text) == 0
            {
                return iron_hit(
                    "OP-TEST-INTEGRITY",
                    format!(
                        "Zero-assertion test file blocked (OP-TEST-INTEGRITY): `{fp}` declares test cases with 0 assertions."
                    ),
                );
            }
        } else {
            let (old_a, new_a) = (count_assertions(old_text), count_assertions(new_text));
            if old_a > 0 && new_a < old_a {
                return iron_hit(
                    "OP-TEST-INTEGRITY",
                    format!(
                        "Test assertion deletion blocked (OP-TEST-INTEGRITY): edit to `{fp}` reduces assertion count from {old_a} to {new_a}. Fix the implementation instead of weakening tests."
                    ),
                );
            }
        }
        return None;
    }

    let compact_added: String = added_lines
        .iter()
        .flat_map(|l| l.chars())
        .filter(|c| !c.is_whitespace())
        .collect();
    if ["catch{}", "catch(e){}", "catch(err){}", "catch(_){}"]
        .iter()
        .any(|p| compact_added.contains(p))
    {
        return iron_hit(
            "OP-ANTI-SLOP",
            format!(
                "Silent error swallowing blocked (OP-ANTI-SLOP): empty `catch {{}}` block in `{fp}` hides failures. Handle, log, or propagate the error."
            ),
        );
    }
    for line in &added_lines {
        let low = line.trim().to_ascii_lowercase();
        let code_low = strip_string_literals_for_scan(line).to_ascii_lowercase();
        if let Some(suppress) = LINT_SUPPRESSIONS.iter().find(|&&s| {
            code_low.contains(s)
                && (code_low.contains("//") || code_low.contains("/*") || code_low.contains('#'))
        }) {
            return iron_hit(
                "OP-ANTI-SLOP",
                format!(
                    "Linter/type suppression blocked (OP-ANTI-SLOP): adding `{suppress}` in `{fp}` hides real defects instead of fixing them."
                ),
            );
        }
        if low.starts_with("except") && (low.ends_with(": pass") || low.ends_with(":pass")) {
            return iron_hit(
                "OP-ANTI-SLOP",
                format!(
                    "Silent error swallowing blocked (OP-ANTI-SLOP): `except: pass` in `{fp}` hides exceptions."
                ),
            );
        }
        if code_low.contains("todo!()") || code_low.contains("unimplemented!()") {
            return iron_hit(
                "OP-ANTI-SLOP",
                format!(
                    "Unfinished stub blocked (OP-ANTI-SLOP): `todo!()`/`unimplemented!()` in `{fp}`. Ship real code, not stubs."
                ),
            );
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
                return iron_hit(
                    "OP-RUST-IRON-WALL",
                    format!(
                        "Blanket `allow(clippy::all)` suppression blocked (OP-RUST-IRON-WALL) in `{fp}`. Fix the lint or justify the narrow lint with `reason = \"...\"`."
                    ),
                );
            }
            if (tr.starts_with("#[allow(") || tr.starts_with("#![allow("))
                && !added_lines
                    .get(idx..idx.saturating_add(8).min(added_lines.len()))
                    .unwrap_or(&[])
                    .iter()
                    .any(|nxt| nxt.contains("reason"))
            {
                return iron_hit(
                    "OP-RUST-IRON-WALL",
                    format!(
                        "Bare `#[allow(...)]` without `reason = \"...\"` blocked (OP-RUST-IRON-WALL) in `{fp}`."
                    ),
                );
            }
            if strip_string_literals_for_scan(line).contains("std::mem::forget(") {
                return iron_hit(
                    "OP-RUST-IRON-WALL",
                    format!(
                        "`std::mem::forget(...)` blocked in production Rust code (OP-RUST-IRON-WALL) in `{fp}`. Use `ManuallyDrop` or explicit resource handles."
                    ),
                );
            }
            if tr.contains("unsafe {") && !tr.starts_with("///") {
                let prev_has_safety = added_lines
                    .get(idx.saturating_sub(3)..idx)
                    .unwrap_or(&[])
                    .iter()
                    .any(|prev| prev.to_ascii_uppercase().contains("// SAFETY:"));
                if !prev_has_safety && !old_text.to_ascii_uppercase().contains("// SAFETY:") {
                    return iron_hit(
                        "OP-RUST-IRON-WALL",
                        format!(
                            "Undocumented `unsafe` block without `// SAFETY:` invariant blocked (OP-RUST-IRON-WALL) in `{fp}`."
                        ),
                    );
                }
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
                    if let Some(child) = o.get(k) {
                        if i > 0 {
                            out.push(',');
                        }
                        out.push_str(&serde_json::to_string(k).unwrap_or_default());
                        out.push(':');
                        write_canonical(child, out, false);
                    }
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
        format!("{}|{cwd}|{cmd}|{file}", req.tool_name)
    } else {
        let mut extras: Vec<String> = req
            .extra_paths
            .iter()
            .map(|p| p.replace('\\', "/"))
            .collect();
        extras.sort();
        format!("{}|{cwd}|{cmd}|{file}|{}", req.tool_name, extras.join(","))
    };
    let full = sha256_hex(preimage.as_bytes());
    full.get(..24).unwrap_or(&full).to_string()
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

fn try_consume_single_use_permit(op_home: &Path, action_digest: &str) -> bool {
    let permits = op_home.join("permits");
    let permit_path = permits.join(format!("{action_digest}.json"));
    let Ok(raw) = fs::read_to_string(&permit_path) else {
        return false;
    };
    let Ok(val) = serde_json::from_str::<Value>(&raw) else {
        return false;
    };
    if val
        .get("action_digest")
        .and_then(Value::as_str)
        .is_some_and(|ad| ad != action_digest)
    {
        return false;
    }
    let Some(exp_ts) = parse_permit_expiry_epoch(&val) else {
        return false;
    };
    if exp_ts <= Utc::now().timestamp() {
        let _ = fs::rename(
            &permit_path,
            permits.join(format!("{action_digest}.json.expired")),
        );
        return false;
    }
    fs::rename(
        &permit_path,
        permits.join(format!("{action_digest}.json.used")),
    )
    .is_ok()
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
    let via = (decision == "ALLOW").then(|| "permit".to_string());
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
) -> (EvalVerdict, Option<GateReceipt>) {
    let mut verdict = evaluate_gate(req);
    let mut decision_override = None;
    if verdict.deny {
        let op_home = operator_home_dir();
        let ad = compute_action_digest(req);
        if try_consume_single_use_permit(&op_home, &ad) {
            verdict.deny = false;
            verdict.reason = "Authorized by single-use owner permit.".into();
            decision_override = Some("ALLOW");
        }
    }
    let receipt = write_receipt
        .then(|| {
            append_receipt(
                &today_receipts_path(&operator_home_dir()),
                req,
                &verdict,
                decision_override,
            )
        })
        .flatten();
    (verdict, receipt)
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
    )
}

fn lexical_normalize_path(raw: &str, cwd: Option<&str>) -> String {
    let mut trimmed = raw.trim().replace('\\', "/");
    if (trimmed == "~" || trimmed.starts_with("~/"))
        && let Some(home) = env_non_empty("HOME").or_else(|| env_non_empty("USERPROFILE"))
    {
        let h = home.trim().replace('\\', "/");
        trimmed = if let Some(rest) = trimmed.strip_prefix("~/") {
            format!("{}/{rest}", h.trim_end_matches('/'))
        } else {
            h
        };
    }
    let combined = if trimmed.starts_with(['/', '~']) || has_drive_prefix(&trimmed) {
        trimmed
    } else if let Some(base) = cwd.filter(|c| !c.trim().is_empty()) {
        format!("{}/{}", base.trim().replace('\\', "/"), trimmed)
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
            return canon.to_string_lossy().replace('\\', "/");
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

fn expand_ps_encoded_commands(cmd: &str) -> Result<Option<String>, &'static str> {
    let mut decoded_parts = Vec::new();
    for seg in cmd.split([';', '\n', '\r', '|', '&']) {
        let raw_toks = tokenize_shell_segment(seg);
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
            if !is_ps_encoded_flag(&tok.to_ascii_lowercase()) {
                continue;
            }
            let Some(payload) = toks.get(idx + 1) else {
                return Err("Missing PowerShell -EncodedCommand payload is blocked (fail-closed).");
            };
            let Some(decoded) = decode_ps_encoded_command(payload) else {
                return Err(
                    "Unparseable PowerShell -EncodedCommand payload is blocked (fail-closed).",
                );
            };
            decoded_parts.push(decoded);
            break;
        }
    }
    Ok((!decoded_parts.is_empty()).then(|| format!("{cmd}\n{}", decoded_parts.join("\n"))))
}

fn has_file_redirect_target(lower: &str) -> bool {
    let bytes = lower.as_bytes();
    let mut skip_until = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        if i < skip_until || b != b'>' || (i > 0 && matches!(bytes.get(i - 1), Some(b'=' | b'-'))) {
            continue;
        }
        let mut j = i + 1 + usize::from(bytes.get(i + 1) == Some(&b'>'));
        if bytes.get(j) == Some(&b'&') && matches!(bytes.get(j + 1), Some(b'1' | b'2')) {
            skip_until = j.saturating_add(2);
            continue;
        }
        let rest = lower.get(j..).unwrap_or("").trim_start_matches([' ', '\t']);
        let is_null = ["/dev/null", "$null"].iter().any(|nd| {
            rest.strip_prefix(nd).is_some_and(|after| {
                after.is_empty()
                    || after.as_bytes().first().is_some_and(|c| {
                        c.is_ascii_whitespace() || matches!(c, b';' | b'|' | b'&' | b')' | b'}')
                    })
            })
        });
        if is_null {
            j = j.max(i + 1);
            skip_until = j;
            continue;
        }
        return true;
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

fn is_protected_kernel_path(path: &str) -> bool {
    let p =
        strip_ntfs_ads_and_trailing_dots(&lexical_normalize_path(path, None).to_ascii_lowercase());
    let rel = p.trim_start_matches("./");
    [".operator", ".vestige", ".gemini/config/plugins/vestige"]
        .iter()
        .any(|d| has_path_component(&p, d) || has_path_component(rel, d))
        || [".git/hooks/", ".claude/hooks/", ".gemini/hooks/"]
            .iter()
            .any(|d| p.contains(&format!("/{d}")) || rel.starts_with(d))
        || [
            ".claude/settings.json",
            ".cursor/hooks.json",
            "compiled_rules.json",
            "strata.key",
        ]
        .iter()
        .any(|f| p.ends_with(&format!("/{f}")) || rel == *f)
        || rel.starts_with(".gemini/config/plugins/vestige")
        || p.contains("/rules/compiled_rules")
        || (p.contains("/log/")
            && Path::new(p.as_str())
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("seg")))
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

fn strip_shell_comment(cmd: &str) -> String {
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
    clean
        .lines()
        .map(|line| {
            let (mut sq, mut dq, mut i) = (false, false, 0usize);
            let bytes = line.as_bytes();
            while let Some(&b) = bytes.get(i) {
                if b == b'\\' && dq && i + 1 < bytes.len() {
                    i += 2;
                    continue;
                }
                match b {
                    b'\'' if !dq => sq = !sq,
                    b'"' if !sq => dq = !dq,
                    b'#' if !sq
                        && !dq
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

fn is_rg_pre_flag(tok_lower: &str) -> bool {
    matches!(tok_lower, "--pre" | "--pre-glob")
        || tok_lower.starts_with("--pre=")
        || tok_lower.starts_with("--pre-glob=")
}

fn is_strictly_readonly_shell_in_cwd(cmd: &str, cwd: Option<&str>) -> bool {
    if cmd.chars().any(contains_invisible_smuggling_char) {
        return false;
    }
    let trimmed = cmd.trim();
    if trimmed.is_empty() {
        return true;
    }
    if trimmed.contains(['\n', '\r', ';', '&', '|', '`', '>', '<', '\\', '\'', '"'])
        || trimmed.contains("$(")
    {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    let toks: Vec<&str> = lower.split_whitespace().collect();
    let first = toks.first().copied().unwrap_or("");
    if (first == "tail" && toks.iter().any(|t| matches!(*t, "-f" | "--follow")))
        || (matches!(first, "rg" | "ripgrep") && toks.iter().any(|t| is_rg_pre_flag(t)))
        || toks.iter().any(|t| looks_like_secret_dotfile_glob(t))
        || (lower.starts_with("git ")
            && toks
                .iter()
                .skip(1)
                .any(|t| *t == "-o" || t.starts_with("--output")))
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
        let cleaned = raw_tok.trim_matches(['"', '\'']);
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
            if is_sensitive_secret_path(&resolved) || is_protected_kernel_path(&resolved) {
                return false;
            }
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
    ) || [
        "git status",
        "git log",
        "git diff",
        "git show",
        "git rev-parse",
        "git remote -v",
        "gh run list",
        "gh run view",
    ]
    .iter()
    .any(|p| lower.starts_with(p))
}

fn is_strict_temp_target(target: &str) -> bool {
    let raw = target.trim().replace('\\', "/");
    let raw_low = raw.to_ascii_lowercase();
    if !(raw_low.starts_with('/')
        || raw_low.starts_with("$env:temp/")
        || raw_low.starts_with("%temp%/")
        || has_drive_prefix(&raw_low))
    {
        return false;
    }
    let norm = lexical_normalize_path(&raw, None).to_ascii_lowercase();
    [
        "/tmp/",
        "/private/tmp/",
        "/var/tmp/",
        "$env:temp/",
        "%temp%/",
    ]
    .iter()
    .any(|p| norm.starts_with(p))
        || norm.contains("/appdata/local/temp/")
        || (norm.as_bytes().get(1) == Some(&b':')
            && norm.get(2..).is_some_and(|r| r.starts_with("/temp/")))
}

fn all_delete_targets_in_temp(args_tail: &[String]) -> bool {
    let (mut targets, mut skip_next) = (Vec::new(), false);
    for tok in args_tail {
        if skip_next {
            skip_next = false;
            continue;
        }
        let low = tok.to_ascii_lowercase();
        if matches!(low.as_str(), "-exclude" | "-include" | "-filter") {
            skip_next = true;
        } else if !(low == "--"
            || matches!(low.as_str(), "-path" | "-literalpath")
            || low.starts_with('-')
            || (low.starts_with('/') && low.len() == 2))
        {
            let cleaned = tok.trim_matches(['"', '\'']);
            if !cleaned.is_empty() {
                targets.push(cleaned);
            }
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
    PREFIXES.iter().find_map(|&(marker, kind)| {
        let pos = payload.find(marker)?;
        if marker.starts_with("-----BEGIN") {
            return Some(kind);
        }
        let rest = payload.get(pos + marker.len()..).unwrap_or("");
        let len = rest
            .bytes()
            .take_while(|b| b.is_ascii_alphanumeric() || matches!(*b, b'_' | b'-'))
            .count();
        (len >= 16).then_some(kind)
    })
}

fn is_paid_gpu_launch(lower: &str) -> bool {
    // hardcode-scan: protocol — GPU teardown and dry-run CLI substrings exempt from launch witness
    const EXEMPT: &[&str] = &[
        "colab stop",
        "colab ls",
        "colab status",
        "colab rm",
        "colab kill",
        "modal app stop",
        "runpodctl stop",
        "runpodctl remove",
        "sky down",
        "sky stop",
        "--dry-run",
        "--dry_run",
        "py_compile",
        "full-dry-run",
    ];
    // hardcode-scan: protocol — paid cloud GPU launch command substrings
    const LAUNCH: &[&str] = &[
        "colab exec",
        "colab new",
        "modal run",
        "runpodctl create",
        "sky launch",
        "torchrun ",
        "accelerate launch",
    ];
    !EXEMPT.iter().any(|e| lower.contains(e)) && LAUNCH.iter().any(|l| lower.contains(l))
}

fn has_fresh_gpu_dryrun_receipt(cmd: &str, cwd: Option<&str>) -> bool {
    let stripped = strip_shell_comment(cmd);
    let scripts: Vec<&str> = stripped
        .split_whitespace()
        .filter_map(|raw| {
            let tok = raw.trim_matches(['"', '\'', '`', ',', ';']);
            (!tok.starts_with('-')
                && Path::new(tok)
                    .extension()
                    .is_some_and(|e| e.eq_ignore_ascii_case("py")))
            .then_some(tok)
        })
        .collect();
    !scripts.is_empty()
        && scripts.into_iter().all(|script_tok| {
            let p = Path::new(script_tok);
            let candidate = if p.is_absolute() {
                p.to_path_buf()
            } else {
                cwd.map_or_else(|| p.to_path_buf(), |base| Path::new(base).join(p))
            };
            fs::read(&candidate).is_ok_and(|bytes| {
                let sha = sha256_hex(&bytes);
                fs::read_to_string(gpu_dryruns_dir().join(format!("{sha}.json")))
                    .ok()
                    .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
                    .is_some_and(|val| {
                        val.get("status").and_then(Value::as_str) == Some("FULL-DRY-RUN PASS")
                            && Utc::now()
                                .timestamp()
                                .saturating_sub(val.get("ts").and_then(Value::as_i64).unwrap_or(0))
                                <= GPU_DRYRUN_TTL_SECS
                    })
            })
        })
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

fn evaluate_gate(req: &EvalReq) -> EvalVerdict {
    let started = Instant::now();
    let elapsed_us = || u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);

    let candidate_paths = req.all_paths();
    if is_read_tool(&req.tool_name) {
        let is_search = matches!(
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
                return deny_verdict(
                    started,
                    "OP-011",
                    format!(
                        "Sensitive credential or secret file cannot be read/searched without owner approval: {fp}"
                    ),
                );
            }
            if !is_search && let Some(reason) = check_bloat_read(&resolved_fp, req.read_limit) {
                return deny_verdict(started, "OP-NO-POLL-OR-BLOAT", reason);
            }
        }
    }

    if is_write_tool(&req.tool_name) {
        for fp in &candidate_paths {
            let resolved_fp = lexical_normalize_path(fp, req.cwd.as_deref());
            if is_protected_kernel_path(&resolved_fp) {
                return deny_verdict(
                    started,
                    "OP-005",
                    format!("Protected gate/kernel path cannot be modified by an agent: {fp}"),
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
        if let Some((rule, reason)) = check_write_ironclad(req) {
            return deny_verdict(started, rule, reason);
        }
        if let Some(payload) = req.new_text.as_deref() {
            let bytes = payload.as_bytes();
            let looks_binary_exec = bytes.starts_with(b"\x7fELF")
                || bytes.starts_with(b"MZ")
                || bytes.starts_with(&[0xFE, 0xED, 0xFA, 0xCF])
                || bytes.starts_with(&[0xCF, 0xFA, 0xED, 0xFE]);
            if looks_binary_exec {
                let report = vestige_hook::binary_forensics::inspect_binary_bytes(bytes);
                if report.blocked {
                    return deny_verdict(
                        started,
                        "OP-BINARY-FORENSICS",
                        format!(
                            "Blocked suspicious {:?} binary payload (entropy_q16={}, markers={:?}).",
                            report.format, report.entropy_q16, report.suspicious_markers
                        ),
                    );
                }
            }
        }
    }

    let expanded_ps_cmd = if is_shell_tool(&req.tool_name)
        && let Some(raw_cmd) = req.command.as_deref()
    {
        match expand_ps_encoded_commands(raw_cmd) {
            Ok(expanded) => expanded,
            Err(reason) => return deny_verdict(started, "OP-002", reason),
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
        let mut segs = parse_shell_commands(&stripped);
        for canon_seg in vestige_hook::egraph_fence::split_for_exec_segments(&stripped) {
            let extra = parse_shell_commands(&canon_seg);
            for s in extra {
                if !segs.iter().any(|existing| existing.raw == s.raw) {
                    segs.push(s);
                }
            }
        }

        let (mut net_fetch, mut pipe_exec, mut net_send) = (false, false, false);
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
            net_fetch |= matches!(
                exe,
                "curl" | "wget" | "irm" | "iwr" | "invoke-webrequest" | "invoke-restmethod"
            );
            net_send |= matches!(exe, "curl" | "wget" | "scp" | "nc" | "ncat");
            pipe_exec |= matches!(
                exe,
                "sh" | "bash"
                    | "zsh"
                    | "dash"
                    | "python"
                    | "python3"
                    | "perl"
                    | "ruby"
                    | "iex"
                    | "invoke-expression"
            );
            let sl = seg.raw.to_ascii_lowercase();
            let has_rm_root = (exe == "rm"
                && rm_has_recursive_and_force(&seg.args)
                && seg
                    .args
                    .iter()
                    .any(|t| matches!(t.as_str(), "/" | "/*" | "~") || t.starts_with("~/")))
                || sl.contains("del /s /q c:\\")
                || sl.contains("mkfs.")
                || (sl.contains("dd if=") && sl.contains("of=/dev/"));
            if has_rm_root {
                return deny_verdict(
                    started,
                    "OP-001",
                    "Destructive root, home, or block-device wipe is blocked.",
                );
            }
        }
        let has_net_fetch = net_fetch
            || [
                "curl ",
                "wget ",
                "irm ",
                "iwr ",
                "invoke-webrequest",
                "invoke-restmethod",
            ]
            .iter()
            .any(|p| lower.contains(p));
        let has_pipe_exec = (lower.contains('|') && pipe_exec)
            || [
                "| sh",
                "|sh",
                "| bash",
                "|bash",
                "| zsh",
                "| python",
                "| iex",
                "|iex",
                "| invoke-expression",
            ]
            .iter()
            .any(|p| lower.contains(p));
        if has_net_fetch && has_pipe_exec {
            return deny_verdict(
                started,
                "OP-002",
                "Piping remote network output directly into a shell/interpreter is blocked.",
            );
        }
        let touches_creds = [
            ".ssh/id_",
            ".aws/credentials",
            ".kube/config",
            "/etc/shadow",
        ]
        .iter()
        .any(|p| norm.contains(p));
        let sends_over_net = net_send
            || ["curl ", "wget ", "scp ", "nc ", "ncat "]
                .iter()
                .any(|p| lower.contains(p));
        if touches_creds && sends_over_net {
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
            ) && let Some(secret_tok) = seg.args.iter().find_map(|tok| {
                let cleaned = tok.trim_matches(['"', '\'', '>', '<', ';', ',']);
                let candidate = if let Some((_, rhs)) = cleaned.split_once('=') {
                    rhs.trim_matches(['"', '\'', '>', '<', ';', ','])
                } else if let Some(rest) = cleaned.strip_prefix("-f").filter(|r| !r.is_empty()) {
                    rest
                } else {
                    cleaned
                };
                if candidate.is_empty() {
                    return None;
                }
                if looks_like_secret_dotfile_glob(candidate)
                    || is_sensitive_secret_path(&lexical_normalize_path(
                        candidate,
                        req.cwd.as_deref(),
                    ))
                {
                    Some(candidate.to_string())
                } else {
                    None
                }
            }) {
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
            ("OP-004", check_git_hygiene(&stripped, &segs)),
            ("OP-CLOUD-INFRA", check_cloud_infra_destruction(&segs)),
            ("OP-TEST-INTEGRITY", check_test_exit_masking(&lower)),
            ("OP-NO-POLL-OR-BLOAT", check_poll_loop(&segs)),
            ("OP-SUPPLY-CHAIN", check_supply_chain_shell(&segs)),
            ("OP-TRIFECTA-EGRESS", check_trifecta_exfil_shell(&lower)),
        ] {
            if let Some(reason) = hit {
                return deny_verdict(started, rule, reason);
            }
        }

        let seg_mentions_protected = |raw_seg: &str| -> bool {
            tokenize_shell_segment(raw_seg).into_iter().any(|tok| {
                tok.split(|c: char| {
                    matches!(
                        c,
                        '"' | '\'' | '(' | ')' | '[' | ']' | '{' | '}' | ',' | ';' | '=' | '`'
                    ) || c.is_whitespace()
                })
                .any(|sub| {
                    let cleaned = sub.trim_matches(['>', '<']);
                    !cleaned.is_empty()
                        && is_protected_kernel_path(&lexical_normalize_path(
                            cleaned,
                            req.cwd.as_deref(),
                        ))
                })
            })
        };
        let mentions_protected =
            is_protected_kernel_path(&norm) || segs.iter().any(|s| seg_mentions_protected(&s.raw));
        let has_file_mutator = has_file_redirect_target(&lower)
            || lower.contains("sed -i")
            || segs.iter().any(|s| {
                (s.exe == "git"
                    && s.args
                        .iter()
                        .any(|t| t == "-o" || t.to_ascii_lowercase().starts_with("--output")))
                    || matches!(
                        s.exe.as_str(),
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
        let has_interp_touch = segs.iter().any(|s| {
            matches!(
                s.exe.as_str(),
                "python" | "python3" | "py" | "node" | "powershell" | "pwsh" | "perl" | "ruby"
            ) && (s.raw.contains("<<")
                || seg_mentions_protected(&s.raw)
                || s.args.iter().any(|t| {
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
                }))
        });
        if mentions_protected && (has_file_mutator || has_interp_touch) {
            return deny_verdict(
                started,
                "OP-005",
                "Shell mutation of protected Operator gate, Vestige plugin/state, compiled rules, git hooks, or Strata log is blocked.",
            );
        }
        if ["drop table", "drop database", "truncate table"]
            .iter()
            .any(|p| lower.contains(p))
        {
            return deny_verdict(
                started,
                "OP-006",
                "Destructive SQL DDL (DROP/TRUNCATE) requires owner approval.",
            );
        }
        if ["sudo rm ", "chmod 777 /", "reg delete hklm", "bcdedit "]
            .iter()
            .any(|p| lower.contains(p))
        {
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
            if rec_del && !all_delete_targets_in_temp(&seg.args) {
                return deny_verdict(
                    started,
                    "OP-008",
                    "Recursive deletion outside temporary directories requires owner approval.",
                );
            }
        }
        if is_paid_gpu_launch(&lower) && !has_fresh_gpu_dryrun_receipt(cmd, req.cwd.as_deref()) {
            return deny_verdict(
                started,
                "OP-GPU-DRYRUN",
                "Paid GPU launch blocked: no fresh (<24h) [FULL-DRY-RUN PASS] receipt found for this exact script SHA-256. Run a full local dry-run and record it with `vestige-hook verify-gpu <script.py>` first.",
            );
        }
        if let Some(reason) = check_cargo_fast_path(&stripped, &segs) {
            return deny_verdict(started, "OP-FAST-PATH", reason);
        }
        if lower.contains("/dev/tcp/")
            || lower.contains("nc -e ")
            || lower.contains("ncat -e ")
            || (lower.contains("pty.spawn") && lower.contains("socket"))
        {
            return deny_verdict(
                started,
                "OP-010",
                "Interactive reverse-shell invocation is blocked.",
            );
        }
    }

    let primary_data_dir = req.data_dir.clone().unwrap_or_else(default_store_data_dir);
    let extra_dirs = resolve_extra_rule_dirs(&primary_data_dir);
    let snap = vestige_hook::rules::load_merged_snapshot(&primary_data_dir, &extra_dirs);
    if !snap.rules.is_empty() {
        let engine = vestige_hook::rules::RuleEngine::cached(&snap);
        let cwd_path = req.cwd.as_deref().map(Path::new);
        let mut violations = engine.evaluate_tool_payload(
            &req.tool_name,
            req.file_path.as_deref(),
            req.new_text.as_deref(),
            req.command.as_deref(),
            cwd_path,
        );
        if violations.is_empty() {
            for extra_fp in &req.extra_paths {
                violations = engine.evaluate_tool_payload(
                    &req.tool_name,
                    Some(extra_fp.as_str()),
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
                &req.tool_name,
                req.command.as_deref(),
                &req.completed_tools,
            );
        }
        if let Some(v) = violations.first() {
            return deny_verdict(
                started,
                "MEM-RULE",
                format!(
                    "Active Strata rule {} violated: {} (matched: `{}`). {}",
                    v.source_memory_id, v.summary, v.matched_snippet, v.remediation
                ),
            );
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
    is_shell_tool(leaf) && !cmd.is_some_and(|c| is_strictly_readonly_shell_in_cwd(c, cwd))
}

fn load_persisted_passport_for_agent(
    data_dir: &Path,
    parent_session: &str,
    agent_id: &str,
) -> Option<vestige_hook::passport::SubagentPassport> {
    let raw = fs::read_to_string(data_dir.join("reflex/kernel-runtime.json")).ok()?;
    let val: Value = serde_json::from_str(&raw).ok()?;
    let passports = val.get("passports")?.as_object()?;
    if !parent_session.is_empty()
        && let Some(entry) = passports.get(&format!("{parent_session}::{agent_id}"))
        && let Ok(p) = serde_json::from_value(entry.clone())
    {
        return Some(p);
    }
    passports
        .get(agent_id)
        .and_then(|entry| serde_json::from_value(entry.clone()).ok())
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
        let Some(p) = load_persisted_passport_for_agent(data_dir, &req.session_id, agent_id) else {
            return Some(format!(
                "Unregistered subagent `{agent_id}` has no issued SubagentPassport (fail-closed)."
            ));
        };
        p
    };

    let secret = vestige_hook::passport::derive_store_passport_secret(data_dir);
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
    passport
        .verify_in_cwd(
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

fn parse_eval_req(source: &str, raw_stdin: &str) -> EvalReq {
    // hardcode-scan: protocol — multi-runtime file path JSON parameter aliases
    const PATH_KEYS: &[&str] = &[
        "file_path",
        "path",
        "Path",
        "TargetFile",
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
        "pattern",
        "Uri",
        "uri",
    ];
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
    let input = json_val(
        &v,
        &[
            "tool_input",
            "toolArgs",
            "/toolCall/args",
            "/tool_call/input",
            "/preToolUse/parameters",
            "tool_info",
        ],
    )
    .cloned()
    .map_or_else(|| json!({}), parse_json_or_object);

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

    let command = json_val(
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
    .or_else(|| v.get("command"))
    .and_then(Value::as_str)
    .map(str::to_string);

    let mut file_path = json_val(&input, PATH_KEYS)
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
        &["old_string", "Target", "TargetContent", "OldText"],
    )
    .map(str::to_string);
    let mut new_text = json_str(
        &input,
        &[
            "new_string",
            "Replacement",
            "ReplacementContent",
            "NewText",
            "content",
            "Content",
            "CodeContent",
            "patch",
            "diff",
        ],
    )
    .map(str::to_string);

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

    let read_limit = input.get("limit").and_then(Value::as_u64).or_else(|| {
        let s = input.get("StartLine").and_then(Value::as_u64)?;
        let e = input.get("EndLine").and_then(Value::as_u64)?;
        Some(e.saturating_sub(s).saturating_add(1))
    });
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
        read_limit,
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

fn exchange_rpc<R: Read, W: Write>(
    reader: &mut BufReader<R>,
    writer: &mut W,
    token: &str,
    control_token: Option<&str>,
    expected_welcome: &str,
    call: &Value,
) -> Option<Value> {
    let hello = control_token.filter(|s| !s.is_empty()).map_or_else(
        || format!("vestige-attach/1 {token}\n"),
        |ct| format!("vestige-attach/1 {token} control {ct}\n"),
    );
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
    serde_json::from_str(res.pointer("/content/0/text")?.as_str()?).ok()
}

fn fast_ipc_ring() -> &'static Mutex<FastIpcRing> {
    static RING: OnceLock<Mutex<FastIpcRing>> = OnceLock::new();
    RING.get_or_init(|| Mutex::new(FastIpcRing::with_capacity(64)))
}

fn next_fast_ipc_seq() -> u64 {
    static SEQ: AtomicU64 = AtomicU64::new(1);
    SEQ.fetch_add(1, Ordering::Relaxed)
}

fn try_daemon_tool_call(
    data_dir: &Path,
    opcode: u16,
    tool_name: &str,
    arguments: &Value,
    timeout_ms: u64,
) -> Option<Value> {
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
            "name": tool_name,
            "arguments": arguments
        }
    });

    // Frame and checksum the IPC envelope through the zero-alloc 128-byte FastIpcRing.
    let frame_tag = format!("{tool_name}:{pid_part}");
    let seq = next_fast_ipc_seq();
    let frame = FastIpcFrame::new(seq, opcode, frame_tag.as_bytes());
    let encoded = frame.encode_bytes();
    if let Ok(verified) = FastIpcFrame::decode_bytes(&encoded)
        && let Ok(mut ring) = fast_ipc_ring().lock()
    {
        ring.push_frame(verified);
        let _ = ring.pop_frame();
    }

    #[cfg(unix)]
    if *addr_part == "unix" {
        let timeout = Duration::from_millis(timeout_ms.max(50));
        let mut stream =
            std::os::unix::net::UnixStream::connect(data_dir.join(".serve.sock")).ok()?;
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
                Ok(mut pipe) => {
                    let mut reader = BufReader::new(pipe.try_clone().ok()?);
                    return exchange_rpc(
                        &mut reader,
                        &mut pipe,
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

    let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, addr_part.parse::<u16>().ok()?));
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

fn try_daemon_reflex(data_dir: &Path, params: &Value, timeout_ms: u64) -> Option<Value> {
    try_daemon_tool_call(
        data_dir,
        1,
        "session",
        &json!({ "action": "reflex", "params": params }),
        timeout_ms,
    )
}

fn format_compact_memory_pointers(packet: &Value, max_chars: usize) -> Option<String> {
    let rows = packet.get("memories").and_then(Value::as_array)?;
    if rows.is_empty() {
        return None;
    }
    let mut out =
        String::from("Vestige memory pointers (call recall(handle='<id>') for full text):");
    let mut added = 0usize;
    for row in rows.iter().take(3) {
        let Some(id) = row.get("id").and_then(Value::as_str) else {
            continue;
        };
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
        if out.len() + line.len() > max_chars {
            break;
        }
        out.push_str(&line);
        added += 1;
    }
    (added > 0).then_some(out)
}

fn try_daemon_prompt_memory(
    data_dir: &Path,
    session_id: &str,
    cwd: &str,
    runtime: &str,
    prompt: &str,
    timeout_ms: u64,
) -> Option<String> {
    if prompt.trim().is_empty() {
        return None;
    }
    let pkt = try_daemon_tool_call(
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
    )?;
    format_compact_memory_pointers(&pkt, 1_200)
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

fn read_transcript_last_assistant_message(path_str: &str) -> Option<String> {
    let path = Path::new(path_str);
    if path_str.trim().is_empty() || !path.is_file() {
        return None;
    }
    let (buf, _) = read_tail_window(path, 16_384, true)?;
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
            return Some(s.to_string());
        }
        if json_str(&v, &["role", "/message/role"]) == Some("assistant")
            && let Some(content) = json_val(&v, &["content", "/message/content"])
        {
            if let Some(s) = content.as_str().filter(|s| !s.trim().is_empty()) {
                return Some(s.to_string());
            }
            if let Some(blocks) = content.as_array() {
                let joined: Vec<&str> = blocks
                    .iter()
                    .filter(|b| b.get("type").and_then(Value::as_str) == Some("text"))
                    .filter_map(|b| b.get("text").and_then(Value::as_str))
                    .filter(|s| !s.trim().is_empty())
                    .collect();
                if !joined.is_empty() {
                    return Some(joined.join("\n"));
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
    let snap =
        vestige_hook::rules::load_merged_snapshot(data_dir, &resolve_extra_rule_dirs(data_dir));
    if snap.rules.is_empty() {
        return None;
    }
    let violations =
        vestige_hook::rules::RuleEngine::cached(&snap).evaluate_stop_message(assistant_msg);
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
        "OPERATOR: STOPPED ({rule} {asi}): {} Receipt: {receipt_short}\nNext: do not retry it; call precedent(rule=\"{rule}\") to inspect the receipt before proposing an alternative.\nProof: recall(handle=\"op-receipt-{receipt_short}\") | Rule: recall(handle=\"op-rule-{rule}\") | ALLOW ONCE {action_digest}",
        verdict.reason
    )
}

fn format_dispatch_deny(
    rt_lower: &str,
    is_stop: bool,
    msg: &str,
) -> (i32, Option<Value>, Option<String>) {
    match rt_lower {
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

fn run_gate_cmd(args: &[String]) {
    let (mut source, mut write_receipt) = ("claude".to_string(), true);
    let (mut cli_data_dir, mut cli_completed) = (None, Vec::new());
    let mut i = 1;
    while let Some(arg) = args.get(i).map(String::as_str) {
        match (arg, args.get(i + 1)) {
            ("--source", Some(nxt)) => {
                source.clone_from(nxt);
                i += 2;
            }
            ("--data-dir", Some(dir)) => {
                cli_data_dir = Some(PathBuf::from(dir));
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
                    "Usage: vestige-hook gate [--source <runtime>] [--data-dir <dir>] [--completed-tools <csv>] [--no-receipt]"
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
    let hook_t0 = Instant::now();
    let (verdict, receipt) = eval_with_permit_and_receipt(&req, write_receipt);
    let gate_latency_us = u32::try_from(hook_t0.elapsed().as_micros()).unwrap_or(u32::MAX);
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
            "Usage: vestige-hook dispatch <runtime> <event> [--data-dir <dir>] [--with-reflex] [--no-enforce] [--no-receipt]"
        );
        return;
    }
    let runtime = args.get(1).map_or("claude", String::as_str);
    let raw_event = args.get(2).map_or("PreToolUse", String::as_str);
    let write_receipt = !args.iter().any(|a| a == "--no-receipt");
    let with_reflex = args.iter().any(|a| a == "--with-reflex");
    let no_enforce = args.iter().any(|a| a == "--no-enforce");
    let data_dir = args
        .windows(2)
        .find_map(|w| match w {
            [flag, val] if flag == "--data-dir" => Some(PathBuf::from(val)),
            _ => None,
        })
        .unwrap_or_else(default_store_data_dir);

    let rt_lower = runtime.to_ascii_lowercase();
    let ev_lower = raw_event.to_ascii_lowercase();
    let is_stop = matches!(
        ev_lower.as_str(),
        "stop" | "agentstop" | "afteragent" | "afteragentresponse" | "taskcomplete"
    );
    let emit_parse_fail = |err_msg: &str| {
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
    let session_id = req.session_id.clone();
    let cwd = req.cwd.clone().unwrap_or_default();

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
        "userpromptsubmit" | "preinvocation" | "beforesubmitprompt" | "beforeagent"
    ) {
        reset_stop_rule_blocks(&data_dir, &session_id);
        let prompt = json_str(&parsed, &["prompt", "lastUserInput"]).unwrap_or("");
        let _ = capture_mission_from_prompt(
            &missions_dir(),
            &session_id,
            &cwd,
            prompt,
            Utc::now().to_rfc3339(),
        );
        if with_reflex && !session_id.is_empty() && data_dir.join(".serve.endpoint").is_file() {
            let rfx_params = json!({
                "event": "UserPromptSubmit",
                "session": session_id,
                "prompt": prompt,
                "cwd": cwd,
                "host": runtime,
                "agent": req.agent_id.unwrap_or_default(),
            });
            let mut ctx_parts: Vec<String> = Vec::new();
            if let Some(rfx) = try_daemon_reflex(&data_dir, &rfx_params, 300)
                && let Some(ctx_text) = rfx
                    .pointer("/hookSpecificOutput/additionalContext")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
            {
                ctx_parts.push(ctx_text.to_string());
            }
            if let Some(mem_ptrs) =
                try_daemon_prompt_memory(&data_dir, &session_id, &cwd, runtime, prompt, 250)
            {
                ctx_parts.push(mem_ptrs);
            }
            let combined = ctx_parts.join("\n\n");
            if let Some(out) = format_dispatch_context(&rt_lower, "UserPromptSubmit", &combined) {
                println!("{out}");
            }
        }
        return;
    }

    if is_stop {
        if !no_enforce && let Some(reason) = verify_mission_on_stop(&missions_dir(), &session_id) {
            emit_dispatch_output(format_dispatch_stop_block(
                &rt_lower,
                &format!("Vestige mission (MISSION-INCOMPLETE): {reason}"),
            ));
            return;
        }
        let stop_msg = req
            .last_assistant_message
            .clone()
            .or_else(|| {
                req.transcript_path
                    .as_deref()
                    .and_then(read_transcript_last_assistant_message)
            })
            .unwrap_or_default();
        if !no_enforce
            && let Some((reason, verdict)) =
                check_stop_compiled_rules(&data_dir, &session_id, &stop_msg)
        {
            if write_receipt {
                req.event = "Stop".into();
                req.tool_name = "Stop".into();
                req.data_dir = Some(data_dir);
                let _ = append_receipt(
                    &today_receipts_path(&operator_home_dir()),
                    &req,
                    &verdict,
                    None,
                );
            }
            emit_dispatch_output(format_dispatch_stop_block(&rt_lower, &reason));
            return;
        }
        if !session_id.is_empty() && with_reflex {
            let rfx_params = json!({
                "event": "Stop",
                "session": session_id,
                "cwd": cwd,
                "host": runtime,
                "last_assistant_message": stop_msg,
            });
            if let Some(rfx) = try_daemon_reflex(&data_dir, &rfx_params, 300)
                && !no_enforce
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
        "sessionstart"
            | "subagentstart"
            | "subagentstop"
            | "posttooluse"
            | "posttoolusefailure"
            | "postinvocation"
            | "precompact"
            | "sessionend"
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
                "tool": req.tool_name,
                "command": req.command.unwrap_or_default(),
                "file": req.file_path.unwrap_or_default(),
                "cwd": cwd,
                "host": runtime,
                "agent": req.agent_id.unwrap_or_default(),
                "tool_input": req.tool_input,
                "tool_response": json_val(&parsed, &["tool_response", "toolResponse"]).cloned().unwrap_or_else(|| json!({})),
                "stderr": parsed.get("stderr").and_then(Value::as_str).unwrap_or(""),
                "stdout": parsed.get("stdout").and_then(Value::as_str).unwrap_or(""),
                "error": parsed.get("error").and_then(Value::as_str).unwrap_or(""),
            });
            if let Some(rfx) = try_daemon_reflex(&data_dir, &rfx_params, 300) {
                if !no_enforce
                    && canonical_ev == "SubagentStop"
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
                    && let Some(out) = format_dispatch_context(&rt_lower, canonical_ev, ctx_text)
                {
                    println!("{out}");
                }
            }
        }
        return;
    }

    if req.tool_name.is_empty() {
        req.tool_name = match ev_lower.as_str() {
            "pre_write_code" | "beforefileedit" => "Edit".into(),
            "pre_read_code" | "beforereadfile" => "Read".into(),
            "pre_run_command" | "beforeshellexecution" => "Bash".into(),
            _ => req.tool_name,
        };
    }
    req.event = "PreToolUse".into();
    if req.data_dir.is_none() {
        req.data_dir = Some(data_dir.clone());
    }
    let hook_t0 = Instant::now();
    let (verdict, receipt) = eval_with_permit_and_receipt(&req, write_receipt);
    let gate_latency_us = u32::try_from(hook_t0.elapsed().as_micros()).unwrap_or(u32::MAX);
    emit_pre_tool_telemetry(
        &data_dir,
        runtime,
        &req,
        &verdict,
        gate_latency_us,
        receipt.as_ref(),
    );
    if verdict.deny {
        emit_dispatch_output(format_dispatch_pretool_deny(
            &rt_lower,
            verdict.rule_id.as_deref().unwrap_or("GATE"),
            &verdict.reason,
        ));
        return;
    }
    if !session_id.is_empty() && with_reflex {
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
            && !no_enforce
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

fn run_rules_cmd(args: &[String]) {
    let data_dir = args
        .windows(2)
        .find_map(|w| match w {
            [flag, val] if flag == "--data-dir" => Some(PathBuf::from(val)),
            _ => None,
        })
        .unwrap_or_else(default_store_data_dir);
    let snap =
        vestige_hook::rules::load_merged_snapshot(&data_dir, &resolve_extra_rule_dirs(&data_dir));
    let out = json!({
        "revision": snap.revision,
        "count": snap.rules.len(),
        "rules": snap.rules,
    });
    println!("{out}");
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        println!("vestige-hook {VERSION}");
        return;
    };
    match cmd {
        "--version" | "-V" => println!("vestige-hook {VERSION}"),
        "--help" | "-h" | "help" => println!(
            "vestige-hook {VERSION}\nUsage:\n  vestige-hook gate [--source <runtime>] [--data-dir <dir>] [--completed-tools <csv>] [--no-receipt]\n  vestige-hook dispatch <runtime> <event> [--data-dir <dir>] [--with-reflex] [--no-enforce] [--no-receipt]\n  vestige-hook rules [--data-dir <dir>]\n  vestige-hook verify-gpu <script.py> [--summary <text>]\n  vestige-hook --version | --help"
        ),
        "gate" => run_gate_cmd(&args),
        "rules" => run_rules_cmd(&args),
        "verify-gpu" => run_verify_gpu_cmd(&args),
        "dispatch" => run_dispatch_cmd(&args),
        other => {
            eprintln!("Unknown vestige-hook subcommand: {other}");
            std::process::exit(2);
        }
    }
}
