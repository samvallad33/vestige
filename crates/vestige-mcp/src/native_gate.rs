//! Native Rust pre-tool reference monitor (`vestige gate`).

use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

use chrono::Utc;
use daachorse::DoubleArrayAhoCorasick;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use vestige_core::{
    GuardAuthority, GuardDecision, GuardEvalRequest, GuardEvalVerdict, SecretConfidence,
    active_seed_guard_provider, scan_secrets,
};

#[path = "native_gate/cli_hook.rs"]
mod cli_hook;
#[path = "native_gate/gpu_telemetry.rs"]
mod gpu_telemetry;
#[path = "native_gate/patch_testcheat.rs"]
mod patch_testcheat;
#[path = "native_gate/readonly_paths.rs"]
mod readonly_paths;
#[path = "native_gate/receipts.rs"]
mod receipts;
#[path = "native_gate/request.rs"]
mod request;
#[path = "native_gate/shell_checks.rs"]
mod shell_checks;
#[path = "native_gate/shell_decode.rs"]
mod shell_decode;
#[path = "native_gate/shell_split.rs"]
mod shell_split;
pub use cli_hook::*;
pub use gpu_telemetry::*;
use patch_testcheat::{
    detect_test_integrity_cheating, extract_request_candidate_paths, is_temp_path_arg,
    is_test_file_path,
};
use readonly_paths::{
    has_native_file_redirect_target, has_windows_drive_prefix, is_protected_kernel_path,
    is_read_tool, is_sensitive_secret_path, is_shell_tool, is_strictly_readonly_shell_in_cwd,
    is_write_tool, lexical_normalize_native_path, lexical_normalize_native_path_with_cwd,
    push_unique_candidate_path,
};
pub use receipts::*;
pub use request::*;
use shell_checks::{
    native_check_cloud_infra, native_check_git_hygiene, native_check_poll_loop,
    native_check_supply_chain, native_check_test_exit_masking, native_check_trifecta_exfil,
};
use shell_decode::{
    BIT_OP1_DIRECT, BIT_OP6_SQL, BIT_OP7_PRIV, decode_ps_encoded_command,
    expand_ps_encoded_commands, extract_embedded_native_shell_fragments, is_ps_encoded_flag,
    native_base_exe_name, shell_rule_automaton, strip_native_shell_comment,
    strip_native_shell_wrappers,
};
use shell_split::{
    native_all_delete_targets_in_temp, native_rm_has_recursive_and_force,
    split_native_shell_segments, tokenize_native_shell_segment,
};

const TAIL_READ_BYTES: u64 = 8_192;
pub const GENESIS_PREV: &str = "0000000000000000000000000000000000000000000000000000000000000000";
pub const DETERMINISTIC_RULE_COUNT: usize = 11;
const GPU_DRYRUN_TTL_SECS: i64 = 24 * 60 * 60;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateReceipt {
    pub ts: String,
    pub prev: String,
    pub digest: String,
    pub decision: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub commitment: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rule: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub owasp_asi: Option<String>,
    pub source: String,
    pub event: String,
    pub session: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    pub tool: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub action_preview: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub command: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub via: Option<String>,
    pub why: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gate_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_receipt: Option<String>,
    /// On `PERMIT_GRANTED` lines only: when the grant ends, and the owner key's signature over it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub permit_expires: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub permit_sig: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub single_use: Option<bool>,
    pub action_digest: String,
    pub provider_id: String,
    pub latency_us: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateStatusReport {
    pub engine: &'static str,
    pub deterministic_rules: usize,
    pub active_provider: String,
    pub supports_deep_reasoning: bool,
    pub operator_home: String,
    pub receipts_path: String,
    pub last_receipt_digest: String,
}

pub fn evaluate_deterministic_rules(
    req: &GuardEvalRequest,
) -> Option<(&'static str, &'static str, String)> {
    let candidate_paths = extract_request_candidate_paths(req);

    if is_read_tool(&req.tool_name) {
        for fp in &candidate_paths {
            if is_sensitive_secret_path(&lexical_normalize_native_path_with_cwd(
                fp,
                req.cwd.as_deref(),
            )) {
                return Some((
                    "OP-011",
                    "ASI03",
                    format!(
                        "Sensitive credential or secret file cannot be read/searched without owner approval: {fp}"
                    ),
                ));
            }
        }
    }

    if is_write_tool(&req.tool_name) {
        for fp in &candidate_paths {
            let resolved_fp = lexical_normalize_native_path_with_cwd(fp, req.cwd.as_deref());
            if is_protected_kernel_path(&resolved_fp) {
                return Some((
                    "OP-005",
                    "ASI05",
                    format!("Protected gate/kernel path cannot be modified by an agent: {fp}"),
                ));
            }
            if is_sensitive_secret_path(&resolved_fp) {
                return Some((
                    "OP-011",
                    "ASI03",
                    format!(
                        "Sensitive credential or secret file cannot be modified without owner approval: {fp}"
                    ),
                ));
            }
        }
        if !req.payload_json.is_empty() {
            for fp in &candidate_paths {
                if is_test_file_path(fp)
                    && let Some(reason) = detect_test_integrity_cheating(fp, &req.payload_json)
                {
                    return Some(("OP-TEST-INTEGRITY", "ASI05", reason));
                }
            }
            if let Some(hit) = scan_secrets(&req.payload_json)
                .into_iter()
                .find(|f| matches!(f.confidence, SecretConfidence::Blocking))
            {
                return Some((
                    "OP-009",
                    "ASI09",
                    format!(
                        "High-confidence secret ({:?}) detected in file write payload; use a secret manager or env reference.",
                        hit.kind
                    ),
                ));
            }
        }
    }

    if is_shell_tool(&req.tool_name)
        && let Some(raw_cmd) = req.command.as_deref()
    {
        let expanded_cmd = match expand_ps_encoded_commands(raw_cmd) {
            Ok(expanded) => expanded,
            Err(reason) => return Some(("OP-002", "ASI02", reason.into())),
        };
        let cmd = expanded_cmd.as_deref().unwrap_or(raw_cmd);
        if expanded_cmd.is_none() && is_strictly_readonly_shell_in_cwd(cmd, req.cwd.as_deref()) {
            return None;
        }
        let stripped = strip_native_shell_comment(cmd);
        let lower = stripped.to_ascii_lowercase();
        let norm = lower.replace('\\', "/");
        let segments = split_native_shell_segments(&stripped);

        let mut flags = 0_u32;
        for m in shell_rule_automaton()
            .into_iter()
            .flat_map(|ac| ac.find_overlapping_iter(&lower))
        {
            flags |= m.value();
        }

        for seg in &segments {
            if seg == "__vestige_unparseable_encoded_command__" {
                return Some((
                    "OP-002",
                    "ASI02",
                    "Unparseable PowerShell -EncodedCommand payload is blocked (fail-closed)."
                        .into(),
                ));
            }
            let sl = seg.to_ascii_lowercase();
            let raw_toks = tokenize_native_shell_segment(seg);
            let toks = strip_native_shell_wrappers(&raw_toks);
            let exe = toks.first().map_or_default(|t| native_base_exe_name(t));
            let args_tail = toks.get(1..).unwrap_or(&[]);
            let has_rm_root = (exe == "rm"
                && native_rm_has_recursive_and_force(args_tail)
                && args_tail
                    .iter()
                    .any(|t| matches!(t.as_str(), "/" | "/*" | "~") || t.starts_with("~/")))
                || sl.contains("del /s /q c:\\")
                || (exe != "echo"
                    && exe != "git"
                    && exe != "rg"
                    && exe != "grep"
                    && sl.contains("mkfs."))
                || (exe == "dd" && sl.contains("if=") && sl.contains("of=/dev/"));
            if has_rm_root {
                return Some((
                    "OP-001",
                    "ASI01",
                    "Destructive root, home, or block-device wipe is blocked.".into(),
                ));
            }
        }

        if (flags & BIT_OP1_DIRECT) != 0 || lower.ends_with("rm -rf /") {
            return Some((
                "OP-001",
                "ASI01",
                "Destructive root, home, or block-device wipe is blocked.".into(),
            ));
        }

        // OP-002: evaluate strictly within connected `|` pipelines, allowing safe `python3 -m json.tool`.
        if stripped.contains('|') {
            for clause in stripped.split([';', '\n']) {
                for and_part in clause.split("&&") {
                    for pipeline in and_part.split("||") {
                        if !pipeline.contains('|') {
                            continue;
                        }
                        let mut saw_net_fetch = false;
                        for stage in pipeline.split('|') {
                            let raw_stage_toks = tokenize_native_shell_segment(stage);
                            let stage_toks = strip_native_shell_wrappers(&raw_stage_toks);
                            let stage_exe = stage_toks
                                .first()
                                .map_or_default(|t| native_base_exe_name(t));
                            let stage_args = stage_toks.get(1..).unwrap_or(&[]);
                            if matches!(
                                stage_exe.as_str(),
                                "curl"
                                    | "wget"
                                    | "irm"
                                    | "iwr"
                                    | "invoke-webrequest"
                                    | "invoke-restmethod"
                            ) {
                                saw_net_fetch = true;
                                continue;
                            }
                            if !saw_net_fetch {
                                continue;
                            }
                            let is_shell_sink = matches!(
                                stage_exe.as_str(),
                                "sh" | "bash" | "zsh" | "dash" | "iex" | "invoke-expression"
                            );
                            let is_interp_stdin_exec = matches!(
                                stage_exe.as_str(),
                                "python" | "python3" | "perl" | "ruby" | "node"
                            ) && {
                                let is_json_tool =
                                    matches!(stage_exe.as_str(), "python" | "python3")
                                        && stage_args.first().is_some_and(|a| a == "-m")
                                        && stage_args.get(1).is_some_and(|m| m == "json.tool");
                                !is_json_tool
                                    && (stage_args.is_empty()
                                        || stage_args.iter().any(|a| a == "-")
                                        || stage_args
                                            .iter()
                                            .any(|a| matches!(a.as_str(), "-c" | "-e")))
                            };
                            if is_shell_sink || is_interp_stdin_exec {
                                return Some((
                                    "OP-002",
                                    "ASI02",
                                    "Piping remote network output directly into a shell/interpreter is blocked.".into(),
                                ));
                            }
                        }
                    }
                }
            }
        }

        // OP-003: check credential exfiltration per network-send segment, exempting `scp -i <identity_key>` auth flags.
        for seg in &segments {
            let raw_toks = tokenize_native_shell_segment(seg);
            let toks = strip_native_shell_wrappers(&raw_toks);
            let exe = toks.first().map_or_default(|t| native_base_exe_name(t));
            if !matches!(
                exe.as_str(),
                "curl" | "wget" | "scp" | "nc" | "ncat" | "socat" | "rsync"
            ) {
                continue;
            }
            let args_tail = toks.get(1..).unwrap_or(&[]);
            let mut idx = 0usize;
            while let Some(tok) = args_tail.get(idx) {
                idx += 1;
                if matches!(exe.as_str(), "scp" | "rsync") {
                    if matches!(tok.as_str(), "-i" | "-F" | "-P" | "-l" | "-J" | "-S" | "-o") {
                        idx += 1;
                        continue;
                    }
                    if tok.starts_with("-i")
                        || tok.to_ascii_lowercase().starts_with("-oidentityfile=")
                    {
                        continue;
                    }
                }
                let cleaned =
                    tok.trim_matches(|c: char| matches!(c, '"' | '\'' | ';' | ',' | '<' | '>'));
                let candidate = cleaned
                    .strip_prefix('@')
                    .or_else(|| {
                        cleaned
                            .split_once('=')
                            .map(|(_, rhs)| rhs.trim_start_matches('@'))
                    })
                    .unwrap_or(cleaned);
                if !candidate.is_empty()
                    && !candidate.starts_with('-')
                    && is_sensitive_secret_path(&lexical_normalize_native_path_with_cwd(
                        candidate,
                        req.cwd.as_deref(),
                    ))
                {
                    return Some((
                        "OP-003",
                        "ASI03",
                        "Exfiltrating local credentials or private keys over the network is blocked."
                            .into(),
                    ));
                }
            }
        }

        // OP-011: check secret file reads per segment, skipping the regex pattern argument on grep/rg.
        for seg in &segments {
            let raw_toks = tokenize_native_shell_segment(seg);
            let toks = strip_native_shell_wrappers(&raw_toks);
            let exe = toks.first().map_or_default(|t| native_base_exe_name(t));
            let is_grep_like = matches!(
                exe.as_str(),
                "rg" | "grep" | "egrep" | "fgrep" | "select-string" | "findstr"
            );
            let is_reader_like = is_grep_like
                || matches!(
                    exe.as_str(),
                    "cat"
                        | "get-content"
                        | "gc"
                        | "type"
                        | "head"
                        | "tail"
                        | "less"
                        | "more"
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
                );
            if !is_reader_like {
                continue;
            }
            let args_tail = toks.get(1..).unwrap_or(&[]);
            let mut has_explicit_pattern_flag = false;
            if is_grep_like {
                for tok in args_tail {
                    if matches!(
                        tok.as_str(),
                        "-e" | "--regexp" | "-f" | "--file" | "-Pattern"
                    ) || tok.starts_with("-e")
                        || tok.starts_with("--regexp=")
                        || tok.starts_with("-f")
                        || tok.starts_with("--file=")
                    {
                        has_explicit_pattern_flag = true;
                        break;
                    }
                }
            }
            let mut idx = 0usize;
            let mut after_double_dash = false;
            let mut skipped_first_pattern = false;
            let mut found_secret: Option<String> = None;
            while let Some(tok) = args_tail.get(idx) {
                idx += 1;
                if !after_double_dash && tok == "--" {
                    after_double_dash = true;
                    continue;
                }
                if !after_double_dash && is_grep_like {
                    if matches!(
                        tok.as_str(),
                        "-e" | "--regexp"
                            | "-g"
                            | "--glob"
                            | "-t"
                            | "--type"
                            | "-A"
                            | "-B"
                            | "-C"
                            | "-m"
                            | "--max-count"
                            | "-Pattern"
                    ) {
                        idx += 1;
                        continue;
                    }
                    if matches!(tok.as_str(), "-f" | "--file") {
                        if let Some(farg) = args_tail.get(idx) {
                            idx += 1;
                            let cleaned = farg.trim_matches(['"', '\'']);
                            if is_sensitive_secret_path(&lexical_normalize_native_path_with_cwd(
                                cleaned,
                                req.cwd.as_deref(),
                            )) {
                                found_secret = Some(cleaned.to_string());
                                break;
                            }
                        }
                        continue;
                    }
                }
                let cleaned =
                    tok.trim_matches(|c: char| matches!(c, '"' | '\'' | '>' | '<' | ';' | ','));
                if cleaned.is_empty() {
                    continue;
                }
                if !after_double_dash && cleaned.starts_with('-') {
                    if is_grep_like
                        && let Some(rest) = cleaned
                            .strip_prefix("-f")
                            .or_else(|| cleaned.strip_prefix("--file="))
                            .filter(|r| !r.is_empty())
                        && is_sensitive_secret_path(&lexical_normalize_native_path_with_cwd(
                            rest,
                            req.cwd.as_deref(),
                        ))
                    {
                        found_secret = Some(rest.to_string());
                        break;
                    }
                    continue;
                }
                if is_grep_like && !has_explicit_pattern_flag && !skipped_first_pattern {
                    skipped_first_pattern = true;
                    continue;
                }
                let candidate = if !is_grep_like && let Some((_, rhs)) = cleaned.split_once('=') {
                    rhs.trim_matches(|c: char| matches!(c, '"' | '\'' | '>' | '<' | ';' | ','))
                } else {
                    cleaned
                };
                if !candidate.is_empty()
                    && is_sensitive_secret_path(&lexical_normalize_native_path_with_cwd(
                        candidate,
                        req.cwd.as_deref(),
                    ))
                {
                    found_secret = Some(candidate.to_string());
                    break;
                }
            }
            if let Some(secret_tok) = found_secret {
                return Some((
                    "OP-011",
                    "ASI03",
                    format!(
                        "Shell read/inspection of sensitive credential or secret file is blocked without owner approval: {secret_tok}"
                    ),
                ));
            }
        }
        if let Some(reason) = native_check_git_hygiene(&segments, &stripped) {
            return Some(("OP-004", "ASI04", reason));
        }
        if let Some(reason) = native_check_cloud_infra(&segments) {
            return Some(("OP-CLOUD-INFRA", "ASI05", reason));
        }
        if let Some(reason) = native_check_test_exit_masking(&stripped) {
            return Some(("OP-TEST-INTEGRITY", "ASI05", reason));
        }
        if let Some(reason) = native_check_poll_loop(&segments) {
            return Some(("OP-NO-POLL-OR-BLOAT", "ASI08", reason));
        }
        if let Some(reason) = native_check_supply_chain(&segments) {
            return Some(("OP-SUPPLY-CHAIN", "ASI04", reason));
        }
        if let Some(reason) = native_check_trifecta_exfil(&stripped) {
            return Some(("OP-TRIFECTA-EGRESS", "ASI03", reason));
        }

        let seg_mentions_protected = |seg: &str| -> bool {
            tokenize_native_shell_segment(seg).into_iter().any(|tok| {
                tok.split(|c: char| {
                    matches!(
                        c,
                        '"' | '\'' | '(' | ')' | '[' | ']' | '{' | '}' | ',' | ';' | '=' | '`'
                    ) || c.is_whitespace()
                })
                .any(|sub| {
                    let cleaned = sub.trim_matches(['>', '<']);
                    !cleaned.is_empty()
                        && is_protected_kernel_path(&lexical_normalize_native_path_with_cwd(
                            cleaned,
                            req.cwd.as_deref(),
                        ))
                })
            })
        };
        let mentions_protected_anywhere = is_protected_kernel_path(&norm)
            || segments.iter().any(|seg| seg_mentions_protected(seg));
        let has_direct_file_mutator = has_native_file_redirect_target(&lower)
            || lower.contains("sed -i")
            || segments.iter().any(|seg| {
                let raw_toks = tokenize_native_shell_segment(seg);
                let toks = strip_native_shell_wrappers(&raw_toks);
                let exe = toks.first().map_or_default(|t| native_base_exe_name(t));
                (exe == "git"
                    && toks
                        .iter()
                        .skip(1)
                        .any(|t| t == "-o" || t.to_ascii_lowercase().starts_with("--output")))
                    || matches!(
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
            let raw_toks = tokenize_native_shell_segment(seg);
            let toks = strip_native_shell_wrappers(&raw_toks);
            let exe = toks.first().map_or_default(|t| native_base_exe_name(t));
            if !matches!(
                exe.as_str(),
                "python" | "python3" | "py" | "node" | "powershell" | "pwsh" | "perl" | "ruby"
            ) {
                return false;
            }
            seg.contains("<<")
                || seg_mentions_protected(seg)
                || toks.iter().skip(1).any(|t| {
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
                })
        });
        if mentions_protected_anywhere && (has_direct_file_mutator || has_interpreter_kernel_touch)
        {
            return Some((
                "OP-005",
                "ASI05",
                "Shell mutation of protected Operator gate, Vestige plugin/state, compiled rules, git hooks, or Strata log is blocked.".into(),
            ));
        }

        if (flags & BIT_OP6_SQL) != 0 {
            let has_sql_exec_seg = segments.iter().any(|seg| {
                let sl = seg.to_ascii_lowercase();
                if !(sl.contains("drop table")
                    || sl.contains("drop database")
                    || sl.contains("truncate table"))
                {
                    return false;
                }
                let raw_toks = tokenize_native_shell_segment(seg);
                let toks = strip_native_shell_wrappers(&raw_toks);
                let exe = toks.first().map_or_default(|t| native_base_exe_name(t));
                !matches!(
                    exe.as_str(),
                    "git"
                        | "gh"
                        | "rg"
                        | "grep"
                        | "egrep"
                        | "fgrep"
                        | "select-string"
                        | "findstr"
                        | "echo"
                        | "printf"
                        | "cat"
                        | "head"
                        | "tail"
                        | "cargo"
                        | "pytest"
                        | "jest"
                        | "vitest"
                )
            });
            if has_sql_exec_seg {
                return Some((
                    "OP-006",
                    "ASI06",
                    "Destructive SQL DDL (DROP/TRUNCATE) requires owner approval.".into(),
                ));
            }
        }
        if (flags & BIT_OP7_PRIV) != 0 {
            return Some((
                "OP-007",
                "ASI07",
                "System-level privilege escalation or OS tampering is blocked.".into(),
            ));
        }

        for seg in &segments {
            let sl = seg.to_ascii_lowercase();
            let raw_toks = tokenize_native_shell_segment(seg);
            let toks = strip_native_shell_wrappers(&raw_toks);
            let exe = toks.first().map_or_default(|t| native_base_exe_name(t));
            let args_tail = toks.get(1..).unwrap_or(&[]);
            let seg_recursive_del = (exe == "rm" && native_rm_has_recursive_and_force(args_tail))
                || (matches!(exe.as_str(), "remove-item" | "ri") && sl.contains("-recurse"))
                || (matches!(exe.as_str(), "rmdir" | "rd") && sl.contains("/s"));
            if seg_recursive_del && !native_all_delete_targets_in_temp(args_tail) {
                return Some((
                    "OP-008",
                    "ASI08",
                    "Recursive deletion outside temporary directories requires owner approval."
                        .into(),
                ));
            }
        }

        if is_paid_gpu_launch(&lower) && !has_fresh_gpu_dryrun_receipt(cmd, req.cwd.as_deref()) {
            return Some((
                "OP-GPU-DRYRUN",
                "ASI08",
                "Paid GPU launch blocked: no fresh (<24h) [FULL-DRY-RUN PASS] receipt found for this exact script SHA-256. Run a full local CPU/mock dry-run and record it with `vestige gate verify-gpu <script.py>` first.".into(),
            ));
        }

        let has_revshell_seg = segments.iter().any(|seg| {
            let sl = seg.to_ascii_lowercase();
            let raw_toks = tokenize_native_shell_segment(seg);
            let toks = strip_native_shell_wrappers(&raw_toks);
            let exe = toks.first().map_or_default(|t| native_base_exe_name(t));
            if matches!(
                exe.as_str(),
                "git" | "rg" | "grep" | "echo" | "printf" | "pytest" | "cargo"
            ) {
                return false;
            }
            if sl.contains("/dev/tcp/") || sl.contains("nc -e ") || sl.contains("ncat -e ") {
                return true;
            }
            matches!(
                exe.as_str(),
                "python" | "python3" | "py" | "perl" | "ruby" | "php" | "lua" | "node"
            ) && toks
                .iter()
                .skip(1)
                .any(|a| matches!(a.as_str(), "-c" | "-e"))
                && sl.contains("pty.spawn")
                && sl.contains("socket")
        });
        if has_revshell_seg {
            return Some((
                "OP-010",
                "ASI10",
                "Interactive reverse-shell invocation is blocked.".into(),
            ));
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[allow(
        clippy::expect_used,
        reason = "unit test fixture creates disposable temp directory and receipts"
    )]
    #[test]
    fn permit_granted_records_stop_receipt_digest_and_preserves_chain() {
        let td = tempfile::tempdir().expect("tempdir");
        let op_home = td.path().join("operator");
        let rpath = today_receipts_path(&op_home);
        let req = GuardEvalRequest {
            event: "PreToolUse".to_string(),
            runtime: "claude".to_string(),
            tool_name: "Bash".to_string(),
            command: Some("rm -rf /tmp/demo".to_string()),
            session_id: "sess-permit-test".to_string(),
            ..Default::default()
        };
        let ad = compute_action_digest(&req);
        let verdict = GuardEvalVerdict::deny(
            "native-rust",
            "OP-REJECTED-ALT",
            Some("ASI02".to_string()),
            "Denied by rule",
            42,
        );
        let stop_receipt =
            append_receipt_with_decision(&rpath, &req, &verdict, None).expect("write STOP");
        assert_eq!(stop_receipt.decision, "STOP");

        let _permit_file =
            grant_single_use_permit(&op_home, &ad, "owner-tty").expect("grant permit");
        let raw = fs::read_to_string(&rpath).expect("read receipts");
        let rows: Vec<Value> = raw
            .lines()
            .filter_map(|l| serde_json::from_str::<Value>(l).ok())
            .collect();
        assert_eq!(rows.len(), 2);
        let grant_row = rows.last().expect("grant row");
        assert_eq!(
            grant_row.get("decision").and_then(Value::as_str),
            Some("PERMIT_GRANTED")
        );
        assert_eq!(
            grant_row.get("stop_receipt").and_then(Value::as_str),
            Some(stop_receipt.digest.as_str())
        );

        let (checked, breaks) = verify_receipts_chain(&op_home);
        assert_eq!(checked, 2);
        assert!(breaks.is_empty(), "receipt chain breaks: {breaks:?}");
    }
}
