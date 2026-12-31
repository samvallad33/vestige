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
use vestige_hook::rules::UnreadableRegistry;

#[path = "main/anti_fake_green.rs"]
mod anti_fake_green;
#[path = "main/anti_persist.rs"]
mod anti_persist;
#[path = "main/ast_checks.rs"]
mod ast_checks;
#[path = "main/bloat_and_loops.rs"]
mod bloat_and_loops;
#[path = "main/cmd_expand.rs"]
mod cmd_expand;
#[path = "main/daemon_rpc.rs"]
mod daemon_rpc;
#[path = "main/daemon_start.rs"]
mod daemon_start;
#[path = "main/embedded.rs"]
mod embedded;
#[path = "main/gate_cli.rs"]
mod gate_cli;
#[path = "main/git_discipline.rs"]
mod git_discipline;
#[path = "main/git_hygiene.rs"]
mod git_hygiene;
#[path = "main/heredoc.rs"]
mod heredoc;
#[path = "main/infra_supply.rs"]
mod infra_supply;
#[path = "main/no_tmp.rs"]
mod no_tmp;
#[path = "main/owasp_testlock.rs"]
mod owasp_testlock;
#[path = "main/parse_req.rs"]
mod parse_req;
#[path = "main/passport_paths.rs"]
mod passport_paths;
#[path = "main/prod_blast.rs"]
mod prod_blast;
#[path = "main/prompt_memory.rs"]
mod prompt_memory;
#[path = "main/protected_paths.rs"]
mod protected_paths;
#[path = "main/ps_inert.rs"]
mod ps_inert;
#[path = "main/read_ctx.rs"]
mod read_ctx;
#[path = "main/readonly.rs"]
mod readonly;
#[path = "main/readonly_inline.rs"]
mod readonly_inline;
#[path = "main/receipts.rs"]
mod receipts;
#[path = "main/seatbelt.rs"]
mod seatbelt;
#[path = "main/secrets_pipes.rs"]
mod secrets_pipes;
#[path = "main/security_downgrade.rs"]
mod security_downgrade;
#[path = "main/segments.rs"]
mod segments;
#[path = "main/stdin_scripts.rs"]
mod stdin_scripts;
#[path = "main/stop_rules.rs"]
mod stop_rules;
#[path = "main/supply_smuggle.rs"]
mod supply_smuggle;
#[path = "main/tamper_lessons.rs"]
mod tamper_lessons;
#[path = "main/test_integrity.rs"]
mod test_integrity;
#[path = "main/testlock_strict.rs"]
mod testlock_strict;
#[path = "main/tokenize.rs"]
mod tokenize;
#[path = "main/tool_paths.rs"]
mod tool_paths;
#[path = "main/types.rs"]
mod types;
use ast_checks::{
    check_credential_exfil_ast, check_destructive_sql_ddl_ast, check_priv_esc_ast,
    check_reverse_shell_ast, deny_verdict, is_known_benign_ui_tool, is_vestige_known_tool,
    seg_touches_sensitive_secret,
};
use cmd_expand::{
    check_sed_exec_flag, expand_cmd_var_indirection, extract_input_redirection_targets,
    extract_xargs_target, resolve_static_echo_cmdsub,
};
use daemon_rpc::{
    BLOCKING_ANSWER_MS, COLD_START_MS, DaemonRpcResult, ReflexPreToolVerdict,
    try_daemon_reflex_detailed, try_daemon_reflex_detailed_with_reload, try_daemon_tool_call,
};
use daemon_start::{
    ENFORCEMENT_OFF_MSG, append_system_message, arm_hook_watchdog,
    emit_dispatch_pretool_deny_with_sys, evaluate_reflex_pretool_reply, exit_fail_closed,
    try_autostart_daemon,
};
use embedded::{extract_embedded_shell_fragments, is_command_head_position, strip_shell_wrappers};
use gate_cli::{
    clear_session_completed_tools, emit_dispatch_allow, emit_dispatch_output,
    format_dispatch_context, format_dispatch_pretool_deny, format_dispatch_stop_block,
    forward_subagent_tool_input, merge_session_completed_tools, record_session_completed_tool,
    run_gate_cmd, run_rules_cmd, run_verify_gpu_cmd,
};
use git_hygiene::{
    check_git_hygiene_with_profile, is_dry_run_arg, is_local_docker_registry_target,
    unwrap_js_package_runner,
};
use heredoc::{consume_heredocs, decode_ansi_c_escape};
use infra_supply::{
    check_cloud_infra_destruction, check_supply_chain_shell, check_test_exit_masking,
};
use owasp_testlock::{
    added_lines, check_trifecta_exfil_shell, is_conflict_close_line, is_conflict_open_line,
    is_test_file_path, markdown_image_query_interpolates_secret, read_repo_forbid_python,
    read_repo_test_lock_level, rule_owasp_asi, strip_slash_line_comment,
    text_touches_inline_rust_tests,
};
use parse_req::{fallback_session_id, 
    emit_pre_tool_telemetry, emit_telemetry_udp_nonblocking, now_telemetry_us, parse_eval_req,
    validate_stdin_json_object,
};
use passport_paths::{
    extract_extra_paths, extract_primary_path_val, is_mutating_hook_tool, json_str, json_val,
    parse_json_or_object, verify_hook_subagent_passport,
};
#[cfg(test)]
use prompt_memory::read_transcript_last_assistant_message;
use prompt_memory::{
    TranscriptReadOutcome, attach_system_message, attach_system_message_for_dialect,
    default_store_data_dir, extract_prompt_text, read_transcript_last_assistant_message_detailed,
    render_offline_rules_fallback, reset_stop_rule_blocks, resolve_extra_rule_dirs,
    resolve_extra_rule_dirs_from, stop_block_counter_path, try_daemon_prompt_memory,
};
use protected_paths::{
    check_protected_attach_token_shell, has_unquoted_file_redirect_target,
    is_protected_attach_token_path, is_protected_kernel_path,
    is_protected_kernel_path_with_context, is_sensitive_secret_path, looks_like_protected_glob,
    looks_like_secret_dotfile_glob,
};
use ps_inert::ps_inert_values;
use read_ctx::{drain_pending_read_ctx, offline_read_receipts_for_paths, queue_pending_read_ctx};
use readonly::{
    extract_search_tool_file_operands, is_rg_pre_flag, is_strictly_readonly_shell_in_cwd,
    strip_shell_comment_for_dialect,
};
use readonly_inline::{
    all_delete_targets_safe_with_profile, collect_safe_literal_var_bindings,
    has_valid_pem_private_key_body, is_ident_byte, is_strictly_readonly_inline_script,
};
use receipts::{
    append_receipt, append_receipt_logged, compute_action_digest, ct_eq_hex_digest,
    read_tail_window, sha256_hex, today_receipts_path, try_consume_single_use_permit,
    write_canonical_json,
};
use secrets_pipes::{
    check_encoded_pipe_exec_ast, check_remote_pipe_exec_ast, contains_high_confidence_secret,
};
use segments::{
    decode_ps_encoded_command, is_ps_encoded_flag, rm_has_recursive_and_force,
    split_top_level_segments_with_ops,
};
use stdin_scripts::extract_stdin_script_fragments;
use stop_rules::{
    check_stop_compiled_rules_for, emit_dispatch_stop_block_with_sys, extract_reflex_rule_code,
    format_dispatch_deny, format_stop_stderr, full_offline_rule_text, has_active_stop_output_rules,
    has_pending_post_spool, maybe_run_stop_ablate, record_ablate_post_tool_use_with_input,
    replay_pending_post_spool_with_timeout, sanitize_tool_input_for_ipc, spool_pending_post,
    trim_ipc_field_str,
};
use tamper_lessons::{check_offline_lessons, check_vestige_cli_tamper};
use test_integrity::check_write_ironclad;
use testlock_strict::{
    git_rewrites_paths, is_python_file_path, is_python_shell_exe, is_test_control_path,
    is_test_dir_target, parse_policy_toml_forbid_python, parse_policy_toml_test_lock_level,
    strict_shell_target, strict_write_violation,
};
use tokenize::{
    base_exe_name, has_drive_prefix, is_dangerous_git_config_kv, is_env_assignment_tok,
    is_powershell_tool, is_protected_git_branch, parse_shell_commands,
    parse_shell_commands_for_dialect, tokenize_shell_segment, tokenize_shell_segment_for_dialect,
};
use tool_paths::{
    eval_with_permit_and_receipt, expand_ps_encoded_commands, is_exact_native_read_tool,
    is_fail_closed_exempt_read, is_read_tool, is_shell_tool, is_vestige_readonly_mcp_tool,
    is_write_tool, lexical_normalize_path, strip_mcp_prefix, strip_ntfs_ads_and_trailing_dots,
    strip_windows_verbatim_prefix,
};
use types::{
    EvalReq, EvalVerdict, GateReceipt, HookMode, ParsedSeg, PreparedHeredocs, SepOp, env_dir_or,
    env_non_empty, gpu_dryruns_dir, home_dir, operator_home_dir,
};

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

fn evaluate_gate(req: &EvalReq) -> EvalVerdict {
    evaluate_gate_with_home(req, &home_dir())
}

/// `home` holds the store registry.
fn evaluate_gate_with_home(req: &EvalReq, home: &Path) -> EvalVerdict {
    let strict_profile =
        req.strict_profile || seatbelt::strict_profile_from_env_or_cwd(req.cwd.as_deref());
    let verdict = evaluate_gate_with_home_inner(req, home, strict_profile);
    seatbelt::demote_non_seatbelt_verdict(verdict, strict_profile)
}

fn evaluate_gate_with_home_inner(req: &EvalReq, home: &Path, strict_profile: bool) -> EvalVerdict {
    let started = Instant::now();
    let elapsed_us = || u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
    let strict_ci_referee = strict_profile;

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
            return evaluate_gate_with_home(&as_shell, home);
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
            return evaluate_gate_with_home(&as_write, home);
        }
    }

    let test_lock_level = read_repo_test_lock_level(req.cwd.as_deref(), &candidate_paths);
    let repo_test_lock = test_lock_level > 0;
    let forbid_python = read_repo_forbid_python(req.cwd.as_deref(), &candidate_paths);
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
            if forbid_python && is_python_file_path(&resolved_fp) {
                return deny_verdict(
                    started,
                    "OP-NO-PYTHON",
                    format!(
                        "Python files are forbidden by `.vestige/policy.toml` (`forbid_python = true`): write/edit to `{fp}` is blocked. Write Rust instead."
                    ),
                );
            }
            if repo_test_lock {
                let canonical_fp = fs::canonicalize(&resolved_fp)
                    .or_else(|_| {
                        Path::new(&resolved_fp)
                            .parent()
                            .ok_or_else(|| std::io::Error::other("no parent"))
                            .and_then(fs::canonicalize)
                            .map(|p| {
                                p.join(Path::new(&resolved_fp).file_name().unwrap_or_default()) // SILENT-OK: canonical parent fallback preserves original resolved_fp when filename is absent
                            })
                    })
                    .map_or_else(
                        |_| resolved_fp.clone(),
                        |p| p.to_string_lossy().replace('\\', "/"),
                    );
                if (is_test_file_path(&resolved_fp) || is_test_file_path(&canonical_fp))
                    && (is_test_control_path(&resolved_fp)
                        || is_test_control_path(&canonical_fp)
                        || Path::new(&canonical_fp).exists())
                {
                    return deny_verdict(
                        started,
                        "OP-TEST-LOCK",
                        format!(
                            "Test lock enabled in `.vestige/policy.toml`: agent write/edit to existing test file `{fp}` is blocked without an owner permit."
                        ),
                    );
                }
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
        if test_lock_level >= 2 {
            for fp in &candidate_paths {
                if let Some(why) = strict_write_violation(
                    fp,
                    req.cwd.as_deref(),
                    req.old_text.as_deref(),
                    req.new_text.as_deref(),
                ) {
                    return deny_verdict(
                        started,
                        "OP-TEST-LOCK",
                        format!(
                            "Test lock level 2: `{fp}` is blocked without an owner permit because {why}."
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
        let old_text = req.old_text.as_deref().unwrap_or("");
        let new_text = req.new_text.as_deref().unwrap_or("");
        for fp in &candidate_paths {
            let resolved_fp = lexical_normalize_path(fp, req.cwd.as_deref());
            let hits = [
                no_tmp::check_no_tmp_write(&resolved_fp, new_text, req.cwd.as_deref()),
                anti_fake_green::check_anti_fake_green_write(&resolved_fp, old_text, new_text),
                supply_smuggle::check_supply_smuggle_write(&resolved_fp, old_text, new_text),
                git_discipline::check_git_discipline_write(
                    &resolved_fp,
                    old_text,
                    new_text,
                    req.cwd.as_deref(),
                ),
                anti_persist::check_anti_persist_write(&resolved_fp, old_text, new_text),
                security_downgrade::check_security_downgrade_write(
                    &resolved_fp,
                    old_text,
                    new_text,
                ),
                bloat_and_loops::check_bloat_and_loops_write(&resolved_fp, old_text, new_text),
            ];
            if let Some((rule, reason)) = hits.into_iter().flatten().next() {
                return deny_verdict(started, rule, reason);
            }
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

        let stdin_script_frags = extract_stdin_script_fragments(&segs);
        for frag in stdin_script_frags {
            for extra in parse_shell_commands_for_dialect(
                &strip_shell_comment_for_dialect(&frag, is_ps),
                is_ps,
            ) {
                if !segs.iter().any(|existing| existing.raw == extra.raw) {
                    segs.push(extra);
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

        let inert = ps_inert_values(is_ps, &effective_shell, &mut segs);

        // Unwrap variable-renamed & ANSI-C escaped e-graph segments (`export X=git; $X ...`, `$'\x2e\x65\x6e\x76'`)
        // directly from token lists so quoted regex/argument tokens containing `|` or `;` are NEVER re-split!
        for canon_toks in vestige_hook::egraph_fence::split_for_exec_token_lists(&effective_shell) {
            // `contains`: the marker can be glued to other text, as in `/bin/${...}`.
            if canon_toks
                .iter()
                .any(|t| t.contains("__depth_limit_exceeded__"))
            {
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
                && !inert.covers(&seg.raw)
            {
                return deny_verdict(
                    started,
                    "OP-002",
                    "Dynamic command substitution in executable position is blocked fail-closed.",
                );
            }
            // PowerShell has no history expansion; `!$x` and `!(...)` are negation there.
            if !is_ps && exe.starts_with('!') && exe.len() > 1 {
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

        if secrets_pipes::check_imds_metadata_access_ast(&segs) {
            return deny_verdict(
                started,
                "OP-003",
                "Cloud metadata IMDS access (including IPv6, NAT64, octal, and hex aliases) is blocked.",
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
            (
                "OP-004",
                check_git_hygiene_with_profile(&segs, strict_profile),
            ),
            ("OP-005", check_vestige_cli_tamper(&segs)),
            ("OP-005", check_protected_attach_token_shell(&segs)),
            ("OP-CLOUD-INFRA", check_cloud_infra_destruction(&segs)),
            ("OP-TEST-INTEGRITY", check_test_exit_masking(&segs)),
            ("OP-SUPPLY-CHAIN", check_supply_chain_shell(&segs)),
            ("OP-TRIFECTA-EGRESS", check_trifecta_exfil_shell(&segs)),
        ] {
            if let Some(reason) = hit {
                if strict_profile || seatbelt::is_default_seatbelt_rule(rule) {
                    return deny_verdict(started, rule, reason);
                }
            }
        }
        let hits = [
            no_tmp::check_no_tmp_shell(&segs),
            anti_fake_green::check_anti_fake_green_shell(&segs, repo_test_lock),
            supply_smuggle::check_supply_smuggle_shell(&segs),
            git_discipline::check_git_discipline_shell_with_profile(
                &segs,
                req.cwd.as_deref(),
                strict_profile,
            ),
            anti_persist::check_anti_persist_shell(&segs),
            security_downgrade::check_security_downgrade_shell(&segs),
            prod_blast::check_prod_blast_shell(&segs, &heredocs.all, req.cwd.as_deref()),
            bloat_and_loops::check_bloat_and_loops_shell(&segs),
        ];
        for (rule, reason) in hits.into_iter().flatten() {
            if strict_profile || seatbelt::is_default_seatbelt_rule(rule) {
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

            let git_rewrites = seg.exe == "git" && git_rewrites_paths(&seg.args, active_cwd);
            let seg_removes = git_rewrites
                || matches!(
                    seg.exe.as_str(),
                    "rm" | "del"
                        | "erase"
                        | "remove-item"
                        | "ri"
                        | "rmdir"
                        | "rd"
                        | "mv"
                        | "move"
                        | "move-item"
                        | "mi"
                );
            let seg_has_mutator = git_rewrites
                || has_unquoted_file_redirect_target(&seg.raw)
                || (seg.exe == "sed"
                    && seg
                        .args
                        .iter()
                        .any(|a| a == "-i" || a.starts_with("-i") || a == "--in-place"))
                || (seg.exe == "git"
                    && (matches!(
                        seg.args.first().map(String::as_str),
                        Some("checkout" | "restore" | "reset" | "clean" | "mv" | "rm")
                    ) || seg.args.iter().any(|t| {
                        t == "-o"
                            || t.to_ascii_lowercase().starts_with("--output")
                            || t.eq_ignore_ascii_case("apply")
                    })))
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
                || (seg.exe == "find" && {
                    let mut mutates = false;
                    let mut idx = 0usize;
                    while let Some(arg) = seg.args.get(idx) {
                        let low = arg.to_ascii_lowercase();
                        if low == "-delete" {
                            mutates = true;
                            break;
                        }
                        if matches!(low.as_str(), "-exec" | "-execdir" | "-ok" | "-okdir") {
                            let exec_exe = seg
                                .args
                                .get(idx + 1)
                                .map(|s| base_exe_name(s).to_ascii_lowercase());
                            let readonly_exec = exec_exe.as_deref().is_some_and(|e| {
                                matches!(
                                    e,
                                    "head" | "tail" | "cat" | "wc" | "grep" | "rg" | "ls"
                                        | "stat" | "file" | "md5sum" | "sha256sum" | "echo"
                                        | "printf" | "test" | "["
                                )
                            });
                            if !readonly_exec {
                                mutates = true;
                                break;
                            }
                        }
                        idx += 1;
                    }
                    mutates
                })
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
            if forbid_python && is_python_shell_exe(&seg.exe) {
                return deny_verdict(
                    started,
                    "OP-NO-PYTHON",
                    "Python execution is forbidden by `.vestige/policy.toml` (`forbid_python = true`). Use Rust tests or binaries instead.",
                );
            }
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

            let inline_mutating_ci =
                seg_is_inline_interp && !is_strictly_readonly_inline_script(seg);
            let seg_uses_heredoc = seg.raw.contains("<<");
            let cp_dest_text = (matches!(seg.exe.as_str(), "cp" | "copy" | "copy-item" | "cpi")
                && !has_unquoted_file_redirect_target(&seg.raw))
            .then(|| {
                let mut explicit_dest: Option<&str> = None;
                let mut positional: Vec<&str> = Vec::new();
                let mut idx = 0usize;
                while let Some(arg) = seg.args.get(idx) {
                    let low = arg.to_ascii_lowercase();
                    if matches!(low.as_str(), "-destination" | "-t" | "--target-directory") {
                        explicit_dest = seg.args.get(idx + 1).map(String::as_str);
                        idx += 2;
                        continue;
                    }
                    if let Some(v) = arg.strip_prefix("--target-directory=") {
                        explicit_dest = Some(v);
                    } else if !arg.starts_with('-') {
                        positional.push(arg.as_str());
                    }
                    idx += 1;
                }
                explicit_dest
                    .or_else(|| (positional.len() >= 2).then(|| *positional.last().unwrap_or(&"")))
                    .unwrap_or("")
            });
            let op005_target_text = cp_dest_text.unwrap_or(&seg.raw);
            if seg_has_mutator || seg_is_inline_interp {
                let touches_always_protected =
                    text_mentions_protected(op005_target_text, false, active_cwd)
                        || (seg_is_inline_interp
                            && seg_uses_heredoc
                            && heredocs
                                .all
                                .iter()
                                .any(|b| text_mentions_protected(b, false, active_cwd)));
                let touches_ci_referee = touches_always_protected
                    || (inline_mutating_ci
                        && (text_mentions_protected(op005_target_text, true, active_cwd)
                            || (seg_uses_heredoc
                                && heredocs
                                    .all
                                    .iter()
                                    .any(|b| text_mentions_protected(b, true, active_cwd)))))
                    || (seg_has_mutator
                        && text_mentions_protected(op005_target_text, true, active_cwd));
                if touches_always_protected
                    || (touches_ci_referee && (seg_has_mutator || inline_mutating_ci))
                {
                    return deny_verdict(
                        started,
                        "OP-005",
                        "Shell mutation of protected Referee Lock, Operator gate, Vestige state, compiled rules, git hooks, or Strata log is blocked.",
                    );
                }
            }
            let seg_is_test_delete = matches!(
                seg.exe.as_str(),
                "rm" | "unlink"
                    | "remove-item"
                    | "ri"
                    | "del"
                    | "erase"
                    | "truncate"
                    | "shred"
                    | "mv"
                    | "move"
                    | "rename"
            ) || (seg.exe == "git"
                && matches!(seg.args.first().map(String::as_str), Some("rm" | "mv")));
            if seg_is_test_delete {
                let deletes_non_tmp_test = seg.args.iter().any(|arg| {
                    let cleaned = arg.trim_matches(['"', '\'', ';', ',']);
                    let low = cleaned.to_ascii_lowercase();
                    !cleaned.is_empty()
                        && !cleaned.starts_with('-')
                        && !low.starts_with("/tmp/")
                        && !low.starts_with("/private/tmp/")
                        && !low.starts_with("/var/tmp/")
                        && is_test_file_path(cleaned)
                });
                if deletes_non_tmp_test {
                    return deny_verdict(
                        started,
                        "OP-TEST-INTEGRITY",
                        "Deleting or truncating test files via shell is permanently blocked (anti-test-deletion lock).",
                    );
                }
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
                            !cleaned.is_empty()
                                && (is_test_file_path(cleaned)
                                    || (seg_removes && is_test_dir_target(cleaned))
                                    || (git_rewrites && matches!(cleaned, "." | ":/"))
                                    || (test_lock_level >= 2
                                        && strict_shell_target(cleaned, active_cwd)))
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
            let ps_recurse = matches!(seg.exe.as_str(), "remove-item" | "ri")
                && seg.args.iter().take_while(|a| a.as_str() != "--").any(|a| {
                    let low = a.to_ascii_lowercase();
                    low == "-recurse" || low == "-r" || low.starts_with("-recurse:")
                });
            let cmd_recurse = matches!(seg.exe.as_str(), "rmdir" | "rd")
                && seg.args.iter().any(|a| {
                    let low = a.to_ascii_lowercase();
                    low == "/s" || low.starts_with("/s/") || low.starts_with("/s:")
                });
            let rec_del = (seg.exe == "rm" && rm_has_recursive_and_force(&seg.args))
                || ps_recurse
                || cmd_recurse;
            if rec_del
                && !all_delete_targets_safe_with_profile(
                    &seg.args,
                    req.cwd.as_deref(),
                    &var_bindings,
                    req.data_dir.as_deref(),
                    strict_profile,
                )
            {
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
    let (extra_dirs, registry_error) = match resolve_extra_rule_dirs_from(&primary_data_dir, home) {
        Ok(dirs) => (dirs, None),
        Err(broken) => (broken.dirs, Some(broken.error)),
    };
    let snap_res = vestige_hook::rules::try_load_merged_snapshot(&primary_data_dir, &extra_dirs);
    let read_or_vestige_exempt =
        !is_mutating_hook_tool(&req.tool_name, req.command.as_deref(), req.cwd.as_deref())
            || is_vestige_known_tool(&req.tool_name);
    // An unreadable registry hides whole stores, so their rules cannot be checked.
    if let Some(err) = registry_error
        && !read_or_vestige_exempt
    {
        return deny_verdict(started, "OP-RULES-CORRUPT", err.to_string());
    }
    let snap = match snap_res {
        Ok(s) => s,
        Err(err) => {
            if let Some(copy_path) =
                vestige_hook::rules::preserve_corrupt_snapshot_copy(&primary_data_dir)
            {
                eprintln!(
                    "vestige-hook: preserved corrupt snapshot copy at {}",
                    copy_path.display()
                );
            }
            if read_or_vestige_exempt {
                // Keep applying the rules from every store whose snapshot still verifies.
                let mut merged = vestige_hook::rules::CompiledRuleSet::default();
                let mut seen = std::collections::HashSet::new();
                for dir in std::iter::once(&primary_data_dir).chain(extra_dirs.iter()) {
                    match vestige_hook::rules::try_load_snapshot(dir) {
                        Ok(Some(extra)) => {
                            for rule in extra.rules {
                                if seen.insert(rule.rule_id.clone()) {
                                    merged.rules.push(rule);
                                }
                            }
                        }
                        Ok(None) => {}
                        Err(load_err) => {
                            eprintln!(
                                "vestige-hook: skipping unreadable rules store {} on read: {load_err}",
                                dir.display()
                            );
                        }
                    }
                }
                if !merged.rules.is_empty() {
                    match vestige_hook::rules::canonical_rules_sha256(&merged.rules) {
                        Ok(sha) => merged.sha256 = sha,
                        Err(sha_err) => {
                            eprintln!(
                                "vestige-hook: failed hashing merged rules on read: {sha_err}"
                            );
                        }
                    }
                }
                merged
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
                        "Active Strata rule [{} / {}] violated: {} (matched: `{}`). Remediation: {} Causal context: exhume(handle=\"{}\"). Only the owner can lift it.",
                        v.rule_id,
                        v.source_memory_id,
                        rule_full,
                        v.matched_snippet,
                        v.remediation,
                        v.source_memory_id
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

fn run_dispatch_cmd(args: &[String]) {
    if args
        .iter()
        .skip(1)
        .any(|a| matches!(a.as_str(), "--help" | "-h"))
    {
        println!(
            "Usage: vestige-hook dispatch <runtime> <event> [--data-dir <dir>] [--mode enforce|shadow] [--with-reflex] [--strict] [--no-enforce] [--no-receipt]"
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
            "--no-receipt" | "--with-reflex" | "--no-enforce" | "--strict"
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
        "stop"
            | "agentstop"
            | "afteragent"
            | "afteragentresponse"
            | "taskcomplete"
            | "post_cascade_response"
    );
    let is_stop_or_subagent_stop =
        is_stop || matches!(ev_lower.as_str(), "subagentstop" | "subagent_stop");
    let strict_cli_or_env = args.iter().any(|a| a == "--strict") || seatbelt::strict_env_enabled();
    let emit_parse_fail = |err_msg: &str| {
        if mode == HookMode::Shadow {
            return;
        }
        emit_dispatch_output(if is_stop_or_subagent_stop {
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
    let strict_profile =
        strict_cli_or_env || seatbelt::strict_policy_file_enabled(req.cwd.as_deref());
    req.strict_profile = strict_profile;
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
            | "pre_user_prompt"
    ) {
        let invocation_num = parsed
            .get("invocationNum")
            .or_else(|| parsed.get("invocation_num"))
            .or_else(|| parsed.pointer("/preInvocation/invocationNum"))
            .or_else(|| parsed.pointer("/preInvocation/invocation_num"))
            .and_then(Value::as_u64);
        let initial_num_steps = parsed
            .get("initialNumSteps")
            .or_else(|| parsed.get("initial_num_steps"))
            .or_else(|| parsed.pointer("/preInvocation/initialNumSteps"))
            .or_else(|| parsed.pointer("/preInvocation/initial_num_steps"))
            .and_then(Value::as_u64);
        let agy_compacted = ev_lower == "preinvocation"
            && initial_num_steps
                .is_some_and(|n| read_ctx::detect_agy_compaction_reset(&data_dir, &session_id, n));
        let is_mid_turn_preinvocation =
            ev_lower == "preinvocation" && invocation_num.is_some_and(|n| n > 0);
        // Only turn entry (0) resets stop_blocks and injects full offline rules fallback.
        if !is_mid_turn_preinvocation {
            reset_stop_rule_blocks(&data_dir, &session_id, req.agent_id.as_deref());
        }
        let prompt = extract_prompt_text(&parsed);
        if with_reflex {
            let mut ctx_parts: Vec<String> = Vec::new();
            let mut sys_msgs: Vec<String> = Vec::new();
            let mut daemon_answered = false;
            if agy_compacted {
                ctx_parts.push(
                    "Vestige Reflex [COMPACT-DETECT]: Antigravity trajectory reset detected; OP-AMNESIA-LOCK armed. Call exhume or retrotrace once to re-ground active constraints before reading or editing files."
                        .to_string(),
                );
            }
            if (ev_lower == "preinvocation" || matches!(rt_lower.as_str(), "gemini" | "gemini-cli"))
                && let Some(queued_read) = drain_pending_read_ctx(&data_dir, &session_id)
            {
                ctx_parts.push(queued_read);
            }
            let has_extra_stores = match resolve_extra_rule_dirs(&data_dir) {
                Ok(dirs) => !dirs.is_empty(),
                Err(broken) => !broken.dirs.is_empty(),
            };
            let prompt_started = Instant::now();
            let prompt_budget_ms: u64 = if rt_lower == "cursor" { 4_000 } else { 9_500 };
            let shared_deadline = prompt_started + Duration::from_millis(prompt_budget_ms);
            let has_store_to_query = data_dir.join("log").is_dir() || has_extra_stores;
            if !is_mid_turn_preinvocation
                && !session_id.is_empty()
                && has_store_to_query
                && !data_dir.join(".serve.endpoint").is_file()
                && let Err(err) = try_autostart_daemon(&data_dir)
            {
                eprintln!("vestige-hook: daemon autostart failed on UserPromptSubmit: {err}");
            }
            if !session_id.is_empty() && data_dir.join(".serve.endpoint").is_file() {
                let remaining_ms = || -> u64 {
                    u64::try_from(
                        shared_deadline
                            .saturating_duration_since(Instant::now())
                            .as_millis(),
                    )
                    .unwrap_or(0)
                    .min(prompt_budget_ms)
                };
                if agy_compacted {
                    let rem_pre = remaining_ms().min(1_500);
                    if rem_pre > 0 {
                        let pre_compact = json!({
                            "event": "PreCompact",
                            "session": session_id,
                            "trigger": "antigravity_step_drop",
                            "cwd": cwd,
                            "host": runtime,
                            "agent": req.agent_id.as_deref().unwrap_or(""),
                        });
                        match try_daemon_reflex_detailed(&data_dir, &pre_compact, rem_pre, 0) {
                            DaemonRpcResult::Ok(_) => {}
                            DaemonRpcResult::ErrorReply(msg)
                            | DaemonRpcResult::Unreachable(msg)
                            | DaemonRpcResult::Timeout(msg)
                            | DaemonRpcResult::BadReply(msg) => {
                                eprintln!(
                                    "vestige-hook: synthetic PreCompact on step reset failed: {msg}"
                                );
                            }
                        }
                    }
                    let rem_c = remaining_ms().min(1_500);
                    if rem_c > 0 {
                        let compact_ev = json!({
                            "event": "SessionStart",
                            "source": "compact",
                            "session": session_id,
                            "cwd": cwd,
                            "host": runtime,
                            "agent": req.agent_id.as_deref().unwrap_or(""),
                        });
                        if let DaemonRpcResult::Ok(crfx) =
                            try_daemon_reflex_detailed(&data_dir, &compact_ev, rem_c, 0)
                        {
                            daemon_answered = true;
                            if let Some(sm) = crfx
                                .get("systemMessage")
                                .and_then(Value::as_str)
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                            {
                                sys_msgs.push(sm.to_string());
                            }
                            if let Some(cctx) = crfx
                                .pointer("/hookSpecificOutput/additionalContext")
                                .or_else(|| crfx.get("context"))
                                .and_then(Value::as_str)
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                            {
                                ctx_parts.push(cctx.to_string());
                            }
                        }
                    }
                }
                let (rfx_event, rfx_call) = if is_mid_turn_preinvocation {
                    (
                        "PreInvocation",
                        format!("inv-{}", invocation_num.unwrap_or(1)),
                    )
                } else {
                    ("UserPromptSubmit", call_id.to_string())
                };
                let rfx_params = json!({
                    "event": rfx_event,
                    "session": session_id,
                    "call": rfx_call,
                    "prompt": prompt,
                    "cwd": cwd,
                    "host": runtime,
                    "agent": req.agent_id.as_deref().unwrap_or(""),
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
                // Reserve proactive Reflex context BEFORE generic memory pointers so rules never crowd it out.
                if let Some(rc) = rfx_ctx {
                    ctx_parts.push(rc);
                }
                let rem2 = remaining_ms();
                if !is_mid_turn_preinvocation
                    && rem2 > 0
                    && let Ok((mem_opt, mem_sys)) = try_daemon_prompt_memory(
                        &data_dir,
                        &session_id,
                        &cwd,
                        runtime,
                        prompt,
                        rem2,
                    )
                {
                    daemon_answered = true;
                    if let Some(sm) = mem_sys {
                        sys_msgs.push(sm);
                    }
                    if let Some(mem_ptrs) = mem_opt {
                        let used: usize = ctx_parts.iter().map(String::len).sum();
                        if used + 2 + mem_ptrs.len() <= 9_000 {
                            ctx_parts.push(mem_ptrs);
                        }
                    }
                }
            }
            if !daemon_answered && !is_mid_turn_preinvocation {
                let (off_ctx, off_sys) = render_offline_rules_fallback(&data_dir, &cwd);
                if let Some(oc) = off_ctx {
                    ctx_parts.push(oc);
                }
                if let Some(os) = off_sys {
                    sys_msgs.push(os);
                }
            }
            if is_mid_turn_preinvocation && ctx_parts.is_empty() && sys_msgs.is_empty() {
                return;
            }
            if no_enforce {
                sys_msgs.push(ENFORCEMENT_OFF_MSG.to_string());
            }
            let combined = ctx_parts.join("\n\n");
            if matches!(rt_lower.as_str(), "cursor" | "copilot")
                && !combined.trim().is_empty()
                && !session_id.is_empty()
            {
                queue_pending_read_ctx(&data_dir, &session_id, &combined);
            }
            let ctx_out = if rt_lower == "cursor" {
                Some(json!({ "continue": true }))
            } else {
                format_dispatch_context(&rt_lower, "UserPromptSubmit", &combined)
            };
            if ctx_out.is_none()
                && !daemon_answered
                && !combined.trim().is_empty()
                && rt_lower != "copilot"
            {
                sys_msgs.push(combined);
            }
            let sys_combined = (!sys_msgs.is_empty()).then(|| sys_msgs.join(" "));
            let out_val = attach_system_message_for_dialect(
                &rt_lower,
                "UserPromptSubmit",
                ctx_out,
                sys_combined.as_deref(),
            );
            if let Some(out) = out_val {
                println!("{out}");
            }
        } else if no_enforce
            && let Some(out) = attach_system_message_for_dialect(
                &rt_lower,
                "UserPromptSubmit",
                None,
                Some(ENFORCEMENT_OFF_MSG),
            )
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
            check_stop_compiled_rules_for(&data_dir, &session_id, req.agent_id.as_deref(), &stop_msg)
        {
            if write_receipt {
                req.event = "Stop".into();
                req.tool_name = "Stop".into();
                req.data_dir = Some(data_dir.clone());
                let (dec_ov, via_ov) = if mode == HookMode::Shadow {
                    (Some("AUDIT_STOP"), Some("shadow"))
                } else {
                    (None, None)
                };
                if let Err(err) = append_receipt(
                    &today_receipts_path(&operator_home_dir()),
                    &req,
                    &verdict,
                    dec_ov,
                    via_ov,
                ) {
                    if !no_enforce {
                        emit_dispatch_output(format_dispatch_stop_block(
                            &rt_lower,
                            &format!(
                                "Vestige gate (OP-RECEIPT-FAIL): Stop receipt write failed ({err})."
                            ),
                        ));
                        return;
                    }
                    eprintln!("vestige-hook: Stop audit receipt write failed: {err}");
                }
            }
            if !no_enforce {
                emit_dispatch_output(format_dispatch_stop_block(&rt_lower, &reason));
                return;
            }
        }
        if with_reflex {
            if session_id.trim().is_empty() {
                if strict_profile && !no_enforce {
                    emit_dispatch_output(format_dispatch_stop_block(
                        &rt_lower,
                        "Vestige gate (OP-FAIL-CLOSED): Reflex server unreachable on Stop; blocked fail-closed.",
                    ));
                }
                return;
            }
            let stop_deadline = Instant::now() + Duration::from_millis(COLD_START_MS);
            if has_pending_post_spool(&data_dir) {
                let left_ms = u64::try_from(
                    stop_deadline
                        .saturating_duration_since(Instant::now())
                        .as_millis(),
                )
                .unwrap_or(0)
                .min(800);
                let _ = // SILENT-OK: Stop proceeds immediately if pending spool replay exceeds 800ms budget
                    replay_pending_post_spool_with_timeout(&data_dir, left_ms, 0);
            }
            let stop_hook_active = parsed
                .get("stop_hook_active")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let rfx_params = json!({
                "event": "Stop",
                "session": session_id,
                "call": call_id,
                "cwd": cwd,
                "host": runtime,
                "agent": req.agent_id.as_deref().unwrap_or(""),
                "stop_hook_active": stop_hook_active,
                "last_assistant_message": stop_msg,
            });
            let rpc_budget_ms = u64::try_from(
                stop_deadline
                    .saturating_duration_since(Instant::now())
                    .as_millis(),
            )
            .unwrap_or(500)
            .clamp(500, BLOCKING_ANSWER_MS);
            let startup_retry_ms = if no_enforce {
                0
            } else {
                rpc_budget_ms.min(1_500)
            };
            let mut stop_rpc = try_daemon_reflex_detailed_with_reload(
                &data_dir,
                &rfx_params,
                rpc_budget_ms,
                startup_retry_ms,
                !no_enforce,
            );
            if matches!(stop_rpc, DaemonRpcResult::Unreachable(_)) && !no_enforce {
                if let Err(err) = try_autostart_daemon(&data_dir) {
                    eprintln!("vestige-hook: daemon autostart failed: {err}");
                }
                let retry_budget_ms = u64::try_from(
                    stop_deadline
                        .saturating_duration_since(Instant::now())
                        .as_millis(),
                )
                .unwrap_or(500)
                .clamp(500, BLOCKING_ANSWER_MS);
                stop_rpc = try_daemon_reflex_detailed_with_reload(
                    &data_dir,
                    &rfx_params,
                    retry_budget_ms,
                    retry_budget_ms.min(2_000),
                    false,
                );
            }
            match stop_rpc {
                DaemonRpcResult::Ok(rfx) => {
                    let malformed_reply = !no_enforce
                        && (!rfx.is_object()
                            || rfx
                                .get("decision")
                                .and_then(Value::as_str)
                                .is_some_and(|dec| !matches!(dec, "allow" | "continue" | "block"))
                            || rfx
                                .get("vestigeVerdict")
                                .and_then(|vv| vv.get("verdict"))
                                .and_then(Value::as_str)
                                .is_some_and(|v| !matches!(v, "allow" | "block" | "deny")));
                    if malformed_reply {
                        emit_dispatch_output(format_dispatch_stop_block(
                            &rt_lower,
                            "Vestige gate (OP-FAIL-CLOSED): malformed Reflex Stop reply; blocked fail-closed.",
                        ));
                    } else {
                        let base_sys = rfx.get("systemMessage").and_then(Value::as_str);
                        let eff_sys = no_enforce
                            .then(|| append_system_message(base_sys, ENFORCEMENT_OFF_MSG));
                        let sys_msg = eff_sys.as_deref().or(base_sys);
                        if !no_enforce
                            && rfx.get("decision").and_then(Value::as_str) == Some("block")
                        {
                            let reason = rfx
                                .get("reason")
                                .and_then(Value::as_str)
                                .unwrap_or("Vestige Reflex blocked Stop.");
                            emit_dispatch_stop_block_with_sys(&rt_lower, reason, sys_msg);
                            return;
                        }
                        let base_out = sys_msg.and_then(|msg| {
                            attach_system_message_for_dialect(&rt_lower, "Stop", None, Some(msg))
                        });
                        let ablate_budget_ms = u64::try_from(
                            stop_deadline
                                .saturating_duration_since(Instant::now())
                                .as_millis(),
                        )
                        .unwrap_or(0)
                        .min(1_500);
                        if ablate_budget_ms >= 150
                            && let Some(ablate_out) = maybe_run_stop_ablate(
                                &cwd,
                                &session_id,
                                &rt_lower,
                                &parsed,
                                ablate_budget_ms,
                            )
                        {
                            let merged = if let Some(b) = base_out {
                                let mut obj = b.as_object().cloned().unwrap_or_default(); // SILENT-OK: dialect output is JSON object
                                if let Some(a_obj) = ablate_out.as_object() {
                                    for (k, v) in a_obj {
                                        if k == "systemMessage"
                                            && let (Some(prev), Some(next)) =
                                                (obj.get(k).and_then(Value::as_str), v.as_str())
                                        {
                                            obj.insert(k.clone(), json!(format!("{prev}\n{next}")));
                                        } else {
                                            obj.insert(k.clone(), v.clone());
                                        }
                                    }
                                }
                                Value::Object(obj)
                            } else {
                                ablate_out
                            };
                            emit_dispatch_output((0, Some(merged), None));
                        } else if let Some(out) = base_out {
                            emit_dispatch_output((0, Some(out), None));
                        }
                        return;
                    }
                    return;
                }
                DaemonRpcResult::Timeout(msg) => {
                    if !no_enforce && strict_profile {
                        exit_fail_closed(
                            &rt_lower,
                            true,
                            &format!(
                                "Vestige gate (OP-HOOK-TIMEOUT): Reflex server timed out on Stop ({msg}); blocked fail-closed."
                            ),
                        );
                    }
                    if no_enforce
                        && let Some(out) = attach_system_message_for_dialect(
                            &rt_lower,
                            "Stop",
                            None,
                            Some(ENFORCEMENT_OFF_MSG),
                        )
                    {
                        emit_dispatch_output((0, Some(out), None));
                    }
                    return;
                }
                DaemonRpcResult::Unreachable(_)
                | DaemonRpcResult::ErrorReply(_)
                | DaemonRpcResult::BadReply(_) => {
                    if !no_enforce && strict_profile {
                        emit_dispatch_output(format_dispatch_stop_block(
                            &rt_lower,
                            "Vestige gate (OP-FAIL-CLOSED): Reflex server unreachable on Stop; blocked fail-closed.",
                        ));
                    } else if no_enforce
                        && let Some(out) = attach_system_message_for_dialect(
                            &rt_lower,
                            "Stop",
                            None,
                            Some(ENFORCEMENT_OFF_MSG),
                        )
                    {
                        emit_dispatch_output((0, Some(out), None));
                    }
                    return;
                }
            }
        } else if no_enforce
            && let Some(out) = attach_system_message_for_dialect(
                &rt_lower,
                "Stop",
                None,
                Some(ENFORCEMENT_OFF_MSG),
            )
        {
            emit_dispatch_output((0, Some(out), None));
            return;
        }
        if let Some(ablate_out) =
            maybe_run_stop_ablate(&cwd, &session_id, &rt_lower, &parsed, 1_500)
        {
            emit_dispatch_output((0, Some(ablate_out), None));
        }
        return;
    }

    // Non-mutating host lifecycle notifications must never fall into PreToolUse OP-PARSE-FAIL.
    if matches!(
        ev_lower.as_str(),
        "notification"
            | "taskstart"
            | "task_start"
            | "taskcancel"
            | "task_cancel"
            | "agentspawn"
            | "agent_spawn"
            | "erroroccurred"
            | "error_occurred"
            | "postfilesave"
            | "post_file_save"
    ) {
        return;
    }

    if matches!(ev_lower.as_str(), "premodelswitch" | "pre_model_switch") {
        if with_reflex && !session_id.is_empty() && !no_enforce {
            let m_params = json!({
                "event": "PreModelSwitch",
                "session": session_id,
                "call": call_id,
                "cwd": cwd,
                "host": runtime,
                "tool_input": parsed,
            });
            match try_daemon_reflex_detailed(&data_dir, &m_params, 2_500, 0) {
                DaemonRpcResult::Ok(rfx) => {
                    if matches!(
                        rfx.get("decision").and_then(Value::as_str),
                        Some("block" | "deny")
                    ) {
                        let reason = rfx
                            .get("reason")
                            .and_then(Value::as_str)
                            .unwrap_or("Vestige Reflex blocked model switch.");
                        emit_dispatch_output(format_dispatch_pretool_deny(
                            &rt_lower,
                            "OP-MODEL-SWITCH",
                            reason,
                        ));
                    }
                }
                DaemonRpcResult::Timeout(msg)
                | DaemonRpcResult::Unreachable(msg)
                | DaemonRpcResult::ErrorReply(msg)
                | DaemonRpcResult::BadReply(msg) => {
                    emit_dispatch_output(format_dispatch_pretool_deny(
                        &rt_lower,
                        "OP-MODEL-SWITCH-RPC",
                        &format!(
                            "Vestige gate (OP-MODEL-SWITCH-RPC): PreModelSwitch RPC failed ({msg})."
                        ),
                    ));
                }
            }
        }
        return;
    }

    if matches!(
        ev_lower.as_str(),
        "sessionstart"
            | "session_start"
            | "taskresume"
            | "task_resume"
            | "subagentstart"
            | "subagent_start"
            | "subagentstop"
            | "subagent_stop"
            | "posttooluse"
            | "posttoolusefailure"
            | "postinvocation"
            | "precompact"
            | "pre_compact"
            | "precompress"
            | "pre_compress"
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
            "sessionstart" | "session_start" | "taskresume" | "task_resume" => "SessionStart",
            "subagentstart" | "subagent_start" => "SubagentStart",
            "subagentstop" | "subagent_stop" => "SubagentStop",
            "posttoolusefailure" => "PostToolUseFailure",
            "precompact" | "pre_compact" | "precompress" | "pre_compress" => "PreCompact",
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
                        .pointer("/tool_response/llmContent")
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
                check_stop_compiled_rules_for(&data_dir, &session_id, req.agent_id.as_deref(), &stop_msg)
            {
                if write_receipt {
                    req.event = "SubagentStop".into();
                    req.tool_name = "SubagentStop".into();
                    req.data_dir = Some(data_dir.clone());
                    let (dec_ov, via_ov) = if mode == HookMode::Shadow {
                        (Some("AUDIT_STOP"), Some("shadow"))
                    } else {
                        (None, None)
                    };
                    if let Err(err) = append_receipt(
                        &today_receipts_path(&operator_home_dir()),
                        &req,
                        &verdict,
                        dec_ov,
                        via_ov,
                    ) {
                        if !no_enforce {
                            emit_dispatch_output(format_dispatch_stop_block(
                                &rt_lower,
                                &format!(
                                    "Vestige gate (OP-RECEIPT-FAIL): SubagentStop receipt write failed ({err})."
                                ),
                            ));
                            return;
                        }
                        eprintln!("vestige-hook: SubagentStop audit receipt write failed: {err}");
                    }
                }
                if !no_enforce {
                    emit_dispatch_output(format_dispatch_stop_block(&rt_lower, &reason));
                    return;
                }
            }
            if with_reflex {
                if session_id.trim().is_empty() {
                    if strict_profile && !no_enforce {
                        emit_dispatch_output(format_dispatch_stop_block(
                            &rt_lower,
                            "Vestige gate (OP-FAIL-CLOSED): Reflex server unreachable on SubagentStop; blocked fail-closed.",
                        ));
                    }
                    return;
                }
                let sub_deadline = Instant::now() + Duration::from_millis(COLD_START_MS);
                if has_pending_post_spool(&data_dir) {
                    let left_ms = u64::try_from(
                        sub_deadline
                            .saturating_duration_since(Instant::now())
                            .as_millis(),
                    )
                    .unwrap_or(0)
                    .min(800);
                    let _ = // SILENT-OK: SubagentStop proceeds immediately if pending spool replay exceeds 800ms budget
                        replay_pending_post_spool_with_timeout(&data_dir, left_ms, 0);
                }
                let fwd_tool_input = sanitize_tool_input_for_ipc(&forward_subagent_tool_input(
                    canonical_ev,
                    &parsed,
                    req.tool_input,
                ));
                let stop_hook_active = parsed
                    .get("stop_hook_active")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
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
                    "stop_hook_active": stop_hook_active,
                    "last_assistant_message": stop_msg,
                    "tool_input": fwd_tool_input,
                    "tool_response": json_val(&parsed, &["tool_response", "toolResponse"]).cloned().unwrap_or_else(|| json!({})),
                    "stderr": fwd_stderr,
                    "stdout": fwd_stdout,
                    "error": fwd_error_str,
                    "exit_code": exit_code_val,
                });
                let startup_retry_ms = if no_enforce { 0 } else { 1_500 };
                let rpc_budget_ms = u64::try_from(
                    sub_deadline
                        .saturating_duration_since(Instant::now())
                        .as_millis(),
                )
                .unwrap_or(0)
                .clamp(500, BLOCKING_ANSWER_MS);
                let mut sub_rpc = try_daemon_reflex_detailed(
                    &data_dir,
                    &rfx_params,
                    rpc_budget_ms,
                    startup_retry_ms.min(rpc_budget_ms),
                );
                if matches!(sub_rpc, DaemonRpcResult::Unreachable(_)) && !no_enforce {
                    if let Err(err) = try_autostart_daemon(&data_dir) {
                        eprintln!("vestige-hook: daemon autostart failed: {err}");
                    }
                    let retry_budget_ms = u64::try_from(
                        sub_deadline
                            .saturating_duration_since(Instant::now())
                            .as_millis(),
                    )
                    .unwrap_or(0)
                    .min(BLOCKING_ANSWER_MS);
                    if retry_budget_ms >= 250 {
                        sub_rpc = try_daemon_reflex_detailed(
                            &data_dir,
                            &rfx_params,
                            retry_budget_ms,
                            2_000_u64.min(retry_budget_ms),
                        );
                    }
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
                        let out_val = attach_system_message_for_dialect(
                            &rt_lower,
                            canonical_ev,
                            format_dispatch_context(&rt_lower, canonical_ev, ctx_text),
                            sys_msg,
                        );
                        if let Some(out) = out_val {
                            println!("{out}");
                        }
                    }
                    DaemonRpcResult::Timeout(msg) => {
                        if !no_enforce && strict_profile {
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
                        if !no_enforce && strict_profile {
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
                "file": req.file_path.as_deref().unwrap_or(""),
                "cwd": cwd,
                "host": runtime,
                "agent": req.agent_id.as_deref().unwrap_or(""),
                "source": hook_source,
                "trigger": hook_trigger,
                "tool_input": fwd_tool_input,
                "tool_response": json_val(&parsed, &["tool_response", "toolResponse"]).cloned().unwrap_or_else(|| json!({})),
                "stderr": fwd_stderr,
                "stdout": fwd_stdout,
                "error": fwd_error_str,
                "exit_code": exit_code_val,
            });
            let event_budget_ms: u64 = if canonical_ev == "PreCompact" {
                if rt_lower == "cursor" { 3_800 } else { 6_000 }
            } else {
                3_500
            };
            let event_deadline = Instant::now() + Duration::from_millis(event_budget_ms);
            let event_rem_ms = || -> u64 {
                u64::try_from(
                    event_deadline
                        .saturating_duration_since(Instant::now())
                        .as_millis(),
                )
                .unwrap_or(0)
                .min(event_budget_ms)
            };
            let first_rpc_ms = if canonical_ev == "PreCompact" && rt_lower == "cursor" {
                event_rem_ms().min(1_800)
            } else {
                event_rem_ms().min(3_500)
            };
            match try_daemon_reflex_detailed(&data_dir, &rfx_params, first_rpc_ms, 0) {
                DaemonRpcResult::Ok(rfx) => {
                    if matches!(forward_ev, "PostToolUse" | "PostToolUseFailure") {
                        record_ablate_post_tool_use_with_input(
                            &cwd,
                            &session_id,
                            &req.tool_name,
                            req.file_path.as_deref().unwrap_or(""),
                            Some(&fwd_tool_input),
                        );
                    }
                    let base_sys = rfx.get("systemMessage").and_then(Value::as_str);
                    let eff_sys = (no_enforce && canonical_ev == "SessionStart")
                        .then(|| append_system_message(base_sys, ENFORCEMENT_OFF_MSG));
                    let sys_msg = eff_sys.as_deref().or(base_sys);
                    let mut restored_compact_ctx = String::new();
                    if canonical_ev == "PreCompact"
                        && !session_id.is_empty()
                        && matches!(
                            rt_lower.as_str(),
                            "opencode" | "cursor" | "copilot" | "gemini" | "gemini-cli" | "cline"
                        )
                    {
                        let rem_ss = event_rem_ms().min(1_200);
                        if rem_ss > 0 {
                            let ss_compact = json!({
                                "event": "SessionStart",
                                "source": "compact",
                                "session": session_id,
                                "cwd": cwd,
                                "host": runtime,
                                "agent": req.agent_id.as_deref().unwrap_or(""),
                            });
                            match try_daemon_reflex_detailed(&data_dir, &ss_compact, rem_ss, 0) {
                                DaemonRpcResult::Ok(_) => {}
                                DaemonRpcResult::ErrorReply(msg)
                                | DaemonRpcResult::Unreachable(msg)
                                | DaemonRpcResult::Timeout(msg)
                                | DaemonRpcResult::BadReply(msg) => {
                                    eprintln!(
                                        "vestige-hook: synthetic SessionStart(compact) on PreCompact failed: {msg}"
                                    );
                                }
                            }
                        }
                        let rem_pull = event_rem_ms().min(1_200);
                        if rem_pull > 0
                            && matches!(
                                rt_lower.as_str(),
                                "opencode"
                                    | "cline"
                                    | "cursor"
                                    | "copilot"
                                    | "gemini"
                                    | "gemini-cli"
                            )
                        {
                            let pull_restore = json!({
                                "event": "UserPromptSubmit",
                                "session": session_id,
                                "call": format!("compact-restore-{call_id}"),
                                "prompt": "",
                                "cwd": cwd,
                                "host": runtime,
                                "agent": req.agent_id.as_deref().unwrap_or(""),
                            });
                            if let DaemonRpcResult::Ok(pull_rfx) =
                                try_daemon_reflex_detailed(&data_dir, &pull_restore, rem_pull, 0)
                                && let Some(ac) = pull_rfx
                                    .pointer("/hookSpecificOutput/additionalContext")
                                    .or_else(|| pull_rfx.get("context"))
                                    .and_then(Value::as_str)
                                    .map(str::trim)
                                    .filter(|s| !s.is_empty())
                            {
                                restored_compact_ctx = ac.to_string();
                                if matches!(
                                    rt_lower.as_str(),
                                    "cursor" | "copilot" | "gemini" | "gemini-cli"
                                ) {
                                    queue_pending_read_ctx(
                                        &data_dir,
                                        &session_id,
                                        &restored_compact_ctx,
                                    );
                                }
                            }
                        }
                    }
                    let base_ctx = rfx
                        .pointer("/hookSpecificOutput/additionalContext")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    let copilot_post_merged = if rt_lower == "copilot"
                        && canonical_ev == "PostToolUse"
                        && !session_id.is_empty()
                    {
                        drain_pending_read_ctx(&data_dir, &session_id).map(|queued| {
                            if base_ctx.trim().is_empty() {
                                queued
                            } else {
                                format!("{queued}\n\n{base_ctx}")
                            }
                        })
                    } else {
                        None
                    };
                    let ctx_text = if !restored_compact_ctx.is_empty() {
                        restored_compact_ctx.as_str()
                    } else if let Some(merged) = copilot_post_merged.as_deref() {
                        merged
                    } else {
                        base_ctx
                    };
                    let is_claude_default = !matches!(
                        rt_lower.as_str(),
                        "cline"
                            | "codex"
                            | "opencode"
                            | "copilot"
                            | "cursor"
                            | "grok"
                            | "grok-build"
                            | "roo-code"
                            | "kilo-code"
                            | "continue"
                            | "zed"
                            | "amp"
                            | "antigravity"
                            | "agy"
                            | "gemini"
                            | "gemini-cli"
                            | "windsurf"
                            | "devin"
                            | "devin-desktop"
                            | "kiro"
                            | "amazon-q"
                            | "goose"
                            | "crush"
                    );
                    if is_claude_default && canonical_ev == "PreCompact" {
                        let plain = if ctx_text.trim().is_empty() {
                            sys_msg.unwrap_or("")
                        } else {
                            ctx_text
                        };
                        if !plain.trim().is_empty() {
                            println!("{plain}");
                        }
                    } else if is_claude_default && canonical_ev == "PostCompact" {
                        let merged = if ctx_text.trim().is_empty() {
                            sys_msg.map(str::to_string)
                        } else {
                            Some(append_system_message(sys_msg, ctx_text))
                        };
                        if let Some(out) = attach_system_message(None, merged.as_deref()) {
                            println!("{out}");
                        }
                    } else {
                        let out_val = attach_system_message_for_dialect(
                            &rt_lower,
                            canonical_ev,
                            format_dispatch_context(&rt_lower, canonical_ev, ctx_text),
                            sys_msg,
                        );
                        if let Some(out) = out_val {
                            println!("{out}");
                        }
                    }
                }
                ref err_res @ (DaemonRpcResult::Timeout(_)
                | DaemonRpcResult::Unreachable(_)
                | DaemonRpcResult::ErrorReply(_)
                | DaemonRpcResult::BadReply(_)) => {
                    if matches!(forward_ev, "PostToolUse" | "PostToolUseFailure") {
                        record_ablate_post_tool_use_with_input(
                            &cwd,
                            &session_id,
                            &req.tool_name,
                            req.file_path.as_deref().unwrap_or(""),
                            Some(&fwd_tool_input),
                        );
                        if matches!(
                            err_res,
                            DaemonRpcResult::Timeout(_) | DaemonRpcResult::Unreachable(_)
                        ) {
                            spool_pending_post(&data_dir, &session_id, &rfx_params);
                        }
                    } else if with_reflex
                        && matches!(canonical_ev, "SessionStart" | "SubagentStart")
                    {
                        let (off_ctx, off_sys) = render_offline_rules_fallback(&data_dir, &cwd);
                        let eff_sys = (no_enforce && canonical_ev == "SessionStart").then(|| {
                            append_system_message(off_sys.as_deref(), ENFORCEMENT_OFF_MSG)
                        });
                        let sys_msg = eff_sys.as_deref().or(off_sys.as_deref());
                        let out_val = attach_system_message_for_dialect(
                            &rt_lower,
                            canonical_ev,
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
            && let Some(out) = attach_system_message_for_dialect(
                &rt_lower,
                canonical_ev,
                None,
                Some(ENFORCEMENT_OFF_MSG),
            )
        {
            println!("{out}");
        }
        return;
    }

    req.event = "PreToolUse".into();
    if req.data_dir.is_none() {
        req.data_dir = Some(data_dir.clone());
    }
    if let Err(err) = merge_session_completed_tools(&mut req, &data_dir) {
        if strict_profile && mode == HookMode::Enforce && !no_enforce {
            emit_dispatch_output(format_dispatch_pretool_deny(
                &rt_lower,
                "OP-ORDER-STATE-CORRUPT",
                &err,
            ));
            return;
        }
        eprintln!("vestige-hook: ignoring completed-tools state error (fail-open): {err}");
    }
    let hook_t0 = Instant::now();
    let (verdict, receipt) =
        eval_with_permit_and_receipt(&req, write_receipt && !with_reflex, mode);
    if !with_reflex || (verdict.deny && mode == HookMode::Enforce) {
        let final_receipt = if with_reflex && write_receipt && verdict.deny {
            append_receipt_logged(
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
        if !with_reflex {
            emit_dispatch_allow(&rt_lower, None);
        }
    }
    if with_reflex {
        let mut recovery_sys_msg: Option<String> = None;
        let exempt_read = is_fail_closed_exempt_read(&req);
        let cold_deadline = Instant::now() + Duration::from_millis(COLD_START_MS);
        let op_receipts_path = today_receipts_path(&env_dir_or("OPERATOR_HOME", ".operator"));
        let effective_session_id = if session_id.trim().is_empty() {
            if strict_profile {
                String::new()
            } else {
                fallback_session_id(&rt_lower, req.cwd.as_deref(), req.agent_id.as_deref())
            }
        } else {
            session_id.clone()
        };
        let outcome = if effective_session_id.trim().is_empty() {
            ReflexPreToolVerdict::CouldNotCheck {
                reason: "Empty session_id in PreToolUse hook payload; blocked fail-closed.".into(),
                is_timeout: false,
            }
        } else {
            {
                let effective_call_id = if call_id.trim().is_empty() {
                    format!("vh-{}-{}", std::process::id(), now_telemetry_us())
                } else {
                    call_id.trim().to_string()
                };
                let rfx_params = json!({
                    "event": "PreToolUse",
                    "session": effective_session_id,
                    "call": effective_call_id,
                    "tool": req.tool_name,
                    "command": req.command.as_deref().unwrap_or(""),
                    "file": req.file_path.as_deref().unwrap_or(""),
                    "cwd": req.cwd.as_deref().unwrap_or(""),
                    "host": runtime,
                    "agent": req.agent_id.as_deref().unwrap_or(""),
                    "completed_tools": req.completed_tools,
                    "synthetic_probe": parsed
                        .get("synthetic_probe")
                        .and_then(Value::as_bool)
                        .unwrap_or(false),
                    "tool_input": sanitize_tool_input_for_ipc(&req.tool_input),
                });
                let mut rpc = try_daemon_reflex_detailed_with_reload(
                    &data_dir,
                    &rfx_params,
                    BLOCKING_ANSWER_MS,
                    0,
                    !exempt_read && !no_enforce,
                );
                if matches!(rpc, DaemonRpcResult::Unreachable(_)) && !exempt_read && !no_enforce {
                    let start_res = try_autostart_daemon(&data_dir);
                    if matches!(start_res, Ok(true)) {
                        let left = cold_deadline.saturating_duration_since(Instant::now());
                        let left_ms = u64::try_from(left.as_millis())
                            .unwrap_or(BLOCKING_ANSWER_MS)
                            .clamp(250, BLOCKING_ANSWER_MS);
                        rpc = try_daemon_reflex_detailed_with_reload(
                            &data_dir,
                            &rfx_params,
                            left_ms,
                            2_000_u64.min(left_ms),
                            false,
                        );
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
                evaluate_reflex_pretool_reply(rpc, &effective_call_id, &effective_session_id)
            }
        };
        let gate_latency_us = u32::try_from(hook_t0.elapsed().as_micros()).unwrap_or(u32::MAX);
        match outcome {
            ReflexPreToolVerdict::Allow { context } => {
                let allow_verdict = EvalVerdict {
                    deny: false,
                    rule_id: verdict.rule_id.clone(),
                    owasp_asi: verdict.owasp_asi.clone(),
                    reason: verdict.reason,
                    latency_us: u64::from(gate_latency_us),
                };
                let allow_receipt = write_receipt
                    .then(|| {
                        append_receipt_logged(&op_receipts_path, &req, &allow_verdict, None, None)
                    })
                    .flatten();
                if write_receipt && allow_receipt.is_none() && !exempt_read {
                    let fail_v = EvalVerdict {
                        deny: true,
                        rule_id: Some("OP-RECEIPT-FAIL".into()),
                        owasp_asi: Some("ASI09".into()),
                        reason: "Operator receipt could not be written; mutating call blocked fail-closed.".into(),
                        latency_us: u64::from(gate_latency_us),
                    };
                    emit_pre_tool_telemetry(
                        &data_dir,
                        runtime,
                        &req,
                        &fail_v,
                        gate_latency_us,
                        None,
                    );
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
                let read_ctx = context.or_else(|| {
                    exempt_read
                        .then(|| {
                            let mut paths = req.extra_paths.clone();
                            if let Some(ref fp) = req.file_path {
                                paths.push(fp.clone());
                            }
                            offline_read_receipts_for_paths(&data_dir, &paths)
                        })
                        .flatten()
                });
                let merged_read_ctx =
                    if matches!(rt_lower.as_str(), "cursor" | "copilot") && !session_id.is_empty() {
                        match (drain_pending_read_ctx(&data_dir, &session_id), read_ctx) {
                        (Some(q), Some(c)) => Some(format!("{q}\n\n{c}")),
                        (Some(q), None) => Some(q),
                        (None, c) => c,
                    }
                } else {
                    read_ctx
                };
                let ctx_out = merged_read_ctx.and_then(|ctx| {
                    if matches!(
                        rt_lower.as_str(),
                        "antigravity" | "agy" | "gemini" | "gemini-cli"
                    ) {
                        queue_pending_read_ctx(&data_dir, &session_id, &ctx);
                    }
                    format_dispatch_context(&rt_lower, "PreToolUse", &ctx)
                });
                emit_dispatch_allow(&rt_lower, ctx_out);
            }
            ReflexPreToolVerdict::Deny {
                reason,
                owner_policy,
            } => {
                let rule_code = extract_reflex_rule_code(&reason);
                let is_demoted = !no_enforce
                    && !strict_profile
                    && !owner_policy
                    && !seatbelt::is_default_seatbelt_rule(&rule_code);
                let deny_verdict = EvalVerdict {
                    deny: !no_enforce && !is_demoted,
                    rule_id: Some(rule_code.clone()),
                    owasp_asi: Some(rule_owasp_asi(&rule_code).to_string()),
                    reason: reason.clone(),
                    latency_us: u64::from(gate_latency_us),
                };
                let decision_label = if is_demoted {
                    Some("ADVISED")
                } else if no_enforce {
                    Some("SHADOW")
                } else {
                    Some("STOP")
                };
                let stop_receipt = write_receipt
                    .then(|| {
                        append_receipt_logged(
                            &op_receipts_path,
                            &req,
                            &deny_verdict,
                            decision_label,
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
                if no_enforce {
                    emit_dispatch_allow(&rt_lower, None);
                } else if is_demoted {
                    emit_dispatch_allow(&rt_lower, None);
                } else {
                    emit_dispatch_output(format_dispatch_pretool_deny(
                        &rt_lower, &rule_code, &reason,
                    ));
                }
            }
            ReflexPreToolVerdict::CouldNotCheck { reason, is_timeout } => {
                if !no_enforce
                    && let Some((lease_rule, lease_reason)) =
                        seatbelt::check_local_lease_offline(&data_dir, &effective_session_id, &req)
                {
                    emit_dispatch_output(format_dispatch_pretool_deny(
                        &rt_lower,
                        lease_rule,
                        &lease_reason,
                    ));
                    return;
                }
                if no_enforce || exempt_read || !strict_profile {
                    if !no_enforce && !exempt_read {
                        eprintln!(
                            "vestige-hook: PreToolUse reflex unavailable ({reason}); allowing fail-open (set VESTIGE_PROFILE=strict for fail-closed)."
                        );
                    }
                    let read_ctx = exempt_read
                        .then(|| {
                            let mut paths = req.extra_paths.clone();
                            if let Some(ref fp) = req.file_path {
                                paths.push(fp.clone());
                            }
                            offline_read_receipts_for_paths(&data_dir, &paths)
                        })
                        .flatten();
                    let ctx_out = read_ctx.and_then(|ctx| {
                        if matches!(
                            rt_lower.as_str(),
                            "antigravity" | "agy" | "gemini" | "gemini-cli"
                        ) {
                            queue_pending_read_ctx(&data_dir, &session_id, &ctx);
                        }
                        format_dispatch_context(&rt_lower, "PreToolUse", &ctx)
                    });
                    emit_dispatch_allow(&rt_lower, ctx_out);
                } else if strict_profile && !no_enforce && !exempt_read {
                    let rule_code = if is_timeout {
                        "OP-HOOK-TIMEOUT"
                    } else {
                        "OP-DAEMON-UNREACHABLE"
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
                            append_receipt_logged(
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
                        "OP-DAEMON-UNREACHABLE",
                        &format!("Vestige gate (OP-DAEMON-UNREACHABLE): {reason}"),
                        recovery_sys_msg.as_deref(),
                    );
                } else {
                    let allow_receipt = write_receipt
                        .then(|| {
                            append_receipt_logged(&op_receipts_path, &req, &verdict, None, None)
                        })
                        .flatten();
                    emit_pre_tool_telemetry(
                        &data_dir,
                        runtime,
                        &req,
                        &verdict,
                        gate_latency_us,
                        allow_receipt.as_ref(),
                    );
                    let read_ctx = exempt_read
                        .then(|| {
                            let mut paths = req.extra_paths.clone();
                            if let Some(ref fp) = req.file_path {
                                paths.push(fp.clone());
                            }
                            offline_read_receipts_for_paths(&data_dir, &paths)
                        })
                        .flatten();
                    let ctx_out = read_ctx.and_then(|ctx| {
                        if matches!(
                            rt_lower.as_str(),
                            "antigravity" | "agy" | "gemini" | "gemini-cli"
                        ) {
                            queue_pending_read_ctx(&data_dir, &session_id, &ctx);
                        }
                        format_dispatch_context(&rt_lower, "PreToolUse", &ctx)
                    });
                    emit_dispatch_allow(&rt_lower, ctx_out);
                }
            }
        }
    }
}

fn main() {
    std::panic::set_hook(Box::new(|info| {
        let argv: Vec<String> = std::env::args().map(|a| a.to_ascii_lowercase()).collect();
        let (rt_lower, is_stop) = if argv.get(1).map(String::as_str) == Some("dispatch") {
            let ev = argv.get(3).map_or("", String::as_str);
            (
                argv.get(2).cloned().unwrap_or_default(), // SILENT-OK: missing dispatch runtime arg falls back to empty string fail-closed
                matches!(
                    ev,
                    "stop"
                        | "agentstop"
                        | "afteragent"
                        | "afteragentresponse"
                        | "taskcomplete"
                        | "subagentstop"
                        | "subagent_stop"
                        | "post_cascade_response"
                ),
            )
        } else if let Some(src_idx) = argv.iter().position(|a| a == "--source") {
            (argv.get(src_idx + 1).cloned().unwrap_or_default(), false) // SILENT-OK: missing --source value falls back to empty string fail-closed
        } else {
            (String::new(), false)
        };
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
#[path = "main/tests.rs"]
mod registry_gate_tests;

#[cfg(test)]
mod git_config_hygiene_tests {
    use super::*;
    use crate::git_hygiene::check_git_hygiene;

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
            strict_profile: false,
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
