use super::*;

#[allow(dead_code)]
#[allow(dead_code)]
pub(super) fn check_stop_compiled_rules(
    data_dir: &Path,
    session_id: &str,
    assistant_msg: &str,
) -> Option<(String, EvalVerdict)> {
    check_stop_compiled_rules_for(data_dir, session_id, None, assistant_msg)
}

pub(super) fn check_stop_compiled_rules_for(
    data_dir: &Path,
    session_id: &str,
    agent_id: Option<&str>,
    assistant_msg: &str,
) -> Option<(String, EvalVerdict)> {
    let extra = resolve_extra_rule_dirs(data_dir);
    check_stop_compiled_rules_in_for(data_dir, session_id, agent_id, assistant_msg, extra)
}

/// [`check_stop_compiled_rules`] with the extra stores already looked up.
#[cfg(test)]
pub(super) fn check_stop_compiled_rules_in(
    data_dir: &Path,
    session_id: &str,
    assistant_msg: &str,
    extra: Result<Vec<PathBuf>, UnreadableRegistry>,
) -> Option<(String, EvalVerdict)> {
    check_stop_compiled_rules_in_for(data_dir, session_id, None, assistant_msg, extra)
}

pub(super) fn check_stop_compiled_rules_in_for(
    data_dir: &Path,
    session_id: &str,
    agent_id: Option<&str>,
    assistant_msg: &str,
    extra: Result<Vec<PathBuf>, UnreadableRegistry>,
) -> Option<(String, EvalVerdict)> {
    let started = Instant::now();
    if assistant_msg.trim().is_empty() {
        reset_stop_rule_blocks(data_dir, session_id, agent_id);
        return None;
    }
    let loaded = extra
        .map_err(|broken| broken.error)
        .and_then(|dirs| vestige_hook::rules::try_load_merged_snapshot(data_dir, &dirs));
    let snap = match loaded {
        Ok(s) => s,
        Err(err) => {
            if let Some(copy_path) = vestige_hook::rules::preserve_corrupt_snapshot_copy(data_dir) {
                eprintln!(
                    "vestige-hook: preserved corrupt rules snapshot at {}",
                    copy_path.display()
                );
            }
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
    let raw_violations = engine.evaluate_stop_message(assistant_msg);
    if raw_violations.is_empty() {
        reset_stop_rule_blocks(data_dir, session_id, agent_id);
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
    let violations: Vec<_> = raw_violations
        .into_iter()
        .filter(|v| {
            !vestige_hook::rules::waivers::is_waived(&waivers, &[&v.rule_id, &v.source_memory_id])
        })
        .collect();
    if violations.is_empty() {
        reset_stop_rule_blocks(data_dir, session_id, agent_id);
        return None;
    }
    let counter_path = stop_block_counter_path(data_dir, session_id, agent_id);
    let prev_blocks = fs::read_to_string(&counter_path)
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok())
        .unwrap_or(0);
    if prev_blocks >= 2 {
        eprintln!(
            "vestige-hook: allowing stop after {prev_blocks} consecutive compiled-rule blocks to prevent infinite loop"
        );
        reset_stop_rule_blocks(data_dir, session_id, agent_id);
        return None;
    }
    let next_blocks = prev_blocks.saturating_add(1);
    if let Some(parent) = counter_path.parent()
        && let Err(err) = fs::create_dir_all(parent)
    {
        eprintln!(
            "vestige-hook: failed creating stop counter dir {}: {err}",
            parent.display()
        );
    }
    if let Err(err) = fs::write(&counter_path, next_blocks.to_string()) {
        eprintln!(
            "vestige-hook: failed writing stop counter {}: {err}",
            counter_path.display()
        );
    }
    let mut reason = format!(
        "Stop block #{next_blocks} | Open debts ({}):",
        violations.len()
    );
    for (idx, v) in violations.iter().take(3).enumerate() {
        let rule_full = full_offline_rule_text(data_dir, &v.source_memory_id, &v.summary);
        let _ = write!(
            reason,
            "\n{}. Vestige Active Rule Gate [MEM-RULE] [{} / {}] {} (matched: `{}`). Remediation: {} Causal context: exhume(handle=\"{}\"). Clear with: rewrite your final reply without `{}` (or the owner can run `vestige waive {}` in a terminal).",
            idx + 1,
            v.rule_id,
            v.source_memory_id,
            rule_full,
            v.matched_snippet,
            v.remediation,
            v.source_memory_id,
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

pub(super) fn has_active_stop_output_rules(data_dir: &Path) -> Result<bool, String> {
    let extra = resolve_extra_rule_dirs(data_dir).map_err(|broken| broken.error.to_string())?;
    let snap = vestige_hook::rules::try_load_merged_snapshot(data_dir, &extra)
        .map_err(|e| e.to_string())?;
    Ok(snap.rules.iter().any(|r| {
        matches!(
            r.surface,
            vestige_hook::rules::RuleSurface::AllOutput
                | vestige_hook::rules::RuleSurface::PublicCopy
        )
    }))
}

pub(super) fn emit_dispatch_stop_block_with_sys(
    rt_lower: &str,
    reason: &str,
    system_message: Option<&str>,
) {
    let combined_reason = if matches!(rt_lower, "antigravity" | "agy") {
        system_message
            .map(str::trim)
            .filter(|sm| !sm.is_empty() && !reason.contains(sm))
            .map_or_else(|| reason.to_string(), |sm| format!("{reason} [{sm}]"))
    } else {
        reason.to_string()
    };
    let (code, mut stdout_json, stderr_msg) =
        format_dispatch_stop_block(rt_lower, &combined_reason);
    if !matches!(rt_lower, "antigravity" | "agy")
        && let (Some(sm), Some(Value::Object(map))) = (system_message, &mut stdout_json)
        && !sm.trim().is_empty()
    {
        map.insert("systemMessage".into(), json!(sm));
    }
    emit_dispatch_output((code, stdout_json, stderr_msg));
}

pub(super) fn trim_ipc_field_str(raw: &str, max_bytes: usize) -> String {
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

pub(super) fn sanitize_tool_input_for_ipc(v: &Value) -> Value {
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

pub(super) fn pending_post_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("reflex").join("pending_post")
}

pub(super) fn spool_pending_post(data_dir: &Path, session_id: &str, params: &Value) {
    let dir = pending_post_dir(data_dir);
    if fs::create_dir_all(&dir).is_err() {
        return;
    }
    let lock_path = dir.join(".replay.lock");
    let _lock_guard = fs::OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(&lock_path)
        .ok() // SILENT-OK: lock open failure falls through to best-effort spool append
        .and_then(|lf| {
            let deadline = Instant::now() + Duration::from_millis(500);
            loop {
                if lf.try_lock().is_ok() {
                    return Some(lf);
                }
                if Instant::now() >= deadline {
                    return None;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
        });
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
    if let Ok(mut fh) = fs::OpenOptions::new().create(true).append(true).open(&path)
        && let Err(err) = writeln!(fh, "{line}").and_then(|()| fh.flush())
    {
        eprintln!(
            "vestige-hook: failed spooling pending post to {}: {err}",
            path.display()
        );
    }
}

fn quarantine_poison_line(dir: &Path, src_name: &str, raw_line: &str, reason: &str) {
    let qdir = dir.join("quarantine");
    if fs::create_dir_all(&qdir).is_err() {
        return;
    }
    let bad = qdir.join(format!("{src_name}.bad"));
    if let Ok(mut fh) = fs::OpenOptions::new().create(true).append(true).open(&bad) {
        let _ = writeln!(fh, "# reason: {reason}\n{raw_line}"); // SILENT-OK: best-effort poison-pill quarantine log
    }
}

const MAX_SPOOL_ATTEMPTS: u64 = 3;

pub(super) fn replay_pending_post_spool_with_timeout(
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
    if files.is_empty() {
        return Ok(());
    }
    files.sort();
    // Non-blocking lockfile prevents concurrent hook bursts from stampeding the same spool file.
    let _lock_guard = match fs::OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(dir.join(".replay.lock"))
    {
        Ok(fh) => {
            if fh.try_lock().is_err() {
                return Ok(());
            }
            Some(fh)
        }
        Err(err) => {
            eprintln!("vestige-hook: could not open spool replay lock: {err}");
            None
        }
    };
    let deadline = Instant::now() + Duration::from_millis(timeout_ms);
    for path in files {
        let src_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("spool")
            .to_string();
        let raw = match fs::read_to_string(&path) {
            Ok(r) => r,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(format!("read `{}` failed: {e}", path.display())),
        };
        let lines: Vec<String> = raw
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(ToString::to_string)
            .collect();
        if lines.is_empty() {
            let _ = fs::remove_file(&path);
            continue;
        }
        let mut deferred: Vec<String> = Vec::new();
        let mut abort_err: Option<String> = None;
        for (idx, line) in lines.iter().enumerate() {
            let Ok(mut val) = serde_json::from_str::<Value>(line) else {
                quarantine_poison_line(&dir, &src_name, line, "invalid_json");
                continue;
            };
            let attempts = val
                .as_object_mut()
                .and_then(|obj| obj.remove("_spool_attempts"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let rem_ms = u64::try_from(
                deadline
                    .saturating_duration_since(Instant::now())
                    .as_millis(),
            )
            .unwrap_or(0);
            if rem_ms == 0 {
                deferred.extend(lines.get(idx..).unwrap_or(&[]).iter().cloned());
                abort_err =
                    Some("spool replay budget exhausted; deferred remaining entries".into());
                break;
            }
            let per_line_ms = rem_ms.min(600);
            let per_call_retry = startup_retry_ms.min(per_line_ms);
            match try_daemon_reflex_detailed(data_dir, &val, per_line_ms, per_call_retry) {
                DaemonRpcResult::Ok(_) => {}
                DaemonRpcResult::ErrorReply(msg) | DaemonRpcResult::BadReply(msg) => {
                    quarantine_poison_line(&dir, &src_name, line, &msg);
                }
                DaemonRpcResult::Timeout(msg) | DaemonRpcResult::Unreachable(msg) => {
                    let next_attempts = attempts.saturating_add(1);
                    if next_attempts >= MAX_SPOOL_ATTEMPTS {
                        quarantine_poison_line(
                            &dir,
                            &src_name,
                            line,
                            &format!("max_retries_exceeded({next_attempts}): {msg}"),
                        );
                        continue;
                    }
                    if let Some(obj) = val.as_object_mut() {
                        obj.insert("_spool_attempts".to_string(), Value::from(next_attempts));
                    }
                    if let Ok(updated) = serde_json::to_string(&val) {
                        deferred.push(updated);
                    }
                    deferred.extend(lines.get(idx + 1..).unwrap_or(&[]).iter().cloned());
                    abort_err = Some(format!(
                        "failed replaying offline PostToolUse spool ({msg}); attempt {next_attempts}/{MAX_SPOOL_ATTEMPTS}"
                    ));
                    break;
                }
            }
        }
        if deferred.is_empty() {
            let _ = fs::remove_file(&path); // SILENT-OK: best-effort cleanup of drained spool file
        } else {
            let body = deferred.join("\n");
            let _ = fs::write(&path, format!("{body}\n")); // SILENT-OK: persist remaining spool lines with updated retry counters
        }
        if let Some(err) = abort_err {
            return Err(err);
        }
    }
    Ok(())
}

pub(super) fn has_pending_post_spool(data_dir: &Path) -> bool {
    fs::read_dir(pending_post_dir(data_dir)).is_ok_and(|mut rd| {
        rd.any(|e| {
            e.is_ok_and(|ent| ent.path().extension().and_then(|s| s.to_str()) == Some("jsonl"))
        })
    })
}

pub(super) fn extract_reflex_rule_code(reason: &str) -> String {
    if reason.contains("[CORRUPT-STATE]") {
        return "OP-LEASE-CORRUPT".to_string();
    }
    if reason.contains("[HALT ") || reason.contains("[HALT]") || reason.contains("[STEER-HALT") {
        return "OP-LEASE-HALT".to_string();
    }
    if reason.contains("[SCOPE ") || reason.contains("[SCOPE]") {
        return "OP-LEASE-SCOPE".to_string();
    }
    if reason.contains("[CMD-DENY ") || reason.contains("[CMD-DENY]") {
        return "OP-LEASE-CMD".to_string();
    }
    if reason.contains("[BUDGET ") || reason.contains("[BUDGET]") {
        return "OP-LEASE-BUDGET".to_string();
    }
    if reason.contains("[CIRCUIT-BREAKER ") || reason.contains("[CIRCUIT-BREAKER]") {
        return "OP-LEASE-CIRCUIT".to_string();
    }
    if reason.contains("[MUTEX ") || reason.contains("[MUTEX]") {
        return "OP-LEASE-MUTEX".to_string();
    }
    const KNOWN: &[&str] = &[
        "OP-REJECTED-ALT",
        "OP-TEST-LOCK",
        "OP-INCIDENT-LOCK",
        "OP-CMD-RULE",
        "ANTI-SPIRAL",
        "OP-CAUSAL-FIRST",
        "OP-WALK-REQUIRED",
        "OP-LIFECYCLE-HOOK",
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
        let raw_bracket = reason.get(start + 1..start + 1 + end_rel).unwrap_or("");
        let cand = raw_bracket.split_whitespace().next().unwrap_or("");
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

pub(super) fn full_offline_rule_text(data_dir: &Path, mem_id: &str, fallback: &str) -> String {
    let items = match vestige_hook::rules::load_offline_rules_context(data_dir) {
        Ok(items) => items,
        Err(err) => {
            eprintln!(
                "vestige-hook: failed loading offline rules context {}: {err}",
                data_dir.display()
            );
            return fallback.to_string();
        }
    };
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
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| fallback.to_string())
}

pub(super) fn format_stop_stderr(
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
        "OPERATOR: STOPPED ({rule} {asi}): {} Receipt: {receipt_short}\nNext: do not retry it; call exhume(handle=\"op-receipt-{receipt_short}\") to inspect the receipt before proposing an alternative.\nProof: exhume(handle=\"op-receipt-{receipt_short}\") | Rule: exhume(handle=\"op-rule-{rule}\") | ALLOW ONCE {action_digest}",
        verdict.reason
    )
}

pub(super) fn format_dispatch_deny(
    rt_lower: &str,
    is_stop: bool,
    msg: &str,
) -> (i32, Option<Value>, Option<String>) {
    match rt_lower {
        // Antigravity only keeps the agent running on "continue"; any other value lets it stop.
        "antigravity" | "agy" if is_stop => (
            0,
            Some(json!({ "decision": "continue", "reason": msg })),
            None,
        ),
        "antigravity" | "agy" | "gemini" | "gemini-cli" => {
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
        "opencode" if is_stop => (0, Some(json!({ "decision": "block", "reason": msg })), None),
        "opencode" => (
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
        "cline" => (
            0,
            Some(json!({ "cancel": true, "errorMessage": msg })),
            None,
        ),
        "devin" | "devin-desktop" => (0, Some(json!({ "decision": "block", "reason": msg })), None),
        "windsurf" | "kiro" | "amazon-q" | "goose" | "crush" => (2, None, Some(msg.to_string())),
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

#[path = "stop_rules/ablate.rs"]
mod ablate;
pub(crate) use ablate::{maybe_run_stop_ablate, record_ablate_post_tool_use_with_input};
