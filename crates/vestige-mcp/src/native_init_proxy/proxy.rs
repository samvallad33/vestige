use super::{
    Arc, BufRead, BufReader, Command, GuardAuthority, GuardDecision, GuardEvalRequest,
    GuardEvalVerdict, Mutex, Path, PoisonError, Stdio, SystemTime, UNIX_EPOCH, Value, Write,
    append_receipt_o1, compute_action_digest, evaluate_gate_request, extra_rule_dirs_for,
    extract_proxy_fields, format_stop_stderr, json, operator_home_dir, registered_rule_dirs,
    today_receipts_path, try_consume_single_use_permit,
};

/// Evaluate one JSON-RPC line inside the `vestige proxy` MCP stdio firewall.
pub fn evaluate_proxy_jsonrpc_line(
    line: &str,
    data_dir: &Path,
    runtime: &str,
    write_receipt: bool,
) -> (bool, String) {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return (true, String::new());
    }
    let msg: Value = match serde_json::from_str(trimmed) {
        Ok(v) => v,
        Err(err) => {
            let reason = format!("OP-PARSE-FAIL: rejected unparseable JSON-RPC line: {err}");
            tracing::error!("{reason}");
            let resp = json!({
                "jsonrpc": "2.0",
                "id": Value::Null,
                "error": {
                    "code": -32700,
                    "message": reason,
                }
            });
            return (false, format!("{resp}\n"));
        }
    };
    if !msg.is_object() {
        let reason = if msg.is_array() {
            "OP-BATCH-DENIED: JSON-RPC batch arrays are rejected fail-closed by vestige proxy."
        } else {
            "OP-PARSE-FAIL: JSON-RPC request must be a JSON object."
        };
        tracing::error!("{reason}");
        let resp = json!({
            "jsonrpc": "2.0",
            "id": Value::Null,
            "error": {
                "code": -32600,
                "message": reason,
            }
        });
        return (false, format!("{resp}\n"));
    }
    if msg.get("method").and_then(Value::as_str) != Some("tools/call") {
        return (true, format!("{trimmed}\n"));
    }

    let req_id = msg.get("id").cloned().unwrap_or(Value::Null);
    let params = msg.get("params").cloned().unwrap_or_else(|| json!({}));
    let tool_name = params
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let tool_args = params
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| json!({}));
    let meta_passport = params
        .get("_meta")
        .and_then(|m| m.get("passportToken").or_else(|| m.get("passport_token")))
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| {
            std::env::var(vestige_hook::passport::PASSPORT_ENV_VAR)
                .ok()
                .filter(|s| !s.trim().is_empty())
        });

    let (command, file_path) = extract_proxy_fields(&tool_args);
    let cwd = tool_args
        .get("cwd")
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| {
            std::env::current_dir()
                .ok()
                .map(|p| p.display().to_string())
        });

    let authority = if meta_passport.is_some() {
        GuardAuthority::Subagent
    } else {
        GuardAuthority::Agent
    };
    let req = GuardEvalRequest {
        event: "PreToolUse".to_string(),
        runtime: runtime.to_string(),
        payload_json: tool_args.to_string(),
        tool_name,
        command,
        file_path,
        cwd,
        session_id: format!("proxy-{}", std::process::id()),
        authority,
        deterministic_rule_hit: None,
        completed_tools: Vec::new(),
        parse_error: false,
        passport_token: meta_passport.clone(),
        agent_id: None,
    };

    let mut verdict = evaluate_proxy_data_dir_gates(data_dir, &req, meta_passport.as_deref())
        .unwrap_or_else(|| evaluate_gate_request(req.clone()));
    if verdict.decision != GuardDecision::Allow
        && try_consume_single_use_permit(&operator_home_dir(), &compute_action_digest(&req))
    {
        verdict = GuardEvalVerdict::allow("vestige-owner-permit", verdict.latency_us);
    }

    let receipt = if write_receipt {
        match append_receipt_o1(&today_receipts_path(&operator_home_dir()), &req, &verdict) {
            Ok(r) => {
                crate::native_gate::emit_pre_tool_telemetry_to_dir(
                    data_dir,
                    &req,
                    &verdict,
                    Some(&r),
                );
                Some(r)
            }
            Err(err) => {
                let reason =
                    format!("OP-RECEIPT-WRITE-FAILED: failed to persist proxy receipt: {err}");
                tracing::error!("{reason}");
                let resp = json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "isError": true,
                        "content": [{ "type": "text", "text": reason }],
                    }
                });
                return (false, format!("{resp}\n"));
            }
        }
    } else {
        None
    };

    if verdict.decision != GuardDecision::Allow {
        let stop_text = format_stop_stderr(&verdict, receipt.as_ref(), &req);
        let resp = json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "isError": true,
                "content": [{ "type": "text", "text": stop_text }],
            }
        });
        return (false, format!("{resp}\n"));
    }

    (true, format!("{trimmed}\n"))
}

pub(super) fn evaluate_proxy_data_dir_gates(
    data_dir: &Path,
    req: &GuardEvalRequest,
    passport_token: Option<&str>,
) -> Option<GuardEvalVerdict> {
    if let Some(raw_tok) = passport_token {
        match vestige_hook::passport::SubagentPassport::decode_token(raw_tok) {
            Ok(passport) => {
                let secret =
                    match vestige_hook::passport::try_derive_store_passport_secret(data_dir) {
                        Ok(s) => s,
                        Err(err) => {
                            return Some(GuardEvalVerdict::deny(
                                "vestige-passport-gate",
                                "OP-PASSPORT",
                                Some("ASI03".to_string()),
                                format!("SubagentPassport root key unavailable fail-closed: {err}"),
                                0,
                            ));
                        }
                    };
                let tool_low = req.tool_name.to_ascii_lowercase();
                let is_mut = ["write", "edit", "replace", "patch", "remember", "curate"]
                    .iter()
                    .any(|k| tool_low.contains(k))
                    || req.command.is_some();
                let now_ms = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX));
                let cap_ctx = vestige_hook::passport::CapabilityContext {
                    tool_name: req.tool_name.clone(),
                    target_path: req.file_path.clone(),
                    p2p_namespace: None,
                    now_ms,
                    is_mutation: is_mut,
                };
                if let Err(code) = passport.verify_in_cwd(
                    &secret,
                    &cap_ctx,
                    req.cwd.as_deref().map(Path::new),
                    &[],
                ) {
                    return Some(GuardEvalVerdict::deny(
                        "vestige-passport-gate",
                        "OP-PASSPORT",
                        Some("ASI03".to_string()),
                        format!(
                            "SubagentPassport `{}` denied `{}`: {code}",
                            passport.passport_id, req.tool_name
                        ),
                        0,
                    ));
                }
            }
            Err(code) => {
                return Some(GuardEvalVerdict::deny(
                    "vestige-passport-gate",
                    "OP-PASSPORT",
                    Some("ASI03".to_string()),
                    format!("SubagentPassport token rejected fail-closed ({code})."),
                    0,
                ));
            }
        }
    }

    let extra_dirs = match extra_rule_dirs_for(req, registered_rule_dirs()) {
        Ok(dirs) => dirs,
        Err(verdict) => return Some(*verdict),
    };
    let compiled = match vestige_hook::rules::try_load_merged_snapshot(data_dir, &extra_dirs) {
        Ok(c) => c,
        Err(err) => {
            return Some(GuardEvalVerdict::deny(
                "vestige-rule-gate",
                "OP-RULES-CORRUPT",
                Some("ASI01".to_string()),
                err.to_string(),
                0,
            ));
        }
    };
    if !compiled.rules.is_empty() {
        let engine = match vestige_hook::rules::RuleEngine::try_new(&compiled) {
            Ok(e) => e,
            Err(err) => {
                return Some(GuardEvalVerdict::deny(
                    "vestige-rule-gate",
                    "OP-RULES-CORRUPT",
                    Some("ASI01".to_string()),
                    err.to_string(),
                    0,
                ));
            }
        };
        let payload_opt = (!req.payload_json.is_empty()).then_some(req.payload_json.as_str());
        let mut violations = engine.evaluate_tool_payload(
            &req.tool_name,
            req.file_path.as_deref(),
            payload_opt,
            req.command.as_deref(),
            req.cwd.as_deref().map(Path::new),
        );
        if violations.is_empty() {
            violations = engine.evaluate_tool_order(
                &req.tool_name,
                req.command.as_deref(),
                &req.completed_tools,
            );
        }
        if let Some(hit) = violations.first() {
            return Some(GuardEvalVerdict::deny(
                "vestige-compiled-rules",
                "MEM-RULE",
                Some("ASI01".to_string()),
                format!(
                    "{} [rule={}, source={}]",
                    hit.summary, hit.rule_id, hit.source_memory_id
                ),
                0,
            ));
        }
    }
    None
}

/// Run the native Rust MCP stdio firewall wrapping `<child_argv[0]> [child_argv[1..]...]`.
pub fn run_mcp_stdio_proxy(
    data_dir: &Path,
    runtime: &str,
    child_argv: &[String],
) -> Result<i32, String> {
    let Some((prog, args)) = child_argv.split_first() else {
        return Err("vestige proxy requires a downstream command after `--`".into());
    };
    let mut child = Command::new(prog)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .map_err(|e| format!("vestige proxy failed to spawn `{prog}`: {e}"))?;

    let mut child_stdin = child
        .stdin
        .take()
        .ok_or_else(|| "failed to open child stdin".to_string())?;
    let child_stdout = child
        .stdout
        .take()
        .ok_or_else(|| "failed to open child stdout".to_string())?;

    let out_mutex: Arc<Mutex<std::io::Stdout>> = Arc::new(Mutex::new(std::io::stdout()));
    let out_relay = Arc::clone(&out_mutex);
    let relay_handle = std::thread::spawn(move || {
        for line in BufReader::new(child_stdout).lines() {
            let Ok(text) = line else {
                break;
            };
            let mut guard = out_relay.lock().unwrap_or_else(PoisonError::into_inner);
            if writeln!(guard, "{text}").is_err() || guard.flush().is_err() {
                break;
            }
        }
    });

    let stdin = std::io::stdin();
    for line in BufReader::new(stdin.lock()).lines() {
        let Ok(raw_line) = line else {
            break;
        };
        if raw_line.trim().is_empty() {
            continue;
        }
        let (forward, payload) = evaluate_proxy_jsonrpc_line(&raw_line, data_dir, runtime, true);
        if forward {
            if child_stdin.write_all(payload.as_bytes()).is_err() || child_stdin.flush().is_err() {
                break;
            }
        } else {
            let mut guard = out_mutex.lock().unwrap_or_else(PoisonError::into_inner);
            let _ = guard.write_all(payload.as_bytes());
            let _ = guard.flush();
        }
    }
    drop(child_stdin);
    let _ = relay_handle.join();
    let status = child
        .wait()
        .map_err(|e| format!("vestige proxy wait failed: {e}"))?;
    Ok(status.code().unwrap_or(1))
}
