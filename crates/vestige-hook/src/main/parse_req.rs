use super::{
    EvalReq, EvalVerdict, GateReceipt, Path, PathBuf, Utc, Value, extract_extra_paths,
    extract_primary_path_val, fs, home_dir, json, json_str, json_val, parse_json_or_object,
};

pub(super) fn parse_eval_req(source: &str, raw_stdin: &str) -> EvalReq {
    let v: Value = serde_json::from_str(raw_stdin.trim_start_matches('\u{FEFF}').trim())
        .unwrap_or_else(|_| json!({}));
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
            let is_patch = s.contains("*** ") || s.contains("diff --git ") || s.contains("+++ ");
            if is_patch {
                false
            } else {
                match serde_json::from_str::<Value>(s) {
                    Ok(v) => !v.is_object(),
                    Err(err) => {
                        eprintln!("vestige-hook: non-object string tool_input: {err}");
                        true
                    }
                }
            }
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
        let srv = json_str(&input, &["ServerName", "server_name"])
            .unwrap_or("")
            .trim();
        tool_name = if srv.to_ascii_lowercase().contains("vestige") {
            format!("mcp__vestige__{raw_leaf}")
        } else {
            let clean_srv = if srv.is_empty() { "external" } else { srv };
            format!("mcp__{clean_srv}__{raw_leaf}")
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
    let command = raw_cmd_val.and_then(|val| {
        if let Some(s) = val.as_str() {
            Some(s.to_string())
        } else if let Some(arr) = val.as_array() {
            let parts: Vec<&str> = arr.iter().filter_map(Value::as_str).collect();
            (!parts.is_empty()).then(|| parts.join(" "))
        } else {
            None
        }
    });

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
        cwd: json_str(
            &v,
            &[
                "cwd",
                "/workspacePaths/0",
                "/workspace_roots/0",
                "/workspaceRoots/0",
            ],
        )
        .map(str::to_string),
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
        strict_profile: false,
    }
}

pub(super) fn validate_stdin_json_object(raw_stdin: &str) -> Result<Value, &'static str> {
    let trimmed = raw_stdin.trim_start_matches('\u{FEFF}').trim();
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
pub(super) fn emit_telemetry_udp_nonblocking(
    data_dir: &Path,
    frame: &vestige_telemetry::TelemetryFrame,
) {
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

pub(super) fn now_telemetry_us() -> u64 {
    u64::try_from(Utc::now().timestamp_micros()).unwrap_or(0)
}

pub(super) fn emit_pre_tool_telemetry(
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

pub(super) fn fallback_session_id(
    runtime: &str,
    cwd: Option<&str>,
    agent_id: Option<&str>,
) -> String {
    if let Some(aid) = agent_id.map(str::trim).filter(|s| !s.is_empty()) {
        return format!("agent-{aid}");
    }
    let seed = format!(
        "{}\0{}",
        runtime.trim().to_ascii_lowercase(),
        cwd.map(str::trim).unwrap_or("")
    );
    let hex = crate::sha256_hex(seed.as_bytes());
    format!("fallback-{}", hex.get(..16).unwrap_or(&hex))
}
