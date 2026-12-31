use super::{
    EvalReq, HookMode, Instant, Path, PathBuf, Read, Utc, Value, default_store_data_dir,
    emit_pre_tool_telemetry, eval_with_permit_and_receipt, format_dispatch_deny,
    format_stop_stderr, fs, gpu_dryruns_dir, json, json_str, parse_eval_req,
    resolve_extra_rule_dirs, sha256_hex, strip_mcp_prefix, validate_stdin_json_object,
};

pub(super) fn format_dispatch_stop_block(
    rt_lower: &str,
    reason: &str,
) -> (i32, Option<Value>, Option<String>) {
    format_dispatch_deny(rt_lower, true, reason)
}

pub(super) fn format_dispatch_pretool_deny(
    rt_lower: &str,
    rule: &str,
    reason: &str,
) -> (i32, Option<Value>, Option<String>) {
    format_dispatch_deny(rt_lower, false, &format!("Vestige gate ({rule}): {reason}"))
}

const CLAUDE_MAX_ADDITIONAL_CONTEXT_CHARS: usize = 9_500;
const CLINE_MAX_CONTEXT_CHARS: usize = 48_000;
const COPILOT_POST_TOOL_MAX_CONTEXT_CHARS: usize = 9_600;

fn truncate_chars(text: &str, max_chars: usize) -> &str {
    match text.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => text.get(..byte_idx).unwrap_or(text),
        None => text,
    }
}

pub(super) fn format_dispatch_context(
    rt_lower: &str,
    canonical_ev: &str,
    ctx_text: &str,
) -> Option<Value> {
    if ctx_text.trim().is_empty() {
        return None;
    }
    match rt_lower {
        "cline" => Some(json!({
            "contextModification": truncate_chars(ctx_text, CLINE_MAX_CONTEXT_CHARS)
        })),
        "copilot" => {
            if matches!(
                canonical_ev,
                "PreCompact" | "PostCompact" | "UserPromptSubmit"
            ) {
                None
            } else if canonical_ev == "PostToolUse" {
                Some(json!({
                    "additionalContext": truncate_chars(ctx_text, COPILOT_POST_TOOL_MAX_CONTEXT_CHARS)
                }))
            } else {
                Some(json!({ "additionalContext": ctx_text }))
            }
        }
        "cursor" => {
            if canonical_ev == "UserPromptSubmit" {
                Some(json!({ "continue": true }))
            } else if matches!(canonical_ev, "PreCompact" | "PostCompact") {
                None
            } else {
                Some(json!({ "additional_context": ctx_text }))
            }
        }
        "grok" | "grok-build" | "roo-code" | "kilo-code" | "continue" | "zed" | "amp" => {
            Some(json!({ "additional_context": ctx_text }))
        }
        "antigravity" | "agy" => {
            if matches!(
                canonical_ev,
                "PreToolUse" | "PostToolUse" | "PostToolUseFailure"
            ) {
                None
            } else {
                Some(json!({
                    "injectSteps": [{ "systemMessage": { "systemMessage": ctx_text } }]
                }))
            }
        }
        "gemini" | "gemini-cli" => {
            if matches!(
                canonical_ev,
                "PreToolUse" | "BeforeTool" | "PreCompact" | "PostCompact" | "PreCompress"
            ) {
                None
            } else {
                let gemini_ev = match canonical_ev {
                    "UserPromptSubmit" => "BeforeAgent",
                    "PostToolUse" | "PostToolUseFailure" => "AfterTool",
                    other => other,
                };
                Some(json!({
                    "hookSpecificOutput": {
                        "hookEventName": gemini_ev,
                        "additionalContext": truncate_chars(ctx_text, CLAUDE_MAX_ADDITIONAL_CONTEXT_CHARS)
                    }
                }))
            }
        }
        "opencode" => Some(json!({
            "hookSpecificOutput": {
                "hookEventName": canonical_ev,
                "additionalContext": truncate_chars(ctx_text, CLAUDE_MAX_ADDITIONAL_CONTEXT_CHARS)
            }
        })),
        "windsurf" | "kiro" | "amazon-q" | "goose" | "crush" => None,
        "codex" if matches!(canonical_ev, "PreCompact" | "PostCompact") => Some(json!({
            "systemMessage": truncate_chars(ctx_text, CLAUDE_MAX_ADDITIONAL_CONTEXT_CHARS)
        })),
        _ if matches!(canonical_ev, "PreCompact" | "PostCompact") => None,
        _ => Some(json!({
            "hookSpecificOutput": {
                "hookEventName": canonical_ev,
                "additionalContext": truncate_chars(ctx_text, CLAUDE_MAX_ADDITIONAL_CONTEXT_CHARS)
            }
        })),
    }
}

/// Cursor treats a silent hook as a failed one and blocks the call, so an allow must be said aloud.
pub(super) fn format_dispatch_allow_value(rt_lower: &str, out: Option<Value>) -> Option<Value> {
    if matches!(
        rt_lower,
        "cursor" | "grok" | "grok-build" | "roo-code" | "kilo-code" | "continue" | "zed" | "amp"
    ) {
        let mut map = match out {
            Some(Value::Object(map)) => map,
            _ => serde_json::Map::new(),
        };
        map.insert("permission".into(), json!("allow"));
        Some(Value::Object(map))
    } else {
        out
    }
}

pub(super) fn emit_dispatch_allow(rt_lower: &str, out: Option<Value>) {
    if let Some(val) = format_dispatch_allow_value(rt_lower, out) {
        println!("{val}");
    }
}

fn is_transient_sharing_error(err: &std::io::Error) -> bool {
    matches!(err.kind(), std::io::ErrorKind::PermissionDenied)
        || matches!(err.raw_os_error(), Some(5 | 32 | 33))
}

pub(super) fn emit_dispatch_output(
    (code, stdout_json, stderr_msg): (i32, Option<Value>, Option<String>),
) {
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

pub(super) fn forward_subagent_tool_input(
    canonical_ev: &str,
    parsed: &Value,
    mut tool_input: Value,
) -> Value {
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

pub(super) fn completed_tools_path(data_dir: &Path, session_id: &str) -> Option<PathBuf> {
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

pub(super) fn load_session_completed_tools(
    data_dir: &Path,
    session_id: &str,
) -> Result<Vec<String>, String> {
    let Some(path) = completed_tools_path(data_dir, session_id) else {
        return Ok(Vec::new());
    };
    let mut raw = None;
    let mut last_err = None;
    for attempt in 0..8 {
        match fs::read_to_string(&path) {
            Ok(text) => {
                raw = Some(text);
                break;
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(err) if is_transient_sharing_error(&err) && attempt < 7 => {
                last_err = Some(err);
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            Err(err) => {
                return Err(format!(
                    "OP-ORDER-STATE-CORRUPT: failed reading completed_tools {}: {err}",
                    path.display()
                ));
            }
        }
    }
    let raw = match raw {
        Some(text) => text,
        None => {
            let err = last_err.map_or_else(|| "unknown error".to_string(), |e| e.to_string());
            return Err(format!(
                "OP-ORDER-STATE-CORRUPT: failed reading completed_tools {}: {err}",
                path.display()
            ));
        }
    };
    match serde_json::from_str::<Vec<String>>(&raw) {
        Ok(items) => Ok(items),
        Err(err) => {
            let corrupt = path.with_extension("json.corrupt");
            eprintln!(
                "vestige-hook: corrupt completed_tools {} ({err}); quarantining to {}",
                path.display(),
                corrupt.display()
            );
            if let Err(move_err) = fs::rename(&path, &corrupt) {
                eprintln!(
                    "vestige-hook: failed quarantining {}: {move_err}",
                    path.display()
                );
            }
            Err(format!(
                "OP-ORDER-STATE-CORRUPT: corrupt completed_tools {} ({err})",
                path.display()
            ))
        }
    }
}

pub(super) fn record_session_completed_tool(data_dir: &Path, session_id: &str, tool_name: &str) {
    let Some(path) = completed_tools_path(data_dir, session_id) else {
        return;
    };
    let clean = tool_name.trim();
    if clean.is_empty() {
        return;
    }
    let mut items = match load_session_completed_tools(data_dir, session_id) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("vestige-hook: {err}");
            return;
        }
    };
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
        "retrotrace" | "exhume" | "fossilize" | "session" | "curate" | "precedent"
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
        let lock_path = path.with_extension("lock");
        let _lock_guard = match fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
        {
            Ok(f) => {
                let mut locked = None;
                for _ in 0..20 {
                    match f.try_lock() {
                        Ok(()) => {
                            locked = Some(f);
                            break;
                        }
                        Err(fs::TryLockError::WouldBlock) => {
                            std::thread::sleep(std::time::Duration::from_millis(5));
                        }
                        Err(fs::TryLockError::Error(err)) if is_transient_sharing_error(&err) => {
                            std::thread::sleep(std::time::Duration::from_millis(5));
                        }
                        Err(fs::TryLockError::Error(_)) => break,
                    }
                }
                locked
            }
            Err(_) => None,
        };
        let tmp = path.with_extension(format!("json.tmp-{}", std::process::id()));
        if fs::write(&tmp, bytes).is_ok() {
            let mut renamed = false;
            for attempt in 0..10 {
                match fs::rename(&tmp, &path) {
                    Ok(()) => {
                        renamed = true;
                        break;
                    }
                    Err(err) if is_transient_sharing_error(&err) && attempt < 9 => {
                        std::thread::sleep(std::time::Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
            if !renamed {
                let _ = fs::remove_file(&tmp); // SILENT-OK: best-effort temp cleanup after failed rename
            }
        }
    }
}

pub(super) fn clear_session_completed_tools(data_dir: &Path, session_id: &str) {
    if let Some(path) = completed_tools_path(data_dir, session_id)
        && path.is_file()
    {
        let _ = fs::remove_file(path);
    }
}

pub(super) fn merge_session_completed_tools(
    req: &mut EvalReq,
    data_dir: &Path,
) -> Result<(), String> {
    if req.session_id.trim().is_empty() {
        return Ok(());
    }
    for done in load_session_completed_tools(data_dir, &req.session_id)? {
        if !req.completed_tools.contains(&done) {
            req.completed_tools.push(done);
        }
    }
    Ok(())
}

pub(super) fn run_gate_cmd(args: &[String]) {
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
    if let Err(err) = merge_session_completed_tools(&mut req, &gate_data_dir)
        && mode == HookMode::Enforce
    {
        eprintln!("Vestige Gate [OP-ORDER-STATE-CORRUPT]: {err}");
        std::process::exit(2);
    }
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

pub(super) fn run_verify_gpu_cmd(args: &[String]) {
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

pub(super) fn run_rules_cmd(args: &[String]) {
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
    let loaded = resolve_extra_rule_dirs(&data_dir)
        .map_err(|broken| broken.error)
        .and_then(|dirs| vestige_hook::rules::try_load_merged_snapshot(&data_dir, &dirs));
    let snap = match loaded {
        Ok(s) => s,
        Err(err) => {
            eprintln!("Vestige rules load failed (OP-RULES-CORRUPT): {err}");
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
