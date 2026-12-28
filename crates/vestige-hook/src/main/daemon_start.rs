use super::*;

pub(super) fn evaluate_reflex_pretool_reply(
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

pub(super) const ENFORCEMENT_OFF_MSG: &str =
    "Vestige enforcement is OFF (--no-enforce or shadow mode).";

/// Fail closed for a hook that could not finish. Antigravity ignores any non-zero exit, so it needs a
/// normal JSON answer; every other host blocks on exit 2.
pub(super) fn exit_fail_closed(rt_lower: &str, is_stop: bool, msg: &str) -> ! {
    if matches!(rt_lower, "antigravity" | "agy") {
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

pub(super) fn arm_hook_watchdog() {
    let argv: Vec<String> = std::env::args().map(|a| a.to_ascii_lowercase()).collect();
    let rt_lower = argv.get(2).cloned().unwrap_or_default();
    let is_stop = argv.get(3).is_some_and(|e| e.ends_with("stop"));
    let ms = std::env::var("VESTIGE_HOOK_TIMEOUT_MS")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(vestige_hook::HOOK_WATCHDOG_MS)
        .min(vestige_hook::HOOK_WATCHDOG_MS);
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

pub(super) fn resolve_mcp_binary_for_autostart() -> Result<PathBuf, String> {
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

pub(super) struct AutostartLockGuard(pub(super) PathBuf);

impl Drop for AutostartLockGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

pub(super) fn wait_for_endpoint(data_dir: &Path, timeout_ms: u64) -> bool {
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

pub(super) fn try_autostart_daemon(data_dir: &Path) -> Result<bool, String> {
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

pub(super) fn emit_dispatch_pretool_deny_with_sys(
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

pub(super) fn append_system_message(base: Option<&str>, extra: &str) -> String {
    match base.map(str::trim).filter(|s| !s.is_empty()) {
        Some(prev) if !prev.contains(extra) => format!("{prev} {extra}"),
        Some(prev) => prev.to_string(),
        None => extra.to_string(),
    }
}
