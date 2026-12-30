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
    let mut rt_lower = String::new();
    let mut event_lower = String::new();
    let mut i = 1usize;
    while let Some(arg) = argv.get(i) {
        if let Some(v) = arg
            .strip_prefix("--source=")
            .or_else(|| arg.strip_prefix("--runtime="))
        {
            rt_lower = v.to_string();
        } else if matches!(arg.as_str(), "--source" | "--runtime") {
            if let Some(v) = argv.get(i + 1) {
                rt_lower.clone_from(v);
                i += 1;
            }
        } else if let Some(v) = arg.strip_prefix("--event=") {
            event_lower = v.to_string();
        } else if arg == "--event"
            && let Some(v) = argv.get(i + 1)
        {
            event_lower.clone_from(v);
            i += 1;
        }
        i += 1;
    }
    if argv.get(1).map(String::as_str) == Some("dispatch") {
        if rt_lower.is_empty() {
            rt_lower = argv.get(2).cloned().unwrap_or_default(); // SILENT-OK: missing dispatch runtime arg falls back to empty string fail-closed
        }
        if event_lower.is_empty() {
            event_lower = argv.get(3).cloned().unwrap_or_default(); // SILENT-OK: missing dispatch event arg falls back to empty string fail-closed
        }
    }
    let is_stop = event_lower.ends_with("stop");
    let ms = std::env::var("VESTIGE_HOOK_TIMEOUT_MS")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(vestige_hook::HOOK_WATCHDOG_MS)
        .min(vestige_hook::HOOK_WATCHDOG_MS);
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(ms));
        if std::env::var("VESTIGE_STRICT_FAIL_CLOSED").as_deref() == Ok("1") {
            exit_fail_closed(
                &rt_lower,
                is_stop,
                &format!(
                    "Vestige gate (OP-HOOK-TIMEOUT): internal hook timeout after {ms}ms blocked fail-closed."
                ),
            );
        }
        eprintln!("Vestige warning (OP-HOOK-TIMEOUT muted after {ms}ms): allowing call.");
        std::process::exit(0);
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
        std::thread::sleep(Duration::from_millis(10));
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

const RELOAD_COOLDOWN_SECS: u64 = 15;

fn reload_cooldown_path(data_dir: &Path) -> PathBuf {
    data_dir.join(".serve.reload.cooldown")
}

fn check_reload_cooldown(data_dir: &Path, reply_sha: &str) -> Result<(), String> {
    let path = reload_cooldown_path(data_dir);
    let Ok(raw) = fs::read_to_string(&path) else {
        return Ok(());
    };
    let mut parts = raw.trim().split(':');
    let (Some(hook_sha), Some(old_sha), Some(ts_raw)) = (parts.next(), parts.next(), parts.next())
    else {
        return Ok(());
    };
    let Ok(ts) = ts_raw.parse::<u64>() else {
        return Ok(());
    };
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    if hook_sha == GIT_SHA && old_sha == reply_sha && now.saturating_sub(ts) < RELOAD_COOLDOWN_SECS
    {
        return Err(format!(
            "daemon reload cooldown active for mismatched binary (hook {GIT_SHA}, daemon {reply_sha})"
        ));
    }
    Ok(())
}

fn write_reload_cooldown(data_dir: &Path, reply_sha: &str) {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let path = reload_cooldown_path(data_dir);
    let body = format!("{GIT_SHA}:{reply_sha}:{now}\n");
    let _ = fs::write(path, body); // SILENT-OK: cooldown marker is best-effort throttling
}

fn pid_is_vestige_mcp(pid: u32) -> Result<bool, String> {
    #[cfg(windows)]
    {
        let out = std::process::Command::new("tasklist")
            .args(["/FI", &format!("PID eq {pid}"), "/FO", "CSV", "/NH"])
            .stdin(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .output()
            .map_err(|e| format!("failed to inspect pid {pid}: {e}"))?;
        if !out.status.success() {
            return Err(format!("tasklist failed for pid {pid}"));
        }
        let text = String::from_utf8_lossy(&out.stdout).to_ascii_lowercase();
        Ok(text.contains("vestige-mcp"))
    }
    #[cfg(unix)]
    {
        let out = std::process::Command::new("ps")
            .args(["-p", &pid.to_string(), "-o", "comm="])
            .stdin(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .output()
            .map_err(|e| format!("failed to inspect pid {pid}: {e}"))?;
        if !out.status.success() {
            return Ok(false);
        }
        let text = String::from_utf8_lossy(&out.stdout).to_ascii_lowercase();
        Ok(text.contains("vestige-mcp"))
    }
}

/// Stops only the stale `vestige-mcp` daemon PID recorded in `data_dir/.serve.endpoint`,
/// removes the stale endpoint file, and starts the sibling `vestige-mcp` binary under the
/// shared autostart lock with cross-invocation cooldown protection.
pub(super) fn reload_stale_daemon(data_dir: &Path, reply_sha: &str) -> Result<bool, String> {
    let bin = resolve_mcp_binary_for_autostart()?;
    if !bin.is_file() {
        return Err(format!("matching binary not found at `{}`", bin.display()));
    }
    if let Err(e) = fs::create_dir_all(data_dir) {
        return Err(format!("create data dir failed: {e}"));
    }
    check_reload_cooldown(data_dir, reply_sha)?;

    let lock_path = data_dir.join(".serve.autostart.lock");
    if let Ok(meta) = fs::metadata(&lock_path)
        && let Ok(age) = meta.modified().and_then(|m| {
            std::time::SystemTime::now()
                .duration_since(m)
                .map_err(|_| std::io::Error::other("clock skew"))
        })
        && age > Duration::from_secs(15)
    {
        let _ = fs::remove_file(&lock_path); // SILENT-OK: stale lock cleanup before create_new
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
        Err(err) => return Err(format!("reload lock failed: {err}")),
    };
    let _guard = AutostartLockGuard(lock_path);
    let _ = writeln!(lock_file, "{}", std::process::id()); // SILENT-OK: diagnostic pid inside lockfile
    let _ = lock_file.flush(); // SILENT-OK: lockfile ownership is atomic creation
    drop(lock_file);

    check_reload_cooldown(data_dir, reply_sha)?;

    let ep_path = data_dir.join(".serve.endpoint");
    let ep_raw =
        fs::read_to_string(&ep_path).map_err(|e| format!("failed to read stale endpoint: {e}"))?;
    let parts: Vec<&str> = ep_raw.split_whitespace().collect();
    let [_, _, pid_part] = parts.as_slice() else {
        return Err("malformed .serve.endpoint during reload".to_string());
    };
    let pid: u32 = pid_part
        .parse()
        .map_err(|_| format!("invalid daemon pid `{pid_part}` in .serve.endpoint"))?;
    if pid == 0 || pid == std::process::id() {
        return Err(format!("refusing to terminate unsafe daemon pid `{pid}`"));
    }
    if !pid_is_vestige_mcp(pid)? {
        return Err(format!(
            "refusing to terminate pid `{pid}`: image is not vestige-mcp"
        ));
    }

    write_reload_cooldown(data_dir, reply_sha);

    #[cfg(windows)]
    {
        let status = std::process::Command::new("taskkill")
            .args(["/PID", &pid.to_string(), "/F"])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .map_err(|e| format!("failed to stop stale daemon pid {pid}: {e}"))?;
        if !status.success() {
            return Err(format!("taskkill failed for stale daemon pid {pid}"));
        }
    }
    #[cfg(unix)]
    {
        let status = std::process::Command::new("kill")
            .args(["-TERM", &pid.to_string()])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .map_err(|e| format!("failed to stop stale daemon pid {pid}: {e}"))?;
        if !status.success() {
            return Err(format!("kill -TERM failed for stale daemon pid {pid}"));
        }
        for _ in 0..15 {
            let alive = std::process::Command::new("kill")
                .args(["-0", &pid.to_string()])
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status()
                .is_ok_and(|s| s.success()); // SILENT-OK: kill -0 probe treats missing/exited pid as not alive
            if !alive {
                break;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        let sock_path = data_dir.join(".serve.sock");
        if sock_path.exists() {
            let _ = fs::remove_file(&sock_path); // SILENT-OK: stale unix socket cleanup after daemon exit
        }
    }

    if ep_path.is_file() {
        fs::remove_file(&ep_path)
            .map_err(|e| format!("failed to remove stale endpoint file: {e}"))?;
    }
    std::thread::sleep(Duration::from_millis(100));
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
    let combined_reason = if matches!(rt_lower, "antigravity" | "agy") {
        system_message
            .map(str::trim)
            .filter(|sm| !sm.is_empty() && !reason.contains(sm))
            .map_or_else(|| reason.to_string(), |sm| format!("{reason} [{sm}]"))
    } else {
        reason.to_string()
    };
    let (code, mut stdout_json, stderr_msg) =
        format_dispatch_pretool_deny(rt_lower, rule, &combined_reason);
    if !matches!(rt_lower, "antigravity" | "agy")
        && let (Some(sm), Some(Value::Object(map))) = (system_message, &mut stdout_json)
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
