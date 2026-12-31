use super::{
    AtomicU64, BufRead, BufReader, Duration, FastIpcFrame, FastIpcRing, Instant, Ipv4Addr, Mutex,
    OnceLock, OpenOptions, Ordering, Path, Read, SocketAddr, TcpStream, Value, Write, fs, json,
};

#[derive(Debug, Clone)]
pub(super) enum DaemonRpcResult {
    Ok(Value),
    ErrorReply(String),
    Unreachable(String),
    Timeout(String),
    BadReply(String),
}

#[derive(Debug, Clone)]
pub(super) enum ReflexPreToolVerdict {
    Allow { context: Option<String> },
    Deny { reason: String, owner_policy: bool },
    CouldNotCheck { reason: String, is_timeout: bool },
}

pub(super) fn is_io_timeout(err: &std::io::Error) -> bool {
    matches!(
        err.kind(),
        std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
    )
}

pub(super) fn exchange_rpc_detailed<R: Read, W: Write>(
    reader: &mut BufReader<R>,
    writer: &mut W,
    token: &str,
    hook_token: Option<&str>,
    control_token: Option<&str>,
    expected_welcome: &str,
    call: &Value,
) -> DaemonRpcResult {
    let hello = if let Some(ht) = hook_token.filter(|s| !s.is_empty()) {
        format!("vestige-attach/1 {token} hook {ht}\n")
    } else if let Some(ct) = control_token.filter(|s| !s.is_empty()) {
        format!("vestige-attach/1 {token} control {ct}\n")
    } else {
        return DaemonRpcResult::BadReply("missing .serve.hook token".into());
    };
    if let Err(err) = writer
        .write_all(hello.as_bytes())
        .and_then(|()| writer.flush())
    {
        return if is_io_timeout(&err) {
            DaemonRpcResult::Timeout(format!("handshake write timed out: {err}"))
        } else {
            DaemonRpcResult::Unreachable(format!("handshake write failed: {err}"))
        };
    }
    let mut line = String::new();
    match reader.read_line(&mut line) {
        Ok(0) => return DaemonRpcResult::Unreachable("daemon closed during handshake".into()),
        Ok(_) => {}
        Err(err) => {
            return if is_io_timeout(&err) {
                DaemonRpcResult::Timeout(format!("handshake read timed out: {err}"))
            } else {
                DaemonRpcResult::Unreachable(format!("handshake read failed: {err}"))
            };
        }
    }
    let welcome = line.trim_end();
    let expected_prefix = format!("{expected_welcome} ");
    if welcome == expected_welcome {
        return DaemonRpcResult::BadReply(
            "incompatible legacy server protocol (missing proto=2)".into(),
        );
    }
    if !welcome.starts_with(&expected_prefix) {
        return DaemonRpcResult::BadReply(format!("unexpected daemon welcome `{welcome}`"));
    }
    let has_proto_v2 = welcome
        .get(expected_prefix.len()..)
        .unwrap_or("")
        .split_whitespace()
        .any(|tok| tok == "proto=2");
    if !has_proto_v2 {
        return DaemonRpcResult::BadReply(
            "incompatible legacy server protocol (missing proto=2)".into(),
        );
    }
    if let Err(err) = writer
        .write_all(format!("{call}\n").as_bytes())
        .and_then(|()| writer.flush())
    {
        return if is_io_timeout(&err) {
            DaemonRpcResult::Timeout(format!("request write timed out: {err}"))
        } else {
            DaemonRpcResult::Unreachable(format!("request write failed: {err}"))
        };
    }
    line.clear();
    match reader.read_line(&mut line) {
        Ok(0) => return DaemonRpcResult::Unreachable("daemon closed before replying".into()),
        Ok(_) => {}
        Err(err) => {
            return if is_io_timeout(&err) {
                DaemonRpcResult::Timeout(format!("reply read timed out: {err}"))
            } else {
                DaemonRpcResult::Unreachable(format!("reply read failed: {err}"))
            };
        }
    }
    let resp: Value = match serde_json::from_str(line.trim()) {
        Ok(v) => v,
        Err(err) => return DaemonRpcResult::BadReply(format!("invalid JSON-RPC reply: {err}")),
    };
    if let Some(err_obj) = resp.get("error") {
        let msg = err_obj
            .get("message")
            .and_then(Value::as_str)
            .map_or_else(|| err_obj.to_string(), str::to_string);
        return DaemonRpcResult::ErrorReply(msg);
    }
    let Some(res) = resp.get("result") else {
        return DaemonRpcResult::BadReply("JSON-RPC reply missing result field".into());
    };
    if res.get("isError").and_then(Value::as_bool) == Some(true) {
        let msg = res
            .pointer("/content/0/text")
            .and_then(Value::as_str)
            .map_or_else(
                || "daemon tool call returned isError=true".into(),
                str::to_string,
            );
        return DaemonRpcResult::ErrorReply(msg);
    }
    if let Some(sc) = res.get("structuredContent") {
        return DaemonRpcResult::Ok(sc.clone());
    }
    let Some(text) = res.pointer("/content/0/text").and_then(Value::as_str) else {
        return DaemonRpcResult::BadReply("JSON-RPC result missing structuredContent/text".into());
    };
    match serde_json::from_str::<Value>(text) {
        Ok(v) => DaemonRpcResult::Ok(v),
        Err(err) => DaemonRpcResult::BadReply(format!("invalid JSON in tool text reply: {err}")),
    }
}

pub(super) fn fast_ipc_ring() -> &'static Mutex<FastIpcRing> {
    static RING: OnceLock<Mutex<FastIpcRing>> = OnceLock::new();
    RING.get_or_init(|| Mutex::new(FastIpcRing::with_capacity(64)))
}

pub(super) fn next_fast_ipc_seq() -> u64 {
    static SEQ: AtomicU64 = AtomicU64::new(1);
    SEQ.fetch_add(1, Ordering::Relaxed)
}

pub(super) fn try_daemon_tool_call_once(
    data_dir: &Path,
    opcode: u16,
    tool_name: &str,
    arguments: &Value,
    timeout_ms: u64,
) -> DaemonRpcResult {
    let ep_raw = match fs::read_to_string(data_dir.join(".serve.endpoint")) {
        Ok(s) => s,
        Err(err) => return DaemonRpcResult::Unreachable(format!("endpoint unavailable: {err}")),
    };
    let parts: Vec<&str> = ep_raw.split_whitespace().collect();
    let [addr_part, token, pid_part] = parts.as_slice() else {
        return DaemonRpcResult::BadReply("malformed .serve.endpoint".into());
    };
    let hook_token = fs::read_to_string(data_dir.join(".serve.hook"))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let control_token = if hook_token.is_none() {
        fs::read_to_string(data_dir.join(".serve.control"))
            .ok() // SILENT-OK: fallback only when .serve.hook is absent
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    } else {
        None
    };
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

    // Record checksum-verified 128-byte IPC frame in bounded flight-recorder ring.
    let frame_tag = format!("{tool_name}:{pid_part}");
    let frame = FastIpcFrame::new(next_fast_ipc_seq(), opcode, frame_tag.as_bytes());
    let encoded = frame.encode_bytes();
    if let Ok(verified) = FastIpcFrame::decode_bytes(&encoded)
        && let Ok(mut ring) = fast_ipc_ring().lock()
    {
        ring.push_frame(verified);
    }

    #[cfg(unix)]
    if *addr_part == "unix" {
        let timeout = Duration::from_millis(timeout_ms.max(50));
        let stream = match std::os::unix::net::UnixStream::connect(data_dir.join(".serve.sock")) {
            Ok(s) => s,
            Err(err) => return DaemonRpcResult::Unreachable(format!("unix connect failed: {err}")),
        };
        let _ = stream.set_read_timeout(Some(timeout));
        let _ = stream.set_write_timeout(Some(timeout));
        let cloned = match stream.try_clone() {
            Ok(c) => c,
            Err(err) => return DaemonRpcResult::Unreachable(format!("unix clone failed: {err}")),
        };
        let mut reader = BufReader::new(cloned);
        let mut writer = stream;
        return exchange_rpc_detailed(
            &mut reader,
            &mut writer,
            token,
            hook_token.as_deref(),
            control_token.as_deref(),
            &expected_welcome,
            &call,
        );
    }

    if let Some(pipe_path) = addr_part.strip_prefix("pipe:") {
        let pipe_path_owned = pipe_path.to_string();
        let token_owned = (*token).to_string();
        let hook_owned = hook_token;
        let control_owned = control_token;
        let welcome_owned = expected_welcome;
        let call_owned = call;
        let budget = Duration::from_millis(timeout_ms.max(80));
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        std::thread::spawn(move || {
            let deadline = Instant::now() + budget;
            let mut attempt = 0u64;
            while Instant::now() < deadline {
                match OpenOptions::new()
                    .read(true)
                    .write(true)
                    .open(&pipe_path_owned)
                {
                    Ok(mut pipe) => {
                        let res = match pipe.try_clone() {
                            Ok(cloned) => {
                                let mut reader = BufReader::new(cloned);
                                exchange_rpc_detailed(
                                    &mut reader,
                                    &mut pipe,
                                    &token_owned,
                                    hook_owned.as_deref(),
                                    control_owned.as_deref(),
                                    &welcome_owned,
                                    &call_owned,
                                )
                            }
                            Err(err) => {
                                DaemonRpcResult::Unreachable(format!("pipe clone failed: {err}"))
                            }
                        };
                        let _ = tx.send(res);
                        return;
                    }
                    Err(err)
                        if (matches!(
                            err.kind(),
                            std::io::ErrorKind::NotFound
                                | std::io::ErrorKind::WouldBlock
                                | std::io::ErrorKind::ConnectionRefused
                        ) || (cfg!(windows) && err.raw_os_error() == Some(231)))
                            && Instant::now() < deadline =>
                    {
                        let remaining = deadline.saturating_duration_since(Instant::now());
                        if remaining.is_zero() {
                            break;
                        }
                        let jitter = u64::from(std::process::id() % 7);
                        let sleep_ms = (1 + attempt.saturating_mul(2) + jitter).min(30);
                        attempt = attempt.saturating_add(1);
                        std::thread::sleep(Duration::from_millis(sleep_ms).min(remaining));
                    }
                    Err(err) => {
                        let _ = tx.send(DaemonRpcResult::Unreachable(format!(
                            "pipe open failed: {err}"
                        )));
                        return;
                    }
                }
            }
            let _ = tx.send(DaemonRpcResult::Timeout("pipe open timed out".into()));
        });
        return match rx.recv_timeout(budget) {
            Ok(res) => res,
            Err(_) => DaemonRpcResult::Timeout(format!("pipe RPC timed out after {timeout_ms}ms")),
        };
    }

    let port = match addr_part.parse::<u16>() {
        Ok(p) => p,
        Err(err) => return DaemonRpcResult::BadReply(format!("invalid endpoint port: {err}")),
    };
    let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
    let timeout = Duration::from_millis(timeout_ms.max(50));
    let mut stream = match TcpStream::connect_timeout(&addr, timeout) {
        Ok(s) => s,
        Err(err) => {
            return if is_io_timeout(&err) {
                DaemonRpcResult::Timeout(format!("tcp connect timed out: {err}"))
            } else {
                DaemonRpcResult::Unreachable(format!("tcp connect failed: {err}"))
            };
        }
    };
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));
    let cloned = match stream.try_clone() {
        Ok(c) => c,
        Err(err) => return DaemonRpcResult::Unreachable(format!("tcp clone failed: {err}")),
    };
    let mut reader = BufReader::new(cloned);
    exchange_rpc_detailed(
        &mut reader,
        &mut stream,
        token,
        hook_token.as_deref(),
        control_token.as_deref(),
        &expected_welcome,
        &call,
    )
}

pub(super) fn try_daemon_tool_call_detailed(
    data_dir: &Path,
    opcode: u16,
    tool_name: &str,
    arguments: &Value,
    timeout_ms: u64,
    startup_retry_ms: u64,
) -> DaemonRpcResult {
    let total_deadline = Instant::now() + Duration::from_millis(timeout_ms.max(startup_retry_ms));
    let retry_deadline = Instant::now() + Duration::from_millis(startup_retry_ms);
    let mut attempt = 0u64;
    loop {
        let remaining_call_ms = u64::try_from(
            total_deadline
                .saturating_duration_since(Instant::now())
                .as_millis(),
        )
        .unwrap_or(u64::MAX);
        if remaining_call_ms == 0 {
            return DaemonRpcResult::Timeout(format!(
                "daemon RPC budget exhausted after {timeout_ms}ms"
            ));
        }
        let call_timeout = timeout_ms.min(remaining_call_ms);
        let res = try_daemon_tool_call_once(data_dir, opcode, tool_name, arguments, call_timeout);
        match res {
            DaemonRpcResult::Unreachable(_)
                if startup_retry_ms > 0 && Instant::now() < retry_deadline =>
            {
                let remaining = retry_deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return res;
                }
                let sleep_ms = (35 + attempt.saturating_mul(25)).min(120);
                attempt = attempt.saturating_add(1);
                std::thread::sleep(Duration::from_millis(sleep_ms).min(remaining));
            }
            other => return other,
        }
    }
}

pub(super) fn try_daemon_tool_call(
    data_dir: &Path,
    opcode: u16,
    tool_name: &str,
    arguments: &Value,
    timeout_ms: u64,
) -> Option<Value> {
    match try_daemon_tool_call_detailed(data_dir, opcode, tool_name, arguments, timeout_ms, 0) {
        DaemonRpcResult::Ok(v) => Some(v),
        _ => None,
    }
}

/// How long a check that can block waits for the server's answer. A server reading a large store for the
/// first time takes seconds, and giving up on it refuses a call no rule is about. It stays inside the
/// 12 seconds the hook itself has (`arm_hook_watchdog`).
pub(super) const BLOCKING_ANSWER_MS: u64 = 4_500;

/// How long a hook that starts the server has for all of it: the start and the first answer.
pub(super) const COLD_START_MS: u64 = 9_500;

pub(super) fn try_daemon_reflex_detailed(
    data_dir: &Path,
    params: &Value,
    timeout_ms: u64,
    startup_retry_ms: u64,
) -> DaemonRpcResult {
    try_daemon_reflex_detailed_with_reload(data_dir, params, timeout_ms, startup_retry_ms, false)
}

pub(super) fn try_daemon_reflex_detailed_with_reload(
    data_dir: &Path,
    params: &Value,
    timeout_ms: u64,
    startup_retry_ms: u64,
    allow_reload: bool,
) -> DaemonRpcResult {
    let args = json!({ "action": "reflex", "params": params });
    let started = Instant::now();
    let res =
        try_daemon_tool_call_detailed(data_dir, 1, "session", &args, timeout_ms, startup_retry_ms);
    let reloadable_event = matches!(
        params.get("event").and_then(Value::as_str),
        Some("PreToolUse" | "Stop" | "SubagentStop")
    );
    if allow_reload
        && reloadable_event
        && crate::GIT_SHA != "unknown"
        && let DaemonRpcResult::Ok(ref rfx) = res
        && let Some(verdict_obj) = rfx.get("vestigeVerdict").and_then(Value::as_object)
    {
        let reply_sha = verdict_obj
            .get("gitSha")
            .and_then(Value::as_str)
            .unwrap_or("");
        if reply_sha.is_empty() || reply_sha == "unknown" || reply_sha != crate::GIT_SHA {
            match crate::daemon_start::reload_stale_daemon(data_dir, reply_sha) {
                Ok(true) => {
                    let spent = u64::try_from(started.elapsed().as_millis()).unwrap_or(0);
                    let remaining_ms = timeout_ms.saturating_sub(spent);
                    if remaining_ms < 250 {
                        return DaemonRpcResult::Timeout(
                            "insufficient RPC budget remaining after daemon reload".into(),
                        );
                    }
                    return try_daemon_tool_call_detailed(
                        data_dir,
                        1,
                        "session",
                        &args,
                        remaining_ms,
                        remaining_ms.min(1_500),
                    );
                }
                Ok(false) => {
                    return DaemonRpcResult::Unreachable(format!(
                        "stale daemon `{reply_sha}` stopped but matching `{}` endpoint timed out",
                        crate::GIT_SHA
                    ));
                }
                Err(err) => {
                    return DaemonRpcResult::BadReply(format!(
                        "daemon version mismatch (hook {}, daemon {reply_sha}); auto-reload failed: {err}",
                        crate::GIT_SHA
                    ));
                }
            }
        }
    }
    res
}
