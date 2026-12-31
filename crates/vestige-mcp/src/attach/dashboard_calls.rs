use super::{
    AsyncReadExt, AsyncWriteExt, Attachment, BufReader, CALL_TIMEOUT, DASHBOARD_TOKEN_FILE,
    Duration, HANDSHAKE_TIMEOUT, Path, REFUSED, ReadHalf, Value, WELCOME, WriteHalf, attach,
    attach_commit_receipt, attach_control, attach_hook_scoped, attach_owner_ingest,
    authenticated_owner_pid, greet, io, json, read_dashboard_token,
};

pub struct DashboardLease {
    pub url: String,
    pub owner_pid: u32,
    pub(super) reader: BufReader<ReadHalf>,
    pub(super) _writer: WriteHalf,
}

impl DashboardLease {
    pub async fn closed(mut self) {
        let mut sink = [0u8; 256];
        while matches!(self.reader.read(&mut sink).await, Ok(n) if n > 0) {}
    }
}

pub async fn request_dashboard(data_dir: &Path, port: u16) -> io::Result<DashboardLease> {
    let Some(dash_token) = read_dashboard_token(data_dir) else {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "missing or unreadable {} in {}",
                DASHBOARD_TOKEN_FILE,
                data_dir.display()
            ),
        ));
    };
    let request = format!(" dashboard {port} {dash_token}");
    let Some((reader, writer, answer, endpoint)) =
        greet(data_dir, &request, Duration::from_secs(30)).await
    else {
        return Err(io::Error::new(
            io::ErrorKind::NotConnected,
            format!(
                "no Vestige server accepted an attach for {}",
                data_dir.display()
            ),
        ));
    };
    if let Some(reason) = answer
        .strip_prefix(REFUSED)
        .map(|rest| rest.trim().to_string())
    {
        return Err(io::Error::new(io::ErrorKind::ConnectionRefused, reason));
    }
    let owner_pid = authenticated_owner_pid(&endpoint, &answer);
    let url = answer
        .strip_prefix(WELCOME)
        .and_then(|rest| rest.strip_prefix(' '))
        .unwrap_or("")
        .split_whitespace()
        .nth(1)
        .map(str::to_string);
    match (owner_pid, url) {
        (Some(owner_pid), Some(url)) => Ok(DashboardLease {
            url,
            owner_pid,
            reader,
            _writer: writer,
        }),
        _ => Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "the process that answered is not the owner named by the endpoint file: {answer}"
            ),
        )),
    }
}

pub async fn probe_owner(data_dir: &Path) -> Option<u32> {
    let (_reader, _writer, welcome, endpoint) = greet(data_dir, "", HANDSHAKE_TIMEOUT).await?;
    authenticated_owner_pid(&endpoint, &welcome)
}

pub fn probe_owner_blocking(data_dir: &Path) -> Option<u32> {
    let dir = data_dir.to_path_buf();
    std::thread::spawn(move || {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .ok()?
            .block_on(probe_owner(&dir))
    })
    .join()
    .ok()
    .flatten()
}

pub(super) fn needs_hook_scoped(name: &str, arguments: &Value) -> bool {
    let action = arguments
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("");
    match (name, action) {
        ("session", "start") => crate::tools::session_unified::uses_context_packet(arguments),
        ("session_start", _) => {
            arguments.get("memory_hook").is_some()
                || arguments.get("format").and_then(Value::as_str) == Some("capsule")
        }
        ("curate", "maintain") => {
            arguments.pointer("/params/action").and_then(Value::as_str) == Some("backup")
        }
        ("session", "reflex") | ("maintain", "backup") => true,
        _ => false,
    }
}

pub async fn call_tool(data_dir: &Path, name: &str, arguments: Value) -> io::Result<Value> {
    let attachment = match attach_control(data_dir).await {
        Some(att) => Some(att),
        None if needs_hook_scoped(name, &arguments) => attach_hook_scoped(data_dir).await,
        None => attach(data_dir).await,
    };
    let Some(attachment) = attachment else {
        return Err(io::Error::new(
            io::ErrorKind::NotConnected,
            format!(
                "no Vestige server accepted an attach for {}",
                data_dir.display()
            ),
        ));
    };
    tokio::time::timeout(CALL_TIMEOUT, call_over(attachment, name, arguments))
        .await
        .map_err(|_| {
            io::Error::new(
                io::ErrorKind::TimedOut,
                format!("{name} did not answer within {}s", CALL_TIMEOUT.as_secs()),
            )
        })?
}

pub fn call_tool_blocking(data_dir: &Path, name: &str, arguments: Value) -> io::Result<Value> {
    let dir = data_dir.to_path_buf();
    let name = name.to_string();
    std::thread::spawn(move || {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(io::Error::other)?
            .block_on(call_tool(&dir, &name, arguments))
    })
    .join()
    .map_err(|_| io::Error::other("call_tool thread panicked"))?
}

pub(super) async fn call_narrow_remember(
    attachment: Option<Attachment>,
    data_dir: &Path,
    channel: &str,
    arguments: Value,
) -> io::Result<Value> {
    let Some(attachment) = attachment else {
        return Err(io::Error::new(
            io::ErrorKind::NotConnected,
            format!(
                "no Vestige server accepted a {channel} attach for {} (missing or unreadable role token)",
                data_dir.display()
            ),
        ));
    };
    tokio::time::timeout(CALL_TIMEOUT, call_over(attachment, "fossilize", arguments))
        .await
        .map_err(|_| {
            io::Error::new(
                io::ErrorKind::TimedOut,
                format!(
                    "remember ({channel}) did not answer within {}s",
                    CALL_TIMEOUT.as_secs()
                ),
            )
        })?
}

pub async fn call_owner_ingest(data_dir: &Path, arguments: Value) -> io::Result<Value> {
    let attachment = attach_owner_ingest(data_dir).await;
    call_narrow_remember(attachment, data_dir, "owner_ingest", arguments).await
}

pub fn call_owner_ingest_blocking(data_dir: &Path, arguments: Value) -> io::Result<Value> {
    let dir = data_dir.to_path_buf();
    std::thread::spawn(move || {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(io::Error::other)?
            .block_on(call_owner_ingest(&dir, arguments))
    })
    .join()
    .map_err(|_| io::Error::other("call_owner_ingest thread panicked"))?
}

pub async fn call_commit_receipt(data_dir: &Path, arguments: Value) -> io::Result<Value> {
    let attachment = attach_commit_receipt(data_dir).await;
    call_narrow_remember(attachment, data_dir, "commit_receipt", arguments).await
}

pub fn call_commit_receipt_blocking(data_dir: &Path, arguments: Value) -> io::Result<Value> {
    let dir = data_dir.to_path_buf();
    std::thread::spawn(move || {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(io::Error::other)?
            .block_on(call_commit_receipt(&dir, arguments))
    })
    .join()
    .map_err(|_| io::Error::other("call_commit_receipt thread panicked"))?
}

pub(super) async fn call_over(
    attachment: Attachment,
    name: &str,
    arguments: Value,
) -> io::Result<Value> {
    let Attachment {
        mut lines,
        mut writer,
        ..
    } = attachment;
    let requests = [
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "vestige-cli", "version": env!("CARGO_PKG_VERSION")}
            }
        }),
        json!({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments}
        }),
    ];
    for request in &requests {
        writer.write_all(format!("{request}\n").as_bytes()).await?;
    }
    writer.flush().await?;
    let answer = loop {
        let Some(line) = lines.next_line().await? else {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("the Vestige server closed the connection before answering {name}"),
            ));
        };
        let Ok(message) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        if message.get("method").is_none() && message.get("id") == Some(&json!(2)) {
            break message;
        }
    };
    let _ = writer.shutdown().await;
    tool_result(name, &answer)
}

pub(super) fn tool_result(name: &str, answer: &Value) -> io::Result<Value> {
    if let Some(error) = answer.get("error") {
        return Err(io::Error::other(format!("{name} failed: {error}")));
    }
    let result = answer.get("result").cloned().unwrap_or(Value::Null);
    let text = result
        .get("content")
        .and_then(Value::as_array)
        .and_then(|content| content.first())
        .and_then(|item| item.get("text"))
        .and_then(Value::as_str)
        .map(str::to_string);
    if result.get("isError").and_then(Value::as_bool) == Some(true) {
        return Err(io::Error::other(format!(
            "{name} failed: {}",
            text.unwrap_or_else(|| result.to_string())
        )));
    }
    if let Some(structured) = result.get("structuredContent")
        && !structured.is_null()
    {
        return Ok(structured.clone());
    }
    match text {
        Some(text) => Ok(serde_json::from_str(&text).unwrap_or(Value::String(text))),
        None => Ok(result),
    }
}
