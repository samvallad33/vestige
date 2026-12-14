//! Concurrent JSON-RPC stdio transport with cancel-safe line capping, bounded backpressure, and bounded EOF drain.

use serde_json::Value;
use std::io;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::sync::{Semaphore, mpsc};
use tokio::task::JoinSet;
use tracing::{debug, error, info, warn};

use super::http::MAX_BODY_SIZE;
use super::types::{JsonRpcError, JsonRpcRequest, JsonRpcResponse};
use crate::server::McpServer;

pub(crate) const MAX_REQUEST_LINE: usize = MAX_BODY_SIZE;
const MAX_CONSECUTIVE_ERRORS: u32 = 5;
const MAX_INFLIGHT: usize = 16;
const MAX_PENDING: usize = MAX_INFLIGHT * 4;
const WRITER_QUEUE_LIMIT: usize = MAX_INFLIGHT * 4;
const EOF_DRAIN_TIMEOUT: Duration = Duration::from_secs(5);
const FALLBACK_INTERNAL_ERROR: &str = "{\"jsonrpc\":\"2.0\",\"id\":null,\"error\":{\"code\":-32603,\"message\":\"Internal error\"}}\n";

#[derive(Debug)]
pub(crate) enum CappedRead {
    Line(String),
    Eof,
    TooLong,
}

/// Cancel-safe newline-delimited reader enforcing [`MAX_REQUEST_LINE`].
pub(crate) struct CappedLines<R> {
    inner: R,
    pending: Vec<u8>,
    discarding: bool,
}

impl<R> CappedLines<R> {
    pub(crate) fn new(inner: R) -> Self {
        Self {
            inner,
            pending: Vec::new(),
            discarding: false,
        }
    }

    pub(crate) fn get_mut(&mut self) -> &mut R {
        &mut self.inner
    }

    pub(crate) fn take_pending(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.pending)
    }

    pub(crate) fn into_inner(self) -> R {
        self.inner
    }
}

impl<R: AsyncBufRead + Unpin> CappedLines<R> {
    pub(crate) async fn next(&mut self) -> io::Result<CappedRead> {
        std::future::poll_fn(|cx| self.poll_next(cx)).await
    }

    pub(crate) async fn finish_discard(&mut self) -> io::Result<()> {
        if !self.discarding {
            return Ok(());
        }
        match self.next().await? {
            CappedRead::TooLong | CappedRead::Eof => Ok(()),
            CappedRead::Line(line) => Err(io::Error::other(format!(
                "discard ended on a line of {} bytes",
                line.len()
            ))),
        }
    }

    fn poll_next(&mut self, cx: &mut Context<'_>) -> Poll<io::Result<CappedRead>> {
        loop {
            if let Some(pos) = self.pending.iter().position(|byte| *byte == b'\n') {
                return Poll::Ready(self.take_line(pos));
            }
            let (chunk, consume_n) = match Pin::new(&mut self.inner).poll_fill_buf(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(Err(err)) => return Poll::Ready(Err(err)),
                Poll::Ready(Ok([])) => (Vec::new(), 0),
                Poll::Ready(Ok(data)) => {
                    if let Some(pos) = data.iter().position(|byte| *byte == b'\n') {
                        (
                            data.get(..=pos)
                                .map_or_else(|| data.to_vec(), <[u8]>::to_vec),
                            pos + 1,
                        )
                    } else {
                        let owned = data.to_vec();
                        let n = owned.len();
                        (owned, n)
                    }
                }
            };
            if consume_n > 0 {
                Pin::new(&mut self.inner).consume(consume_n);
            }
            if chunk.is_empty() {
                if self.discarding {
                    self.discarding = false;
                    return Poll::Ready(Ok(CappedRead::TooLong));
                }
                if self.pending.is_empty() {
                    return Poll::Ready(Ok(CappedRead::Eof));
                }
                return Poll::Ready(decode_line(std::mem::take(&mut self.pending)));
            }
            if self.discarding {
                if chunk.ends_with(b"\n") {
                    self.discarding = false;
                    return Poll::Ready(Ok(CappedRead::TooLong));
                }
                continue;
            }
            let newline = chunk.last() == Some(&b'\n');
            let body = chunk.len() - usize::from(newline);
            if self.pending.len() + body > MAX_REQUEST_LINE {
                self.pending.clear();
                if newline {
                    return Poll::Ready(Ok(CappedRead::TooLong));
                }
                self.discarding = true;
                continue;
            }
            self.pending.extend_from_slice(&chunk);
            if newline {
                let pos = self.pending.len() - 1;
                return Poll::Ready(self.take_line(pos));
            }
        }
    }

    fn take_line(&mut self, newline_pos: usize) -> io::Result<CappedRead> {
        let mut bytes: Vec<u8> = self.pending.drain(..=newline_pos).collect();
        if bytes.last() == Some(&b'\n') {
            bytes.pop();
        }
        if bytes.last() == Some(&b'\r') {
            bytes.pop();
        }
        decode_line(bytes)
    }
}

fn decode_line(bytes: Vec<u8>) -> io::Result<CappedRead> {
    String::from_utf8(bytes)
        .map(CappedRead::Line)
        .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))
}

fn response_line(response: &JsonRpcResponse) -> String {
    match serde_json::to_string(&response) {
        Ok(json) => {
            debug!("Sending: {} bytes", json.len());
            format!("{json}\n")
        }
        Err(e) => {
            error!("Failed to serialize response: {e}");
            FALLBACK_INTERNAL_ERROR.to_string()
        }
    }
}

async fn send_response(tx: &mpsc::Sender<String>, response: JsonRpcResponse) {
    let _ = tx.send(response_line(&response)).await;
}

enum InlineQueue {
    Queued,
    Closed,
    Eof,
}

/// Queue a line produced inline by the read loop while watching stdin for EOF.
async fn queue_line<R: AsyncBufRead + Unpin>(
    tx: &mpsc::Sender<String>,
    line: String,
    lines: &mut CappedLines<R>,
) -> InlineQueue {
    let mut pending = Some(line);
    let mut input_pending = false;
    loop {
        tokio::select! {
            biased;
            reserved = tx.reserve() => {
                return match reserved {
                    Ok(permit) => {
                        if let Some(msg) = pending.take() {
                            permit.send(msg);
                        }
                        InlineQueue::Queued
                    }
                    Err(_) => InlineQueue::Closed,
                };
            }
            filled = lines.get_mut().fill_buf(), if !input_pending => {
                match filled {
                    Ok([]) => return InlineQueue::Eof,
                    Ok(_) | Err(_) => input_pending = true,
                }
            }
        }
    }
}

/// Emits JSON-RPC `-32603` if a request task is dropped/aborted before queueing its response.
struct ResponseGuard {
    id: Option<Value>,
    tx: mpsc::Sender<String>,
    armed: bool,
}

impl ResponseGuard {
    fn new(id: Option<Value>, tx: mpsc::Sender<String>) -> Self {
        let armed = id.is_some();
        Self { id, tx, armed }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for ResponseGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let response = JsonRpcResponse::error(
            self.id.take(),
            JsonRpcError::internal_error("request handler did not complete"),
        );
        let line = serde_json::to_string(&response).map_or_else(
            |_| FALLBACK_INTERNAL_ERROR.to_string(),
            |json| format!("{json}\n"),
        );
        let _ = self.tx.try_send(line);
    }
}

/// Non-blocking handle for server-initiated `notifications/message` events.
#[derive(Clone)]
pub struct Notifier {
    tx: mpsc::UnboundedSender<Value>,
}

impl Notifier {
    pub fn log(&self, level: &str, logger: &str, data: &Value) {
        let _ = self.tx.send(Self::message(level, logger, data));
    }

    pub fn message(level: &str, logger: &str, data: &Value) -> Value {
        serde_json::json!({
            "jsonrpc": "2.0",
            "method": "notifications/message",
            "params": { "level": level, "logger": logger, "data": data }
        })
    }
}

async fn next_notification(rx: &mut Option<mpsc::UnboundedReceiver<Value>>) -> Option<Value> {
    match rx {
        Some(rx) => rx.recv().await,
        None => std::future::pending().await,
    }
}

pub struct StdioTransport {
    notifications: Option<mpsc::UnboundedReceiver<Value>>,
}

impl StdioTransport {
    pub fn new() -> Self {
        Self {
            notifications: None,
        }
    }

    pub fn with_notifications() -> (Self, Notifier) {
        let (tx, rx) = mpsc::unbounded_channel();
        (
            Self {
                notifications: Some(rx),
            },
            Notifier { tx },
        )
    }

    pub async fn run(self, server: McpServer) -> Result<(), io::Error> {
        run_io(
            server,
            self.notifications,
            BufReader::new(tokio::io::stdin()),
            tokio::io::stdout(),
        )
        .await
    }
}

impl Default for StdioTransport {
    fn default() -> Self {
        Self::new()
    }
}

pub(crate) async fn run_io<R, W>(
    server: McpServer,
    notifications: Option<mpsc::UnboundedReceiver<Value>>,
    reader: R,
    writer: W,
) -> Result<(), io::Error>
where
    R: AsyncBufRead + Unpin + Send + 'static,
    W: AsyncWrite + Unpin + Send + 'static,
{
    run_io_with(server, notifications, reader, writer, EOF_DRAIN_TIMEOUT).await
}

pub(crate) async fn run_io_with<R, W>(
    server: McpServer,
    mut notifications: Option<mpsc::UnboundedReceiver<Value>>,
    reader: R,
    writer: W,
    drain_timeout: Duration,
) -> Result<(), io::Error>
where
    R: AsyncBufRead + Unpin + Send + 'static,
    W: AsyncWrite + Unpin + Send + 'static,
{
    let server = Arc::new(server);
    let (tx, mut rx) = mpsc::channel::<String>(WRITER_QUEUE_LIMIT);
    let mut writer_task = tokio::spawn(async move {
        let mut writer = writer;
        while let Some(line) = rx.recv().await {
            writer.write_all(line.as_bytes()).await?;
            writer.flush().await?;
        }
        Ok::<(), io::Error>(())
    });
    let mut writer_outcome: Option<Result<(), io::Error>> = None;

    let mut lines = CappedLines::new(reader);
    let permits = Arc::new(Semaphore::new(MAX_INFLIGHT));
    let mut tasks: JoinSet<()> = JoinSet::new();
    let mut consecutive_errors: u32 = 0;

    'read: loop {
        tokio::select! {
            joined = &mut writer_task => {
                writer_outcome = Some(match joined {
                    Ok(result) => result,
                    Err(e) => Err(io::Error::other(format!("stdout writer task failed: {e}"))),
                });
                error!("stdout writer stopped; ending the read loop");
                break;
            }
            result = lines.next() => {
                match result {
                    Ok(CappedRead::Eof) => {
                        info!("client input closed (EOF); ending this session");
                        break;
                    }
                    Ok(CappedRead::TooLong) => {
                        consecutive_errors = 0;
                        warn!("refusing a request line longer than {MAX_REQUEST_LINE} bytes");
                        let err = JsonRpcError::invalid_request(&format!(
                            "request line exceeds {MAX_REQUEST_LINE} bytes"
                        ));
                        if let InlineQueue::Eof =
                            queue_line(&tx, response_line(&JsonRpcResponse::error(None, err)), &mut lines).await
                        {
                            info!("stdin closed (EOF) while queueing a request-size error");
                            break 'read;
                        }
                    }
                    Ok(CappedRead::Line(raw)) => {
                        consecutive_errors = 0;
                        let line = raw.trim();
                        if line.is_empty() {
                            continue;
                        }
                        debug!("Received: {} bytes", line.len());

                        let request: JsonRpcRequest = match serde_json::from_str(line) {
                            Ok(r) => r,
                            Err(e) => {
                                warn!("Failed to parse request: {e}");
                                let err_line = response_line(&JsonRpcResponse::error(
                                    None,
                                    JsonRpcError::parse_error(),
                                ));
                                if let InlineQueue::Eof = queue_line(&tx, err_line, &mut lines).await {
                                    info!("stdin closed (EOF) while queueing a parse error");
                                    break 'read;
                                }
                                continue;
                            }
                        };

                        // Handshake runs inline before spawning concurrent tasks so subsequent calls see initialized state.
                        if request.method == "initialize"
                            || request.method == "notifications/initialized"
                        {
                            if let Some(response) = server.handle_request(request).await
                                && let InlineQueue::Eof =
                                    queue_line(&tx, response_line(&response), &mut lines).await
                            {
                                info!("stdin closed (EOF) while queueing the handshake response");
                                break 'read;
                            }
                            continue;
                        }

                        while let Some(joined) = tasks.try_join_next() {
                            if let Err(e) = joined {
                                error!("request task failed: {e}");
                            }
                        }

                        let srv = Arc::clone(&server);
                        let out = tx.clone();
                        let permits = Arc::clone(&permits);
                        let mut guard = ResponseGuard::new(request.id.clone(), out.clone());

                        let mut input_pending = false;
                        while tasks.len() >= MAX_PENDING {
                            tokio::select! {
                                joined = tasks.join_next() => {
                                    match joined {
                                        Some(Err(e)) => error!("request task failed: {e}"),
                                        Some(Ok(())) => {}
                                        None => break,
                                    }
                                }
                                joined = &mut writer_task => {
                                    writer_outcome = Some(match joined {
                                        Ok(result) => result,
                                        Err(e) => Err(io::Error::other(format!("stdout writer task failed: {e}"))),
                                    });
                                    error!(
                                        "stdout writer stopped while {} requests were outstanding",
                                        tasks.len()
                                    );
                                    break 'read;
                                }
                                filled = lines.get_mut().fill_buf(), if !input_pending => {
                                    match filled {
                                        Ok([]) => {
                                            info!(
                                                "stdin closed (EOF) with {} requests outstanding",
                                                tasks.len()
                                            );
                                            break 'read;
                                        }
                                        Ok(_) | Err(_) => input_pending = true,
                                    }
                                }
                            }
                        }

                        tasks.spawn(async move {
                            let Ok(_permit) = permits.acquire_owned().await else { return };
                            if let Some(response) = srv.handle_request(request).await {
                                send_response(&out, response).await;
                            }
                            guard.disarm();
                        });
                    }
                    Err(e) => {
                        consecutive_errors += 1;
                        warn!(
                            "I/O error reading stdin ({consecutive_errors}/{MAX_CONSECUTIVE_ERRORS}): {e}"
                        );
                        if consecutive_errors >= MAX_CONSECUTIVE_ERRORS {
                            error!(
                                "Too many consecutive I/O errors ({consecutive_errors}), shutting down"
                            );
                            break;
                        }
                        tokio::time::sleep(Duration::from_millis(100)).await;
                    }
                }
            }
            notification = next_notification(&mut notifications), if server.is_initialized() => {
                match notification {
                    Some(notification) if !server.logging_allows(&notification) => {}
                    Some(notification) => match serde_json::to_string(&notification) {
                        Ok(json) => {
                            if let InlineQueue::Eof =
                                queue_line(&tx, format!("{json}\n"), &mut lines).await
                            {
                                info!("stdin closed (EOF) while queueing a notification");
                                break 'read;
                            }
                        }
                        Err(e) => warn!("Failed to serialize notification: {e}"),
                    },
                    None => notifications = None,
                }
            }
        }
    }

    let drain = async {
        while let Some(joined) = tasks.join_next().await {
            if let Err(e) = joined {
                error!("request task failed: {e}");
            }
        }
    };
    if tokio::time::timeout(drain_timeout, drain).await.is_err() {
        warn!(
            "in-flight requests did not finish within {drain_timeout:?} of stdin EOF; aborting them"
        );
        if tokio::time::timeout(drain_timeout, tasks.shutdown())
            .await
            .is_err()
        {
            warn!(
                "{} request task(s) could not be cancelled; abandoning them",
                tasks.len()
            );
            tasks.detach_all();
        }
    }
    drop(tx);

    match writer_outcome {
        Some(outcome) => outcome,
        None => match tokio::time::timeout(drain_timeout, &mut writer_task).await {
            Ok(Ok(outcome)) => outcome,
            Ok(Err(e)) => Err(io::Error::other(format!("stdout writer task failed: {e}"))),
            Err(_) => {
                warn!(
                    "stdout writer did not finish within {drain_timeout:?} of the last response; ending anyway"
                );
                writer_task.abort();
                Ok(())
            }
        },
    }
}
