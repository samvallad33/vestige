//! stdio Transport for MCP
//!
//! Handles JSON-RPC communication over stdin/stdout.
//! v1.9.2: Async tokio I/O with error resilience.
//! Requests are dispatched concurrently: the read loop never awaits a handler
//! before reading the next line. See [`run_io`].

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

/// One JSON-RPC line on stdio or an attach socket, not counting the newline.
///
/// The same ceiling as the HTTP transport's request body. A longer line is
/// refused and discarded through its newline; it is not buffered and it is
/// not parsed.
pub(crate) const MAX_REQUEST_LINE: usize = MAX_BODY_SIZE;

/// Maximum consecutive I/O errors before giving up
const MAX_CONSECUTIVE_ERRORS: u32 = 5;

/// Requests served concurrently before a newly spawned one waits for a permit.
///
/// INVARIANT this number is chosen against: the process must not put more
/// blocking work on the tokio runtime than the runtime has worker threads.
/// `main` builds `Builder::new_multi_thread()` with no `worker_threads`,
/// which sizes the pool to the CPU count, so the floor is a 4-core machine.
/// The concurrent consumers of those threads are: these MAX_INFLIGHT stdio
/// handlers, the dashboard's axum server (the HTTP MCP transport in
/// `protocol/http.rs` is itself capped at `CONCURRENCY_LIMIT`), at most one
/// consolidation worker (the storage backend's `run_consolidation` is
/// synchronous and occupies one worker for its whole run;
/// `McpServer::claim_consolidation` is what holds it to one, and before that
/// claim existed several handlers could each spawn their own), plus the
/// single writer task here and the reader.
///
/// The cap also bounds how many blocking `std::sync::Mutex<Connection>` guards
/// can queue on the one reader/writer connection pair in `vestige-core`
/// (`storage/sqlite/mod.rs`), which is the residual serialization this
/// transport change does NOT remove.
const MAX_INFLIGHT: usize = 16;

/// Requests read off stdin and not yet finished, before the read loop waits.
///
/// The in-flight cap alone does not bound this: a task waiting for a permit
/// still holds its parsed request. Without this second cap a client can push
/// work into the process faster than it is served and the queue grows in
/// memory rather than in the pipe. Reaching it reinstates head-of-line waiting
/// at MAX_PENDING outstanding requests.
///
/// The wait at this cap polls stdin EOF and the writer's death as well as the
/// task set, because both can happen while it waits and neither would be seen
/// otherwise. What it cannot see is EOF sitting behind input the client has
/// already written and this loop has not read: EOF is only reachable once that
/// input is consumed, and consuming it is what the cap exists to stop. That
/// case ends when the tasks finish or the writer dies, both of which the wait
/// does observe. [`queue_line`] carries the same limit, for the same reason.
const MAX_PENDING: usize = MAX_INFLIGHT * 4;

/// Response lines queued for the writer task before a sender waits.
///
/// Bounded so that a client which stops reading stops this process accepting
/// work. See the channel's construction in [`run_io`] for what an unbounded
/// one measured.
const WRITER_QUEUE_LIMIT: usize = MAX_INFLIGHT * 4;

/// How long in-flight requests get to finish after stdin closes, then how long
/// the abort that follows gets to land, then how long the writer gets to drain
/// what is queued.
///
/// A handler parked on a lock no living client can release must not keep the
/// process, and the SQLite file it holds, alive after its client is gone.
/// Whatever has not finished by the first bound is aborted; whatever has not
/// stopped by the second is abandoned and [`run_io`] returns anyway. A task
/// that is cancelled drops its [`ResponseGuard`] and its id is answered. A task
/// with no await point to be cancelled at, which is what a handler inside a
/// blocking `std::sync::Mutex<Connection>` is, keeps its guard and its id is
/// not answered.
const EOF_DRAIN_TIMEOUT: Duration = Duration::from_secs(5);

/// Emitted when a response cannot be serialized and the id is unrecoverable.
const FALLBACK_INTERNAL_ERROR: &str = "{\"jsonrpc\":\"2.0\",\"id\":null,\"error\":{\"code\":-32603,\"message\":\"Internal error\"}}\n";

/// What [`CappedLines::next`] read.
#[derive(Debug)]
pub(crate) enum CappedRead {
    /// One line, without its line ending.
    Line(String),
    /// The reader is at EOF and no partial line remains.
    Eof,
    /// The line was longer than [`MAX_REQUEST_LINE`]. Its bytes were
    /// discarded through the newline (or through EOF).
    TooLong,
}

/// Newline-delimited reader with a hard cap, and the cancel-safety of
/// `tokio::io::Lines`.
///
/// Every byte already taken from the inner reader lives in `pending` or has
/// been discarded under `discarding`. Dropping the future `next` returns
/// does not drop those bytes, so a `select!` that picks another branch does
/// not lose the start of a line. `read_line` into a future-local buffer does.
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

    /// Bytes of the current line already taken, not yet ended by a newline.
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

    /// Finish throwing away an oversized line so the following bytes are the
    /// next line. A no-op when this reader is not mid-discard.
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
                let bytes = std::mem::take(&mut self.pending);
                return Poll::Ready(decode_line(bytes));
            }
            if self.discarding {
                if chunk.ends_with(b"\n") {
                    self.discarding = false;
                    return Poll::Ready(Ok(CappedRead::TooLong));
                }
                continue;
            }
            let newline = chunk.last() == Some(&b'\n');
            let body = if newline {
                chunk.len() - 1
            } else {
                chunk.len()
            };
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

/// One response, serialized into the single line this transport writes.
fn response_line(response: &JsonRpcResponse) -> String {
    match serde_json::to_string(&response) {
        Ok(json) => {
            debug!("Sending: {} bytes", json.len());
            format!("{json}\n")
        }
        Err(e) => {
            error!("Failed to serialize response: {}", e);
            FALLBACK_INTERNAL_ERROR.to_string()
        }
    }
}

/// Queue one response line for the single writer task, from inside a request
/// task.
///
/// Waits when the queue is full. That wait is the backpressure, and it ends
/// when the client reads or when the writer dies (the writer owns the
/// receiver, so its death closes the channel and this returns at once). A task
/// still waiting here when stdin closes is aborted by the EOF bound in
/// [`run_io_with`]. The read loop queues its own lines through [`queue_line`],
/// which watches stdin while it waits.
async fn send_response(tx: &mpsc::Sender<String>, response: JsonRpcResponse) {
    let _ = tx.send(response_line(&response)).await;
}

/// How an attempt by the read loop to queue a line ended.
enum InlineQueue {
    /// The line is queued for the writer.
    Queued,
    /// The writer is gone, so the channel is closed and the line is dropped.
    /// The read loop's own writer arm carries the outcome out.
    Closed,
    /// stdin is at EOF and the queue is still full, so the loop should end.
    Eof,
}

/// Queue one line the READ LOOP itself produces, while still watching stdin.
///
/// The loop queues three kinds of line without spawning a task: a parse error,
/// the handshake response, and a notification. Each of those awaits the
/// bounded writer channel, and while it does, the loop's own `select!` is not
/// running, so nothing else it watches is observed. A dead writer needs no arm
/// here, because the writer task owns the receiver and its death closes the
/// channel. Stdin EOF does need one, and it is observable on exactly the terms
/// the wait at [`MAX_PENDING`] has: only when the client has left nothing
/// unread, because EOF sits behind whatever it has already written.
async fn queue_line<R>(
    tx: &mpsc::Sender<String>,
    line: String,
    lines: &mut CappedLines<R>,
) -> InlineQueue
where
    R: AsyncBufRead + Unpin,
{
    let mut pending = Some(line);
    let mut input_pending = false;
    loop {
        tokio::select! {
            // Poll `tx.reserve()` first: when a one-shot client pipes `initialize\n`
            // and closes stdin immediately, both `tx.reserve()` (empty queue) and
            // `fill_buf()` (EOF) are immediately ready. Without `biased;`, tokio
            // randomly picks the EOF arm ~50% of the time and drops the handshake reply.
            biased;
            reserved = tx.reserve() => {
                return match reserved {
                    Ok(permit) => {
                        if let Some(msg) = pending.take() { permit.send(msg); }
                        InlineQueue::Queued
                    }
                    Err(_) => InlineQueue::Closed,
                };
            }
            // `fill_buf` reads without consuming and is cancel safe (tokio
            // docs), so polling it here cannot take a line the read arm would
            // otherwise get. An empty buffer is EOF; a non-empty one means EOF
            // is not reachable yet, and the branch is disabled rather than
            // left ready forever.
            filled = lines.get_mut().fill_buf(), if !input_pending => {
                match filled {
                    Ok([]) => return InlineQueue::Eof,
                    Ok(_) | Err(_) => input_pending = true,
                }
            }
        }
    }
}

/// Emits a `-32603` for `id` if the task holding it is dropped before the
/// handler returns, so a client is never left waiting forever on a request that
/// will never produce a response.
///
/// SCOPE — this is not panic isolation in a release binary. The workspace sets
/// `[profile.release] panic = "abort"`, so a panicking handler aborts the
/// process without unwinding and no destructor runs at all. What the guard does
/// cover is the drop/cancel path: a task dropped while the `JoinSet` is torn
/// down, any future cancellation arm, and a panic under the unwinding dev/test
/// profile, which is how the unit test below exercises it.
struct ResponseGuard {
    id: Option<Value>,
    tx: mpsc::Sender<String>,
    armed: bool,
}

impl ResponseGuard {
    /// A guard for `id`.
    ///
    /// A guard built for a JSON-RPC notification is inert. A notification
    /// carries no id and MUST NOT be answered, and `JsonRpcResponse` skips a
    /// `None` id when it serializes, so an armed guard would emit
    /// `{"jsonrpc":"2.0","error":{..}}` with no id at all, which is not a
    /// response object.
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
        let line = match serde_json::to_string(&response) {
            Ok(json) => format!("{json}\n"),
            Err(_) => FALLBACK_INTERNAL_ERROR.to_string(),
        };
        // `try_send`, because `Drop` cannot await. A full queue means the
        // client has already stopped reading, so this is a line it would not
        // have seen either way.
        let _ = self.tx.try_send(line);
    }
}

// Handler behaviour driven from the real dispatch arm by a request method, so
// that the guard's drop paths and the EOF bound are exercised through the
// production code rather than a copy of it. Compiled out of every build but
// this crate's own unit tests.

/// Handle that background work (a first-run model download, a reranker load)
/// uses to push server-initiated `notifications/message` lines onto stdout
/// between responses. Clients that render MCP logging show them; others
/// ignore them. Sending never blocks and never fails the sender.
#[derive(Clone)]
pub struct Notifier {
    tx: mpsc::UnboundedSender<Value>,
}

impl Notifier {
    /// Queue one logging notification. `level` is an MCP log level
    /// (`info`, `warning`, ...), `logger` names the subsystem.
    pub fn log(&self, level: &str, logger: &str, data: &Value) {
        let _ = self.tx.send(Self::message(level, logger, data));
    }

    /// The wire shape of a logging notification, kept pure for tests.
    pub fn message(level: &str, logger: &str, data: &Value) -> Value {
        serde_json::json!({
            "jsonrpc": "2.0",
            "method": "notifications/message",
            "params": { "level": level, "logger": logger, "data": data }
        })
    }
}

/// Resolve the next queued notification, or wait forever when the transport
/// has no notification channel (or the channel closed and was dropped).
async fn next_notification(rx: &mut Option<mpsc::UnboundedReceiver<Value>>) -> Option<Value> {
    match rx {
        Some(rx) => rx.recv().await,
        None => std::future::pending().await,
    }
}

/// stdio Transport for MCP server
pub struct StdioTransport {
    notifications: Option<mpsc::UnboundedReceiver<Value>>,
}

impl StdioTransport {
    pub fn new() -> Self {
        Self {
            notifications: None,
        }
    }

    /// A transport plus the [`Notifier`] that feeds it.
    pub fn with_notifications() -> (Self, Notifier) {
        let (tx, rx) = mpsc::unbounded_channel();
        (
            Self {
                notifications: Some(rx),
            },
            Notifier { tx },
        )
    }

    /// Run the MCP server over stdio with error resilience.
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

/// The transport loop, over any reader/writer pair so it is testable.
///
/// Each request is dispatched as its own task, so one slow handler no longer
/// stalls every other request on the same connection. Previously
/// `handle_request(..).await` sat inline in the read loop, which meant the next
/// line was not even read until the current request finished: a client's `ping`
/// queued behind a long embedding call waited for that call to return, and N
/// concurrent requests completed in an N x service-time staircase.
///
/// Responses are returned out of order. That is well formed: JSON-RPC
/// correlates a response to its request by `id`, and the MCP stdio transport
/// imposes no ordering beyond one JSON document per line.
///
/// `Lines::next_line` is cancel safe (tokio docs); `read_line` is not, and a
/// cancelled `read_line` loses the bytes it had already pulled off stdin.
///
/// Backpressure is kept: the writer channel is bounded, the number of requests
/// read but not finished is capped at MAX_PENDING, and a writer that can no
/// longer write ends the loop and is reported to the caller.
///
/// TERMINATION, stated as what is guaranteed. Once stdin EOF or the writer's
/// death is observed, this function returns after at most three
/// `EOF_DRAIN_TIMEOUT` bounds, whatever the handlers are doing: the drain is
/// bounded, the abort that follows it is bounded, the final wait for the
/// writer is bounded, and what is still running after that is detached rather
/// than waited for.
///
/// Two things are NOT guaranteed.
///
/// First, a handler that cannot be cancelled keeps running on the runtime after
/// this returns, so the caller has to stop the runtime without joining it (see
/// `stop_runtime`, `join_runtime` and `leave_without_running_exit_handlers` in
/// `main.rs`) for the process to exit.
///
/// Second, the loop can block on the bounded writer channel, and while it does
/// it observes stdin EOF only when the client has left nothing unread. That
/// covers EVERY place the loop waits on that channel: the wait at
/// [`MAX_PENDING`], and the three lines the loop queues itself through
/// [`queue_line`] rather than from a task, which are a parse error, the
/// handshake response and a notification. In each of them EOF is only reachable
/// once the input already written has been consumed, and each is left when the
/// client reads, when the writer dies, or on that EOF. A request TASK blocked
/// on the same channel does not hold the loop at all, and is bounded by the EOF
/// drain below.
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

/// [`run_io`] with the post-EOF drain bound as a parameter, so a test can pick
/// a short one.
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

    // ONE writer task owns the sink; nothing else may write to it. Two tasks
    // interleaving `write_all` could splice two JSON documents into one line,
    // which the stdio transport forbids ("Messages are delimited by newlines,
    // and MUST NOT contain embedded newlines").
    //
    // BOUNDED, so a client that stops reading stops this process accepting
    // work. The serial loop got that for free by writing each response inline:
    // a blocked stdout blocked the reader. Spawning removed that, and an
    // unbounded channel here removed what was left of it. Measured over a
    // duplex pair with the sink blocked at 64 bytes and an unbounded channel,
    // run_io accepted 20,000 requests off stdin and held every response in
    // memory. A handler that already holds a permit can now wait on this
    // channel. Bounded in exchange: MAX_INFLIGHT handlers, WRITER_QUEUE_LIMIT
    // queued lines, and MAX_PENDING requests read but not finished.
    let (tx, mut rx) = mpsc::channel::<String>(WRITER_QUEUE_LIMIT);
    let mut writer_task = tokio::spawn(async move {
        let mut writer = writer;
        while let Some(line) = rx.recv().await {
            writer.write_all(line.as_bytes()).await?;
            // Flush per line: a client is blocked on this exact response.
            writer.flush().await?;
        }
        Ok::<(), io::Error>(())
    });
    // Set when the writer stops before stdin does, so the loop below neither
    // polls a finished `JoinHandle` again nor awaits it twice.
    let mut writer_outcome: Option<Result<(), io::Error>> = None;

    let mut lines = CappedLines::new(reader);
    let permits = Arc::new(Semaphore::new(MAX_INFLIGHT));
    let mut tasks: JoinSet<()> = JoinSet::new();
    let mut consecutive_errors: u32 = 0;

    'read: loop {
        tokio::select! {
            // A sink that can no longer be written to ends the loop. Without
            // this arm the reader keeps accepting requests and the server
            // keeps serving them into a void, and `run_io` returns `Ok(())`
            // while its client sees nothing.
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
                        // Clean EOF — stdin closed
                        // Also an attached session's socket closing, where
                        // the serving process itself keeps running.
                        info!("client input closed (EOF); ending this session");
                        break;
                    }
                    Ok(CappedRead::TooLong) => {
                        consecutive_errors = 0;
                        warn!(
                            "refusing a request line longer than {MAX_REQUEST_LINE} bytes"
                        );
                        let queued = queue_line(
                            &tx,
                            response_line(&JsonRpcResponse::error(
                                None,
                                JsonRpcError::invalid_request(&format!(
                                    "request line exceeds {MAX_REQUEST_LINE} bytes"
                                )),
                            )),
                            &mut lines,
                        )
                        .await;
                        if let InlineQueue::Eof = queued {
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

                        // Parse JSON-RPC request
                        let request: JsonRpcRequest = match serde_json::from_str(line) {
                            Ok(r) => r,
                            Err(e) => {
                                warn!("Failed to parse request: {}", e);
                                let queued = queue_line(
                                    &tx,
                                    response_line(&JsonRpcResponse::error(
                                        None,
                                        JsonRpcError::parse_error(),
                                    )),
                                    &mut lines,
                                )
                                .await;
                                if let InlineQueue::Eof = queued {
                                    info!("stdin closed (EOF) while queueing a parse error");
                                    break 'read;
                                }
                                continue;
                            }
                        };

                        // ORDERING: the handshake is handled INLINE, before
                        // anything is spawned. `McpServer::handle_request`
                        // rejects every other method with
                        // `server_not_initialized` until `initialize`
                        // completes -- `server/discover` is the one exemption,
                        // documented at that check -- so a spawned
                        // `tools/call` could otherwise overtake the handshake
                        // and be refused. It is also what flips
                        // `is_initialized`, which gates the notification arm
                        // below. Everything after it is order-independent.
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

                        // Reap what has finished, without blocking.
                        while let Some(joined) = tasks.try_join_next() {
                            if let Err(e) = joined {
                                error!("request task failed: {}", e);
                            }
                        }

                        let srv = Arc::clone(&server);
                        let out = tx.clone();
                        let permits = Arc::clone(&permits);
                        // The guard is built BEFORE the cap wait below, so a
                        // request this loop has parsed and then abandons --
                        // because the wait ended in EOF or a dead writer -- is
                        // still answered as the guard drops.
                        let mut guard = ResponseGuard::new(request.id.clone(), out.clone());

                        // PENDING CAP. Reading further while MAX_PENDING
                        // requests are already outstanding would let a client
                        // queue unbounded work inside this process instead of
                        // leaving it in the pipe. This wait is the
                        // backpressure. The defect this change removes was a
                        // wait on every single request, at every depth.
                        //
                        // The wait polls stdin and the writer too. A stalled
                        // sink can hold the tasks here indefinitely, and with
                        // only `join_next` to wait on, a client that closed
                        // stdin or a writer that died went unnoticed for as
                        // long as that lasted. Measured before this arm
                        // existed: with the sink blocked and stdin closed,
                        // `run_io` had not returned 15 s later.
                        let mut input_pending = false;
                        while tasks.len() >= MAX_PENDING {
                            tokio::select! {
                                joined = tasks.join_next() => {
                                    match joined {
                                        Some(Err(e)) => error!("request task failed: {}", e),
                                        Some(Ok(())) => {}
                                        None => break,
                                    }
                                }
                                joined = &mut writer_task => {
                                    writer_outcome = Some(match joined {
                                        Ok(result) => result,
                                        Err(e) => Err(io::Error::other(
                                            format!("stdout writer task failed: {e}")
                                        )),
                                    });
                                    error!(
                                        "stdout writer stopped while {} requests were outstanding",
                                        tasks.len()
                                    );
                                    break 'read;
                                }
                                // `fill_buf` reads without consuming, and is
                                // cancel safe (tokio docs), so polling it here
                                // cannot take a line the read arm would
                                // otherwise get. An empty buffer is EOF. A
                                // non-empty one means EOF is not reachable yet,
                                // and the branch is disabled rather than left
                                // to return ready forever.
                                filled = lines.get_mut().fill_buf(), if !input_pending => {
                                    match filled {
                                        Ok([]) => {
                                            info!(
                                                "stdin closed (EOF) with {} requests outstanding",
                                                tasks.len()
                                            );
                                            break 'read;
                                        }
                                        // The read arm handles both of these
                                        // when the cap clears and it runs again.
                                        Ok(_) | Err(_) => input_pending = true,
                                    }
                                }
                            }
                        }

                        tasks.spawn(async move {
                            // The permit is acquired INSIDE the task, never in
                            // the read loop. Waiting for it out there would
                            // stop draining stdin and reintroduce exactly the
                            // head-of-line blocking this change removes, and it
                            // would stop a cheap call from overtaking queued
                            // slow ones.
                            // Only on a closed semaphore, i.e. shutdown.
                            // The guard answers the id as it drops.
                            let Ok(_permit) = permits.acquire_owned().await else { return };
                            // Drives the guard's drop paths through the real
                            // dispatch arm. Compiled out of every build but
                            // this crate's own unit tests.
                            let response = srv.handle_request(request).await;
                            if let Some(response) = response {
                                send_response(&out, response).await;
                            }
                            // Disarmed only once the response is QUEUED. The
                            // wait inside `send_response` is a cancellation
                            // point, and it is exactly where the EOF abort
                            // finds a task whose client stopped reading.
                            // Disarming before it would leave that id with
                            // neither its response nor a `-32603`.
                            guard.disarm();
                        });
                    }
                    Err(e) => {
                        consecutive_errors += 1;
                        warn!(
                            "I/O error reading stdin ({}/{}): {}",
                            consecutive_errors, MAX_CONSECUTIVE_ERRORS, e
                        );
                        if consecutive_errors >= MAX_CONSECUTIVE_ERRORS {
                            error!(
                                "Too many consecutive I/O errors ({}), shutting down",
                                consecutive_errors
                            );
                            break;
                        }
                        // Brief pause before retrying
                        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
                    }
                }
            }
            // Held until the handshake completes: a logging line before the
            // initialize response would desync a client that reads the next
            // line as its answer. The channel buffers meanwhile.
            notification = next_notification(&mut notifications), if server.is_initialized() => {
                match notification {
                    Some(notification) if !server.logging_allows(&notification) => {},
                    Some(notification) => match serde_json::to_string(&notification) {
                        Ok(json) => {
                            if let InlineQueue::Eof =
                                queue_line(&tx, format!("{json}\n"), &mut lines).await
                            {
                                info!("stdin closed (EOF) while queueing a notification");
                                break 'read;
                            }
                        }
                        Err(e) => warn!("Failed to serialize notification: {}", e),
                    },
                    // Every sender is gone: park the branch instead of
                    // spinning on a closed channel.
                    None => notifications = None,
                }
            }
        }
    }

    // EOF drain, BOUNDED: finish the in-flight requests if they finish
    // quickly, then close the channel and wait for the writer, so the last
    // response reaches the client before exit. An unbounded drain here waits
    // on a handler parked in a lock, which outlives the client that asked for
    // it: this server's own consolidation pass has been measured holding the
    // storage writer mutex for minutes.
    let drain = async {
        while let Some(joined) = tasks.join_next().await {
            if let Err(e) = joined {
                error!("request task failed: {}", e);
            }
        }
    };
    if tokio::time::timeout(drain_timeout, drain).await.is_err() {
        warn!(
            "in-flight requests did not finish within {:?} of stdin EOF; aborting them",
            drain_timeout
        );
        // A cancelled task drops its ResponseGuard, which queues a -32603 for
        // its id while the channel is still open. Two cases are not answered:
        // a task that cannot be cancelled keeps its guard, and a guard whose
        // queue is full discards the line, because `Drop` cannot wait.
        //
        // THE ABORT IS BOUNDED TOO. `JoinSet::shutdown` aborts every task and
        // then waits for each to stop, and an abort only lands at an await
        // point. A handler inside a blocking `std::sync::Mutex<Connection>`
        // has none, so that wait lasts as long as the lock is held. Measured
        // with a handler parked on a `std::sync::Mutex`: an unbounded
        // `shutdown().await` had not returned 10 s after EOF, and returned
        // only when the lock was released.
        if tokio::time::timeout(drain_timeout, tasks.shutdown())
            .await
            .is_err()
        {
            warn!(
                "{} request task(s) could not be cancelled; abandoning them",
                tasks.len()
            );
            // They are already aborted and will stop at their next await
            // point, if they reach one. Detaching means this function neither
            // waits for them nor aborts them again as the set drops.
            tasks.detach_all();
        }
    }
    drop(tx);

    match writer_outcome {
        Some(outcome) => outcome,
        // BOUNDED for the same reason the abort above is. An abandoned task
        // still holds a sender, so the channel never closes, so the writer
        // never reaches the end of its loop. Everything queued before this
        // point has been written by the time the bound expires; what is left
        // is a channel that will not close.
        None => match tokio::time::timeout(drain_timeout, &mut writer_task).await {
            Ok(Ok(outcome)) => outcome,
            Ok(Err(e)) => Err(io::Error::other(format!("stdout writer task failed: {e}"))),
            Err(_) => {
                warn!(
                    "stdout writer did not finish within {:?} of the last response; \
                     ending anyway",
                    drain_timeout
                );
                writer_task.abort();
                Ok(())
            }
        },
    }
}

impl Default for StdioTransport {
    fn default() -> Self {
        Self::new()
    }
}
