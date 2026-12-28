use super::{
    AsyncBufReadExt, AsyncReadExt, AsyncWrite, AsyncWriteExt, Attachment, BufReader, CLOSE_DRAIN,
    CappedLines, CappedRead, ClientSession, Duration, File, JoinHandle, Lines, MAX_REQUEST_LINE,
    MAX_STDIN_ERRORS, McpServer, OWNER_LOST_DRAIN, OWNER_QUEUE, Path, ReadHalf, Role, STDOUT_QUEUE,
    Value, elect_with_mode, info, io, json, mpsc, run_io, warn,
};

/// How a proxied session ended.
#[allow(
    clippy::large_enum_variant,
    reason = "ProxyEnd is returned once per attach session exit; avoiding heap indirection keeps the API direct"
)]
pub enum ProxyEnd {
    Closed,
    Promoted { lock: File, client: PromotedClient },
}

pub(super) struct StdinLines {
    pub(super) lines: CappedLines<BufReader<tokio::io::Stdin>>,
}

pub(super) enum StdinEvent {
    Line(String),
    Eof,
    TooLong,
}

impl StdinLines {
    pub(super) fn new() -> Self {
        Self {
            lines: CappedLines::new(BufReader::new(tokio::io::stdin())),
        }
    }

    pub(super) async fn next_line(&mut self) -> io::Result<StdinEvent> {
        Ok(match self.lines.next().await? {
            CappedRead::Line(line) => StdinEvent::Line(line),
            CappedRead::Eof => StdinEvent::Eof,
            CappedRead::TooLong => StdinEvent::TooLong,
        })
    }

    pub(super) async fn finish_discard(&mut self) -> io::Result<()> {
        self.lines.finish_discard().await
    }

    pub(super) fn take_pending(&mut self) -> Vec<u8> {
        self.lines.take_pending()
    }

    pub(super) fn into_inner(self) -> BufReader<tokio::io::Stdin> {
        self.lines.into_inner()
    }
}

pub struct PromotedClient {
    pub(super) stdin: BufReader<tokio::io::Stdin>,
    pub(super) prefix: Vec<u8>,
    pub(super) replay_id: Value,
    pub(super) stdout: mpsc::Sender<String>,
    pub(super) stdout_writer: JoinHandle<io::Result<()>>,
}

pub(super) enum Relayed {
    ClientClosed,
    OwnerLost,
}

pub(super) async fn write_lines<W: AsyncWrite + Unpin>(
    mut sink: W,
    mut lines: mpsc::Receiver<String>,
) -> io::Result<()> {
    while let Some(line) = lines.recv().await {
        sink.write_all(line.as_bytes()).await?;
        sink.flush().await?;
    }
    sink.shutdown().await
}

pub async fn proxy_stdio(
    first: Attachment,
    data_dir: &Path,
    wait: Duration,
) -> io::Result<ProxyEnd> {
    proxy_stdio_with_mode(first, data_dir, wait, false).await
}

pub async fn proxy_stdio_with_mode(
    first: Attachment,
    data_dir: &Path,
    wait: Duration,
    control_plane: bool,
) -> io::Result<ProxyEnd> {
    let (stdout, stdout_rx) = mpsc::channel::<String>(STDOUT_QUEUE);
    let stdout_writer = tokio::spawn(write_lines(tokio::io::stdout(), stdout_rx));
    let mut stdin = StdinLines::new();
    let mut session = ClientSession::new();
    let mut attachment = first;

    loop {
        let owner_pid = attachment.owner_pid;
        match relay(&mut stdin, attachment, &stdout, &mut session).await {
            Relayed::ClientClosed => {
                drop(stdout);
                let _ = tokio::time::timeout(CLOSE_DRAIN, stdout_writer).await;
                return Ok(ProxyEnd::Closed);
            }
            Relayed::OwnerLost => {
                warn!(
                    owner_pid,
                    "the Vestige server this client was attached to went away; electing another"
                );
                for line in session.abandon_in_flight() {
                    if stdout.send(line).await.is_err() {
                        return Ok(ProxyEnd::Closed);
                    }
                }
                match elect_with_mode(data_dir, wait, control_plane).await? {
                    Role::Attached(next) => {
                        info!(owner_pid = next.owner_pid, "reattached to the new owner");
                        attachment = next;
                    }
                    Role::Owner(lock) => {
                        if let Err(err) = stdin.finish_discard().await {
                            warn!(
                                "could not finish an oversized stdin line before taking over: {err}"
                            );
                        }
                        let mut prefix = session.replay().concat().into_bytes();
                        prefix.append(&mut stdin.take_pending());
                        return Ok(ProxyEnd::Promoted {
                            lock,
                            client: PromotedClient {
                                stdin: stdin.into_inner(),
                                prefix,
                                replay_id: session.replay_id.clone(),
                                stdout,
                                stdout_writer,
                            },
                        });
                    }
                }
            }
        }
    }
}

pub(super) async fn drain_owner_lines(
    owner_lines: &mut Lines<BufReader<ReadHalf>>,
    session: &mut ClientSession,
    stdout: &mpsc::Sender<String>,
    timeout: Duration,
) -> bool {
    tokio::time::timeout(timeout, async {
        while let Ok(Some(line)) = owner_lines.next_line().await {
            if session.owner_line(&line) && stdout.send(format!("{line}\n")).await.is_err() {
                break;
            }
        }
    })
    .await
    .is_ok()
}

pub(super) async fn relay(
    stdin: &mut StdinLines,
    attachment: Attachment,
    stdout: &mpsc::Sender<String>,
    session: &mut ClientSession,
) -> Relayed {
    let Attachment {
        lines: mut owner_lines,
        writer,
        ..
    } = attachment;
    let (owner_tx, owner_rx) = mpsc::channel::<String>(OWNER_QUEUE);
    let owner_writer = tokio::spawn(write_lines(writer, owner_rx));
    for line in session.replay() {
        let _ = owner_tx.try_send(line);
    }
    let mut blocked: Option<String> = None;
    let mut read_errors: u32 = 0;

    let outcome = loop {
        tokio::select! {
            line = stdin.next_line(), if blocked.is_none() => match line {
                Ok(StdinEvent::Line(line)) => {
                    read_errors = 0;
                    if line.trim().is_empty() {
                        continue;
                    }
                    let line = format!("{line}\n");
                    match owner_tx.try_send(line.clone()) {
                        Ok(()) => session.client_line(&line),
                        Err(mpsc::error::TrySendError::Full(line)) => blocked = Some(line),
                        Err(mpsc::error::TrySendError::Closed(line)) => {
                            session.client_line(&line);
                            break Relayed::OwnerLost;
                        }
                    }
                }
                Ok(StdinEvent::Eof) => break Relayed::ClientClosed,
                Ok(StdinEvent::TooLong) => {
                    read_errors = 0;
                    warn!("refusing a proxied request line longer than {MAX_REQUEST_LINE} bytes");
                    let notice = format!(
                        "{}\n",
                        json!({
                            "jsonrpc": "2.0",
                            "id": null,
                            "error": {
                                "code": -32600,
                                "message": format!("request line exceeds {MAX_REQUEST_LINE} bytes"),
                            }
                        })
                    );
                    if stdout.send(notice).await.is_err() {
                        break Relayed::ClientClosed;
                    }
                }
                Err(err) => {
                    read_errors += 1;
                    warn!("reading stdin failed ({read_errors}/{MAX_STDIN_ERRORS}): {err}");
                    if read_errors >= MAX_STDIN_ERRORS {
                        break Relayed::ClientClosed;
                    }
                    tokio::time::sleep(Duration::from_millis(100)).await;
                }
            },
            permit = owner_tx.reserve(), if blocked.is_some() => if let Ok(permit) = permit {
                let line = blocked.take().unwrap_or_default();
                session.client_line(&line);
                permit.send(line);
            } else {
                if let Some(line) = blocked.take() {
                    session.client_line(&line);
                }
                break Relayed::OwnerLost;
            },
            line = owner_lines.next_line() => if let Ok(Some(line)) = line {
                if session.owner_line(&line) && stdout.send(format!("{line}\n")).await.is_err() {
                    break Relayed::ClientClosed;
                }
            } else {
                if let Some(line) = blocked.take() {
                    session.client_line(&line);
                }
                break Relayed::OwnerLost;
            },
        }
    };

    match outcome {
        Relayed::ClientClosed => {
            drop(owner_tx);
            if !drain_owner_lines(&mut owner_lines, session, stdout, CLOSE_DRAIN).await {
                warn!(
                    "the Vestige server did not finish answering within {CLOSE_DRAIN:?} of stdin EOF"
                );
            }
            owner_writer.abort();
            Relayed::ClientClosed
        }
        Relayed::OwnerLost => {
            let _ = drain_owner_lines(&mut owner_lines, session, stdout, OWNER_LOST_DRAIN).await;
            owner_writer.abort();
            Relayed::OwnerLost
        }
    }
}

impl PromotedClient {
    pub async fn serve(self, server: McpServer) -> io::Result<()> {
        let Self {
            stdin,
            prefix,
            replay_id,
            stdout,
            stdout_writer,
        } = self;
        let reader = std::io::Cursor::new(prefix).chain(stdin);
        let (server_out, filter_in) = tokio::io::duplex(64 * 1024);
        let filter = tokio::spawn(async move {
            let mut lines = BufReader::new(filter_in).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                if answers(&line, &replay_id) {
                    continue;
                }
                if stdout.send(format!("{line}\n")).await.is_err() {
                    break;
                }
            }
        });
        let result = run_io(server, None, reader, server_out).await;
        let _ = tokio::time::timeout(CLOSE_DRAIN, filter).await;
        let _ = tokio::time::timeout(CLOSE_DRAIN, stdout_writer).await;
        result
    }
}

pub(super) fn answers(line: &str, id: &Value) -> bool {
    matches!(
        serde_json::from_str::<Value>(line),
        Ok(Value::Object(message)) if !message.contains_key("method") && message.get("id") == Some(id)
    )
}
