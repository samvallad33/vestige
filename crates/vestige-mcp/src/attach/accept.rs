use super::{
    Arc, AsyncReadExt, AsyncWriteExt, BufReader, ConstantTimeEq, ELECTION_POLL, Gate, HELLO,
    HELLO_TIMEOUT, Listener, MAX_HANDSHAKES, Notify, PendingHandshakes, PoisonError, REFUSED,
    ReadHalf, RoleTokens, Services, SessionGuard, WELCOME, WriteHalf, debug, read_handshake_line,
    run_io, warn,
};

pub(super) async fn accept_loop(
    mut listener: Listener,
    tokens: Arc<RoleTokens>,
    gate: Arc<Gate>,
    services: Arc<Services>,
    allow_control: bool,
) {
    let pending: PendingHandshakes = Arc::default();
    let mut next_id: u64 = 0;
    loop {
        let (read, write) = match listener.accept().await {
            Ok(Some(halves)) => halves,
            Ok(None) => continue,
            Err(err) => {
                warn!("attach listener could not accept a connection: {err}");
                tokio::time::sleep(ELECTION_POLL).await;
                continue;
            }
        };
        next_id += 1;
        let id = next_id;
        let evict = Arc::new(Notify::new());
        {
            let mut queue = pending.lock().unwrap_or_else(PoisonError::into_inner);
            while queue.len() >= MAX_HANDSHAKES {
                if let Some((_, oldest)) = queue.pop_front() {
                    oldest.notify_one();
                }
            }
            queue.push_back((id, Arc::clone(&evict)));
        }
        let pending = Arc::clone(&pending);
        let tokens = Arc::clone(&tokens);
        let gate = Arc::clone(&gate);
        let services = Arc::clone(&services);
        tokio::spawn(async move {
            let admitted = tokio::select! {
                admitted = admit(read, write, &tokens, &gate) => admitted,
                () = evict.notified() => None,
            };
            pending
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .retain(|(entry, _)| *entry != id);
            let Some(Admitted {
                request,
                mut reader,
                mut writer,
                guard,
            }) = admitted
            else {
                return;
            };
            let pid = std::process::id();
            match request {
                Request::Session { control_plane } => {
                    let welcome = format!(
                        "{WELCOME} {pid} proto=2 ver={}\n",
                        env!("CARGO_PKG_VERSION")
                    );
                    if writer.write_all(welcome.as_bytes()).await.is_err()
                        || writer.flush().await.is_err()
                    {
                        return;
                    }
                    let mut srv = (services.make_server)();
                    if control_plane && allow_control {
                        srv = srv.with_control_plane_authority();
                    }
                    if let Err(err) = run_io(srv, None, reader, writer).await {
                        debug!("attached session ended with an I/O error: {err}");
                    }
                }
                Request::HookScoped => {
                    let welcome = format!(
                        "{WELCOME} {pid} proto=2 ver={}\n",
                        env!("CARGO_PKG_VERSION")
                    );
                    if writer.write_all(welcome.as_bytes()).await.is_err()
                        || writer.flush().await.is_err()
                    {
                        return;
                    }
                    let srv = (services.make_server)().with_hook_scoped_authority();
                    if let Err(err) = run_io(srv, None, reader, writer).await {
                        debug!("hook-scoped attached session ended with an I/O error: {err}");
                    }
                }
                Request::OwnerIngest => {
                    let welcome = format!(
                        "{WELCOME} {pid} proto=2 ver={}\n",
                        env!("CARGO_PKG_VERSION")
                    );
                    if writer.write_all(welcome.as_bytes()).await.is_err()
                        || writer.flush().await.is_err()
                    {
                        return;
                    }
                    let srv = (services.make_server)().with_owner_ingest_authority();
                    if let Err(err) = run_io(srv, None, reader, writer).await {
                        debug!("owner-ingest attached session ended with an I/O error: {err}");
                    }
                }
                Request::CommitReceipt => {
                    let welcome = format!(
                        "{WELCOME} {pid} proto=2 ver={}\n",
                        env!("CARGO_PKG_VERSION")
                    );
                    if writer.write_all(welcome.as_bytes()).await.is_err()
                        || writer.flush().await.is_err()
                    {
                        return;
                    }
                    let srv = (services.make_server)().with_commit_receipt_authority();
                    if let Err(err) = run_io(srv, None, reader, writer).await {
                        debug!("commit-receipt attached session ended with an I/O error: {err}");
                    }
                }
                Request::Dashboard { port } => {
                    let started = match &services.dashboard {
                        Some(start) => start(port).await,
                        None => Err("this Vestige process does not serve a dashboard".to_string()),
                    };
                    let answer = match &started {
                        Ok(grant) => format!("{WELCOME} {pid} {}\n", grant.url),
                        Err(reason) => format!("{REFUSED} {}\n", reason.replace('\n', " ")),
                    };
                    if writer.write_all(answer.as_bytes()).await.is_err()
                        || writer.flush().await.is_err()
                        || started.is_err()
                    {
                        return;
                    }
                    let mut sink = [0u8; 256];
                    while matches!(reader.read(&mut sink).await, Ok(n) if n > 0) {}
                    drop(started);
                }
            }
            drop(guard);
        });
    }
}

pub(super) enum Request {
    Session { control_plane: bool },
    HookScoped,
    OwnerIngest,
    CommitReceipt,
    Dashboard { port: u16 },
}

pub(super) struct Admitted {
    pub(super) request: Request,
    pub(super) reader: BufReader<ReadHalf>,
    pub(super) writer: WriteHalf,
    pub(super) guard: SessionGuard,
}

pub(super) async fn admit(
    read: ReadHalf,
    writer: WriteHalf,
    tokens: &RoleTokens,
    gate: &Arc<Gate>,
) -> Option<Admitted> {
    let mut reader = BufReader::new(read);
    let hello = read_handshake_line(&mut reader, HELLO_TIMEOUT).await?;
    let mut words = hello
        .strip_prefix(HELLO)
        .and_then(|rest| rest.strip_prefix(' '))
        .unwrap_or("")
        .split(' ');
    let presented = words.next().unwrap_or("");
    if !bool::from(presented.as_bytes().ct_eq(tokens.endpoint.as_bytes())) {
        debug!("attach refused: wrong or missing token");
        return None;
    }
    let request = match (words.next(), words.next(), words.next()) {
        (None, _, _) => Request::Session {
            control_plane: false,
        },
        (Some("hook"), Some(presented_hook), None) => {
            if !bool::from(presented_hook.as_bytes().ct_eq(tokens.hook.as_bytes())) {
                debug!("attach refused: invalid hook-scoped token");
                return None;
            }
            Request::HookScoped
        }
        (Some("owner_ingest"), Some(presented_owner), None) => {
            if !bool::from(
                presented_owner
                    .as_bytes()
                    .ct_eq(tokens.owner_ingest.as_bytes()),
            ) {
                debug!("attach refused: invalid owner-ingest token");
                return None;
            }
            Request::OwnerIngest
        }
        (Some("commit_receipt"), Some(presented_commit), None) => {
            if !bool::from(
                presented_commit
                    .as_bytes()
                    .ct_eq(tokens.commit_receipt.as_bytes()),
            ) {
                debug!("attach refused: invalid commit-receipt token");
                return None;
            }
            Request::CommitReceipt
        }
        (Some("control"), Some(presented_ctrl), None) => {
            let Some(expected) = tokens.control.as_deref() else {
                debug!("attach refused: control-plane disabled on this endpoint");
                return None;
            };
            if !bool::from(presented_ctrl.as_bytes().ct_eq(expected.as_bytes())) {
                debug!("attach refused: invalid control-plane token");
                return None;
            }
            Request::Session {
                control_plane: true,
            }
        }
        (Some("dashboard"), Some(port), Some(presented_dash)) => {
            if !bool::from(presented_dash.as_bytes().ct_eq(tokens.dashboard.as_bytes())) {
                debug!("attach refused: invalid dashboard token");
                return None;
            }
            Request::Dashboard {
                port: port.parse().ok()?,
            }
        }
        _ => {
            debug!("attach refused: unknown request");
            return None;
        }
    };
    let guard = gate.try_enter()?;
    Some(Admitted {
        request,
        reader,
        writer,
        guard,
    })
}
