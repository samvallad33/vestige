use super::{
    Arc, AsyncBufRead, AsyncBufReadExt, AsyncReadExt, BoxFuture, COMMIT_RECEIPT_TOKEN_FILE,
    CONTROL_FILE, DASHBOARD_TOKEN_FILE, Duration, Endpoint, EndpointRole, File, HANDSHAKE_LINE_MAX,
    HOOK_TOKEN_FILE, JoinHandle, Listener, MAX_ATTACHED, McpServer, Mutex, Notify,
    OWNER_INGEST_TOKEN_FILE, Path, PathBuf, PoisonError, VecDeque, accept_loop, fs, info, io,
    new_token, publish_control_token, publish_endpoint, publish_role_token, retire_endpoint,
    try_leader_lock,
};

pub(super) async fn read_handshake_line<R: AsyncBufRead + Unpin>(
    reader: &mut R,
    timeout: Duration,
) -> Option<String> {
    let mut line = String::new();
    match tokio::time::timeout(
        timeout,
        (&mut *reader).take(HANDSHAKE_LINE_MAX).read_line(&mut line),
    )
    .await
    {
        Ok(Ok(n)) if n > 0 && line.ends_with('\n') => Some(line.trim_end().to_string()),
        _ => None,
    }
}

#[derive(Default)]
pub(super) struct GateState {
    pub(super) attached: usize,
    pub(super) closing: bool,
}

#[derive(Default)]
pub(super) struct Gate {
    pub(super) state: Mutex<GateState>,
    pub(super) idle: Notify,
}

pub(super) struct SessionGuard(pub(super) Arc<Gate>);

impl Drop for SessionGuard {
    fn drop(&mut self) {
        let mut state = self.0.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.attached -= 1;
        if state.attached == 0 {
            self.0.idle.notify_waiters();
        }
    }
}

impl Gate {
    pub(super) fn try_enter(self: &Arc<Self>) -> Option<SessionGuard> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if state.closing || state.attached >= MAX_ATTACHED {
            return None;
        }
        state.attached += 1;
        Some(SessionGuard(Arc::clone(self)))
    }

    pub(super) fn attached(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .attached
    }

    pub(super) async fn close_when_idle(&self) {
        loop {
            let notified = self.idle.notified();
            {
                let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
                if state.attached == 0 {
                    state.closing = true;
                    return;
                }
            }
            notified.await;
        }
    }
}

pub type DashboardStarter =
    Arc<dyn Fn(u16) -> BoxFuture<'static, Result<DashboardGrant, String>> + Send + Sync>;

pub struct DashboardGrant {
    pub url: String,
    pub hold: Box<dyn std::any::Any + Send + Sync>,
}

pub(super) struct Services {
    pub(super) make_server: Box<dyn Fn() -> McpServer + Send + Sync>,
    pub(super) dashboard: Option<DashboardStarter>,
}

pub struct AttachPoint {
    pub(super) data_dir: PathBuf,
    pub(super) endpoint: Endpoint,
    pub(super) role: EndpointRole,
    pub(super) _leader_lock: File,
    pub(super) gate: Arc<Gate>,
    pub(super) accept: JoinHandle<()>,
}

impl AttachPoint {
    pub async fn open<F>(
        data_dir: &Path,
        make_server: F,
        dashboard: Option<DashboardStarter>,
    ) -> io::Result<Self>
    where
        F: Fn() -> McpServer + Send + Sync + 'static,
    {
        Self::open_with_role(data_dir, make_server, dashboard, EndpointRole::Agent).await
    }

    /// Open an attach endpoint scoped to `role`. `EndpointRole::Agent` never
    /// publishes `.serve.control` and permanently refuses `Request::ControlSession`.
    pub async fn open_with_role<F>(
        data_dir: &Path,
        make_server: F,
        dashboard: Option<DashboardStarter>,
        role: EndpointRole,
    ) -> io::Result<Self>
    where
        F: Fn() -> McpServer + Send + Sync + 'static,
    {
        let leader_lock = try_leader_lock(data_dir)?.ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::WouldBlock,
                "run/leader.lock is held by another owner",
            )
        })?;
        if role == EndpointRole::Agent {
            let _ = fs::remove_file(data_dir.join(CONTROL_FILE));
        }
        let (listener, addr) = Listener::bind(data_dir).await?;
        let endpoint = Endpoint {
            addr,
            token: new_token()?,
            pid: std::process::id(),
        };
        let control_token: Option<Arc<str>> = if role == EndpointRole::Admin {
            let tok = new_token()?;
            publish_control_token(data_dir, &tok)?;
            Some(Arc::from(tok.as_str()))
        } else {
            None
        };
        let hook_token = new_token()?;
        publish_role_token(data_dir, HOOK_TOKEN_FILE, &hook_token)?;
        let dash_token = new_token()?;
        publish_role_token(data_dir, DASHBOARD_TOKEN_FILE, &dash_token)?;
        let owner_ingest_token = new_token()?;
        publish_role_token(data_dir, OWNER_INGEST_TOKEN_FILE, &owner_ingest_token)?;
        let commit_receipt_token = new_token()?;
        publish_role_token(data_dir, COMMIT_RECEIPT_TOKEN_FILE, &commit_receipt_token)?;
        publish_endpoint(data_dir, &endpoint)?;
        let gate = Arc::new(Gate::default());
        let allow_control = role == EndpointRole::Admin;
        let tokens = Arc::new(RoleTokens {
            endpoint: Arc::from(endpoint.token.as_str()),
            hook: Arc::from(hook_token.as_str()),
            dashboard: Arc::from(dash_token.as_str()),
            owner_ingest: Arc::from(owner_ingest_token.as_str()),
            commit_receipt: Arc::from(commit_receipt_token.as_str()),
            control: control_token,
        });
        let accept = tokio::spawn(accept_loop(
            listener,
            tokens,
            Arc::clone(&gate),
            Arc::new(Services {
                make_server: Box::new(make_server),
                dashboard,
            }),
            allow_control,
        ));
        info!(
            endpoint = ?endpoint.addr,
            ?role,
            "other Vestige clients on this machine attach to this server"
        );
        Ok(Self {
            data_dir: data_dir.to_path_buf(),
            endpoint,
            role,
            _leader_lock: leader_lock,
            gate,
            accept,
        })
    }

    pub fn attached(&self) -> usize {
        self.gate.attached()
    }

    pub async fn close(self) {
        let attached = self.gate.attached();
        if attached > 0 {
            info!(
                attached,
                "own client closed; still serving attached sessions until they close"
            );
        }
        self.gate.close_when_idle().await;
    }
}

impl Drop for AttachPoint {
    fn drop(&mut self) {
        self.accept.abort();
        retire_endpoint(
            &self.data_dir,
            &self.endpoint,
            self.role == EndpointRole::Admin,
        );
    }
}

pub(super) type PendingHandshakes = Arc<Mutex<VecDeque<(u64, Arc<Notify>)>>>;

pub(super) struct RoleTokens {
    pub(super) endpoint: Arc<str>,
    pub(super) hook: Arc<str>,
    pub(super) dashboard: Arc<str>,
    pub(super) owner_ingest: Arc<str>,
    pub(super) commit_receipt: Arc<str>,
    pub(super) control: Option<Arc<str>>,
}
