use super::{
    AccessGuard, AppState, Arc, AtomicU64, CognitiveEngine, Duration, Mutex, Ordering, Router,
    SERVING_PORT, Storage, bind_loopback_listeners, build_guarded_router, events, info, oneshot,
    spawn_telemetry_udp_listener, warn,
};

/// This process's dashboard, started on demand: by `VESTIGE_DASHBOARD_ENABLED`
/// at startup, by `vestige dashboard` or `vestige serve --dashboard` in this
/// process, or by a `vestige dashboard` run elsewhere that asks through the
/// attach endpoint.
///
/// Even before the HTTP server starts, `telemetry_state` binds `.telemetry.udp`
/// and subscribes to `event_tx` immediately so live session telemetry frames
/// accumulate in the bounded replay ring buffer from boot.
///
/// A dashboard this process asked for itself ([`DashboardOnDemand::ensure`])
/// serves until the process exits. One that only `vestige dashboard` runs
/// asked for ([`DashboardOnDemand::lease`]) serves while one of them still
/// runs: when the last one exits, the listener closes. An agent's server can
/// run for days, and the dashboard must not outlive the command that the
/// user believes they closed.
#[derive(Clone)]
pub struct DashboardOnDemand {
    pub(super) running: Arc<Mutex<Option<Serving>>>,
    pub(super) generations: Arc<AtomicU64>,
    pub(super) telemetry_state: AppState,
}

pub(super) struct Serving {
    pub(super) port: u16,
    pub(super) state: AppState,
    pub(super) closed: oneshot::Receiver<()>,
    pub(super) pinned: bool,
    pub(super) leases: usize,
    pub(super) generation: u64,
}

impl DashboardOnDemand {
    pub fn new(
        storage: Arc<Storage>,
        cognitive: Arc<Mutex<CognitiveEngine>>,
        event_tx: tokio::sync::broadcast::Sender<events::VestigeEvent>,
    ) -> Self {
        Self::new_with_early_udp(storage, cognitive, event_tx, true)
    }

    pub fn new_with_early_udp(
        storage: Arc<Storage>,
        cognitive: Arc<Mutex<CognitiveEngine>>,
        event_tx: tokio::sync::broadcast::Sender<events::VestigeEvent>,
        bind_udp_now: bool,
    ) -> Self {
        let telemetry_state = AppState::with_event_tx(storage, Some(cognitive), event_tx);
        if bind_udp_now {
            spawn_telemetry_udp_listener(telemetry_state.clone());
        }
        Self {
            running: Arc::new(Mutex::new(None)),
            generations: Arc::new(AtomicU64::new(0)),
            telemetry_state,
        }
    }

    /// Snapshot buffered binary telemetry frames captured since startup.
    pub fn replay_telemetry(&self) -> Vec<vestige_telemetry::TelemetryFrame> {
        self.telemetry_state.replay_telemetry()
    }

    /// Serve the dashboard on `port` until this process exits. When it
    /// already runs, its port (which may differ from `port`).
    pub async fn ensure(&self, port: u16) -> Result<u16, String> {
        let mut running = self.running.lock().await;
        if let Some(serving) = running.as_mut() {
            serving.pinned = true;
            return Ok(serving.port);
        }
        let serving = self.start(port, true).await?;
        let actual_port = serving.port;
        *running = Some(serving);
        Ok(actual_port)
    }

    pub async fn lease(&self, port: u16) -> Result<DashboardLease, String> {
        let mut running = self.running.lock().await;
        let serving = if let Some(serving) = running.as_mut() {
            serving
        } else {
            running.insert(self.start(port, false).await?)
        };
        serving.leases += 1;
        Ok(DashboardLease {
            owner: self.clone(),
            generation: serving.generation,
            port: serving.port,
            released: false,
        })
    }

    pub(super) async fn release(&self, generation: u64) {
        let mut running = self.running.lock().await;
        let Some(serving) = running.as_mut() else {
            return;
        };
        if serving.generation != generation {
            return;
        }
        serving.leases = serving.leases.saturating_sub(1);
        if serving.leases > 0 || serving.pinned {
            return;
        }
        let Some(serving) = running.take() else {
            return;
        };
        serving.state.stop();
        if tokio::time::timeout(Duration::from_secs(5), serving.closed)
            .await
            .is_err()
        {
            warn!(
                port = serving.port,
                "the dashboard listener did not close within 5s"
            );
        }
        info!(
            port = serving.port,
            "dashboard stopped: the last `vestige dashboard` using it exited"
        );
    }

    pub(super) async fn start(&self, port: u16, pinned: bool) -> Result<Serving, String> {
        let (v4_listener, v6_listener, actual_port) = bind_loopback_listeners(port)
            .await
            .map_err(|err| {
                warn!(
                    "Dashboard could not bind to port {port}: {err} (MCP server continues without dashboard)"
                );
                format!("the dashboard could not bind 127.0.0.1:{port}: {err}")
            })?;
        let serving_state = self.telemetry_state.fork_serving_generation();
        let (app, state) = build_guarded_router(serving_state, AccessGuard::new(actual_port));
        let closed =
            serve_bound_until_stopped(app, state.clone(), v4_listener, v6_listener, actual_port);
        Ok(Serving {
            port: actual_port,
            state,
            closed,
            pinned,
            leases: 0,
            generation: self.generations.fetch_add(1, Ordering::Relaxed),
        })
    }

    pub fn starter(&self) -> crate::attach::DashboardStarter {
        let this = self.clone();
        Arc::new(move |port| {
            let this = this.clone();
            Box::pin(async move {
                let lease = this.lease(port).await?;
                Ok(crate::attach::DashboardGrant {
                    url: format!("http://127.0.0.1:{}", lease.port),
                    hold: Box::new(lease),
                })
            })
        })
    }
}

pub struct DashboardLease {
    pub(super) owner: DashboardOnDemand,
    pub(super) generation: u64,
    pub port: u16,
    pub(super) released: bool,
}

impl DashboardLease {
    pub async fn release(mut self) {
        self.released = true;
        self.owner.release(self.generation).await;
    }
}

impl Drop for DashboardLease {
    fn drop(&mut self) {
        if self.released {
            return;
        }
        let owner = self.owner.clone();
        let generation = self.generation;
        if let Ok(runtime) = tokio::runtime::Handle::try_current() {
            runtime.spawn(async move { owner.release(generation).await });
        }
    }
}

pub(super) fn serve_bound_until_stopped(
    app: Router,
    state: AppState,
    v4_listener: tokio::net::TcpListener,
    v6_listener: Option<tokio::net::TcpListener>,
    actual_port: u16,
) -> oneshot::Receiver<()> {
    SERVING_PORT.store(actual_port, Ordering::Relaxed);
    info!(
        "Dashboard available at http://127.0.0.1:{actual_port} (WebSocket at ws://127.0.0.1:{actual_port}/ws)"
    );

    let (closed_tx, closed_rx) = oneshot::channel();
    spawn_telemetry_udp_listener(state.clone());
    tokio::spawn(async move {
        let v4_app = app.clone();
        let stop_v4 = state.clone();
        let v4_fut = async {
            if let Err(e) = axum::serve(v4_listener, v4_app)
                .with_graceful_shutdown(async move { stop_v4.stopped().await })
                .await
            {
                warn!("Dashboard server error: {e}");
            }
        };
        if let Some(v6_listener) = v6_listener {
            let stop_v6 = state.clone();
            let v6_fut = async {
                if let Err(e) = axum::serve(v6_listener, app)
                    .with_graceful_shutdown(async move { stop_v6.stopped().await })
                    .await
                {
                    warn!("Dashboard IPv6 server error: {e}");
                }
            };
            tokio::join!(v4_fut, v6_fut);
        } else {
            v4_fut.await;
        }
        let _ = SERVING_PORT.compare_exchange(actual_port, 0, Ordering::Relaxed, Ordering::Relaxed);
        drop(state);
        let _ = closed_tx.send(());
    });
    closed_rx
}
