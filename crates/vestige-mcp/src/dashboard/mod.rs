//! Memory Web Dashboard router, access guard, and on-demand lifecycle.

pub mod events;
pub mod handlers;
pub mod state;
pub mod static_files;
pub mod websocket;

use std::net::SocketAddr;
use std::sync::atomic::{AtomicU16, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use axum::Router;
use axum::extract::{Request, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use tokio::sync::{Mutex, oneshot};
use tower::ServiceBuilder;
use tower_http::cors::{AllowOrigin, CorsLayer};
use tower_http::set_header::SetResponseHeaderLayer;
use tracing::{info, warn};
use vestige_core::Storage;

use crate::cognitive::CognitiveEngine;
use state::AppState;

pub fn build_router(
    storage: Arc<Storage>,
    cognitive: Option<Arc<Mutex<CognitiveEngine>>>,
    port: u16,
) -> (Router, AppState) {
    build_guarded_router(AppState::new(storage, cognitive), AccessGuard::new(port))
}

pub fn build_router_with_event_tx(
    storage: Arc<Storage>,
    cognitive: Option<Arc<Mutex<CognitiveEngine>>>,
    event_tx: tokio::sync::broadcast::Sender<events::VestigeEvent>,
    port: u16,
) -> (Router, AppState) {
    let state = AppState::with_event_tx(storage, cognitive, event_tx);
    build_guarded_router(state, AccessGuard::new(port))
}

fn static_header(name: HeaderName, val: &'static str) -> SetResponseHeaderLayer<HeaderValue> {
    SetResponseHeaderLayer::overriding(name, HeaderValue::from_static(val))
}

pub fn build_guarded_router(state: AppState, guard: AccessGuard) -> (Router, AppState) {
    let port = guard.port;
    let origins: Vec<HeaderValue> = guard
        .origins
        .iter()
        .filter_map(|o| o.parse().ok())
        .collect();

    let cors = CorsLayer::new()
        .allow_origin(AllowOrigin::list(origins))
        .allow_methods([Method::GET, Method::POST, Method::DELETE, Method::OPTIONS])
        .allow_headers([header::CONTENT_TYPE, header::AUTHORIZATION]);

    let csp_value = format!(
        "default-src 'self'; script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval'; \
         worker-src 'self' blob:; style-src 'self' 'unsafe-inline'; \
         img-src 'self' blob: data:; \
         connect-src 'self' http://127.0.0.1:{port} http://localhost:{port} http://[::1]:{port} \
         ws://127.0.0.1:{port} ws://localhost:{port} ws://[::1]:{port}; \
         font-src 'self' data:; frame-ancestors 'none'; base-uri 'self'; form-action 'self';"
    );
    let csp = SetResponseHeaderLayer::overriding(
        header::CONTENT_SECURITY_POLICY,
        HeaderValue::from_str(&csp_value).unwrap_or_else(|_| {
            HeaderValue::from_static("default-src 'self'; frame-ancestors 'none';")
        }),
    );

    // Additional security headers
    let x_frame_options = static_header(axum::http::header::X_FRAME_OPTIONS, "DENY");
    let x_content_type_options =
        static_header(axum::http::header::X_CONTENT_TYPE_OPTIONS, "nosniff");
    let referrer_policy = static_header(
        HeaderName::from_static("referrer-policy"),
        "strict-origin-when-cross-origin",
    );
    let coop = static_header(
        HeaderName::from_static("cross-origin-opener-policy"),
        "same-origin",
    );
    let coep = static_header(
        HeaderName::from_static("cross-origin-embedder-policy"),
        "require-corp",
    );
    let permissions_policy = static_header(
        HeaderName::from_static("permissions-policy"),
        "camera=(), microphone=(), geolocation=()",
    );
    let router = Router::new()
        .route("/dashboard", get(static_files::serve_dashboard_spa))
        .route("/dashboard/", get(static_files::serve_dashboard_spa))
        .route(
            "/dashboard/{*path}",
            get(static_files::serve_dashboard_asset),
        )
        .route("/", get(handlers::serve_dashboard))
        .route("/graph", get(handlers::serve_graph))
        .route("/ws", get(websocket::ws_handler))
        .route("/api/observatory/ws", get(websocket::ws_handler))
        // Observatory live Strata bootstrap, causal why-inspector + cryptographic log verification
        .route(
            "/api/observatory/bootstrap",
            get(handlers::get_observatory_bootstrap),
        )
        .route("/api/observatory/why", get(handlers::get_observatory_why))
        .route("/api/strata/verify", get(handlers::verify_strata_log))
        // Memory CRUD
        .route("/api/memories", get(handlers::list_memories))
        .route(
            "/api/memories/{id}",
            get(handlers::get_memory).delete(handlers::delete_memory),
        )
        .route("/api/memories/{id}/promote", post(handlers::promote_memory))
        .route("/api/memories/{id}/demote", post(handlers::demote_memory))
        .route(
            "/api/memories/{id}/suppress",
            post(handlers::suppress_memory),
        )
        .route(
            "/api/memories/{id}/unsuppress",
            post(handlers::unsuppress_memory),
        )
        .route("/api/memories/{id}/audit", get(handlers::get_memory_audit))
        .route("/api/search", get(handlers::search_memories))
        .route("/api/stats", get(handlers::get_stats))
        .route("/api/health", get(handlers::health_check))
        .route("/api/timeline", get(handlers::get_timeline))
        .route("/api/changelog", get(handlers::get_changelog))
        .route("/api/graph", get(handlers::get_graph))
        .route("/api/dream", post(handlers::trigger_dream))
        .route("/api/explore", post(handlers::explore_connections))
        .route("/api/predict", post(handlers::predict_memories))
        .route("/api/importance", post(handlers::score_importance))
        .route("/api/consolidate", post(handlers::trigger_consolidation))
        .route(
            "/api/retention-distribution",
            get(handlers::retention_distribution),
        )
        .route("/api/intentions", get(handlers::list_intentions))
        .route("/api/deep_reference", post(handlers::deep_reference_query))
        .route("/api/backfill", post(handlers::backfill_query))
        .route("/api/sanhedrin/latest", get(handlers::get_sanhedrin_latest))
        .route(
            "/api/sanhedrin/telemetry",
            get(handlers::get_sanhedrin_telemetry),
        )
        .route("/api/sanhedrin/appeal", post(handlers::appeal_sanhedrin))
        .route("/api/traces", get(handlers::list_traces))
        .route("/api/traces/{run_id}", get(handlers::get_trace))
        .route("/api/traces/{run_id}/export", get(handlers::export_trace))
        .route("/api/receipts", get(handlers::list_receipts))
        .route("/api/receipts/{receipt_id}", get(handlers::get_receipt))
        .route("/api/stops", get(handlers::list_stops))
        .route("/api/mcp/{tool}", post(handlers::call_tool))
        .route("/api/duplicates", get(handlers::list_duplicates))
        .route(
            "/api/duplicates/plan",
            post(handlers::plan_duplicates_merge),
        )
        .route(
            "/api/duplicates/apply",
            post(handlers::apply_duplicates_merge),
        )
        .route("/api/contradictions", get(handlers::list_contradictions))
        .route(
            "/api/patterns/cross-project",
            get(handlers::get_cross_project_patterns),
        )
        .route("/api/memory-prs", get(handlers::list_memory_prs))
        .route(
            "/api/memory-prs/mode",
            get(handlers::get_review_mode).post(handlers::set_review_mode),
        )
        .route("/api/memory-prs/{id}", get(handlers::get_memory_pr))
        .route(
            "/api/memory-prs/{id}/{action}",
            post(handlers::act_on_memory_pr),
        )
        .layer(
            ServiceBuilder::new()
                .concurrency_limit(50)
                .layer(csp)
                .layer(x_frame_options)
                .layer(x_content_type_options)
                .layer(referrer_policy)
                .layer(permissions_policy)
                .layer(coop)
                .layer(coep)
                // Before CORS and every handler: CORS only decides whether a
                // page may read a response, never whether the request runs.
                .layer(axum::middleware::from_fn_with_state(guard, guard_access))
                .layer(cors),
        )
        .with_state(state.clone());

    (router, state)
}

fn is_ephemeral_loopback_host(host: &str) -> bool {
    if host == "[::1]" {
        return true;
    }
    for prefix in ["127.0.0.1:", "localhost:", "[::1]:"] {
        if let Some(port_str) = host.strip_prefix(prefix)
            && let Ok(p) = port_str.parse::<u16>()
            && p > 0
        {
            return true;
        }
    }
    false
}

fn is_ephemeral_loopback_origin(origin: &str) -> bool {
    origin
        .strip_prefix("http://")
        .is_some_and(is_ephemeral_loopback_host)
}

#[derive(Clone)]
pub struct AccessGuard {
    port: u16,
    hosts: Arc<[String]>,
    origins: Arc<[String]>,
    token: Arc<OnceLock<Option<String>>>,
}

impl AccessGuard {
    fn new(port: u16) -> Self {
        let mut names = vec![("127.0.0.1", port), ("localhost", port), ("[::1]", port)];
        if cfg!(debug_assertions) {
            names.extend([("127.0.0.1", 5173), ("localhost", 5173), ("[::1]", 5173)]);
        }
        let mut hosts: Vec<String> = names.iter().map(|(n, p)| format!("{n}:{p}")).collect();
        hosts.push("[::1]".to_string());
        if port == 80 {
            hosts.extend(["127.0.0.1".to_string(), "localhost".to_string()]);
        }
        let mut origins: Vec<String> = names
            .iter()
            .map(|(n, p)| format!("http://{n}:{p}"))
            .collect();
        origins.push("http://[::1]".to_string());
        Self {
            port,
            hosts: hosts.into(),
            origins: origins.into(),
            token: Arc::new(OnceLock::new()),
        }
    }

    pub fn with_token(port: u16, token: Option<&str>) -> Self {
        let guard = Self::new(port);
        let _ = guard.token.set(token.map(str::to_string));
        guard
    }

    fn token(&self) -> Option<&str> {
        self.token
            .get_or_init(crate::protocol::auth::read_auth_token)
            .as_deref()
    }

    fn allows_host(&self, host: &str) -> bool {
        self.hosts.contains(&host.to_string())
            || (self.port == 0 && is_ephemeral_loopback_host(host))
    }

    fn allows_origin(&self, origin: &str) -> bool {
        self.origins.contains(&origin.to_string())
            || (self.port == 0 && is_ephemeral_loopback_origin(origin))
    }

    fn check(&self, method: &Method, path: &str, headers: &HeaderMap) -> Result<(), Refusal> {
        let host = headers
            .get(header::HOST)
            .and_then(|v| v.to_str().ok())
            .map(str::to_ascii_lowercase);
        if !host.as_deref().is_some_and(|h| self.allows_host(h)) {
            let port = self.port;
            return Err(Refusal::forbidden(
                "forbidden_host",
                format!(
                    "this dashboard answers only to 127.0.0.1:{port}, localhost:{port}, and [::1]:{port}"
                ),
            ));
        }

        let origin = match headers.get(header::ORIGIN) {
            None => None,
            Some(value) => {
                let origin = value.to_str().map(str::to_ascii_lowercase);
                if !origin.as_deref().is_ok_and(|o| self.allows_origin(o)) {
                    return Err(Refusal::forbidden(
                        "forbidden_origin",
                        "only the dashboard's own page may call this API".to_string(),
                    ));
                }
                origin.ok()
            }
        };

        let safe = matches!(*method, Method::GET | Method::HEAD | Method::OPTIONS);
        let path_low = path.to_ascii_lowercase();
        let is_public_health = safe && path_low == "/api/health";
        let is_ws = path_low == "/ws" || path_low == "/api/observatory/ws";
        let is_api_or_ws = path_low.starts_with("/api/") || is_ws;
        let require_read_auth = std::env::var("VESTIGE_DASHBOARD_REQUIRE_READ_AUTH")
            .ok()
            .as_deref()
            == Some("1");
        let fetch_site = headers.get("sec-fetch-site").and_then(|v| v.to_str().ok());
        if !safe && matches!(fetch_site, Some(fs) if fs != "same-origin" && fs != "none") {
            return Err(Refusal::forbidden(
                "forbidden_cross_site",
                "mutating requests with Sec-Fetch-Site must be same-origin".to_string(),
            ));
        }
        if matches!(fetch_site, Some("cross-site"))
            || (matches!(fetch_site, Some("same-site")) && origin.is_none())
        {
            let navigation = safe
                && !is_api_or_ws
                && headers.get("sec-fetch-mode").and_then(|v| v.to_str().ok()) == Some("navigate");
            if !navigation {
                return Err(Refusal::forbidden(
                    "forbidden_cross_site",
                    "a page on another site cannot load this dashboard's data".to_string(),
                ));
            }
        }

        let how = "API, WebSocket, and mutating dashboard requests must carry Authorization: Bearer <token> (VESTIGE_AUTH_TOKEN, else the auth_token file beside this process's data directory)";
        let same_origin_ws = is_ws && origin.is_some() && !require_read_auth;
        if is_public_health
            || same_origin_ws
            || (safe && !is_ws && (!is_api_or_ws || !require_read_auth))
        {
            return Ok(());
        }
        if !headers.contains_key(header::AUTHORIZATION) {
            return Err(Refusal {
                status: StatusCode::UNAUTHORIZED,
                code: "auth_required",
                message: how.to_string(),
            });
        }
        let Some(expected) = self.token() else {
            return Err(Refusal {
                status: StatusCode::UNAUTHORIZED,
                code: "auth_required",
                message: format!("no token is configured: {how}"),
            });
        };
        crate::protocol::http::validate_auth(headers, expected).map_err(|(status, why)| Refusal {
            status,
            code: if status == StatusCode::UNAUTHORIZED {
                "auth_required"
            } else {
                "auth_invalid"
            },
            message: format!("{why}: {how}"),
        })
    }
}

struct Refusal {
    status: StatusCode,
    code: &'static str,
    message: String,
}

impl Refusal {
    fn forbidden(code: &'static str, message: String) -> Self {
        Self {
            status: StatusCode::FORBIDDEN,
            code,
            message,
        }
    }
}

impl IntoResponse for Refusal {
    fn into_response(self) -> Response {
        let body = serde_json::json!({
            "error": format!("{}: {}", self.code, self.message),
            "code": self.code,
        });
        (self.status, axum::Json(body)).into_response()
    }
}

async fn guard_access(State(guard): State<AccessGuard>, request: Request, next: Next) -> Response {
    match guard.check(request.method(), request.uri().path(), request.headers()) {
        Ok(()) => next.run(request).await,
        Err(refusal) => {
            tracing::debug!(
                method = %request.method(),
                path = request.uri().path(),
                code = refusal.code,
                "dashboard refused a request"
            );
            refusal.into_response()
        }
    }
}

pub static SERVING_PORT: AtomicU16 = AtomicU16::new(0);

/// Returns the live TCP port currently bound by the dashboard HTTP server, or `0` if inactive.
#[must_use]
pub fn serving_port() -> u16 {
    SERVING_PORT.load(Ordering::Relaxed)
}

async fn bind_loopback_listeners(
    port: u16,
) -> std::io::Result<(
    tokio::net::TcpListener,
    Option<tokio::net::TcpListener>,
    u16,
)> {
    let v4_addr = SocketAddr::from(([127, 0, 0, 1], port));
    let v4_listener = tokio::net::TcpListener::bind(v4_addr).await?;
    let actual_port = v4_listener.local_addr()?.port();
    let v6_addr = SocketAddr::from(([0, 0, 0, 0, 0, 0, 0, 1], actual_port));
    let v6_listener = tokio::net::TcpListener::bind(v6_addr).await.ok();
    Ok((v4_listener, v6_listener, actual_port))
}

/// Bind a non-blocking local UDP telemetry receiver (`127.0.0.1:0` or `VESTIGE_TELEMETRY_UDP`)
/// and write the bound address to the active Strata data directory, `VESTIGE_DATA_DIR/.telemetry.udp`,
/// and `~/.vestige/store/.telemetry.udp` so `vestige-hook` and `vestige-mcp` subsystems can emit
/// 256-byte `TelemetryFrame` datagrams in < 50 microseconds.
///
/// Idempotent per shared telemetry ring (`claim_udp_listener`): early startup binding in
/// [`DashboardOnDemand::new`] will never spawn a duplicate UDP listener when HTTP starts later.
fn spawn_telemetry_udp_listener(state: AppState) {
    let Ok(handle) = tokio::runtime::Handle::try_current() else {
        return;
    };
    if !state.claim_udp_listener() {
        return;
    }
    handle.spawn(async move {
        let bind_addr = std::env::var("VESTIGE_TELEMETRY_UDP")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .unwrap_or_else(|| "127.0.0.1:0".to_string());
        let Ok(sock) = tokio::net::UdpSocket::bind(&bind_addr).await else {
            return;
        };
        let Ok(local_addr) = sock.local_addr() else {
            return;
        };
        let addr_str = local_addr.to_string();
        let store_data_dir = state.storage.data_dir();
        if store_data_dir.is_dir() {
            let _ = std::fs::write(store_data_dir.join(".telemetry.udp"), &addr_str);
        }
        if let Ok(dir) = std::env::var("VESTIGE_DATA_DIR")
            && !dir.trim().is_empty()
        {
            let _ = std::fs::write(std::path::Path::new(&dir).join(".telemetry.udp"), &addr_str);
        }
        if let Some(home) = std::env::var_os("HOME")
            .or_else(|| std::env::var_os("USERPROFILE"))
            .map(std::path::PathBuf::from)
        {
            let store_dir = home.join(".vestige").join("store");
            let _ = std::fs::create_dir_all(&store_dir);
            let _ = std::fs::write(store_dir.join(".telemetry.udp"), &addr_str);
        }
        let mut buf = [0u8; 512];
        let stopped = state.stopped();
        tokio::pin!(stopped);
        loop {
            tokio::select! {
                () = &mut stopped => break,
                res = sock.recv_from(&mut buf) => {
                    match res {
                        Ok((n, _)) => {
                            if let Some(slice) = buf.get(..n)
                                && let Some(frame) = vestige_telemetry::TelemetryFrame::from_bytes(slice)
                            {
                                state.emit_telemetry(*frame);
                            }
                        }
                        Err(_) => break,
                    }
                }
            }
        }
    });
}

#[allow(
    clippy::expect_used,
    reason = "test-only UDP listener helper binds ephemeral loopback socket"
)]
pub async fn bind_test_udp_listener(state: AppState) -> SocketAddr {
    let sock = tokio::net::UdpSocket::bind("127.0.0.1:0")
        .await
        .expect("bind test telemetry udp socket");
    let local_addr = sock.local_addr().expect("udp local_addr");
    tokio::spawn(async move {
        let mut buf = [0u8; 512];
        let stopped = state.stopped();
        tokio::pin!(stopped);
        loop {
            tokio::select! {
                () = &mut stopped => break,
                res = sock.recv_from(&mut buf) => {
                    match res {
                        Ok((n, _)) => {
                            if let Some(slice) = buf.get(..n)
                                && let Some(frame) = vestige_telemetry::TelemetryFrame::from_bytes(slice)
                            {
                                state.emit_telemetry(*frame);
                            }
                        }
                        Err(_) => break,
                    }
                }
            }
        }
    });
    local_addr
}

/// Start the dashboard HTTP server (blocking — use in CLI mode).
/// Binds `TcpListener` FIRST, resolves `actual_port` (supporting `--port 0`),
/// records `SERVING_PORT`, and launches the browser only AFTER bind succeeds.
pub async fn start_dashboard(
    storage: Arc<Storage>,
    cognitive: Option<Arc<Mutex<CognitiveEngine>>>,
    port: u16,
    open_browser: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let (v4_listener, v6_listener, actual_port) = bind_loopback_listeners(port).await?;
    let (app, state) = build_router(storage, cognitive, actual_port);
    spawn_telemetry_udp_listener(state);
    SERVING_PORT.store(actual_port, Ordering::Relaxed);
    info!("Dashboard starting at http://127.0.0.1:{actual_port}");
    if open_browser {
        let url = format!("http://127.0.0.1:{actual_port}");
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(200)).await;
            let _ = open::that(&url);
        });
    }
    if let Some(v6) = v6_listener {
        let v6_app = app.clone();
        tokio::spawn(async move {
            let _ = axum::serve(v6, v6_app).await;
        });
    }
    let res = axum::serve(v4_listener, app).await;
    let _ = SERVING_PORT.compare_exchange(actual_port, 0, Ordering::Relaxed, Ordering::Relaxed);
    res?;
    Ok(())
}

pub async fn start_background(
    storage: Arc<Storage>,
    cognitive: Option<Arc<Mutex<CognitiveEngine>>>,
    port: u16,
) -> Result<AppState, Box<dyn std::error::Error>> {
    let (v4_listener, v6_listener, actual_port) = bind_loopback_listeners(port)
        .await
        .map_err(|err| Box::new(err) as Box<dyn std::error::Error>)?;
    let (app, state) = build_router(storage, cognitive, actual_port);
    serve_bound_until_stopped(app, state.clone(), v4_listener, v6_listener, actual_port);
    Ok(state)
}

pub async fn start_background_with_event_tx(
    storage: Arc<Storage>,
    cognitive: Option<Arc<Mutex<CognitiveEngine>>>,
    event_tx: tokio::sync::broadcast::Sender<events::VestigeEvent>,
    port: u16,
) -> Result<AppState, Box<dyn std::error::Error>> {
    let (v4_listener, v6_listener, actual_port) = bind_loopback_listeners(port)
        .await
        .map_err(|err| Box::new(err) as Box<dyn std::error::Error>)?;
    let (app, state) = build_router_with_event_tx(storage, cognitive, event_tx, actual_port);
    serve_bound_until_stopped(app, state.clone(), v4_listener, v6_listener, actual_port);
    Ok(state)
}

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
    running: Arc<Mutex<Option<Serving>>>,
    generations: Arc<AtomicU64>,
    telemetry_state: AppState,
}

struct Serving {
    port: u16,
    state: AppState,
    closed: oneshot::Receiver<()>,
    pinned: bool,
    leases: usize,
    generation: u64,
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

    async fn release(&self, generation: u64) {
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

    async fn start(&self, port: u16, pinned: bool) -> Result<Serving, String> {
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
    owner: DashboardOnDemand,
    generation: u64,
    pub port: u16,
    released: bool,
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

fn serve_bound_until_stopped(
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
