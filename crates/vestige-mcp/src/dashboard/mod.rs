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
        "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; \
         img-src 'self' blob: data:; connect-src 'self' ws://127.0.0.1:{port} ws://localhost:{port}; \
         font-src 'self' data:; frame-ancestors 'none'; base-uri 'self'; form-action 'self';"
    );
    let csp = SetResponseHeaderLayer::overriding(
        header::CONTENT_SECURITY_POLICY,
        HeaderValue::from_str(&csp_value).unwrap_or_else(|_| {
            HeaderValue::from_static("default-src 'self'; frame-ancestors 'none';")
        }),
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
                .layer(static_header(header::X_FRAME_OPTIONS, "DENY"))
                .layer(static_header(header::X_CONTENT_TYPE_OPTIONS, "nosniff"))
                .layer(static_header(
                    HeaderName::from_static("referrer-policy"),
                    "strict-origin-when-cross-origin",
                ))
                .layer(static_header(
                    HeaderName::from_static("permissions-policy"),
                    "camera=(), microphone=(), geolocation=()",
                ))
                .layer(axum::middleware::from_fn_with_state(guard, guard_access))
                .layer(cors),
        )
        .with_state(state.clone());

    (router, state)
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
        let mut names = vec![("127.0.0.1", port), ("localhost", port)];
        if cfg!(debug_assertions) {
            names.extend([("127.0.0.1", 5173), ("localhost", 5173)]);
        }
        let mut hosts: Vec<String> = names.iter().map(|(n, p)| format!("{n}:{p}")).collect();
        if port == 80 {
            hosts.extend(["127.0.0.1".to_string(), "localhost".to_string()]);
        }
        let origins: Vec<String> = names
            .iter()
            .map(|(n, p)| format!("http://{n}:{p}"))
            .collect();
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

    fn check(&self, method: &Method, headers: &HeaderMap) -> Result<(), Refusal> {
        let host = headers
            .get(header::HOST)
            .and_then(|v| v.to_str().ok())
            .map(str::to_ascii_lowercase);
        if !host.is_some_and(|h| self.hosts.contains(&h)) {
            let port = self.port;
            return Err(Refusal::forbidden(
                "forbidden_host",
                format!("this dashboard answers only to 127.0.0.1:{port} and localhost:{port}"),
            ));
        }

        let origin = match headers.get(header::ORIGIN) {
            None => None,
            Some(value) => {
                let origin = value.to_str().map(str::to_ascii_lowercase);
                if !origin.as_ref().is_ok_and(|o| self.origins.contains(o)) {
                    return Err(Refusal::forbidden(
                        "forbidden_origin",
                        "only the dashboard's own page may call this API".to_string(),
                    ));
                }
                origin.ok()
            }
        };

        let safe = matches!(*method, Method::GET | Method::HEAD | Method::OPTIONS);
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
                && headers.get("sec-fetch-mode").and_then(|v| v.to_str().ok()) == Some("navigate");
            if !navigation {
                return Err(Refusal::forbidden(
                    "forbidden_cross_site",
                    "a page on another site cannot load this dashboard's data".to_string(),
                ));
            }
        }

        let how = "a request that changes memory must come from the dashboard's own page or carry Authorization: Bearer <token> (VESTIGE_AUTH_TOKEN, else the auth_token file beside this process's data directory)";
        if safe || origin.is_some() {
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
    match guard.check(request.method(), request.headers()) {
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

pub async fn start_dashboard(
    storage: Arc<Storage>,
    cognitive: Option<Arc<Mutex<CognitiveEngine>>>,
    port: u16,
    open_browser: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let (app, _state) = build_router(storage, cognitive, port);
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    info!("Dashboard starting at http://127.0.0.1:{port}");
    if open_browser {
        let url = format!("http://127.0.0.1:{port}");
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(500)).await;
            let _ = open::that(&url);
        });
    }
    let listener = tokio::net::TcpListener::bind(addr).await?;
    SERVING_PORT.store(port, Ordering::Relaxed);
    axum::serve(listener, app).await?;
    Ok(())
}

pub async fn start_background(
    storage: Arc<Storage>,
    cognitive: Option<Arc<Mutex<CognitiveEngine>>>,
    port: u16,
) -> Result<AppState, Box<dyn std::error::Error>> {
    let (app, state) = build_router(storage, cognitive, port);
    start_background_inner(app, state, port).await
}

pub async fn start_background_with_event_tx(
    storage: Arc<Storage>,
    cognitive: Option<Arc<Mutex<CognitiveEngine>>>,
    event_tx: tokio::sync::broadcast::Sender<events::VestigeEvent>,
    port: u16,
) -> Result<AppState, Box<dyn std::error::Error>> {
    let (app, state) = build_router_with_event_tx(storage, cognitive, event_tx, port);
    start_background_inner(app, state, port).await
}

async fn start_background_inner(
    app: Router,
    state: AppState,
    port: u16,
) -> Result<AppState, Box<dyn std::error::Error>> {
    serve_until_stopped(app, state.clone(), port)
        .await
        .map_err(|err| Box::new(err) as Box<dyn std::error::Error>)?;
    Ok(state)
}

#[derive(Clone)]
pub struct DashboardOnDemand {
    running: Arc<Mutex<Option<Serving>>>,
    generations: Arc<AtomicU64>,
    storage: Arc<Storage>,
    cognitive: Arc<Mutex<CognitiveEngine>>,
    event_tx: tokio::sync::broadcast::Sender<events::VestigeEvent>,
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
        Self {
            running: Arc::new(Mutex::new(None)),
            generations: Arc::new(AtomicU64::new(0)),
            storage,
            cognitive,
            event_tx,
        }
    }

    pub async fn ensure(&self, port: u16) -> Result<u16, String> {
        let mut running = self.running.lock().await;
        if let Some(serving) = running.as_mut() {
            serving.pinned = true;
            return Ok(serving.port);
        }
        let serving = self.start(port, true).await?;
        let port = serving.port;
        *running = Some(serving);
        Ok(port)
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
        let (app, state) = build_router_with_event_tx(
            Arc::clone(&self.storage),
            Some(Arc::clone(&self.cognitive)),
            self.event_tx.clone(),
            port,
        );
        let closed = serve_until_stopped(app, state.clone(), port)
            .await
            .map_err(|err| format!("the dashboard could not bind 127.0.0.1:{port}: {err}"))?;
        Ok(Serving {
            port,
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

async fn serve_until_stopped(
    app: Router,
    state: AppState,
    port: u16,
) -> std::io::Result<oneshot::Receiver<()>> {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let listener = match tokio::net::TcpListener::bind(addr).await {
        Ok(l) => l,
        Err(e) => {
            warn!(
                "Dashboard could not bind to port {port}: {e} (MCP server continues without dashboard)"
            );
            return Err(e);
        }
    };

    SERVING_PORT.store(port, Ordering::Relaxed);
    info!("Dashboard available at http://127.0.0.1:{port} (WebSocket at ws://127.0.0.1:{port}/ws)");

    let (closed_tx, closed_rx) = oneshot::channel();
    let listener = ClosingListener {
        inner: Some(listener),
        closed: Some(closed_tx),
    };
    tokio::spawn(async move {
        let stop = state.clone();
        if let Err(e) = axum::serve(listener, app)
            .with_graceful_shutdown(async move { stop.stopped().await })
            .await
        {
            warn!("Dashboard server error: {e}");
        }
        drop(state);
    });
    Ok(closed_rx)
}

struct ClosingListener {
    inner: Option<tokio::net::TcpListener>,
    closed: Option<oneshot::Sender<()>>,
}

impl ClosingListener {
    fn listener(&mut self) -> &mut tokio::net::TcpListener {
        self.inner
            .as_mut()
            .unwrap_or_else(|| unreachable!("only Drop takes the listener"))
    }
}

impl axum::serve::Listener for ClosingListener {
    type Io = tokio::net::TcpStream;
    type Addr = SocketAddr;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        axum::serve::Listener::accept(self.listener()).await
    }

    fn local_addr(&self) -> std::io::Result<Self::Addr> {
        match &self.inner {
            Some(listener) => listener.local_addr(),
            None => Err(std::io::Error::other("the dashboard listener is closed")),
        }
    }
}

impl Drop for ClosingListener {
    fn drop(&mut self) {
        drop(self.inner.take());
        if let Some(closed) = self.closed.take() {
            let _ = closed.send(());
        }
    }
}
