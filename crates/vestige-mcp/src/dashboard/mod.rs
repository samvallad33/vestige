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

mod access_guard;
mod on_demand;
pub use access_guard::*;
pub use on_demand::*;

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
            let env_override = std::env::var_os("VESTIGE_DATA_DIR")
                .is_some_and(|d| !d.is_empty());
            if !env_override && store_data_dir == store_dir {
                let _ = std::fs::create_dir_all(&store_dir); // SILENT-OK: best-effort telemetry discovery dir creation
                let _ = std::fs::write(store_dir.join(".telemetry.udp"), &addr_str); // SILENT-OK: best-effort UDP telemetry port hint
            }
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
                                && let Some(frame) = vestige_telemetry::TelemetryFrame::read_unaligned(slice)
                            {
                                state.emit_telemetry(frame);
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
                                && let Some(frame) = vestige_telemetry::TelemetryFrame::read_unaligned(slice)
                            {
                                state.emit_telemetry(frame);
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
