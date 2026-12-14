//! Streamable HTTP transport for MCP (`POST /mcp`, `DELETE /mcp`).

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::extract::{DefaultBodyLimit, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::IntoResponse;
use axum::routing::{delete, post};
use axum::{Json, Router};
use subtle::ConstantTimeEq;
use tokio::sync::{Mutex, RwLock, broadcast};
use tower::ServiceBuilder;
use tower::limit::ConcurrencyLimitLayer;
use tower_http::cors::CorsLayer;
use tracing::{info, warn};

use crate::cognitive::CognitiveEngine;
use crate::dashboard::events::VestigeEvent;
use crate::protocol::types::{JsonRpcRequest, JsonRpcResponse, MCP_VERSION};
use crate::server::McpServer;
use vestige_core::Storage;

const MAX_SESSIONS: usize = 100;
const SESSION_TIMEOUT: Duration = Duration::from_mins(30);
const REAPER_INTERVAL: Duration = Duration::from_mins(5);
const CONCURRENCY_LIMIT: usize = 50;
pub(crate) const MAX_BODY_SIZE: usize = 256 * 1024;

struct Session {
    server: McpServer,
    last_active: Instant,
    protocol_version: String,
}

#[derive(Clone)]
pub struct HttpTransportState {
    sessions: Arc<RwLock<HashMap<String, Arc<Mutex<Session>>>>>,
    storage: Arc<Storage>,
    cognitive: Arc<Mutex<CognitiveEngine>>,
    event_tx: broadcast::Sender<VestigeEvent>,
    auth_token: String,
    allowed_origins: Arc<Vec<String>>,
}

pub async fn start_http_transport(
    storage: Arc<Storage>,
    cognitive: Arc<Mutex<CognitiveEngine>>,
    event_tx: broadcast::Sender<VestigeEvent>,
    auth_token: String,
    port: u16,
) -> Result<(), Box<dyn std::error::Error>> {
    let state = HttpTransportState {
        sessions: Arc::new(RwLock::new(HashMap::new())),
        storage,
        cognitive,
        event_tx,
        auth_token,
        allowed_origins: Arc::new(allowed_origins(port)),
    };

    let sessions = Arc::clone(&state.sessions);
    tokio::spawn(async move {
        loop {
            tokio::time::sleep(REAPER_INTERVAL).await;
            let mut map = sessions.write().await;
            let before = map.len();
            map.retain(|_id, session| match session.try_lock() {
                Ok(s) => s.last_active.elapsed() < SESSION_TIMEOUT,
                Err(_) => true,
            });
            let removed = before - map.len();
            if removed > 0 {
                info!(
                    "Session reaper: removed {removed} idle sessions ({} active)",
                    map.len()
                );
            }
        }
    });

    let cors_origins: Vec<_> = state
        .allowed_origins
        .iter()
        .filter_map(|origin| origin.parse().ok())
        .collect();

    let app = Router::new()
        .route("/mcp", post(post_mcp))
        .route("/mcp", delete(delete_mcp))
        .layer(
            ServiceBuilder::new()
                .layer(DefaultBodyLimit::max(MAX_BODY_SIZE))
                .layer(ConcurrencyLimitLayer::new(CONCURRENCY_LIMIT))
                .layer(
                    CorsLayer::new()
                        .allow_origin(cors_origins)
                        .allow_methods([
                            axum::http::Method::POST,
                            axum::http::Method::DELETE,
                            axum::http::Method::OPTIONS,
                        ])
                        .allow_headers([
                            header::CONTENT_TYPE,
                            header::AUTHORIZATION,
                            axum::http::HeaderName::from_static("mcp-protocol-version"),
                            axum::http::HeaderName::from_static("mcp-session-id"),
                        ])
                        .expose_headers([
                            axum::http::HeaderName::from_static("mcp-protocol-version"),
                            axum::http::HeaderName::from_static("mcp-session-id"),
                        ]),
                ),
        )
        .with_state(state);

    let bind_addr: std::net::IpAddr = std::env::var("VESTIGE_HTTP_BIND")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST));

    let addr = std::net::SocketAddr::from((bind_addr, port));
    let listener = tokio::net::TcpListener::bind(addr).await?;
    info!("HTTP MCP transport listening on http://{addr}/mcp");

    tokio::spawn(async move {
        if let Err(e) = axum::serve(listener, app).await {
            warn!("HTTP transport error: {e}");
        }
    });

    Ok(())
}

pub(crate) fn validate_auth(
    headers: &HeaderMap,
    expected: &str,
) -> Result<(), (StatusCode, &'static str)> {
    let header = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .ok_or((StatusCode::UNAUTHORIZED, "Missing Authorization header"))?;

    let token = header
        .split_once(' ')
        .filter(|(scheme, _)| scheme.eq_ignore_ascii_case("Bearer"))
        .map(|(_, token)| token.trim_start())
        .ok_or((
            StatusCode::UNAUTHORIZED,
            "Invalid Authorization scheme (expected Bearer)",
        ))?;

    let (token_bytes, expected_bytes) = (token.as_bytes(), expected.as_bytes());
    if token_bytes.len() != expected_bytes.len()
        || token_bytes.ct_eq(expected_bytes).unwrap_u8() != 1
    {
        return Err((StatusCode::FORBIDDEN, "Invalid auth token"));
    }
    Ok(())
}

fn allowed_origins(port: u16) -> Vec<String> {
    if let Ok(configured) = std::env::var("VESTIGE_HTTP_ALLOWED_ORIGINS") {
        let origins: Vec<String> = configured
            .split(',')
            .map(str::trim)
            .filter(|origin| !origin.is_empty())
            .map(ToOwned::to_owned)
            .collect();
        if !origins.is_empty() {
            return origins;
        }
    }
    vec![
        format!("http://127.0.0.1:{port}"),
        format!("http://localhost:{port}"),
    ]
}

fn validate_origin(
    headers: &HeaderMap,
    allowed_origins: &[String],
) -> Result<(), (StatusCode, &'static str)> {
    let Some(origin) = headers.get(header::ORIGIN).and_then(|v| v.to_str().ok()) else {
        return Ok(());
    };
    if allowed_origins.iter().any(|allowed| allowed == origin) {
        Ok(())
    } else {
        Err((StatusCode::FORBIDDEN, "Origin not allowed"))
    }
}

fn validate_accept(headers: &HeaderMap) -> Result<(), (StatusCode, &'static str)> {
    let Some(accept) = headers.get(header::ACCEPT).and_then(|v| v.to_str().ok()) else {
        return Err((
            StatusCode::NOT_ACCEPTABLE,
            "Accept must include application/json and text/event-stream",
        ));
    };
    let (mut accepts_json, mut accepts_sse) = (false, false);
    for mime in accept
        .split(',')
        .map(|part| part.trim().split(';').next().unwrap_or("").trim())
    {
        accepts_json |= matches!(mime, "application/json" | "application/*" | "*/*");
        accepts_sse |= matches!(mime, "text/event-stream" | "text/*" | "*/*");
    }
    if accepts_json && accepts_sse {
        Ok(())
    } else {
        Err((
            StatusCode::NOT_ACCEPTABLE,
            "Accept must include application/json and text/event-stream",
        ))
    }
}

fn validate_protocol_version(
    headers: &HeaderMap,
    expected: &str,
) -> Result<(), (StatusCode, &'static str)> {
    let Some(version) = headers
        .get("mcp-protocol-version")
        .and_then(|v| v.to_str().ok())
    else {
        return if matches!(expected, "2025-03-26" | "2024-11-05") {
            Ok(())
        } else {
            Err((
                StatusCode::BAD_REQUEST,
                "MCP-Protocol-Version header required",
            ))
        };
    };
    if version == expected {
        Ok(())
    } else {
        Err((StatusCode::BAD_REQUEST, "MCP-Protocol-Version mismatch"))
    }
}

fn response_protocol_version(response: &JsonRpcResponse) -> Option<String> {
    if response.error.is_some() {
        return None;
    }
    response
        .result
        .as_ref()?
        .get("protocolVersion")?
        .as_str()
        .map(ToOwned::to_owned)
}

fn session_id_from_headers(headers: &HeaderMap) -> Option<String> {
    headers
        .get("mcp-session-id")
        .and_then(|v| v.to_str().ok())
        .filter(|s| uuid::Uuid::parse_str(s).is_ok())
        .map(ToString::to_string)
}

fn session_headers(session_id: &str, protocol_version: &str) -> HeaderMap {
    let mut headers = HeaderMap::new();
    headers.insert(
        "mcp-session-id",
        session_id
            .parse()
            .unwrap_or_else(|_| HeaderValue::from_static("invalid")),
    );
    if let Ok(value) = HeaderValue::from_str(protocol_version) {
        headers.insert("mcp-protocol-version", value);
    }
    headers
}

async fn post_mcp(
    State(state): State<HttpTransportState>,
    headers: HeaderMap,
    Json(request): Json<JsonRpcRequest>,
) -> impl IntoResponse {
    for check in [
        validate_origin(&headers, &state.allowed_origins),
        validate_accept(&headers),
        validate_auth(&headers, &state.auth_token),
    ] {
        if let Err((status, msg)) = check {
            return (status, HeaderMap::new(), msg.to_string()).into_response();
        }
    }

    let is_stateless = request.method == "server/discover"
        || (session_id_from_headers(&headers).is_none()
            && request
                .params
                .as_ref()
                .and_then(|p| p.pointer("/_meta/io.modelcontextprotocol~1protocolVersion"))
                .is_some());
    if is_stateless {
        let server = McpServer::new_with_events(
            Arc::clone(&state.storage),
            Arc::clone(&state.cognitive),
            state.event_tx,
        );
        return match server.handle_request(request).await {
            Some(resp) => (StatusCode::OK, HeaderMap::new(), Json(resp)).into_response(),
            None => (StatusCode::ACCEPTED, HeaderMap::new()).into_response(),
        };
    }

    if request.method == "initialize" {
        let server = McpServer::new_with_events(
            Arc::clone(&state.storage),
            Arc::clone(&state.cognitive),
            state.event_tx.clone(),
        );
        let session_id = uuid::Uuid::new_v4().to_string();
        let session = Arc::new(Mutex::new(Session {
            server,
            last_active: Instant::now(),
            protocol_version: MCP_VERSION.to_string(),
        }));

        {
            let mut sessions = state.sessions.write().await;
            if sessions.len() >= MAX_SESSIONS {
                return (StatusCode::SERVICE_UNAVAILABLE, "Too many active sessions")
                    .into_response();
            }
            sessions.insert(session_id.clone(), Arc::clone(&session));
        }

        let response = session.lock().await.server.handle_request(request).await;
        if let Some(resp) = response {
            let Some(protocol_version) = response_protocol_version(&resp) else {
                state.sessions.write().await.remove(&session_id);
                return (StatusCode::OK, HeaderMap::new(), Json(resp)).into_response();
            };
            session
                .lock()
                .await
                .protocol_version
                .clone_from(&protocol_version);
            let resp_headers = session_headers(&session_id, &protocol_version);
            (StatusCode::OK, resp_headers, Json(resp)).into_response()
        } else {
            state.sessions.write().await.remove(&session_id);
            (StatusCode::ACCEPTED, HeaderMap::new()).into_response()
        }
    } else {
        let Some(session_id) = session_id_from_headers(&headers) else {
            return (
                StatusCode::BAD_REQUEST,
                "Missing or invalid Mcp-Session-Id header",
            )
                .into_response();
        };
        let Some(session) = state.sessions.read().await.get(&session_id).cloned() else {
            return (StatusCode::NOT_FOUND, "Session not found or expired").into_response();
        };

        let (session_protocol_version, response) = {
            let mut sess = session.lock().await;
            if let Err((status, msg)) = validate_protocol_version(&headers, &sess.protocol_version)
            {
                return (status, msg).into_response();
            }
            let ver = sess.protocol_version.clone();
            sess.last_active = Instant::now();
            (ver, sess.server.handle_request(request).await)
        };

        let resp_headers = session_headers(&session_id, &session_protocol_version);
        match response {
            Some(resp) => (StatusCode::OK, resp_headers, Json(resp)).into_response(),
            None => (StatusCode::ACCEPTED, resp_headers).into_response(),
        }
    }
}

async fn delete_mcp(
    State(state): State<HttpTransportState>,
    headers: HeaderMap,
) -> impl IntoResponse {
    if let Err((status, msg)) = validate_origin(&headers, &state.allowed_origins) {
        return (status, msg).into_response();
    }
    if let Err((status, msg)) = validate_auth(&headers, &state.auth_token) {
        return (status, msg).into_response();
    }

    let Some(session_id) = session_id_from_headers(&headers) else {
        return (
            StatusCode::BAD_REQUEST,
            "Missing or invalid Mcp-Session-Id header",
        )
            .into_response();
    };
    let Some(session) = state.sessions.read().await.get(&session_id).cloned() else {
        return (StatusCode::NOT_FOUND, "Session not found").into_response();
    };

    let protocol_version = session.lock().await.protocol_version.clone();
    if let Err((status, msg)) = validate_protocol_version(&headers, &protocol_version) {
        return (status, msg).into_response();
    }

    if state.sessions.write().await.remove(&session_id).is_some() {
        info!(
            "Session {} deleted via DELETE /mcp",
            session_id.get(..8).unwrap_or(&session_id)
        );
        (StatusCode::OK, "Session deleted").into_response()
    } else {
        (StatusCode::NOT_FOUND, "Session not found").into_response()
    }
}
