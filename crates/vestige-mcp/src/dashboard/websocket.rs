//! WebSocket handler for real-time event streaming.

use axum::extract::State;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::http::{HeaderMap, StatusCode};
use axum::response::IntoResponse;
use chrono::Utc;
use futures_util::{SinkExt, StreamExt};
use tokio::sync::broadcast;
use tracing::{debug, warn};

use super::events::VestigeEvent;
use super::state::AppState;

pub async fn ws_handler(
    headers: HeaderMap,
    ws: WebSocketUpgrade,
    State(state): State<AppState>,
) -> impl IntoResponse {
    if let Some(origin) = headers.get("origin").and_then(|v| v.to_str().ok()) {
        let allowed =
            origin.starts_with("http://127.0.0.1:") || origin.starts_with("http://localhost:");
        #[cfg(debug_assertions)]
        let allowed =
            allowed || origin == "http://localhost:5173" || origin == "http://127.0.0.1:5173";
        if !allowed {
            warn!("Rejected WebSocket connection from origin: {origin}");
            return StatusCode::FORBIDDEN.into_response();
        }
    } else {
        debug!("WebSocket connection without Origin header (non-browser client)");
    }
    ws.max_frame_size(64 * 1024)
        .max_message_size(256 * 1024)
        .on_upgrade(move |socket| handle_socket(socket, state))
        .into_response()
}

async fn handle_socket(socket: WebSocket, state: AppState) {
    let (mut sender, mut receiver) = socket.split();
    let mut event_rx: broadcast::Receiver<VestigeEvent> = state.subscribe();
    debug!("WebSocket client connected");

    let welcome = serde_json::json!({
        "type": "Connected",
        "data": { "version": env!("CARGO_PKG_VERSION"), "timestamp": Utc::now().to_rfc3339() }
    });
    if sender
        .send(Message::Text(welcome.to_string().into()))
        .await
        .is_err()
    {
        return;
    }

    let heartbeat_state = state.clone();
    let (heartbeat_tx, mut heartbeat_rx) = tokio::sync::mpsc::channel::<String>(16);
    let heartbeat_handle = tokio::spawn(async move {
        let mut interval = tokio::time::interval(std::time::Duration::from_secs(5));
        loop {
            interval.tick().await;
            let (memory_count, avg_retention) =
                heartbeat_state.storage.get_stats().map_or((0, 0.0), |s| {
                    (
                        usize::try_from(s.total_nodes).unwrap_or(0),
                        s.average_retention,
                    )
                });
            let event = VestigeEvent::Heartbeat {
                uptime_secs: heartbeat_state.start_time.elapsed().as_secs(),
                memory_count,
                avg_retention,
                suppressed_count: heartbeat_state.storage.count_suppressed().unwrap_or(0),
                timestamp: Utc::now(),
            };
            if heartbeat_tx.send(event.to_json()).await.is_err() {
                break;
            }
        }
    });

    let stopped = state.stopped();
    tokio::pin!(stopped);
    loop {
        tokio::select! {
            () = &mut stopped => {
                let _ = sender.send(Message::Close(None)).await;
                break;
            }
            received = event_rx.recv() => match received {
                Ok(event) => {
                    if sender.send(Message::Text(event.to_json().into())).await.is_err() {
                        break;
                    }
                }
                Err(broadcast::error::RecvError::Lagged(missed)) => {
                    warn!(missed, "WebSocket subscriber lagged; events dropped");
                    let gap = serde_json::json!({
                        "type": "EventsDropped",
                        "data": { "missed": missed, "timestamp": Utc::now().to_rfc3339() }
                    });
                    if sender.send(Message::Text(gap.to_string().into())).await.is_err() {
                        break;
                    }
                }
                Err(broadcast::error::RecvError::Closed) => break,
            },
            Some(hb) = heartbeat_rx.recv() => {
                if sender.send(Message::Text(hb.into())).await.is_err() {
                    break;
                }
            }
            msg = receiver.next() => match msg {
                Some(Ok(Message::Close(_))) | None => break,
                #[allow(
                    clippy::collapsible_match,
                    clippy::collapsible_if,
                    reason = "match guards cannot move bound Bytes data into async send"
                )]
                Some(Ok(Message::Ping(data))) => {
                    if sender.send(Message::Pong(data)).await.is_err() {
                        break;
                    }
                }
                Some(Ok(Message::Text(text))) => debug!("WebSocket received: {text}"),
                Some(Err(e)) => {
                    warn!("WebSocket error: {e}");
                    break;
                }
                _ => {}
            },
        }
    }

    heartbeat_handle.abort();
    debug!("WebSocket client disconnected");
}
