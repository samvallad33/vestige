//! WebSocket handler for real-time event streaming.
//!
//! Clients connect to `/ws` and receive:
//! 1. Immediate replay of buffered binary `TelemetryFrame`s (256-byte `#[repr(C)]` frames)
//! 2. Live binary `TelemetryFrame`s from `vestige-hook`, `Operator`, `RSB`, `Strata`, and `Passport`
//! 3. JSON `VestigeEvent`s and 5-second heartbeats for backwards compatibility
//! 4. Explicit `EventsDropped` markers (both binary and JSON) if backpressure occurs

use axum::extract::State;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::http::{HeaderMap, StatusCode};
use axum::response::IntoResponse;
use chrono::Utc;
use futures_util::{SinkExt, StreamExt};
use tokio::sync::broadcast;
use tracing::{debug, warn};
use vestige_telemetry::{EventsDroppedPayload, TelemetryFrame};

use super::events::VestigeEvent;
use super::state::AppState;

/// WebSocket upgrade handler — GET /ws
/// Validates Origin header to prevent cross-site WebSocket hijacking.
pub async fn ws_handler(
    headers: HeaderMap,
    ws: WebSocketUpgrade,
    State(state): State<AppState>,
) -> impl IntoResponse {
    match headers.get("origin").and_then(|v| v.to_str().ok()) {
        Some(origin) => {
            let allowed =
                origin.starts_with("http://127.0.0.1:") || origin.starts_with("http://localhost:");
            #[cfg(debug_assertions)]
            let allowed =
                allowed || origin == "http://localhost:5173" || origin == "http://127.0.0.1:5173";
            if !allowed {
                warn!("Rejected WebSocket connection from origin: {}", origin);
                return StatusCode::FORBIDDEN.into_response();
            }
        }
        None => {
            debug!("WebSocket connection without Origin header (non-browser client)");
        }
    }
    ws.max_frame_size(64 * 1024)
        .max_message_size(256 * 1024)
        .on_upgrade(move |socket| handle_socket(socket, state))
        .into_response()
}

async fn handle_socket(socket: WebSocket, state: AppState) {
    let (mut sender, mut receiver) = socket.split();
    let mut event_rx: broadcast::Receiver<VestigeEvent> = state.subscribe();
    let mut telemetry_rx: broadcast::Receiver<TelemetryFrame> = state.subscribe_telemetry();

    debug!("WebSocket client connected");

    // 1. Send initial JSON connection event
    let welcome = serde_json::json!({
        "type": "Connected",
        "data": {
            "version": env!("CARGO_PKG_VERSION"),
            "timestamp": Utc::now().to_rfc3339(),
        }
    });
    if sender
        .send(Message::Text(welcome.to_string().into()))
        .await
        .is_err()
    {
        return;
    }

    // 2. Replay bounded in-memory telemetry ring buffer immediately so mid-session
    // dashboard opens have zero silent gaps.
    let replay_frames = state.replay_telemetry();
    let mut last_replayed_seq = 0u64;
    for frame in replay_frames {
        last_replayed_seq = last_replayed_seq.max(frame.header.seq);
        if sender
            .send(Message::Binary(frame.as_bytes().to_vec().into()))
            .await
            .is_err()
        {
            return;
        }
    }

    // Heartbeat interval
    let heartbeat_state = state.clone();
    let (heartbeat_tx, mut heartbeat_rx) = tokio::sync::mpsc::channel::<String>(16);

    let heartbeat_handle = tokio::spawn(async move {
        let mut interval = tokio::time::interval(std::time::Duration::from_secs(5));
        loop {
            interval.tick().await;
            let uptime = heartbeat_state.start_time.elapsed().as_secs();

            let (memory_count, avg_retention) =
                heartbeat_state.storage.get_stats().map_or((0, 0.0), |s| {
                    (
                        usize::try_from(s.total_nodes).unwrap_or(0),
                        s.average_retention,
                    )
                });

            let suppressed_count = heartbeat_state.storage.count_suppressed().unwrap_or(0);

            let event = VestigeEvent::Heartbeat {
                uptime_secs: uptime,
                memory_count,
                avg_retention,
                suppressed_count,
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
            // Binary telemetry stream (RsbHydration, OperatorPreToolUse, OperatorPostToolUse, StrataCommit, PassportLifecycle)
            t_recv = telemetry_rx.recv() => {
                match t_recv {
                    Ok(frame) => {
                        if frame.header.seq <= last_replayed_seq {
                            continue;
                        }
                        if sender
                            .send(Message::Binary(frame.as_bytes().to_vec().into()))
                            .await
                            .is_err()
                        {
                            break;
                        }
                    }
                    Err(broadcast::error::RecvError::Lagged(missed)) => {
                        warn!(missed, "WebSocket binary telemetry subscriber lagged; events dropped");
                        let dropped_frame = TelemetryFrame::from_events_dropped(
                            state.next_telemetry_seq(),
                            AppState::now_us(),
                            &EventsDroppedPayload {
                                missed_count: missed,
                                oldest_lost_seq: last_replayed_seq.saturating_add(1),
                            },
                        );
                        if sender
                            .send(Message::Binary(dropped_frame.as_bytes().to_vec().into()))
                            .await
                            .is_err()
                        {
                            break;
                        }
                        let gap = serde_json::json!({
                            "type": "EventsDropped",
                            "data": {
                                "missed": missed,
                                "timestamp": Utc::now().to_rfc3339(),
                            }
                        });
                        if sender.send(Message::Text(gap.to_string().into())).await.is_err() {
                            break;
                        }
                    }
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
            // Legacy JSON cognitive events
            received = event_rx.recv() => {
                match received {
                    Ok(event) => {
                        let json = event.to_json();
                        if sender.send(Message::Text(json.into())).await.is_err() {
                            break;
                        }
                    }
                    Err(broadcast::error::RecvError::Lagged(missed)) => {
                        warn!(missed, "WebSocket subscriber lagged; events dropped");
                        let gap = serde_json::json!({
                            "type": "EventsDropped",
                            "data": {
                                "missed": missed,
                                "timestamp": Utc::now().to_rfc3339(),
                            }
                        });
                        if sender.send(Message::Text(gap.to_string().into())).await.is_err() {
                            break;
                        }
                    }
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
            // Heartbeat
            Some(hb) = heartbeat_rx.recv() => {
                if sender.send(Message::Text(hb.into())).await.is_err() {
                    break;
                }
            }
            // Client message
            msg = receiver.next() => {
                match msg {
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
                    Some(Ok(Message::Text(text))) => {
                        debug!("WebSocket received: {}", text);
                    }
                    Some(Err(e)) => {
                        warn!("WebSocket error: {}", e);
                        break;
                    }
                    _ => {}
                }
            }
        }
    }

    heartbeat_handle.abort();
    debug!("WebSocket client disconnected");
}
