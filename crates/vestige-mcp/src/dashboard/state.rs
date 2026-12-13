//! Dashboard shared state

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex, OnceLock};
use std::time::Instant;
use tokio::sync::{Mutex, broadcast, watch};
use vestige_core::Storage;
use vestige_telemetry::{
    BlockReason, GateVerdict, OperatorPreToolUsePayload, RsbHydrationPayload, RuntimeKind,
    StrataCommitPayload,
    TelemetryFrame, copy_truncated_utf8, fnv1a_64, q16_from_ratio,
};

use super::events::VestigeEvent;
use crate::cognitive::CognitiveEngine;
use crate::server::McpServer;

/// Broadcast channel capacity — how many events can buffer before old ones drop.
pub const EVENT_CHANNEL_CAPACITY: usize = 4096;

/// Bounded in-memory replay ring buffer capacity for binary telemetry frames.
pub const TELEMETRY_REPLAY_CAPACITY: usize = 1024;

/// Shared application state for the dashboard
#[derive(Clone)]
pub struct AppState {
    pub storage: Arc<Storage>,
    pub cognitive: Option<Arc<Mutex<CognitiveEngine>>>,
    pub event_tx: broadcast::Sender<VestigeEvent>,
    pub telemetry_tx: broadcast::Sender<TelemetryFrame>,
    telemetry_replay: Arc<StdMutex<VecDeque<TelemetryFrame>>>,
    telemetry_seq: Arc<AtomicU64>,
    pub start_time: Instant,
    /// Flips to `true` once when this dashboard stops serving: the listener
    /// closes and every open WebSocket ends.
    stopped: Arc<watch::Sender<bool>>,
    /// The tool bridge: one MCP server over the same store, cognitive engine
    /// and event channel, built on first use, so a dashboard tool call runs
    /// the exact path an agent's call runs.
    mcp: Arc<OnceLock<Arc<McpServer>>>,
}

impl AppState {
    /// Create a new AppState with event broadcasting.
    pub fn new(storage: Arc<Storage>, cognitive: Option<Arc<Mutex<CognitiveEngine>>>) -> Self {
        let (event_tx, _) = broadcast::channel(EVENT_CHANNEL_CAPACITY);
        Self::with_event_tx(storage, cognitive, event_tx)
    }

    /// Get a new event receiver (for WebSocket connections).
    pub fn subscribe(&self) -> broadcast::Receiver<VestigeEvent> {
        self.event_tx.subscribe()
    }

    /// Get a new binary telemetry receiver (for WebSocket connections).
    pub fn subscribe_telemetry(&self) -> broadcast::Receiver<TelemetryFrame> {
        self.telemetry_tx.subscribe()
    }

    /// Create a new AppState sharing an external event broadcast channel.
    pub fn with_event_tx(
        storage: Arc<Storage>,
        cognitive: Option<Arc<Mutex<CognitiveEngine>>>,
        event_tx: broadcast::Sender<VestigeEvent>,
    ) -> Self {
        let (telemetry_tx, _) = broadcast::channel(EVENT_CHANNEL_CAPACITY);
        Self {
            storage,
            cognitive,
            event_tx,
            telemetry_tx,
            telemetry_replay: Arc::new(StdMutex::new(VecDeque::with_capacity(
                TELEMETRY_REPLAY_CAPACITY,
            ))),
            telemetry_seq: Arc::new(AtomicU64::new(1)),
            start_time: Instant::now(),
            stopped: Arc::new(watch::channel(false).0),
            mcp: Arc::new(OnceLock::new()),
        }
    }

    /// Allocate the next monotonic telemetry sequence number.
    #[inline]
    pub fn next_telemetry_seq(&self) -> u64 {
        self.telemetry_seq.fetch_add(1, Ordering::Relaxed)
    }

    /// Current Unix timestamp in microseconds.
    #[inline]
    pub fn now_us() -> u64 {
        let micros = chrono::Utc::now().timestamp_micros();
        u64::try_from(micros).unwrap_or(0)
    }

    /// Emit a binary telemetry frame into the replay ring buffer and `/ws` broadcaster.
    /// Non-blocking: never awaits or blocks callers even if no client is connected.
    pub fn emit_telemetry(&self, mut frame: TelemetryFrame) {
        if frame.header.seq == 0 {
            frame.header.seq = self.next_telemetry_seq();
        }
        if frame.header.timestamp_us == 0 {
            frame.header.timestamp_us = Self::now_us();
        }
        if let Ok(mut ring) = self.telemetry_replay.lock() {
            if ring.len() >= TELEMETRY_REPLAY_CAPACITY {
                ring.pop_front();
            }
            ring.push_back(frame);
        }
        let _ = self.telemetry_tx.send(frame);
    }

    /// Snapshot recent binary telemetry frames for immediate mid-session replay on `/ws` connect.
    pub fn replay_telemetry(&self) -> Vec<TelemetryFrame> {
        self.telemetry_replay
            .lock()
            .map(|ring| ring.iter().copied().collect())
            .unwrap_or_default()
    }

    /// The dashboard's MCP server (see the `mcp` field).
    pub fn mcp_server(&self) -> Arc<McpServer> {
        self.mcp
            .get_or_init(|| {
                let cognitive = self.cognitive.clone().unwrap_or_else(|| {
                    let mut engine = CognitiveEngine::new();
                    engine.hydrate(&self.storage);
                    Arc::new(Mutex::new(engine))
                });
                Arc::new(McpServer::new_with_events(
                    Arc::clone(&self.storage),
                    cognitive,
                    self.event_tx.clone(),
                ))
            })
            .clone()
    }

    /// Stop serving: the listener closes and open WebSockets end.
    pub fn stop(&self) {
        self.stopped.send_replace(true);
    }

    /// Resolves once [`AppState::stop`] has been called (at once if it was).
    pub async fn stopped(&self) {
        let mut stopped = self.stopped.subscribe();
        // `wait_for` only errs when the sender is gone, and `self` holds it.
        let _ = stopped.wait_for(|stopped| *stopped).await;
    }

    /// Emit an event to all connected clients, bridging key events into the binary telemetry spine.
    pub fn emit(&self, event: VestigeEvent) {
        if let Some(frame) = self.bridge_event_to_telemetry(&event) {
            self.emit_telemetry(frame);
        }
        let _ = self.event_tx.send(event);
    }

    fn bridge_event_to_telemetry(&self, event: &VestigeEvent) -> Option<TelemetryFrame> {
        let seq = self.next_telemetry_seq();
        let ts = Self::now_us();
        match event {
            VestigeEvent::BackfillFired {
                candidate_ids,
                path_ids,
                promoted,
                failure_id,
                ..
            } => {
                let mut p = RsbHydrationPayload {
                    query_anchor: [0; 4],
                    candidate_count: u32::try_from(candidate_ids.len()).unwrap_or(u32::MAX),
                    winning_count: u32::try_from(path_ids.len().min(4)).unwrap_or(4),
                    winning_node_ids: [0; 4],
                    fsrs_stability_deltas: [0; 4],
                    retroactive_salience_boost: if *promoted {
                        q16_from_ratio(3, 2)
                    } else {
                        q16_from_ratio(1, 4)
                    },
                    _pad: 0,
                    query_hash: fnv1a_64(failure_id.as_bytes()),
                };
                for (i, id) in path_ids.iter().take(4).enumerate() {
                    p.winning_node_ids[i] = fnv1a_64(id.as_bytes());
                    p.fsrs_stability_deltas[i] = if *promoted { 65_536 } else { 16_384 };
                }
                Some(TelemetryFrame::from_rsb_hydration(seq, ts, &p))
            }
            VestigeEvent::SearchPerformed {
                query,
                result_count,
                result_ids,
                ..
            } => {
                let qh = fnv1a_64(query.as_bytes());
                let mut p = RsbHydrationPayload {
                    query_anchor: [
                        ((qh & 0xFFFF) as i32) - 32768,
                        (((qh >> 16) & 0xFFFF) as i32) - 32768,
                        (((qh >> 32) & 0xFFFF) as i32) - 32768,
                        0,
                    ],
                    candidate_count: u32::try_from(*result_count).unwrap_or(u32::MAX),
                    winning_count: u32::try_from(result_ids.len().min(4)).unwrap_or(4),
                    winning_node_ids: [0; 4],
                    fsrs_stability_deltas: [32_768; 4],
                    retroactive_salience_boost: q16_from_ratio(1, 2),
                    _pad: 0,
                    query_hash: qh,
                };
                for (i, id) in result_ids.iter().take(4).enumerate() {
                    p.winning_node_ids[i] = fnv1a_64(id.as_bytes());
                }
                Some(TelemetryFrame::from_rsb_hydration(seq, ts, &p))
            }
            VestigeEvent::HookVerdictRecorded {
                hook,
                verdict,
                reason,
                ..
            } => {
                let v = match verdict.to_ascii_lowercase().as_str() {
                    "block" | "deny" => GateVerdict::Block as u8,
                    "warn" => GateVerdict::Warn as u8,
                    _ => GateVerdict::Pass as u8,
                };
                let br = if v == GateVerdict::Block as u8 {
                    let rl = reason.to_ascii_lowercase();
                    if rl.contains("beta") || rl.contains("loop") {
                        BlockReason::LophatBeta1Loop as u8
                    } else if rl.contains("delta") || rl.contains("info") {
                        BlockReason::InfotheoryDeltaKSpike as u8
                    } else {
                        BlockReason::VestigeRules as u8
                    }
                } else {
                    BlockReason::None as u8
                };
                let mut label = [0u8; 32];
                let len = copy_truncated_utf8(hook.as_bytes(), &mut label);
                let p = OperatorPreToolUsePayload {
                    runtime_id: RuntimeKind::ClaudeCode as u8,
                    verdict: v,
                    block_reason: br,
                    tool_label_len: u8::try_from(len).unwrap_or(32),
                    latency_us: 1_000,
                    tool_name_hash: fnv1a_64(hook.as_bytes()),
                    target_resource_id: fnv1a_64(reason.as_bytes()),
                    tool_label: label,
                };
                Some(TelemetryFrame::from_pre_tool_use(seq, ts, &p))
            }
            VestigeEvent::MemoryCreated { id, .. }
            | VestigeEvent::MemoryUpdated { id, .. } => {
                let hash = blake3::hash(id.as_bytes());
                let tip = *hash.as_bytes();
                let mut p = StrataCommitPayload {
                    merkle_tip: tip,
                    receipt_id: tip,
                    parent_edge_ids: [fnv1a_64(id.as_bytes()), 0, 0, 0],
                    parent_count: 1,
                    crypto_suite: 1,
                };
                p.receipt_id[0] ^= 0x5a;
                Some(TelemetryFrame::from_strata_commit(seq, ts, &p))
            }
            _ => None,
        }
    }
}

/// Fire-and-forget 256-byte binary telemetry UDP emitter for `vestige-mcp` subsystems
/// (RSB, StrataCommit, SubagentPassport). Never blocks or awaits.
pub fn emit_udp_telemetry_nonblocking(data_dir: &std::path::Path, frame: &TelemetryFrame) {
    let addr_str = std::env::var("VESTIGE_TELEMETRY_ADDR")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .or_else(|| std::fs::read_to_string(data_dir.join(".telemetry.udp")).ok())
        .or_else(|| {
            std::env::var_os("HOME")
                .or_else(|| std::env::var_os("USERPROFILE"))
                .and_then(|h| {
                    std::fs::read_to_string(
                        std::path::PathBuf::from(h)
                            .join(".vestige")
                            .join("store")
                            .join(".telemetry.udp"),
                    )
                    .ok()
                })
        });
    let Some(raw) = addr_str else {
        return;
    };
    let addr = raw.trim();
    if addr.is_empty() {
        return;
    }
    if let Ok(sock) = std::net::UdpSocket::bind("127.0.0.1:0") {
        let _ = sock.set_nonblocking(true);
        let _ = sock.send_to(frame.as_bytes(), addr);
    }
}
