//! Dashboard shared state

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex, OnceLock};
use std::time::Instant;
use tokio::sync::{Mutex, broadcast, watch};
use vestige_core::Storage;
use vestige_telemetry::{
    BlockReason, GateVerdict, OperatorPostToolUsePayload, OperatorPreToolUsePayload,
    RsbHydrationPayload, RuntimeKind, StrataCommitPayload, TelemetryFrame, copy_truncated_utf8,
    decode_hex_32, fnv1a_64,
};

use super::events::VestigeEvent;
use crate::cognitive::CognitiveEngine;
use crate::server::McpServer;

/// Broadcast channel capacity — how many events can buffer before old ones drop.
pub const EVENT_CHANNEL_CAPACITY: usize = 4096;

/// Bounded in-memory replay ring buffer capacity for binary telemetry frames.
pub const TELEMETRY_REPLAY_CAPACITY: usize = 1024;

/// Construct an all-zero `OperatorPreToolUsePayload` (`#[repr(C)]`, 232 bytes).
#[inline]
#[must_use]
pub const fn zeroed_pre_tool_use_payload() -> OperatorPreToolUsePayload {
    OperatorPreToolUsePayload {
        runtime_id: 0,
        verdict: 0,
        block_reason: 0,
        tool_label_len: 0,
        latency_us: 0,
        tool_name_hash: 0,
        target_resource_id: 0,
        tool_label: [0; 32],
        session_hash: 0,
        rule_id: [0; 24],
        owasp_asi: [0; 8],
        receipt_digest: [0; 32],
        target_preview_len: 0,
        rule_id_len: 0,
        owasp_asi_len: 0,
        _pad0: [0; 5],
        target_preview: [[0; 32]; 3],
    }
}

/// Construct an all-zero `OperatorPostToolUsePayload` (`#[repr(C)]`, 232 bytes).
#[inline]
#[must_use]
pub const fn zeroed_post_tool_use_payload() -> OperatorPostToolUsePayload {
    OperatorPostToolUsePayload {
        runtime_id: 0,
        touched_count: 0,
        slice_len: 0,
        exit_code: 0,
        tool_name_hash: 0,
        target_resource_id: 0,
        touched_node_ids: [0; 4],
        stdout_diff_slice: [0; 128],
        session_hash: 0,
        tool_label: [0; 32],
        tool_label_len: 0,
        _pad0: [0; 7],
    }
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "clamped Q16.16 storage_strength fits in i32"
)]
fn node_stability_q16(storage: &Storage, id: &str) -> i32 {
    let Some(node) = storage.get_node(id).ok().flatten() else {
        return 0;
    };
    if !node.storage_strength.is_finite() {
        return 0;
    }
    let scaled = (node.storage_strength * 65_536.0)
        .round()
        .clamp(f64::from(i32::MIN), f64::from(i32::MAX));
    scaled as i32
}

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
    /// True when an async `event_tx` subscriber task converts every emitted
    /// `VestigeEvent` (both REST and `McpServer::emit`) into binary telemetry.
    bridge_spawned: bool,
    /// Ensures at most one `.telemetry.udp` socket listener is bound for this
    /// telemetry ring even when `DashboardOnDemand` starts HTTP later.
    udp_listener_spawned: Arc<AtomicBool>,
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
        let runtime_handle = tokio::runtime::Handle::try_current().ok();
        let state = Self {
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
            bridge_spawned: runtime_handle.is_some(),
            udp_listener_spawned: Arc::new(AtomicBool::new(false)),
        };
        if let Some(handle) = runtime_handle {
            spawn_event_telemetry_bridge(&handle, &state);
        }
        state
    }

    /// Fork a serving-specific `AppState` sharing the persistent telemetry ring,
    /// event bus, and store, with an independent `stopped` shutdown signal for
    /// one HTTP listener lifecycle.
    pub(crate) fn fork_serving_generation(&self) -> Self {
        Self {
            storage: Arc::clone(&self.storage),
            cognitive: self.cognitive.clone(),
            event_tx: self.event_tx.clone(),
            telemetry_tx: self.telemetry_tx.clone(),
            telemetry_replay: Arc::clone(&self.telemetry_replay),
            telemetry_seq: Arc::clone(&self.telemetry_seq),
            start_time: self.start_time,
            stopped: Arc::new(watch::channel(false).0),
            mcp: Arc::clone(&self.mcp),
            bridge_spawned: self.bridge_spawned,
            udp_listener_spawned: Arc::clone(&self.udp_listener_spawned),
        }
    }

    /// Claim exclusive ownership of the `.telemetry.udp` receiver for this state.
    pub(crate) fn claim_udp_listener(&self) -> bool {
        self.udp_listener_spawned
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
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
            .map_or_default(|ring| ring.iter().copied().collect())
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

    /// Emit an event to all connected clients. When the background `event_tx`
    /// telemetry bridge is active, sending to `event_tx` converts the event into
    /// binary telemetry once; outside a Tokio runtime we bridge inline cleanly.
    pub fn emit(&self, event: VestigeEvent) {
        if !self.bridge_spawned {
            self.ingest_vestige_event_for_telemetry(&event);
        }
        let _ = self.event_tx.send(event);
    }

    /// Convert a live `VestigeEvent` into a binary `TelemetryFrame` and append it
    /// to the telemetry ring + broadcaster without re-emitting onto `event_tx`.
    pub fn ingest_vestige_event_for_telemetry(&self, event: &VestigeEvent) {
        if let Some(frame) = self.bridge_event_to_telemetry(event) {
            self.emit_telemetry(frame);
        }
    }

    pub(crate) fn bridge_event_to_telemetry(&self, event: &VestigeEvent) -> Option<TelemetryFrame> {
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
                let mut winning_node_ids = [0u64; 4];
                let mut fsrs_stability_deltas = [0i32; 4];
                let mut max_stability = 0i32;
                for (i, id) in path_ids.iter().take(4).enumerate() {
                    if let Some(slot) = winning_node_ids.get_mut(i) {
                        *slot = fnv1a_64(id.as_bytes());
                    }
                    let stab = node_stability_q16(self.storage.as_ref(), id);
                    if let Some(slot) = fsrs_stability_deltas.get_mut(i) {
                        *slot = stab;
                    }
                    if stab > max_stability {
                        max_stability = stab;
                    }
                }
                let p = RsbHydrationPayload {
                    query_anchor: [0; 4],
                    candidate_count: u32::try_from(candidate_ids.len()).unwrap_or(u32::MAX),
                    winning_count: u32::try_from(path_ids.len().min(4)).unwrap_or(4),
                    winning_node_ids,
                    fsrs_stability_deltas,
                    retroactive_salience_boost: if *promoted {
                        max_stability
                    } else {
                        max_stability / 2
                    },
                    _pad: 0,
                    query_hash: fnv1a_64(failure_id.as_bytes()),
                };
                Some(TelemetryFrame::from_rsb_hydration(seq, ts, &p))
            }
            VestigeEvent::SearchPerformed {
                query,
                result_count,
                result_ids,
                ..
            } => {
                let qh = fnv1a_64(query.as_bytes());
                let winning_len = result_ids.len().min(4);
                let mut winning_node_ids = [0u64; 4];
                let mut fsrs_stability_deltas = [0i32; 4];
                let mut stability_sum: i64 = 0;
                for (i, id) in result_ids.iter().take(4).enumerate() {
                    if let Some(slot) = winning_node_ids.get_mut(i) {
                        *slot = fnv1a_64(id.as_bytes());
                    }
                    let stab = node_stability_q16(self.storage.as_ref(), id);
                    if let Some(slot) = fsrs_stability_deltas.get_mut(i) {
                        *slot = stab;
                    }
                    stability_sum = stability_sum.saturating_add(i64::from(stab));
                }
                let mean_stability = if winning_len > 0 {
                    let denom = i64::try_from(winning_len).unwrap_or(1);
                    i32::try_from(stability_sum / denom).unwrap_or(0)
                } else {
                    0
                };
                let anchor_x = i32::try_from(qh & 0xFFFF).unwrap_or(0) - 32_768;
                let anchor_y = i32::try_from((qh >> 16) & 0xFFFF).unwrap_or(0) - 32_768;
                let anchor_z = i32::try_from((qh >> 32) & 0xFFFF).unwrap_or(0) - 32_768;
                let p = RsbHydrationPayload {
                    query_anchor: [anchor_x, anchor_y, anchor_z, 0],
                    candidate_count: u32::try_from(*result_count).unwrap_or(u32::MAX),
                    winning_count: u32::try_from(winning_len).unwrap_or(4),
                    winning_node_ids,
                    fsrs_stability_deltas,
                    retroactive_salience_boost: mean_stability,
                    _pad: 0,
                    query_hash: qh,
                };
                Some(TelemetryFrame::from_rsb_hydration(seq, ts, &p))
            }
            VestigeEvent::HookVerdictRecorded {
                hook,
                verdict,
                reason,
                receipt_id,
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
                let mut p = zeroed_pre_tool_use_payload();
                p.runtime_id = RuntimeKind::from_label(hook) as u8;
                p.verdict = v;
                p.block_reason = br;
                let len = copy_truncated_utf8(hook.as_bytes(), &mut p.tool_label);
                p.tool_label_len = u8::try_from(len).unwrap_or(32);
                p.latency_us = 0;
                p.tool_name_hash = fnv1a_64(hook.as_bytes());
                p.target_resource_id = fnv1a_64(reason.as_bytes());
                p.set_rule_id(hook);
                p.set_target_preview(reason.as_bytes());
                if let Some(rid) = receipt_id.as_deref() {
                    p.receipt_digest = decode_hex_32(rid);
                }
                Some(TelemetryFrame::from_pre_tool_use(seq, ts, &p))
            }
            VestigeEvent::MemoryCreated { id, .. } | VestigeEvent::MemoryUpdated { id, .. } => {
                let real_strata = crate::strata_memory::read_store(self.storage.as_ref(), |store| {
                    (store.log().head(), store.mesh_digest())
                });
                let p = if let Some((head, mesh_digest)) = real_strata {
                    StrataCommitPayload {
                        merkle_tip: head.last_frame_hash,
                        receipt_id: mesh_digest,
                        parent_edge_ids: [fnv1a_64(id.as_bytes()), head.last_acked_seq, 0, 0],
                        parent_count: 1,
                        crypto_suite: 1,
                    }
                } else {
                    StrataCommitPayload {
                        merkle_tip: [0u8; 32],
                        receipt_id: [0u8; 32],
                        parent_edge_ids: [fnv1a_64(id.as_bytes()), 0, 0, 0],
                        parent_count: 0,
                        crypto_suite: 0,
                    }
                };
                Some(TelemetryFrame::from_strata_commit(seq, ts, &p))
            }
            _ => None,
        }
    }
}

/// Subscribe synchronously to `state.event_tx` and forward every live `VestigeEvent`
/// (from both REST handlers and `McpServer::emit`) into the binary telemetry ring once.
fn spawn_event_telemetry_bridge(handle: &tokio::runtime::Handle, state: &AppState) {
    let mut rx = state.event_tx.subscribe();
    let bridge_state = state.clone();
    handle.spawn(async move {
        let stopped = bridge_state.stopped();
        tokio::pin!(stopped);
        loop {
            tokio::select! {
                () = &mut stopped => break,
                res = rx.recv() => {
                    match res {
                        Ok(event) => {
                            bridge_state.ingest_vestige_event_for_telemetry(&event);
                        }
                        Err(broadcast::error::RecvError::Lagged(_)) => {}
                        Err(broadcast::error::RecvError::Closed) => break,
                    }
                }
            }
        }
    });
}

/// Fire-and-forget 256-byte binary telemetry UDP emitter for `vestige-mcp` subsystems
/// (Operator gate, Reflex, RSB, StrataCommit, SubagentPassport). Never blocks or awaits.
pub fn emit_udp_telemetry_nonblocking(data_dir: &std::path::Path, frame: &TelemetryFrame) {
    let addr_str = std::env::var("VESTIGE_TELEMETRY_ADDR")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .or_else(|| std::fs::read_to_string(data_dir.join(".telemetry.udp")).ok())
        .or_else(|| {
            std::env::var("VESTIGE_DATA_DIR")
                .ok()
                .filter(|v| !v.trim().is_empty())
                .and_then(|d| {
                    std::fs::read_to_string(std::path::Path::new(&d).join(".telemetry.udp")).ok()
                })
        })
        .or_else(|| {
            vestige_core::data_dir::default_data_dir()
                .and_then(|d| std::fs::read_to_string(d.join(".telemetry.udp")).ok())
        })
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
