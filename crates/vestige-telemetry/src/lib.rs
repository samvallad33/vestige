//! Deterministic `#[repr(C)]` (`bytemuck::Pod + Zeroable`) binary telemetry schema
//! shared between `vestige-hook`, `vestige-mcp` (Operator, RSB, Strata, Passport),
//! and `vestige-observatory` (`wasm32` WebGPU + CubeCL host).
//!
//! All continuous metrics use `Q16.16` fixed-point integers (`i32`) — zero floats,
//! zero allocations on the hot path, and fixed 256-byte frames for lock-free
//! ring buffers, UDP emission, WebSocket binary frames, and GPU buffer uploads.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_lossless,
    clippy::indexing_slicing,
    clippy::pub_underscore_fields,
    reason = "fixed-size wire/GPU ring buffers and numeric math kernels; P0 panic/unwrap/unsafe denies remain active"
)]

#![deny(clippy::float_arithmetic)]

use bytemuck::{Pod, Zeroable};

#[cfg(feature = "json")]
use serde::{Deserialize, Serialize};

/// Magic bytes identifying a binary Vestige telemetry frame (`VEST`).
pub const TELEMETRY_MAGIC: [u8; 4] = *b"VEST";

/// Wire schema version.
pub const TELEMETRY_VERSION: u8 = 1;

/// Fixed frame size in bytes (24-byte header + 232-byte payload).
pub const TELEMETRY_FRAME_BYTES: usize = 256;

/// Convert an integer value to `Q16.16` fixed-point.
#[inline]
#[must_use]
pub const fn q16_from_int(v: i32) -> i32 {
    v.saturating_mul(65_536)
}

/// Convert a ratio `num / den` to `Q16.16` fixed-point without floats.
#[inline]
#[must_use]
pub const fn q16_from_ratio(num: i64, den: i64) -> i32 {
    if den == 0 {
        return 0;
    }
    let scaled = (num.saturating_mul(65_536)) / den;
    if scaled > i32::MAX as i64 {
        i32::MAX
    } else if scaled < i32::MIN as i64 {
        i32::MIN
    } else {
        scaled as i32
    }
}

/// Discriminant for `TelemetryFrame` payload variants.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "json", derive(Serialize, Deserialize))]
pub enum EventKind {
    Unknown = 0,
    RsbHydration = 1,
    OperatorPreToolUse = 2,
    OperatorPostToolUse = 3,
    StrataCommit = 4,
    PassportLifecycle = 5,
    EventsDropped = 6,
    Heartbeat = 7,
}

impl EventKind {
    #[inline]
    #[must_use]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::RsbHydration,
            2 => Self::OperatorPreToolUse,
            3 => Self::OperatorPostToolUse,
            4 => Self::StrataCommit,
            5 => Self::PassportLifecycle,
            6 => Self::EventsDropped,
            7 => Self::Heartbeat,
            _ => Self::Unknown,
        }
    }
}

/// Runtime identifier for `OperatorPreToolUse` / `OperatorPostToolUse`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "json", derive(Serialize, Deserialize))]
pub enum RuntimeKind {
    Unknown = 0,
    ClaudeCode = 1,
    Codex = 2,
    Antigravity = 3,
    Cursor = 4,
    Windsurf = 5,
    GeminiCli = 6,
    Cline = 7,
}

impl RuntimeKind {
    #[must_use]
    pub fn from_label(label: &str) -> Self {
        let lower = label.to_ascii_lowercase();
        if lower.contains("claude") {
            Self::ClaudeCode
        } else if lower.contains("codex") {
            Self::Codex
        } else if lower.contains("antigravity") {
            Self::Antigravity
        } else if lower.contains("cursor") {
            Self::Cursor
        } else if lower.contains("windsurf") {
            Self::Windsurf
        } else if lower.contains("gemini") {
            Self::GeminiCli
        } else if lower.contains("cline") {
            Self::Cline
        } else {
            Self::Unknown
        }
    }
}

/// Gate verdict constants (`PASS = 0`, `WARN = 1`, `BLOCK = 2`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "json", derive(Serialize, Deserialize))]
pub enum GateVerdict {
    Pass = 0,
    Warn = 1,
    Block = 2,
}

/// Block reason constants.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "json", derive(Serialize, Deserialize))]
pub enum BlockReason {
    None = 0,
    VestigeRules = 1,
    LophatBeta1Loop = 2,
    InfotheoryDeltaKSpike = 3,
}

/// Subagent Passport lifecycle event kind.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "json", derive(Serialize, Deserialize))]
pub enum PassportEventKind {
    Fork = 0,
    Join = 1,
    Quarantine = 2,
}

/// Deterministic 64-bit FNV-1a hash for tool/node identifiers (no heap allocation).
#[inline]
#[must_use]
pub const fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut i = 0;
    while i < bytes.len() {
        hash ^= bytes[i] as u64;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
        i += 1;
    }
    hash
}

/// 24-byte `#[repr(C)]` frame header.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
#[cfg_attr(feature = "json", derive(Serialize, Deserialize))]
pub struct TelemetryHeader {
    pub magic: [u8; 4],
    pub version: u8,
    pub kind: u8,
    pub flags: u16,
    pub seq: u64,
    pub timestamp_us: u64,
}

/// RSB hydration telemetry payload (88 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
#[cfg_attr(feature = "json", derive(Serialize, Deserialize))]
pub struct RsbHydrationPayload {
    /// 4D query coordinate/anchor in `Q16.16`.
    pub query_anchor: [i32; 4],
    pub candidate_count: u32,
    pub winning_count: u32,
    pub winning_node_ids: [u64; 4],
    /// FSRS-7 stability deltas in `Q16.16`.
    pub fsrs_stability_deltas: [i32; 4],
    /// Retroactive salience boost in `Q16.16`.
    pub retroactive_salience_boost: i32,
    pub _pad: u32,
    pub query_hash: u64,
}

/// Operator `PreToolUse` telemetry payload (56 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
#[cfg_attr(feature = "json", derive(Serialize, Deserialize))]
pub struct OperatorPreToolUsePayload {
    pub runtime_id: u8,
    pub verdict: u8,
    pub block_reason: u8,
    pub tool_label_len: u8,
    pub latency_us: u32,
    pub tool_name_hash: u64,
    pub target_resource_id: u64,
    pub tool_label: [u8; 32],
}

/// Operator `PostToolUse` telemetry payload (184 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct OperatorPostToolUsePayload {
    pub runtime_id: u8,
    pub touched_count: u8,
    pub slice_len: u16,
    pub exit_code: i32,
    pub tool_name_hash: u64,
    pub target_resource_id: u64,
    pub touched_node_ids: [u64; 4],
    pub stdout_diff_slice: [u8; 128],
}

/// Strata Merkle commit telemetry payload (104 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
#[cfg_attr(feature = "json", derive(Serialize, Deserialize))]
pub struct StrataCommitPayload {
    pub merkle_tip: [u8; 32],
    pub receipt_id: [u8; 32],
    pub parent_edge_ids: [u64; 4],
    pub parent_count: u32,
    pub crypto_suite: u32,
}

/// Subagent Passport lifecycle telemetry payload (56 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
#[cfg_attr(feature = "json", derive(Serialize, Deserialize))]
pub struct PassportLifecyclePayload {
    pub lifecycle_kind: u8,
    pub _pad: [u8; 3],
    pub status_code: u32,
    pub branch_id: u64,
    pub parent_branch_id: u64,
    pub itc_pair_bytes: [u8; 32],
}

/// Explicit backpressure marker payload (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
#[cfg_attr(feature = "json", derive(Serialize, Deserialize))]
pub struct EventsDroppedPayload {
    pub missed_count: u64,
    pub oldest_lost_seq: u64,
}

/// Fixed 256-byte `#[repr(C)]` telemetry frame for zero-alloc binary transport.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct TelemetryFrame {
    pub header: TelemetryHeader,
    pub payload: [u8; 232],
}

impl TelemetryFrame {
    #[must_use]
    pub fn new(kind: EventKind, seq: u64, timestamp_us: u64) -> Self {
        Self {
            header: TelemetryHeader {
                magic: TELEMETRY_MAGIC,
                version: TELEMETRY_VERSION,
                kind: kind as u8,
                flags: 0,
                seq,
                timestamp_us,
            },
            payload: [0u8; 232],
        }
    }

    #[inline]
    #[must_use]
    pub fn kind(&self) -> EventKind {
        EventKind::from_u8(self.header.kind)
    }

    #[inline]
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.header.magic == TELEMETRY_MAGIC && self.header.version == TELEMETRY_VERSION
    }

    #[inline]
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        bytemuck::bytes_of(self)
    }

    #[inline]
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<&Self> {
        if bytes.len() != TELEMETRY_FRAME_BYTES {
            return None;
        }
        let frame: &Self = bytemuck::try_from_bytes(bytes).ok()?;
        if frame.is_valid() {
            Some(frame)
        } else {
            None
        }
    }

    pub fn from_rsb_hydration(seq: u64, timestamp_us: u64, p: &RsbHydrationPayload) -> Self {
        let mut frame = Self::new(EventKind::RsbHydration, seq, timestamp_us);
        let src = bytemuck::bytes_of(p);
        frame.payload[..src.len()].copy_from_slice(src);
        frame
    }

    pub fn from_pre_tool_use(seq: u64, timestamp_us: u64, p: &OperatorPreToolUsePayload) -> Self {
        let mut frame = Self::new(EventKind::OperatorPreToolUse, seq, timestamp_us);
        let src = bytemuck::bytes_of(p);
        frame.payload[..src.len()].copy_from_slice(src);
        frame
    }

    pub fn from_post_tool_use(seq: u64, timestamp_us: u64, p: &OperatorPostToolUsePayload) -> Self {
        let mut frame = Self::new(EventKind::OperatorPostToolUse, seq, timestamp_us);
        let src = bytemuck::bytes_of(p);
        frame.payload[..src.len()].copy_from_slice(src);
        frame
    }

    pub fn from_strata_commit(seq: u64, timestamp_us: u64, p: &StrataCommitPayload) -> Self {
        let mut frame = Self::new(EventKind::StrataCommit, seq, timestamp_us);
        let src = bytemuck::bytes_of(p);
        frame.payload[..src.len()].copy_from_slice(src);
        frame
    }

    pub fn from_passport_lifecycle(
        seq: u64,
        timestamp_us: u64,
        p: &PassportLifecyclePayload,
    ) -> Self {
        let mut frame = Self::new(EventKind::PassportLifecycle, seq, timestamp_us);
        let src = bytemuck::bytes_of(p);
        frame.payload[..src.len()].copy_from_slice(src);
        frame
    }

    pub fn from_events_dropped(seq: u64, timestamp_us: u64, p: &EventsDroppedPayload) -> Self {
        let mut frame = Self::new(EventKind::EventsDropped, seq, timestamp_us);
        let src = bytemuck::bytes_of(p);
        frame.payload[..src.len()].copy_from_slice(src);
        frame
    }

    #[must_use]
    pub fn as_rsb_hydration(&self) -> Option<&RsbHydrationPayload> {
        if self.kind() != EventKind::RsbHydration {
            return None;
        }
        bytemuck::try_from_bytes(&self.payload[..size_of::<RsbHydrationPayload>()]).ok()
    }

    #[must_use]
    pub fn as_pre_tool_use(&self) -> Option<&OperatorPreToolUsePayload> {
        if self.kind() != EventKind::OperatorPreToolUse {
            return None;
        }
        bytemuck::try_from_bytes(&self.payload[..size_of::<OperatorPreToolUsePayload>()]).ok()
    }

    #[must_use]
    pub fn as_post_tool_use(&self) -> Option<&OperatorPostToolUsePayload> {
        if self.kind() != EventKind::OperatorPostToolUse {
            return None;
        }
        bytemuck::try_from_bytes(&self.payload[..size_of::<OperatorPostToolUsePayload>()]).ok()
    }

    #[must_use]
    pub fn as_strata_commit(&self) -> Option<&StrataCommitPayload> {
        if self.kind() != EventKind::StrataCommit {
            return None;
        }
        bytemuck::try_from_bytes(&self.payload[..size_of::<StrataCommitPayload>()]).ok()
    }

    #[must_use]
    pub fn as_passport_lifecycle(&self) -> Option<&PassportLifecyclePayload> {
        if self.kind() != EventKind::PassportLifecycle {
            return None;
        }
        bytemuck::try_from_bytes(&self.payload[..size_of::<PassportLifecyclePayload>()]).ok()
    }

    #[must_use]
    pub fn as_events_dropped(&self) -> Option<&EventsDroppedPayload> {
        if self.kind() != EventKind::EventsDropped {
            return None;
        }
        bytemuck::try_from_bytes(&self.payload[..size_of::<EventsDroppedPayload>()]).ok()
    }

    /// JSON fallback representation for debug/CLI inspection.
    #[cfg(feature = "json")]
    #[must_use]
    pub fn to_json_fallback(&self) -> String {
        let kind = self.kind();
        let val = match kind {
            EventKind::RsbHydration => self
                .as_rsb_hydration()
                .map(|p| serde_json::json!({ "kind": "RsbHydration", "seq": self.header.seq, "timestamp_us": self.header.timestamp_us, "payload": p })),
            EventKind::OperatorPreToolUse => self
                .as_pre_tool_use()
                .map(|p| serde_json::json!({ "kind": "OperatorPreToolUse", "seq": self.header.seq, "timestamp_us": self.header.timestamp_us, "verdict": p.verdict, "latency_us": p.latency_us, "block_reason": p.block_reason, "runtime_id": p.runtime_id, "tool_label": String::from_utf8_lossy(&p.tool_label[..usize::from(p.tool_label_len).min(32)]) })),
            EventKind::OperatorPostToolUse => self
                .as_post_tool_use()
                .map(|p| serde_json::json!({ "kind": "OperatorPostToolUse", "seq": self.header.seq, "timestamp_us": self.header.timestamp_us, "exit_code": p.exit_code, "runtime_id": p.runtime_id, "touched_count": p.touched_count })),
            EventKind::StrataCommit => self
                .as_strata_commit()
                .map(|p| serde_json::json!({ "kind": "StrataCommit", "seq": self.header.seq, "timestamp_us": self.header.timestamp_us, "parent_count": p.parent_count, "crypto_suite": p.crypto_suite })),
            EventKind::PassportLifecycle => self
                .as_passport_lifecycle()
                .map(|p| serde_json::json!({ "kind": "PassportLifecycle", "seq": self.header.seq, "timestamp_us": self.header.timestamp_us, "lifecycle_kind": p.lifecycle_kind, "branch_id": p.branch_id })),
            EventKind::EventsDropped => self
                .as_events_dropped()
                .map(|p| serde_json::json!({ "kind": "EventsDropped", "seq": self.header.seq, "timestamp_us": self.header.timestamp_us, "missed_count": p.missed_count })),
            _ => None,
        };
        val.map_or_else(|| "{}".to_string(), |v| v.to_string())
    }
}

/// Helper to pack a UTF-8 slice into a fixed-size byte buffer without panicking.
pub fn copy_truncated_utf8(src: &[u8], dst: &mut [u8]) -> usize {
    let n = src.len().min(dst.len());
    dst[..n].copy_from_slice(&src[..n]);
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_size_and_roundtrip() {
        assert_eq!(size_of::<TelemetryHeader>(), 24);
        assert_eq!(size_of::<TelemetryFrame>(), TELEMETRY_FRAME_BYTES);
        assert!(size_of::<RsbHydrationPayload>() <= 232);
        assert!(size_of::<OperatorPreToolUsePayload>() <= 232);
        assert!(size_of::<OperatorPostToolUsePayload>() <= 232);
        assert!(size_of::<StrataCommitPayload>() <= 232);
        assert!(size_of::<PassportLifecyclePayload>() <= 232);
        assert!(size_of::<EventsDroppedPayload>() <= 232);

        let mut pre = OperatorPreToolUsePayload::zeroed();
        pre.runtime_id = RuntimeKind::ClaudeCode as u8;
        pre.verdict = GateVerdict::Block as u8;
        pre.block_reason = BlockReason::VestigeRules as u8;
        pre.latency_us = 1_240;
        pre.tool_label_len = copy_truncated_utf8(b"Bash", &mut pre.tool_label) as u8;

        let frame = TelemetryFrame::from_pre_tool_use(42, 1_700_000_000_000_000, &pre);
        let bytes = frame.as_bytes();
        let decoded = TelemetryFrame::from_bytes(bytes).expect("valid frame");
        assert_eq!(decoded.header.seq, 42);
        assert_eq!(decoded.kind(), EventKind::OperatorPreToolUse);
        let p = decoded.as_pre_tool_use().expect("pre tool use payload");
        assert_eq!(p.verdict, GateVerdict::Block as u8);
        assert_eq!(p.latency_us, 1_240);
    }
}
