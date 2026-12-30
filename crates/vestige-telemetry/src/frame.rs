//! Fixed 256-byte `TelemetryFrame` constructors, typed accessors, and JSON fallback.

use bytemuck::{Pod, Zeroable};

#[cfg(feature = "json")]
use crate::codec::encode_hex_32;
use crate::enums::EventKind;
#[cfg(feature = "json")]
use crate::enums::RuntimeKind;
use crate::payloads::{
    EventsDroppedPayload, OperatorPostToolUsePayload, OperatorPreToolUsePayload,
    PassportLifecyclePayload, RsbHydrationPayload, StrataCommitPayload, TelemetryHeader,
};
use crate::{TELEMETRY_FRAME_BYTES, TELEMETRY_MAGIC, TELEMETRY_VERSION};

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
        if frame.is_valid() { Some(frame) } else { None }
    }

    #[inline]
    #[must_use]
    pub fn read_unaligned(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != TELEMETRY_FRAME_BYTES {
            return None;
        }
        let Ok(frame) = bytemuck::try_pod_read_unaligned::<Self>(bytes) else {
            return None;
        };
        if frame.is_valid() { Some(frame) } else { None }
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
            EventKind::RsbHydration => self.as_rsb_hydration().map(|p| {
                serde_json::json!({
                    "kind": "RsbHydration",
                    "seq": self.header.seq,
                    "timestamp_us": self.header.timestamp_us,
                    "payload": p
                })
            }),
            EventKind::OperatorPreToolUse => self.as_pre_tool_use().map(|p| {
                let (flat, tplen) = p.target_preview_flat();
                let rlen = usize::from(p.rule_id_len).min(24);
                let alen = usize::from(p.owasp_asi_len).min(8);
                serde_json::json!({
                    "kind": "OperatorPreToolUse",
                    "seq": self.header.seq,
                    "timestamp_us": self.header.timestamp_us,
                    "verdict": p.verdict,
                    "latency_us": p.latency_us,
                    "block_reason": p.block_reason,
                    "runtime_id": p.runtime_id,
                    "runtime_name": RuntimeKind::from_u8(p.runtime_id).display_name(),
                    "session_hash": p.session_hash,
                    "tool_label": String::from_utf8_lossy(&p.tool_label[..usize::from(p.tool_label_len).min(32)]),
                    "rule_id": String::from_utf8_lossy(&p.rule_id[..rlen]),
                    "owasp_asi": String::from_utf8_lossy(&p.owasp_asi[..alen]),
                    "target_preview": String::from_utf8_lossy(&flat[..tplen]),
                })
            }),
            EventKind::OperatorPostToolUse => self.as_post_tool_use().map(|p| {
                serde_json::json!({
                    "kind": "OperatorPostToolUse",
                    "seq": self.header.seq,
                    "timestamp_us": self.header.timestamp_us,
                    "exit_code": p.exit_code,
                    "runtime_id": p.runtime_id,
                    "session_hash": p.session_hash,
                    "touched_count": p.touched_count,
                    "tool_label": String::from_utf8_lossy(&p.tool_label[..usize::from(p.tool_label_len).min(32)]),
                })
            }),
            EventKind::StrataCommit => self.as_strata_commit().map(|p| {
                serde_json::json!({
                    "kind": "StrataCommit",
                    "seq": self.header.seq,
                    "timestamp_us": self.header.timestamp_us,
                    "parent_count": p.parent_count,
                    "crypto_suite": p.crypto_suite
                })
            }),
            EventKind::PassportLifecycle => self.as_passport_lifecycle().map(|p| {
                serde_json::json!({
                    "kind": "PassportLifecycle",
                    "seq": self.header.seq,
                    "timestamp_us": self.header.timestamp_us,
                    "lifecycle_kind": p.lifecycle_kind,
                    "status_code": p.status_code,
                    "branch_id": p.branch_id,
                    "parent_branch_id": p.parent_branch_id,
                    "itc_hex": encode_hex_32(&p.itc_pair_bytes),
                })
            }),
            EventKind::EventsDropped => self.as_events_dropped().map(|p| {
                serde_json::json!({
                    "kind": "EventsDropped",
                    "seq": self.header.seq,
                    "timestamp_us": self.header.timestamp_us,
                    "missed_count": p.missed_count
                })
            }),
            _ => None,
        };
        val.map_or_else(|| "{}".to_string(), |v| v.to_string())
    }
}
