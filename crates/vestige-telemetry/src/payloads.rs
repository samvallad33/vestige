//! Fixed-layout `#[repr(C)]` header and event payload structs for `TelemetryFrame`.

use bytemuck::{Pod, Zeroable};

#[cfg(feature = "json")]
use serde::{Deserialize, Serialize};

use crate::PRE_TARGET_PREVIEW_BYTES;
use crate::codec::copy_truncated_utf8;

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

/// Operator `PreToolUse` telemetry payload (232 bytes, 8-byte aligned).
/// Preserves exact initial 56-byte prefix and packs full correlation metadata
/// (`session_hash`, `rule_id`, `owasp_asi`, `receipt_digest`, `target_preview`)
/// into the remaining 176 payload bytes.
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
    pub session_hash: u64,
    pub rule_id: [u8; 24],
    pub owasp_asi: [u8; 8],
    pub receipt_digest: [u8; 32],
    pub target_preview_len: u8,
    pub rule_id_len: u8,
    pub owasp_asi_len: u8,
    pub _pad0: [u8; 5],
    pub target_preview: [[u8; 32]; 3],
}

impl OperatorPreToolUsePayload {
    /// Pack a UTF-8 command, file path, or MCP target preview into the 96-byte inline buffer.
    pub fn set_target_preview(&mut self, src: &[u8]) {
        let mut flat = [0u8; PRE_TARGET_PREVIEW_BYTES];
        let written = copy_truncated_utf8(src, &mut flat);
        self.target_preview[0].copy_from_slice(&flat[0..32]);
        self.target_preview[1].copy_from_slice(&flat[32..64]);
        self.target_preview[2].copy_from_slice(&flat[64..96]);
        self.target_preview_len = written as u8;
    }

    /// Unpack the inline target preview bytes (`<= 96` valid UTF-8 bytes).
    #[must_use]
    pub fn target_preview_flat(&self) -> ([u8; PRE_TARGET_PREVIEW_BYTES], usize) {
        let mut flat = [0u8; PRE_TARGET_PREVIEW_BYTES];
        flat[0..32].copy_from_slice(&self.target_preview[0]);
        flat[32..64].copy_from_slice(&self.target_preview[1]);
        flat[64..96].copy_from_slice(&self.target_preview[2]);
        let len = usize::from(self.target_preview_len).min(PRE_TARGET_PREVIEW_BYTES);
        (flat, len)
    }

    /// Pack exact blocking/matching rule ID (`OP-001`, `MEM-RULE`, etc.).
    pub fn set_rule_id(&mut self, rule: &str) {
        self.rule_id = [0u8; 24];
        let n = copy_truncated_utf8(rule.as_bytes(), &mut self.rule_id);
        self.rule_id_len = n as u8;
    }

    /// Pack OWASP ASI classification tag (`ASI01`, `ASI08`, etc.).
    pub fn set_owasp_asi(&mut self, asi: &str) {
        self.owasp_asi = [0u8; 8];
        let n = copy_truncated_utf8(asi.as_bytes(), &mut self.owasp_asi);
        self.owasp_asi_len = n as u8;
    }
}

/// Operator `PostToolUse` telemetry payload (232 bytes, 8-byte aligned).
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
    pub session_hash: u64,
    pub tool_label: [u8; 32],
    pub tool_label_len: u8,
    pub _pad0: [u8; 7],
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
