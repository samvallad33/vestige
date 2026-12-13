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

/// Maximum target preview bytes stored inline in `OperatorPreToolUsePayload`.
pub const PRE_TARGET_PREVIEW_BYTES: usize = 96;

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

/// Runtime identifier across all 24 supported coding-agent hosts.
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
    Copilot = 8,
    RooCode = 9,
    KiloCode = 10,
    Continue = 11,
    Zed = 12,
    Amp = 13,
    Kiro = 14,
    AmazonQ = 15,
    Goose = 16,
    Crush = 17,
    Aider = 18,
    OpenCode = 19,
    Junie = 20,
    Trae = 21,
    Devin = 22,
    Droid = 23,
    McpClient = 24,
}

impl RuntimeKind {
    #[inline]
    #[must_use]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::ClaudeCode,
            2 => Self::Codex,
            3 => Self::Antigravity,
            4 => Self::Cursor,
            5 => Self::Windsurf,
            6 => Self::GeminiCli,
            7 => Self::Cline,
            8 => Self::Copilot,
            9 => Self::RooCode,
            10 => Self::KiloCode,
            11 => Self::Continue,
            12 => Self::Zed,
            13 => Self::Amp,
            14 => Self::Kiro,
            15 => Self::AmazonQ,
            16 => Self::Goose,
            17 => Self::Crush,
            18 => Self::Aider,
            19 => Self::OpenCode,
            20 => Self::Junie,
            21 => Self::Trae,
            22 => Self::Devin,
            23 => Self::Droid,
            24 => Self::McpClient,
            _ => Self::Unknown,
        }
    }

    #[must_use]
    pub fn from_label(label: &str) -> Self {
        let lower = label.trim().to_ascii_lowercase();
        if lower.is_empty() {
            return Self::Unknown;
        }
        if lower.contains("claude") {
            Self::ClaudeCode
        } else if lower.contains("codex") {
            Self::Codex
        } else if lower.contains("antigravity") || lower == "agy" {
            Self::Antigravity
        } else if lower.contains("cursor") {
            Self::Cursor
        } else if lower.contains("windsurf") || lower.contains("codeium") {
            Self::Windsurf
        } else if lower.contains("gemini") {
            Self::GeminiCli
        } else if lower.contains("cline") {
            Self::Cline
        } else if lower.contains("copilot") {
            Self::Copilot
        } else if lower.contains("roo") {
            Self::RooCode
        } else if lower.contains("kilo") {
            Self::KiloCode
        } else if lower.contains("continue") {
            Self::Continue
        } else if lower.contains("zed") {
            Self::Zed
        } else if lower == "amp" || lower.contains("ampcode") {
            Self::Amp
        } else if lower.contains("kiro") {
            Self::Kiro
        } else if lower.contains("amazon") || lower == "q" || lower.contains("q-cli") {
            Self::AmazonQ
        } else if lower.contains("goose") {
            Self::Goose
        } else if lower.contains("crush") {
            Self::Crush
        } else if lower.contains("aider") {
            Self::Aider
        } else if lower.contains("opencode") {
            Self::OpenCode
        } else if lower.contains("junie") {
            Self::Junie
        } else if lower.contains("trae") {
            Self::Trae
        } else if lower.contains("devin") {
            Self::Devin
        } else if lower.contains("droid") || lower.contains("factory") {
            Self::Droid
        } else if lower.contains("mcp") {
            Self::McpClient
        } else {
            Self::Unknown
        }
    }

    #[inline]
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Unknown => "Unknown",
            Self::ClaudeCode => "Claude Code",
            Self::Codex => "Codex",
            Self::Antigravity => "Antigravity",
            Self::Cursor => "Cursor",
            Self::Windsurf => "Windsurf",
            Self::GeminiCli => "Gemini CLI",
            Self::Cline => "Cline",
            Self::Copilot => "GitHub Copilot",
            Self::RooCode => "Roo Code",
            Self::KiloCode => "Kilo Code",
            Self::Continue => "Continue",
            Self::Zed => "Zed",
            Self::Amp => "Amp",
            Self::Kiro => "Kiro",
            Self::AmazonQ => "Amazon Q",
            Self::Goose => "Goose",
            Self::Crush => "Crush",
            Self::Aider => "Aider",
            Self::OpenCode => "OpenCode",
            Self::Junie => "Junie",
            Self::Trae => "Trae",
            Self::Devin => "Devin",
            Self::Droid => "Factory Droid",
            Self::McpClient => "MCP Client",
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

/// Deterministic 64-bit FNV-1a hash for tool/node/session identifiers (no heap allocation).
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

/// Decode up to 64 hex ASCII chars into a 32-byte digest buffer without allocation.
#[inline]
#[must_use]
pub fn decode_hex_32(hex: &str) -> [u8; 32] {
    let mut out = [0u8; 32];
    let bytes = hex.trim().as_bytes();
    let pairs = (bytes.len() / 2).min(32);
    let mut i = 0;
    while i < pairs {
        let hi = hex_nibble(bytes[i * 2]);
        let lo = hex_nibble(bytes[i * 2 + 1]);
        if let (Some(h), Some(l)) = (hi, lo) {
            out[i] = (h << 4) | l;
        } else {
            break;
        }
        i += 1;
    }
    out
}

#[inline]
const fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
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
                    "branch_id": p.branch_id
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

/// Pack a UTF-8 byte slice into a fixed-size byte buffer, backing off cleanly
/// at UTF-8 codepoint boundaries so multi-byte characters are never split.
pub fn copy_truncated_utf8(src: &[u8], dst: &mut [u8]) -> usize {
    if dst.is_empty() || src.is_empty() {
        return 0;
    }
    let mut n = src.len().min(dst.len());
    if n < src.len() {
        while n > 0 && (src[n] & 0b1100_0000) == 0b1000_0000 {
            n -= 1;
        }
    }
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
        assert_eq!(size_of::<OperatorPreToolUsePayload>(), 232);
        assert_eq!(size_of::<OperatorPostToolUsePayload>(), 232);
        assert!(size_of::<StrataCommitPayload>() <= 232);
        assert!(size_of::<PassportLifecyclePayload>() <= 232);
        assert!(size_of::<EventsDroppedPayload>() <= 232);

        let mut pre = OperatorPreToolUsePayload::zeroed();
        pre.runtime_id = RuntimeKind::from_label("cursor-ide") as u8;
        pre.verdict = GateVerdict::Block as u8;
        pre.block_reason = BlockReason::VestigeRules as u8;
        pre.latency_us = 1_240;
        pre.session_hash = fnv1a_64(b"sess-live-01");
        pre.tool_label_len = copy_truncated_utf8(b"Bash", &mut pre.tool_label) as u8;
        pre.set_rule_id("OP-004");
        pre.set_owasp_asi("ASI01");
        pre.set_target_preview(b"git push --force origin main");
        pre.receipt_digest =
            decode_hex_32("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");

        let frame = TelemetryFrame::from_pre_tool_use(42, 1_700_000_000_000_000, &pre);
        let bytes = frame.as_bytes();
        let decoded = TelemetryFrame::from_bytes(bytes).expect("valid frame");
        assert_eq!(decoded.header.seq, 42);
        assert_eq!(decoded.kind(), EventKind::OperatorPreToolUse);
        let p = decoded.as_pre_tool_use().expect("pre tool use payload");
        assert_eq!(p.verdict, GateVerdict::Block as u8);
        assert_eq!(p.runtime_id, RuntimeKind::Cursor as u8);
        assert_eq!(p.latency_us, 1_240);
        assert_eq!(&p.rule_id[..usize::from(p.rule_id_len)], b"OP-004");
        assert_eq!(&p.owasp_asi[..usize::from(p.owasp_asi_len)], b"ASI01");
        assert_eq!(p.receipt_digest[0], 0xe3);
        let (preview, plen) = p.target_preview_flat();
        assert_eq!(&preview[..plen], b"git push --force origin main");
    }

    #[test]
    fn utf8_truncation_respects_codepoint_boundary() {
        let s = "αβγδεζηθ"; // 2 bytes per Greek char
        let mut dst = [0u8; 5];
        let n = copy_truncated_utf8(s.as_bytes(), &mut dst);
        assert_eq!(n, 4);
        assert_eq!(core::str::from_utf8(&dst[..n]).ok(), Some("αβ"));
    }

    #[test]
    fn all_24_runtimes_roundtrip() {
        for id in 1..=24u8 {
            let rt = RuntimeKind::from_u8(id);
            assert_ne!(rt, RuntimeKind::Unknown);
            assert_ne!(rt.display_name(), "Unknown");
        }
    }
}
