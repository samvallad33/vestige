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

mod codec;
mod enums;
mod frame;
mod payloads;

pub use codec::{
    copy_truncated_utf8, decode_hex_32, encode_hex_32, encode_hex_32_ascii, fnv1a_64,
    try_decode_hex_32,
};
pub use enums::{BlockReason, EventKind, GateVerdict, PassportEventKind, RuntimeKind};
pub use frame::TelemetryFrame;
pub use payloads::{
    EventsDroppedPayload, OperatorPostToolUsePayload, OperatorPreToolUsePayload,
    PassportLifecyclePayload, RsbHydrationPayload, StrataCommitPayload, TelemetryHeader,
};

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
