//! Advisory LZ4-compressed, BLAKE3-verified cold snapshot cache for [`StrataStore`].
//!
//! The signed append-only [`strata::StrataLog`] remains the SOLE source of truth.
//! A snapshot file (`snapshot.lz4`) is strictly an advisory read-acceleration cache:
//! it is accepted ONLY when its magic, format version, BLAKE3 body digest, `head_seq`,
//! and `head_hash` all match the live log head byte-for-byte. Any mismatch, corruption,
//! or appended frame transparently falls back to full deterministic log replay.

use std::fs;
use std::path::Path;

use borsh::{BorshDeserialize, BorshSerialize};

use crate::store::StoreError;
use crate::store::types::{ConnectionRecord, NodeRecord};

/// Magic bytes identifying a Vestige Strata LZ4 cold snapshot v1.
pub const SNAPSHOT_MAGIC: [u8; 8] = *b"STRSNAP1";
/// Snapshot filename placed beside `store.meta` inside the store directory.
pub const SNAPSHOT_FILE: &str = "snapshot.lz4";

/// Header + payload committed inside `snapshot.lz4`.
#[derive(Debug, Clone, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct StoreSnapshotV1 {
    /// Fixed format magic (`STRSNAP1`).
    pub magic: [u8; 8],
    /// Log sequence number of the last acknowledged frame covered by this snapshot.
    pub head_seq: u64,
    /// Chain hash of the frame at `head_seq`.
    pub head_hash: [u8; 32],
    /// Canonical `StrataStore::state_digest()` at `head_seq`.
    pub state_digest: [u8; 32],
    /// Cached maximum clock in milliseconds.
    pub head_clock_ms: i64,
    /// All node records in canonical id order.
    pub nodes: Vec<NodeRecord>,
    /// All typed edges in landing order.
    pub edges: Vec<ConnectionRecord>,
}

/// Outer integrity envelope: magic + BLAKE3 digest over the compressed LZ4 body.
#[derive(Debug, Clone, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
struct SnapshotEnvelope {
    magic: [u8; 8],
    payload_blake3: [u8; 32],
    lz4_payload: Vec<u8>,
}

/// Atomically write an LZ4-compressed, BLAKE3-verified snapshot to `<dir>/snapshot.lz4`.
pub fn write_snapshot(dir: &Path, snapshot: &StoreSnapshotV1) -> Result<usize, StoreError> {
    let raw = borsh::to_vec(snapshot).map_err(|e| StoreError::Encode(e.to_string()))?;
    let compressed = lz4_flex::compress_prepend_size(&raw);
    let payload_blake3 = *blake3::hash(&compressed).as_bytes();
    let envelope = SnapshotEnvelope {
        magic: SNAPSHOT_MAGIC,
        payload_blake3,
        lz4_payload: compressed,
    };
    let bytes = borsh::to_vec(&envelope).map_err(|e| StoreError::Encode(e.to_string()))?;
    let tmp = dir.join(format!("{SNAPSHOT_FILE}.{}.tmp", std::process::id()));
    {
        use std::io::Write;
        let mut f = fs::File::create(&tmp)?;
        f.write_all(&bytes)?;
        f.sync_all()?;
    }
    crate::log::rename_with_windows_retry(&tmp, &dir.join(SNAPSHOT_FILE))?;
    Ok(bytes.len())
}

/// Read and strictly verify `<dir>/snapshot.lz4` against `(expected_head_seq, expected_head_hash)`.
///
/// Returns `Ok(None)` if the file is absent, stale, truncated, or fails BLAKE3 verification —
/// callers transparently fall back to full deterministic log replay.
pub fn load_verified_snapshot(
    dir: &Path,
    expected_head_seq: u64,
    expected_head_hash: [u8; 32],
) -> Option<StoreSnapshotV1> {
    let bytes = fs::read(dir.join(SNAPSHOT_FILE)).ok()?;
    let env = SnapshotEnvelope::try_from_slice(&bytes).ok()?;
    if env.magic != SNAPSHOT_MAGIC {
        return None;
    }
    if *blake3::hash(&env.lz4_payload).as_bytes() != env.payload_blake3 {
        return None;
    }
    let raw = lz4_flex::decompress_size_prepended(&env.lz4_payload).ok()?;
    let snap = StoreSnapshotV1::try_from_slice(&raw).ok()?;
    if snap.magic != SNAPSHOT_MAGIC
        || snap.head_seq != expected_head_seq
        || snap.head_hash != expected_head_hash
    {
        return None;
    }
    Some(snap)
}
