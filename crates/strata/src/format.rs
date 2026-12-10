//! Wire format for segment files and `head.state`, plus every hash rule.
//!
//! All structs use borsh canonical encoding (little-endian fixed-width
//! integers, fixed-size arrays as raw bytes, no maps in wire structs).
//! [`Frame`] implements the borsh traits manually so the payload carries
//! exactly ONE `u32` length prefix — a derived `Vec<u8>` field would emit a
//! second length prefix of its own.
//!
//! Hash definitions (blake3 everywhere):
//! * `payload_blake3(frame) = blake3(kind || payload)` — the kind byte is
//!   bound into the frame's payload hash.
//! * `frame_hash(frame) = blake3(frame wire bytes)` — the chain hash; each
//!   frame's `prev_frame_hash` is the previous frame's `frame_hash`, and the
//!   first frame's `prev_frame_hash` is the segment `header_hash`.
//! * Merkle tree over frames (RFC6962-shaped): `leaf = H(0x00 || payload_blake3)`,
//!   `node = H(0x01 || left || right)`, split at the largest power of two
//!   strictly below the node count; the empty tree hashes the empty string.
//! * `segment_hash = blake3(entire sealed segment file, header..=trailer)`;
//!   the next segment's `prev_segment_hash` must equal it.

use borsh::io;
use borsh::{BorshDeserialize, BorshSerialize};

pub const SEGMENT_MAGIC: [u8; 8] = *b"STRTSEG1";
pub const SEGMENT_VERSION: u16 = 1;
/// `prev_segment_hash` of segment 0 (all zeros, by definition).
pub const GENESIS_PREV_SEGMENT_HASH: [u8; 32] = [0u8; 32];

pub const HEADER_WIRE_SIZE: usize = 8 + 2 + 16 + 32; // 58
pub const TRAILER_WIRE_SIZE: usize = 8 + 32 + 64; // 104
/// Frame bytes minus payload: len u32 + kind u8 + payload_blake3 + prev_frame_hash.
pub const FRAME_FIXED_WIRE_SIZE: usize = 4 + 1 + 32 + 32; // 69
/// Hard upper bound on a single Strata frame payload (64 MiB).
/// Prevents a corrupted or crafted on-disk u32 length prefix (up to 4 GiB)
/// from triggering an OOM process abort during `StrataLog::open` or `strata-verify`.
pub const MAX_FRAME_PAYLOAD_BYTES: usize = 64 * 1024 * 1024;

/// Segment header. Wire: `magic[8] || version u16 || segment_id[16] || prev_segment_hash[32]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct SegmentHeader {
    pub magic: [u8; 8],
    pub version: u16,
    pub segment_id: [u8; 16],
    pub prev_segment_hash: [u8; 32],
}

/// Segment trailer, written by `seal()`. Wire: `frame_count u64 || merkle_root[32] || signature[64]`.
/// The signature is ed25519 over `segment_id || prev_segment_hash || merkle_root`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct SegmentTrailer {
    pub frame_count: u64,
    pub merkle_root: [u8; 32],
    pub signature: [u8; 64],
}

/// A single frame. Wire: `len u32 || kind u8 || payload[len] || payload_blake3[32] || prev_frame_hash[32]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Frame {
    pub kind: u8,
    pub payload: Vec<u8>,
    pub payload_blake3: [u8; 32],
    pub prev_frame_hash: [u8; 32],
}

impl BorshSerialize for Frame {
    fn serialize<W: io::Write>(&self, writer: &mut W) -> io::Result<()> {
        if self.payload.len() > MAX_FRAME_PAYLOAD_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "strata: payload length exceeds MAX_FRAME_PAYLOAD_BYTES",
            ));
        }
        let Ok(len) = u32::try_from(self.payload.len()) else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "strata: payload length exceeds u32",
            ));
        };
        len.serialize(writer)?;
        writer.write_all(&[self.kind])?;
        writer.write_all(&self.payload)?;
        writer.write_all(&self.payload_blake3)?;
        writer.write_all(&self.prev_frame_hash)?;
        Ok(())
    }
}

impl BorshDeserialize for Frame {
    fn deserialize_reader<R: io::Read>(reader: &mut R) -> io::Result<Self> {
        let len = u32::deserialize_reader(reader)?;
        let len_usize = len as usize;
        if len_usize > MAX_FRAME_PAYLOAD_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "strata: frame payload length {len_usize} exceeds limit {MAX_FRAME_PAYLOAD_BYTES}"
                ),
            ));
        }
        let mut kind = [0u8; 1];
        reader.read_exact(&mut kind)?;
        // Read in bounded chunks so a truncated stream with a large declared length
        // fails with UnexpectedEof before allocating `len_usize` bytes up front.
        let mut payload = Vec::with_capacity(len_usize.min(64 * 1024));
        let mut remaining = len_usize;
        let mut chunk = [0u8; 8 * 1024];
        while remaining > 0 {
            let want = remaining.min(chunk.len());
            let Some(buf) = chunk.get_mut(..want) else {
                break;
            };
            let n = reader.read(buf)?;
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "strata: truncated frame payload",
                ));
            }
            if let Some(read_slice) = buf.get(..n) {
                payload.extend_from_slice(read_slice);
            }
            remaining -= n;
        }
        let mut payload_blake3 = [0u8; 32];
        reader.read_exact(&mut payload_blake3)?;
        let mut prev_frame_hash = [0u8; 32];
        reader.read_exact(&mut prev_frame_hash)?;
        Ok(Frame {
            kind: kind[0],
            payload,
            payload_blake3,
            prev_frame_hash,
        })
    }
}

/// A decoded frame as returned by [`crate::StrataLog::read_frames`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameRecord {
    /// Global sequence number (first frame in the log is seq 1).
    pub seq: u64,
    pub kind: u8,
    pub payload: Vec<u8>,
    pub payload_blake3: [u8; 32],
    pub prev_frame_hash: [u8; 32],
    /// blake3 of the frame's full wire encoding — the chain hash.
    pub frame_hash: [u8; 32],
}

pub(crate) fn hash_slice(bytes: &[u8]) -> [u8; 32] {
    blake3::hash(bytes).into()
}

/// `payload_blake3 = blake3(kind || payload)`. The kind byte is bound in.
pub fn payload_blake3(kind: u8, payload: &[u8]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(&[kind]);
    h.update(payload);
    h.finalize().into()
}

struct Blake3Writer(blake3::Hasher);

impl io::Write for Blake3Writer {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.update(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Chain hash of a frame: blake3 over its full wire encoding.
pub fn frame_hash(frame: &Frame) -> [u8; 32] {
    let mut w = Blake3Writer(blake3::Hasher::new());
    let _ = frame.serialize(&mut w);
    w.0.finalize().into()
}

/// Chain hash of a segment header: blake3 over its wire encoding.
pub fn header_hash(header: &SegmentHeader) -> [u8; 32] {
    let mut w = Blake3Writer(blake3::Hasher::new());
    let _ = header.serialize(&mut w);
    w.0.finalize().into()
}

fn leaf_hash(payload_blake3: &[u8; 32]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(&[0x00]);
    h.update(payload_blake3);
    h.finalize().into()
}

fn node_hash(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(&[0x01]);
    h.update(left);
    h.update(right);
    h.finalize().into()
}

/// RFC6962-style merkle root over the frames' `payload_blake3` values.
/// Inputs are the raw per-frame payload hashes; leaves are domain-separated
/// inside. The empty-input root is blake3 of the empty string.
pub fn merkle_root(payload_hashes: &[[u8; 32]]) -> [u8; 32] {
    let leaves: Vec<[u8; 32]> = payload_hashes.iter().map(leaf_hash).collect();
    merkle_fold(&leaves)
}

fn merkle_fold(hs: &[[u8; 32]]) -> [u8; 32] {
    match hs {
        [] => hash_slice(&[]),
        [single] => *single,
        hs => {
            // Largest power of two strictly below n (RFC6962 split).
            let mut k = 1usize;
            while k * 2 < hs.len() {
                k *= 2;
            }
            let (left, right) = hs.split_at_checked(k).unwrap_or((hs, &[]));
            node_hash(&merkle_fold(left), &merkle_fold(right))
        }
    }
}

/// Ed25519 signature message: `segment_id || prev_segment_hash || merkle_root`.
pub fn signature_message(
    segment_id: &[u8; 16],
    prev_segment_hash: &[u8; 32],
    merkle_root: &[u8; 32],
) -> [u8; 80] {
    let mut msg = [0u8; 80];
    msg[..16].copy_from_slice(segment_id);
    msg[16..48].copy_from_slice(prev_segment_hash);
    msg[48..80].copy_from_slice(merkle_root);
    msg
}

/// Parse one frame from the front of `buf`.
/// Returns the frame and the number of wire bytes consumed.
/// Validates the declared length against both `MAX_FRAME_PAYLOAD_BYTES` and `buf.len()`
/// BEFORE allocating so a corrupt length prefix never triggers an OOM abort.
pub fn parse_frame(buf: &[u8]) -> io::Result<(Frame, usize)> {
    let len_bytes: [u8; 4] = buf
        .get(..4)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| {
            io::Error::new(io::ErrorKind::UnexpectedEof, "strata: short frame header")
        })?;
    let len = u32::from_le_bytes(len_bytes) as usize;
    if len > MAX_FRAME_PAYLOAD_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("strata: frame payload length {len} exceeds limit {MAX_FRAME_PAYLOAD_BYTES}"),
        ));
    }
    let total = FRAME_FIXED_WIRE_SIZE.checked_add(len).ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, "strata: frame length overflow")
    })?;
    if buf.len() < total {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "strata: truncated frame in segment buffer",
        ));
    }
    let kind = *buf
        .get(4)
        .ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "strata: missing kind byte"))?;
    let payload_end = 5 + len;
    let payload = buf
        .get(5..payload_end)
        .ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "strata: missing payload"))?
        .to_vec();
    let payload_blake3: [u8; 32] = buf
        .get(payload_end..payload_end + 32)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| {
            io::Error::new(io::ErrorKind::UnexpectedEof, "strata: missing payload hash")
        })?;
    let prev_frame_hash: [u8; 32] = buf
        .get(payload_end + 32..total)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "strata: missing prev hash"))?;
    Ok((
        Frame {
            kind,
            payload,
            payload_blake3,
            prev_frame_hash,
        },
        total,
    ))
}

/// RFC 9162 consistency proof from the first `old_len` leaves to the full
/// list. Leaves are the frames' `payload_blake3` values, in chain order.
/// The tree shape is the same one [`merkle_root`] uses. An empty proof means
/// `old_len` is 0 or already the full list.
pub fn consistency_proof(payload_hashes: &[[u8; 32]], old_len: usize) -> Vec<[u8; 32]> {
    if old_len == 0 || old_len >= payload_hashes.len() {
        return Vec::new();
    }
    let leaves: Vec<[u8; 32]> = payload_hashes.iter().map(leaf_hash).collect();
    subproof(&leaves, old_len, true)
}

fn subproof(leaves: &[[u8; 32]], m: usize, complete: bool) -> Vec<[u8; 32]> {
    let n = leaves.len();
    if m == n {
        if complete {
            Vec::new()
        } else {
            vec![merkle_fold(leaves)]
        }
    } else {
        let mut k = 1usize;
        while k * 2 < n {
            k *= 2;
        }
        if m <= k {
            let (left, right) = leaves.split_at_checked(k).unwrap_or((leaves, &[]));
            let mut proof = subproof(left, m, complete);
            proof.push(merkle_fold(right));
            proof
        } else {
            let (left, right) = leaves.split_at_checked(k).unwrap_or((leaves, &[]));
            let mut proof = subproof(right, m - k, false);
            proof.push(merkle_fold(left));
            proof
        }
    }
}

fn is_pow2(n: usize) -> bool {
    n.is_power_of_two()
}

/// Verify a [`consistency_proof`] between two merkle roots of this log's tree.
/// `first == second` is consistent only when the roots match and the proof is empty.
pub fn verify_consistency(
    first: usize,
    second: usize,
    first_hash: &[u8; 32],
    second_hash: &[u8; 32],
    proof: &[[u8; 32]],
) -> bool {
    if first > second {
        return false;
    }
    if first == second {
        return proof.is_empty() && first_hash == second_hash;
    }
    if first == 0 || proof.is_empty() {
        return false;
    }
    let mut path = proof.to_vec();
    if is_pow2(first) {
        path.insert(0, *first_hash);
    }
    let mut fn_idx = first - 1;
    let mut sn = second - 1;
    while fn_idx & 1 == 1 {
        fn_idx >>= 1;
        sn >>= 1;
    }
    let mut nodes = path.into_iter();
    let Some(seed) = nodes.next() else {
        return false;
    };
    let mut fr = seed;
    let mut sr = seed;
    for node in nodes {
        if sn == 0 {
            return false;
        }
        if fn_idx & 1 == 1 || fn_idx == sn {
            fr = node_hash(&node, &fr);
            sr = node_hash(&node, &sr);
            if fn_idx & 1 == 0 {
                while fn_idx != 0 && fn_idx & 1 == 0 {
                    fn_idx >>= 1;
                    sn >>= 1;
                }
            }
        } else {
            sr = node_hash(&sr, &node);
        }
        fn_idx >>= 1;
        sn >>= 1;
    }
    fr == *first_hash && sr == *second_hash && sn == 0
}

#[cfg(test)]
mod consistency_tests {
    use super::{consistency_proof, merkle_root, verify_consistency};

    #[test]
    fn consistency_proofs_hold_for_every_prefix_up_to_24_leaves() {
        let leaves: Vec<[u8; 32]> = (0..24u8)
            .map(|i| {
                let mut leaf = [0u8; 32];
                leaf[0] = i;
                leaf[31] = i.wrapping_mul(3);
                leaf
            })
            .collect();
        for n in 1..=leaves.len() {
            let new_root = merkle_root(&leaves[..n]);
            for m in 1..n {
                let old_root = merkle_root(&leaves[..m]);
                let proof = consistency_proof(&leaves[..n], m);
                assert!(
                    verify_consistency(m, n, &old_root, &new_root, &proof),
                    "proof failed for {m} -> {n} ({} nodes)",
                    proof.len()
                );
                let mut bad = old_root;
                bad[0] ^= 0xff;
                assert!(!verify_consistency(m, n, &bad, &new_root, &proof));
            }
            assert!(verify_consistency(n, n, &new_root, &new_root, &[]));
        }
    }

    #[test]
    fn parse_frame_and_deserialize_reject_corrupt_giant_lengths_without_oom() {
        use super::{Frame, MAX_FRAME_PAYLOAD_BYTES, parse_frame};
        use borsh::BorshDeserialize;

        // 1. u32::MAX (4 GiB) length prefix in a tiny buffer must return InvalidData immediately.
        let mut corrupt_max = vec![0xffu8, 0xff, 0xff, 0xff, 0x01];
        corrupt_max.extend_from_slice(&[0u8; 64]);
        let err = parse_frame(&corrupt_max).expect_err("u32::MAX must fail");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);

        let mut cursor: &[u8] = &corrupt_max;
        let err_r = Frame::deserialize_reader(&mut cursor).expect_err("reader u32::MAX must fail");
        assert_eq!(err_r.kind(), std::io::ErrorKind::InvalidData);

        // 2. Declared length under cap (32 MiB) inside a 128-byte buffer must fail UnexpectedEof
        // without allocating 32 MiB.
        let big_valid = (32_u32 * 1024 * 1024).min(MAX_FRAME_PAYLOAD_BYTES as u32);
        let mut truncated = big_valid.to_le_bytes().to_vec();
        truncated.push(0x01);
        truncated.extend_from_slice(&[0u8; 120]);
        let err_t = parse_frame(&truncated).expect_err("truncated 32 MiB must fail");
        assert_eq!(err_t.kind(), std::io::ErrorKind::UnexpectedEof);

        let mut cursor2: &[u8] = &truncated;
        let err_rt =
            Frame::deserialize_reader(&mut cursor2).expect_err("reader truncated must fail");
        assert_eq!(err_rt.kind(), std::io::ErrorKind::UnexpectedEof);
    }
}
