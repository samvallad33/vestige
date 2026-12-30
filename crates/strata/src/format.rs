//! Wire format for segment files, `head.state`, Merkle roots, and consistency proofs.

use borsh::io;
use borsh::{BorshDeserialize, BorshSerialize};

pub const SEGMENT_MAGIC: [u8; 8] = *b"STRTSEG1";
pub const SEGMENT_VERSION: u16 = 1;
/// Explicit 8-byte trailer magic preventing any corrupted frame from deserializing as a trailer.
pub const TRAILER_MAGIC: [u8; 8] = *b"STRTTRL1";
/// `prev_segment_hash` of segment 0.
pub const GENESIS_PREV_SEGMENT_HASH: [u8; 32] = [0u8; 32];

pub const HEADER_WIRE_SIZE: usize = 8 + 2 + 16 + 32;
pub const TRAILER_WIRE_SIZE: usize = 8 + 8 + 32 + 64;
/// Frame bytes minus payload: `len u32 + kind u8 + payload_blake3 + prev_frame_hash`.
pub const FRAME_FIXED_WIRE_SIZE: usize = 4 + 1 + 32 + 32;
/// Hard upper bound on a single Strata frame payload (64 MiB).
pub const MAX_FRAME_PAYLOAD_BYTES: usize = 64 * 1024 * 1024;

/// Segment header (`magic[8] || version u16 || segment_id[16] || prev_segment_hash[32]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct SegmentHeader {
    pub magic: [u8; 8],
    pub version: u16,
    pub segment_id: [u8; 16],
    pub prev_segment_hash: [u8; 32],
}

/// Segment trailer written by `seal()` (`magic[8] || frame_count u64 || merkle_root[32] || signature[64]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct SegmentTrailer {
    pub magic: [u8; 8],
    pub frame_count: u64,
    pub merkle_root: [u8; 32],
    pub signature: [u8; 64],
}

/// A single frame (`len u32 || kind u8 || payload[len] || payload_blake3[32] || prev_frame_hash[32]`).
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
        writer.write_all(&self.prev_frame_hash)
    }
}

impl BorshDeserialize for Frame {
    fn deserialize_reader<R: io::Read>(reader: &mut R) -> io::Result<Self> {
        let len_usize = u32::deserialize_reader(reader)? as usize;
        if len_usize > MAX_FRAME_PAYLOAD_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "strata: frame payload length {len_usize} exceeds limit {MAX_FRAME_PAYLOAD_BYTES}"
                ),
            ));
        }
        let mut kind_buf = [0u8; 1];
        reader.read_exact(&mut kind_buf)?;
        let [kind] = kind_buf;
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
            kind,
            payload,
            payload_blake3,
            prev_frame_hash,
        })
    }
}

/// Decoded frame record returned by [`crate::StrataLog::read_frames`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameRecord {
    pub seq: u64,
    pub kind: u8,
    pub payload: Vec<u8>,
    pub payload_blake3: [u8; 32],
    pub prev_frame_hash: [u8; 32],
    pub frame_hash: [u8; 32],
}

pub(crate) fn hash_slice(bytes: &[u8]) -> [u8; 32] {
    blake3::hash(bytes).into()
}

/// `payload_blake3 = blake3(kind || payload)`.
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
    if frame.serialize(&mut w).is_err() {
        // Blake3Writer::write is infallible; mark hash invalid if violated.
        w.0.update(b"\x00strata-frame-hash-write-err");
    }
    w.0.finalize().into()
}

/// Chain hash of a segment header: blake3 over its wire encoding.
pub fn header_hash(header: &SegmentHeader) -> [u8; 32] {
    let mut w = Blake3Writer(blake3::Hasher::new());
    if header.serialize(&mut w).is_err() {
        w.0.update(b"\x00strata-header-hash-write-err");
    }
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

fn split_pow2(hs: &[[u8; 32]]) -> (&[[u8; 32]], &[[u8; 32]], usize) {
    let mut k = 1usize;
    while k * 2 < hs.len() {
        k *= 2;
    }
    let (left, right) = hs.split_at_checked(k).unwrap_or((hs, &[]));
    (left, right, k)
}

/// RFC6962-style Merkle root over per-frame `payload_blake3` values.
pub fn merkle_root(payload_hashes: &[[u8; 32]]) -> [u8; 32] {
    let leaves: Vec<[u8; 32]> = payload_hashes.iter().map(leaf_hash).collect();
    merkle_fold(&leaves)
}

fn merkle_fold(hs: &[[u8; 32]]) -> [u8; 32] {
    match hs {
        [] => hash_slice(&[]),
        [single] => *single,
        hs => {
            let (left, right, _) = split_pow2(hs);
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
    if let Some(s) = msg.get_mut(..16) {
        s.copy_from_slice(segment_id);
    }
    if let Some(s) = msg.get_mut(16..48) {
        s.copy_from_slice(prev_segment_hash);
    }
    if let Some(s) = msg.get_mut(48..80) {
        s.copy_from_slice(merkle_root);
    }
    msg
}

/// Parse one frame from the front of `buf`, returning `(Frame, wire_bytes_used)`.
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

/// RFC 9162 consistency proof from the first `old_len` leaves to the full list.
pub fn consistency_proof(payload_hashes: &[[u8; 32]], old_len: usize) -> Vec<[u8; 32]> {
    if old_len == 0 || old_len >= payload_hashes.len() {
        return Vec::new();
    }
    let leaves: Vec<[u8; 32]> = payload_hashes.iter().map(leaf_hash).collect();
    subproof(&leaves, old_len, true)
}

fn subproof(leaves: &[[u8; 32]], m: usize, complete: bool) -> Vec<[u8; 32]> {
    if m == leaves.len() {
        return if complete {
            Vec::new()
        } else {
            vec![merkle_fold(leaves)]
        };
    }
    let (left, right, k) = split_pow2(leaves);
    let (mut proof, sibling) = if m <= k {
        (subproof(left, m, complete), merkle_fold(right))
    } else {
        (subproof(right, m - k, false), merkle_fold(left))
    };
    proof.push(sibling);
    proof
}

/// Verify a [`consistency_proof`] between two Merkle roots of this log's tree.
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
    if first.is_power_of_two() {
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
