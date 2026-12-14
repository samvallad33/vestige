//! On-disk store layout framing, writer, and decoders for `strata-verify`.

use std::path::{Path, PathBuf};

use strata::gate::Policy;
use strata::gate::record::RecordKind;
use strata::kernel::checkpoint::Checkpoint;

/// Length-prefix width of every frame (u32 LE).
pub const FRAME_LEN_BYTES: usize = 4;
/// Magic bytes at the start of `kernel.log` and `gate.log`.
pub const MAGIC_BYTES: [u8; 8] = *b"STVFv1\0\0";
/// Kernel log file name.
pub const KERNEL_LOG: &str = "kernel.log";
/// Kernel checkpoints file name.
pub const KERNEL_CHECKPOINTS: &str = "kernel.checkpoints";
/// Kernel head anchor file name.
pub const KERNEL_HEAD: &str = "kernel.head";
/// Gate log file name.
pub const GATE_LOG: &str = "gate.log";
/// Gate policy file name.
pub const GATE_POLICY: &str = "gate.policy";
/// Gate head anchor file name.
pub const GATE_HEAD: &str = "gate.head";

/// Kernel frame header size (`seq:u64le | event_hash:32 | len:u32le`).
pub const KERNEL_HEADER_LEN: usize = 8 + 32 + FRAME_LEN_BYTES;
/// Gate frame header size (`seq:u64le | kind:u8 | len:u32le`).
pub const GATE_HEADER_LEN: usize = 8 + 1 + FRAME_LEN_BYTES;

/// Resolved paths of one store directory.
#[derive(Debug, Clone)]
pub struct StorePaths {
    /// Store root.
    pub dir: PathBuf,
    /// `<dir>/kernel.log`
    pub kernel_log: PathBuf,
    /// `<dir>/kernel.checkpoints`
    pub kernel_checkpoints: PathBuf,
    /// `<dir>/kernel.head`
    pub kernel_head: PathBuf,
    /// `<dir>/gate.log`
    pub gate_log: PathBuf,
    /// `<dir>/gate.policy`
    pub gate_policy: PathBuf,
    /// `<dir>/gate.head`
    pub gate_head: PathBuf,
}

/// Resolve the six artifact paths for the store at `dir`.
pub fn store_paths(dir: &Path) -> StorePaths {
    StorePaths {
        kernel_log: dir.join(KERNEL_LOG),
        kernel_checkpoints: dir.join(KERNEL_CHECKPOINTS),
        kernel_head: dir.join(KERNEL_HEAD),
        gate_log: dir.join(GATE_LOG),
        gate_policy: dir.join(GATE_POLICY),
        gate_head: dir.join(GATE_HEAD),
        dir: dir.to_path_buf(),
    }
}

/// One framed kernel-log record, decoded.
#[derive(Debug, Clone)]
pub struct KernelRecord {
    /// Frame seq (must equal `event.seq()`).
    pub seq: u64,
    /// Stored per-event hash: `blake3(payload)`.
    pub event_hash: [u8; 32],
    /// Raw borsh payload bytes, exactly as stored.
    pub payload: Vec<u8>,
}

/// One framed gate-log record, decoded.
#[derive(Debug, Clone)]
pub struct GateFrame {
    /// Frame seq (dense from 0 in append order).
    pub seq: u64,
    /// Record kind.
    pub kind: RecordKind,
    /// Raw payload bytes.
    pub payload: Vec<u8>,
}

/// Frame hash recipe: `blake3(kind_u8 || seq_le_8 || payload)`.
pub fn gate_frame_hash(seq: u64, kind: RecordKind, payload: &[u8]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&[kind.to_u8()]);
    hasher.update(&seq.to_le_bytes());
    hasher.update(payload);
    *hasher.finalize().as_bytes()
}

/// Artifacts needed to materialize one store directory via [`write_store`].
#[derive(Debug, Clone)]
pub struct StoreFiles {
    /// Kernel records in seq order.
    pub kernel_records: Vec<KernelRecord>,
    /// Checkpoint chain (genesis first, head last).
    pub checkpoints: Vec<Checkpoint>,
    /// Anchor: `checkpoint_hash` of the head checkpoint.
    pub kernel_head: [u8; 32],
    /// Gate frames in seq order (dense from 0).
    pub gate_frames: Vec<GateFrame>,
    /// Policy the gates were decided under.
    pub policy: Policy,
    /// Anchor: frame hash of the last gate frame.
    pub gate_head: [u8; 32],
}

fn push_len_payload(out: &mut Vec<u8>, payload: &[u8]) {
    out.extend_from_slice(
        &u32::try_from(payload.len())
            .unwrap_or(u32::MAX)
            .to_le_bytes(),
    );
    out.extend_from_slice(payload);
}

/// Encode one kernel frame: `seq:u64le | hash:32 | len:u32le | payload`.
pub fn encode_kernel_frame(seq: u64, event_hash: &[u8; 32], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(KERNEL_HEADER_LEN + payload.len());
    out.extend_from_slice(&seq.to_le_bytes());
    out.extend_from_slice(event_hash);
    push_len_payload(&mut out, payload);
    out
}

/// Encode one gate frame: `seq:u64le | kind:u8 | len:u32le | payload`.
pub fn encode_gate_frame(seq: u64, kind: RecordKind, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(GATE_HEADER_LEN + payload.len());
    out.extend_from_slice(&seq.to_le_bytes());
    out.push(kind.to_u8());
    push_len_payload(&mut out, payload);
    out
}

type FrameSpan = (usize, usize, u64);

/// Decode failure: offending frame seq (when header decoded) and description.
pub type FrameError = (Option<u64>, String);

fn split_frames(bytes: &[u8], header_len: usize) -> Result<Vec<FrameSpan>, FrameError> {
    if !bytes.starts_with(&MAGIC_BYTES) {
        return Err((None, "missing framing magic".to_string()));
    }
    let mut out = Vec::new();
    let mut cursor = MAGIC_BYTES.len();
    while cursor < bytes.len() {
        let header_slice = bytes
            .get(cursor..cursor + header_len)
            .ok_or_else(|| (None, "truncated frame header".to_string()))?;
        let seq_arr: [u8; 8] = header_slice
            .get(..8)
            .and_then(|s| s.try_into().ok())
            .ok_or_else(|| (None, "truncated frame header".to_string()))?;
        let seq = u64::from_le_bytes(seq_arr);
        let len_at = header_len - FRAME_LEN_BYTES;
        let len_arr: [u8; FRAME_LEN_BYTES] = header_slice
            .get(len_at..len_at + FRAME_LEN_BYTES)
            .and_then(|s| s.try_into().ok())
            .ok_or_else(|| (Some(seq), "truncated frame length".to_string()))?;
        let body_start = cursor + header_len;
        let body_end = body_start
            .checked_add(u32::from_le_bytes(len_arr) as usize)
            .ok_or_else(|| (Some(seq), "frame length overflow".to_string()))?;
        if body_end > bytes.len() {
            return Err((Some(seq), "truncated frame body".to_string()));
        }
        out.push((body_start, body_end, seq));
        cursor = body_end;
    }
    Ok(out)
}

/// Decode a full `kernel.log` byte stream.
pub fn decode_kernel_records(bytes: &[u8]) -> Result<Vec<KernelRecord>, FrameError> {
    split_frames(bytes, KERNEL_HEADER_LEN)?
        .into_iter()
        .map(|(start, end, seq)| {
            let event_hash: [u8; 32] = bytes
                .get(start - 36..start - 4)
                .and_then(|s| s.try_into().ok())
                .ok_or_else(|| (Some(seq), "hash slice misaligned".to_string()))?;
            let payload = bytes
                .get(start..end)
                .ok_or_else(|| (Some(seq), "truncated frame body".to_string()))?
                .to_vec();
            Ok(KernelRecord {
                seq,
                event_hash,
                payload,
            })
        })
        .collect()
}

/// Decode a full `gate.log` byte stream.
pub fn decode_gate_frames(bytes: &[u8]) -> Result<Vec<GateFrame>, FrameError> {
    split_frames(bytes, GATE_HEADER_LEN)?
        .into_iter()
        .map(|(start, end, seq)| {
            let kind_byte = *bytes
                .get(start - FRAME_LEN_BYTES - 1)
                .ok_or_else(|| (Some(seq), "missing gate record kind".to_string()))?;
            let kind = RecordKind::from_u8(kind_byte)
                .ok_or_else(|| (Some(seq), format!("unknown record kind byte {kind_byte}")))?;
            let payload = bytes
                .get(start..end)
                .ok_or_else(|| (Some(seq), "truncated gate frame body".to_string()))?
                .to_vec();
            Ok(GateFrame { seq, kind, payload })
        })
        .collect()
}

/// Write a complete store directory (creates `dir` if needed).
pub fn write_store(dir: &Path, files: &StoreFiles) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let paths = store_paths(dir);

    let mut kernel = Vec::from(MAGIC_BYTES);
    for r in &files.kernel_records {
        kernel.extend_from_slice(&encode_kernel_frame(r.seq, &r.event_hash, &r.payload));
    }
    std::fs::write(&paths.kernel_log, &kernel)?;
    std::fs::write(
        &paths.kernel_checkpoints,
        borsh::to_vec(&files.checkpoints).map_err(std::io::Error::other)?,
    )?;
    std::fs::write(&paths.kernel_head, files.kernel_head)?;

    let mut gate = Vec::from(MAGIC_BYTES);
    for f in &files.gate_frames {
        gate.extend_from_slice(&encode_gate_frame(f.seq, f.kind, &f.payload));
    }
    std::fs::write(&paths.gate_log, &gate)?;
    std::fs::write(
        &paths.gate_policy,
        borsh::to_vec(&files.policy).map_err(std::io::Error::other)?,
    )?;
    std::fs::write(&paths.gate_head, files.gate_head)
}

/// Read a file that must hold exactly 32 bytes.
pub fn read_bytes_exact_32(path: &Path) -> Result<[u8; 32], String> {
    std::fs::read(path)
        .map_err(|e| e.to_string())?
        .try_into()
        .map_err(|b: Vec<u8>| format!("expected 32 bytes, found {}", b.len()))
}
