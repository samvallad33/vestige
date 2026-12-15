//! Fixed-size zero-allocation 128-byte fast IPC framing (`<200 us`), preallocated
//! bounded ring transport, and deterministic Landlock/containment path access checks.

use std::collections::VecDeque;

/// Fixed-size 128-byte IPC wire frame (`8B seq || 2B opcode || 2B len || 4B csum || 112B payload`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FastIpcFrame {
    /// Monotonic packet sequence number.
    pub seq: u64,
    /// Protocol opcode identifier.
    pub opcode: u16,
    /// Active payload byte count (`<= 112`).
    pub payload_len: u16,
    /// BLAKE3-truncated integrity checksum over header and payload.
    pub checksum: u32,
    /// Inline fixed payload buffer (`zero` per-frame heap allocation).
    pub payload: [u8; 112],
}

fn frame_checksum(seq: u64, opcode: u16, payload_len: u16, payload: &[u8; 112]) -> u32 {
    let mut h = blake3::Hasher::new();
    h.update(b"vestige:fast-ipc:v1");
    h.update(&seq.to_le_bytes());
    h.update(&opcode.to_le_bytes());
    h.update(&payload_len.to_le_bytes());
    h.update(payload);
    let d = h.finalize();
    let b = d.as_bytes();
    u32::from_le_bytes([
        b.first().copied().unwrap_or(0),
        b.get(1).copied().unwrap_or(0),
        b.get(2).copied().unwrap_or(0),
        b.get(3).copied().unwrap_or(0),
    ])
}

impl FastIpcFrame {
    /// Constructs a checksummed 128-byte frame from inline payload bytes (truncating cleanly at 112B).
    pub fn new(seq: u64, opcode: u16, data: &[u8]) -> Self {
        let mut payload = [0_u8; 112];
        let clamped_len = data.len().min(112);
        for (dst, src) in payload.iter_mut().zip(data.iter().take(clamped_len)) {
            *dst = *src;
        }
        let payload_len = u16::try_from(clamped_len).unwrap_or(112);
        let checksum = frame_checksum(seq, opcode, payload_len, &payload);
        Self {
            seq,
            opcode,
            payload_len,
            checksum,
            payload,
        }
    }

    /// Serializes cleanly onto stack into a fixed `[u8; 128]` array.
    pub fn encode_bytes(&self) -> [u8; 128] {
        let mut out = [0_u8; 128];
        for (dst, src) in out.iter_mut().take(8).zip(self.seq.to_le_bytes().iter()) {
            *dst = *src;
        }
        for (dst, src) in out
            .iter_mut()
            .skip(8)
            .take(2)
            .zip(self.opcode.to_le_bytes().iter())
        {
            *dst = *src;
        }
        for (dst, src) in out
            .iter_mut()
            .skip(10)
            .take(2)
            .zip(self.payload_len.to_le_bytes().iter())
        {
            *dst = *src;
        }
        for (dst, src) in out
            .iter_mut()
            .skip(12)
            .take(4)
            .zip(self.checksum.to_le_bytes().iter())
        {
            *dst = *src;
        }
        for (dst, src) in out.iter_mut().skip(16).take(112).zip(self.payload.iter()) {
            *dst = *src;
        }
        out
    }

    /// Decodes a 128-byte buffer and verifies length bounds and integrity checksum.
    pub fn decode_bytes(raw: &[u8; 128]) -> Result<Self, &'static str> {
        let mut b8 = [0_u8; 8];
        for (dst, src) in b8.iter_mut().zip(raw.iter().take(8)) {
            *dst = *src;
        }
        let seq = u64::from_le_bytes(b8);

        let opcode = u16::from_le_bytes([
            raw.get(8).copied().unwrap_or(0),
            raw.get(9).copied().unwrap_or(0),
        ]);
        let payload_len = u16::from_le_bytes([
            raw.get(10).copied().unwrap_or(0),
            raw.get(11).copied().unwrap_or(0),
        ]);
        if usize::from(payload_len) > 112 {
            return Err("ipc_payload_len_overflow");
        }
        let checksum = u32::from_le_bytes([
            raw.get(12).copied().unwrap_or(0),
            raw.get(13).copied().unwrap_or(0),
            raw.get(14).copied().unwrap_or(0),
            raw.get(15).copied().unwrap_or(0),
        ]);
        let mut payload = [0_u8; 112];
        for (dst, src) in payload.iter_mut().zip(raw.iter().skip(16).take(112)) {
            *dst = *src;
        }
        if frame_checksum(seq, opcode, payload_len, &payload) != checksum {
            return Err("ipc_checksum_mismatch");
        }
        if payload
            .get(usize::from(payload_len)..)
            .is_some_and(|rest| rest.iter().any(|&b| b != 0))
        {
            return Err("ipc_trailing_padding_nonzero");
        }
        Ok(Self {
            seq,
            opcode,
            payload_len,
            checksum,
            payload,
        })
    }

    /// Active slice view over the valid prefix of `payload`.
    pub fn active_payload(&self) -> &[u8] {
        let end = usize::from(self.payload_len).min(112);
        self.payload.get(..end).unwrap_or(&[])
    }
}

/// Bounded preallocated FIFO ring buffer tracking drop counts explicitly (never silently discarding).
#[derive(Clone, Debug)]
pub struct FastIpcRing {
    capacity: usize,
    queue: VecDeque<FastIpcFrame>,
    dropped_count: u64,
}

impl FastIpcRing {
    /// Allocates ring buffer with fixed `capacity` (`>= 1`).
    pub fn with_capacity(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            capacity: cap,
            queue: VecDeque::with_capacity(cap),
            dropped_count: 0,
        }
    }

    /// Pushes encoded frame into ring, evicting oldest only while incrementing explicit `dropped_count`.
    pub fn push_frame(&mut self, frame: FastIpcFrame) {
        if self.queue.len() >= self.capacity {
            let _ = self.queue.pop_front();
            self.dropped_count = self.dropped_count.saturating_add(1);
        }
        self.queue.push_back(frame);
    }

    /// Pops oldest frame for delivery.
    pub fn pop_frame(&mut self) -> Option<FastIpcFrame> {
        self.queue.pop_front()
    }

    /// Total frames dropped due to downstream backpressure.
    pub fn dropped_count(&self) -> u64 {
        self.dropped_count
    }

    /// Current buffered frame count.
    pub fn len(&self) -> usize {
        self.queue.len()
    }

    /// True if empty.
    pub fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }
}

/// Fail-closed OS containment policy profile enforced prior to syscall dispatch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContainmentProfile {
    /// Whether outbound sockets are permitted.
    pub allow_network: bool,
    /// Whether child binary execution is permitted.
    pub allow_exec: bool,
    /// Canonical allowed root directory prefixes for filesystem access.
    pub allowed_roots: Vec<String>,
}

impl ContainmentProfile {
    /// Checks whether operation `op` (`fs_read`, `fs_write`, `net`, `exec`) against `target` is permitted.
    pub fn check_access(&self, op: &str, target: &str) -> bool {
        match op {
            "net" => self.allow_network,
            "exec" => self.allow_exec,
            "fs_read" | "fs_write" => {
                let replaced = target.replace('\\', "/");
                if replaced.is_empty() || replaced.contains(':') {
                    return false;
                }
                let leading_slash = replaced.starts_with('/');
                let mut stack: Vec<&str> = Vec::new();
                for seg in replaced.split('/') {
                    if seg.is_empty() || seg == "." {
                        continue;
                    }
                    if seg == ".." {
                        return false;
                    }
                    stack.push(seg);
                }
                let norm = if leading_slash {
                    format!("/{}", stack.join("/"))
                } else {
                    stack.join("/")
                };
                self.allowed_roots.iter().any(|root| {
                    let r_rep = root.replace('\\', "/");
                    let r_lead = r_rep.starts_with('/');
                    let mut r_stack: Vec<&str> = Vec::new();
                    for seg in r_rep.split('/') {
                        if seg.is_empty() || seg == "." {
                            continue;
                        }
                        if seg == ".." {
                            return false;
                        }
                        r_stack.push(seg);
                    }
                    if r_stack.is_empty() {
                        return false;
                    }
                    let trimmed = if r_lead {
                        format!("/{}", r_stack.join("/"))
                    } else {
                        r_stack.join("/")
                    };
                    norm == trimmed || norm.starts_with(&format!("{trimmed}/"))
                })
            }
            _ => false,
        }
    }
}
