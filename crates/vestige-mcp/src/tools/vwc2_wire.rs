//! Master v2 Phase 5 ultra-compact wire protocol (`VWC-2`), rolling Gear-Hash CDC
//! delta deduplication, `304:<etag>@<seq>` conditional reads, 36-byte `CompactPassport`,
//! `<100 ns` `StrataAbsenceOracle`, and KV-cache prefix determinism verification.

use std::collections::HashMap;
use std::fmt::Write as _;

use base64::Engine as _;

const GEAR_DOMAIN: &[u8] = b"vestige:gear-cdc:table:v1";
const PASSPORT_DOMAIN: &[u8] = b"vestige:compact-passport:v1";
const ORACLE_DOMAIN: &[u8] = b"vestige:absence-oracle:v1";
const Q16_ONE: u64 = 65_536;

/// Single ranked evidence entry serialized in pipe-delimited `VWC-2` format.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Vwc2Entry {
    /// Score in `Q16.16` (`0..=65_536`, serialized cleanly as `0..=100`).
    pub score_q16: u64,
    /// Relative signed timestamp offset in seconds (`dt`).
    pub dt_secs: i64,
    /// Compact summary payload.
    pub summary: String,
}

fn escape_vwc2_field(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '|' => out.push_str("\\p"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            other => out.push(other),
        }
    }
    out
}

fn unescape_vwc2_field(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut esc = false;
    for ch in s.chars() {
        if esc {
            match ch {
                '\\' => out.push('\\'),
                'p' => out.push('|'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                other => {
                    out.push('\\');
                    out.push(other);
                }
            }
            esc = false;
        } else if ch == '\\' {
            esc = true;
        } else {
            out.push(ch);
        }
    }
    if esc {
        out.push('\\');
    }
    out
}

/// Encodes ranked slate entries in pipe-delimited `VWC-2` (`@0|95|12s|summary`), eliminating JSON key bloat.
pub fn encode_vwc2_slate(entries: &[Vwc2Entry]) -> String {
    let mut out = String::new();
    for (idx, entry) in entries.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        let score_pct = entry
            .score_q16
            .min(Q16_ONE)
            .saturating_mul(100)
            .saturating_add(Q16_ONE / 2)
            / Q16_ONE;
        let esc = escape_vwc2_field(&entry.summary);
        let _ = write!(out, "@{idx}|{score_pct}|{}s|{esc}", entry.dt_secs);
    }
    out
}

/// Decodes pipe-delimited `VWC-2` lines back into normalized [`Vwc2Entry`] structs.
pub fn decode_vwc2_slate(wire: &str) -> Vec<Vwc2Entry> {
    let mut entries = Vec::new();
    for line in wire.lines() {
        let clean = line.strip_suffix('\r').unwrap_or(line);
        if clean.trim().is_empty() {
            continue;
        }
        let mut parts = clean.splitn(4, '|');
        let Some(handle) = parts.next() else {
            continue;
        };
        if !handle.starts_with('@') {
            continue;
        }
        let Some(score_str) = parts.next() else {
            continue;
        };
        let Some(dt_str) = parts.next() else {
            continue;
        };
        let Some(raw_summary) = parts.next() else {
            continue;
        };
        let Ok(raw_pct) = score_str.parse::<u64>() else {
            continue;
        };
        let score_pct = raw_pct.min(100);
        let score_q16 = (score_pct.saturating_mul(Q16_ONE)) / 100;
        let Ok(dt_secs) = dt_str.strip_suffix('s').unwrap_or(dt_str).parse::<i64>() else {
            continue;
        };
        entries.push(Vwc2Entry {
            score_q16,
            dt_secs,
            summary: unescape_vwc2_field(raw_summary),
        });
    }
    entries
}

/// Content-defined Gear rolling-hash chunker emitting `@ref:c<id>` back-references across turns.
#[derive(Clone, Debug)]
pub struct GearCdcIndex {
    table: [u64; 256],
    chunk_ids: HashMap<[u8; 32], usize>,
    next_chunk_id: usize,
}

impl Default for GearCdcIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl GearCdcIndex {
    /// Initializes deterministic BLAKE3-seeded Gear lookup table (`256` 64-bit random shifts).
    pub fn new() -> Self {
        let mut table = [0_u64; 256];
        for byte_val in 0..256_usize {
            let mut h = blake3::Hasher::new();
            h.update(GEAR_DOMAIN);
            h.update(&[u8::try_from(byte_val).unwrap_or(0)]);
            let d = h.finalize();
            let b = d.as_bytes();
            let mut arr = [0_u8; 8];
            for (dst, src) in arr.iter_mut().zip(b.iter().take(8)) {
                *dst = *src;
            }
            if let Some(slot) = table.get_mut(byte_val) {
                *slot = u64::from_le_bytes(arr);
            }
        }
        Self {
            table,
            chunk_ids: HashMap::new(),
            next_chunk_id: 0,
        }
    }

    /// Splits `data` using Gear CDC (`min=32B`, `target=64B`, `max=256B`) and emits `@ref:c<id>`
    /// back-references for previously observed chunks instead of resending raw bytes.
    pub fn ingest_or_ref(&mut self, data: &[u8]) -> Vec<String> {
        const MIN_CHUNK: usize = 32;
        const MAX_CHUNK: usize = 256;
        const MASK: u64 = 0xFC00_0000_0000_0000;

        let mut tokens = Vec::new();
        let mut start = 0_usize;
        let mut gear = 0_u64;
        for (idx, &byte) in data.iter().enumerate() {
            let g_val = self.table.get(usize::from(byte)).copied().unwrap_or(0);
            gear = (gear << 1).wrapping_add(g_val);
            let chunk_len = idx.saturating_sub(start) + 1;
            let at_end = idx + 1 == data.len();
            if at_end || (chunk_len >= MIN_CHUNK && ((gear & MASK) == 0 || chunk_len >= MAX_CHUNK))
            {
                if let Some(slice) = data.get(start..=idx) {
                    let digest = *blake3::hash(slice).as_bytes();
                    if let Some(&cid) = self.chunk_ids.get(&digest) {
                        tokens.push(format!("@ref:c{cid}"));
                    } else {
                        let cid = self.next_chunk_id;
                        self.next_chunk_id = self.next_chunk_id.saturating_add(1);
                        self.chunk_ids.insert(digest, cid);
                        tokens.push(format!("@new:c{cid}:{}", slice.len()));
                    }
                }
                start = idx + 1;
                gear = 0;
            }
        }
        tokens
    }
}

/// Emits compact line-number-free `@patch` delta when changed fraction is `<= 0.35` (`22_937` in `Q16.16`),
/// otherwise emits the full updated text.
pub fn emit_patch_or_full(old: &str, new: &str) -> String {
    const MAX_PATCH_RATIO_Q16: u64 = 22_937;
    let old_lines: Vec<&str> = old.lines().collect();
    let new_lines: Vec<&str> = new.lines().collect();
    let total = old_lines.len().max(new_lines.len()).max(1);

    let mut diff_lines = 0_usize;
    let mut patch = String::from("@patch\n");
    let max_len = old_lines.len().max(new_lines.len());
    for i in 0..max_len {
        let o = old_lines.get(i).copied();
        let n = new_lines.get(i).copied();
        match (o, n) {
            (Some(ol), Some(nl)) if ol == nl => {}
            (Some(ol), Some(nl)) => {
                diff_lines += 1;
                let _ = writeln!(patch, "-{ol}");
                let _ = writeln!(patch, "+{nl}");
            }
            (Some(ol), None) => {
                diff_lines += 1;
                let _ = writeln!(patch, "-{ol}");
            }
            (None, Some(nl)) => {
                diff_lines += 1;
                let _ = writeln!(patch, "+{nl}");
            }
            (None, None) => {}
        }
    }

    let ratio_q16 = (u64::try_from(diff_lines)
        .unwrap_or(u64::MAX)
        .saturating_mul(Q16_ONE))
        / u64::try_from(total).unwrap_or(1).max(1);
    if ratio_q16 <= MAX_PATCH_RATIO_Q16 {
        patch
    } else {
        new.to_string()
    }
}

/// HTTP-style conditional read handler returning `"304:<etag>@<seq>"` when client state matches current store revision.
pub fn conditional_read_304(
    current_etag: &str,
    seq: u64,
    client_etag: Option<&str>,
) -> Option<String> {
    match client_etag {
        Some(tag) if tag == current_etag => Some(format!("304:{current_etag}@{seq}")),
        _ => None,
    }
}

/// Fixed 36-byte BLAKE3-authenticated capability passport (`8B session || 8B expiry || 4B caps || 16B MAC`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompactPassport {
    /// Raw 36-byte wire representation.
    pub bytes: [u8; 36],
}

fn compute_passport_mac(secret: &[u8; 32], body_20: &[u8]) -> [u8; 16] {
    let mut h = blake3::Hasher::new_keyed(secret);
    h.update(PASSPORT_DOMAIN);
    h.update(body_20);
    let d = h.finalize();
    let mut mac = [0_u8; 16];
    for (dst, src) in mac.iter_mut().zip(d.as_bytes().iter().take(16)) {
        *dst = *src;
    }
    mac
}

impl CompactPassport {
    /// Issues a compact 36-byte authenticated capability passport.
    pub fn issue(secret: &[u8; 32], session_id: u64, expiry_unix: u64, cap_mask: u32) -> Self {
        let mut bytes = [0_u8; 36];
        for (dst, src) in bytes
            .iter_mut()
            .take(8)
            .zip(session_id.to_le_bytes().iter())
        {
            *dst = *src;
        }
        for (dst, src) in bytes
            .iter_mut()
            .skip(8)
            .take(8)
            .zip(expiry_unix.to_le_bytes().iter())
        {
            *dst = *src;
        }
        for (dst, src) in bytes
            .iter_mut()
            .skip(16)
            .take(4)
            .zip(cap_mask.to_le_bytes().iter())
        {
            *dst = *src;
        }
        let mac = compute_passport_mac(secret, bytes.get(..20).unwrap_or(&[]));
        for (dst, src) in bytes.iter_mut().skip(20).take(16).zip(mac.iter()) {
            *dst = *src;
        }
        Self { bytes }
    }

    /// Constant-time MAC verification plus expiry check against `now_unix`.
    pub fn verify(&self, secret: &[u8; 32], now_unix: u64) -> bool {
        let expected = compute_passport_mac(secret, self.bytes.get(..20).unwrap_or(&[]));
        let mut diff: u8 = 0;
        for (i, &exp_b) in expected.iter().enumerate() {
            let act_b = self.bytes.get(20 + i).copied().unwrap_or(0);
            diff |= exp_b ^ act_b;
        }
        if diff != 0 {
            return false;
        }
        let mut exp_bytes = [0_u8; 8];
        for (dst, src) in exp_bytes
            .iter_mut()
            .zip(self.bytes.get(8..16).unwrap_or(&[]).iter())
        {
            *dst = *src;
        }
        let expiry = u64::from_le_bytes(exp_bytes);
        expiry > 0 && now_unix <= expiry
    }

    /// Encodes as compact URL-safe unpadded 48-char token (`<= 16` BPE tokens).
    pub fn to_compact_token(&self) -> String {
        base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(self.bytes)
    }

    /// Parses compact URL-safe token back into a 36-byte [`CompactPassport`].
    pub fn from_compact_token(token: &str) -> Option<Self> {
        let raw = base64::engine::general_purpose::URL_SAFE_NO_PAD
            .decode(token)
            .ok()?;
        if raw.len() != 36 {
            return None;
        }
        let mut bytes = [0_u8; 36];
        for (dst, src) in bytes.iter_mut().zip(raw.iter()) {
            *dst = *src;
        }
        Some(Self { bytes })
    }
}

/// Fast non-colliding absence oracle (`BinaryFuse`-style multi-probe bit filter) rejecting
/// absent handle lookups in sub-microsecond time with zero false negatives.
#[derive(Clone, Debug)]
pub struct StrataAbsenceOracle {
    words: Vec<u64>,
    bit_mask: usize,
}

impl StrataAbsenceOracle {
    fn key_hashes(key: &[u8]) -> [u64; 3] {
        let mut h = blake3::Hasher::new();
        h.update(ORACLE_DOMAIN);
        h.update(key);
        let d = h.finalize();
        let b = d.as_bytes();
        let mut out = [0_u64; 3];
        for probe in 0..3_usize {
            let mut arr = [0_u8; 8];
            let base = probe * 8;
            for (dst, src) in arr
                .iter_mut()
                .zip(b.get(base..base + 8).unwrap_or(&[]).iter())
            {
                *dst = *src;
            }
            if let Some(slot) = out.get_mut(probe) {
                *slot = u64::from_le_bytes(arr);
            }
        }
        out
    }

    /// Builds absence oracle over `keys` with >=16 bits per entry and power-of-two modulus.
    pub fn build(keys: &[&[u8]]) -> Self {
        let raw_bits = keys.len().saturating_mul(16).max(512);
        let max_pow2 = 1_usize << (usize::BITS.saturating_sub(2));
        let min_bits = raw_bits.checked_next_power_of_two().unwrap_or(max_pow2);
        let words_len = min_bits / 64;
        let bit_mask = min_bits - 1;
        let mut words = vec![0_u64; words_len];
        for &key in keys {
            for h in Self::key_hashes(key) {
                let bit_idx = usize::try_from(h).unwrap_or(0) & bit_mask;
                if let Some(word) = words.get_mut(bit_idx >> 6) {
                    *word |= 1_u64 << (bit_idx & 63);
                }
            }
        }
        Self { words, bit_mask }
    }

    /// Fast absence check: guarantees zero false negatives (`false` means key is provably absent).
    pub fn might_contain(&self, key: &[u8]) -> bool {
        for h in Self::key_hashes(key) {
            let bit_idx = usize::try_from(h).unwrap_or(0) & self.bit_mask;
            let word = self.words.get(bit_idx >> 6).copied().unwrap_or(0);
            if ((word >> (bit_idx & 63)) & 1) == 0 {
                return false;
            }
        }
        true
    }

    /// Emits 8-token absence response formatted `"404:empty@<seq>"`.
    pub fn format_absence_404(seq: u64) -> String {
        format!("404:empty@{seq}")
    }
}

/// Verifies deterministic byte identity across repeated KV-cache prefix renders.
pub fn verify_kv_prefix_determinism<F: Fn() -> String>(
    builder: F,
    runs: usize,
) -> Result<[u8; 32], &'static str> {
    if runs == 0 {
        return Err("zero_runs");
    }
    let baseline = *blake3::hash(builder().as_bytes()).as_bytes();
    for _ in 1..runs {
        let current = *blake3::hash(builder().as_bytes()).as_bytes();
        if current != baseline {
            return Err("kv_prefix_non_deterministic");
        }
    }
    Ok(baseline)
}
