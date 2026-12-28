//! Zero-alloc FNV-1a hashing, fixed-width hex codecs, and UTF-8 truncation helpers.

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

/// Strictly decode exactly 64 hex ASCII chars into a 32-byte digest buffer.
#[inline]
pub const fn try_decode_hex_32(hex: &str) -> Option<[u8; 32]> {
    let mut out = [0u8; 32];
    let bytes = hex.as_bytes();
    if bytes.len() != 64 {
        return None;
    }
    let mut i = 0;
    while i < 32 {
        let hi = hex_nibble(bytes[i * 2]);
        let lo = hex_nibble(bytes[i * 2 + 1]);
        if let (Some(h), Some(l)) = (hi, lo) {
            out[i] = (h << 4) | l;
        } else {
            return None;
        }
        i += 1;
    }
    Some(out)
}

/// Decode up to 64 hex ASCII chars into a 32-byte digest buffer without allocation.
#[inline]
#[must_use]
pub fn decode_hex_32(hex: &str) -> [u8; 32] {
    let trimmed = hex.trim();
    if let Some(strict) = try_decode_hex_32(trimmed) {
        return strict;
    }
    let mut out = [0u8; 32];
    let bytes = trimmed.as_bytes();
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

/// Encode a 32-byte digest or binary ITC clock buffer into 64 lowercase ASCII hex bytes without allocation.
#[inline]
#[must_use]
pub const fn encode_hex_32_ascii(bytes: &[u8; 32]) -> [u8; 64] {
    const LUT: &[u8; 16] = b"0123456789abcdef";
    let mut out = [0u8; 64];
    let mut i = 0;
    while i < 32 {
        let b = bytes[i];
        out[i * 2] = LUT[(b >> 4) as usize];
        out[i * 2 + 1] = LUT[(b & 0x0f) as usize];
        i += 1;
    }
    out
}

/// Format a 32-byte binary buffer (such as `PassportLifecyclePayload::itc_pair_bytes`) as a 64-char hex string.
#[inline]
#[must_use]
pub fn encode_hex_32(bytes: &[u8; 32]) -> String {
    let ascii = encode_hex_32_ascii(bytes);
    String::from_utf8_lossy(&ascii).into_owned()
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
