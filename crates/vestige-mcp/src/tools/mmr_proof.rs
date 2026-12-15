//! Native BLAKE3 Merkle Mountain Range (MMR), `VerifiedTip` incremental cache,
//! RFC 8785 JCS DSSE + C2SP `signed-note` v1.1.0 verification, UUIDv7 receipt IDs,
//! cycle-guarded supersession resolution, and token-boundary keyed-BLAKE3 redaction
//! (Phase P3 / Module 3C).

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use base64::Engine as _;
use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Leaf domain separator (`0x00`) preventing second-preimage attacks against interior nodes.
const MMR_LEAF_DOMAIN: u8 = 0x00;
/// Interior merge domain separator (`0x01`).
const MMR_NODE_DOMAIN: u8 = 0x01;
/// Hard cycle/depth cap for supersession chain resolution.
pub const MAX_SUPERSESSION_HOPS: usize = 64;
/// DSSE payload type for Vestige proof statements.
pub const DSSE_PAYLOAD_TYPE: &str = "application/vnd.in-toto+json";

// ============================================================================
// 1. NATIVE BLAKE3 MERKLE MOUNTAIN RANGE (MMR)
// ============================================================================

#[must_use]
fn hash_leaf(data: &[u8]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(&[MMR_LEAF_DOMAIN]);
    h.update(data);
    *h.finalize().as_bytes()
}

#[must_use]
fn hash_merge(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(&[MMR_NODE_DOMAIN]);
    h.update(left);
    h.update(right);
    *h.finalize().as_bytes()
}

/// One sibling step in a BLAKE3 MMR inclusion proof.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MmrProofStep {
    pub sibling_hex: String,
    /// `true` if `sibling` sits on the right of the running hash.
    pub sibling_is_right: bool,
}

/// Complete inclusion proof for leaf `leaf_index` in an MMR of `leaf_count` leaves.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MmrInclusionProof {
    pub leaf_index: u64,
    pub leaf_count: u64,
    pub leaf_hash_hex: String,
    pub mountain_steps: Vec<MmrProofStep>,
    /// Peaks to the left of the leaf's mountain (highest to lowest).
    pub left_peaks_hex: Vec<String>,
    /// Peaks to the right of the leaf's mountain (highest to lowest).
    pub right_peaks_hex: Vec<String>,
    pub root_hex: String,
}

/// Append-only native BLAKE3 Merkle Mountain Range with domain separation (`0x00` / `0x01`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Blake3Mmr {
    /// Stored leaf hashes for deterministic inclusion proof generation.
    leaves: Vec<[u8; 32]>,
    /// Current mountain peaks `(height, hash)` ordered strictly descending by height.
    peaks: Vec<(u32, [u8; 32])>,
}

impl Blake3Mmr {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn leaf_count(&self) -> u64 {
        self.leaves.len() as u64
    }

    /// Append a raw leaf payload (`0x00 || data`), merging equal-height peaks with `0x01`.
    pub fn append(&mut self, data: &[u8]) -> [u8; 32] {
        let leaf = hash_leaf(data);
        self.append_hash(leaf);
        leaf
    }

    /// Append a pre-hashed leaf digest.
    pub fn append_hash(&mut self, leaf_hash: [u8; 32]) {
        self.leaves.push(leaf_hash);
        let mut cur_height = 0u32;
        let mut cur_hash = leaf_hash;
        while let Some(&(top_h, top_hash)) = self.peaks.last() {
            if top_h != cur_height {
                break;
            }
            self.peaks.pop();
            cur_hash = hash_merge(&top_hash, &cur_hash);
            cur_height += 1;
        }
        self.peaks.push((cur_height, cur_hash));
    }

    /// Bag all mountain peaks right-to-left into a single 32-byte BLAKE3 MMR root.
    #[must_use]
    pub fn root(&self) -> [u8; 32] {
        let mut iter = self.peaks.iter().rev();
        let Some(&(_, first)) = iter.next() else {
            return [0u8; 32];
        };
        iter.fold(first, |acc, &(_, peak)| hash_merge(&peak, &acc))
    }

    #[must_use]
    pub fn root_hex(&self) -> String {
        hex_encode(&self.root())
    }

    #[must_use]
    pub fn peaks_hex(&self) -> Vec<(u32, String)> {
        self.peaks
            .iter()
            .map(|(h, hash)| (*h, hex_encode(hash)))
            .collect()
    }

    /// Generate a self-contained inclusion proof for 0-based `leaf_index`.
    #[must_use]
    pub fn inclusion_proof(&self, leaf_index: u64) -> Option<MmrInclusionProof> {
        let idx = usize::try_from(leaf_index).ok()?;
        let total = self.leaves.len();
        if idx >= total {
            return None;
        }

        // Partition `total` leaves into descending power-of-two mountains.
        let mut offset = 0usize;
        let mut mountain_ranges: Vec<(usize, usize)> = Vec::new();
        for &(height, _) in &self.peaks {
            let size = 1usize.checked_shl(height)?;
            mountain_ranges.push((offset, offset + size));
            offset += size;
        }

        let target_m = mountain_ranges
            .iter()
            .position(|&(lo, hi)| idx >= lo && idx < hi)?;
        let (m_lo, m_hi) = *mountain_ranges.get(target_m)?;
        let mut level: Vec<[u8; 32]> = self.leaves.get(m_lo..m_hi)?.to_vec();
        let mut pos = idx - m_lo;
        let leaf_hash = *level.get(pos)?;
        let mut steps = Vec::new();

        while level.len() > 1 {
            let is_left = pos.is_multiple_of(2);
            let sib_pos = if is_left { pos + 1 } else { pos - 1 };
            let sib_hash = *level.get(sib_pos)?;
            steps.push(MmrProofStep {
                sibling_hex: hex_encode(&sib_hash),
                sibling_is_right: is_left,
            });
            let mut next_level = Vec::with_capacity(level.len() / 2);
            let (pairs, _) = level.as_chunks::<2>();
            for [l, r] in pairs {
                next_level.push(hash_merge(l, r));
            }
            level = next_level;
            pos /= 2;
        }

        let left_peaks_hex = self
            .peaks
            .get(..target_m)
            .unwrap_or(&[])
            .iter()
            .map(|(_, h)| hex_encode(h))
            .collect();
        let right_peaks_hex = self
            .peaks
            .get(target_m + 1..)
            .unwrap_or(&[])
            .iter()
            .map(|(_, h)| hex_encode(h))
            .collect();

        Some(MmrInclusionProof {
            leaf_index,
            leaf_count: total as u64,
            leaf_hash_hex: hex_encode(&leaf_hash),
            mountain_steps: steps,
            left_peaks_hex,
            right_peaks_hex,
            root_hex: self.root_hex(),
        })
    }

    /// Deterministically verify an inclusion proof against raw leaf bytes.
    #[must_use]
    pub fn verify_inclusion(data: &[u8], proof: &MmrInclusionProof) -> bool {
        let leaf = hash_leaf(data);
        if hex_encode(&leaf) != proof.leaf_hash_hex {
            return false;
        }
        let mut cur = leaf;
        for step in &proof.mountain_steps {
            let Some(sib) = hex_decode_32(&step.sibling_hex) else {
                return false;
            };
            cur = if step.sibling_is_right {
                hash_merge(&cur, &sib)
            } else {
                hash_merge(&sib, &cur)
            };
        }
        // Bag right peaks right-to-left, then current mountain peak, then left peaks right-to-left.
        let mut peaks: Vec<[u8; 32]> = Vec::new();
        for p in &proof.left_peaks_hex {
            let Some(h) = hex_decode_32(p) else {
                return false;
            };
            peaks.push(h);
        }
        peaks.push(cur);
        for p in &proof.right_peaks_hex {
            let Some(h) = hex_decode_32(p) else {
                return false;
            };
            peaks.push(h);
        }
        let mut iter = peaks.into_iter().rev();
        let Some(first) = iter.next() else {
            return false;
        };
        let bagged = iter.fold(first, |acc, peak| hash_merge(&peak, &acc));
        hex_encode(&bagged) == proof.root_hex
    }
}

// ============================================================================
// 2. VERIFIED TIP INCREMENTAL CACHE
// ============================================================================

/// Cached incremental verification tip stored at `.vestige/proof/verified-tip.json`
/// so repeated `prove` / `verify` calls process only delta frames (`seq > last_verified_seq`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifiedTip {
    pub schema_version: u32,
    pub last_verified_seq: u64,
    pub leaf_count: u64,
    pub mmr_root_hex: String,
    pub peaks: Vec<(u32, String)>,
    pub updated_at_ms: i64,
}

impl VerifiedTip {
    pub const SCHEMA_VERSION: u32 = 1;

    #[must_use]
    pub fn from_mmr(mmr: &Blake3Mmr, last_verified_seq: u64, now_ms: i64) -> Self {
        Self {
            schema_version: Self::SCHEMA_VERSION,
            last_verified_seq,
            leaf_count: mmr.leaf_count(),
            mmr_root_hex: mmr.root_hex(),
            peaks: mmr.peaks_hex(),
            updated_at_ms: now_ms,
        }
    }

    pub fn load(proof_dir: &Path) -> Option<Self> {
        let path = proof_dir.join("verified-tip.json");
        let bytes = std::fs::read(path).ok()?;
        let tip: Self = serde_json::from_slice(&bytes).ok()?;
        (tip.schema_version == Self::SCHEMA_VERSION).then_some(tip)
    }

    pub fn save_atomic(&self, proof_dir: &Path) -> Result<(), String> {
        use std::io::Write as _;
        std::fs::create_dir_all(proof_dir)
            .map_err(|e| format!("cannot create proof dir {}: {e}", proof_dir.display()))?;
        let target = proof_dir.join("verified-tip.json");
        let json = serde_json::to_vec_pretty(self)
            .map_err(|e| format!("cannot encode VerifiedTip: {e}"))?;
        let mut tmp = tempfile::NamedTempFile::new_in(proof_dir)
            .map_err(|e| format!("cannot create temp VerifiedTip: {e}"))?;
        tmp.as_file_mut()
            .write_all(&json)
            .map_err(|e| format!("cannot write VerifiedTip: {e}"))?;
        tmp.as_file_mut()
            .sync_all()
            .map_err(|e| format!("cannot sync VerifiedTip: {e}"))?;
        tmp.persist(&target)
            .map_err(|e| format!("cannot persist VerifiedTip: {}", e.error))?;
        Ok(())
    }

    /// Incrementally advance an existing `VerifiedTip` over only the delta frames
    /// with `seq > self.last_verified_seq` in $O(\Delta)$ time.
    pub fn advance_delta(
        &self,
        delta_frames: &[(u64, &[u8])],
        now_ms: i64,
    ) -> Result<Self, String> {
        let mut peaks: Vec<(u32, [u8; 32])> = Vec::with_capacity(self.peaks.len());
        for (h, hex) in &self.peaks {
            let hash =
                hex_decode_32(hex).ok_or_else(|| "corrupt peak hash in VerifiedTip".to_string())?;
            peaks.push((*h, hash));
        }
        let mut last_seq = self.last_verified_seq;
        let mut count = self.leaf_count;
        for &(seq, bytes) in delta_frames {
            if seq <= last_seq {
                continue;
            }
            let mut cur_height = 0u32;
            let mut cur_hash = hash_leaf(bytes);
            while let Some(&(top_h, top_hash)) = peaks.last() {
                if top_h != cur_height {
                    break;
                }
                peaks.pop();
                cur_hash = hash_merge(&top_hash, &cur_hash);
                cur_height += 1;
            }
            peaks.push((cur_height, cur_hash));
            last_seq = seq;
            count = count.saturating_add(1);
        }
        let root = {
            let mut iter = peaks.iter().rev();
            iter.next().map_or([0u8; 32], |&(_, first)| {
                iter.fold(first, |acc, &(_, peak)| hash_merge(&peak, &acc))
            })
        };
        Ok(Self {
            schema_version: Self::SCHEMA_VERSION,
            last_verified_seq: last_seq,
            leaf_count: count,
            mmr_root_hex: hex_encode(&root),
            peaks: peaks
                .into_iter()
                .map(|(h, d)| (h, hex_encode(&d)))
                .collect(),
            updated_at_ms: now_ms,
        })
    }
}

// ============================================================================
// 3. RFC 8785 JCS DSSE + C2SP SIGNED-NOTE V1.1.0 (`verify_strict`)
// ============================================================================

/// DSSE Pre-Authentication Encoding (PAE) per spec:
/// `"DSSEv1 " + SP + LEN(type) + SP + type + SP + LEN(body) + SP + body`.
#[must_use]
pub fn dsse_pae(payload_type: &str, payload: &[u8]) -> Vec<u8> {
    let header = format!(
        "DSSEv1 {} {} {} ",
        payload_type.len(),
        payload_type,
        payload.len()
    );
    let mut out = Vec::with_capacity(header.len() + payload.len());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(payload);
    out
}

/// Canonical RFC 8785 JCS DSSE envelope signed with Ed25519.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JcsDsseEnvelope {
    pub payload_type: String,
    pub payload_b64: String,
    pub key_id: String,
    pub signature_b64: String,
}

/// Sign a JSON statement using RFC 8785 JSON Canonicalization Scheme (JCS) + DSSE PAE + Ed25519.
pub fn sign_jcs_dsse(
    statement: &Value,
    signing_key: &SigningKey,
    key_id: &str,
) -> Result<JcsDsseEnvelope, String> {
    let canonical = serde_json_canonicalizer::to_vec(statement)
        .map_err(|e| format!("RFC 8785 JCS canonicalization failed: {e}"))?;
    let pae = dsse_pae(DSSE_PAYLOAD_TYPE, &canonical);
    let sig = signing_key.sign(&pae);
    Ok(JcsDsseEnvelope {
        payload_type: DSSE_PAYLOAD_TYPE.to_string(),
        payload_b64: base64::engine::general_purpose::STANDARD.encode(&canonical),
        key_id: key_id.to_string(),
        signature_b64: base64::engine::general_purpose::STANDARD.encode(sig.to_bytes()),
    })
}

/// Verify a JCS DSSE envelope using `ed25519_dalek::VerifyingKey::verify_strict`
/// (rejecting non-canonical / malleable signatures!).
pub fn verify_jcs_dsse_strict(
    envelope: &JcsDsseEnvelope,
    verifying_key: &VerifyingKey,
) -> Result<Vec<u8>, String> {
    let payload = base64::engine::general_purpose::STANDARD
        .decode(&envelope.payload_b64)
        .map_err(|e| format!("invalid DSSE payload base64: {e}"))?;
    let sig_bytes = base64::engine::general_purpose::STANDARD
        .decode(&envelope.signature_b64)
        .map_err(|e| format!("invalid DSSE signature base64: {e}"))?;
    let sig_arr: [u8; 64] = sig_bytes
        .try_into()
        .map_err(|_| "DSSE signature must be exactly 64 bytes".to_string())?;
    let sig = Signature::from_bytes(&sig_arr);
    let pae = dsse_pae(&envelope.payload_type, &payload);
    verifying_key
        .verify_strict(&pae, &sig)
        .map_err(|e| format!("strict Ed25519 DSSE verification failed: {e}"))?;
    Ok(payload)
}

/// Format a deterministic C2SP `signed-note` v1.1.0 artifact signing `note_body`
/// (must end with `\n`) using `ed25519-dalek` and a 4-byte BLAKE3 key hash prefix.
pub fn format_c2sp_signed_note(
    signer_name: &str,
    note_body: &str,
    signing_key: &SigningKey,
) -> Result<String, String> {
    if signer_name.is_empty() || signer_name.chars().any(|c| c.is_whitespace() || c == '+') {
        return Err("C2SP signer_name must be non-empty without whitespace or '+'".to_string());
    }
    let body = if note_body.ends_with('\n') {
        note_body.to_string()
    } else {
        format!("{note_body}\n")
    };
    let vk = signing_key.verifying_key();
    let key_hash = blake3::hash(vk.as_bytes());
    let sig = signing_key.sign(body.as_bytes());
    let mut sig_blob = [0u8; 68];
    if let Some(prefix) = sig_blob.get_mut(..4) {
        prefix.copy_from_slice(key_hash.as_bytes().get(..4).unwrap_or(&[0u8; 4]));
    }
    if let Some(rest) = sig_blob.get_mut(4..) {
        rest.copy_from_slice(&sig.to_bytes());
    }
    let sig_b64 = base64::engine::general_purpose::STANDARD.encode(sig_blob);
    Ok(format!("{body}\n\u{2014} {signer_name} {sig_b64}\n"))
}

/// Verify a C2SP `signed-note` v1.1.0 artifact using `ed25519_dalek::VerifyingKey::verify_strict`.
/// Returns the verified note body on success.
pub fn verify_c2sp_signed_note_strict(
    signed_note: &str,
    expected_signer: &str,
    verifying_key: &VerifyingKey,
) -> Result<String, String> {
    let sep = "\n\n\u{2014} ";
    let (body_no_nl, sig_section) = signed_note
        .split_once(sep)
        .ok_or_else(|| "invalid C2SP signed-note: missing signature separator".to_string())?;
    let body = format!("{body_no_nl}\n");
    let expected_key_prefix = *blake3::hash(verifying_key.as_bytes()).as_bytes();

    for raw_line in sig_section.lines() {
        let line = raw_line.trim_start_matches("\u{2014} ").trim();
        let Some((signer, sig_b64)) = line.split_once(' ') else {
            continue;
        };
        if signer != expected_signer {
            continue;
        }
        let decoded = base64::engine::general_purpose::STANDARD
            .decode(sig_b64.trim())
            .map_err(|e| format!("invalid C2SP signature base64: {e}"))?;
        if decoded.len() != 68 {
            return Err(
                "C2SP signature blob must be 68 bytes (4-byte key id + 64-byte sig)".into(),
            );
        }
        if decoded.get(..4) != expected_key_prefix.get(..4) {
            return Err("C2SP signature key-id prefix mismatch".into());
        }
        let sig_arr: [u8; 64] = decoded
            .get(4..)
            .unwrap_or(&[])
            .try_into()
            .map_err(|_| "invalid Ed25519 signature slice".to_string())?;
        let sig = Signature::from_bytes(&sig_arr);
        verifying_key
            .verify_strict(body.as_bytes(), &sig)
            .map_err(|e| format!("strict C2SP Ed25519 signature verification failed: {e}"))?;
        return Ok(body);
    }

    Err(format!(
        "no valid C2SP signature found for signer '{expected_signer}'"
    ))
}

// ============================================================================
// 4. UUIDV7 RECEIPT IDS, CYCLE-GUARDED RESOLUTION & TOKEN-BOUNDARY REDACTION
// ============================================================================

/// Mint a chronologically sortable UUIDv7 receipt identifier (`rcpt_<uuidv7>`).
#[must_use]
pub fn new_receipt_id_v7() -> String {
    format!("rcpt_{}", uuid::Uuid::now_v7())
}

/// Cycle-guarded supersession chain resolver (guards against arbitrary cycles and caps hops
/// at `MAX_SUPERSESSION_HOPS = 64`). Returns `(terminal_id, cycle_detected)`.
#[must_use]
pub fn resolve_active_node(
    start_id: &str,
    supersession: &BTreeMap<String, String>,
) -> (String, bool) {
    let mut visited: BTreeSet<&str> = BTreeSet::new();
    let mut current = start_id;
    visited.insert(current);
    for _ in 0..MAX_SUPERSESSION_HOPS {
        let Some(next) = supersession.get(current).map(String::as_str) else {
            return (current.to_string(), false);
        };
        if !visited.insert(next) {
            return (current.to_string(), true);
        }
        current = next;
    }
    (current.to_string(), true)
}

/// Token-boundary keyed-BLAKE3 redactor for `mem-<16 hex>` memory identifiers.
/// Replaces matching IDs ONLY when bounded by non-identifier characters, producing
/// deterministic `mem-redacted-<12hex>` pseudonyms that preserve referential equality
/// within the same key without leaking raw memory handles or mangling substrings.
#[must_use]
pub fn redact_memory_ids(text: &str, key: &[u8; 32]) -> String {
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;

    let is_ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b'-';

    while i < bytes.len() {
        // Match `mem-` followed by exactly 16 lowercase/uppercase ASCII hex chars at token boundaries.
        let at_start_boundary = i == 0 || !bytes.get(i - 1).is_some_and(|&b| is_ident(b));
        if at_start_boundary
            && bytes.get(i..i + 4) == Some(b"mem-")
            && let Some(hex_part) = bytes.get(i + 4..i + 20)
            && hex_part.iter().all(u8::is_ascii_hexdigit)
            && !bytes.get(i + 20).is_some_and(|&b| is_ident(b))
        {
            let raw_id = &text[i..i + 20];
            let digest = blake3::keyed_hash(key, raw_id.as_bytes());
            let pseudo = hex_encode(digest.as_bytes());
            let short = pseudo.get(..12).unwrap_or(&pseudo);
            out.push_str("mem-redacted-");
            out.push_str(short);
            i += 20;
            continue;
        }
        if let Some(ch) = text.get(i..).and_then(|s| s.chars().next()) {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }

    out
}

#[must_use]
fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(char::from(
            HEX.get(usize::from(b >> 4)).copied().unwrap_or(b'0'),
        ));
        out.push(char::from(
            HEX.get(usize::from(b & 0x0F)).copied().unwrap_or(b'0'),
        ));
    }
    out
}

#[must_use]
fn hex_decode_32(hex: &str) -> Option<[u8; 32]> {
    if hex.len() != 64 {
        return None;
    }
    let bytes = hex.as_bytes();
    let mut out = [0u8; 32];
    for (idx, slot) in out.iter_mut().enumerate() {
        let hi = hex_nibble(*bytes.get(idx * 2)?)?;
        let lo = hex_nibble(*bytes.get(idx * 2 + 1)?)?;
        *slot = (hi << 4) | lo;
    }
    Some(out)
}

#[must_use]
fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}
