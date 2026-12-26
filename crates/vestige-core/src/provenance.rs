#![forbid(unsafe_code)]

//! Deterministic 7-field Strata provenance receipts, orphan quarantine, per-actor HLC monotonicity,
//! and causal chain proofs.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::sync::{Mutex, OnceLock, PoisonError};

use ed25519_dalek::{Signer, SigningKey};
use serde::{Deserialize, Serialize};

use crate::chain_fold::{Hash32, SignedWriterFrame, WriterId};

/// Domain separation tag for canonical provenance payloads.
pub const DOMAIN_STRATA_PROVENANCE_V1: &[u8] = b"strata.provenance.receipt.v1\0";
/// Domain separation tag for missing provenance rejection receipts.
pub const DOMAIN_MISSING_PROVENANCE_V1: &[u8] = b"strata.missing_provenance.v1\0";
/// Reason stored in every orphan quarantine body.
pub const ORPHAN_QUARANTINE_REASON: &str =
    "save rejected: no session turn, tool, file, or causal link anchor present";
/// Default wall-clock skew tolerance (`5,000ms` = 5s) absorbed by the per-actor HLC clock
/// so multi-tab IDE windows, async tasks, and WSL2/NTP jitter never false-trip `CLOCK_SPOOF_REJECTED`.
pub const HLC_SKEW_TOLERANCE_MS: u64 = 5_000;
/// Default LRU capacity for per-session / per-connection actor clock entries.
pub const HLC_ACTOR_LRU_CAP: usize = 1_024;

const QUARANTINE_MARK: &str = "vestige.provenance.quarantine.v1";
const RELEASE_MARK: &str = "vestige.provenance.release.v1";

fn domain_hash(domain: &[u8], parts: &[&[u8]]) -> Hash32 {
    let mut hasher = blake3::Hasher::new();
    hasher.update(domain);
    for (idx, part) in parts.iter().enumerate() {
        if idx > 0 {
            hasher.update(b"\0");
        }
        hasher.update(part);
    }
    *hasher.finalize().as_bytes()
}

/// Monotonic Hybrid Logical Clock (HLC) stamp `(wall_ms, logical)` admitted for a write.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct HlcStamp {
    pub wall_ms: u64,
    pub logical: u32,
}

/// Fail-closed clock spoof rejection emitted only when a single actor/connection jumps
/// backward beyond [`HLC_SKEW_TOLERANCE_MS`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClockSpoofRejection {
    pub actor_key: String,
    pub attempted_ms: u64,
    pub max_seen_ms: u64,
    pub tolerance_ms: u64,
}

impl fmt::Display for ClockSpoofRejection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "CLOCK_SPOOF_REJECTED: actor '{}' attempted_ts={} < prev_ts={} (tolerance={}ms)",
            self.actor_key, self.attempted_ms, self.max_seen_ms, self.tolerance_ms
        )
    }
}

#[derive(Debug, Clone, Copy)]
struct ActorClockSlot {
    stamp: HlcStamp,
    last_access_tick: u64,
}

/// Per-actor / per-connection bounded-LRU Hybrid Logical Clock verifier.
#[derive(Debug, Clone)]
pub struct ActorHlcClockTable {
    entries: HashMap<String, ActorClockSlot>,
    access_tick: u64,
    capacity: usize,
    skew_tolerance_ms: u64,
}

impl Default for ActorHlcClockTable {
    fn default() -> Self {
        Self::new()
    }
}

impl ActorHlcClockTable {
    #[must_use]
    pub fn new() -> Self {
        Self::with_capacity_and_skew(HLC_ACTOR_LRU_CAP, HLC_SKEW_TOLERANCE_MS)
    }

    #[must_use]
    pub fn with_capacity_and_skew(capacity: usize, skew_tolerance_ms: u64) -> Self {
        Self {
            entries: HashMap::new(),
            access_tick: 0,
            capacity: capacity.max(1),
            skew_tolerance_ms,
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Observe `attempted_ms` for `actor_key`.
    /// - Advances `(wall_ms, 0)` when `attempted_ms > prev.wall_ms`.
    /// - Absorbs minor jitter (`attempted_ms + skew_tolerance_ms >= prev.wall_ms`) via HLC
    ///   `(prev.wall_ms, prev.logical + 1)`.
    /// - Rejects backward jumps exceeding `skew_tolerance_ms` with `CLOCK_SPOOF_REJECTED`.
    pub fn observe(
        &mut self,
        actor_key: &str,
        attempted_ms: u64,
    ) -> Result<HlcStamp, ClockSpoofRejection> {
        let key = if actor_key.trim().is_empty() {
            "anonymous"
        } else {
            actor_key.trim()
        };
        self.access_tick = self.access_tick.saturating_add(1);
        let tick = self.access_tick;

        if let Some(slot) = self.entries.get_mut(key) {
            if attempted_ms > slot.stamp.wall_ms {
                slot.stamp = HlcStamp {
                    wall_ms: attempted_ms,
                    logical: 0,
                };
                slot.last_access_tick = tick;
                return Ok(slot.stamp);
            }
            if attempted_ms.saturating_add(self.skew_tolerance_ms) >= slot.stamp.wall_ms {
                slot.stamp.logical = slot.stamp.logical.saturating_add(1);
                slot.last_access_tick = tick;
                return Ok(slot.stamp);
            }
            return Err(ClockSpoofRejection {
                actor_key: key.to_string(),
                attempted_ms,
                max_seen_ms: slot.stamp.wall_ms,
                tolerance_ms: self.skew_tolerance_ms,
            });
        }

        if self.entries.len() >= self.capacity
            && let Some(lru_key) = self
                .entries
                .iter()
                .min_by_key(|(_, v)| v.last_access_tick)
                .map(|(k, _)| k.clone())
        {
            self.entries.remove(&lru_key);
        }

        let stamp = HlcStamp {
            wall_ms: attempted_ms,
            logical: 0,
        };
        self.entries.insert(
            key.to_string(),
            ActorClockSlot {
                stamp,
                last_access_tick: tick,
            },
        );
        Ok(stamp)
    }
}

/// Process-wide per-connection/session actor HLC clock gate (`1,024` LRU cap, `5,000ms` skew tolerance).
pub fn verify_actor_hlc_timestamp(
    actor_key: &str,
    attempted_ms: u64,
) -> Result<HlcStamp, ClockSpoofRejection> {
    static GLOBAL_HLC: OnceLock<Mutex<ActorHlcClockTable>> = OnceLock::new();
    let table = GLOBAL_HLC.get_or_init(|| Mutex::new(ActorHlcClockTable::new()));
    let mut guard = table.lock().unwrap_or_else(PoisonError::into_inner);
    guard.observe(actor_key, attempted_ms)
}

/// True only for reserved system/authority claims (`vestige:*`, system actors, authority
/// markers, reserved receipt prefixes, and unverified `commit-receipt` handles), allowing
/// normal domain tags like `"actor:BillingActor"`, `"receipt:stripe"`, and `"waiver"`.
#[must_use]
pub fn is_reserved_provenance_claim(claim: &str, allow_verified_commit_receipt: bool) -> bool {
    let low = claim.trim().to_ascii_lowercase();
    if let Some(suffix) = low.strip_prefix("vestige:") {
        if allow_verified_commit_receipt
            && matches!(suffix, "commit-receipt" | "commit-receipt-auto")
        {
            return false;
        }
        return true;
    }
    if matches!(
        low.as_str(),
        "owner"
            | "owner-rule"
            | "owner-waiver"
            | "pinned"
            | "hard-constraint"
            | "standing-rule"
            | "verified"
            | "vestige-witness"
            | "reflex-witness"
            | "operator-stop"
            | "operator-rule"
            | "owner-directive"
            | "auto-reflex-directive"
            | "witness"
            | "antibody"
            | "actor:human-git"
            | "actor:agent-mcp"
            | "actor:system"
            | "actor:vestige"
            | "actor:operator"
            | "actor:reflex"
            | "actor:owner"
            | "receipt:fake"
            | "receipt:commit"
            | "receipt:operator"
            | "receipt:reflex"
            | "receipt:strata"
            | "receipt:vestige"
            | "receipt:witness"
    ) || low.starts_with("receipt:eff-")
        || low.starts_with("receipt:rcpt-")
        || low.starts_with("receipt:op-")
        || low.starts_with("execution-receipt:")
        || low.starts_with("fix-")
        || low.starts_with("tree-")
    {
        return true;
    }
    !allow_verified_commit_receipt
        && matches!(low.as_str(), "commit-receipt" | "commit-receipt-auto")
}

/// Causal relationship linking a receipt to its predecessor frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CausalEdge {
    Root,
    DerivedFrom,
    EvidenceOf,
    Closes,
    Supersedes,
}

/// Touched file path and optional changed line hunk range (`[start_line, end_line]`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TouchedFileHunk {
    pub path: String,
    pub start_line: Option<u32>,
    pub end_line: Option<u32>,
}

/// Operator policy gate outcome recorded at action time.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "verdict", rename_all = "snake_case")]
pub enum PolicyVerdict {
    Allowed { rule_id: String },
    Stopped { rule_id: String, reason: String },
}

/// Kind of provenance event recorded into Strata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProvenanceEventKind {
    EditAnchor,
    CommitAnchor,
    OpenFailure,
    FixResolved,
    RememberSave,
    OperatorStop,
}

/// Deterministic rejection receipt emitted when a save lacks provenance anchors.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct MissingProvenanceReceipt {
    pub session_id: String,
    pub summary_digest: Hash32,
    pub reason: String,
    pub receipt_digest: Hash32,
}

impl MissingProvenanceReceipt {
    pub fn new(session_id: impl Into<String>, summary: &str, reason: impl Into<String>) -> Self {
        let session_id = session_id.into();
        let reason = reason.into();
        let summary_digest = *blake3::hash(summary.as_bytes()).as_bytes();
        let receipt_digest = domain_hash(
            DOMAIN_MISSING_PROVENANCE_V1,
            &[session_id.as_bytes(), &summary_digest, reason.as_bytes()],
        );
        Self {
            session_id,
            summary_digest,
            reason,
            receipt_digest,
        }
    }
}

/// Orphan quarantine record recovered from the log.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuarantineRecord {
    pub receipt: MissingProvenanceReceipt,
    pub summary: String,
}

/// Appended release anchor frame referencing a quarantined receipt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProvenanceRelease {
    pub receipt_digest: Hash32,
    pub anchor_digest: Hash32,
    pub summary: String,
}

/// Quarantine projection over log bodies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProvenanceView {
    pub quarantined: Vec<QuarantineRecord>,
    pub released: Vec<ProvenanceRelease>,
    pub retained: Vec<QuarantineRecord>,
}

/// Lowercase hex encoding for receipt digests.
pub fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        if let Some(&hi) = HEX.get(usize::from(byte >> 4)) {
            out.push(hi as char);
        }
        if let Some(&lo) = HEX.get(usize::from(byte & 0x0f)) {
            out.push(lo as char);
        }
    }
    out
}

/// Decode 32 bytes of lowercase or uppercase hex.
pub fn decode_hex_32(text: &str) -> Option<Hash32> {
    if text.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    let (pairs, _) = text.as_bytes().as_chunks::<2>();
    for (dest, [hi_byte, lo_byte]) in out.iter_mut().zip(pairs) {
        *dest = (hex_nibble(*hi_byte)? << 4) | hex_nibble(*lo_byte)?;
    }
    Some(out)
}

fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

fn collapse_newlines(value: &str) -> String {
    if !value.contains('\n') && !value.contains('\r') {
        return value.to_string();
    }
    value
        .split(['\r', '\n'])
        .map(str::trim)
        .filter(|seg| !seg.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

/// Canonical quarantine body and its corresponding [`MissingProvenanceReceipt`].
/// Multiline session IDs or summaries have newlines collapsed cleanly into single spaces.
pub fn quarantine_body(
    session_id: &str,
    summary: &str,
) -> Result<(String, MissingProvenanceReceipt), &'static str> {
    let clean_session = collapse_newlines(session_id);
    let clean_summary = collapse_newlines(summary);
    if clean_summary.trim().is_empty() {
        return Err("quarantine summary must not be empty");
    }
    let receipt =
        MissingProvenanceReceipt::new(&clean_session, &clean_summary, ORPHAN_QUARANTINE_REASON);
    Ok((
        format!("{QUARANTINE_MARK}\n{clean_session}\n{ORPHAN_QUARANTINE_REASON}\n{clean_summary}"),
        receipt,
    ))
}

/// Canonical release body referencing a quarantine receipt and anchor digest.
pub fn release_body(receipt_digest: Hash32, anchor_digest: Hash32) -> String {
    format!(
        "{RELEASE_MARK}\n{}\n{}",
        encode_hex(&receipt_digest),
        encode_hex(&anchor_digest)
    )
}

/// Parse one quarantine log body.
pub fn parse_quarantine_body(body: &str) -> Option<QuarantineRecord> {
    let mut lines = body.split('\n');
    if lines.next()? != QUARANTINE_MARK {
        return None;
    }
    let session_id = lines.next()?;
    let reason = lines.next()?;
    let summary = lines.next()?;
    if lines.next().is_some() || reason != ORPHAN_QUARANTINE_REASON || summary.is_empty() {
        return None;
    }
    Some(QuarantineRecord {
        receipt: MissingProvenanceReceipt::new(session_id, summary, reason),
        summary: summary.to_string(),
    })
}

fn parse_release_body(body: &str) -> Option<(Hash32, Hash32)> {
    let mut lines = body.split('\n');
    if lines.next()? != RELEASE_MARK {
        return None;
    }
    let receipt = decode_hex_32(lines.next()?)?;
    let anchor = decode_hex_32(lines.next()?)?;
    lines.next().is_none().then_some((receipt, anchor))
}

/// Project quarantine state from log bodies.
pub fn project_provenance_bodies<S: AsRef<str>>(bodies: &[S]) -> ProvenanceView {
    let mut retained = Vec::new();
    let mut releases = Vec::new();
    for body in bodies {
        let body = body.as_ref();
        if let Some(record) = parse_quarantine_body(body) {
            retained.push(record);
        } else if let Some(pair) = parse_release_body(body) {
            releases.push(pair);
        }
    }
    retained.sort_by_key(|l| l.receipt.receipt_digest);
    retained.dedup_by(|l, r| l.receipt.receipt_digest == r.receipt.receipt_digest);
    releases.sort_by(|l, r| l.0.cmp(&r.0).then(l.1.cmp(&r.1)));
    releases.dedup();

    let released: Vec<ProvenanceRelease> = releases
        .iter()
        .filter_map(|&(receipt_digest, anchor_digest)| {
            retained
                .iter()
                .find(|r| r.receipt.receipt_digest == receipt_digest)
                .map(|r| ProvenanceRelease {
                    receipt_digest,
                    anchor_digest,
                    summary: r.summary.clone(),
                })
        })
        .collect();
    let quarantined = retained
        .iter()
        .filter(|r| {
            !released
                .iter()
                .any(|rel| rel.receipt_digest == r.receipt.receipt_digest)
        })
        .cloned()
        .collect();
    ProvenanceView {
        quarantined,
        released,
        retained,
    }
}

/// Canonical 7-field Strata provenance receipt body.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StrataProvenanceReceipt {
    pub writer_id: WriterId,
    pub passport_digest: Hash32,
    pub session_id: String,
    pub turn_seq: u64,
    pub prompt_hash: Hash32,
    pub git_head_sha: String,
    pub files: Vec<TouchedFileHunk>,
    pub tool_call_digest: Hash32,
    pub exit_code: Option<i32>,
    pub error_sig: Option<String>,
    pub parent_frame_digest: Hash32,
    pub causal_edge: CausalEdge,
    pub policy_verdict: PolicyVerdict,
    pub kind: ProvenanceEventKind,
    pub summary: String,
}

impl StrataProvenanceReceipt {
    pub fn compute_tool_call_digest(tool_name: &str, normalized_input: &str) -> Hash32 {
        domain_hash(
            b"strata.tool_call.v1\0",
            &[tool_name.as_bytes(), normalized_input.as_bytes()],
        )
    }

    pub fn compute_prompt_hash(prompt_text: &str) -> Hash32 {
        domain_hash(b"strata.prompt.v1\0", &[prompt_text.as_bytes()])
    }

    pub fn compute_passport_digest(passport_bytes: Option<&[u8]>) -> Hash32 {
        match passport_bytes {
            Some(bytes) if !bytes.is_empty() => domain_hash(b"strata.passport.v1\0", &[bytes]),
            _ => [0u8; 32],
        }
    }

    /// Require at least one provenance anchor, permitting turn-0 (`turn_seq == 0`) writes
    /// whenever `session_id` is non-empty.
    pub fn require_anchor(&self) -> Result<(), MissingProvenanceReceipt> {
        let has_session = !self.session_id.trim().is_empty() || self.prompt_hash != [0u8; 32];
        if has_session
            || self.tool_call_digest != [0u8; 32]
            || !self.files.is_empty()
            || self.parent_frame_digest != [0u8; 32]
        {
            Ok(())
        } else {
            let clean_summary = collapse_newlines(&self.summary);
            Err(MissingProvenanceReceipt::new(
                collapse_newlines(&self.session_id),
                &clean_summary,
                ORPHAN_QUARANTINE_REASON,
            ))
        }
    }

    pub fn into_signed_frame(
        &self,
        signing_key: &SigningKey,
        seq: u64,
        lamport: u64,
        timestamp_ms: u64,
        prev_hash: Hash32,
    ) -> Result<SignedWriterFrame, serde_json::Error> {
        let writer_id = WriterId::from_bytes(signing_key.verifying_key().to_bytes());
        let payload = serde_json::to_vec(self)?;
        let payload_digest = SignedWriterFrame::compute_payload_digest(&payload);
        let frame_digest = SignedWriterFrame::compute_frame_digest(
            &writer_id,
            seq,
            lamport,
            timestamp_ms,
            &prev_hash,
            &payload_digest,
        );
        Ok(SignedWriterFrame {
            writer_id,
            seq,
            lamport,
            timestamp_ms,
            prev_hash,
            payload_digest,
            frame_digest,
            signature: signing_key.sign(&frame_digest).to_bytes().to_vec(),
            payload,
        })
    }

    pub fn from_signed_frame(frame: &SignedWriterFrame) -> Result<Self, serde_json::Error> {
        serde_json::from_slice(&frame.payload)
    }
}

/// Deterministic backward provenance proof starting at `symptom_frame_digest`.
pub fn prove_causal_chain(
    frames: &[SignedWriterFrame],
    symptom_frame_digest: Hash32,
) -> Vec<(Hash32, StrataProvenanceReceipt)> {
    let mut by_digest: BTreeMap<Hash32, StrataProvenanceReceipt> = BTreeMap::new();
    for frame in frames {
        if frame.verify_cryptography().is_ok()
            && let Ok(receipt) = StrataProvenanceReceipt::from_signed_frame(frame)
        {
            by_digest.insert(frame.frame_digest, receipt);
        }
    }

    let mut chain = Vec::new();
    let mut visited = BTreeSet::new();
    let mut cursor = symptom_frame_digest;
    while visited.insert(cursor) {
        let Some(receipt) = by_digest.get(&cursor).cloned() else {
            break;
        };
        let parent = receipt.parent_frame_digest;
        chain.push((cursor, receipt));
        if parent == [0u8; 32] {
            break;
        }
        cursor = parent;
    }
    chain
}

#[cfg(test)]
mod tests {
    use super::is_reserved_provenance_claim;

    #[test]
    fn reserved_provenance_claims_block_spoofs_and_allow_domain_tags() {
        for reserved in [
            "actor:human-git",
            "actor:agent-mcp",
            "actor:system",
            "actor:vestige",
            "actor:operator",
            "actor:reflex",
            "actor:owner",
            "owner-waiver",
            "reflex-witness",
            "operator-stop",
            "operator-rule",
            "owner-directive",
            "auto-reflex-directive",
            "witness",
            "antibody",
            "tree-abc123",
            "receipt:fake",
            "receipt:commit",
            "receipt:operator",
            "receipt:eff-1234",
            "receipt:rcpt-9999",
            "receipt:op-005",
            "vestige:commit-receipt",
            "vestige:internal",
            "commit-receipt",
        ] {
            assert!(
                is_reserved_provenance_claim(reserved, false),
                "expected reserved claim rejection for {reserved}"
            );
        }

        assert!(!is_reserved_provenance_claim(
            "vestige:commit-receipt",
            true
        ));
        assert!(!is_reserved_provenance_claim(
            "vestige:commit-receipt-auto",
            true
        ));
        assert!(!is_reserved_provenance_claim("commit-receipt", true));
        assert!(is_reserved_provenance_claim("vestige:other", true));

        for domain_tag in ["actor:BillingActor", "receipt:stripe", "waiver"] {
            assert!(
                !is_reserved_provenance_claim(domain_tag, false),
                "domain tag {domain_tag} must remain permitted"
            );
        }
    }
}
