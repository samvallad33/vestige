use super::{
    DOMAIN_MISSING_PROVENANCE_V1, Deserialize, Hash32, ORPHAN_QUARANTINE_REASON, QUARANTINE_MARK,
    RELEASE_MARK, Serialize, domain_hash,
};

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

pub(super) fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

pub(super) fn collapse_newlines(value: &str) -> String {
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

pub(super) fn parse_release_body(body: &str) -> Option<(Hash32, Hash32)> {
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
