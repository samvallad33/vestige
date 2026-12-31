#![forbid(unsafe_code)]

//! Deterministic 7-field Strata provenance receipts, orphan quarantine, per-actor HLC monotonicity,
//! and causal chain proofs.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::sync::{Mutex, OnceLock, PoisonError};

use ed25519_dalek::{Signer, SigningKey};
use serde::{Deserialize, Serialize};

use crate::chain_fold::{Hash32, SignedWriterFrame, WriterId};

#[path = "provenance/clock.rs"]
mod clock;
#[path = "provenance/records.rs"]
mod records;
pub use clock::*;
pub use records::*;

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

/// True for the scope tags that carry a memory past the repo it was saved in: `scope:user` and
/// `scope:global` reach every repo, `scope:org:<org>` every repo of that org. A memory that applies
/// in a repo can block edits there, so only the owner may widen one. Any other `scope:<name>` tag is
/// a plain label.
#[must_use]
pub fn is_cross_repo_scope_claim(claim: &str) -> bool {
    let low = claim.trim().to_ascii_lowercase();
    matches!(low.as_str(), "scope:user" | "scope:global") || low.starts_with("scope:org:")
}

/// True only for reserved system/authority claims (`vestige:*`, system actors, authority
/// markers, cross-repo scopes, reserved receipt prefixes, and unverified `commit-receipt`
/// handles), allowing normal domain tags like `"actor:BillingActor"`, `"receipt:stripe"`,
/// `"scope:billing"`, and `"waiver"`.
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
        || is_cross_repo_scope_claim(&low)
    {
        return true;
    }
    !allow_verified_commit_receipt
        && matches!(low.as_str(), "commit-receipt" | "commit-receipt-auto")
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
    use super::{is_cross_repo_scope_claim, is_reserved_provenance_claim};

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

    #[test]
    fn only_scopes_that_reach_other_repos_are_reserved() {
        for wide in [
            "scope:user",
            "scope:global",
            "scope:org:github.com/acme",
            " Scope:User ",
            "SCOPE:GLOBAL",
            "Scope:Org:GitHub.com/Acme",
        ] {
            assert!(
                is_cross_repo_scope_claim(wide),
                "{wide} reaches other repos"
            );
            for allow_receipt in [false, true] {
                assert!(
                    is_reserved_provenance_claim(wide, allow_receipt),
                    "{wide} must stay with the owner"
                );
            }
        }
        for label in [
            "scope:billing",
            "scope:src/user",
            "scope:users",
            "scope:org-chart",
            "scope",
            "org:github.com/acme",
        ] {
            assert!(
                !is_cross_repo_scope_claim(label),
                "{label} is a plain label"
            );
            assert!(
                !is_reserved_provenance_claim(label, false),
                "{label} must remain permitted"
            );
        }
    }
}
