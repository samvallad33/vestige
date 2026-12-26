use super::{
    DECISION_DIGEST_CONTEXT, DISCLOSURE_COMMITMENT_CONTEXT, DisclosureMapping,
    ENTRY_DIGEST_CONTEXT, ExpectedTerminalHead, OpaqueChainId, OpaqueEvidenceSlot, OpaqueReceiptId,
    PAYLOAD_DIGEST_CONTEXT, PUBLIC_KEY_FINGERPRINT_CONTEXT, PredecessorExpectation,
    ReceiptAttestationV1, TrustedPredecessorAnchor, VerificationFailure, VerificationReport,
    VerificationWarning, derive_digest, dsse_pae, is_digest,
};

/// Domain-separated BLAKE3 digest of exact DSSE payload bytes.
pub fn payload_digest(payload: &[u8]) -> String {
    derive_digest(PAYLOAD_DIGEST_CONTEXT, &[payload])
}

pub(super) fn decision_digest(decision_projection: &[u8]) -> String {
    derive_digest(DECISION_DIGEST_CONTEXT, &[decision_projection])
}

/// Versioned digest of the immutable logical DSSE entry.
pub fn entry_digest(payload_type: &str, payload: &[u8], key_id: &str, signature: &[u8]) -> String {
    let pae = dsse_pae(payload_type, payload);
    derive_digest(ENTRY_DIGEST_CONTEXT, &[&pae, key_id.as_bytes(), signature])
}

/// Stable fingerprint for raw Ed25519 public-key bytes.
pub fn public_key_fingerprint(public_key: &[u8; 32]) -> String {
    derive_digest(PUBLIC_KEY_FINGERPRINT_CONTEXT, &[public_key])
}

/// Salted, domain-separated disclosure commitment.
pub fn disclosure_commitment(
    receipt_id: &str,
    evidence_slot: &str,
    memory_id: &str,
    nonce: &[u8; 32],
) -> String {
    derive_digest(
        DISCLOSURE_COMMITMENT_CONTEXT,
        &[
            receipt_id.as_bytes(),
            evidence_slot.as_bytes(),
            memory_id.as_bytes(),
            nonce,
        ],
    )
}

/// Outcome of resolving a deletable disclosure against an immutable predicate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DisclosureVerification {
    Verified,
    MissingDisclosure,
    UnavailableAfterVerifiedErasure,
    ErasureProofMismatch,
    EvidenceSlotNotCommitted,
    ReceiptIdMismatch,
    CommitmentMismatch,
}

/// Capability produced after verified local disclosure erasure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedDisclosureErasure {
    pub(super) receipt_id: OpaqueReceiptId,
    pub(super) evidence_slot: OpaqueEvidenceSlot,
    pub(super) commitment: String,
    pub(super) erasure_proof_digest: String,
}

impl VerifiedDisclosureErasure {
    pub fn erasure_proof_digest(&self) -> &str {
        &self.erasure_proof_digest
    }
}

/// Verify a disclosure, preserving intentional erasure as distinct from tamper.
pub fn verify_disclosure(
    attestation: &ReceiptAttestationV1,
    evidence_slot: &str,
    disclosure: Option<&DisclosureMapping>,
) -> DisclosureVerification {
    verify_disclosure_with_erasure_proof(attestation, evidence_slot, disclosure, None)
}

/// Verify a disclosure while treating absence as erasure only with a matching erasure proof.
pub fn verify_disclosure_with_erasure_proof(
    attestation: &ReceiptAttestationV1,
    evidence_slot: &str,
    disclosure: Option<&DisclosureMapping>,
    verified_erasure: Option<&VerifiedDisclosureErasure>,
) -> DisclosureVerification {
    let Some(expected) = attestation
        .predicate
        .evidence
        .iter()
        .find(|e| e.evidence_slot.as_str() == evidence_slot)
    else {
        return DisclosureVerification::EvidenceSlotNotCommitted;
    };
    let Some(disclosure) = disclosure else {
        return match verified_erasure {
            Some(proof)
                if proof.receipt_id == attestation.receipt_id
                    && proof.evidence_slot.as_str() == evidence_slot
                    && proof.commitment == expected.commitment =>
            {
                DisclosureVerification::UnavailableAfterVerifiedErasure
            }
            Some(_) => DisclosureVerification::ErasureProofMismatch,
            None => DisclosureVerification::MissingDisclosure,
        };
    };
    if disclosure.receipt_id != attestation.receipt_id {
        return DisclosureVerification::ReceiptIdMismatch;
    }
    if disclosure.evidence_slot.as_str() != evidence_slot {
        return DisclosureVerification::EvidenceSlotNotCommitted;
    }
    if disclosure.evidence_commitment().commitment == expected.commitment {
        DisclosureVerification::Verified
    } else {
        DisclosureVerification::CommitmentMismatch
    }
}

/// Chain metadata derived only after an envelope has been verified.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChainEntry {
    pub(super) receipt_id: OpaqueReceiptId,
    pub(super) chain_id: OpaqueChainId,
    pub(super) sequence: u64,
    pub(super) previous_entry_digest: Option<String>,
    pub(super) entry_digest: String,
    pub(super) signer_public_key_fingerprint: String,
}

impl ChainEntry {
    pub fn receipt_id(&self) -> &OpaqueReceiptId {
        &self.receipt_id
    }
    pub fn chain_id(&self) -> &OpaqueChainId {
        &self.chain_id
    }
    pub const fn sequence(&self) -> u64 {
        self.sequence
    }
    pub fn previous_entry_digest(&self) -> Option<&str> {
        self.previous_entry_digest.as_deref()
    }
    pub fn entry_digest(&self) -> &str {
        &self.entry_digest
    }
    pub fn signer_public_key_fingerprint(&self) -> &str {
        &self.signer_public_key_fingerprint
    }
}

/// Full verification result for an ordered observed chain segment.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ChainVerificationReport {
    pub anchored: bool,
    pub predecessor_anchored: bool,
    pub terminal_head_matched: bool,
    pub complete_from_genesis: bool,
    pub failures: Vec<ChainFailure>,
    pub warnings: Vec<VerificationWarning>,
}

impl ChainVerificationReport {
    pub fn is_valid(&self) -> bool {
        self.failures.is_empty()
    }
}

/// Link-level failure for an observed ordered chain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChainFailure {
    EmptyChain,
    WrongGenesis,
    MissingPredecessor {
        sequence: u64,
    },
    ChainIdMismatch {
        expected: String,
        actual: String,
    },
    SequenceGap {
        expected: u64,
        actual: u64,
    },
    DuplicateOrReorderedSequence {
        previous: u64,
        actual: u64,
    },
    PreviousDigestMismatch {
        expected: String,
        actual: Option<String>,
    },
    InvalidEntryDigest {
        receipt_id: String,
    },
    CheckpointMismatch,
    PredecessorAnchorMismatch,
    TerminalHeadMismatch,
}

/// Verify sequence and digest linkage for an ordered chain segment.
pub fn verify_chain(
    entries: &[ChainEntry],
    predecessor_anchor: Option<&TrustedPredecessorAnchor>,
) -> ChainVerificationReport {
    verify_chain_segment(entries, predecessor_anchor, None)
}

/// Verify an ordered chain segment with separate predecessor and terminal-head expectations.
pub fn verify_chain_segment(
    entries: &[ChainEntry],
    predecessor_anchor: Option<&TrustedPredecessorAnchor>,
    expected_terminal_head: Option<&ExpectedTerminalHead>,
) -> ChainVerificationReport {
    let mut report = ChainVerificationReport::default();
    let Some(first) = entries.first() else {
        report.failures.push(ChainFailure::EmptyChain);
        return report;
    };
    for entry in entries {
        if !is_digest(&entry.entry_digest) {
            report.failures.push(ChainFailure::InvalidEntryDigest {
                receipt_id: entry.receipt_id.as_str().to_string(),
            });
        }
    }

    if first.sequence == 0 {
        report.complete_from_genesis = first.previous_entry_digest.is_none();
        if first.previous_entry_digest.is_some() {
            report.failures.push(ChainFailure::WrongGenesis);
        }
    } else if predecessor_anchor.is_none() {
        report.failures.push(ChainFailure::MissingPredecessor {
            sequence: first.sequence,
        });
    }

    if let Some(anchor) = predecessor_anchor {
        if matches_predecessor_anchor(
            anchor,
            first.chain_id.as_str(),
            first.sequence,
            first.previous_entry_digest.as_deref(),
        ) {
            report.predecessor_anchored = true;
        } else {
            report
                .failures
                .push(ChainFailure::PredecessorAnchorMismatch);
        }
    }

    for pair in entries.windows(2) {
        let [previous, current] = pair else { continue };
        if current.chain_id != previous.chain_id {
            report.failures.push(ChainFailure::ChainIdMismatch {
                expected: previous.chain_id.as_str().to_string(),
                actual: current.chain_id.as_str().to_string(),
            });
        }
        match previous.sequence.checked_add(1) {
            Some(expected) if current.sequence == expected => {}
            Some(expected) if current.sequence > previous.sequence => {
                report.failures.push(ChainFailure::SequenceGap {
                    expected,
                    actual: current.sequence,
                });
            }
            _ => report
                .failures
                .push(ChainFailure::DuplicateOrReorderedSequence {
                    previous: previous.sequence,
                    actual: current.sequence,
                }),
        }
        if current.previous_entry_digest.as_deref() != Some(previous.entry_digest.as_str()) {
            report.failures.push(ChainFailure::PreviousDigestMismatch {
                expected: previous.entry_digest.clone(),
                actual: current.previous_entry_digest.clone(),
            });
        }
    }

    if let (Some(head), Some(terminal)) = (expected_terminal_head, entries.last()) {
        if matches_terminal_head(
            head,
            terminal.chain_id.as_str(),
            terminal.sequence,
            &terminal.entry_digest,
            &terminal.signer_public_key_fingerprint,
        ) {
            report.terminal_head_matched = true;
        } else {
            report.failures.push(ChainFailure::TerminalHeadMismatch);
        }
    }

    report.anchored = report.predecessor_anchored || report.terminal_head_matched;
    if !report.anchored {
        report.warnings.push(VerificationWarning::UnanchoredChain);
    }
    if !report.failures.is_empty() {
        report.complete_from_genesis = false;
    }
    report
}

pub(super) fn check_predecessor(
    attestation: &ReceiptAttestationV1,
    predecessor: &PredecessorExpectation,
    report: &mut VerificationReport,
) {
    match predecessor {
        PredecessorExpectation::Unchecked => {}
        PredecessorExpectation::Genesis => {
            if attestation.chain.sequence != 0 || attestation.chain.previous_entry_digest.is_some()
            {
                report.fail_once(VerificationFailure::WrongGenesis);
            }
        }
        PredecessorExpectation::Missing => {
            if attestation.chain.sequence > 0 {
                report.fail_once(VerificationFailure::MissingPredecessor {
                    sequence: attestation.chain.sequence,
                });
            }
        }
        PredecessorExpectation::Previous(previous) => {
            if previous.chain_id != attestation.chain.chain_id {
                report.fail_once(VerificationFailure::ChainIdMismatch {
                    expected: previous.chain_id.as_str().to_string(),
                    actual: attestation.chain.chain_id.as_str().to_string(),
                });
            }
            let expected_sequence = previous.sequence.saturating_add(1);
            if attestation.chain.sequence != expected_sequence {
                report.fail_once(VerificationFailure::WrongSequence {
                    expected: expected_sequence,
                    actual: attestation.chain.sequence,
                });
            }
            if attestation.chain.previous_entry_digest.as_deref()
                != Some(previous.entry_digest.as_str())
            {
                report.fail_once(VerificationFailure::WrongPredecessor {
                    expected: previous.entry_digest.clone(),
                    actual: attestation.chain.previous_entry_digest.clone(),
                });
            }
        }
    }
}

pub(super) fn matches_predecessor_anchor(
    anchor: &TrustedPredecessorAnchor,
    chain_id: &str,
    sequence: u64,
    previous_digest: Option<&str>,
) -> bool {
    anchor.chain_id == chain_id
        && anchor.sequence.checked_add(1) == Some(sequence)
        && previous_digest == Some(anchor.entry_digest.as_str())
}

pub(super) fn matches_terminal_head(
    head: &ExpectedTerminalHead,
    chain_id: &str,
    sequence: u64,
    entry_digest: &str,
    key_fingerprint: &str,
) -> bool {
    head.chain_id == chain_id
        && head.sequence == sequence
        && head.entry_digest == entry_digest
        && head
            .public_key_fingerprint
            .as_deref()
            .is_none_or(|expected| expected == key_fingerprint)
}
