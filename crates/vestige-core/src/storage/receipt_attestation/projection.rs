use super::{
    AttestationError, ChainEntry, Deserialize, DisclosureMapping, MAX_SAFE_CHAIN_SEQUENCE, Receipt,
    ReceiptAttestationV1, ReceiptEvidence, Serialize, decision_digest, receipt_memory_ids,
};

/// Closed decision kinds supported by the immutable v1 schema.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ReceiptPredicateKind {
    RetrievalSelection,
    SynapticCapture,
    CounterfactualReplayInfluence,
    VerifiedLocalDisclosureErasure,
}

/// Fixed epistemic boundaries for signed receipts.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ReceiptClaimBoundary {
    DecisionEvidenceNotTruthOrCausality,
    ControlledReplayInfluenceNotRealWorldCausality,
    VerifiedVestigeLocalErasureOnly,
}

impl ReceiptPredicateKind {
    pub(super) const fn operation_kind(self) -> &'static str {
        match self {
            Self::RetrievalSelection => "retrieval_selection",
            Self::SynapticCapture => "synaptic_capture",
            Self::CounterfactualReplayInfluence => "counterfactual_replay_influence",
            Self::VerifiedLocalDisclosureErasure => "verified_local_disclosure_erasure",
        }
    }

    pub(super) const fn claim_boundary(self) -> ReceiptClaimBoundary {
        match self {
            Self::RetrievalSelection | Self::SynapticCapture => {
                ReceiptClaimBoundary::DecisionEvidenceNotTruthOrCausality
            }
            Self::CounterfactualReplayInfluence => {
                ReceiptClaimBoundary::ControlledReplayInfluenceNotRealWorldCausality
            }
            Self::VerifiedLocalDisclosureErasure => {
                ReceiptClaimBoundary::VerifiedVestigeLocalErasureOnly
            }
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum CaptureDirection {
    Backward,
    Forward,
}

/// Redaction-safe, identifier-free projections accepted by the v1 builder.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RedactionSafeDecisionProjectionV1 {
    RetrievalSelection {
        returned_count: u32,
        suppressed_count: u32,
        mutation_count: u32,
        trust_floor_basis_points: u16,
    },
    SynapticCapture {
        direction: CaptureDirection,
        evaluated_count: u32,
        captured_count: u32,
        withheld_count: u32,
    },
    CounterfactualReplayInfluence {
        baseline_count: u32,
        counterfactual_count: u32,
        membership_changed: bool,
        ordering_changed: bool,
        decision_changed: bool,
        withheld_slot_count: u32,
    },
    VerifiedLocalDisclosureErasure {
        generation: u64,
    },
}

impl RedactionSafeDecisionProjectionV1 {
    pub const fn kind(&self) -> ReceiptPredicateKind {
        match self {
            Self::RetrievalSelection { .. } => ReceiptPredicateKind::RetrievalSelection,
            Self::SynapticCapture { .. } => ReceiptPredicateKind::SynapticCapture,
            Self::CounterfactualReplayInfluence { .. } => {
                ReceiptPredicateKind::CounterfactualReplayInfluence
            }
            Self::VerifiedLocalDisclosureErasure { .. } => {
                ReceiptPredicateKind::VerifiedLocalDisclosureErasure
            }
        }
    }

    pub(super) fn digest(&self) -> Result<String, AttestationError> {
        self.validate()?;
        Ok(decision_digest(&serde_json_canonicalizer::to_vec(self)?))
    }

    pub(super) fn validate(&self) -> Result<(), AttestationError> {
        match self {
            Self::RetrievalSelection {
                trust_floor_basis_points,
                ..
            } if *trust_floor_basis_points > 10_000 => Err(AttestationError::InvalidProjection(
                "trust_floor_basis_points must be between 0 and 10000",
            )),
            Self::SynapticCapture {
                evaluated_count,
                captured_count,
                withheld_count,
                ..
            } if captured_count.saturating_add(*withheld_count) > *evaluated_count => {
                Err(AttestationError::InvalidProjection(
                    "captured_count + withheld_count must not exceed evaluated_count",
                ))
            }
            Self::CounterfactualReplayInfluence {
                baseline_count,
                counterfactual_count,
                withheld_slot_count,
                ..
            } if counterfactual_count > baseline_count || withheld_slot_count > baseline_count => {
                Err(AttestationError::InvalidProjection(
                    "counterfactual and withheld counts must not exceed baseline_count",
                ))
            }
            Self::VerifiedLocalDisclosureErasure { generation }
                if *generation == 0 || *generation > MAX_SAFE_CHAIN_SEQUENCE =>
            {
                Err(AttestationError::InvalidProjection(
                    "erasure generation must be a positive I-JSON-safe integer",
                ))
            }
            _ => Ok(()),
        }
    }
}

/// Identity-free projection of the stored mutable receipt.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RedactionSafeReceiptBindingV1 {
    pub(super) retrieved_count: u32,
    pub(super) suppressed_count: u32,
    pub(super) mutation_count: u32,
    pub(super) visible_memory_count: u32,
    pub(super) typed_evidence_kind: Option<ReceiptBindingEvidenceKind>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ReceiptBindingEvidenceKind {
    SynapticCapture,
    CounterfactualReplay,
    Backfill,
}

impl RedactionSafeReceiptBindingV1 {
    pub fn for_receipt(receipt: &Receipt) -> Result<Self, AttestationError> {
        let to_u32 =
            |n: usize| u32::try_from(n).map_err(|_| AttestationError::ReceiptBindingTooLarge);
        let typed_evidence_kind = match receipt.evidence.as_ref() {
            None => None,
            Some(ReceiptEvidence::SynapticCapture(_)) => {
                Some(ReceiptBindingEvidenceKind::SynapticCapture)
            }
            Some(ReceiptEvidence::CounterfactualReplay { .. }) => {
                Some(ReceiptBindingEvidenceKind::CounterfactualReplay)
            }
            Some(ReceiptEvidence::Backfill { .. }) => Some(ReceiptBindingEvidenceKind::Backfill),
        };
        Ok(Self {
            retrieved_count: to_u32(receipt.retrieved.len())?,
            suppressed_count: to_u32(receipt.suppressed.len())?,
            mutation_count: to_u32(receipt.mutations.len())?,
            visible_memory_count: to_u32(receipt_memory_ids(receipt).len())?,
            typed_evidence_kind,
        })
    }

    pub const fn retrieved_count(&self) -> u32 {
        self.retrieved_count
    }
    pub const fn suppressed_count(&self) -> u32 {
        self.suppressed_count
    }
    pub const fn mutation_count(&self) -> u32 {
        self.mutation_count
    }
    pub const fn visible_memory_count(&self) -> u32 {
        self.visible_memory_count
    }
    pub const fn typed_evidence_kind(&self) -> Option<ReceiptBindingEvidenceKind> {
        self.typed_evidence_kind
    }
}

/// Position of a new attestation in a hash-linked chain.
#[derive(Debug, Clone, Copy)]
pub enum AttestationChainPosition<'a> {
    Genesis,
    Successor(&'a ChainEntry),
}

/// Privacy-safe prepared attestation and its separate deletable disclosures.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedReceiptAttestation {
    pub(super) attestation: ReceiptAttestationV1,
    pub(super) disclosures: Vec<DisclosureMapping>,
}

impl PreparedReceiptAttestation {
    pub fn attestation(&self) -> &ReceiptAttestationV1 {
        &self.attestation
    }
    pub fn disclosures(&self) -> &[DisclosureMapping] {
        &self.disclosures
    }
    pub fn into_parts(self) -> (ReceiptAttestationV1, Vec<DisclosureMapping>) {
        (self.attestation, self.disclosures)
    }

    /// Bind this prepared predicate to the mutable receipt stored alongside it.
    pub fn bind_receipt(mut self, receipt: &mut Receipt) -> Result<Self, AttestationError> {
        receipt.receipt_id = self.attestation.receipt_id.as_str().to_string();
        self.attestation.predicate.receipt_binding =
            Some(RedactionSafeReceiptBindingV1::for_receipt(receipt)?);
        self.attestation.validate()?;
        Ok(self)
    }
}
