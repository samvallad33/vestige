//! Privacy-safe, cryptographically verifiable decision-receipt attestations.
//!
//! Signs an immutable, identity-free predicate containing receipt-local evidence
//! slots and salted commitments while keeping deletable [`DisclosureMapping`]
//! records outside the signed envelope.

use std::collections::HashSet;
use std::fmt;

use base64::Engine as _;
use base64::engine::general_purpose::{STANDARD, STANDARD_NO_PAD, URL_SAFE, URL_SAFE_NO_PAD};
use chrono::{DateTime, SecondsFormat, Utc};
use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use serde::de::{self, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Number, Value};
use uuid::{Uuid, Version};

use crate::trace::{Receipt, ReceiptEvidence};

pub const RECEIPT_ATTESTATION_SCHEMA_V1: &str = "urn:vestige:receipt-attestation:v1";
pub const RECEIPT_ATTESTATION_PAYLOAD_TYPE_V1: &str =
    "application/vnd.vestige.receipt+json;version=1";
pub const RECEIPT_ATTESTATION_SIGNATURE_ALGORITHM_V1: &str = "ed25519";
pub const RECEIPT_ATTESTATION_VERSION_V1: u32 = 1;

const PAYLOAD_DIGEST_CONTEXT: &str = "vestige.receipt.payload.v1";
const DECISION_DIGEST_CONTEXT: &str = "vestige.receipt.decision.v1";
const ENTRY_DIGEST_CONTEXT: &str = "vestige.receipt.entry.v1";
const DISCLOSURE_COMMITMENT_CONTEXT: &str = "vestige.receipt.disclosure.v1";
const PUBLIC_KEY_FINGERPRINT_CONTEXT: &str = "vestige.receipt.ed25519-key.v1";
const DISCLOSURE_NONCE_CONTEXT: &str = "vestige.receipt.disclosure-nonce.v1";

pub const MAX_DSSE_PAYLOAD_BYTES: usize = 1_048_576;
pub const MAX_DSSE_SIGNATURES: usize = 64;
pub const MAX_TRUSTED_SIGNING_KEYS: usize = 1_024;
pub const MAX_ATTESTATION_EVIDENCE: usize = 1_024;
pub const MAX_CLOSED_CODE_BYTES: usize = 128;
pub const MAX_PRODUCER_FIELD_BYTES: usize = 128;
pub const MAX_PRIVATE_IDENTIFIER_BYTES: usize = 1_024;
pub const MAX_SAFE_CHAIN_SEQUENCE: u64 = 9_007_199_254_740_991;

macro_rules! opaque_id {
    ($name:ident, $prefix:literal) => {
        #[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
        #[serde(transparent)]
        pub struct $name(String);

        impl $name {
            fn random() -> Self {
                Self(format!("{}_{}", $prefix, Uuid::new_v4().simple()))
            }

            pub fn as_str(&self) -> &str {
                &self.0
            }

            fn validate(&self, field: &'static str) -> Result<(), AttestationError> {
                validate_opaque_v4_id(field, &self.0, $prefix)
            }
        }
    };
}

opaque_id!(OpaqueReceiptId, "ratt");
opaque_id!(OpaqueRunId, "run");
opaque_id!(OpaqueChainId, "chain");
opaque_id!(OpaqueEvidenceSlot, "slot");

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
    const fn operation_kind(self) -> &'static str {
        match self {
            Self::RetrievalSelection => "retrieval_selection",
            Self::SynapticCapture => "synaptic_capture",
            Self::CounterfactualReplayInfluence => "counterfactual_replay_influence",
            Self::VerifiedLocalDisclosureErasure => "verified_local_disclosure_erasure",
        }
    }

    const fn claim_boundary(self) -> ReceiptClaimBoundary {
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

    fn digest(&self) -> Result<String, AttestationError> {
        self.validate()?;
        Ok(decision_digest(&serde_json_canonicalizer::to_vec(self)?))
    }

    fn validate(&self) -> Result<(), AttestationError> {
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
    retrieved_count: u32,
    suppressed_count: u32,
    mutation_count: u32,
    visible_memory_count: u32,
    typed_evidence_kind: Option<ReceiptBindingEvidenceKind>,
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
    attestation: ReceiptAttestationV1,
    disclosures: Vec<DisclosureMapping>,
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

/// Immutable signed predicate for one decision receipt.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ReceiptAttestationV1 {
    schema: String,
    schema_version: u32,
    signature_algorithm: String,
    receipt_id: OpaqueReceiptId,
    #[serde(with = "normalized_utc")]
    issued_at: DateTime<Utc>,
    producer: ProducerIdentity,
    operation: OperationIdentity,
    chain: ChainLink,
    predicate: ReceiptPredicate,
}

impl ReceiptAttestationV1 {
    /// Construct an identity-free attestation and fresh per-slot disclosure nonces.
    pub fn build<I, S>(
        issued_at: DateTime<Utc>,
        producer: ProducerIdentity,
        chain_position: AttestationChainPosition<'_>,
        algorithm_version: impl Into<String>,
        projection: RedactionSafeDecisionProjectionV1,
        private_memory_ids: I,
    ) -> Result<PreparedReceiptAttestation, AttestationError>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        producer.validate()?;
        let algorithm_version = algorithm_version.into();
        validate_closed_code("predicate.algorithmVersion", &algorithm_version)?;
        let private_memory_ids: Vec<String> =
            private_memory_ids.into_iter().map(Into::into).collect();
        if private_memory_ids.len() > MAX_ATTESTATION_EVIDENCE {
            return Err(AttestationError::TooMuchEvidence(private_memory_ids.len()));
        }
        for memory_id in &private_memory_ids {
            require_bounded_nonempty("privateMemoryId", memory_id, MAX_PRIVATE_IDENTIFIER_BYTES)?;
        }

        let receipt_id = OpaqueReceiptId::random();
        let (chain_id, sequence, previous_entry_digest) = match chain_position {
            AttestationChainPosition::Genesis => (OpaqueChainId::random(), 0, None),
            AttestationChainPosition::Successor(previous) => (
                previous.chain_id.clone(),
                previous
                    .sequence
                    .checked_add(1)
                    .ok_or(AttestationError::SequenceOutOfRange(u64::MAX))?,
                Some(previous.entry_digest.clone()),
            ),
        };
        let kind = projection.kind();
        let mut disclosures = Vec::with_capacity(private_memory_ids.len());
        let mut evidence = Vec::with_capacity(private_memory_ids.len());
        for memory_id in private_memory_ids {
            let disclosure = DisclosureMapping {
                receipt_id: receipt_id.clone(),
                evidence_slot: OpaqueEvidenceSlot::random(),
                memory_id,
                nonce: random_disclosure_nonce(),
            };
            evidence.push(disclosure.evidence_commitment());
            disclosures.push(disclosure);
        }
        let attestation = Self {
            schema: RECEIPT_ATTESTATION_SCHEMA_V1.to_string(),
            schema_version: RECEIPT_ATTESTATION_VERSION_V1,
            signature_algorithm: RECEIPT_ATTESTATION_SIGNATURE_ALGORITHM_V1.to_string(),
            receipt_id,
            issued_at,
            producer,
            operation: OperationIdentity {
                kind: kind.operation_kind().to_string(),
                opaque_run_id: OpaqueRunId::random(),
            },
            chain: ChainLink {
                chain_id,
                sequence,
                previous_entry_digest,
            },
            predicate: ReceiptPredicate {
                kind,
                algorithm_version,
                decision_digest: projection.digest()?,
                projection,
                evidence,
                claim_boundary: kind.claim_boundary(),
                receipt_binding: None,
            },
        };
        attestation.validate_pre_binding()?;
        Ok(PreparedReceiptAttestation {
            attestation,
            disclosures,
        })
    }

    pub fn receipt_id(&self) -> &OpaqueReceiptId {
        &self.receipt_id
    }
    pub const fn issued_at(&self) -> DateTime<Utc> {
        self.issued_at
    }
    pub fn producer(&self) -> &ProducerIdentity {
        &self.producer
    }
    pub fn operation(&self) -> &OperationIdentity {
        &self.operation
    }
    pub fn chain(&self) -> &ChainLink {
        &self.chain
    }
    pub fn predicate(&self) -> &ReceiptPredicate {
        &self.predicate
    }

    /// Validate invariants stricter than Serde's type checks.
    pub fn validate(&self) -> Result<(), AttestationError> {
        self.validate_pre_binding()?;
        if self.predicate.receipt_binding.is_none() {
            return Err(AttestationError::MissingReceiptBinding);
        }
        Ok(())
    }

    fn validate_pre_binding(&self) -> Result<(), AttestationError> {
        if self.schema != RECEIPT_ATTESTATION_SCHEMA_V1 {
            return Err(AttestationError::UnsupportedSchema(self.schema.clone()));
        }
        if self.schema_version != RECEIPT_ATTESTATION_VERSION_V1 {
            return Err(AttestationError::UnsupportedSchemaVersion(
                self.schema_version,
            ));
        }
        if self.signature_algorithm != RECEIPT_ATTESTATION_SIGNATURE_ALGORITHM_V1 {
            return Err(AttestationError::UnsupportedSignatureAlgorithm(
                self.signature_algorithm.clone(),
            ));
        }
        self.receipt_id.validate("receiptId")?;
        self.producer.validate()?;
        require_nonempty("operation.kind", &self.operation.kind)?;
        if self.operation.kind != self.predicate.kind.operation_kind() {
            return Err(AttestationError::OperationKindMismatch);
        }
        self.operation
            .opaque_run_id
            .validate("operation.opaqueRunId")?;
        self.chain.chain_id.validate("chain.chainId")?;
        validate_closed_code(
            "predicate.algorithmVersion",
            &self.predicate.algorithm_version,
        )?;
        self.predicate.projection.validate()?;
        if self.predicate.projection.kind() != self.predicate.kind {
            return Err(AttestationError::ProjectionKindMismatch);
        }
        if self.predicate.projection.digest()? != self.predicate.decision_digest {
            return Err(AttestationError::DecisionDigestMismatch);
        }
        validate_digest("predicate.decisionDigest", &self.predicate.decision_digest)?;
        if self.predicate.claim_boundary != self.predicate.kind.claim_boundary() {
            return Err(AttestationError::ClaimBoundaryMismatch);
        }
        if self.chain.sequence > MAX_SAFE_CHAIN_SEQUENCE {
            return Err(AttestationError::SequenceOutOfRange(self.chain.sequence));
        }
        match (self.chain.sequence, &self.chain.previous_entry_digest) {
            (0, None) => {}
            (0, Some(_)) => return Err(AttestationError::GenesisHasPredecessor),
            (_, None) => return Err(AttestationError::MissingPreviousEntryDigest),
            (_, Some(digest)) => validate_digest("chain.previousEntryDigest", digest)?,
        }
        if self.predicate.evidence.len() > MAX_ATTESTATION_EVIDENCE {
            return Err(AttestationError::TooMuchEvidence(
                self.predicate.evidence.len(),
            ));
        }
        let mut slots = HashSet::with_capacity(self.predicate.evidence.len());
        for evidence in &self.predicate.evidence {
            evidence
                .evidence_slot
                .validate("predicate.evidence.evidenceSlot")?;
            validate_digest("predicate.evidence.commitment", &evidence.commitment)?;
            if !slots.insert(evidence.evidence_slot.as_str()) {
                return Err(AttestationError::DuplicateEvidenceSlot(
                    evidence.evidence_slot.as_str().to_string(),
                ));
            }
        }
        Ok(())
    }
}

/// Deployment identity of the producer binary.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ProducerIdentity {
    name: String,
    version: String,
    build: String,
}

impl ProducerIdentity {
    pub fn new(
        name: impl Into<String>,
        version: impl Into<String>,
        build: impl Into<String>,
    ) -> Result<Self, AttestationError> {
        let value = Self {
            name: name.into(),
            version: version.into(),
            build: build.into(),
        };
        value.validate()?;
        Ok(value)
    }

    fn validate(&self) -> Result<(), AttestationError> {
        for (field, value) in [
            ("producer.name", self.name.as_str()),
            ("producer.version", self.version.as_str()),
            ("producer.build", self.build.as_str()),
        ] {
            validate_producer_code(field, value)?;
        }
        Ok(())
    }

    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn version(&self) -> &str {
        &self.version
    }
    pub fn build(&self) -> &str {
        &self.build
    }
}

/// Receipt-local operation identity.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct OperationIdentity {
    kind: String,
    opaque_run_id: OpaqueRunId,
}

impl OperationIdentity {
    pub fn kind(&self) -> &str {
        &self.kind
    }
    pub fn opaque_run_id(&self) -> &OpaqueRunId {
        &self.opaque_run_id
    }
}

/// Signed chain position.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ChainLink {
    chain_id: OpaqueChainId,
    #[serde(with = "decimal_u64")]
    sequence: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    previous_entry_digest: Option<String>,
}

impl ChainLink {
    pub fn chain_id(&self) -> &OpaqueChainId {
        &self.chain_id
    }
    pub const fn sequence(&self) -> u64 {
        self.sequence
    }
    pub fn previous_entry_digest(&self) -> Option<&str> {
        self.previous_entry_digest.as_deref()
    }
}

/// Privacy-safe evidence for the decision that produced the receipt.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ReceiptPredicate {
    kind: ReceiptPredicateKind,
    algorithm_version: String,
    projection: RedactionSafeDecisionProjectionV1,
    decision_digest: String,
    evidence: Vec<EvidenceCommitment>,
    claim_boundary: ReceiptClaimBoundary,
    #[serde(skip_serializing_if = "Option::is_none")]
    receipt_binding: Option<RedactionSafeReceiptBindingV1>,
}

impl ReceiptPredicate {
    pub const fn kind(&self) -> ReceiptPredicateKind {
        self.kind
    }
    pub fn algorithm_version(&self) -> &str {
        &self.algorithm_version
    }
    pub fn projection(&self) -> &RedactionSafeDecisionProjectionV1 {
        &self.projection
    }
    pub fn decision_digest(&self) -> &str {
        &self.decision_digest
    }
    pub fn evidence(&self) -> &[EvidenceCommitment] {
        &self.evidence
    }
    pub const fn claim_boundary(&self) -> ReceiptClaimBoundary {
        self.claim_boundary
    }
    pub fn receipt_binding(&self) -> Option<&RedactionSafeReceiptBindingV1> {
        self.receipt_binding.as_ref()
    }
}

/// One immutable evidence slot commitment.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct EvidenceCommitment {
    evidence_slot: OpaqueEvidenceSlot,
    commitment: String,
}

impl EvidenceCommitment {
    pub fn evidence_slot(&self) -> &OpaqueEvidenceSlot {
        &self.evidence_slot
    }
    pub fn commitment(&self) -> &str {
        &self.commitment
    }
}

/// Deletable mapping that selectively discloses one evidence commitment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DisclosureMapping {
    receipt_id: OpaqueReceiptId,
    evidence_slot: OpaqueEvidenceSlot,
    memory_id: String,
    nonce: [u8; 32],
}

impl DisclosureMapping {
    pub fn evidence_commitment(&self) -> EvidenceCommitment {
        EvidenceCommitment {
            evidence_slot: self.evidence_slot.clone(),
            commitment: disclosure_commitment(
                self.receipt_id.as_str(),
                self.evidence_slot.as_str(),
                &self.memory_id,
                &self.nonce,
            ),
        }
    }

    pub fn receipt_id(&self) -> &OpaqueReceiptId {
        &self.receipt_id
    }
    pub fn evidence_slot(&self) -> &OpaqueEvidenceSlot {
        &self.evidence_slot
    }
}

/// Standard DSSE JSON envelope.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DsseEnvelope {
    #[serde(rename = "payloadType")]
    pub payload_type: String,
    pub payload: String,
    pub signatures: Vec<DsseSignature>,
}

/// One DSSE signature record.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DsseSignature {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keyid: Option<String>,
    pub sig: String,
}

/// Output of deterministic canonicalization and signing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SignedReceiptAttestation {
    pub envelope: DsseEnvelope,
    pub payload_digest: String,
    pub entry_digest: String,
    pub public_key: [u8; 32],
    chain_entry: ChainEntry,
}

impl SignedReceiptAttestation {
    pub fn chain_entry(&self) -> &ChainEntry {
        &self.chain_entry
    }
}

/// Lifecycle state held in the trusted key registry.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SigningKeyStatus {
    Active,
    Retired,
    Revoked,
    Disabled,
}

/// Independently trusted Ed25519 key record.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct TrustedSigningKey {
    pub key_id: String,
    pub public_key: [u8; 32],
    pub status: SigningKeyStatus,
    pub valid_from: DateTime<Utc>,
    pub valid_until: Option<DateTime<Utc>>,
    pub revoked_at: Option<DateTime<Utc>>,
}

impl TrustedSigningKey {
    /// Evaluate policy at the signed, claimed issuance time.
    pub fn validity_at(&self, claimed_signing_time: DateTime<Utc>) -> SigningKeyValidity {
        if self.status == SigningKeyStatus::Disabled {
            return SigningKeyValidity::Disabled;
        }
        if claimed_signing_time < self.valid_from {
            return SigningKeyValidity::NotYetValid;
        }
        if self
            .valid_until
            .is_some_and(|until| claimed_signing_time >= until)
        {
            return SigningKeyValidity::Expired;
        }
        if self.status == SigningKeyStatus::Revoked {
            return match self.revoked_at {
                Some(revoked_at) if claimed_signing_time < revoked_at => {
                    SigningKeyValidity::ValidHistorical
                }
                _ => SigningKeyValidity::Revoked,
            };
        }
        if self
            .revoked_at
            .is_some_and(|revoked_at| claimed_signing_time >= revoked_at)
        {
            return SigningKeyValidity::Revoked;
        }
        if self.status == SigningKeyStatus::Retired {
            SigningKeyValidity::ValidHistorical
        } else {
            SigningKeyValidity::Valid
        }
    }

    /// Stable fingerprint for registry and checkpoint comparisons.
    pub fn public_key_fingerprint(&self) -> String {
        public_key_fingerprint(&self.public_key)
    }
}

/// Result of evaluating a key at the claimed signing time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SigningKeyValidity {
    Valid,
    ValidHistorical,
    NotYetValid,
    Expired,
    Revoked,
    Disabled,
}

/// Row and chain expectations supplied by trusted storage or an exported checkpoint.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VerificationContext {
    pub expected_receipt_id: Option<String>,
    pub expected_payload_digest: Option<String>,
    pub expected_entry_digest: Option<String>,
    pub expected_public_key_fingerprint: Option<String>,
    pub expected_chain_id: Option<String>,
    pub expected_sequence: Option<u64>,
    pub predecessor: PredecessorExpectation,
    pub predecessor_anchor: Option<TrustedPredecessorAnchor>,
    pub expected_terminal_head: Option<ExpectedTerminalHead>,
}

/// Caller knowledge about the immediately preceding chain entry.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum PredecessorExpectation {
    #[default]
    Unchecked,
    Genesis,
    Missing,
    Previous(ChainEntry),
}

/// Previously exported or externally anchored immediately preceding entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrustedPredecessorAnchor {
    pub chain_id: String,
    pub sequence: u64,
    pub entry_digest: String,
}

/// Independently held expectation for the terminal entry of an observed segment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpectedTerminalHead {
    pub chain_id: String,
    pub sequence: u64,
    pub entry_digest: String,
    pub public_key_fingerprint: Option<String>,
}

/// Detailed verification report for one immutable envelope.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VerificationReport {
    pub attestation: Option<ReceiptAttestationV1>,
    pub payload_digest: Option<String>,
    pub entry_digest: Option<String>,
    pub signature_valid: bool,
    pub canonical_payload: bool,
    pub key_validity: Option<SigningKeyValidity>,
    pub verified_key_id: Option<String>,
    pub verified_public_key_fingerprint: Option<String>,
    pub verified_signature_index: Option<usize>,
    pub anchored: bool,
    pub predecessor_anchored: bool,
    pub terminal_head_matched: bool,
    pub failures: Vec<VerificationFailure>,
    pub warnings: Vec<VerificationWarning>,
}

impl VerificationReport {
    pub fn is_valid(&self) -> bool {
        self.failures.is_empty()
    }
    pub fn is_anchored_valid(&self) -> bool {
        self.is_valid() && self.anchored
    }

    pub fn chain_entry(&self) -> Option<ChainEntry> {
        if !self.is_valid() || !self.signature_valid {
            return None;
        }
        let attestation = self.attestation.as_ref()?;
        Some(ChainEntry {
            receipt_id: attestation.receipt_id.clone(),
            chain_id: attestation.chain.chain_id.clone(),
            sequence: attestation.chain.sequence,
            previous_entry_digest: attestation.chain.previous_entry_digest.clone(),
            entry_digest: self.entry_digest.clone()?,
            signer_public_key_fingerprint: self.verified_public_key_fingerprint.clone()?,
        })
    }

    fn fail_once(&mut self, failure: VerificationFailure) {
        if !self.failures.contains(&failure) {
            self.failures.push(failure);
        }
    }

    fn warn_once(&mut self, warning: VerificationWarning) {
        if !self.warnings.contains(&warning) {
            self.warnings.push(warning);
        }
    }
}

/// Specific verification failures for API and dashboard diagnostics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VerificationFailure {
    UnsupportedPayloadType {
        actual: String,
    },
    MalformedPayloadBase64,
    PayloadTooLarge,
    MissingSignature,
    TooManySignatures {
        actual: usize,
        maximum: usize,
    },
    TooManyTrustedKeys {
        actual: usize,
        maximum: usize,
    },
    UnknownSigningKey {
        key_id: Option<String>,
    },
    KeyIdMismatch {
        envelope: String,
        trusted: String,
    },
    MalformedSignatureBase64,
    MalformedSignature,
    MalformedPublicKey,
    InvalidEd25519Signature,
    PayloadJsonPolicyViolation {
        reason: String,
    },
    CanonicalPayloadMismatch,
    PayloadSchemaInvalid {
        reason: String,
    },
    SchemaMismatch {
        actual: String,
    },
    SchemaVersionMismatch {
        actual: u32,
    },
    SignatureAlgorithmMismatch {
        actual: String,
    },
    PayloadDigestMismatch {
        expected: String,
        actual: String,
    },
    EntryDigestMismatch {
        expected: String,
        actual: String,
    },
    ReceiptIdMismatch {
        expected: String,
        actual: String,
    },
    PublicKeyMismatch {
        expected: String,
        actual: String,
    },
    ChainIdMismatch {
        expected: String,
        actual: String,
    },
    WrongSequence {
        expected: u64,
        actual: u64,
    },
    WrongPredecessor {
        expected: String,
        actual: Option<String>,
    },
    MissingPredecessor {
        sequence: u64,
    },
    WrongGenesis,
    KeyNotYetValid,
    KeyExpired,
    KeyRevoked,
    KeyDisabled,
    CheckpointMismatch,
    PredecessorAnchorMismatch,
    TerminalHeadMismatch,
}

/// Non-fatal assurance boundary warnings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VerificationWarning {
    UnanchoredChain,
    HistoricallyValidKey,
}

/// Structural construction and canonicalization errors.
#[derive(Debug, thiserror::Error)]
pub enum AttestationError {
    #[error("unsupported attestation schema: {0}")]
    UnsupportedSchema(String),
    #[error("unsupported attestation schema version: {0}")]
    UnsupportedSchemaVersion(u32),
    #[error("unsupported signature algorithm: {0}")]
    UnsupportedSignatureAlgorithm(String),
    #[error("required field is empty: {0}")]
    EmptyField(&'static str),
    #[error("field exceeds its byte bound: {field} ({actual} > {maximum})")]
    FieldTooLong {
        field: &'static str,
        actual: usize,
        maximum: usize,
    },
    #[error("field is not a closed implementation code: {0}")]
    InvalidClosedCode(&'static str),
    #[error("field is not a random opaque v4 identifier: {0}")]
    InvalidOpaqueId(&'static str),
    #[error("unsafe Unicode noncharacter in field: {0}")]
    UnicodeNoncharacter(&'static str),
    #[error("invalid lowercase BLAKE3 digest in {0}")]
    InvalidDigest(&'static str),
    #[error("chain sequence exceeds the I-JSON safe range: {0}")]
    SequenceOutOfRange(u64),
    #[error("genesis entry must not have a predecessor")]
    GenesisHasPredecessor,
    #[error("non-genesis entry requires a previous entry digest")]
    MissingPreviousEntryDigest,
    #[error("duplicate evidence slot: {0}")]
    DuplicateEvidenceSlot(String),
    #[error("operation kind does not match the typed predicate kind")]
    OperationKindMismatch,
    #[error("claim boundary does not match the typed predicate kind")]
    ClaimBoundaryMismatch,
    #[error("attestation evidence count exceeds the bound: {0}")]
    TooMuchEvidence(usize),
    #[error("invalid redaction-safe decision projection: {0}")]
    InvalidProjection(&'static str),
    #[error("key id must not be empty")]
    EmptyKeyId,
    #[error(
        "key id must be a 1..=128 byte ASCII code using only letters, digits, '.', '_', or '-'"
    )]
    InvalidKeyId,
    #[error("signed receipt is missing its redaction-safe receipt binding")]
    MissingReceiptBinding,
    #[error("decision projection kind does not match the typed predicate kind")]
    ProjectionKindMismatch,
    #[error("decision projection does not match its signed decision digest")]
    DecisionDigestMismatch,
    #[error("receipt binding contains more values than v1 can represent")]
    ReceiptBindingTooLarge,
    #[error("RFC 8785 canonicalization failed: {0}")]
    Canonicalization(#[from] serde_json::Error),
}

/// Produce RFC 8785 canonical bytes after enforcing v1 payload invariants.
pub fn canonical_attestation_bytes(
    attestation: &ReceiptAttestationV1,
) -> Result<Vec<u8>, AttestationError> {
    attestation.validate()?;
    Ok(serde_json_canonicalizer::to_vec(attestation)?)
}

/// Exact DSSE v1 pre-authentication encoding: `DSSEv1 SP len(type) SP type SP len(payload) SP payload`.
pub fn dsse_pae(payload_type: &str, payload: &[u8]) -> Vec<u8> {
    let pt = payload_type.as_bytes();
    let mut encoded = Vec::with_capacity(pt.len() + payload.len() + 32);
    encoded.extend_from_slice(format!("DSSEv1 {} ", pt.len()).as_bytes());
    encoded.extend_from_slice(pt);
    encoded.extend_from_slice(format!(" {} ", payload.len()).as_bytes());
    encoded.extend_from_slice(payload);
    encoded
}

/// Canonicalize and sign an attestation from a caller-managed 32-byte Ed25519 seed.
pub fn sign_attestation(
    attestation: &ReceiptAttestationV1,
    key_id: &str,
    signing_seed: &[u8; 32],
) -> Result<SignedReceiptAttestation, AttestationError> {
    validate_receipt_signing_key_id(key_id)?;
    let payload = canonical_attestation_bytes(attestation)?;
    let pae = dsse_pae(RECEIPT_ATTESTATION_PAYLOAD_TYPE_V1, &payload);
    let signing_key = SigningKey::from_bytes(signing_seed);
    let signature = signing_key.sign(&pae).to_bytes();
    let payload_digest = payload_digest(&payload);
    let entry_digest = entry_digest(
        RECEIPT_ATTESTATION_PAYLOAD_TYPE_V1,
        &payload,
        key_id,
        &signature,
    );
    let public_key = signing_key.verifying_key().to_bytes();
    let chain_entry = ChainEntry {
        receipt_id: attestation.receipt_id.clone(),
        chain_id: attestation.chain.chain_id.clone(),
        sequence: attestation.chain.sequence,
        previous_entry_digest: attestation.chain.previous_entry_digest.clone(),
        entry_digest: entry_digest.clone(),
        signer_public_key_fingerprint: public_key_fingerprint(&public_key),
    };
    Ok(SignedReceiptAttestation {
        envelope: DsseEnvelope {
            payload_type: RECEIPT_ATTESTATION_PAYLOAD_TYPE_V1.to_string(),
            payload: STANDARD.encode(&payload),
            signatures: vec![DsseSignature {
                keyid: Some(key_id.to_string()),
                sig: STANDARD.encode(signature),
            }],
        },
        payload_digest,
        entry_digest,
        public_key,
        chain_entry,
    })
}

/// Strictly verify one immutable envelope and all caller-supplied expectations.
pub fn verify_envelope(
    envelope: &DsseEnvelope,
    trusted_key: &TrustedSigningKey,
    context: &VerificationContext,
) -> VerificationReport {
    verify_envelope_with_keys(envelope, std::slice::from_ref(trusted_key), context)
}

struct VerifiedSignatureCandidate<'a> {
    signature_index: usize,
    trusted_key: &'a TrustedSigningKey,
    key_fingerprint: String,
    entry_digest: String,
}

/// Verify an envelope against an independently provisioned trust set.
pub fn verify_envelope_with_keys(
    envelope: &DsseEnvelope,
    trusted_keys: &[TrustedSigningKey],
    context: &VerificationContext,
) -> VerificationReport {
    let mut report = VerificationReport::default();
    if envelope.payload_type != RECEIPT_ATTESTATION_PAYLOAD_TYPE_V1 {
        report.fail_once(VerificationFailure::UnsupportedPayloadType {
            actual: envelope.payload_type.clone(),
        });
    }

    let payload = match decode_dsse_base64_bounded(&envelope.payload, MAX_DSSE_PAYLOAD_BYTES) {
        Ok(payload) => payload,
        Err(Base64DecodeError::Malformed) => {
            report.fail_once(VerificationFailure::MalformedPayloadBase64);
            return report;
        }
        Err(Base64DecodeError::TooLarge) => {
            report.fail_once(VerificationFailure::PayloadTooLarge);
            return report;
        }
    };
    let actual_payload_digest = payload_digest(&payload);
    report.payload_digest = Some(actual_payload_digest.clone());
    if let Some(expected) = &context.expected_payload_digest
        && expected != &actual_payload_digest
    {
        report.fail_once(VerificationFailure::PayloadDigestMismatch {
            expected: expected.clone(),
            actual: actual_payload_digest,
        });
    }

    if envelope.signatures.is_empty() {
        report.fail_once(VerificationFailure::MissingSignature);
        return finish_unanchored(report);
    }
    if envelope.signatures.len() > MAX_DSSE_SIGNATURES {
        report.fail_once(VerificationFailure::TooManySignatures {
            actual: envelope.signatures.len(),
            maximum: MAX_DSSE_SIGNATURES,
        });
        return finish_unanchored(report);
    }
    if trusted_keys.len() > MAX_TRUSTED_SIGNING_KEYS {
        report.fail_once(VerificationFailure::TooManyTrustedKeys {
            actual: trusted_keys.len(),
            maximum: MAX_TRUSTED_SIGNING_KEYS,
        });
        return finish_unanchored(report);
    }

    let pae = dsse_pae(&envelope.payload_type, &payload);
    let mut candidates = Vec::new();
    let mut first_unknown_key: Option<Option<String>> = None;
    let mut saw_malformed_base64 = false;
    let mut saw_malformed_signature = false;
    let mut saw_malformed_public_key = false;
    let mut saw_invalid_signature = false;
    for (signature_index, signature_record) in envelope.signatures.iter().enumerate() {
        let Ok(signature_bytes) = decode_dsse_base64_bounded(&signature_record.sig, 64) else {
            saw_malformed_base64 = true;
            continue;
        };
        let Ok(signature) = Signature::from_slice(&signature_bytes) else {
            saw_malformed_signature = true;
            continue;
        };
        let matching_keys: Vec<&TrustedSigningKey> =
            if let Some(key_id) = signature_record.keyid.as_deref() {
                let matches: Vec<_> = trusted_keys.iter().filter(|k| k.key_id == key_id).collect();
                if matches.is_empty() {
                    first_unknown_key.get_or_insert_with(|| Some(key_id.to_string()));
                    continue;
                }
                matches
            } else if trusted_keys.is_empty() {
                first_unknown_key.get_or_insert(None);
                continue;
            } else {
                trusted_keys.iter().collect()
            };
        for trusted_key in matching_keys {
            let Ok(verifying_key) = VerifyingKey::from_bytes(&trusted_key.public_key) else {
                saw_malformed_public_key = true;
                continue;
            };
            if verifying_key.verify_strict(&pae, &signature).is_err() {
                saw_invalid_signature = true;
                continue;
            }
            let key_id_component = signature_record.keyid.as_deref().unwrap_or("");
            candidates.push(VerifiedSignatureCandidate {
                signature_index,
                trusted_key,
                key_fingerprint: trusted_key.public_key_fingerprint(),
                entry_digest: entry_digest(
                    &envelope.payload_type,
                    &payload,
                    key_id_component,
                    &signature_bytes,
                ),
            });
        }
    }
    if candidates.is_empty() {
        let failure = if let Some(key_id) = first_unknown_key {
            VerificationFailure::UnknownSigningKey { key_id }
        } else if saw_malformed_base64 {
            VerificationFailure::MalformedSignatureBase64
        } else if saw_malformed_signature {
            VerificationFailure::MalformedSignature
        } else if saw_malformed_public_key {
            VerificationFailure::MalformedPublicKey
        } else if saw_invalid_signature {
            VerificationFailure::InvalidEd25519Signature
        } else {
            VerificationFailure::MissingSignature
        };
        report.fail_once(failure);
        return finish_unanchored(report);
    }
    report.signature_valid = true;

    let value = match parse_json_no_duplicates(&payload) {
        Ok(value) => value,
        Err(reason) => {
            report.fail_once(VerificationFailure::PayloadJsonPolicyViolation { reason });
            return finish_unanchored(report);
        }
    };
    match serde_json_canonicalizer::to_vec(&value) {
        Ok(canonical) if canonical == payload => report.canonical_payload = true,
        Ok(_) => report.fail_once(VerificationFailure::CanonicalPayloadMismatch),
        Err(error) => report.fail_once(VerificationFailure::PayloadJsonPolicyViolation {
            reason: error.to_string(),
        }),
    }

    let attestation: ReceiptAttestationV1 = match serde_json::from_value(value) {
        Ok(attestation) => attestation,
        Err(error) => {
            report.fail_once(VerificationFailure::PayloadSchemaInvalid {
                reason: error.to_string(),
            });
            return finish_unanchored(report);
        }
    };

    if let Some(expected) = &context.expected_entry_digest
        && candidates.iter().any(|c| &c.entry_digest == expected)
    {
        candidates.retain(|c| &c.entry_digest == expected);
    }
    let expected_fingerprint = context
        .expected_public_key_fingerprint
        .as_ref()
        .or_else(|| {
            context
                .expected_terminal_head
                .as_ref()
                .and_then(|head| head.public_key_fingerprint.as_ref())
        });
    if let Some(expected) = expected_fingerprint
        && candidates.iter().any(|c| &c.key_fingerprint == expected)
    {
        candidates.retain(|c| &c.key_fingerprint == expected);
    }
    let policy_valid = |c: &VerifiedSignatureCandidate<'_>| {
        matches!(
            c.trusted_key.validity_at(attestation.issued_at),
            SigningKeyValidity::Valid | SigningKeyValidity::ValidHistorical
        )
    };
    if candidates.iter().any(policy_valid) {
        candidates.retain(policy_valid);
    }
    let Some(candidate) = candidates.into_iter().min_by_key(|c| c.signature_index) else {
        return finish_unanchored(report);
    };
    let actual_entry_digest = candidate.entry_digest;
    let actual_key_fingerprint = candidate.key_fingerprint;
    report.entry_digest = Some(actual_entry_digest.clone());
    report.verified_key_id = Some(candidate.trusted_key.key_id.clone());
    report.verified_public_key_fingerprint = Some(actual_key_fingerprint.clone());
    report.verified_signature_index = Some(candidate.signature_index);

    if let Some(expected) = &context.expected_entry_digest
        && expected != &actual_entry_digest
    {
        report.fail_once(VerificationFailure::EntryDigestMismatch {
            expected: expected.clone(),
            actual: actual_entry_digest.clone(),
        });
    }
    if let Some(expected) = &context.expected_public_key_fingerprint
        && expected != &actual_key_fingerprint
    {
        report.fail_once(VerificationFailure::PublicKeyMismatch {
            expected: expected.clone(),
            actual: actual_key_fingerprint.clone(),
        });
    }
    if attestation.schema != RECEIPT_ATTESTATION_SCHEMA_V1 {
        report.fail_once(VerificationFailure::SchemaMismatch {
            actual: attestation.schema.clone(),
        });
    }
    if attestation.schema_version != RECEIPT_ATTESTATION_VERSION_V1 {
        report.fail_once(VerificationFailure::SchemaVersionMismatch {
            actual: attestation.schema_version,
        });
    }
    if attestation.signature_algorithm != RECEIPT_ATTESTATION_SIGNATURE_ALGORITHM_V1 {
        report.fail_once(VerificationFailure::SignatureAlgorithmMismatch {
            actual: attestation.signature_algorithm.clone(),
        });
    }
    if let Err(error) = attestation.validate() {
        let failure = match error {
            AttestationError::UnsupportedSchema(actual) => {
                VerificationFailure::SchemaMismatch { actual }
            }
            AttestationError::UnsupportedSchemaVersion(actual) => {
                VerificationFailure::SchemaVersionMismatch { actual }
            }
            AttestationError::UnsupportedSignatureAlgorithm(actual) => {
                VerificationFailure::SignatureAlgorithmMismatch { actual }
            }
            other => VerificationFailure::PayloadSchemaInvalid {
                reason: other.to_string(),
            },
        };
        report.fail_once(failure);
    }

    if let Some(expected) = &context.expected_receipt_id
        && expected != attestation.receipt_id.as_str()
    {
        report.fail_once(VerificationFailure::ReceiptIdMismatch {
            expected: expected.clone(),
            actual: attestation.receipt_id.as_str().to_string(),
        });
    }
    if let Some(expected) = &context.expected_chain_id
        && expected != attestation.chain.chain_id.as_str()
    {
        report.fail_once(VerificationFailure::ChainIdMismatch {
            expected: expected.clone(),
            actual: attestation.chain.chain_id.as_str().to_string(),
        });
    }
    if let Some(expected) = context.expected_sequence
        && expected != attestation.chain.sequence
    {
        report.fail_once(VerificationFailure::WrongSequence {
            expected,
            actual: attestation.chain.sequence,
        });
    }

    let key_validity = candidate.trusted_key.validity_at(attestation.issued_at);
    report.key_validity = Some(key_validity);
    match key_validity {
        SigningKeyValidity::Valid => {}
        SigningKeyValidity::ValidHistorical => {
            report.warn_once(VerificationWarning::HistoricallyValidKey);
        }
        SigningKeyValidity::NotYetValid => report.fail_once(VerificationFailure::KeyNotYetValid),
        SigningKeyValidity::Expired => report.fail_once(VerificationFailure::KeyExpired),
        SigningKeyValidity::Revoked => report.fail_once(VerificationFailure::KeyRevoked),
        SigningKeyValidity::Disabled => report.fail_once(VerificationFailure::KeyDisabled),
    }

    check_predecessor(&attestation, &context.predecessor, &mut report);
    if let Some(anchor) = context.predecessor_anchor.as_ref() {
        if matches_predecessor_anchor(
            anchor,
            attestation.chain.chain_id.as_str(),
            attestation.chain.sequence,
            attestation.chain.previous_entry_digest.as_deref(),
        ) {
            report.predecessor_anchored = true;
        } else {
            report.fail_once(VerificationFailure::PredecessorAnchorMismatch);
        }
    }
    if let Some(head) = context.expected_terminal_head.as_ref() {
        if matches_terminal_head(
            head,
            attestation.chain.chain_id.as_str(),
            attestation.chain.sequence,
            &actual_entry_digest,
            &actual_key_fingerprint,
        ) {
            report.terminal_head_matched = true;
        } else {
            report.fail_once(VerificationFailure::TerminalHeadMismatch);
        }
    }
    report.anchored = report.predecessor_anchored || report.terminal_head_matched;
    report.attestation = Some(attestation);
    finish_unanchored(report)
}

/// Domain-separated BLAKE3 digest of exact DSSE payload bytes.
pub fn payload_digest(payload: &[u8]) -> String {
    derive_digest(PAYLOAD_DIGEST_CONTEXT, &[payload])
}

fn decision_digest(decision_projection: &[u8]) -> String {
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
    receipt_id: OpaqueReceiptId,
    evidence_slot: OpaqueEvidenceSlot,
    commitment: String,
    erasure_proof_digest: String,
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
    receipt_id: OpaqueReceiptId,
    chain_id: OpaqueChainId,
    sequence: u64,
    previous_entry_digest: Option<String>,
    entry_digest: String,
    signer_public_key_fingerprint: String,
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

fn check_predecessor(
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

fn matches_predecessor_anchor(
    anchor: &TrustedPredecessorAnchor,
    chain_id: &str,
    sequence: u64,
    previous_digest: Option<&str>,
) -> bool {
    anchor.chain_id == chain_id
        && anchor.sequence.checked_add(1) == Some(sequence)
        && previous_digest == Some(anchor.entry_digest.as_str())
}

fn matches_terminal_head(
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

fn finish_unanchored(mut report: VerificationReport) -> VerificationReport {
    if !report.anchored {
        report.warn_once(VerificationWarning::UnanchoredChain);
    }
    report
}

fn require_nonempty(field: &'static str, value: &str) -> Result<(), AttestationError> {
    if value.trim().is_empty() {
        Err(AttestationError::EmptyField(field))
    } else if contains_unicode_noncharacter(value) {
        Err(AttestationError::UnicodeNoncharacter(field))
    } else {
        Ok(())
    }
}

fn require_bounded_nonempty(
    field: &'static str,
    value: &str,
    maximum: usize,
) -> Result<(), AttestationError> {
    require_nonempty(field, value)?;
    if value.len() > maximum {
        Err(AttestationError::FieldTooLong {
            field,
            actual: value.len(),
            maximum,
        })
    } else {
        Ok(())
    }
}

fn validate_closed_code(field: &'static str, value: &str) -> Result<(), AttestationError> {
    require_bounded_nonempty(field, value, MAX_CLOSED_CODE_BYTES)?;
    if value
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b':' | b'/'))
    {
        Ok(())
    } else {
        Err(AttestationError::InvalidClosedCode(field))
    }
}

/// Validate public signing-key identifiers before they enter a DSSE envelope or key registry.
pub fn validate_receipt_signing_key_id(key_id: &str) -> Result<(), AttestationError> {
    if key_id.is_empty() {
        return Err(AttestationError::EmptyKeyId);
    }
    if key_id.len() <= 128
        && key_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        Ok(())
    } else {
        Err(AttestationError::InvalidKeyId)
    }
}

fn receipt_memory_ids(receipt: &Receipt) -> HashSet<&str> {
    let mut ids: HashSet<&str> = receipt
        .retrieved
        .iter()
        .map(String::as_str)
        .chain(receipt.suppressed.iter().map(|e| e.id.as_str()))
        .chain(receipt.mutations.iter().map(|m| m.id.as_str()))
        .collect();
    match receipt.evidence.as_ref() {
        Some(ReceiptEvidence::SynapticCapture(ev)) => {
            ids.insert(ev.trigger.memory_id.as_str());
            ids.extend(ev.candidates.iter().filter_map(|c| c.memory_id.as_deref()));
        }
        Some(ReceiptEvidence::Backfill {
            failure_id,
            path_ids,
            candidates,
            ..
        }) => {
            ids.insert(failure_id.as_str());
            ids.extend(path_ids.iter().map(String::as_str));
            ids.extend(candidates.iter().map(|c| c.memory_id.as_str()));
        }
        None | Some(ReceiptEvidence::CounterfactualReplay { .. }) => {}
    }
    ids
}

fn validate_producer_code(field: &'static str, value: &str) -> Result<(), AttestationError> {
    require_bounded_nonempty(field, value, MAX_PRODUCER_FIELD_BYTES)?;
    if value
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b'+'))
    {
        Ok(())
    } else {
        Err(AttestationError::InvalidClosedCode(field))
    }
}

fn validate_opaque_v4_id(
    field: &'static str,
    value: &str,
    prefix: &str,
) -> Result<(), AttestationError> {
    let Some(encoded) = value.strip_prefix(prefix).and_then(|r| r.strip_prefix('_')) else {
        return Err(AttestationError::InvalidOpaqueId(field));
    };
    if encoded.len() == 32
        && encoded.bytes().all(|b| b.is_ascii_hexdigit())
        && Uuid::parse_str(encoded).ok().and_then(|u| u.get_version()) == Some(Version::Random)
    {
        Ok(())
    } else {
        Err(AttestationError::InvalidOpaqueId(field))
    }
}

fn validate_digest(field: &'static str, value: &str) -> Result<(), AttestationError> {
    if is_digest(value) {
        Ok(())
    } else {
        Err(AttestationError::InvalidDigest(field))
    }
}

fn is_digest(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn derive_digest(context: &str, parts: &[&[u8]]) -> String {
    let mut hasher = blake3::Hasher::new_derive_key(context);
    for part in parts {
        let len = u64::try_from(part.len()).unwrap_or(u64::MAX);
        hasher.update(&len.to_be_bytes());
        hasher.update(part);
    }
    hasher.finalize().to_hex().to_string()
}

fn random_disclosure_nonce() -> [u8; 32] {
    let mut hasher = blake3::Hasher::new_derive_key(DISCLOSURE_NONCE_CONTEXT);
    for _ in 0..4 {
        hasher.update(Uuid::new_v4().as_bytes());
    }
    let mut nonce = [0_u8; 32];
    hasher.finalize_xof().fill(&mut nonce);
    nonce
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Base64DecodeError {
    Malformed,
    TooLarge,
}

fn decode_dsse_base64_bounded(
    encoded: &str,
    maximum_decoded_bytes: usize,
) -> Result<Vec<u8>, Base64DecodeError> {
    let maximum_encoded = maximum_decoded_bytes
        .checked_add(2)
        .and_then(|v| v.checked_div(3))
        .and_then(|v| v.checked_mul(4))
        .and_then(|v| v.checked_add(4))
        .ok_or(Base64DecodeError::TooLarge)?;
    if encoded.len() > maximum_encoded {
        return Err(Base64DecodeError::TooLarge);
    }
    let decoded = STANDARD
        .decode(encoded)
        .or_else(|_| STANDARD_NO_PAD.decode(encoded))
        .or_else(|_| URL_SAFE.decode(encoded))
        .or_else(|_| URL_SAFE_NO_PAD.decode(encoded))
        .map_err(|_| Base64DecodeError::Malformed)?;
    if decoded.len() > maximum_decoded_bytes {
        Err(Base64DecodeError::TooLarge)
    } else {
        Ok(decoded)
    }
}

fn contains_unicode_noncharacter(value: &str) -> bool {
    value.chars().any(|ch| {
        let code = u32::from(ch);
        (0xFDD0..=0xFDEF).contains(&code) || code & 0xFFFF == 0xFFFE || code & 0xFFFF == 0xFFFF
    })
}

fn parse_json_no_duplicates(bytes: &[u8]) -> Result<Value, String> {
    let mut deserializer = serde_json::Deserializer::from_slice(bytes);
    let value = DuplicateCheckedValue::deserialize(&mut deserializer)
        .map_err(|e| e.to_string())?
        .0;
    deserializer.end().map_err(|e| e.to_string())?;
    Ok(value)
}

struct DuplicateCheckedValue(Value);

impl<'de> Deserialize<'de> for DuplicateCheckedValue {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(DuplicateCheckedVisitor)
    }
}

struct DuplicateCheckedVisitor;

impl<'de> Visitor<'de> for DuplicateCheckedVisitor {
    type Value = DuplicateCheckedValue;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("an I-JSON value without duplicate object keys")
    }

    fn visit_bool<E>(self, value: bool) -> Result<Self::Value, E> {
        Ok(DuplicateCheckedValue(Value::Bool(value)))
    }

    fn visit_i64<E: de::Error>(self, value: i64) -> Result<Self::Value, E> {
        if value.unsigned_abs() > MAX_SAFE_CHAIN_SEQUENCE {
            return Err(de::Error::custom("integer exceeds the I-JSON safe range"));
        }
        Ok(DuplicateCheckedValue(Value::Number(Number::from(value))))
    }

    fn visit_u64<E: de::Error>(self, value: u64) -> Result<Self::Value, E> {
        if value > MAX_SAFE_CHAIN_SEQUENCE {
            return Err(de::Error::custom("integer exceeds the I-JSON safe range"));
        }
        Ok(DuplicateCheckedValue(Value::Number(Number::from(value))))
    }

    fn visit_f64<E: de::Error>(self, value: f64) -> Result<Self::Value, E> {
        #[allow(
            clippy::cast_precision_loss,
            reason = "MAX_SAFE_CHAIN_SEQUENCE (2^53-1) is exact in f64"
        )]
        let max_safe = MAX_SAFE_CHAIN_SEQUENCE as f64;
        if value.abs() > max_safe {
            return Err(E::custom("number exceeds the I-JSON safe range"));
        }
        let number = Number::from_f64(value)
            .ok_or_else(|| E::custom("non-finite JSON number is forbidden"))?;
        Ok(DuplicateCheckedValue(Value::Number(number)))
    }

    fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
        self.visit_string(value.to_string())
    }

    fn visit_string<E: de::Error>(self, value: String) -> Result<Self::Value, E> {
        if contains_unicode_noncharacter(&value) {
            return Err(de::Error::custom(
                "Unicode noncharacters are forbidden by policy",
            ));
        }
        Ok(DuplicateCheckedValue(Value::String(value)))
    }

    fn visit_none<E>(self) -> Result<Self::Value, E> {
        Ok(DuplicateCheckedValue(Value::Null))
    }
    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(DuplicateCheckedValue(Value::Null))
    }

    fn visit_some<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        DuplicateCheckedValue::deserialize(deserializer)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut sequence: A) -> Result<Self::Value, A::Error> {
        let mut values = Vec::new();
        while let Some(value) = sequence.next_element::<DuplicateCheckedValue>()? {
            values.push(value.0);
        }
        Ok(DuplicateCheckedValue(Value::Array(values)))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut object: A) -> Result<Self::Value, A::Error> {
        let mut values = Map::new();
        while let Some(key) = object.next_key::<String>()? {
            if contains_unicode_noncharacter(&key) {
                return Err(de::Error::custom(
                    "Unicode noncharacters are forbidden in object keys",
                ));
            }
            if values.contains_key(&key) {
                return Err(de::Error::custom(format!("duplicate object key: {key}")));
            }
            values.insert(key, object.next_value::<DuplicateCheckedValue>()?.0);
        }
        Ok(DuplicateCheckedValue(Value::Object(values)))
    }
}

mod normalized_utc {
    use super::{DateTime, Deserialize, Deserializer, SecondsFormat, Utc, de};

    pub fn serialize<S: serde::Serializer>(
        value: &DateTime<Utc>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&value.to_rfc3339_opts(SecondsFormat::AutoSi, true))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<DateTime<Utc>, D::Error> {
        let encoded = String::deserialize(deserializer)?;
        let parsed = DateTime::parse_from_rfc3339(&encoded)
            .map_err(de::Error::custom)?
            .with_timezone(&Utc);
        let normalized = parsed.to_rfc3339_opts(SecondsFormat::AutoSi, true);
        if encoded != normalized {
            return Err(de::Error::custom(format!(
                "timestamp must be normalized UTC: expected {normalized}"
            )));
        }
        Ok(parsed)
    }
}

mod decimal_u64 {
    use super::{Deserialize, Deserializer, de};

    #[allow(
        clippy::trivially_copy_pass_by_ref,
        reason = "serde(with = decimal_u64) serialize signature requires &u64"
    )]
    pub fn serialize<S: serde::Serializer>(value: &u64, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&value.to_string())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<u64, D::Error> {
        let encoded = String::deserialize(deserializer)?;
        if encoded.is_empty()
            || (encoded.len() > 1 && encoded.starts_with('0'))
            || !encoded.bytes().all(|b| b.is_ascii_digit())
        {
            return Err(de::Error::custom(
                "sequence must be an unsigned decimal string without leading zeros",
            ));
        }
        encoded.parse().map_err(de::Error::custom)
    }
}
