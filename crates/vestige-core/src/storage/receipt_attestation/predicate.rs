use super::{
    AttestationChainPosition, AttestationError, DateTime, Deserialize, HashSet,
    MAX_ATTESTATION_EVIDENCE, MAX_PRIVATE_IDENTIFIER_BYTES, MAX_SAFE_CHAIN_SEQUENCE, OpaqueChainId,
    OpaqueEvidenceSlot, OpaqueReceiptId, OpaqueRunId, PreparedReceiptAttestation,
    RECEIPT_ATTESTATION_SCHEMA_V1, RECEIPT_ATTESTATION_SIGNATURE_ALGORITHM_V1,
    RECEIPT_ATTESTATION_VERSION_V1, ReceiptClaimBoundary, ReceiptPredicateKind,
    RedactionSafeDecisionProjectionV1, RedactionSafeReceiptBindingV1, Serialize, Utc, decimal_u64,
    disclosure_commitment, normalized_utc, random_disclosure_nonce, require_bounded_nonempty,
    require_nonempty, validate_closed_code, validate_digest, validate_producer_code,
};

/// Immutable signed predicate for one decision receipt.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ReceiptAttestationV1 {
    pub(super) schema: String,
    pub(super) schema_version: u32,
    pub(super) signature_algorithm: String,
    pub(super) receipt_id: OpaqueReceiptId,
    #[serde(with = "normalized_utc")]
    pub(super) issued_at: DateTime<Utc>,
    pub(super) producer: ProducerIdentity,
    pub(super) operation: OperationIdentity,
    pub(super) chain: ChainLink,
    pub(super) predicate: ReceiptPredicate,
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

    pub(super) fn validate_pre_binding(&self) -> Result<(), AttestationError> {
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
    pub(super) name: String,
    pub(super) version: String,
    pub(super) build: String,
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

    pub(super) fn validate(&self) -> Result<(), AttestationError> {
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
    pub(super) kind: String,
    pub(super) opaque_run_id: OpaqueRunId,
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
    pub(super) chain_id: OpaqueChainId,
    #[serde(with = "decimal_u64")]
    pub(super) sequence: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) previous_entry_digest: Option<String>,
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
    pub(super) kind: ReceiptPredicateKind,
    pub(super) algorithm_version: String,
    pub(super) projection: RedactionSafeDecisionProjectionV1,
    pub(super) decision_digest: String,
    pub(super) evidence: Vec<EvidenceCommitment>,
    pub(super) claim_boundary: ReceiptClaimBoundary,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) receipt_binding: Option<RedactionSafeReceiptBindingV1>,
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
    pub(super) evidence_slot: OpaqueEvidenceSlot,
    pub(super) commitment: String,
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
    pub(super) receipt_id: OpaqueReceiptId,
    pub(super) evidence_slot: OpaqueEvidenceSlot,
    pub(super) memory_id: String,
    pub(super) nonce: [u8; 32],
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
