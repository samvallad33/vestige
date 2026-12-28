use super::*;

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
    pub(super) chain_entry: ChainEntry,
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

    pub(super) fn fail_once(&mut self, failure: VerificationFailure) {
        if !self.failures.contains(&failure) {
            self.failures.push(failure);
        }
    }

    pub(super) fn warn_once(&mut self, warning: VerificationWarning) {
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
