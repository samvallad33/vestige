use super::{
    AttestationError, Base64DecodeError, DsseEnvelope, MAX_DSSE_PAYLOAD_BYTES, MAX_DSSE_SIGNATURES,
    MAX_TRUSTED_SIGNING_KEYS, RECEIPT_ATTESTATION_PAYLOAD_TYPE_V1, RECEIPT_ATTESTATION_SCHEMA_V1,
    RECEIPT_ATTESTATION_SIGNATURE_ALGORITHM_V1, RECEIPT_ATTESTATION_VERSION_V1,
    ReceiptAttestationV1, Signature, SigningKeyValidity, TrustedSigningKey, VerificationContext,
    VerificationFailure, VerificationReport, VerificationWarning, VerifyingKey, check_predecessor,
    decode_dsse_base64_bounded, dsse_pae, entry_digest, finish_unanchored,
    matches_predecessor_anchor, matches_terminal_head, parse_json_no_duplicates, payload_digest,
};

pub(super) struct VerifiedSignatureCandidate<'a> {
    pub(super) signature_index: usize,
    pub(super) trusted_key: &'a TrustedSigningKey,
    pub(super) key_fingerprint: String,
    pub(super) entry_digest: String,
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
