use super::{
    ActorProvenance, Arc, AttestationChainPosition, BACKFILL_RECEIPT_CLAIM_BOUNDARY,
    BACKFILL_RECEIPT_SCHEMA_V1, BTreeSet, BackfillCandidateEvidence, DisclosureMapping,
    ProducerIdentity, RECEIPT_ATTESTATION_ALGORITHM_V1, RECEIPT_SIGNING_KEY_ID_ENV,
    RECEIPT_SIGNING_SEED_PATH_ENV, Receipt, ReceiptAttestationV1, ReceiptEvidence,
    RedactionSafeDecisionProjectionV1, SignedReceiptAttestation, SignedReceiptWrite,
    SigningKeyStatus, Storage, SuppressedReceiptEntry, Utc, Value, build_replay_capsule_draft, env,
    extract_suppressed, final_returned_replay_evidence, is_retrieval_tool, json, jstr_vec,
    load_receipt_signing_seed, sign_attestation,
};

#[derive(Debug)]
pub(super) struct ReceiptSigner {
    pub(super) key_id: String,
    pub(super) seed: [u8; 32],
}

pub(super) fn configured_receipt_signer(
    storage: &Arc<Storage>,
) -> Result<Option<ReceiptSigner>, String> {
    let key_id = env::var(RECEIPT_SIGNING_KEY_ID_ENV).ok();
    let seed_path = env::var_os(RECEIPT_SIGNING_SEED_PATH_ENV);
    match (key_id, seed_path) {
        (None, None) => Ok(None),
        (Some(key_id), Some(seed_path)) if !key_id.trim().is_empty() => {
            let seed = load_receipt_signing_seed(std::path::Path::new(&seed_path))
                .map_err(|error| format!("receipt signing seed is unavailable: {error}"))?;
            let registered = storage
                .registered_receipt_signing_key(&key_id)
                .map_err(|error| format!("receipt signing key lookup failed: {error}"))?
                .ok_or_else(|| {
                    format!(
                        "receipt signing key '{key_id}' is not registered; register its public key before enabling signing"
                    )
                })?;
            if registered.status != SigningKeyStatus::Active {
                return Err(format!(
                    "receipt signing key '{key_id}' is not active for new receipts"
                ));
            }
            let public_key = ed25519_dalek::SigningKey::from_bytes(&seed)
                .verifying_key()
                .to_bytes();
            if public_key != registered.public_key {
                return Err(format!(
                    "receipt signing seed does not match registered public key '{key_id}'"
                ));
            }
            Ok(Some(ReceiptSigner { key_id, seed }))
        }
        _ => Err(format!(
            "receipt signing requires both {RECEIPT_SIGNING_KEY_ID_ENV} and {RECEIPT_SIGNING_SEED_PATH_ENV}, or neither"
        )),
    }
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "clamped [0.0, 1.0] * 10_000.0 fits exactly in 0..=10_000 (u16)"
)]
pub(super) fn basis_points_u16(value: f64) -> u16 {
    (value.clamp(0.0, 1.0) * 10_000.0).round() as u16
}

pub(super) fn retrieval_projection(
    receipt: &Receipt,
) -> Result<RedactionSafeDecisionProjectionV1, String> {
    let count = |name: &str, value: usize| {
        u32::try_from(value).map_err(|_| format!("receipt {name} exceeds the attestation bound"))
    };
    if !receipt.trust_floor.is_finite() {
        return Err("receipt trust floor is not finite".into());
    }
    Ok(RedactionSafeDecisionProjectionV1::RetrievalSelection {
        returned_count: count("retrieved count", receipt.retrieved.len())?,
        suppressed_count: count("suppressed count", receipt.suppressed.len())?,
        mutation_count: count("mutation count", receipt.mutations.len())?,
        trust_floor_basis_points: basis_points_u16(receipt.trust_floor),
    })
}

pub(super) fn receipt_memory_ids(receipt: &Receipt) -> Vec<String> {
    let mut ids = BTreeSet::new();
    ids.extend(receipt.retrieved.iter().cloned());
    ids.extend(receipt.suppressed.iter().map(|entry| entry.id.clone()));
    ids.extend(receipt.mutations.iter().map(|mutation| mutation.id.clone()));
    ids.into_iter().collect()
}

pub(super) fn sign_retrieval_receipt(
    storage: &Arc<Storage>,
    signer: &ReceiptSigner,
    receipt: &mut Receipt,
) -> Result<
    (
        ReceiptAttestationV1,
        Vec<DisclosureMapping>,
        SignedReceiptAttestation,
    ),
    String,
> {
    let predecessor = storage
        .latest_receipt_chain_entry()
        .map_err(|error| format!("receipt chain lookup failed: {error}"))?;
    let chain_position = predecessor.as_ref().map_or(
        AttestationChainPosition::Genesis,
        AttestationChainPosition::Successor,
    );
    let prepared = ReceiptAttestationV1::build(
        Utc::now(),
        ProducerIdentity::new(
            "vestige-mcp",
            env!("CARGO_PKG_VERSION"),
            "receipt-runtime-v1",
        )
        .map_err(|error| format!("receipt producer identity is invalid: {error}"))?,
        chain_position,
        RECEIPT_ATTESTATION_ALGORITHM_V1,
        retrieval_projection(receipt)?,
        receipt_memory_ids(receipt),
    )
    .map_err(|error| format!("receipt attestation build failed: {error}"))?;
    let (attestation, disclosures) = prepared
        .bind_receipt(receipt)
        .map_err(|error| format!("receipt attestation binding failed: {error}"))?
        .into_parts();
    let signed = sign_attestation(&attestation, &signer.key_id, &signer.seed)
        .map_err(|error| format!("receipt attestation signing failed: {error}"))?;
    Ok((attestation, disclosures, signed))
}

/// Build a [`Receipt`] from a retrieval or backfill tool's response JSON, persist it, and return JSON.
pub fn build_and_save_receipt(
    storage: &Arc<Storage>,
    run_id: &str,
    tool: &str,
    result: &serde_json::Value,
    actor_provenance: Option<ActorProvenance>,
) -> Option<serde_json::Value> {
    if tool == "backfill" {
        return build_and_save_backfill_receipt(storage, run_id, result);
    }
    if !is_retrieval_tool(tool) {
        return None;
    }

    let (_, returned_evidence) = final_returned_replay_evidence(tool, result)?;
    let retrieved: Vec<String> = returned_evidence
        .iter()
        .map(|evidence| evidence.memory_id.to_string())
        .collect();
    let trust_scores: Vec<f64> = returned_evidence
        .iter()
        .map(|evidence| evidence.trust_score)
        .collect();
    let suppressed: Vec<SuppressedReceiptEntry> = extract_suppressed(result)
        .into_iter()
        .map(|(id, reason)| SuppressedReceiptEntry::new(id, reason))
        .collect();
    let activation_path = result.get("reasoning").and_then(Value::as_str).map_or_else(
        || {
            if retrieved.len() > 1 {
                vec![retrieved.join(" -> ")]
            } else {
                Vec::new()
            }
        },
        |s| vec![s.to_string()],
    );

    let mut receipt = Receipt::build(
        Utc::now(),
        run_id,
        retrieved,
        suppressed,
        activation_path,
        &trust_scores,
        Vec::new(),
    );
    if let Some(provenance) = actor_provenance {
        receipt = receipt.with_actor_provenance(provenance);
    }

    let signing_result = configured_receipt_signer(storage).and_then(|signer| {
        let capsule_and_save = |receipt: &Receipt,
                                signed: Option<(
            &ReceiptAttestationV1,
            &[DisclosureMapping],
            &SignedReceiptAttestation,
        )>|
         -> Result<(), String> {
            let capsule = build_replay_capsule_draft(&receipt.receipt_id, tool, result)
                .ok_or_else(|| "retrieval receipt has no replayable final evidence".to_string())?;
            match signed {
                Some((attestation, disclosures, signed)) => storage
                    .save_signed_retrieval_receipt_with_replay_capsule_atomic(
                        SignedReceiptWrite {
                            receipt,
                            attestation,
                            signed,
                            disclosures,
                            run_id: Some(run_id),
                            tool: Some(tool),
                            query: None,
                        },
                        &capsule,
                    )
                    .map(|_| ())
                    .map_err(|error| format!("atomic signed receipt save failed: {error}")),
                None => storage
                    .save_retrieval_receipt_with_replay_capsule(
                        receipt,
                        Some(run_id),
                        Some(tool),
                        &capsule,
                    )
                    .map(|_| ())
                    .map_err(|error| format!("atomic receipt save failed: {error}")),
            }
        };
        match signer {
            Some(signer) => {
                let (attestation, disclosures, signed) =
                    sign_retrieval_receipt(storage, &signer, &mut receipt)?;
                capsule_and_save(&receipt, Some((&attestation, &disclosures, &signed)))
            }
            None => capsule_and_save(&receipt, None),
        }
    });
    if let Err(error) = signing_result {
        tracing::warn!("atomic receipt persistence failed: {error}");
        return Some(json!({
            "persistence": "unavailable",
            "claimBoundary": "Receipt evidence was not persisted; no durable receipt is claimed.",
            "message": "Receipt persistence is temporarily unavailable. Retry the retrieval to obtain durable evidence."
        }));
    }
    Some(serde_json::to_value(&receipt).unwrap_or(Value::Null))
}

pub(super) fn build_and_save_backfill_receipt(
    storage: &Arc<Storage>,
    run_id: &str,
    result: &Value,
) -> Option<Value> {
    if !result.get("triggered")?.as_bool()? {
        return None;
    }
    let failure = result.get("failure")?;
    let failure_id = failure.get("id")?.as_str()?.to_string();
    let failure_preview = failure
        .get("content_preview")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let candidates: Vec<BackfillCandidateEvidence> = result
        .get("causes")
        .and_then(Value::as_array)?
        .iter()
        .filter_map(|cause| {
            Some(BackfillCandidateEvidence {
                memory_id: cause.get("memory_id")?.as_str()?.to_string(),
                content_preview: cause
                    .get("content_preview")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
                shared_entities: jstr_vec(cause, "shared_entities"),
                age_days_before_failure: cause
                    .get("age_days_before_failure")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0),
                similarity_rank: cause
                    .get("similarity_rank")
                    .and_then(Value::as_u64)
                    .and_then(|rank| usize::try_from(rank).ok()),
                backfill_score: cause
                    .get("backfill_score")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0),
                promoted: cause
                    .get("promoted")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                candidate_edge_persisted: cause
                    .get("candidate_edge_persisted")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
            })
        })
        .collect();
    if candidates.is_empty() {
        return None;
    }
    let retrieved: Vec<String> = candidates.iter().map(|c| c.memory_id.clone()).collect();
    let activation_path: Vec<String> = candidates
        .iter()
        .map(|c| format!("{} -> {failure_id}", c.memory_id))
        .collect();
    let mutations = candidates
        .iter()
        .filter(|c| c.promoted)
        .map(|c| vestige_core::ReceiptMutation {
            id: c.memory_id.clone(),
            kind: "backfill_candidate_promoted".to_string(),
            note: Some("Promoted after an explicit-entity backward candidate match".to_string()),
        })
        .collect();
    let receipt = Receipt::build(
        Utc::now(),
        run_id,
        retrieved,
        Vec::new(),
        activation_path,
        &[],
        mutations,
    )
    .with_evidence(ReceiptEvidence::Backfill {
        schema: BACKFILL_RECEIPT_SCHEMA_V1.to_string(),
        schema_version: 1,
        failure_id,
        failure_preview,
        scanned: usize::try_from(result.get("scanned").and_then(Value::as_u64).unwrap_or(0))
            .unwrap_or(usize::MAX),
        lookback_days: result
            .get("lookback_days")
            .and_then(Value::as_i64)
            .unwrap_or(30),
        baseline: "embedding cosine rank within the scanned candidate set".to_string(),
        path_ids: jstr_vec(result, "path_ids"),
        candidates,
        claim_boundary: BACKFILL_RECEIPT_CLAIM_BOUNDARY.to_string(),
    });
    if let Err(error) = storage.save_receipt(&receipt, Some(run_id), Some("backfill"), None) {
        tracing::warn!(%error, "backfill receipt save failed");
    }
    Some(serde_json::to_value(receipt).unwrap_or(Value::Null))
}
