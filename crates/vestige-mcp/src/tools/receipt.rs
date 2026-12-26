//! Unified receipt inspection and controlled context-ablation replay.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use chrono::{DateTime, Utc};
use serde::Deserialize;
use serde_json::{Value, json};
use vestige_core::advanced::git_records;
use vestige_core::advanced::retroactive_backfill::{
    BackfillCandidate, BackfillResult, FailureEvent, RetroactiveBackfill, extract_entities,
};
use vestige_core::storage::{ReceiptAttestationStatus, canonical_walk_json};
use vestige_core::{
    BACKFILL_RECEIPT_CLAIM_BOUNDARY, KnowledgeNode, REPLAY_CLAIM_BOUNDARY, Receipt,
    ReceiptEvidence, ReplayPrivacyState, SYNAPTIC_CAPTURE_CLAIM_BOUNDARY, Storage,
    WALK_RECEIPT_CLAIM_BOUNDARY, WALK_RECEIPT_SCHEMA_V1,
};

#[path = "receipt/walk_replay.rs"]
mod walk_replay;
use walk_replay::{execute_save_walk, execute_walk_replay};

const COUNTERFACTUAL_REPLAY_SCHEMA: &str =
    "https://vestige.dev/schemas/receipt/counterfactual-replay/v1";
const LEGACY_RECEIPT_CLAIM_BOUNDARY: &str = "This legacy receipt records retrieval metadata only; it carries no controlled-replay or synaptic-capture claim.";
const STRATA_WRITE_RECEIPT_CLAIM_BOUNDARY: &str = "This Strata effect receipt records one write the gate admitted to the hash-chained log: what it changed (mutations) and its payload digest. See attestation.verification for what was re-checked. It carries no controlled-replay or synaptic-capture claim.";
const STRATA_EFFECT_CLAIM_BOUNDARY: &str = "Recomputed from the hash-chained log: every segment's frame chain and every sealed segment's signed trailer is checked, the effect cites an Allow gate, and its payload digest matches the admitted frame. This is not an external timestamp or a truth claim.";

pub fn schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["get", "replay", "save_walk", "prove"],
                "description": "'get': one receipt with its replay-capsule summary. 'replay': on a Strata log, re-derive state from the log and the receipt and report any mismatch (read-only). Legacy engine only: withhold named evidence slots from a frozen capsule, or re-execute a saved walk receipt (id 'wr_…'). 'save_walk' (legacy engine only): freeze a walk parameter envelope as a digest-addressed walk receipt. 'prove': the signed proof bundle for one commit, an in-toto Statement in a DSSE envelope built only from the test witnesses Reflex recorded at that commit's tree, with the Failure Pairing closes edges and Operator stops of the same sessions."
            },
            "commit": {"type": "string", "description": "[prove] The commit to prove (default HEAD)."},
            "repoPath": {"type": "string", "description": "[prove] Absolute path of the git checkout."},
            "out": {
                "type": "string",
                "enum": ["file", "notes", "both", "none"],
                "description": "[prove] Write .vestige/proof/<tree>.intoto.jsonl (file, the default), a git note under refs/notes/vestige-proof, both, or none."
            },
            "receipt_id": {
                "type": "string",
                "description": "Receipt id. 'get' and counterfactual 'replay' need a retrieval receipt (with a frozen capsule for replay); walk 'replay' needs a walk receipt id ('wr_…'). Not used by 'save_walk'."
            },
            "withheld_slots": {
                "type": "array",
                "items": {"type": "string", "pattern": "^evidence_[1-9][0-9]*$"},
                "uniqueItems": true,
                "description": "[counterfactual replay; legacy engine only] Slots to remove from the frozen context; the lookup is never rerun."
            },
            "remove_edge": {
                "type": "string",
                "description": "[walk replay; legacy engine only] Candidate memory id or 'source->target' edge to filter out of the candidate pool before the re-run; the verdict delta between the unfiltered and filtered runs is reported. Never combined with withheld_slots."
            },
            "params": {
                "type": "object",
                "description": "[save_walk; legacy engine only] The walk parameter envelope to freeze (scope, failure_id, lookback_days, scan_limit, manual, …). Canonicalized (RFC 8785) and digested (blake3); the same envelope always yields the same receipt id."
            }
        },
        "required": ["action"],
        "additionalProperties": false,
        "oneOf": [
            {
                "properties": {"action": {"const": "get"}},
                "required": ["receipt_id"],
                "not": {"anyOf": [{"required": ["withheld_slots"]}, {"required": ["remove_edge"]}, {"required": ["params"]}]}
            },
            {
                "properties": {"action": {"const": "replay"}},
                "required": ["receipt_id"],
                "not": {"anyOf": [{"required": ["params"]}, {"allOf": [{"required": ["withheld_slots"]}, {"required": ["remove_edge"]}]}]}
            },
            {
                "properties": {"action": {"const": "prove"}},
                "required": ["repoPath"],
                "not": {"anyOf": [{"required": ["receipt_id"]}, {"required": ["withheld_slots"]}, {"required": ["remove_edge"]}, {"required": ["params"]}]}
            },
            {
                "properties": {"action": {"const": "save_walk"}},
                "required": ["params"],
                "not": {"anyOf": [{"required": ["receipt_id"]}, {"required": ["withheld_slots"]}, {"required": ["remove_edge"]}]}
            }
        ]
    })
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ReceiptArgs {
    action: String,
    #[serde(alias = "receiptId")]
    receipt_id: Option<String>,
    #[serde(alias = "withheldSlots")]
    withheld_slots: Option<Vec<String>>,
    #[serde(alias = "removeEdge")]
    remove_edge: Option<String>,
    params: Option<Value>,
    commit: Option<String>,
    #[serde(alias = "repoPath")]
    repo_path: Option<String>,
    out: Option<String>,
}

pub async fn execute(storage: &Arc<Storage>, args: Option<Value>) -> Result<Value, String> {
    let args: ReceiptArgs =
        serde_json::from_value(args.ok_or_else(|| "receipt requires arguments".to_string())?)
            .map_err(|error| format!("Invalid receipt arguments: {error}"))?;
    validate_args(&args)?;
    match args.action.as_str() {
        "get" => execute_get(storage, args.receipt_id.as_deref().unwrap_or_default()),
        "replay" => {
            let receipt_id = args.receipt_id.as_deref().unwrap_or_default();
            if crate::strata_memory::is_strata_backend(storage.as_ref())
                && !receipt_id.starts_with("wr_")
                && args.remove_edge.is_none()
            {
                if args
                    .withheld_slots
                    .as_ref()
                    .is_some_and(|slots| !slots.is_empty())
                {
                    return Err("withheld_slots do not apply to a Strata log replay".into());
                }
                return execute_strata_replay(storage, receipt_id);
            }
            if storage
                .get_walk_receipt(receipt_id)
                .map_err(|error| safe_storage_error("walk receipt lookup", &error))?
                .is_some()
            {
                execute_walk_replay(storage, receipt_id, args.remove_edge.as_deref())
            } else if receipt_id.starts_with("wr_") {
                Err(format!("Walk receipt '{receipt_id}' was not found"))
            } else if args.remove_edge.is_some() {
                Err("remove_edge is only valid when replaying a walk receipt (id 'wr_…')".into())
            } else {
                execute_replay(
                    storage,
                    receipt_id,
                    args.withheld_slots.as_deref().unwrap_or(&[]),
                )
            }
        }
        "save_walk" => execute_save_walk(storage, args.params.as_ref().unwrap_or(&Value::Null)),
        "prove" => {
            let out = super::prove::Out::parse(args.out.as_deref())?;
            let repo = PathBuf::from(args.repo_path.unwrap_or_default());
            let rev = args.commit.unwrap_or_else(|| "HEAD".to_string());
            let storage = Arc::clone(storage);
            tokio::task::spawn_blocking(move || super::prove::prove(&storage, &repo, &rev, out))
                .await
                .map_err(|e| format!("prove did not finish: {e}"))?
        }
        other => Err(format!(
            "Unknown receipt action '{other}'. Use get|replay|save_walk|prove."
        )),
    }
}

fn validate_args(args: &ReceiptArgs) -> Result<(), String> {
    let receipt_id = args.receipt_id.as_deref().unwrap_or_default();
    if (args.commit.is_some() || args.repo_path.is_some() || args.out.is_some())
        && args.action != "prove"
    {
        return Err("commit, repoPath and out are only valid for action='prove'".into());
    }
    match args.action.as_str() {
        "prove" => {
            if args.receipt_id.is_some()
                || args.withheld_slots.is_some()
                || args.remove_edge.is_some()
                || args.params.is_some()
            {
                return Err(
                    "prove takes commit, repoPath and out, and none of receipt_id, withheld_slots, remove_edge or params"
                        .into(),
                );
            }
            if !Path::new(args.repo_path.as_deref().unwrap_or_default()).is_absolute() {
                return Err("prove requires repoPath, the absolute path of a git checkout".into());
            }
        }
        "get" => {
            if receipt_id.trim().is_empty() {
                return Err("receipt_id must not be empty".into());
            }
            if args.withheld_slots.is_some() {
                return Err("withheld_slots is only valid for action='replay'".into());
            }
            if args.remove_edge.is_some() {
                return Err(
                    "remove_edge is only valid for action='replay' on a walk receipt".into(),
                );
            }
            if args.params.is_some() {
                return Err("params is only valid for action='save_walk'".into());
            }
        }
        "replay" => {
            if receipt_id.trim().is_empty() {
                return Err("receipt_id must not be empty".into());
            }
            if args.params.is_some() {
                return Err("params is only valid for action='save_walk'".into());
            }
            if args.withheld_slots.is_some() && args.remove_edge.is_some() {
                return Err(
                    "withheld_slots (counterfactual replay) and remove_edge (walk replay) cannot be combined"
                        .into(),
                );
            }
        }
        "save_walk" => {
            if args.receipt_id.is_some() {
                return Err("receipt_id is not valid for action='save_walk'".into());
            }
            if args.withheld_slots.is_some() || args.remove_edge.is_some() {
                return Err(
                    "withheld_slots and remove_edge are not valid for action='save_walk'".into(),
                );
            }
            let Some(params) = &args.params else {
                return Err("save_walk requires a params object".into());
            };
            if !params.is_object() {
                return Err("params must be a JSON object of backfill arguments".into());
            }
        }
        _ => {}
    }
    Ok(())
}

fn claim_boundary_for_receipt(receipt: &Receipt, strata: bool) -> &'static str {
    match &receipt.evidence {
        Some(ReceiptEvidence::CounterfactualReplay { .. }) => REPLAY_CLAIM_BOUNDARY,
        Some(ReceiptEvidence::SynapticCapture(_)) => SYNAPTIC_CAPTURE_CLAIM_BOUNDARY,
        Some(ReceiptEvidence::Backfill { .. }) => BACKFILL_RECEIPT_CLAIM_BOUNDARY,
        None if strata => STRATA_WRITE_RECEIPT_CLAIM_BOUNDARY,
        None => LEGACY_RECEIPT_CLAIM_BOUNDARY,
    }
}

fn safe_storage_error(operation: &str, error: &impl std::fmt::Display) -> String {
    let text = error.to_string();
    if [
        "pending_strata",
        "similarity_disabled",
        "verification failed",
        "strata halt",
        "gate_denied",
        "gate_held",
    ]
    .iter()
    .any(|pat| text.contains(pat))
    {
        return text;
    }
    tracing::warn!(%error, "receipt storage operation failed: {operation}");
    format!("Receipt {operation} is temporarily unavailable")
}

fn execute_get(storage: &Arc<Storage>, receipt_id: &str) -> Result<Value, String> {
    let is_strata = crate::strata_memory::is_strata_backend(storage.as_ref());
    if is_strata {
        crate::strata_memory::verify_log(storage.as_ref())?;
    }
    let receipt = storage
        .get_receipt(receipt_id)
        .map_err(|error| safe_storage_error("lookup", &error))?
        .ok_or_else(|| format!("Receipt '{receipt_id}' was not found"))?;
    let capsule = storage
        .get_retrieval_replay_capsule(receipt_id)
        .map_err(|error| safe_storage_error("lookup", &error))?;
    let claim_boundary = claim_boundary_for_receipt(&receipt, is_strata);
    let attestation = receipt_attestation_view(storage, receipt_id)?;
    Ok(json!({
        "action": "get",
        "receipt": receipt,
        "replayCapsule": capsule,
        "claimBoundary": claim_boundary,
        "attestation": attestation,
    }))
}

fn strata_effect_attestation(storage: &Arc<Storage>, receipt_id: &str) -> Result<Value, String> {
    let receipt = storage
        .get_receipt(receipt_id)
        .map_err(|error| safe_storage_error("attestation lookup", &error))?
        .ok_or_else(|| format!("Receipt '{receipt_id}' was not found"))?;
    let digest = receipt
        .mutations
        .first()
        .and_then(|m| m.note.as_deref())
        .unwrap_or("")
        .split_whitespace()
        .find_map(|part| part.strip_prefix("digest="))
        .unwrap_or("");
    if digest.len() != 64 || !digest.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!(
            "Receipt '{receipt_id}' has no proved payload digest"
        ));
    }
    // Strict live `gateAllowed`: verify live Strata effect admission (never hardcode true on failure).
    let live_effect_admitted = receipt_id
        .strip_prefix("eff-")
        .and_then(|hex| u64::from_str_radix(hex, 16).ok())
        .and_then(|seq| {
            crate::strata_memory::read_store(storage.as_ref(), |store| {
                store.effect_by_seq(seq).ok().flatten().is_some()
            })
        })
        .unwrap_or(false);
    let verification = match crate::strata_memory::verify_log(storage.as_ref()) {
        Ok(check) => json!({
            "locallyVerified": live_effect_admitted,
            "chainValid": true,
            "gateAllowed": live_effect_admitted,
            "payloadDigest": digest,
            "segmentsVerified": check.segments,
            "sealedSegmentsVerified": check.sealed_segments,
            "framesVerified": check.frames,
            "claimBoundary": STRATA_EFFECT_CLAIM_BOUNDARY,
        }),
        Err(failure) => json!({
            "locallyVerified": false,
            "chainValid": false,
            "gateAllowed": false,
            "payloadDigest": digest,
            "failure": failure,
            "claimBoundary": STRATA_EFFECT_CLAIM_BOUNDARY,
        }),
    };
    Ok(json!({
        "status": "strata_effect",
        "verification": verification,
    }))
}

fn receipt_attestation_view(storage: &Arc<Storage>, receipt_id: &str) -> Result<Value, String> {
    if crate::strata_memory::is_strata_backend(storage.as_ref()) {
        return strata_effect_attestation(storage, receipt_id);
    }
    let status = storage
        .receipt_attestation_status(receipt_id)
        .map_err(|error| safe_storage_error("attestation lookup", &error))?
        .ok_or_else(|| format!("Receipt '{receipt_id}' was not found"))?;
    if status == ReceiptAttestationStatus::LegacyUnsigned {
        return Ok(json!({
            "status": "legacy_unsigned",
            "verification": {
                "locallyVerified": false,
                "claimBoundary": "No DSSE envelope exists for this legacy receipt."
            }
        }));
    }
    let envelope = storage
        .get_receipt_attestation_envelope(receipt_id)
        .map_err(|error| safe_storage_error("attestation envelope lookup", &error))?
        .ok_or_else(|| "Signed receipt is missing its immutable DSSE envelope".to_string())?;
    let verification = storage
        .verify_stored_receipt_attestation(receipt_id)
        .map_err(|error| safe_storage_error("attestation verification", &error))?
        .ok_or_else(|| "Signed receipt is missing its verifiable DSSE state".to_string())?;
    let locally_verified = verification.is_valid();
    let report = verification.report;
    Ok(json!({
        "status": "signed_v1",
        "envelope": envelope,
        "verification": {
            "locallyVerified": locally_verified,
            "signatureValid": report.signature_valid,
            "canonicalPayload": report.canonical_payload,
            "receiptBindingValid": verification.receipt_binding_valid,
            "localChainRowMatched": report.anchored,
            "predecessorRowMatched": report.predecessor_anchored,
            "terminalHeadRowMatched": report.terminal_head_matched,
            "verifiedKeyId": report.verified_key_id,
            "verifiedPublicKeyFingerprint": report.verified_public_key_fingerprint,
            "keyValidity": report.key_validity.map(|v| format!("{v:?}").to_lowercase()),
            "failures": report.failures.iter().map(|f| format!("{f:?}")).collect::<Vec<_>>(),
            "warnings": report.warnings.iter().map(|w| format!("{w:?}")).collect::<Vec<_>>(),
            "claimBoundary": "Local verification checks immutable rows and registered keys; it does not establish external anchoring, trusted time, truth, completeness, or non-equivocation."
        }
    }))
}

fn linked_replay_receipt(
    storage: &Arc<Storage>,
    replay_id: &str,
) -> Result<Option<Receipt>, String> {
    let Some(replay) = storage
        .get_context_ablation_replay(replay_id)
        .map_err(|error| safe_storage_error("recovery", &error))?
    else {
        return Ok(None);
    };
    let Some(receipt_id) = replay.receipt_id else {
        return Ok(None);
    };
    storage
        .get_receipt(&receipt_id)
        .map_err(|error| safe_storage_error("recovery", &error))?
        .ok_or_else(|| "Replay receipt link is incomplete; retry the replay".to_string())
        .map(Some)
}

fn execute_strata_replay(storage: &Arc<Storage>, receipt_id: &str) -> Result<Value, String> {
    match storage.replay_receipt(receipt_id) {
        Ok(report) => Ok(report),
        Err(vestige_core::StorageError::NotFound(_))
            if storage.get_node(receipt_id).ok().flatten().is_some() =>
        {
            Err(format!(
                "imported_from_v3: memory '{receipt_id}' was imported by the upgrade and has no admitted write on this log to replay. The signed migration receipt covers it; `vestige strata-verify` checks that receipt."
            ))
        }
        Err(vestige_core::StorageError::NotFound(message)) => Err(message),
        Err(error) => {
            let owned = error.to_string();
            let text = owned
                .strip_prefix("Database error: ")
                .unwrap_or(owned.as_str());
            if [
                "mismatch",
                "blake3",
                "verification failed",
                "strata halt",
                "frame parse",
                "trailer",
                "segment header",
            ]
            .iter()
            .any(|pat| text.contains(pat))
            {
                Err(text.to_string())
            } else {
                Err(safe_storage_error("replay", &error))
            }
        }
    }
}

fn execute_replay(
    storage: &Arc<Storage>,
    source_receipt_id: &str,
    withheld_slots: &[String],
) -> Result<Value, String> {
    let durable = storage
        .create_context_ablation_replay(source_receipt_id, withheld_slots)
        .map_err(|error| safe_storage_error("creation", &error))?;
    if durable.replay.privacy_state != ReplayPrivacyState::Active {
        return Err("Replay evidence is no longer available under current privacy state".into());
    }
    let result = durable
        .replay
        .result
        .clone()
        .ok_or_else(|| "Replay evidence is unavailable".to_string())?;

    let (receipt, reused_existing_receipt) = if let Some(receipt_id) = &durable.replay.receipt_id {
        storage
            .get_receipt(receipt_id)
            .map_err(|error| safe_storage_error("lookup", &error))?
            .ok_or_else(|| "Replay receipt link is incomplete; retry the replay".to_string())
            .map(|receipt| (receipt, true))?
    } else {
        let receipt = Receipt::build(
            Utc::now(),
            "replay",
            Vec::new(),
            Vec::new(),
            Vec::new(),
            &[result.counterfactual.trust_floor],
            Vec::new(),
        )
        .with_evidence(ReceiptEvidence::CounterfactualReplay {
            schema: COUNTERFACTUAL_REPLAY_SCHEMA.to_string(),
            schema_version: 1,
            replay_id: durable.replay.replay_id.clone(),
            capsule_id: durable.replay.capsule_id.clone(),
            result: result.clone(),
        });
        match storage.save_counterfactual_replay_receipt(
            &durable.replay.replay_id,
            &receipt,
            None,
            Some("receipt"),
        ) {
            Ok(()) => (receipt, false),
            Err(error) => {
                tracing::warn!(
                    %error,
                    replay_id = %durable.replay.replay_id,
                    "replay receipt persistence failed; checking for a concurrently linked receipt"
                );
                linked_replay_receipt(storage, &durable.replay.replay_id)?
                    .ok_or_else(|| {
                        "Replay receipt could not be persisted or recovered; retry the replay"
                            .to_string()
                    })
                    .map(|receipt| (receipt, true))?
            }
        }
    };

    Ok(json!({
        "action": "replay",
        "sourceReceiptId": source_receipt_id,
        "replayId": durable.replay.replay_id,
        "receiptId": receipt.receipt_id,
        "reusedExisting": durable.reused_existing || reused_existing_receipt,
        "receipt": receipt,
        "result": result,
        "claimBoundary": REPLAY_CLAIM_BOUNDARY,
    }))
}
