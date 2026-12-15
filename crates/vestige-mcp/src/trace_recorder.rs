//! # Trace Recorder — MCP black-box trace, Memory PR risk gate, and retrieval receipt persistence.

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::sync::{Arc, OnceLock};

use chrono::Utc;
use serde_json::{Value, json};
use tokio::sync::broadcast;

use crate::dashboard::events::VestigeEvent;
use vestige_core::storage::{
    SignedReceiptWrite, load_receipt_signing_seed,
    receipt_attestation::{
        AttestationChainPosition, DisclosureMapping, ProducerIdentity, ReceiptAttestationV1,
        RedactionSafeDecisionProjectionV1, SignedReceiptAttestation, SigningKeyStatus,
        sign_attestation,
    },
};
use vestige_core::{
    ActorProvenance, BACKFILL_RECEIPT_CLAIM_BOUNDARY, BACKFILL_RECEIPT_SCHEMA_V1,
    BackfillCandidateEvidence, MemoryPr, MemoryPrKind, MemoryPrStatus, MemoryTraceEvent,
    REPLAY_SELECTION_BOUNDARY, Receipt, ReceiptEvidence, ReplayDecayRisk,
    RetrievalReplayCapsuleDraft, RetrievalReplayItemDraft, ReviewMode, RiskClass, RiskSignal,
    Storage, SuppressReason, SuppressedReceiptEntry, WriteContext, WriteSource, classify_write,
    private_evidence_digest, replay_evidence_slot, replay_policy_digest,
};

const RECEIPT_SIGNING_KEY_ID_ENV: &str = "VESTIGE_RECEIPT_SIGNING_KEY_ID";
const RECEIPT_SIGNING_SEED_PATH_ENV: &str = "VESTIGE_RECEIPT_SIGNING_SEED_PATH";
const RECEIPT_ATTESTATION_ALGORITHM_V1: &str = "mcp-retrieval-receipt-v1";
const REDACTED_SMART_INGEST_SECRET_ARGS_HASH: &str = "redacted_secret_input";

fn is_write_tool(tool: &str) -> bool {
    matches!(
        tool,
        "remember"
            | "curate"
            | "smart_ingest"
            | "ingest"
            | "session_checkpoint"
            | "memory"
            | "codebase"
            | "purge"
    )
}

fn is_write_decision(label: &str) -> bool {
    matches!(
        label,
        "create"
            | "created"
            | "update"
            | "updated"
            | "supersede"
            | "superseded"
            | "reinforce"
            | "reinforced"
            | "merge"
            | "merged"
            | "replace"
            | "replaced"
            | "add_context"
            | "edit"
            | "edited"
            | "promote"
            | "promoted"
            | "demote"
            | "demoted"
            | "remember_pattern"
            | "remember_decision"
            | "remembered"
            | "purge"
            | "purged"
            | "delete"
            | "deleted"
            | "forget"
            | "forgotten"
    )
}

fn is_destructive_decision(label: &str) -> bool {
    matches!(
        label,
        "purge" | "purged" | "delete" | "deleted" | "forget" | "forgotten"
    )
}

fn is_retrieval_tool(tool: &str) -> bool {
    matches!(
        tool,
        "recall" | "deep_reference" | "cross_reference" | "search"
    )
}

fn fnv1a_hex(bytes: &[u8]) -> String {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = FNV_OFFSET;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    format!("{hash:016x}")
}

fn jstr_vec(val: &Value, key: &str) -> Vec<String> {
    val.get(key)
        .and_then(Value::as_array)
        .map_or_default(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect()
        })
}

/// Read the persisted [`ReviewMode`] for this brain (`<data_dir>/review_mode.json`).
pub fn read_review_mode(storage: &Arc<Storage>) -> vestige_core::ReviewMode {
    let mode = read_review_mode_setting(storage);
    if !matches!(mode, ReviewMode::Fast)
        && crate::strata_memory::is_strata_backend(storage.as_ref())
    {
        static WARNED: std::sync::Once = std::sync::Once::new();
        WARNED.call_once(|| {
            tracing::warn!(
                requested = mode.as_str(),
                "review_mode.json asks for a Memory PR review mode, which is not available on a Strata log in 4.0; using fast"
            );
        });
        return ReviewMode::Fast;
    }
    mode
}

fn read_review_mode_setting(storage: &Arc<Storage>) -> ReviewMode {
    let path = storage.data_dir().join("review_mode.json");
    let raw = match std::fs::read_to_string(&path) {
        Ok(raw) => raw,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return ReviewMode::default(),
        Err(error) => {
            tracing::warn!(
                path = %path.display(),
                %error,
                "review_mode.json is unreadable; using the default fast review mode"
            );
            return ReviewMode::default();
        }
    };
    let label = serde_json::from_str::<Value>(&raw)
        .ok()
        .and_then(|v| v.get("mode").and_then(Value::as_str).map(str::to_owned));
    match label.as_deref().map(ReviewMode::try_from_label) {
        Some(Some(mode)) => mode,
        Some(None) => {
            tracing::warn!(
                path = %path.display(),
                label = label.as_deref().unwrap_or_default(),
                "review_mode.json names an unknown review mode (known: fast, risk_gated, paranoid); using the default fast review mode"
            );
            ReviewMode::default()
        }
        None => {
            tracing::warn!(
                path = %path.display(),
                "review_mode.json has no string \"mode\" field; using the default fast review mode"
            );
            ReviewMode::default()
        }
    }
}

fn build_memory_pr(
    kind: MemoryPrKind,
    raw_content: &str,
    signals: Vec<RiskSignal>,
    subject_id: String,
    run_id: &str,
    diff: impl FnOnce(&str, &str) -> Value,
) -> MemoryPr {
    let sensitive = is_sensitive_pr_content(raw_content, &signals);
    let preview = content_preview(raw_content, sensitive);
    let content_hash = fnv1a_hex(raw_content.as_bytes());
    let title = format!("{}: {preview}", pr_kind_phrase(kind));
    MemoryPr {
        id: format!("pr_{}", uuid::Uuid::new_v4().simple()),
        kind,
        status: MemoryPrStatus::Pending,
        title,
        diff: diff(&preview, &content_hash),
        signals,
        subject_id: Some(subject_id),
        run_id: Some(run_id.to_string()),
        created_at: Utc::now().to_rfc3339(),
        decided_at: None,
        decision: None,
    }
}

fn emit_pr_opened(event_tx: Option<&broadcast::Sender<VestigeEvent>>, pr: &MemoryPr, run_id: &str) {
    if let Some(tx) = event_tx {
        let _ = tx.send(VestigeEvent::MemoryPrOpened {
            id: pr.id.clone(),
            kind: pr.kind.as_str().to_string(),
            title: pr.title.clone(),
            signal_count: pr.signals.len(),
            run_id: Some(run_id.to_string()),
            timestamp: Utc::now(),
        });
    }
}

/// Risk-gate the writes in a tool result, opening Memory PRs and quarantining risky writes.
pub fn gate_writes(
    storage: &Arc<Storage>,
    event_tx: Option<&broadcast::Sender<VestigeEvent>>,
    run_id: &str,
    tool: &str,
    result: &serde_json::Value,
    mode: vestige_core::ReviewMode,
) -> Vec<serde_json::Value> {
    if !is_write_tool(tool) {
        return Vec::new();
    }

    let mut opened = Vec::new();
    for (id, decision) in extract_writes(result) {
        let destructive = is_destructive_decision(&decision);
        let node = match storage.get_node(&id) {
            Ok(Some(n)) => Some(n),
            _ if destructive => None,
            _ => continue,
        };

        let (supersedes, merges) = match decision.as_str() {
            "supersede" | "replace" | "superseded" => (true, false),
            "merge" | "merged" => (false, true),
            _ => (false, false),
        };
        let contradicts_trust = match (&node, supersedes) {
            (Some(n), true) => Some(n.retention_strength.max(0.7)),
            _ => None,
        };

        let ctx = WriteContext {
            source: Some(WriteSource::Agent),
            node_type: node.as_ref().map_or_default(|n| n.node_type.clone()),
            content: node.as_ref().map_or_default(|n| n.content.clone()),
            tags: node.as_ref().map_or_default(|n| n.tags.clone()),
            contradicts_trust,
            supersedes,
            merges,
            forgets: destructive,
            ..Default::default()
        };
        let (class, signals) = classify_write(&ctx, mode);
        if class != RiskClass::Review {
            continue;
        }

        let held = if node.is_some() {
            match storage.suppress_memory(&id) {
                Ok(_) => true,
                Err(e) => {
                    tracing::warn!("memory PR gate: quarantine of {id} failed: {e}");
                    false
                }
            }
        } else {
            false
        };

        let kind = match decision.as_str() {
            "supersede" | "replace" | "superseded" => MemoryPrKind::MemorySuperseded,
            "merge" | "merged" => MemoryPrKind::DreamConsolidation,
            _ if destructive => MemoryPrKind::NodeDecayed,
            _ if contradicts_trust.is_some() => MemoryPrKind::ContradictionDetected,
            _ => MemoryPrKind::NewFact,
        };

        let raw_content = node.as_ref().map_or("", |n| n.content.as_str());
        let pr = build_memory_pr(
            kind,
            raw_content,
            signals.clone(),
            id.clone(),
            run_id,
            |preview, content_hash| {
                json!({
                    "decision": decision,
                    "node": {
                        "id": id,
                        "nodeType": node.as_ref().map_or_default(|n| n.node_type.clone()),
                        "contentPreview": preview,
                        "contentHash": content_hash,
                        "tags": node.as_ref().map_or_default(|n| n.tags.clone()),
                        "deleted": node.is_none(),
                    },
                })
            },
        );

        if let Err(e) = storage.save_memory_pr(&pr) {
            tracing::warn!("memory PR save failed: {e}");
            continue;
        }
        emit_pr_opened(event_tx, &pr, run_id);

        opened.push(json!({
            "id": pr.id,
            "kind": kind.as_str(),
            "title": pr.title,
            "signals": signals,
            "subjectId": id,
            "held": held,
        }));
    }

    opened
}

struct PendingMemoryMutation {
    action: String,
    id: String,
    reason: Option<String>,
}

/// Pre-gate irreversible or suppressive memory mutations before tool execution.
pub fn gate_pending_memory_mutation(
    storage: &Arc<Storage>,
    event_tx: Option<&broadcast::Sender<VestigeEvent>>,
    run_id: &str,
    tool: &str,
    args: &Option<serde_json::Value>,
    mode: vestige_core::ReviewMode,
) -> Result<Option<serde_json::Value>, String> {
    if matches!(mode, ReviewMode::Fast) {
        return Ok(None);
    }
    let Some(pending) = pending_memory_mutation(tool, args.as_ref()) else {
        return Ok(None);
    };
    let node = match storage.get_node(&pending.id) {
        Ok(Some(node)) => node,
        Ok(None) => return Ok(None),
        Err(e) => return Err(format!("failed to inspect memory before review gate: {e}")),
    };

    let ctx = WriteContext {
        source: Some(WriteSource::Agent),
        node_type: node.node_type.clone(),
        content: node.content.clone(),
        tags: node.tags.clone(),
        forgets: true,
        ..Default::default()
    };
    let (class, signals) = classify_write(&ctx, mode);
    if class != RiskClass::Review {
        return Ok(None);
    }

    let pr = build_memory_pr(
        MemoryPrKind::NodeDecayed,
        &node.content,
        signals.clone(),
        pending.id.clone(),
        run_id,
        |preview, content_hash| {
            json!({
                "decision": pending.action,
                "pendingAction": pending.action,
                "requiresApproval": true,
                "reason": pending.reason,
                "node": {
                    "id": pending.id,
                    "nodeType": node.node_type,
                    "contentPreview": preview,
                    "contentHash": content_hash,
                    "tags": node.tags,
                    "deleted": false,
                },
            })
        },
    );

    if let Err(e) = storage.save_memory_pr(&pr) {
        tracing::warn!("pending destructive Memory PR save failed: {e}");
        return Err(format!(
            "review gate failed closed: could not open Memory PR for pending mutation: {e}"
        ));
    }
    emit_pr_opened(event_tx, &pr, run_id);

    let opened = json!({
        "id": pr.id,
        "kind": pr.kind.as_str(),
        "title": pr.title,
        "signals": signals,
        "subjectId": pending.id,
    });

    Ok(Some(json!({
        "action": format!("{}_pending_review", pending.action),
        "success": false,
        "pendingReview": true,
        "nodeId": pending.id,
        "message": "Mutation was not executed. Vestige opened a Memory PR and is waiting for review.",
        "memoryPrsOpened": [opened],
        "memoryPrNotice": "Vestige opened a Memory PR before applying this destructive or suppressive memory mutation. Approve with `forget`; keep the memory with `promote`; hold it suppressed with `quarantine`.",
    })))
}

fn pending_memory_mutation(tool: &str, args: Option<&Value>) -> Option<PendingMemoryMutation> {
    let args = args?;
    if tool == "curate" && args.get("action").and_then(Value::as_str) == Some("suppress") {
        return pending_memory_mutation("suppress", Some(args));
    }
    let id_and_reason = |include_note: bool| -> Option<(String, Option<String>)> {
        let id = args.get("id")?.as_str()?.to_string();
        let reason = args
            .get("reason")
            .or_else(|| include_note.then(|| args.get("note")).flatten())
            .and_then(Value::as_str)
            .map(str::to_string);
        Some((id, reason))
    };
    let confirmed = || {
        args.get("confirm")
            .and_then(Value::as_bool)
            .unwrap_or(false)
    };
    match tool {
        "memory" => {
            let action = args.get("action")?.as_str()?.to_ascii_lowercase();
            if !matches!(action.as_str(), "purge" | "delete") || !confirmed() {
                return None;
            }
            let (id, reason) = id_and_reason(false)?;
            Some(PendingMemoryMutation { action, id, reason })
        }
        "purge" | "delete_knowledge" => {
            if !confirmed() {
                return None;
            }
            let action = if tool == "purge" { "purge" } else { "delete" }.to_string();
            let (id, reason) = id_and_reason(false)?;
            Some(PendingMemoryMutation { action, id, reason })
        }
        "suppress" => {
            if args
                .get("reverse")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            {
                return None;
            }
            let (id, reason) = id_and_reason(true)?;
            Some(PendingMemoryMutation {
                action: "suppress".to_string(),
                id,
                reason,
            })
        }
        _ => None,
    }
}

fn is_sensitive_pr_content(content: &str, signals: &[RiskSignal]) -> bool {
    signals
        .iter()
        .any(|s| s.code == "sensitive_topic" || s.code == "sensitive_node_type")
        || has_blocking_secret(content)
}

fn has_blocking_secret(content: &str) -> bool {
    vestige_core::scan_secrets(content)
        .iter()
        .any(vestige_core::SecretFinding::blocks_ingestion)
}

fn content_preview(content: &str, sensitive: bool) -> String {
    if content.is_empty() {
        return "(no content)".to_string();
    }
    if sensitive {
        return "[redacted — sensitive content; review via risk signals]".to_string();
    }
    let trimmed: String = content.chars().take(80).collect();
    if content.chars().count() > 80 {
        format!("{trimmed}…")
    } else {
        trimmed
    }
}

fn pr_kind_phrase(kind: MemoryPrKind) -> &'static str {
    match kind {
        MemoryPrKind::NewFact => "New fact pending review",
        MemoryPrKind::StrengthenedFact => "Strengthened fact",
        MemoryPrKind::ContradictionDetected => "Contradiction with existing memory",
        MemoryPrKind::MemorySuperseded => "Supersede existing memory",
        MemoryPrKind::EdgeAdded => "New edge",
        MemoryPrKind::NodeDecayed => "Decayed node",
        MemoryPrKind::DreamConsolidation => "Consolidation proposal",
    }
}

static REPLAY_DIGEST_KEY: OnceLock<[u8; 32]> = OnceLock::new();

fn replay_digest_key() -> &'static [u8; 32] {
    REPLAY_DIGEST_KEY.get_or_init(|| {
        if let Ok(encoded) = env::var("VESTIGE_REPLAY_DIGEST_KEY") {
            if let Some(key) = parse_replay_digest_key(&encoded) {
                return key;
            }
            tracing::warn!(
                "VESTIGE_REPLAY_DIGEST_KEY must be exactly 64 hexadecimal characters; using a process-private replay digest key"
            );
        }
        let mut key = [0_u8; 32];
        let (lo, hi) = key.split_at_mut(16);
        lo.copy_from_slice(uuid::Uuid::new_v4().as_bytes());
        hi.copy_from_slice(uuid::Uuid::new_v4().as_bytes());
        key
    })
}

fn parse_replay_digest_key(encoded: &str) -> Option<[u8; 32]> {
    if encoded.len() != 64 || !encoded.is_ascii() {
        return None;
    }
    let mut key = [0_u8; 32];
    let bytes = encoded.as_bytes();
    for (index, byte) in key.iter_mut().enumerate() {
        let high = decode_hex_nibble(*bytes.get(index * 2)?)?;
        let low = decode_hex_nibble(*bytes.get(index * 2 + 1)?)?;
        *byte = (high << 4) | low;
    }
    Some(key)
}

fn decode_hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

struct ReturnedReplayEvidence<'a> {
    memory_id: &'a str,
    value: &'a Value,
    trust_score: f64,
}

fn final_returned_replay_evidence<'a>(
    tool: &str,
    result: &'a Value,
) -> Option<(&'static str, Vec<ReturnedReplayEvidence<'a>>)> {
    let (collection, items) = match tool {
        "recall" => result
            .get("results")
            .and_then(Value::as_array)
            .filter(|items| !items.is_empty())
            .map(|items| ("results", items))
            .or_else(|| {
                result
                    .get("evidence")
                    .and_then(Value::as_array)
                    .filter(|items| !items.is_empty())
                    .map(|items| ("evidence", items))
            })?,
        "search" => ("results", result.get("results").and_then(Value::as_array)?),
        "deep_reference" | "cross_reference" => (
            "evidence",
            result.get("evidence").and_then(Value::as_array)?,
        ),
        _ => return None,
    };

    let parsed: Vec<ReturnedReplayEvidence<'a>> = items
        .iter()
        .filter_map(|value| {
            Some(ReturnedReplayEvidence {
                memory_id: replay_memory_id(value)?,
                value,
                trust_score: replay_trust_score(value),
            })
        })
        .collect();
    (!parsed.is_empty()).then_some((collection, parsed))
}

fn replay_memory_id(value: &Value) -> Option<&str> {
    ["id", "memory_id", "memoryId"]
        .into_iter()
        .find_map(|k| value.get(k).and_then(Value::as_str))
        .filter(|id| !id.is_empty())
}

fn replay_trust_score(value: &Value) -> f64 {
    [
        "trust",
        "trustScore",
        "trust_score",
        "retentionStrength",
        "retention_strength",
        "activation",
        "score",
        "strength",
        "connectionStrength",
        "connection_strength",
        "combinedScore",
        "combined_score",
    ]
    .into_iter()
    .find_map(|field| value.get(field).and_then(Value::as_f64))
    .filter(|score| score.is_finite())
    .unwrap_or(0.0)
    .clamp(0.0, 1.0)
}

fn replay_decay_risk(trust_score: f64) -> ReplayDecayRisk {
    if trust_score >= 0.7 {
        ReplayDecayRisk::Low
    } else if trust_score >= 0.4 {
        ReplayDecayRisk::Medium
    } else {
        ReplayDecayRisk::High
    }
}

fn replay_policy_bytes(tool: &str, result: &Value, collection: &str) -> Vec<u8> {
    let mut policy = BTreeMap::from([
        (
            "selectionBoundary".to_string(),
            Value::String(REPLAY_SELECTION_BOUNDARY.to_string()),
        ),
        ("tool".to_string(), Value::String(tool.to_string())),
        (
            "evidenceCollection".to_string(),
            Value::String(collection.to_string()),
        ),
    ]);
    for field in [
        "action",
        "method",
        "retrievalMode",
        "concrete",
        "detailLevel",
        "profile",
        "tokenBudgetLimit",
    ] {
        if let Some(value) = result.get(field)
            && (value.is_string() || value.is_boolean() || value.is_number())
        {
            policy.insert(field.to_string(), value.clone());
        }
    }
    serde_json::to_vec(&policy).unwrap_or_default()
}

fn build_replay_capsule_draft(
    receipt_id: &str,
    tool: &str,
    result: &Value,
) -> Option<RetrievalReplayCapsuleDraft> {
    let (collection, evidence) = final_returned_replay_evidence(tool, result)?;
    let items: Vec<RetrievalReplayItemDraft> = evidence
        .into_iter()
        .enumerate()
        .filter_map(|(index, evidence)| {
            let evidence_slot = replay_evidence_slot(index + 1);
            let evidence_bytes = serde_json::to_vec(evidence.value).ok()?;
            let token_estimate = u64::try_from(evidence_bytes.len()).ok()?.div_ceil(4);
            Some(RetrievalReplayItemDraft {
                evidence_slot: evidence_slot.clone(),
                memory_id: evidence.memory_id.to_string(),
                private_digest: private_evidence_digest(
                    replay_digest_key(),
                    &evidence_slot,
                    &evidence_bytes,
                ),
                token_estimate,
                trust_score: evidence.trust_score,
                decay_risk: replay_decay_risk(evidence.trust_score),
            })
        })
        .collect();
    (!items.is_empty()).then(|| {
        RetrievalReplayCapsuleDraft::new(
            receipt_id,
            replay_policy_digest(&replay_policy_bytes(tool, result, collection)),
            items,
        )
    })
}

#[derive(Debug)]
struct ReceiptSigner {
    key_id: String,
    seed: [u8; 32],
}

fn configured_receipt_signer(storage: &Arc<Storage>) -> Result<Option<ReceiptSigner>, String> {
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
fn basis_points_u16(value: f64) -> u16 {
    (value.clamp(0.0, 1.0) * 10_000.0).round() as u16
}

fn retrieval_projection(receipt: &Receipt) -> Result<RedactionSafeDecisionProjectionV1, String> {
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

fn receipt_memory_ids(receipt: &Receipt) -> Vec<String> {
    let mut ids = BTreeSet::new();
    ids.extend(receipt.retrieved.iter().cloned());
    ids.extend(receipt.suppressed.iter().map(|entry| entry.id.clone()));
    ids.extend(receipt.mutations.iter().map(|mutation| mutation.id.clone()));
    ids.into_iter().collect()
}

fn sign_retrieval_receipt(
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

fn build_and_save_backfill_receipt(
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

/// Derive the run id for a tool call (`runId`/`run_id` arg if present, else fresh `run_<uuid>`).
pub fn run_id_for(args: &Option<Value>) -> String {
    if let Some(a) = args {
        for key in ["runId", "run_id"] {
            if let Some(s) = a.get(key).and_then(Value::as_str)
                && !s.is_empty()
            {
                return s.to_string();
            }
        }
    }
    format!("run_{}", uuid::Uuid::new_v4().simple())
}

fn hash_args_ref(args: Option<&Value>) -> String {
    let bytes = args
        .and_then(|v| serde_json::to_vec(v).ok())
        .unwrap_or_default();
    fnv1a_hex(&bytes)
}

pub fn hash_args(args: &Option<Value>) -> String {
    hash_args_ref(args.as_ref())
}

fn trace_args_hash(tool: &str, args: Option<&Value>) -> String {
    if matches!(
        tool,
        "smart_ingest"
            | "remember"
            | "ingest"
            | "session_checkpoint"
            | "curate"
            | "memory"
            | "session"
            | "intention"
    ) && value_has_blocking_secret(args)
    {
        return REDACTED_SMART_INGEST_SECRET_ARGS_HASH.to_string();
    }
    hash_args_ref(args)
}

fn value_has_blocking_secret(val: Option<&Value>) -> bool {
    let Some(val) = val else {
        return false;
    };
    match val {
        Value::String(s) => has_blocking_secret(s),
        Value::Array(arr) => arr.iter().any(|item| value_has_blocking_secret(Some(item))),
        Value::Object(map) => map
            .iter()
            .any(|(k, v)| has_blocking_secret(k) || value_has_blocking_secret(Some(v))),
        _ => false,
    }
}

/// Persist one trace event and broadcast it to the dashboard (best-effort).
pub fn record(
    storage: &Arc<Storage>,
    event_tx: Option<&broadcast::Sender<VestigeEvent>>,
    event: MemoryTraceEvent,
) {
    if crate::strata_memory::is_strata_backend(storage.as_ref()) {
        return;
    }
    let event = event.with_at(Utc::now().timestamp_millis());
    let seq = match storage.append_trace_event(&event) {
        Ok(seq) => seq,
        Err(e) => {
            tracing::warn!("trace append failed: {e}");
            return;
        }
    };
    if let Some(tx) = event_tx {
        let _ = tx.send(VestigeEvent::TraceEvent {
            run_id: event.run_id().to_string(),
            seq,
            event,
            timestamp: Utc::now(),
        });
    }
}

/// Record the opening `mcp.call` event for a tool invocation.
pub fn record_call(
    storage: &Arc<Storage>,
    event_tx: Option<&broadcast::Sender<VestigeEvent>>,
    run_id: &str,
    tool: &str,
    args: &Option<Value>,
) {
    record(
        storage,
        event_tx,
        MemoryTraceEvent::McpCall {
            run_id: run_id.to_string(),
            tool: tool.to_string(),
            args_hash: trace_args_hash(tool, args.as_ref()),
            at: 0,
        },
    );
}

/// Inspect a successful tool result and record downstream trace events.
pub fn record_result(
    storage: &Arc<Storage>,
    event_tx: Option<&broadcast::Sender<VestigeEvent>>,
    run_id: &str,
    tool: &str,
    result: &Value,
) {
    for receipt_id in extract_embedded_receipt_ids(result) {
        let _ = storage.link_receipt_to_run(&receipt_id, run_id);
    }

    let (ids, activation) = extract_retrieved(result);
    if !ids.is_empty() {
        record(
            storage,
            event_tx,
            MemoryTraceEvent::MemoryRetrieve {
                run_id: run_id.to_string(),
                ids,
                activation,
                at: 0,
            },
        );
    }

    for (id, reason) in extract_suppressed(result) {
        record(
            storage,
            event_tx,
            MemoryTraceEvent::MemorySuppress {
                run_id: run_id.to_string(),
                id,
                reason,
                at: 0,
            },
        );
    }

    for (id, decision) in extract_writes(result) {
        record(
            storage,
            event_tx,
            MemoryTraceEvent::MemoryWrite {
                run_id: run_id.to_string(),
                id,
                diff: json!({ "decision": decision }),
                source: WriteSource::Agent,
                at: 0,
            },
        );
    }

    for (ids, winner_id, detail) in extract_contradictions(result) {
        record(
            storage,
            event_tx,
            MemoryTraceEvent::ContradictionDetected {
                run_id: run_id.to_string(),
                ids,
                winner_id,
                detail,
                at: 0,
            },
        );
    }

    if let Some((claim, evidence_ids, confidence)) = extract_veto(result) {
        record(
            storage,
            event_tx,
            MemoryTraceEvent::SanhedrinVeto {
                run_id: run_id.to_string(),
                claim,
                evidence_ids,
                confidence,
                at: 0,
            },
        );
    }

    let proposal_ids = extract_dream_proposals(result, tool);
    if !proposal_ids.is_empty() {
        record(
            storage,
            event_tx,
            MemoryTraceEvent::DreamPatch {
                run_id: run_id.to_string(),
                proposal_ids,
                at: 0,
            },
        );
    }
}

fn extract_embedded_receipt_ids(result: &Value) -> Vec<String> {
    fn push_unique(id: &str, out: &mut Vec<String>) {
        if !out.iter().any(|existing| existing == id) {
            out.push(id.to_string());
        }
    }
    fn push_from_item(item: &Value, out: &mut Vec<String>) {
        if let Some(capture) = item.get("synapticCapture") {
            if let Some(id) = capture.get("receiptId").and_then(Value::as_str) {
                push_unique(id, out);
            }
            if let Some(forward) = capture.get("forwardReceipts").and_then(Value::as_array) {
                for pair in forward {
                    if let Some(id) = pair.get("receiptId").and_then(Value::as_str) {
                        push_unique(id, out);
                    }
                }
            }
        }
    }

    let mut out = Vec::new();
    push_from_item(result, &mut out);
    if let Some(items) = result.get("results").and_then(Value::as_array) {
        for item in items {
            push_from_item(item, &mut out);
        }
    }
    out
}

fn extract_retrieved(result: &Value) -> (Vec<String>, BTreeMap<String, f64>) {
    let mut ids = Vec::new();
    let mut activation = BTreeMap::new();
    if let Some(arr) = result.get("results").and_then(Value::as_array) {
        for item in arr {
            if let Some(id) = item.get("id").and_then(Value::as_str) {
                ids.push(id.to_string());
                if let Some(a) = item
                    .get("activation")
                    .or_else(|| item.get("score"))
                    .and_then(Value::as_f64)
                {
                    activation.insert(id.to_string(), a);
                }
            }
        }
    }
    if ids.is_empty()
        && let Some(arr) = result.get("evidence").and_then(Value::as_array)
    {
        for item in arr {
            if let Some(id) = item.get("id").and_then(Value::as_str) {
                ids.push(id.to_string());
                if let Some(t) = item.get("trust").and_then(Value::as_f64) {
                    activation.insert(id.to_string(), t);
                }
            }
        }
    }
    (ids, activation)
}

fn extract_suppressed(result: &Value) -> Vec<(String, SuppressReason)> {
    let mut out = Vec::new();
    if let Some(arr) = result
        .get("receipt")
        .and_then(|r| r.get("suppressed"))
        .and_then(Value::as_array)
    {
        for item in arr {
            if let Some(id) = item.get("id").and_then(Value::as_str) {
                let reason = item
                    .get("reason")
                    .and_then(Value::as_str)
                    .map_or(SuppressReason::LowTrust, parse_suppress_reason);
                out.push((id.to_string(), reason));
            }
        }
    }
    if let Some(arr) = result.get("superseded").and_then(Value::as_array) {
        for item in arr {
            if let Some(id) = item
                .get("id")
                .and_then(Value::as_str)
                .or_else(|| item.as_str())
            {
                out.push((id.to_string(), SuppressReason::Contradicted));
            }
        }
    }
    out
}

fn parse_suppress_reason(s: &str) -> SuppressReason {
    match s {
        "decayed" => SuppressReason::Decayed,
        "contradicted" => SuppressReason::Contradicted,
        "privacy" => SuppressReason::Privacy,
        "competition" => SuppressReason::Competition,
        _ => SuppressReason::LowTrust,
    }
}

fn extract_writes(result: &Value) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let push = |out: &mut Vec<(String, String)>, item: &Value| {
        let label = item
            .get("decision")
            .or_else(|| item.get("action"))
            .and_then(Value::as_str);
        let id = item
            .get("nodeId")
            .or_else(|| item.get("id"))
            .and_then(Value::as_str);
        if let (Some(label), Some(id)) = (label, id)
            && is_write_decision(label)
        {
            out.push((id.to_string(), label.to_string()));
        }
    };
    push(&mut out, result);
    if let Some(arr) = result.get("results").and_then(Value::as_array) {
        for item in arr {
            push(&mut out, item);
        }
    }
    out
}

fn extract_contradictions(result: &Value) -> Vec<(Vec<String>, Option<String>, String)> {
    let Some(arr) = result.get("contradictions").and_then(Value::as_array) else {
        return Vec::new();
    };
    arr.iter()
        .filter_map(|item| {
            let s = item.get("stronger")?.get("id")?.as_str()?;
            let w = item.get("weaker")?.get("id")?.as_str()?;
            let detail = format!(
                "Contradiction: kept {s} over {w}{}",
                item.get("topic_overlap")
                    .and_then(Value::as_f64)
                    .map_or_default(|o| format!(" (topic overlap {:.0}%)", o * 100.0))
            );
            Some((
                vec![s.to_string(), w.to_string()],
                Some(s.to_string()),
                detail,
            ))
        })
        .collect()
}

fn extract_veto(result: &Value) -> Option<(String, Vec<String>, f64)> {
    let veto = result.get("veto").or_else(|| result.get("sanhedrin"))?;
    let claim = veto
        .get("claim")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    if claim.is_empty() {
        return None;
    }
    let evidence_ids = veto
        .get("evidenceIds")
        .or_else(|| veto.get("evidence_ids"))
        .and_then(Value::as_array)
        .map_or_default(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(String::from))
                .collect()
        });
    let confidence = veto
        .get("confidence")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    Some((claim, evidence_ids, confidence))
}

fn extract_dream_proposals(result: &Value, tool: &str) -> Vec<String> {
    if tool != "dream" && tool != "consolidate" {
        return Vec::new();
    }
    let mut out = Vec::new();
    for key in ["proposalIds", "proposals", "connections"] {
        if let Some(arr) = result.get(key).and_then(Value::as_array) {
            for item in arr {
                if let Some(id) = item
                    .get("id")
                    .and_then(Value::as_str)
                    .or_else(|| item.as_str())
                {
                    out.push(id.to_string());
                }
            }
        }
    }
    if let Some(arr) = result.get("insights").and_then(Value::as_array) {
        for (i, item) in arr.iter().enumerate() {
            if let Some(id) = item.get("id").and_then(Value::as_str) {
                out.push(id.to_string());
                continue;
            }
            let kind = item
                .get("insight_type")
                .and_then(Value::as_str)
                .unwrap_or("insight");
            let src = item
                .get("source_memories")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_str)
                        .map(|s| s.chars().take(8).collect::<String>())
                        .collect::<Vec<_>>()
                        .join("+")
                })
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("idx{i}"));
            out.push(format!("dream:{kind}:{src}"));
        }
    }
    out
}
