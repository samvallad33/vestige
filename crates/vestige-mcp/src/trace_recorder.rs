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

#[path = "trace_recorder/events.rs"]
mod events;
#[path = "trace_recorder/memory_pr.rs"]
mod memory_pr;
#[path = "trace_recorder/receipts.rs"]
mod receipts;
pub use events::*;
use memory_pr::{
    build_replay_capsule_draft, content_preview, final_returned_replay_evidence,
    has_blocking_secret, is_sensitive_pr_content, pending_memory_mutation, pr_kind_phrase,
};
pub use receipts::*;

const RECEIPT_SIGNING_KEY_ID_ENV: &str = "VESTIGE_RECEIPT_SIGNING_KEY_ID";
const RECEIPT_SIGNING_SEED_PATH_ENV: &str = "VESTIGE_RECEIPT_SIGNING_SEED_PATH";
const RECEIPT_ATTESTATION_ALGORITHM_V1: &str = "mcp-retrieval-receipt-v1";
const REDACTED_SMART_INGEST_SECRET_ARGS_HASH: &str = "redacted_secret_input";

fn is_write_tool(tool: &str) -> bool {
    matches!(
        tool,
        "fossilize"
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
        "exhume" | "deep_reference" | "cross_reference" | "search"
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
