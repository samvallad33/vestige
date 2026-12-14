//! Pure trace events, receipts, and risk-gated Memory PR classification.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

mod receipt;
mod review;

pub use receipt::{
    ActorProvenance, BACKFILL_RECEIPT_CLAIM_BOUNDARY, BACKFILL_RECEIPT_SCHEMA_V1,
    BackfillCandidateEvidence, DecayRisk, Receipt, ReceiptEvidence, ReceiptMutation, StrengthDelta,
    SuppressedReceiptEntry, SynapticCaptureCandidate, SynapticCaptureDisposition,
    SynapticCaptureEvidence, SynapticCaptureTrigger, SynapticCaptureWindow, SynapticStrengthChange,
    WALK_RECEIPT_CLAIM_BOUNDARY, WALK_RECEIPT_SCHEMA_V1,
};
pub use review::{
    HIGH_TRUST_FLOOR, LOW_CONFIDENCE_FLOOR, MemoryPr, MemoryPrAction, MemoryPrKind, MemoryPrStatus,
    ReviewMode, RiskClass, RiskSignal, WriteContext, classify_write,
};

/// One append-only event in an agent run's black-box trace.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type")]
pub enum MemoryTraceEvent {
    #[serde(rename = "mcp.call")]
    McpCall {
        #[serde(rename = "runId")]
        run_id: String,
        tool: String,
        #[serde(rename = "argsHash")]
        args_hash: String,
        at: i64,
    },
    #[serde(rename = "memory.retrieve")]
    MemoryRetrieve {
        #[serde(rename = "runId")]
        run_id: String,
        ids: Vec<String>,
        activation: BTreeMap<String, f64>,
        at: i64,
    },
    #[serde(rename = "memory.suppress")]
    MemorySuppress {
        #[serde(rename = "runId")]
        run_id: String,
        id: String,
        reason: SuppressReason,
        #[serde(default)]
        at: i64,
    },
    #[serde(rename = "memory.write")]
    MemoryWrite {
        #[serde(rename = "runId")]
        run_id: String,
        id: String,
        diff: serde_json::Value,
        source: WriteSource,
        #[serde(default)]
        at: i64,
    },
    #[serde(rename = "contradiction.detected")]
    ContradictionDetected {
        #[serde(rename = "runId")]
        run_id: String,
        ids: Vec<String>,
        #[serde(rename = "winnerId", skip_serializing_if = "Option::is_none")]
        winner_id: Option<String>,
        detail: String,
        #[serde(default)]
        at: i64,
    },
    #[serde(rename = "sanhedrin.veto")]
    SanhedrinVeto {
        #[serde(rename = "runId")]
        run_id: String,
        claim: String,
        #[serde(rename = "evidenceIds")]
        evidence_ids: Vec<String>,
        confidence: f64,
        #[serde(default)]
        at: i64,
    },
    #[serde(rename = "dream.patch")]
    DreamPatch {
        #[serde(rename = "runId")]
        run_id: String,
        #[serde(rename = "proposalIds")]
        proposal_ids: Vec<String>,
        at: i64,
    },
}

impl MemoryTraceEvent {
    pub fn run_id(&self) -> &str {
        match self {
            Self::McpCall { run_id, .. }
            | Self::MemoryRetrieve { run_id, .. }
            | Self::MemorySuppress { run_id, .. }
            | Self::MemoryWrite { run_id, .. }
            | Self::ContradictionDetected { run_id, .. }
            | Self::SanhedrinVeto { run_id, .. }
            | Self::DreamPatch { run_id, .. } => run_id,
        }
    }

    pub fn at(&self) -> i64 {
        match self {
            Self::McpCall { at, .. }
            | Self::MemoryRetrieve { at, .. }
            | Self::MemorySuppress { at, .. }
            | Self::MemoryWrite { at, .. }
            | Self::ContradictionDetected { at, .. }
            | Self::SanhedrinVeto { at, .. }
            | Self::DreamPatch { at, .. } => *at,
        }
    }

    pub fn kind(&self) -> &'static str {
        match self {
            Self::McpCall { .. } => "mcp.call",
            Self::MemoryRetrieve { .. } => "memory.retrieve",
            Self::MemorySuppress { .. } => "memory.suppress",
            Self::MemoryWrite { .. } => "memory.write",
            Self::ContradictionDetected { .. } => "contradiction.detected",
            Self::SanhedrinVeto { .. } => "sanhedrin.veto",
            Self::DreamPatch { .. } => "dream.patch",
        }
    }

    pub fn with_at(mut self, now_ms: i64) -> Self {
        match &mut self {
            Self::McpCall { at, .. }
            | Self::MemoryRetrieve { at, .. }
            | Self::MemorySuppress { at, .. }
            | Self::MemoryWrite { at, .. }
            | Self::ContradictionDetected { at, .. }
            | Self::SanhedrinVeto { at, .. }
            | Self::DreamPatch { at, .. } => {
                if *at == 0 {
                    *at = now_ms;
                }
            }
        }
        self
    }

    pub fn redact_memory_id(&mut self, memory_id: &str, replacement: &str) {
        let replace_ids = |ids: &mut Vec<String>| {
            for id in ids {
                if id == memory_id {
                    *id = replacement.to_string();
                }
            }
        };
        match self {
            Self::McpCall { .. } => {}
            Self::MemoryRetrieve {
                ids, activation, ..
            } => {
                replace_ids(ids);
                if let Some(value) = activation.remove(memory_id) {
                    activation.insert(replacement.to_string(), value);
                }
            }
            Self::MemorySuppress { id, .. } => {
                if id == memory_id {
                    *id = replacement.to_string();
                }
            }
            Self::MemoryWrite { id, diff, .. } => {
                if id == memory_id {
                    *id = replacement.to_string();
                }
                redact_json_string(diff, memory_id, replacement);
            }
            Self::ContradictionDetected {
                ids,
                winner_id,
                detail,
                ..
            } => {
                replace_ids(ids);
                if winner_id.as_deref() == Some(memory_id) {
                    *winner_id = Some(replacement.to_string());
                }
                *detail = detail.replace(memory_id, replacement);
            }
            Self::SanhedrinVeto {
                claim,
                evidence_ids,
                ..
            } => {
                replace_ids(evidence_ids);
                *claim = claim.replace(memory_id, replacement);
            }
            Self::DreamPatch { proposal_ids, .. } => replace_ids(proposal_ids),
        }
    }
}

fn redact_json_string(value: &mut serde_json::Value, memory_id: &str, replacement: &str) {
    match value {
        serde_json::Value::String(text) => *text = text.replace(memory_id, replacement),
        serde_json::Value::Array(values) => {
            for v in values {
                redact_json_string(v, memory_id, replacement);
            }
        }
        serde_json::Value::Object(values) => {
            for v in values.values_mut() {
                redact_json_string(v, memory_id, replacement);
            }
        }
        _ => {}
    }
}

/// Reason a memory was suppressed during retrieval.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SuppressReason {
    LowTrust,
    Decayed,
    Contradicted,
    Privacy,
    Competition,
}

impl SuppressReason {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::LowTrust => "low_trust",
            Self::Decayed => "decayed",
            Self::Contradicted => "contradicted",
            Self::Privacy => "privacy",
            Self::Competition => "competition",
        }
    }
}

/// Actor category that caused a `memory.write`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum WriteSource {
    Agent,
    User,
    Dream,
    Connector,
}

impl WriteSource {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Agent => "agent",
            Self::User => "user",
            Self::Dream => "dream",
            Self::Connector => "connector",
        }
    }
}
