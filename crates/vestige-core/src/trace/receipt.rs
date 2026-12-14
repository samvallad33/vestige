//! Structured memory receipts and typed non-retrieval receipt predicates.

use serde::{Deserialize, Serialize};

use super::SuppressReason;

/// Stable schema URI for Retroactive Salience Backfill receipt evidence.
pub const BACKFILL_RECEIPT_SCHEMA_V1: &str = "https://vestige.dev/schemas/receipt/backfill/v1";
/// Stable schema URI for walk receipts.
pub const WALK_RECEIPT_SCHEMA_V1: &str = "https://vestige.dev/schemas/receipt/walk/v1";
/// Epistemic boundary for walk receipts and replays.
pub const WALK_RECEIPT_CLAIM_BOUNDARY: &str = "A walk receipt records canonical backfill parameters and their digest only; replay re-executes them against the current store and compares candidate verdicts. Neither establishes causation, and a verdict delta is evidence about the ranking, not about the world.";
/// Epistemic boundary for Backfill receipts.
pub const BACKFILL_RECEIPT_CLAIM_BOUNDARY: &str = "Explicit-entity backward candidate evidence from a salient failure; not an asserted root cause or a universal claim about vector search.";

/// Structured receipt attached to a retrieval or mutation output.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Receipt {
    pub receipt_id: String,
    pub retrieved: Vec<String>,
    pub suppressed: Vec<SuppressedReceiptEntry>,
    pub activation_path: Vec<String>,
    pub trust_floor: f64,
    pub decay_risk: DecayRisk,
    pub mutations: Vec<ReceiptMutation>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence: Option<ReceiptEvidence>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actor: Option<ActorProvenance>,
}

impl Receipt {
    pub fn build(
        now: chrono::DateTime<chrono::Utc>,
        discriminator: &str,
        retrieved: Vec<String>,
        suppressed: Vec<SuppressedReceiptEntry>,
        activation_path: Vec<String>,
        trust_scores: &[f64],
        mutations: Vec<ReceiptMutation>,
    ) -> Self {
        let uuid_str = uuid::Uuid::new_v4().simple().to_string();
        Self::build_with_unique(
            now,
            discriminator,
            uuid_str.get(..6).unwrap_or("000000"),
            retrieved,
            suppressed,
            activation_path,
            trust_scores,
            mutations,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "deterministic receipt builder preserves public API parameters"
    )]
    pub fn build_with_unique(
        now: chrono::DateTime<chrono::Utc>,
        discriminator: &str,
        unique: &str,
        retrieved: Vec<String>,
        suppressed: Vec<SuppressedReceiptEntry>,
        activation_path: Vec<String>,
        trust_scores: &[f64],
        mutations: Vec<ReceiptMutation>,
    ) -> Self {
        let min_trust = trust_scores.iter().copied().fold(f64::INFINITY, f64::min);
        let trust_floor = if min_trust.is_finite() {
            (min_trust * 100.0).round() / 100.0
        } else {
            0.0
        };
        let short: String = discriminator
            .chars()
            .filter(char::is_ascii_alphanumeric)
            .take(8)
            .collect();
        let unique_clean: String = unique
            .chars()
            .filter(char::is_ascii_alphanumeric)
            .take(6)
            .collect();

        Self {
            receipt_id: format!("r_{}_{short}_{unique_clean}", now.format("%Y_%m_%d")),
            retrieved,
            suppressed,
            activation_path,
            trust_floor,
            decay_risk: DecayRisk::from_trust_floor(trust_floor),
            mutations,
            evidence: None,
            actor: None,
        }
    }

    pub fn with_actor_provenance(mut self, actor: ActorProvenance) -> Self {
        self.actor = Some(actor);
        self
    }

    pub fn with_evidence(mut self, evidence: ReceiptEvidence) -> Self {
        self.evidence = Some(evidence);
        self
    }

    pub fn redact_memory_id(&mut self, memory_id: &str, replacement: &str) {
        let replace_exact = |slot: &mut String| {
            if slot == memory_id {
                *slot = replacement.to_string();
            }
        };
        for id in &mut self.retrieved {
            replace_exact(id);
        }
        for entry in &mut self.suppressed {
            replace_exact(&mut entry.id);
        }
        for path in &mut self.activation_path {
            if path.contains(memory_id) {
                *path = path.replace(memory_id, replacement);
            }
        }
        for mutation in &mut self.mutations {
            replace_exact(&mut mutation.id);
        }
        match &mut self.evidence {
            Some(ReceiptEvidence::SynapticCapture(evidence)) => {
                replace_exact(&mut evidence.trigger.memory_id);
                for candidate in &mut evidence.candidates {
                    if candidate.memory_id.as_deref() == Some(memory_id) {
                        candidate.memory_id = None;
                    }
                }
            }
            Some(ReceiptEvidence::Backfill {
                failure_id,
                path_ids,
                candidates,
                ..
            }) => {
                replace_exact(failure_id);
                for id in path_ids {
                    replace_exact(id);
                }
                for candidate in candidates {
                    replace_exact(&mut candidate.memory_id);
                }
            }
            None | Some(ReceiptEvidence::CounterfactualReplay { .. }) => {}
        }
    }

    pub fn backfill_path_ids(&self) -> Option<&[String]> {
        match &self.evidence {
            Some(ReceiptEvidence::Backfill { path_ids, .. }) if path_ids.len() >= 2 => {
                Some(path_ids.as_slice())
            }
            _ => None,
        }
    }
}

/// Actor provenance recorded on mutation receipts.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ActorProvenance {
    pub actor_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub claimed_role: Option<String>,
    pub effective_role: String,
    pub resolved_weight: f64,
    pub resolution_disposition: String,
    pub policy_version: u64,
}

impl ActorProvenance {
    pub fn from_resolution(actor_id: &str, resolution: &crate::actor::RoleResolution) -> Self {
        Self {
            actor_id: actor_id.to_string(),
            claimed_role: resolution.claimed_role.clone(),
            effective_role: resolution.effective_role.clone(),
            resolved_weight: resolution.resolved_weight,
            resolution_disposition: resolution.disposition.as_str().to_string(),
            policy_version: resolution.policy_version,
        }
    }
}

/// One earlier memory surfaced by a Backfill run as candidate evidence.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BackfillCandidateEvidence {
    pub memory_id: String,
    pub content_preview: String,
    pub shared_entities: Vec<String>,
    pub age_days_before_failure: f64,
    pub similarity_rank: Option<usize>,
    pub backfill_score: f64,
    pub promoted: bool,
    #[serde(default)]
    pub candidate_edge_persisted: bool,
}

/// Typed predicate carried by a persisted receipt.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", content = "predicate", rename_all = "snake_case")]
#[allow(
    clippy::large_enum_variant,
    reason = "inline receipt predicate variants preserve tagged serde JSON representation"
)]
pub enum ReceiptEvidence {
    SynapticCapture(SynapticCaptureEvidence),
    CounterfactualReplay {
        schema: String,
        schema_version: u32,
        replay_id: String,
        capsule_id: String,
        result: crate::storage::CounterfactualReplayResult,
    },
    Backfill {
        schema: String,
        schema_version: u32,
        failure_id: String,
        failure_preview: String,
        scanned: usize,
        lookback_days: i64,
        baseline: String,
        path_ids: Vec<String>,
        candidates: Vec<BackfillCandidateEvidence>,
        claim_boundary: String,
    },
}

/// Versioned evidence for one durable synaptic-capture evaluation.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct SynapticCaptureEvidence {
    pub schema: String,
    pub schema_version: u32,
    pub algorithm_version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub receipt_role: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_receipt_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evaluation_direction: Option<String>,
    pub trigger: SynapticCaptureTrigger,
    pub capture_window: SynapticCaptureWindow,
    pub candidates: Vec<SynapticCaptureCandidate>,
    pub claim_boundary: String,
}

/// Trigger evidence for a synaptic-capture receipt.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct SynapticCaptureTrigger {
    pub event_id: String,
    pub memory_id: String,
    pub event_type: String,
    pub occurred_at: chrono::DateTime<chrono::Utc>,
    pub importance_score: f64,
}

/// Frozen temporal/scoring policy used by a capture decision.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct SynapticCaptureWindow {
    pub evaluation_direction: String,
    pub backward_hours: f64,
    pub forward_hours: f64,
    pub tag_lifetime_hours: f64,
    pub minimum_tag_strength: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub minimum_association_score: Option<f64>,
    pub maximum_captures: usize,
    pub decay_function: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_threshold: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_algorithm_version: Option<String>,
}

/// One evaluated synaptic-capture candidate.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct SynapticCaptureCandidate {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory_id: Option<String>,
    pub evidence_slot: String,
    pub encoded_at: chrono::DateTime<chrono::Utc>,
    pub temporal_distance_hours: f64,
    pub capture_probability: f64,
    pub tag_strength_at_evaluation: f64,
    pub capture_score: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evaluation_direction: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temporal_score: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_score: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_method: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub association_score: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub competition_rank: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub algorithm_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason_code: Option<String>,
    pub disposition: SynapticCaptureDisposition,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strength_change: Option<SynapticStrengthChange>,
}

/// Auditable outcome for a candidate in a capture window.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SynapticCaptureDisposition {
    Captured,
    BelowThreshold,
    ContextMismatch,
    WithheldSuppressed,
    WithheldInvalid,
    LostCompetition,
}

/// Before/after strengths measured in the same transaction as the receipt.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct SynapticStrengthChange {
    pub retrieval_strength: StrengthDelta,
    pub retention_strength: StrengthDelta,
    pub stability: StrengthDelta,
}

/// One scalar before/after mutation.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct StrengthDelta {
    pub before: f64,
    pub after: f64,
}

/// Suppressed-memory entry in a [`Receipt`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SuppressedReceiptEntry {
    pub id: String,
    pub reason: SuppressReason,
}

impl SuppressedReceiptEntry {
    pub fn new(id: impl Into<String>, reason: SuppressReason) -> Self {
        Self {
            id: id.into(),
            reason,
        }
    }
}

/// Coarse staleness band derived from a retrieved set's trust floor.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum DecayRisk {
    Low,
    Medium,
    High,
}

impl DecayRisk {
    pub fn from_trust_floor(trust_floor: f64) -> Self {
        if trust_floor >= 0.7 {
            Self::Low
        } else if trust_floor >= 0.4 {
            Self::Medium
        } else {
            Self::High
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }
}

/// Memory mutation triggered during retrieval.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ReceiptMutation {
    pub id: String,
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}
