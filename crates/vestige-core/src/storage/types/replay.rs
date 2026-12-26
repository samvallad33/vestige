use super::{
    DateTime, Deserialize, DisclosureMapping, Receipt, ReceiptAttestationV1, Serialize,
    SignedReceiptAttestation, Utc, VerificationReport,
};

/// Persisted walk receipt row.
#[derive(Debug, Clone)]
pub struct StoredWalkReceipt {
    pub receipt_id: String,
    pub digest: String,
    pub canonical_json: String,
    pub params: serde_json::Value,
    pub engine_version: String,
    pub created_at: String,
}

/// Store-wide coverage aggregates for `memory_status(view="coverage")`.
#[derive(Debug, Clone, PartialEq)]
pub struct CoverageSnapshot {
    pub total_nodes: u64,
    pub anchored_nodes: u64,
    pub anchor_coverage_pct: f64,
    pub edge_counts_by_type: Vec<(String, u64)>,
    pub newest_git_commit_record: Option<String>,
    pub newest_git_commit_record_age_days: Option<i64>,
    pub newest_agent_trace_at: Option<i64>,
    pub newest_agent_trace_age_hours: Option<f64>,
}

/// Privacy state of a frozen capsule or replay record.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ReplayPrivacyState {
    Active,
    Redacted,
    Purged,
}

/// Coarse decay signal frozen with one evidence item.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum ReplayDecayRisk {
    Low,
    Medium,
    High,
}

/// One item in the exact evidence pack supplied by the retrieval boundary.
#[derive(Debug, Clone, PartialEq)]
pub struct RetrievalReplayItemDraft {
    pub evidence_slot: String,
    pub memory_id: String,
    pub private_digest: String,
    pub token_estimate: u64,
    pub trust_score: f64,
    pub decay_risk: ReplayDecayRisk,
}

/// Draft frozen alongside one retrieval receipt.
#[derive(Debug, Clone, PartialEq)]
pub struct RetrievalReplayCapsuleDraft {
    pub source_receipt_id: String,
    pub policy_digest: String,
    pub items: Vec<RetrievalReplayItemDraft>,
    pub created_at: DateTime<Utc>,
}

impl RetrievalReplayCapsuleDraft {
    pub fn new(
        source_receipt_id: impl Into<String>,
        policy_digest: impl Into<String>,
        items: Vec<RetrievalReplayItemDraft>,
    ) -> Self {
        Self {
            source_receipt_id: source_receipt_id.into(),
            policy_digest: policy_digest.into(),
            items,
            created_at: Utc::now(),
        }
    }
}

/// Public capsule projection (omits stable memory IDs and private item digests).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct RetrievalReplayCapsuleSummary {
    pub capsule_id: String,
    pub source_receipt_id: String,
    pub schema_version: u32,
    pub algorithm_version: String,
    pub selection_boundary: String,
    pub redaction_generation: u64,
    pub privacy_state: ReplayPrivacyState,
    pub replayable: bool,
    pub policy_digest: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub baseline_evidence_digest: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub baseline_merkle_root: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub item_count: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_token_estimate: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trust_floor: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decay_risk: Option<ReplayDecayRisk>,
    pub items: Vec<ReplayEvidenceItemSummary>,
    pub created_at: DateTime<Utc>,
}

/// Result of durable capsule creation.
#[derive(Debug, Clone, PartialEq)]
pub struct DurableRetrievalReplayCapsule {
    pub capsule: RetrievalReplayCapsuleSummary,
    pub reused_existing: bool,
}

/// Summary of one item in an ordered evidence set.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ReplayEvidenceItemSummary {
    pub evidence_slot: String,
    pub rank: u32,
    pub token_estimate: u64,
    pub trust_score: f64,
    pub decay_risk: ReplayDecayRisk,
}

/// Exact aggregate of one ordered evidence set.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ReplayEvidenceSetSummary {
    pub items: Vec<ReplayEvidenceItemSummary>,
    pub ordered_slots: Vec<String>,
    pub item_count: u64,
    pub token_estimate: u64,
    pub trust_floor: f64,
    pub decay_risk: ReplayDecayRisk,
    pub ordered_evidence_digest: String,
    pub merkle_root: String,
}

/// Measured structural difference between baseline and ablated context.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ReplayInfluence {
    pub removed_item_count: u64,
    pub removed_token_estimate: u64,
    pub trust_floor_delta: f64,
    pub decay_risk_changed: bool,
    pub ordered_evidence_digest_changed: bool,
    pub merkle_root_changed: bool,
}

/// Privacy-safe evidence payload for one controlled replay.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct CounterfactualReplayResult {
    pub source_receipt_id: String,
    pub schema_version: u32,
    pub algorithm_version: String,
    pub selection_boundary: String,
    pub policy_digest: String,
    pub redaction_generation: u64,
    pub withheld_slots: Vec<String>,
    pub baseline: ReplayEvidenceSetSummary,
    pub counterfactual: ReplayEvidenceSetSummary,
    pub replay_influence: ReplayInfluence,
    pub memory_state_was_read_only: bool,
    pub claim_boundary: String,
}

/// Stored counterfactual replay record.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct StoredCounterfactualReplay {
    pub replay_id: String,
    pub idempotency_key: String,
    pub capsule_id: String,
    pub source_receipt_id: String,
    pub receipt_id: Option<String>,
    pub algorithm_version: String,
    pub redaction_generation: u64,
    pub withheld_slots: Vec<String>,
    pub privacy_state: ReplayPrivacyState,
    pub result: Option<CounterfactualReplayResult>,
    pub created_at: DateTime<Utc>,
}

/// Result of replay creation or idempotent retry.
#[derive(Debug, Clone, PartialEq)]
pub struct DurableCounterfactualReplay {
    pub replay: StoredCounterfactualReplay,
    pub reused_existing: bool,
}

/// Attestation status of a stored receipt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReceiptAttestationStatus {
    LegacyUnsigned,
    SignedV1,
}

/// One atomic signed-receipt write request.
pub struct SignedReceiptWrite<'a> {
    pub receipt: &'a Receipt,
    pub attestation: &'a ReceiptAttestationV1,
    pub signed: &'a SignedReceiptAttestation,
    pub disclosures: &'a [DisclosureMapping],
    pub run_id: Option<&'a str>,
    pub tool: Option<&'a str>,
    pub query: Option<&'a str>,
}

/// Durable identifiers returned after a signed receipt commits.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DurableSignedReceipt {
    pub receipt_id: String,
    pub chain_id: String,
    pub sequence: u64,
    pub payload_digest: String,
    pub entry_digest: String,
    pub signing_key_id: String,
    pub signer_key_fingerprint: String,
}

/// Commit result for a signed retrieval receipt and its frozen replay capsule.
#[derive(Debug, Clone, PartialEq)]
pub struct DurableSignedRetrievalReceipt {
    pub receipt: DurableSignedReceipt,
    pub replay_capsule: DurableRetrievalReplayCapsule,
}

/// Locally re-verified stored receipt attestation state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredReceiptAttestationVerification {
    pub report: VerificationReport,
    pub receipt_binding_valid: bool,
}

impl StoredReceiptAttestationVerification {
    pub fn is_valid(&self) -> bool {
        self.report.is_valid() && self.receipt_binding_valid
    }
}
