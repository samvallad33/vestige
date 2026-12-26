use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanLifecycle {
    Active,
    Fulfilled,
    Disputed,
    Cancelled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Readiness {
    Ready,
    Unknown,
    Blocked,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RequirementState {
    Satisfied,
    Unmet,
    Missing,
    Unknown,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanVersion {
    pub version: u32,
    pub revised_at: DateTime<Utc>,
    pub description: String,
    pub priority: Priority,
    pub requirements: Vec<Requirement>,
    pub min_attention_interval_seconds: u64,
    pub conflict_keys: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletionRecord {
    pub basis: CompletionBasis,
    pub plan_version: u32,
    pub completed_at: DateTime<Utc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disputed_at: Option<DateTime<Utc>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dispute_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CancellationRecord {
    pub reason: String,
    pub plan_version: u32,
    pub cancelled_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Plan {
    pub id: String,
    pub original_description: String,
    pub versions: Vec<PlanVersion>,
    pub lifecycle: PlanLifecycle,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completion: Option<CompletionRecord>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cancellation: Option<CancellationRecord>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_attention_acknowledged_at: Option<DateTime<Utc>>,
}

pub(super) static EMPTY_PLAN_VERSION: std::sync::OnceLock<PlanVersion> = std::sync::OnceLock::new();

impl Plan {
    pub fn current(&self) -> &PlanVersion {
        self.versions.last().unwrap_or_else(|| {
            EMPTY_PLAN_VERSION.get_or_init(|| PlanVersion {
                version: 0,
                revised_at: DateTime::UNIX_EPOCH,
                description: String::new(),
                priority: Priority::Normal,
                requirements: Vec::new(),
                min_attention_interval_seconds: 0,
                conflict_keys: Vec::new(),
            })
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvidenceSource {
    pub source_key: String,
    pub revision: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<EvidenceValue>,
    pub observed_events: BTreeSet<String>,
    pub covered_events: BTreeSet<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coverage_start: Option<DateTime<Utc>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coverage_end: Option<DateTime<Utc>>,
    pub observed_at: DateTime<Utc>,
    pub provenance: EvidenceProvenance,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceProvenance {
    CallerAsserted,
}

/// Immutable ref-counted raw JSON buffer (`Arc<Box<RawValue>>`) so cloning
/// `IntentionGraph` on every `apply()` is an O(1) refcount bump and
/// `validate_state()` checks byte length in O(1) without re-serializing.
#[derive(Debug, Clone)]
pub struct CachedRawJson(pub(super) Arc<Box<RawValue>>);

impl CachedRawJson {
    pub fn from_value(value: &Value) -> Result<Self, String> {
        let raw = serde_json::value::to_raw_value(value)
            .map_err(|e| format!("cannot encode observation receipt response: {e}"))?;
        Ok(Self(Arc::new(raw)))
    }

    pub fn to_value(&self) -> Result<Value, String> {
        serde_json::from_str(self.0.get())
            .map_err(|e| format!("cannot decode cached observation receipt response: {e}"))
    }

    #[must_use]
    pub fn byte_len(&self) -> usize {
        self.0.get().len()
    }
}

impl Serialize for CachedRawJson {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        self.0.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for CachedRawJson {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = Box::<RawValue>::deserialize(deserializer)?;
        Ok(Self(Arc::new(raw)))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObservationReceipt {
    pub event_id: String,
    pub command_digest: String,
    pub source_key: String,
    pub source_revision: u64,
    pub response: CachedRawJson,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RequirementEvaluation {
    pub requirement_id: String,
    pub state: RequirementState,
    pub detail: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_revision: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvaluationSnapshot {
    pub plan_id: String,
    pub plan_version: u32,
    pub lifecycle: PlanLifecycle,
    pub readiness: Readiness,
    pub requirements: Vec<RequirementEvaluation>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvaluationRecord {
    pub label: String,
    pub evaluated_at: DateTime<Utc>,
    pub snapshot: EvaluationSnapshot,
    pub record_kind: EvaluationRecordKind,
    pub cryptographic_proof: bool,
    pub grants_authority: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvaluationRecordKind {
    DeterministicEvaluation,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttentionEvent {
    pub queue_id: String,
    pub fingerprint: String,
    pub plan_id: String,
    pub priority: Priority,
    pub created_at: DateTime<Utc>,
    pub deliver_after: DateTime<Utc>,
    pub reason: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub acknowledged_at: Option<DateTime<Utc>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub superseded_at: Option<DateTime<Utc>>,
}
