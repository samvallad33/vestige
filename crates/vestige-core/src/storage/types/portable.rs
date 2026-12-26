use super::{DateTime, DecayFunction, Deserialize, MemoryPr, Receipt, Serialize, SynapticTag, Utc};

/// Frozen scoring policy supplied by the cognitive engine.
#[derive(Debug, Clone)]
pub struct SynapticCapturePolicy {
    pub backward_hours: f64,
    pub forward_hours: f64,
    pub tag_lifetime_hours: f64,
    pub minimum_tag_strength: f64,
    pub maximum_captures: usize,
    pub decay_function: DecayFunction,
}

/// Durable importance-event evaluation request.
#[derive(Debug, Clone)]
pub struct SynapticCaptureRequest {
    pub trigger_memory_id: String,
    pub event_type: String,
    pub occurred_at: DateTime<Utc>,
    pub strength: f64,
    pub policy: SynapticCapturePolicy,
}

/// Observable result of a committed capture transaction.
#[derive(Debug, Clone)]
pub struct DurableSynapticCapture {
    pub event_id: String,
    pub receipt: Receipt,
    pub captured_count: usize,
    pub reused_existing: bool,
}

/// Privacy-safe numeric snapshot of an importance signal.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SynapticSignalSnapshot {
    pub novelty: f64,
    pub arousal: f64,
    pub reward: f64,
    pub attention: f64,
    pub composite: f64,
}

/// Frozen V2 importance event supplied with the tag produced by one ingest.
#[derive(Debug, Clone)]
pub struct SynapticImportanceEvent {
    pub event_type: String,
    pub occurred_at: DateTime<Utc>,
    pub strength: f64,
    pub policy: SynapticCapturePolicy,
    pub signal_snapshot: SynapticSignalSnapshot,
}

/// Atomic event + tag request used by `smart_ingest` V2.
#[derive(Debug, Clone)]
pub struct SynapticIngestRequest {
    pub memory_id: String,
    pub tag: Option<SynapticTag>,
    pub event: Option<SynapticImportanceEvent>,
}

/// Immutable V2 forward pair receipt.
#[derive(Debug, Clone)]
pub struct DurableSynapticPairReceipt {
    pub event_id: String,
    pub receipt: Receipt,
    pub disposition: crate::trace::SynapticCaptureDisposition,
    pub reused_existing: bool,
}

/// Observable result of one committed V2 ingest transaction.
#[derive(Debug, Clone)]
pub struct SynapticIngestOutcome {
    pub event: Option<DurableSynapticCapture>,
    pub tag_id: Option<String>,
    pub tag_persisted: bool,
    pub tag_active: bool,
    pub forward_receipts: Vec<DurableSynapticPairReceipt>,
}

/// Full exact portable archive.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PortableArchive {
    pub archive_format: String,
    pub vestige_version: String,
    pub schema_version: u32,
    pub exported_at: DateTime<Utc>,
    pub mode: String,
    pub tables: Vec<PortableTable>,
}

impl PortableArchive {
    /// Count all rows across all tables.
    pub fn total_rows(&self) -> usize {
        self.tables.iter().map(|table| table.rows.len()).sum()
    }
}

/// One table in a portable archive.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PortableTable {
    pub name: String,
    pub columns: Vec<String>,
    pub rows: Vec<Vec<PortableValue>>,
}

/// Portable scalar value encoded in JSON.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "value", rename_all = "camelCase")]
pub enum PortableValue {
    Null,
    Integer(i64),
    Real(f64),
    Text(String),
    Blob(String),
}

/// Import behavior for duplicate primary keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PortableImportMode {
    EmptyOnly,
    Merge,
}

/// Summary of an exact portable import.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PortableImportReport {
    pub tables_imported: usize,
    pub rows_imported: usize,
    pub tables_skipped: usize,
    pub fts_rebuilt: bool,
    #[serde(default)]
    pub rows_inserted: usize,
    #[serde(default)]
    pub rows_updated: usize,
    #[serde(default)]
    pub rows_skipped: usize,
    #[serde(default)]
    pub rows_deleted: usize,
    #[serde(default)]
    pub conflicts_kept_local: usize,
}

/// Side effect applied while atomically deciding a pre-execution mutation PR.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PendingMemoryMutationEffect {
    Kept,
    Purged,
    Suppressed,
}

/// Result of deciding a PR created before a destructive mutation.
#[derive(Debug, Clone)]
pub struct PendingMemoryMutationDecision {
    pub pr: MemoryPr,
    pub effect: PendingMemoryMutationEffect,
}

/// Roll-up summary of one agent run for the Black Box run list.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AgentRunSummary {
    pub run_id: String,
    pub first_tool: Option<String>,
    pub event_count: i64,
    pub retrieved_count: i64,
    pub suppressed_count: i64,
    pub write_count: i64,
    pub veto_count: i64,
    pub started_at: i64,
    pub last_at: i64,
}
