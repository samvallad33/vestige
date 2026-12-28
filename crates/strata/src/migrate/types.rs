//! Public types, constants, options, errors, and report structs for Vestige v3 → Strata migration.

use std::path::Path;
use std::time::Duration;

/// Parameter set implemented by this migrator (`v4-migrate/2` adds `FSRS_STATE` frames).
pub const PARAMS_ID: &str = "v4-migrate/2";

/// Initial parameter set without `FSRS_STATE` frames.
pub const PARAMS_ID_V1: &str = "v4-migrate/1";

/// Whether a log written under `params_id` carries `FSRS_STATE` frames.
pub fn params_carry_fsrs_states(params_id: &str) -> bool {
    params_id != PARAMS_ID_V1
}

/// Algorithm version targeted by the `FSRS_STATE` stability fit.
pub const FSRS_STATE_ALGO: u32 = strata::kernel::fsrs::ALGO_V2;

/// Declared 8-type edge vocabulary; all other v3 `memory_connections` types migrate as [`LEGACY_INFERRED_KIND`].
pub const STRATA_EDGE_VOCABULARY: [&str; 8] = [
    "touched",
    "anchored_to",
    "derived_from",
    "supersedes",
    "corrects",
    "closed_by",
    "projected_to",
    "evidence_of",
];

/// `EdgeRecord.link_type` value used for every inferred v3 link.
pub const LEGACY_INFERRED_KIND: &str = "legacy_inferred";

/// Hook invoked on the staging directory while holding the staging lock.
pub type BeforePublish = Box<dyn FnOnce(&Path) -> Result<(), String>>;

/// Source table whose rows ride in [`Carryover::intentions`].
pub const INTENTIONS_TABLE: &str = "intentions";
/// Source table whose rows ride in [`Carryover::anchors`].
pub const CODE_ANCHORS_TABLE: &str = "code_memory_anchors";

/// Decoded v3 `intentions` row (timestamps in unix ms, text verbatim).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntentionRow {
    pub id: String,
    pub content: String,
    pub trigger_type: String,
    pub trigger_data: String,
    pub priority: i32,
    pub status: String,
    pub created_at_ms: i64,
    pub deadline_ms: Option<i64>,
    pub fulfilled_at_ms: Option<i64>,
    pub reminder_count: i32,
    pub last_reminded_at_ms: Option<i64>,
    pub notes: Option<String>,
    pub tags: Vec<String>,
    pub related_memories: Vec<String>,
    pub snoozed_until_ms: Option<i64>,
    pub source_type: String,
    pub source_data: Option<String>,
    pub scope: Option<String>,
}

/// Decoded v3 `code_memory_anchors` row (timestamps in unix ms).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnchorRow {
    pub id: String,
    pub node_id: String,
    pub file_path: String,
    pub symbol: Option<String>,
    pub symbol_kind: Option<String>,
    pub start_line: Option<u32>,
    pub end_line: Option<u32>,
    pub span_lines: Option<u32>,
    pub content_hash: Option<String>,
    pub captured_at_ms: i64,
    pub last_verified_at_ms: Option<i64>,
    pub last_status: Option<String>,
}

/// v3 rows admitted after the migration receipt as store writes, in source row order.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Carryover {
    pub intentions: Vec<IntentionRow>,
    pub anchors: Vec<AnchorRow>,
}

/// Admits a [`Carryover`] into the staged log and returns admitted intention count.
pub type CarryOverHook = Box<dyn FnOnce(&Path, &Carryover) -> Result<u64, String>>;

/// Options for one migration run.
#[derive(Default)]
pub struct MigrateOptions {
    pub dry_run: bool,
    pub accept_wal_snapshot: bool,
    pub seed: Option<[u8; 32]>,
    pub before_import: Option<BeforePublish>,
    pub before_publish: Option<BeforePublish>,
    pub carry_over: Option<CarryOverHook>,
}

impl std::fmt::Debug for MigrateOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MigrateOptions")
            .field("dry_run", &self.dry_run)
            .field("accept_wal_snapshot", &self.accept_wal_snapshot)
            .field("seed", &self.seed)
            .field(
                "before_import",
                &self.before_import.as_ref().map(|_| "Some"),
            )
            .field(
                "before_publish",
                &self.before_publish.as_ref().map(|_| "Some"),
            )
            .field("carry_over", &self.carry_over.as_ref().map(|_| "Some"))
            .finish()
    }
}

/// Errors stopping a migration run before publication.
#[derive(Debug, thiserror::Error)]
pub enum MigrationError {
    #[error("migration source not found: {0}")]
    SourceNotFound(String),
    #[error("unsupported migration source: {0}")]
    UnsupportedSource(String),
    #[error("source store error: {0}")]
    Source(String),
    #[error("refusing non-empty WAL {path}; rerun with --accept-wal-snapshot")]
    WalPresent { path: String },
    #[error("broken receipt_envelopes hash chain: {0}")]
    BrokenEnvelopeChain(String),
    #[error("destination {path} is not empty and is not a completed migration of this source")]
    DestinationNotEmpty { path: String },
    #[error(
        "source changed during migration (before {before}, after {after}); the destination log is incomplete and must not be trusted"
    )]
    SourceTampered { before: String, after: String },
    #[error("corrupt source data: {0}")]
    Corrupt(String),
    #[error("strata log error: {0}")]
    Strata(String),
    #[error("strata kernel error: {0}")]
    Kernel(String),
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

/// Outcome of one migration run.
#[derive(Debug, Clone, serde::Serialize)]
pub struct MigrationReport {
    pub nodes: u64,
    pub edges: u64,
    pub fsrs_events: u64,
    pub intentions_carried: u64,
    pub skipped_tables: Vec<String>,
    pub verify_passed: bool,
    pub dropped_vectors: u64,
    pub fsrs_states: u64,
    #[serde(default)]
    pub skipped_dangling_edges: u64,
    #[serde(default)]
    pub skipped_dangling_cards: u64,
    pub envelope_head: String,
    pub source_blake3: String,
    pub receipt_digest: Option<String>,
    pub receipt_verified: bool,
    pub idempotent_reuse: bool,
    #[serde(serialize_with = "ser_duration_secs", rename = "durationSeconds")]
    pub duration: Duration,
}

fn ser_duration_secs<S: serde::Serializer>(
    duration: &Duration,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    serializer.serialize_f64(duration.as_secs_f64())
}

/// Suffix appended to a destination directory's file name for atomic staging.
pub const STAGING_SUFFIX: &str = ".strata-staging";
