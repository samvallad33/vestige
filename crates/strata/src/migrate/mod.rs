//! One-shot read-only Vestige v3 / portable-archive → STRATA migration.
//!
//! Replays a Vestige v3 store strictly read-only into an append-only STRATA log
//! sealed by a signed `MIGRATION_RECEIPT` (kind 46). Source files are hashed
//! with BLAKE3 before any read and re-hashed before sealing; any mutation
//! aborts staging and leaves the destination untouched.
//!
//! `fsrs_cards` rows synthesize deterministic rating series (`reps - lapses`
//! rating-3 events followed by `lapses` rating-1 events) with `reviewed_at_ms`
//! on the final event. `knowledge_nodes` rows without an `fsrs_cards` row emit
//! one `FSRS_STATE` frame whose stability is refit at the source clock so
//! Strata's decay curve matches v3's retrievability. `intentions` and
//! `code_memory_anchors` decode into [`Carryover`] for post-receipt admission.

#![forbid(unsafe_code)]

pub mod records;
pub mod snapshot;
#[cfg(feature = "sqlite-reader")]
pub mod source;

#[cfg(feature = "sqlite-reader")]
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::time::Duration;
#[cfg(feature = "sqlite-reader")]
use std::time::Instant;

#[cfg(feature = "sqlite-reader")]
use strata::StrataLog;
#[cfg(feature = "sqlite-reader")]
use strata::kernel::checkpoint::{Checkpoint, checkpoint_hash};
#[cfg(feature = "sqlite-reader")]
use strata::kernel::event::ReviewEvent;
#[cfg(feature = "sqlite-reader")]
use strata::kernel::fsrs::ALGO_V1;
#[cfg(feature = "sqlite-reader")]
use strata::kernel::kernel::Kernel;
#[cfg(feature = "sqlite-reader")]
use strata::kernel::verify::verify_with_head;
#[cfg(feature = "sqlite-reader")]
use vestige_core::storage::{PortableArchive, PortableValue};

pub use records::{
    EdgeRecord, FsrsStateRecord, GenesisRecord, KIND_FSRS_STATE, KIND_MIGRATION_RECEIPT,
    MigrationReceipt, NodeRecord, ParamsRecord, RECEIPT_SIGNING_KEY_ID, RECORD_VERSION,
    ReceiptBody, SourceKey, SupersessionRecord, TombstoneRecord,
};
pub use snapshot::{Snapshot, read_snapshot};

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

#[cfg(feature = "sqlite-reader")]
const BATCH_FRAMES: usize = 1024;

#[cfg(feature = "sqlite-reader")]
const MAPPED_TABLES: &[&str] = &[
    "knowledge_nodes",
    "memory_connections",
    "fsrs_cards",
    "sync_tombstones",
    "deletion_tombstones",
];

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

/// Migrate `<source>` into `<strata_dir>` with default options.
#[cfg(feature = "sqlite-reader")]
pub fn migrate(source: &Path, strata_dir: &Path) -> Result<MigrationReport, MigrationError> {
    migrate_with_options(source, strata_dir, MigrateOptions::default())
}

/// Migrate `<source>` into `<strata_dir>` with explicit options.
#[cfg(feature = "sqlite-reader")]
pub fn migrate_with_options(
    source: &Path,
    strata_dir: &Path,
    options: MigrateOptions,
) -> Result<MigrationReport, MigrationError> {
    let started = Instant::now();
    let scratch_parent = strata_dir
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut scratch = source::Scratch::new(scratch_parent);
    let (files, _snapshotted) =
        source::prepare_source(source, options.accept_wal_snapshot, &mut scratch)?;

    let is_db_file = source::is_sqlite_file(&files.db)?;
    let blake3_before = if is_db_file {
        files.blake3_hex()?
    } else {
        String::new()
    };
    let snapshot = source::load_snapshot(&files)?;

    if options.dry_run {
        return Ok(unwritten_report(&snapshot, &blake3_before, None, started));
    }

    stage_import(
        strata_dir,
        options.seed,
        &blake3_before,
        is_db_file,
        snapshot,
        started,
        is_db_file.then_some(&files),
        Hooks {
            before_import: options.before_import,
            before_publish: options.before_publish,
            carry_over: options.carry_over,
        },
    )
}

#[cfg(feature = "sqlite-reader")]
struct Hooks {
    before_import: Option<BeforePublish>,
    before_publish: Option<BeforePublish>,
    carry_over: Option<CarryOverHook>,
}

/// Suffix appended to a destination directory's file name for atomic staging.
pub const STAGING_SUFFIX: &str = ".strata-staging";

#[cfg(feature = "sqlite-reader")]
const STAGING_LOCK_POLL: Duration = Duration::from_millis(20);

#[cfg(feature = "sqlite-reader")]
fn staging_path(dest: &Path) -> std::path::PathBuf {
    let name = dest
        .file_name()
        .unwrap_or_else(|| std::ffi::OsStr::new("strata"));
    let mut staging_name = name.to_os_string();
    staging_name.push(STAGING_SUFFIX);
    dest.with_file_name(staging_name)
}

#[cfg(feature = "sqlite-reader")]
fn staging_lock_path(staging: &Path) -> std::path::PathBuf {
    let name = staging
        .file_name()
        .unwrap_or_else(|| std::ffi::OsStr::new("strata-staging"));
    let mut lock_name = std::ffi::OsString::from(".");
    lock_name.push(name);
    lock_name.push(".lock");
    staging.with_file_name(lock_name)
}

#[cfg(feature = "sqlite-reader")]
fn destination_occupied(dir: &Path) -> Result<bool, MigrationError> {
    if !dir.exists() {
        return Ok(false);
    }
    if !dir.is_dir() {
        return Ok(true);
    }
    for entry in std::fs::read_dir(dir)? {
        if !entry?.file_name().to_string_lossy().starts_with('.') {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Read a `MIGRATION_RECEIPT` for `source_blake3` without opening the log.
#[cfg(feature = "sqlite-reader")]
fn receipt_matching(dir: &Path, source_blake3: &str) -> Option<records::MigrationReceipt> {
    use borsh::BorshDeserialize;

    if !dir.is_dir() {
        return None;
    }
    let key_path = dir.join(records::RECEIPT_KEY_FILE);
    let pinned_receipt_vk = if key_path.exists() {
        let seed: [u8; 32] = std::fs::read(&key_path).ok()?.try_into().ok()?;
        Some(
            ed25519_dalek::SigningKey::from_bytes(&seed)
                .verifying_key()
                .to_bytes(),
        )
    } else {
        None
    };
    let mut segs: Vec<_> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "seg"))
        .collect();
    segs.sort();
    for path in segs {
        let bytes = std::fs::read(&path).ok()?;
        let mut cursor = bytes.as_slice();
        let header = strata::SegmentHeader::deserialize_reader(&mut cursor).ok()?;
        let mut expected_prev_frame = strata::header_hash(&header);
        while !cursor.is_empty() {
            if cursor.len() == strata::TRAILER_WIRE_SIZE
                && cursor.starts_with(&strata::TRAILER_MAGIC)
            {
                break;
            }
            let frame = strata::Frame::deserialize_reader(&mut cursor).ok()?;
            if frame.payload_blake3 != strata::payload_blake3(frame.kind, &frame.payload)
                || frame.prev_frame_hash != expected_prev_frame
            {
                return None;
            }
            expected_prev_frame = strata::frame_hash(&frame);
            if frame.kind == records::KIND_MIGRATION_RECEIPT
                && let Ok(receipt) = records::decode_receipt(&frame.payload)
                && receipt.body.source_blake3_before == source_blake3
                && receipt.body.source_blake3_after == source_blake3
                && receipt.verify_checksum()
                && receipt.verify_signature()
                && pinned_receipt_vk.is_none_or(|vk| vk == receipt.verifying_key)
            {
                return Some(receipt);
            }
        }
    }
    None
}

#[cfg(feature = "sqlite-reader")]
#[allow(
    clippy::too_many_arguments,
    reason = "internal staging coordinator threads caller-prepared migration state, lock, and hooks"
)]
fn stage_import(
    dest: &Path,
    seed: Option<[u8; 32]>,
    source_blake3: &str,
    allow_idempotent: bool,
    snapshot: source::SourceSnapshot,
    started: Instant,
    files: Option<&source::SourceFiles>,
    hooks: Hooks,
) -> Result<MigrationReport, MigrationError> {
    let staging = staging_path(dest);
    if let Some(parent) = staging.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let lock_path = staging_lock_path(&staging);
    loop {
        if destination_occupied(dest)? {
            if allow_idempotent && let Some(receipt) = receipt_matching(dest, source_blake3) {
                return Ok(unwritten_report(
                    &snapshot,
                    source_blake3,
                    Some(&receipt),
                    started,
                ));
            }
            return Err(MigrationError::DestinationNotEmpty {
                path: dest.display().to_string(),
            });
        }
        let Some(lock) = try_staging_lock(&lock_path)? else {
            std::thread::sleep(STAGING_LOCK_POLL);
            continue;
        };
        if destination_occupied(dest)? {
            drop(lock);
            continue;
        }
        if staging.exists() {
            std::fs::remove_dir_all(&staging)?;
        }
        std::fs::create_dir(&staging)?;
        let res = run_staged_import(
            &staging,
            dest,
            seed,
            source_blake3,
            snapshot,
            started,
            files,
            hooks,
        );
        if res.is_err() {
            let _ = std::fs::remove_dir_all(&staging);
        }
        drop(lock);
        return res;
    }
}

#[cfg(feature = "sqlite-reader")]
#[allow(
    clippy::too_many_arguments,
    reason = "internal lock-guarded importer threads staging paths, seed, snapshot, and hooks"
)]
fn run_staged_import(
    staging: &Path,
    dest: &Path,
    seed: Option<[u8; 32]>,
    source_blake3: &str,
    snapshot: source::SourceSnapshot,
    started: Instant,
    files: Option<&source::SourceFiles>,
    hooks: Hooks,
) -> Result<MigrationReport, MigrationError> {
    let Hooks {
        before_import,
        before_publish,
        carry_over,
    } = hooks;
    let carryover = if carry_over.is_some() {
        extract_carryover(&snapshot.archive)?
    } else {
        Carryover::default()
    };
    if let Some(hook) = before_import {
        hook(staging).map_err(MigrationError::Strata)?;
    }
    let log = open_log(staging, seed)?;
    let outcome = migrate_snapshot_into(&snapshot, &log, source_blake3)?;

    if std::env::var_os("STRATA_MIGRATE_SIGKILL_WINDOW").is_some() {
        std::thread::sleep(Duration::from_secs(60));
    }

    let sealed_hash = if let Some(files) = files {
        let blake3_after = files.blake3_hex()?;
        if source_blake3 != blake3_after {
            return Err(MigrationError::SourceTampered {
                before: source_blake3.to_string(),
                after: blake3_after,
            });
        }
        blake3_after
    } else {
        source_blake3.to_string()
    };

    let mut report = finish(log, staging, &outcome, snapshot, &sealed_hash, started)?;
    if !report.verify_passed {
        return Err(MigrationError::Strata("replay verification failed".into()));
    }
    if let Some(hook) = before_publish {
        hook(staging).map_err(MigrationError::Strata)?;
    }
    if let Some(hook) = carry_over {
        let expected = carryover.intentions.len() as u64;
        let carried = hook(staging, &carryover).map_err(MigrationError::Strata)?;
        if carried != expected {
            return Err(MigrationError::Strata(format!(
                "carry-over admitted {carried} of {expected} intentions"
            )));
        }
        report.intentions_carried = carried;
        report
            .skipped_tables
            .retain(|t| t != INTENTIONS_TABLE && t != CODE_ANCHORS_TABLE);
    }
    publish(staging, dest)?;
    Ok(report)
}

#[cfg(feature = "sqlite-reader")]
fn try_staging_lock(path: &Path) -> Result<Option<std::fs::File>, MigrationError> {
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)?;
    match file.try_lock() {
        Ok(()) => Ok(Some(file)),
        Err(std::fs::TryLockError::WouldBlock) => Ok(None),
        Err(std::fs::TryLockError::Error(err)) => Err(err.into()),
    }
}

#[cfg(feature = "sqlite-reader")]
fn publish(staging: &Path, dest: &Path) -> Result<(), MigrationError> {
    if dest.exists() {
        for entry in std::fs::read_dir(dest)? {
            let entry = entry?;
            let name = entry.file_name();
            if name.to_string_lossy().starts_with('.') {
                std::fs::rename(entry.path(), staging.join(&name))?;
            }
        }
        std::fs::remove_dir_all(dest)?;
    }
    std::fs::rename(staging, dest)?;
    Ok(())
}

#[cfg(feature = "sqlite-reader")]
fn unwritten_report(
    snapshot: &source::SourceSnapshot,
    source_blake3: &str,
    receipt: Option<&records::MigrationReceipt>,
    started: Instant,
) -> MigrationReport {
    let dangling = dangling_rows(&snapshot.archive);
    MigrationReport {
        nodes: table_rows(snapshot, "knowledge_nodes"),
        edges: table_rows(snapshot, "memory_connections") - dangling.edges,
        fsrs_events: table_rows(snapshot, "fsrs_cards") - dangling.cards,
        intentions_carried: 0,
        skipped_tables: skipped_tables_for(snapshot),
        verify_passed: true,
        dropped_vectors: snapshot.dropped_vectors,
        fsrs_states: planned_fsrs_states(&snapshot.archive),
        skipped_dangling_edges: dangling.edges,
        skipped_dangling_cards: dangling.cards,
        envelope_head: snapshot.envelope_head.clone().unwrap_or_default(),
        source_blake3: receipt.map_or_else(
            || source_blake3.to_string(),
            |r| r.body.source_blake3_before.clone(),
        ),
        receipt_digest: receipt.map(|r| blake3::Hash::from_bytes(r.checksum).to_hex().to_string()),
        receipt_verified: receipt.is_some_and(|r| r.verify_checksum() && r.verify_signature()),
        idempotent_reuse: receipt.is_some(),
        duration: started.elapsed(),
    }
}

#[cfg(feature = "sqlite-reader")]
fn open_log(strata_dir: &Path, pinned_seed: Option<[u8; 32]>) -> Result<StrataLog, MigrationError> {
    let seed = if let Some(seed) = pinned_seed {
        seed
    } else {
        let mut seed = [0u8; 32];
        getrandom::fill(&mut seed).map_err(|e| {
            MigrationError::Io(std::io::Error::other(format!(
                "no OS entropy for the log signing seed: {e}"
            )))
        })?;
        seed
    };
    StrataLog::open_seeded(strata_dir, seed).map_err(|e| MigrationError::Strata(e.to_string()))
}

#[cfg(feature = "sqlite-reader")]
#[derive(Default)]
struct DanglingRows {
    edges: u64,
    cards: u64,
}

#[cfg(feature = "sqlite-reader")]
fn dangling_rows(archive: &PortableArchive) -> DanglingRows {
    let mut out = DanglingRows::default();
    let ids: HashSet<&str> =
        source::table(archive, "knowledge_nodes").map_or_else(HashSet::new, |table| {
            (0..table.rows.len())
                .filter_map(|i| source::Row::new(table, i).text("id").ok())
                .collect()
        });
    if let Some(table) = source::table(archive, "memory_connections") {
        for index in 0..table.rows.len() {
            let row = source::Row::new(table, index);
            let live = |col: &str| row.text(col).is_ok_and(|id| ids.contains(id));
            if !(live("source_id") && live("target_id")) {
                out.edges += 1;
            }
        }
    }
    if let Some(table) = source::table(archive, "fsrs_cards") {
        for index in 0..table.rows.len() {
            if !source::Row::new(table, index)
                .text("memory_id")
                .is_ok_and(|id| ids.contains(id))
            {
                out.cards += 1;
            }
        }
    }
    out
}

#[cfg(feature = "sqlite-reader")]
fn table_rows(snapshot: &source::SourceSnapshot, table: &str) -> u64 {
    source::table(&snapshot.archive, table).map_or(0, |t| t.rows.len() as u64)
}

#[cfg(feature = "sqlite-reader")]
fn skipped_tables_for(snapshot: &source::SourceSnapshot) -> Vec<String> {
    snapshot
        .all_nonempty_tables
        .iter()
        .filter(|(name, _)| !MAPPED_TABLES.contains(&name.as_str()))
        .map(|(name, _)| name.clone())
        .collect()
}

#[cfg(feature = "sqlite-reader")]
struct ReplayOutcome {
    nodes: u64,
    edges: u64,
    fsrs_events: u64,
    fsrs_states: u64,
    skipped_dangling_edges: u64,
    skipped_dangling_cards: u64,
    anchor: [u8; 32],
}

#[cfg(feature = "sqlite-reader")]
fn migrate_snapshot_into(
    snapshot: &source::SourceSnapshot,
    log: &StrataLog,
    source_blake3: &str,
) -> Result<ReplayOutcome, MigrationError> {
    let archive = &snapshot.archive;

    let (mut node_records, kernel_ids, supersessions) = extract_nodes(archive)?;
    let (edge_records, skipped_dangling_edges) = extract_edges(archive, &kernel_ids)?;
    let tombstones = extract_tombstones(archive)?;
    let walk_nodes = extract_walk_receipts(snapshot, &kernel_ids);
    attach_fsrs_legacy(archive, &kernel_ids, &mut node_records)?;

    let mut nodes = 0u64;
    let mut edges = 0u64;
    let mut fsrs_events = 0u64;
    let mut skipped_dangling_cards = 0u64;

    let mut writer = Writer::new(log);
    if log.head().frames_total == 0 {
        writer.push(
            records::KIND_GENESIS,
            borsh::to_vec(&GenesisRecord {
                record_version: RECORD_VERSION,
                archive_format: archive.archive_format.clone(),
                vestige_version: archive.vestige_version.clone(),
                schema_version: snapshot.schema_version,
            }),
        )?;
        writer.push(
            records::KIND_PARAMS,
            borsh::to_vec(&ParamsRecord {
                record_version: RECORD_VERSION,
                params_id: PARAMS_ID.to_string(),
                schema_version: snapshot.schema_version,
                source_blake3: source_blake3.to_string(),
                envelope_head: snapshot.envelope_head.clone().unwrap_or_default(),
            }),
        )?;
    }
    for record in node_records.iter().chain(walk_nodes.iter()) {
        writer.push(records::KIND_NODE, borsh::to_vec(record))?;
        nodes += 1;
    }
    for record in &edge_records {
        writer.push(records::KIND_EDGE, borsh::to_vec(record))?;
        edges += 1;
    }
    for record in &tombstones {
        writer.push(records::KIND_TOMBSTONE, borsh::to_vec(record))?;
    }
    for record in &supersessions {
        writer.push(records::KIND_SUPERSESSION, borsh::to_vec(record))?;
    }

    if let Some(table) = source::table(archive, "fsrs_cards") {
        for index in 0..table.rows.len() {
            let row = source::Row::new(table, index);
            let memory_id = row.text("memory_id")?;
            let Some(&kernel_id) = kernel_ids.get(memory_id) else {
                skipped_dangling_cards += 1;
                continue;
            };
            let reps = row.integer_or("reps", 0)?.clamp(0, i64::from(u32::MAX));
            let lapses = row.integer_or("lapses", 0)?.clamp(0, reps);
            let reviewed_at_ms = opt_col_ms(&row, "last_review")?;
            let ratings = fsrs_ratings_for(reps, lapses);
            let last = ratings.len().saturating_sub(1);
            for (i, rating) in ratings.into_iter().enumerate() {
                let event = ReviewEvent {
                    card_id: kernel_id,
                    rating,
                    event_seq: writer.next_seq(),
                };
                let mut payload = borsh::to_vec(&event)
                    .map_err(|e| MigrationError::Corrupt(format!("borsh encode review: {e}")))?;
                let clock = if i == last { reviewed_at_ms } else { None };
                payload.extend(
                    borsh::to_vec(&clock).map_err(|e| {
                        MigrationError::Corrupt(format!("borsh encode review: {e}"))
                    })?,
                );
                writer.push(records::KIND_FSRS_REVIEW, Ok(payload))?;
                fsrs_events += 1;
            }
        }
    }

    let mut fsrs_states = 0u64;
    for record in extract_fsrs_states(archive, &node_records)? {
        writer.push(records::KIND_FSRS_STATE, borsh::to_vec(&record))?;
        fsrs_states += 1;
    }
    writer.flush()?;

    let before_checkpoint = read_snapshot(log)?;
    let kernel = Kernel::<ReviewEvent>::for_version(ALGO_V1)
        .map_err(|e| MigrationError::Kernel(e.to_string()))?;
    let mut state = strata::kernel::state::State::default();
    kernel.apply_all(&mut state, before_checkpoint.reviews.iter());

    let prev = before_checkpoint
        .checkpoints
        .last()
        .map_or([0u8; 32], checkpoint_hash);
    let anchor = if writer.appended > 0 {
        let checkpoint = Checkpoint::seal(ALGO_V1, writer.last_frame_seq, prev, &state);
        let anchor = checkpoint_hash(&checkpoint);
        let bytes = borsh::to_vec(&checkpoint)
            .map_err(|e| MigrationError::Corrupt(format!("borsh encode checkpoint: {e}")))?;
        log.append(records::KIND_CHECKPOINT, &bytes)
            .map_err(|e| MigrationError::Strata(e.to_string()))?;
        anchor
    } else {
        prev
    };

    Ok(ReplayOutcome {
        nodes,
        edges,
        fsrs_events,
        fsrs_states,
        skipped_dangling_edges,
        skipped_dangling_cards,
        anchor,
    })
}

#[cfg(feature = "sqlite-reader")]
#[expect(
    clippy::needless_pass_by_value,
    reason = "consumes and drops StrataLog inside finish so Windows releases file handles before publish rename"
)]
fn finish(
    log: StrataLog,
    strata_dir: &Path,
    outcome: &ReplayOutcome,
    snapshot: source::SourceSnapshot,
    source_blake3: &str,
    started: Instant,
) -> Result<MigrationReport, MigrationError> {
    let mut table_counts = snapshot.table_counts.clone();
    if !snapshot.walk_receipts.is_empty() {
        table_counts.push((
            "walk_receipts".to_string(),
            snapshot.walk_receipts.len() as u64,
        ));
    }
    if outcome.skipped_dangling_edges > 0 {
        table_counts.push((
            "skipped_dangling_edges".to_string(),
            outcome.skipped_dangling_edges,
        ));
    }
    if outcome.skipped_dangling_cards > 0 {
        table_counts.push((
            "skipped_dangling_cards".to_string(),
            outcome.skipped_dangling_cards,
        ));
    }
    table_counts.sort();

    let key_dir = strata_dir.parent().unwrap_or(strata_dir);
    let signing = records::load_or_create_receipt_key(key_dir)?;
    let receipt = MigrationReceipt::seal(
        ReceiptBody {
            record_version: RECORD_VERSION,
            source_blake3_before: source_blake3.to_string(),
            source_blake3_after: source_blake3.to_string(),
            schema_version: snapshot.schema_version,
            envelope_head: snapshot.envelope_head.clone().unwrap_or_default(),
            counts: table_counts,
            dropped_vectors: snapshot.dropped_vectors,
            dropped_columns: vec![
                "node_embeddings.embedding (H1: vector values are dropped and counted)".to_string(),
                "schema_version.applied_at".to_string(),
                "receipt_envelopes.receipt_id/projection_json/issued_at/stored_at".to_string(),
            ],
            signing_key_id: RECEIPT_SIGNING_KEY_ID.to_string(),
        },
        &signing,
    );
    let receipt_bytes = borsh::to_vec(&receipt)
        .map_err(|e| MigrationError::Corrupt(format!("borsh encode receipt: {e}")))?;
    log.append(records::KIND_MIGRATION_RECEIPT, &receipt_bytes)
        .map_err(|e| MigrationError::Strata(e.to_string()))?;
    log.seal()
        .map_err(|e| MigrationError::Strata(e.to_string()))?;

    let verify_passed = verify_migrated(&log, outcome.anchor).unwrap_or(false);

    Ok(MigrationReport {
        nodes: outcome.nodes,
        edges: outcome.edges,
        fsrs_events: outcome.fsrs_events,
        intentions_carried: 0,
        skipped_tables: skipped_tables_for(&snapshot),
        verify_passed,
        dropped_vectors: snapshot.dropped_vectors,
        fsrs_states: outcome.fsrs_states,
        skipped_dangling_edges: outcome.skipped_dangling_edges,
        skipped_dangling_cards: outcome.skipped_dangling_cards,
        envelope_head: snapshot.envelope_head.unwrap_or_default(),
        source_blake3: source_blake3.to_string(),
        receipt_digest: Some(
            blake3::Hash::from_bytes(receipt.checksum)
                .to_hex()
                .to_string(),
        ),
        receipt_verified: receipt.verify_checksum() && receipt.verify_signature(),
        idempotent_reuse: false,
        duration: started.elapsed(),
    })
}

#[cfg(feature = "sqlite-reader")]
struct Writer<'a> {
    log: &'a StrataLog,
    batch: Vec<(u8, Vec<u8>)>,
    next: u64,
    appended: u64,
    last_frame_seq: u64,
}

#[cfg(feature = "sqlite-reader")]
impl<'a> Writer<'a> {
    fn new(log: &'a StrataLog) -> Self {
        Self {
            log,
            batch: Vec::new(),
            next: log.head().next_seq,
            appended: 0,
            last_frame_seq: 0,
        }
    }

    fn next_seq(&self) -> u64 {
        self.next
    }

    fn push(
        &mut self,
        kind: u8,
        payload: Result<Vec<u8>, borsh::io::Error>,
    ) -> Result<(), MigrationError> {
        let payload = payload
            .map_err(|e| MigrationError::Corrupt(format!("borsh encode kind {kind:#04x}: {e}")))?;
        if self.batch.len() >= BATCH_FRAMES {
            self.flush()?;
        }
        self.batch.push((kind, payload));
        self.last_frame_seq = self.next;
        self.next += 1;
        self.appended += 1;
        Ok(())
    }

    fn flush(&mut self) -> Result<(), MigrationError> {
        if self.batch.is_empty() {
            return Ok(());
        }
        let expected_base = self.next - self.batch.len() as u64;
        let acks = self
            .log
            .append_batch(std::mem::take(&mut self.batch))
            .map_err(|e| MigrationError::Strata(e.to_string()))?;
        for (offset, ack) in acks.iter().enumerate() {
            let expected = expected_base + offset as u64;
            if ack.seq != expected {
                return Err(MigrationError::Strata(format!(
                    "append ack mismatch: frame {expected} acked at seq {}",
                    ack.seq
                )));
            }
        }
        Ok(())
    }
}

#[cfg(feature = "sqlite-reader")]
fn verify_migrated(log: &StrataLog, anchor: [u8; 32]) -> Result<bool, MigrationError> {
    let tail_ok = log.verify_tail().is_ok();
    let snapshot = read_snapshot(log)?;
    let events = snapshot
        .reviews
        .iter()
        .map(|event| {
            let bytes = borsh::to_vec(event)
                .map_err(|e| MigrationError::Corrupt(format!("re-encode review event: {e}")))?;
            Ok((event.event_seq, blake3::hash(&bytes).into(), *event))
        })
        .collect::<Result<Vec<_>, MigrationError>>()?;
    let replay_ok =
        verify_with_head(&snapshot.checkpoints, Some(anchor), events.into_iter()).is_ok();
    Ok(tail_ok && replay_ok)
}

#[cfg(feature = "sqlite-reader")]
fn has_col(row: &source::Row<'_>, name: &str) -> bool {
    row.columns().iter().any(|c| c == name)
}

#[cfg(feature = "sqlite-reader")]
fn opt_col_str<'a>(row: &source::Row<'a>, name: &str) -> Result<Option<&'a str>, MigrationError> {
    if !has_col(row, name) {
        return Ok(None);
    }
    row.opt_text(name)
}

#[cfg(feature = "sqlite-reader")]
fn opt_col_string(row: &source::Row<'_>, name: &str) -> Result<Option<String>, MigrationError> {
    Ok(opt_col_str(row, name)?.map(str::to_string))
}

#[cfg(feature = "sqlite-reader")]
fn opt_col_ms(row: &source::Row<'_>, name: &str) -> Result<Option<i64>, MigrationError> {
    match opt_col_str(row, name)? {
        Some(raw) if !raw.is_empty() => Ok(Some(source::timestamp_ms(raw)?)),
        _ => Ok(None),
    }
}

#[cfg(feature = "sqlite-reader")]
fn column_text<'a>(row: &source::Row<'a>, name: &str) -> Result<Option<&'a str>, MigrationError> {
    Ok(opt_col_str(row, name)?.filter(|text| !text.is_empty()))
}

#[cfg(feature = "sqlite-reader")]
fn fsrs_ratings_for(reps: i64, lapses: i64) -> Vec<u8> {
    if reps <= 0 {
        return Vec::new();
    }
    let reps = usize::try_from(reps.min(i64::from(u32::MAX))).unwrap_or(usize::MAX);
    let again = usize::try_from(lapses.max(0)).unwrap_or(0).min(reps);
    let good = reps - again;
    let mut ratings = Vec::with_capacity(good + again);
    ratings.resize(good, 3);
    ratings.resize(good + again, 1);
    ratings
}

#[cfg(feature = "sqlite-reader")]
const FSRS_MAPPED_COLUMNS: &[&str] = &["memory_id", "reps", "lapses"];

#[cfg(feature = "sqlite-reader")]
fn attach_fsrs_legacy(
    archive: &PortableArchive,
    kernel_ids: &HashMap<String, u64>,
    node_records: &mut [NodeRecord],
) -> Result<(), MigrationError> {
    let Some(table) = source::table(archive, "fsrs_cards") else {
        return Ok(());
    };
    for index in 0..table.rows.len() {
        let row = source::Row::new(table, index);
        let Some(&kernel_id) = kernel_ids.get(row.text("memory_id")?) else {
            continue;
        };
        let legacy = capture_legacy("fsrs_cards", &row, FSRS_MAPPED_COLUMNS)?;
        if let Some(node) = node_records.iter_mut().find(|n| n.kernel_id == kernel_id) {
            node.legacy.extend(legacy);
        }
    }
    Ok(())
}

#[cfg(feature = "sqlite-reader")]
const DAY_MS: i64 = 86_400_000;
#[cfg(feature = "sqlite-reader")]
const V3_SENTIMENT_STABILITY_BOOST: f64 = 0.5;

#[cfg(feature = "sqlite-reader")]
fn carded_memory_ids(archive: &PortableArchive) -> Result<HashSet<String>, MigrationError> {
    let mut ids = HashSet::new();
    if let Some(table) = source::table(archive, "fsrs_cards") {
        for index in 0..table.rows.len() {
            ids.insert(
                source::Row::new(table, index)
                    .text("memory_id")?
                    .to_string(),
            );
        }
    }
    Ok(ids)
}

#[cfg(feature = "sqlite-reader")]
fn planned_fsrs_states(archive: &PortableArchive) -> u64 {
    let Some(table) = source::table(archive, "knowledge_nodes") else {
        return 0;
    };
    let carded = carded_memory_ids(archive).unwrap_or_default();
    (0..table.rows.len())
        .filter(|&i| {
            source::Row::new(table, i)
                .text("id")
                .is_ok_and(|id| !carded.contains(id))
        })
        .count() as u64
}

#[cfg(feature = "sqlite-reader")]
fn v3_decay(archive: &PortableArchive) -> f64 {
    let default = vestige_core::fsrs::DEFAULT_DECAY;
    let Some(table) = source::table(archive, "fsrs_config") else {
        return default;
    };
    (0..table.rows.len())
        .map(|i| source::Row::new(table, i))
        .find(|row| row.text("key").is_ok_and(|key| key == "w20"))
        .and_then(|row| row.get("value").ok().and_then(portable_f64))
        .filter(|w20| w20.is_finite() && *w20 > 0.0)
        .unwrap_or(default)
}

#[cfg(feature = "sqlite-reader")]
fn portable_f64(value: &PortableValue) -> Option<f64> {
    match value {
        PortableValue::Real(v) => Some(*v),
        #[expect(
            clippy::cast_precision_loss,
            reason = "integer coercion to f64 follows dynamic typing rules"
        )]
        PortableValue::Integer(v) => Some(*v as f64),
        PortableValue::Text(text) => text.trim().parse().ok(),
        PortableValue::Null | PortableValue::Blob(_) => None,
    }
}

#[cfg(feature = "sqlite-reader")]
fn fsrs_column(row: &source::Row<'_>, name: &str, default: f64) -> f64 {
    if !has_col(row, name) {
        return default;
    }
    row.get(name)
        .ok()
        .and_then(portable_f64)
        .filter(|v| v.is_finite())
        .unwrap_or(default)
}

#[cfg(feature = "sqlite-reader")]
fn v3_phase(row: &source::Row<'_>) -> strata::kernel::fsrs::CardPhase {
    use strata::kernel::fsrs::CardPhase;
    let state = opt_col_str(row, "learning_state")
        .ok()
        .flatten()
        .unwrap_or("");
    match state.trim().to_ascii_lowercase().as_str() {
        "review" => CardPhase::Review,
        "relearning" => CardPhase::Relearning,
        _ => CardPhase::Learning,
    }
}

#[cfg(feature = "sqlite-reader")]
fn extract_fsrs_states(
    archive: &PortableArchive,
    node_records: &[NodeRecord],
) -> Result<Vec<FsrsStateRecord>, MigrationError> {
    use strata::kernel::canonical::to_q32_32;
    use strata::kernel::fsrs::{D_MAX, D_MIN, FsrsFold};

    let Some(table) = source::table(archive, "knowledge_nodes") else {
        return Ok(Vec::new());
    };
    if node_records.len() != table.rows.len() {
        return Err(MigrationError::Corrupt(format!(
            "knowledge_nodes has {} rows but {} node records",
            table.rows.len(),
            node_records.len()
        )));
    }
    let carded = carded_memory_ids(archive)?;
    let w20 = v3_decay(archive);
    let import_clock_ms = chrono::Utc::now().timestamp_millis();
    let source_clock = node_records
        .iter()
        .map(|n| n.created_ms.max(n.updated_ms).max(n.last_accessed_ms))
        .max()
        .unwrap_or(0)
        .min(import_clock_ms);

    let mut records = Vec::new();
    for (index, node) in node_records.iter().enumerate() {
        let row = source::Row::new(table, index);
        if row.text("id")? != node.legacy_id {
            return Err(MigrationError::Corrupt(format!(
                "knowledge_nodes row {index} is not node {}",
                node.legacy_id
            )));
        }
        if carded.contains(&node.legacy_id) {
            continue;
        }
        let stability = fsrs_column(&row, "stability", 1.0);
        let difficulty = fsrs_column(&row, "difficulty", 5.0);
        let sentiment = fsrs_column(&row, "sentiment_magnitude", 0.0);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "value is clamped to 0.0..=f64::from(u32::MAX) before narrowing to u32"
        )]
        let reps = fsrs_column(&row, "reps", 0.0).clamp(0.0, f64::from(u32::MAX)) as u32;
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "value is clamped to 0.0..=f64::from(reps) before narrowing to u32"
        )]
        let lapses = fsrs_column(&row, "lapses", 0.0).clamp(0.0, f64::from(reps)) as u32;

        let reviewed_at_ms = node.last_accessed_ms;
        let fitted_at_ms = source_clock.max(reviewed_at_ms.saturating_add(DAY_MS));
        let elapsed_ms = fitted_at_ms.saturating_sub(reviewed_at_ms);
        #[expect(
            clippy::cast_precision_loss,
            reason = "elapsed seconds easily fit within 52-bit IEEE-754 mantissa"
        )]
        let v3_days = (elapsed_ms / 1000) as f64 / 86_400.0;
        let v3_retrievability = vestige_core::fsrs::retrievability_with_decay(
            stability * (1.0 + sentiment * V3_SENTIMENT_STABILITY_BOOST),
            v3_days,
            w20,
        );
        let whole_days = FsrsFold::elapsed_review_days(reviewed_at_ms, fitted_at_ms);
        let fitted =
            FsrsFold::stability_for_retrievability(v3_retrievability, whole_days, FSRS_STATE_ALGO)
                .map_err(|e| MigrationError::Kernel(e.to_string()))?;

        records.push(FsrsStateRecord {
            record_version: RECORD_VERSION,
            kernel_id: node.kernel_id,
            legacy_id: node.legacy_id.clone(),
            algo_version: FSRS_STATE_ALGO,
            stability_q: to_q32_32(fitted),
            difficulty_q: to_q32_32(difficulty.clamp(D_MIN, D_MAX)),
            review_count: reps,
            lapse_count: lapses,
            phase: v3_phase(&row),
            reviewed_at_ms,
            v3_retrievability_q: to_q32_32(v3_retrievability),
            v3_decay_q: to_q32_32(w20),
            fitted_at_ms,
        });
    }
    Ok(records)
}

#[cfg(feature = "sqlite-reader")]
fn extract_walk_receipts(
    snapshot: &source::SourceSnapshot,
    kernel_ids: &HashMap<String, u64>,
) -> Vec<NodeRecord> {
    let base_kernel_id = kernel_ids.values().copied().max().unwrap_or(0);
    snapshot
        .walk_receipts
        .iter()
        .enumerate()
        .map(|(offset, row)| NodeRecord {
            record_version: RECORD_VERSION,
            legacy_id: row.receipt_id.clone(),
            kernel_id: base_kernel_id + offset as u64 + 1,
            content: row.canonical_json.clone(),
            node_type: "walk_receipt".to_string(),
            tags: vec!["migrated_from_v4".to_string()],
            created_ms: row.created_ms,
            updated_ms: row.created_ms,
            last_accessed_ms: row.created_ms,
            legacy: Vec::new(),
            source: None,
            source_updated_at_ms: None,
        })
        .collect()
}

#[cfg(feature = "sqlite-reader")]
fn legacy_value(value: &source::PortableValue) -> String {
    match value {
        PortableValue::Null => String::new(),
        PortableValue::Integer(v) => v.to_string(),
        PortableValue::Real(v) => v.to_string(),
        PortableValue::Text(t) | PortableValue::Blob(t) => t.clone(),
    }
}

#[cfg(feature = "sqlite-reader")]
const NODE_MAPPED_COLUMNS: &[&str] = &[
    "id",
    "content",
    "node_type",
    "tags",
    "created_at",
    "updated_at",
    "last_accessed",
    "superseded_by",
];

#[cfg(feature = "sqlite-reader")]
fn capture_legacy(
    table: &str,
    row: &source::Row<'_>,
    mapped: &[&str],
) -> Result<Vec<(String, String)>, MigrationError> {
    let mut out = Vec::new();
    for column in row.columns() {
        if !mapped.contains(&column.as_str()) {
            out.push((format!("{table}.{column}"), legacy_value(row.get(column)?)));
        }
    }
    Ok(out)
}

#[cfg(feature = "sqlite-reader")]
type NodeSet = (
    Vec<NodeRecord>,
    HashMap<String, u64>,
    Vec<SupersessionRecord>,
);

#[cfg(feature = "sqlite-reader")]
fn node_provenance(
    row: &source::Row<'_>,
) -> Result<(Option<SourceKey>, Option<i64>), MigrationError> {
    let system = column_text(row, "source_system")?;
    let project = column_text(row, "source_project")?.unwrap_or("");
    let id = column_text(row, "source_id")?;
    let label = column_text(row, "source")?;
    let source = if let (Some(system), Some(id)) = (system, id) {
        Some(SourceKey {
            system: system.to_string(),
            project: project.to_string(),
            id: id.to_string(),
        })
    } else {
        label.map(|label| SourceKey {
            system: label.to_string(),
            project: String::new(),
            id: String::new(),
        })
    };
    let source_updated_at_ms = if has_col(row, "source_updated_at") {
        opt_col_ms(row, "source_updated_at")?
    } else if source.is_some() {
        Some(source::timestamp_ms(row.text("updated_at")?)?)
    } else {
        None
    };
    Ok((source, source_updated_at_ms))
}

#[cfg(feature = "sqlite-reader")]
fn extract_nodes(archive: &PortableArchive) -> Result<NodeSet, MigrationError> {
    let Some(table) = source::table(archive, "knowledge_nodes") else {
        return Ok((Vec::new(), HashMap::new(), Vec::new()));
    };
    let has_superseded_by = table.columns.iter().any(|c| c == "superseded_by");

    let mut records = Vec::with_capacity(table.rows.len());
    let mut kernel_ids = HashMap::with_capacity(table.rows.len());
    for index in 0..table.rows.len() {
        let row = source::Row::new(table, index);
        let legacy_id = row.text("id")?.to_string();
        let kernel_id = (index as u64) + 1;
        kernel_ids.insert(legacy_id.clone(), kernel_id);
        let legacy = capture_legacy("knowledge_nodes", &row, NODE_MAPPED_COLUMNS)?;
        let (source, source_updated_at_ms) = node_provenance(&row)?;
        records.push(NodeRecord {
            record_version: RECORD_VERSION,
            kernel_id,
            content: row.text("content")?.to_string(),
            node_type: row.text("node_type")?.to_string(),
            tags: source::parse_tags(row.opt_text("tags")?),
            created_ms: source::timestamp_ms(row.text("created_at")?)?,
            updated_ms: source::timestamp_ms(row.text("updated_at")?)?,
            last_accessed_ms: source::timestamp_ms(row.text("last_accessed")?)?,
            legacy,
            legacy_id,
            source,
            source_updated_at_ms,
        });
    }

    let mut supersessions = Vec::new();
    if has_superseded_by {
        for index in 0..table.rows.len() {
            let row = source::Row::new(table, index);
            if let Some(target) = row.opt_text("superseded_by")? {
                let superseded_legacy_id = row.text("id")?.to_string();
                let superseded_by_legacy_id = target.to_string();
                supersessions.push(SupersessionRecord {
                    record_version: RECORD_VERSION,
                    superseded_kernel_id: kernel_ids
                        .get(&superseded_legacy_id)
                        .copied()
                        .unwrap_or(0),
                    superseded_by_kernel_id: kernel_ids
                        .get(&superseded_by_legacy_id)
                        .copied()
                        .unwrap_or(0),
                    superseded_legacy_id,
                    superseded_by_legacy_id,
                });
            }
        }
    }
    Ok((records, kernel_ids, supersessions))
}

#[cfg(feature = "sqlite-reader")]
const EDGE_MAPPED_COLUMNS: &[&str] = &[
    "source_id",
    "target_id",
    "strength",
    "link_type",
    "created_at",
    "last_activated",
    "activation_count",
];

#[cfg(feature = "sqlite-reader")]
fn extract_edges(
    archive: &PortableArchive,
    kernel_ids: &HashMap<String, u64>,
) -> Result<(Vec<EdgeRecord>, u64), MigrationError> {
    let Some(table) = source::table(archive, "memory_connections") else {
        return Ok((Vec::new(), 0));
    };
    let mut records = Vec::with_capacity(table.rows.len());
    let mut skipped = 0u64;
    for index in 0..table.rows.len() {
        let row = source::Row::new(table, index);
        let source_legacy_id = row.text("source_id")?.to_string();
        let target_legacy_id = row.text("target_id")?.to_string();
        let (Some(&source_kernel_id), Some(&target_kernel_id)) = (
            kernel_ids.get(&source_legacy_id),
            kernel_ids.get(&target_legacy_id),
        ) else {
            skipped += 1;
            continue;
        };
        let legacy_link_type = row.text("link_type")?.to_string();
        let (link_type, legacy_inferred) =
            if STRATA_EDGE_VOCABULARY.contains(&legacy_link_type.as_str()) {
                (legacy_link_type.clone(), false)
            } else {
                (LEGACY_INFERRED_KIND.to_string(), true)
            };
        records.push(EdgeRecord {
            record_version: RECORD_VERSION,
            source_kernel_id,
            target_kernel_id,
            strength_q32: strata::kernel::canonical::to_q32_32(row.real("strength")?),
            link_type,
            legacy_inferred,
            legacy_link_type,
            created_ms: source::timestamp_ms(row.text("created_at")?)?,
            last_activated_ms: source::timestamp_ms(row.text("last_activated")?)?,
            activation_count: i32::try_from(
                row.integer_or("activation_count", 0)?
                    .clamp(i64::from(i32::MIN), i64::from(i32::MAX)),
            )
            .unwrap_or(0),
            legacy: capture_legacy("memory_connections", &row, EDGE_MAPPED_COLUMNS)?,
            source_legacy_id,
            target_legacy_id,
        });
    }
    Ok((records, skipped))
}

#[cfg(feature = "sqlite-reader")]
fn extract_tombstones(archive: &PortableArchive) -> Result<Vec<TombstoneRecord>, MigrationError> {
    let mut records = Vec::new();
    if let Some(table) = source::table(archive, "sync_tombstones") {
        for index in 0..table.rows.len() {
            let row = source::Row::new(table, index);
            records.push(TombstoneRecord {
                record_version: RECORD_VERSION,
                origin_table: "sync_tombstones".to_string(),
                source_table: row.opt_text("table_name")?.map(str::to_string),
                row_id: row.text("row_id")?.to_string(),
                deleted_ms: source::timestamp_ms(row.text("deleted_at")?)?,
                reason: row.opt_text("reason")?.map(str::to_string),
                node_type: None,
                tags: Vec::new(),
            });
        }
    }
    if let Some(table) = source::table(archive, "deletion_tombstones") {
        for index in 0..table.rows.len() {
            let row = source::Row::new(table, index);
            records.push(TombstoneRecord {
                record_version: RECORD_VERSION,
                origin_table: "deletion_tombstones".to_string(),
                source_table: None,
                row_id: row.text("memory_id")?.to_string(),
                deleted_ms: source::timestamp_ms(row.text("deleted_at")?)?,
                reason: row.opt_text("reason")?.map(str::to_string),
                node_type: row.opt_text("node_type")?.map(str::to_string),
                tags: source::parse_tags(row.opt_text("tags")?),
            });
        }
    }
    Ok(records)
}

#[cfg(feature = "sqlite-reader")]
fn extract_carryover(archive: &PortableArchive) -> Result<Carryover, MigrationError> {
    Ok(Carryover {
        intentions: extract_intention_rows(archive)?,
        anchors: extract_anchor_rows(archive)?,
    })
}

#[cfg(feature = "sqlite-reader")]
fn extract_anchor_rows(archive: &PortableArchive) -> Result<Vec<AnchorRow>, MigrationError> {
    let Some(table) = source::table(archive, CODE_ANCHORS_TABLE) else {
        return Ok(Vec::new());
    };
    let mut anchors = Vec::with_capacity(table.rows.len());
    for index in 0..table.rows.len() {
        let row = source::Row::new(table, index);
        let opt_line = |name: &str| -> Result<Option<u32>, MigrationError> {
            if !has_col(&row, name) {
                return Ok(None);
            }
            match row.integer_or(name, -1)? {
                -1 => Ok(None),
                value => u32::try_from(value).map(Some).map_err(|_| {
                    MigrationError::Corrupt(format!(
                        "code_memory_anchors row {index} column {name}: {value} is out of range"
                    ))
                }),
            }
        };
        anchors.push(AnchorRow {
            id: row.text("id")?.to_string(),
            node_id: row.text("node_id")?.to_string(),
            file_path: row.text("file_path")?.to_string(),
            symbol: opt_col_string(&row, "symbol")?,
            symbol_kind: opt_col_string(&row, "symbol_kind")?,
            start_line: opt_line("start_line")?,
            end_line: opt_line("end_line")?,
            span_lines: opt_line("span_lines")?,
            content_hash: opt_col_string(&row, "content_hash")?,
            captured_at_ms: source::timestamp_ms(row.text("captured_at")?)?,
            last_verified_at_ms: opt_col_ms(&row, "last_verified_at")?,
            last_status: opt_col_string(&row, "last_status")?,
        });
    }
    Ok(anchors)
}

#[cfg(feature = "sqlite-reader")]
fn extract_intention_rows(archive: &PortableArchive) -> Result<Vec<IntentionRow>, MigrationError> {
    let Some(table) = source::table(archive, INTENTIONS_TABLE) else {
        return Ok(Vec::new());
    };
    let mut intentions = Vec::with_capacity(table.rows.len());
    for index in 0..table.rows.len() {
        let row = source::Row::new(table, index);
        let int32 = |name: &str, default: i64| -> Result<i32, MigrationError> {
            let value = if has_col(&row, name) {
                row.integer_or(name, default)?
            } else {
                default
            };
            i32::try_from(value).map_err(|_| {
                MigrationError::Corrupt(format!(
                    "intentions row {index} column {name}: {value} is out of range"
                ))
            })
        };
        intentions.push(IntentionRow {
            id: row.text("id")?.to_string(),
            content: row.text("content")?.to_string(),
            trigger_type: row.text("trigger_type")?.to_string(),
            trigger_data: row.text("trigger_data")?.to_string(),
            priority: int32("priority", 2)?,
            status: opt_col_string(&row, "status")?.unwrap_or_else(|| "active".to_string()),
            created_at_ms: source::timestamp_ms(row.text("created_at")?)?,
            deadline_ms: opt_col_ms(&row, "deadline")?,
            fulfilled_at_ms: opt_col_ms(&row, "fulfilled_at")?,
            reminder_count: int32("reminder_count", 0)?,
            last_reminded_at_ms: opt_col_ms(&row, "last_reminded_at")?,
            notes: opt_col_string(&row, "notes")?,
            tags: source::parse_tags(opt_col_str(&row, "tags")?),
            related_memories: source::parse_tags(opt_col_str(&row, "related_memories")?),
            snoozed_until_ms: opt_col_ms(&row, "snoozed_until")?,
            source_type: opt_col_string(&row, "source_type")?.unwrap_or_else(|| "api".to_string()),
            source_data: opt_col_string(&row, "source_data")?,
            scope: opt_col_string(&row, "scope")?,
        });
    }
    Ok(intentions)
}
