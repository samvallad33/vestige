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

#[cfg(feature = "sqlite-reader")]
mod extract;
#[cfg(feature = "sqlite-reader")]
mod fsrs_fit;
pub mod records;
#[cfg(feature = "sqlite-reader")]
mod replay;
pub mod snapshot;
#[cfg(feature = "sqlite-reader")]
pub mod source;
#[cfg(feature = "sqlite-reader")]
mod stage;
mod types;

#[cfg(feature = "sqlite-reader")]
use std::path::Path;
#[cfg(feature = "sqlite-reader")]
use std::time::Instant;

pub use records::{
    EdgeRecord, FsrsStateRecord, GenesisRecord, KIND_FSRS_STATE, KIND_MIGRATION_RECEIPT,
    MigrationReceipt, NodeRecord, ParamsRecord, RECEIPT_SIGNING_KEY_ID, RECORD_VERSION,
    ReceiptBody, SourceKey, SupersessionRecord, TombstoneRecord,
};
pub use snapshot::{Snapshot, read_snapshot};
pub use types::{
    AnchorRow, BeforePublish, CODE_ANCHORS_TABLE, CarryOverHook, Carryover, FSRS_STATE_ALGO,
    INTENTIONS_TABLE, IntentionRow, LEGACY_INFERRED_KIND, MigrateOptions, MigrationError,
    MigrationReport, PARAMS_ID, PARAMS_ID_V1, STAGING_SUFFIX, STRATA_EDGE_VOCABULARY,
    params_carry_fsrs_states,
};

#[cfg(feature = "sqlite-reader")]
use stage::{Hooks, stage_import, unwritten_report};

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

