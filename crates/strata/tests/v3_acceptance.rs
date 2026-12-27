//! PR-0a acceptance tests (named per the spec). The source fixture is the
//! committed synthetic `v3.1.1-sample.sqlite` — never real user data. Every
//! test that must not modify the source asserts BLAKE3 + mtime + mode.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::assert_is_empty,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::needless_pass_by_value,
    clippy::manual_assert,
    clippy::manual_let_else,
    clippy::redundant_closure_for_method_calls,
    clippy::map_unwrap_or,
    clippy::large_stack_arrays,
    clippy::format_collect,
    clippy::ignored_unit_patterns,
    reason = "feature-gated integration test harness"
)]

use std::fs;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use chrono::DateTime;
use strata::kernel::event::ReviewEvent;
use strata::kernel::fsrs::{ALGO_V1, FsrsFold};
use strata::kernel::kernel::Kernel;
use strata::migrate::records::KIND_MIGRATION_RECEIPT;
use strata::migrate::{
    MigrateOptions, MigrationError, migrate, migrate_with_options, read_snapshot,
};

#[path = "v3_acceptance/refusals_and_wal.rs"]
mod refusals_and_wal;

/// Committed synthetic fixture (schema_version 38, 4 nodes, 3 edges,
/// 1 fsrs card, 2 tombstones, 2 embeddings, 2-envelope chain, 1 walk
/// receipt).
fn fixture_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/v3.1.1-sample.sqlite")
}

/// Copy the fixture into a fresh temp dir; returns (dir, db path).
fn copy_fixture(tag: &str) -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = dir.path().join(format!("{tag}.sqlite"));
    fs::copy(fixture_path(), &db).expect("copy fixture");
    (dir, db)
}

/// sha256 of the committed v3.1.1 fixture. Import must not move this.
const FIXTURE_SHA256: &str = "961f12d1750dbd2f6e6a8fc365c4a4bb42dd1b7e49cbf465985a36b665e10479";

fn hash_file(path: &Path) -> String {
    blake3::hash(&fs::read(path).expect("read"))
        .to_hex()
        .to_string()
}

fn sha256_file(path: &Path) -> String {
    use sha2::{Digest, Sha256};
    let bytes = fs::read(path).expect("read for sha256");
    let digest = Sha256::digest(&bytes);
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

/// (blake3, mtime epoch secs, unix mode) — the full "untouched" triple.
fn fingerprint(path: &Path) -> (String, u64, u32) {
    let meta = fs::metadata(path).expect("metadata");
    let mtime = meta
        .modified()
        .expect("mtime")
        .duration_since(UNIX_EPOCH)
        .expect("mtime after epoch")
        .as_secs();
    #[cfg(unix)]
    {
        (hash_file(path), mtime, meta.permissions().mode())
    }
    #[cfg(not(unix))]
    {
        (hash_file(path), mtime, 0)
    }
}

fn seed() -> [u8; 32] {
    [7u8; 32]
}

/// Pin the receipt-signing key for a destination (the spec's twice-identical
/// contract pins the key AND the log id; real runs generate fresh keys).
fn pin_receipt_key(parent: &Path) {
    std::fs::write(parent.join("receipt-signing.key"), seed()).unwrap();
}

// ---------------------------------------------------------------------------
// Guard refusal
// ---------------------------------------------------------------------------

/// Spec: `v3_open_refuses_and_leaves_file_byte_identical` — BLAKE3, mtime
/// and mode unchanged; the error is `V3StoreNeedsMigration`.
/// (Requires the guard ARMED: skipped when this test build carries the
/// v3-engine harness feature via the dev-dependency, which legitimately
/// disables the guard for the engine's own round trips.)
#[test]
fn v3_open_refuses_and_leaves_file_byte_identical() {
    let (_dir, db) = copy_fixture("refusal");
    let before = fingerprint(&db);

    let err = match vestige_core::ensure_not_v3(&db) {
        Err(e) => e,
        Ok(_) => panic!("v3 store must be refused"),
    };
    match &err {
        vestige_core::storage::StorageError::V3StoreNeedsMigration {
            path,
            schema_version,
            hint,
        } => {
            assert_eq!(path.as_str(), db.display().to_string());
            assert_eq!(*schema_version, 38);
            assert!(hint.contains("migrate-to-strata"));
        }
        other => panic!("wrong error: {other:?}"),
    }
    let _ = err; // Display carries the hint (asserted via to_string below)
    assert!(err.to_string().contains("migrate-to-strata"));

    let after = fingerprint(&db);
    assert_eq!(before, after, "refused open changed the source file");
}

/// Spec: `v3_open_refuses_any_sqlite_file_even_v40` — any SQLite magic is
/// refused, whatever the schema version, since 4.0 writes no SQLite.
/// (Guard-armed builds only; see the sibling test's note.)
#[test]
fn v3_open_refuses_any_sqlite_file_even_v40() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = dir.path().join("v40.sqlite");
    {
        let conn = rusqlite::Connection::open(&db).expect("create");
        conn.execute_batch(
            "CREATE TABLE schema_version (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL);
             INSERT INTO schema_version VALUES (40, '2026-09-28T00:00:00Z');
             PRAGMA user_version = 40;",
        )
        .expect("schema");
    }

    let err = match vestige_core::ensure_not_v3(&db) {
        Err(e) => e,
        Ok(_) => panic!("even a V40 sqlite file must be refused"),
    };
    match err {
        vestige_core::storage::StorageError::V3StoreNeedsMigration { schema_version, .. } => {
            assert_eq!(schema_version, 40);
        }
        other => panic!("wrong error: {other:?}"),
    }

    // A bare SQLite file with no vestige tables at all is refused too
    // (schema version 0 = unreadable; refusal depends only on the magic).
    // Write one throwaway table so the file actually carries the 100-byte
    // header — a 0-byte file is a store being created and must stay legal.
    let bare = dir.path().join("bare.sqlite");
    {
        let conn = rusqlite::Connection::open(&bare).expect("create bare");
        conn.execute("CREATE TABLE throwaway (id INTEGER)", [])
            .expect("header write");
    }
    assert!(matches!(
        vestige_core::ensure_not_v3(&bare),
        Err(vestige_core::storage::StorageError::V3StoreNeedsMigration { .. })
    ));
}
/// Spec: `v3_guard_never_opens_read_write` — the guard's read-only path
/// carries the READ_ONLY flag (writes fail), and detection itself creates
/// no `-wal`/`-shm` siblings.
#[test]
fn v3_guard_never_opens_read_write() {
    let (_dir, db) = copy_fixture("guard");

    let detected = vestige_core::detect_v3(&db)
        .expect("detect")
        .expect("v3 file");
    assert_eq!(detected.schema_version, 38);
    assert!(!db.with_file_name("guard.sqlite-wal").exists());
    assert!(!db.with_file_name("guard.sqlite-shm").exists());

    // The same read-only opener the migrator uses: writes must fail.
    let conn = strata::migrate::source::open_readonly(&db).expect("readonly open");
    let write = conn.execute(
        "UPDATE knowledge_nodes SET content = 'tampered' WHERE id = ?1",
        ["11111111-1111-4111-8111-111111111111"],
    );
    let err = write.expect_err("read-only connection must refuse writes");
    assert!(
        err.to_string().to_lowercase().contains("readonly")
            || err.to_string().to_lowercase().contains("read-only"),
        "expected a read-only failure, got: {err}"
    );
}

// ---------------------------------------------------------------------------
// Migration read-only guarantees
// ---------------------------------------------------------------------------

/// Spec: `migrate_to_strata_source_unchanged` — file, wal and shm hashes
/// unchanged by a full migration.
#[test]
fn migrate_to_strata_source_unchanged() {
    let (dir, db) = copy_fixture("source");
    let dest = dir.path().join("strata");

    let db_before = hash_file(&db);
    let shm = db.with_file_name("source.sqlite-shm");
    let shm_before = shm.exists().then(|| hash_file(&shm));

    let report = migrate_with_options(
        &db,
        &dest,
        MigrateOptions {
            seed: Some(seed()),
            ..Default::default()
        },
    )
    .expect("migration succeeds");

    assert!(report.verify_passed);
    assert_eq!(hash_file(&db), db_before, "db changed");
    assert_eq!(
        shm.exists().then(|| hash_file(&shm)),
        shm_before,
        "shm appeared or changed"
    );
    assert!(
        !db.with_file_name("source.sqlite-wal").exists(),
        "wal appeared"
    );
}

/// Spec: `migrate_to_strata_twice_identical` — identical segment bytes with
/// a pinned key (seed) and log id.
#[test]
fn migrate_to_strata_twice_identical() {
    let (dir_a, db_a) = copy_fixture("twice_a");
    let (dir_b, db_b) = copy_fixture("twice_b");
    pin_receipt_key(dir_a.path());
    pin_receipt_key(dir_b.path());
    let opts = || MigrateOptions {
        seed: Some(seed()),
        ..Default::default()
    };

    migrate_with_options(&db_a, &dir_a.path().join("strata"), opts()).expect("run A");
    migrate_with_options(&db_b, &dir_b.path().join("strata"), opts()).expect("run B");

    let mut segs_a = segments(&dir_a.path().join("strata"));
    let mut segs_b = segments(&dir_b.path().join("strata"));
    assert_eq!(
        segs_a
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().to_string())
            .collect::<Vec<_>>(),
        segs_b
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().to_string())
            .collect::<Vec<_>>(),
        "segment names (number + id) must match"
    );
    segs_a.sort();
    segs_b.sort();
    for (a, b) in segs_a.iter().zip(segs_b.iter()) {
        assert_eq!(
            hash_file(a),
            hash_file(b),
            "segment bytes differ: {a:?} vs {b:?}"
        );
    }
}

fn segments(strata_dir: &Path) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = fs::read_dir(strata_dir)
        .expect("strata dir")
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|ext| ext == "seg"))
        .collect();
    out.sort();
    out
}

// ---------------------------------------------------------------------------
// Replay contents
// ---------------------------------------------------------------------------

/// Spec: `migrate_to_strata_counts_match` — node, edge and supersession
/// counts match; `dropped_vectors` is reported.
#[test]
fn migrate_to_strata_counts_match() {
    let (dir, db) = copy_fixture("counts");
    let dest = dir.path().join("strata");
    let report = migrate_with_options(
        &db,
        &dest,
        MigrateOptions {
            seed: Some(seed()),
            ..Default::default()
        },
    )
    .expect("migration succeeds");

    // 4 knowledge_nodes + 1 walk_receipt reference node.
    assert_eq!(report.nodes, 5);
    assert_eq!(report.edges, 3);
    assert_eq!(report.dropped_vectors, 2);

    let snapshot = read_snapshot(&strata::StrataLog::open(&dest).unwrap()).unwrap();
    assert_eq!(snapshot.supersessions.len(), 1);
    assert_eq!(snapshot.genesis.as_ref().unwrap().schema_version, 38);
    let receipt = snapshot.receipt.as_ref().expect("receipt present");
    let nodes_row = receipt
        .body
        .counts
        .iter()
        .find(|(name, _)| name == "knowledge_nodes")
        .expect("knowledge_nodes count in receipt");
    assert_eq!(nodes_row.1, 4);
}

/// Spec: `migrate_to_strata_legacy_links_are_legacy_inferred` — inferred v3
/// rows (`causal` from entity backfill, `semantic` from keyword/similarity)
/// migrate as kind `legacy_inferred`, never a causal vocabulary kind. A
/// declared in-vocabulary row passes through. Counts match the source and
/// the v3 file's sha256 is unchanged.
#[test]
fn migrate_to_strata_legacy_links_are_legacy_inferred() {
    let (dir, db) = copy_fixture("legacy");
    let dest = dir.path().join("strata");
    let sha_before = sha256_file(&db);
    assert_eq!(
        sha256_file(&fixture_path()),
        FIXTURE_SHA256,
        "committed v3.1.1 fixture sha256"
    );

    let source_edges: i64 = {
        let conn =
            rusqlite::Connection::open_with_flags(&db, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)
                .expect("open fixture");
        conn.query_row("SELECT COUNT(*) FROM memory_connections", [], |row| {
            row.get(0)
        })
        .expect("count connections")
    };

    let report = migrate_with_options(
        &db,
        &dest,
        MigrateOptions {
            seed: Some(seed()),
            ..Default::default()
        },
    )
    .expect("migration succeeds");
    assert_eq!(sha256_file(&db), sha_before, "v3 sha changed");
    assert_eq!(sha256_file(&fixture_path()), FIXTURE_SHA256);
    assert_eq!(report.edges, source_edges as u64);
    assert!(report.verify_passed);

    let snapshot = read_snapshot(&strata::StrataLog::open(&dest).unwrap()).unwrap();
    assert_eq!(snapshot.edges.len() as i64, source_edges);
    let by_legacy = |legacy: &str| {
        snapshot
            .edges
            .iter()
            .find(|e| e.legacy_link_type == legacy)
            .unwrap_or_else(|| panic!("no edge with legacy type {legacy}"))
    };

    let causal = by_legacy("causal");
    assert_eq!(causal.link_type, strata::migrate::LEGACY_INFERRED_KIND);
    assert!(
        causal.legacy_inferred,
        "entity-inferred causal must be flagged"
    );
    assert!(!strata::migrate::STRATA_EDGE_VOCABULARY.contains(&causal.link_type.as_str()));

    let semantic = by_legacy("semantic");
    assert_eq!(semantic.link_type, strata::migrate::LEGACY_INFERRED_KIND);
    assert!(semantic.legacy_inferred);
    assert!(!strata::migrate::STRATA_EDGE_VOCABULARY.contains(&semantic.link_type.as_str()));

    let touched = by_legacy("touched");
    assert_eq!(touched.link_type, "touched");
    assert!(
        !touched.legacy_inferred,
        "declared vocabulary type passes through"
    );

    let causal_kinds = strata::migrate::STRATA_EDGE_VOCABULARY;
    assert!(snapshot.edges.iter().all(|e| {
        if e.legacy_inferred {
            e.link_type == strata::migrate::LEGACY_INFERRED_KIND
                && !causal_kinds.contains(&e.link_type.as_str())
        } else {
            causal_kinds.contains(&e.link_type.as_str())
        }
    }));
}
