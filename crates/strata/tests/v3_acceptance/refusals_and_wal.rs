use super::*;

// ---------------------------------------------------------------------------
// Refusals and the receipt
// ---------------------------------------------------------------------------

/// Spec: `migrate_refuses_broken_envelope_chain` — a tampered payload
/// digest aborts the migration with a chain report and writes nothing to a
/// fresh destination.
#[test]
fn migrate_refuses_broken_envelope_chain() {
    let (dir, db) = copy_fixture("broken");
    // Tamper the COPY (never the committed fixture): flip entry 0's payload
    // digest so recomputation no longer matches.
    {
        let conn = rusqlite::Connection::open(&db).expect("open copy");
        conn.execute(
            "UPDATE receipt_envelopes SET payload_digest = replace(payload_digest, 'a', 'b')
             WHERE sequence = 0",
            [],
        )
        .expect("tamper");
    }
    let dest = dir.path().join("strata");

    let err = migrate_with_options(&db, &dest, MigrateOptions::default())
        .expect_err("broken chain must abort");
    match err {
        MigrationError::BrokenEnvelopeChain(detail) => {
            assert!(detail.contains("payload_digest mismatch"), "{detail}");
        }
        other => panic!("wrong error: {other:?}"),
    }
    assert!(!dest.exists(), "nothing may be written on a chain break");
}

/// Spec: `migrate_refuses_nonempty_wal_without_flag` — a non-empty WAL
/// refuses without `--accept-wal-snapshot`; with it, the migration
/// succeeds and the original db + wal stay byte-identical.
#[test]
fn migrate_refuses_nonempty_wal_without_flag() {
    let (dir, db) = copy_fixture("wal");
    let wal = db.with_file_name("wal.sqlite-wal");
    fs::write(&wal, b"synthetic wal frames").expect("plant non-empty wal");

    let dest = dir.path().join("strata");
    let err = migrate_with_options(&db, &dest, MigrateOptions::default())
        .expect_err("non-empty wal must refuse");
    assert!(matches!(err, MigrationError::WalPresent { .. }), "{err:?}");

    let db_before = hash_file(&db);
    let wal_before = hash_file(&wal);
    let report = migrate_with_options(
        &db,
        &dest,
        MigrateOptions {
            accept_wal_snapshot: true,
            seed: Some(seed()),
            ..Default::default()
        },
    )
    .expect("snapshot run succeeds");
    assert!(report.verify_passed);
    assert_eq!(hash_file(&db), db_before, "db changed");
    assert_eq!(hash_file(&wal), wal_before, "wal changed");
}

/// Spec: `migration_receipt_verifies_on_replay` — the kind-46 receipt
/// decodes, its signature binds its body, and the counts it records match
/// the replayed log.
#[test]
fn migration_receipt_verifies_on_replay() {
    let (dir, db) = copy_fixture("receipt");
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

    let digest = report
        .receipt_digest
        .as_ref()
        .expect("receipt digest present");
    assert_eq!(digest.len(), 64, "receipt digest is 32-byte hex");
    assert!(report.receipt_verified);
    assert!(report.verify_passed, "kernel replay + tail verification");

    let snapshot = read_snapshot(&strata::StrataLog::open(&dest).unwrap()).unwrap();
    let receipt = snapshot.receipt.as_ref().expect("kind-46 receipt frame");
    assert!(receipt.verify_checksum(), "checksum binds the body");
    assert!(
        receipt.verify_signature(),
        "ed25519 signature proves authorship"
    );
    assert_eq!(
        receipt.body.signing_key_id,
        strata::migrate::RECEIPT_SIGNING_KEY_ID
    );
    assert_eq!(receipt.body.source_blake3_before, report.source_blake3);
    assert_eq!(receipt.body.source_blake3_after, report.source_blake3);
    assert_eq!(receipt.body.dropped_vectors, 2);

    // Receipt counts match the replayed frames.
    let count_of = |name: &str| {
        receipt
            .body
            .counts
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, c)| *c)
            .unwrap_or(0)
    };
    assert_eq!(count_of("knowledge_nodes"), 4);
    assert_eq!(count_of("memory_connections"), 3);
    assert_eq!(count_of("fsrs_cards"), 1);
    assert_eq!(count_of("walk_receipts"), 1);
    assert_eq!(snapshot.nodes.len(), 5);
    assert_eq!(snapshot.edges.len(), 3);
    // The receipt is the last frame in the log.
    let frames = strata::StrataLog::open(&dest)
        .unwrap()
        .read_frames(1)
        .unwrap();
    let last = frames.last().expect("frames");
    assert_eq!(last.kind, KIND_MIGRATION_RECEIPT);
}

pub(super) const FIXTURE_MEMORY: &str = "11111111-1111-4111-8111-111111111111";

pub(super) const FIXTURE_LAST_REVIEW: &str = "2026-03-01T09:00:00+00:00";

#[test]
fn v3_last_review_becomes_reviewed_at_ms_not_import_time() {
    let (dir, db) = copy_fixture("reviewed-at");
    let dest = dir.path().join("strata");
    let report = migrate(&db, &dest).expect("migrate fixture");
    assert!(report.verify_passed, "{report:?}");

    let reviewed_at = DateTime::parse_from_rfc3339(FIXTURE_LAST_REVIEW)
        .unwrap()
        .timestamp_millis();
    let log = strata::StrataLog::open(&dest).unwrap();
    let snapshot = read_snapshot(&log).unwrap();
    let node = snapshot
        .nodes
        .iter()
        .find(|node| node.legacy_id == FIXTURE_MEMORY)
        .expect("fixture memory");
    let times: Vec<Option<i64>> = snapshot
        .reviews
        .iter()
        .zip(snapshot.review_times.iter())
        .filter(|(event, _)| event.card_id == node.kernel_id)
        .map(|(_, at)| *at)
        .collect();
    assert!(times.len() > 1, "synthetic series: {times:?}");
    assert!(
        times[..times.len() - 1].iter().all(|at| at.is_none()),
        "only the latest review carries the v3 clock: {times:?}"
    );
    assert_eq!(times.last().copied().flatten(), Some(reviewed_at));

    let kernel = Kernel::<ReviewEvent>::for_version(ALGO_V1).unwrap();
    let mut state = strata::kernel::state::State::default();
    kernel.apply_all(&mut state, snapshot.reviews.iter());
    let card = state.cards.get(&node.kernel_id).expect("card");
    let head = log.head().last_acked_seq;
    let as_of = DateTime::parse_from_rfc3339("2026-09-29T00:00:00+00:00")
        .unwrap()
        .timestamp_millis();
    let from_review =
        FsrsFold::retrievability_at_review(card, Some(reviewed_at), as_of, head, ALGO_V1).unwrap();
    let from_import = FsrsFold::retrievability_at_review(card, None, as_of, head, ALGO_V1).unwrap();
    assert!(head - card.last_seq < 20);
    assert!(FsrsFold::elapsed_review_days(reviewed_at, as_of) > 180);
    assert!(
        from_review < from_import,
        "retrievability must use the v3 review clock, not the import seq: {from_review} vs {from_import}"
    );
}

#[test]
fn missing_last_review_leaves_reviewed_at_unset() {
    let (dir, db) = copy_fixture("no-last-review");
    let conn = rusqlite::Connection::open(&db).unwrap();
    conn.execute("UPDATE fsrs_cards SET last_review = NULL", [])
        .unwrap();
    drop(conn);

    let dest = dir.path().join("strata");
    migrate(&db, &dest).expect("migrate");
    let snapshot = read_snapshot(&strata::StrataLog::open(&dest).unwrap()).unwrap();
    assert!(
        snapshot.review_times.iter().all(|at| at.is_none()),
        "absent last_review stays unset: {:?}",
        snapshot.review_times
    );
}

// ---------------------------------------------------------------------------
// Audit (b): --accept-wal-snapshot must see WAL-resident commits
// ---------------------------------------------------------------------------

/// A row living only in the -wal (uncheckpointed) must land in the log via
/// the snapshot copy. The copy is checkpointed; the original is untouched.
#[test]
fn migrate_wal_snapshot_includes_wal_only_rows() {
    let (dir, db) = copy_fixture("walrow");
    let dest = dir.path().join("strata");

    // Hold a connection open so the commit stays in the -wal.
    let conn = rusqlite::Connection::open(&db).unwrap();
    conn.pragma_update(None, "journal_mode", "WAL").unwrap();
    conn.execute(
        "INSERT INTO knowledge_nodes (id, content, node_type, created_at, updated_at, last_accessed, tags)
         VALUES ('55555555-5555-4555-8555-555555555555', 'WAL_ONLY_ROW_NOT_IN_MAIN', 'fact',
                 '2026-03-03T00:00:00+00:00', '2026-03-03T00:00:00+00:00',
                 '2026-03-03T00:00:00+00:00', '[]')",
        [],
    )
    .unwrap();
    conn.execute_batch("COMMIT;").ok();
    // wal_checkpoint is deliberately NOT run: the row lives only in the wal.

    let report = migrate_with_options(
        &db,
        &dest,
        MigrateOptions {
            accept_wal_snapshot: true,
            seed: Some(seed()),
            ..Default::default()
        },
    )
    .expect("wal snapshot migration succeeds");

    // The WAL-only row is in the log: 2 fixture nodes + 1 wal row + 1 walk
    // receipt reference.
    let snapshot = read_snapshot(&strata::StrataLog::open(&dest).unwrap()).unwrap();
    let contents: Vec<&str> = snapshot.nodes.iter().map(|n| n.content.as_str()).collect();
    assert!(
        contents.contains(&"WAL_ONLY_ROW_NOT_IN_MAIN"),
        "the WAL-only row must migrate: {contents:?}"
    );
    assert_eq!(
        report.nodes, 6,
        "4 fixture nodes + 1 wal row + 1 walk receipt"
    );
    drop(conn);
}

// ---------------------------------------------------------------------------
// The source-change guard covers the original files, not the snapshot copy
// ---------------------------------------------------------------------------

/// A commit that lands in the original `-wal` while the import runs must be
/// detected: the run fails and publishes nothing, instead of sealing a log
/// that lacks the new row.
#[test]
fn wal_snapshot_detects_a_write_to_the_original_during_import() {
    let (dir, db) = copy_fixture("walguard");
    let dest = dir.path().join("strata");

    // Hold a connection open so the commits stay in the -wal.
    let conn = rusqlite::Connection::open(&db).unwrap();
    conn.pragma_update(None, "journal_mode", "WAL").unwrap();
    conn.execute(
        "INSERT INTO knowledge_nodes (id, content, node_type, created_at, updated_at, last_accessed, tags)
         VALUES ('55555555-5555-4555-8555-555555555555', 'BEFORE_SNAPSHOT', 'fact',
                 '2026-03-03T00:00:00+00:00', '2026-03-03T00:00:00+00:00',
                 '2026-03-03T00:00:00+00:00', '[]')",
        [],
    )
    .unwrap();

    let writer_db = db.clone();
    let err = migrate_with_options(
        &db,
        &dest,
        MigrateOptions {
            accept_wal_snapshot: true,
            seed: Some(seed()),
            before_import: Some(Box::new(move |_staging| {
                let late = rusqlite::Connection::open(&writer_db).map_err(|e| e.to_string())?;
                late.execute(
                    "INSERT INTO knowledge_nodes (id, content, node_type, created_at, updated_at, last_accessed, tags)
                     VALUES ('66666666-6666-4666-8666-666666666666', 'DURING_IMPORT', 'fact',
                             '2026-03-04T00:00:00+00:00', '2026-03-04T00:00:00+00:00',
                             '2026-03-04T00:00:00+00:00', '[]')",
                    [],
                )
                .map_err(|e| e.to_string())?;
                Ok(())
            })),
            ..Default::default()
        },
    )
    .expect_err("a write to the source during the import must be detected");
    assert!(
        matches!(err, MigrationError::SourceTampered { .. }),
        "{err:?}"
    );
    assert!(
        !dest.exists() || !dest.join("strata.key").exists(),
        "nothing may be published"
    );
    drop(conn);
}
