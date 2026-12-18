//! Exhaustive failpoints & durability-barrier suite (`required-features = ["failpoints"]`).
//!
//! Because simulated disk-full and sync-failure atomics are process-wide, all
//! scenarios execute sequentially inside a single top-level `#[test]`.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::assert_is_empty,
    reason = "feature-gated integration test harness"
)]

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;

use strata::failpoints::{self, SyncBarrier, WriteSite};
use strata::store::{IngestInput, StoreError, StrataStore};
use strata::{StrataError, StrataLog};

fn input(content: &str) -> IngestInput {
    IngestInput {
        content: content.to_string(),
        source: None,
        source_updated_at_ms: None,
        node_type: String::new(),
        tags: Vec::new(),
        created_at_ms: Some(1_700_000_000_000),
        valid_from_ms: None,
        valid_until_ms: None,
    }
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("strata-fp-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn disarm_all() {
    failpoints::frame_writes_succeed(None);
    failpoints::other_writes_full(false);
    failpoints::fail_on_segment_sync(None);
    failpoints::clear_sync_trace();
}

#[test]
fn disk_full_sync_failpoints_and_fsync_barrier_ordering_suite() {
    disarm_all();

    // 1. Frame write budget exhaustion across all 4 frames of a gated store ingest.
    for budget in 0..=3u32 {
        let dir = temp_dir(&format!("full-{budget}"));
        let mut store = StrataStore::open(&dir).expect("open");
        let before = store
            .ingest(input("kept before the disk filled"))
            .expect("before");

        failpoints::frame_writes_succeed(Some(budget));
        let refused = store.ingest(input("refused while the disk is full"));
        disarm_all();
        match refused {
            Err(StoreError::Log(e)) => assert!(e.is_storage_full(), "budget {budget}: {e}"),
            other => panic!("budget {budget}: expected storage-full error, got {other:?}"),
        }
        assert_eq!(
            store.node_count(),
            1,
            "budget {budget}: refused write leaves no node"
        );

        let after = store
            .ingest(input("kept after space returned"))
            .expect("after");
        assert_ne!(before, after);
        assert_eq!(store.node_count(), 2);
        drop(store);
        let reopened = StrataStore::open(&dir).expect("reopen");
        assert_eq!(reopened.node_count(), 2, "budget {budget}");
        assert!(reopened.get_node(&before).is_some());
        assert!(reopened.get_node(&after).is_some());
        let _ = std::fs::remove_dir_all(&dir);
    }

    // 2. Non-frame write sites (`other_writes_full` and individual `WriteSite` failures).
    {
        let dir_open = temp_dir("other-writes-open");
        failpoints::other_writes_full(true);
        let err = StrataLog::open(&dir_open).expect_err("open must fail when lock/key/header full");
        disarm_all();
        assert!(
            err.is_storage_full(),
            "expected storage full on open: {err}"
        );
        let _ = std::fs::remove_dir_all(&dir_open);
    }

    // HeadState failure rolls back frame append cleanly without advancing watermark.
    {
        let dir_hs = temp_dir("head-state-full");
        let log = StrataLog::open(&dir_hs).expect("open log");
        let ack1 = log.append(1, b"first-durable").expect("ack1");
        assert_eq!(ack1.seq, 1);

        failpoints::set_write_site_full(WriteSite::HeadState, true);
        let err = log
            .append(1, b"rolled-back-on-head-state-full")
            .expect_err("HeadState full must reject commit");
        disarm_all();
        assert!(err.is_storage_full(), "HeadState full error: {err}");
        assert_eq!(log.head().last_acked_seq, 1, "watermark must stay at 1");

        let ack2 = log.append(1, b"second-durable").expect("ack2");
        assert_eq!(ack2.seq, 2, "seq space must not have holes after rollback");
        drop(log);

        let reopened = StrataLog::open(&dir_hs).expect("reopen after HeadState rollback");
        let frames = reopened.read_frames(1).expect("read frames");
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0].payload, b"first-durable");
        assert_eq!(frames[1].payload, b"second-durable");
        let _ = std::fs::remove_dir_all(&dir_hs);
    }

    // Trailer and SegmentHeader failure during `seal()` (`undo_seal` rollback).
    for site in [WriteSite::Trailer, WriteSite::SegmentHeader] {
        let dir_seal = temp_dir(&format!("seal-{site:?}"));
        let log = StrataLog::open(&dir_seal).expect("open log");
        log.append(1, b"pre-seal-frame").expect("append pre-seal");

        failpoints::set_write_site_full(site, true);
        let err = log.seal().expect_err("seal must fail on storage full");
        disarm_all();
        assert!(err.is_storage_full(), "site {site:?}: {err}");

        // Active segment must remain writable and uncorrupted after undo_seal.
        let ack2 = log
            .append(1, b"post-failed-seal")
            .expect("append after failed seal");
        assert_eq!(ack2.seq, 2);
        let seal_info = log.seal().expect("seal succeeds after freeing space");
        assert_eq!(seal_info.frame_count, 2);
        let ack3 = log
            .append(1, b"in-new-segment")
            .expect("append in segment 2");
        assert_eq!(ack3.seq, 3);
        drop(log);

        let reopened = StrataLog::open(&dir_seal).expect("reopen multi-segment log");
        let report = reopened.verify_log().expect("verify_log");
        assert_eq!(report.frames, 3);
        let _ = std::fs::remove_dir_all(&dir_seal);
    }

    // 3. Exact fsync barrier ordering on commit_batch:
    // SegmentData sync MUST precede MetadataFile (`head.state.tmp` / `head.sig.tmp`) and Directory syncs.
    {
        let dir_bar = temp_dir("barrier-order");
        let log = StrataLog::open(&dir_bar).expect("open log");
        failpoints::clear_sync_trace();
        log.append_batch(vec![(1, b"b1".to_vec()), (1, b"b2".to_vec())])
            .expect("append_batch");
        let trace = failpoints::take_sync_trace();
        disarm_all();

        assert!(
            trace.len() >= 5,
            "expected SegmentData + head.state (MetadataFile+Directory) + head.sig (MetadataFile+Directory), got {trace:?}"
        );
        assert_eq!(
            trace[0],
            SyncBarrier::SegmentData,
            "segment fdatasync must fire before any watermark/sig metadata publish: {trace:?}"
        );
        let meta_count = trace
            .iter()
            .filter(|&&b| b == SyncBarrier::MetadataFile)
            .count();
        let dir_count = trace
            .iter()
            .filter(|&&b| b == SyncBarrier::Directory)
            .count();
        assert!(
            meta_count >= 2,
            "both head.state and head.sig must fsync temp files: {trace:?}"
        );
        assert!(
            dir_count >= 2,
            "both atomic renames must sync parent dir: {trace:?}"
        );
        drop(log);
        let _ = std::fs::remove_dir_all(&dir_bar);
    }

    // 4. Fail-stop panic on injected `sync_file(Segment)` I/O failure (`FAIL_ON_SYNC_N`),
    // followed by clean recovery on reopen.
    {
        let dir_panic = temp_dir("sync-failstop");
        {
            let log = StrataLog::open(&dir_panic).expect("open log");
            log.append(1, b"durable-before-sync-fault")
                .expect("first append");

            failpoints::fail_on_segment_sync(Some(1));
            let panicked = catch_unwind(AssertUnwindSafe(|| {
                let _ = log.append(1, b"unacked-when-fdatasync-fails");
            }));
            disarm_all();
            assert!(
                panicked.is_err(),
                "segment sync I/O failure must trigger TigerBeetle-style fail-stop panic"
            );
        }

        // Reopen recovers cleanly: durable frame 1 is intact, unacked frame 2 (if full bytes landed)
        // or torn tail is handled without corrupting the chain.
        let reopened = StrataLog::open(&dir_panic);
        match reopened {
            Ok(log) => {
                assert!(log.head().last_acked_seq >= 1);
                let frames = log.read_frames(1).expect("read frames");
                assert!(!frames.is_empty());
                assert_eq!(frames[0].payload, b"durable-before-sync-fault");
                let next = log
                    .append(1, b"resumed-after-reopen")
                    .expect("append after recovery");
                assert!(next.seq >= 2);
            }
            Err(StrataError::Halt(_)) => {
                panic!("clean post-write sync failure must not corrupt previously acked frames");
            }
            Err(other) => panic!("unexpected reopen error: {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&dir_panic);
    }
}
