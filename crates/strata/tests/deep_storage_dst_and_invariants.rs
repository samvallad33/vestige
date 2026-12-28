//! Deep Strata storage invariants, torn-write byte-offset fuzzing, `head.sig`
//! cryptographic tamper & crash-window verification, multi-receipt key pinning,
//! and FSRS-7 (`ALGO_V4`) property-based determinism tests.

use std::fs::{self, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::Path;

use borsh::BorshDeserialize;
use proptest::prelude::*;
use strata::kernel::checkpoint::{Checkpoint, state_root};
use strata::kernel::event::ReviewEvent;
use strata::kernel::fsrs::{ALGO_V4, D_MAX, D_MIN, FsrsFold, S_MAX, S_MIN};
use strata::kernel::kernel::Kernel;
use strata::kernel::state::State;
use strata::migrate::records::{
    KIND_MIGRATION_RECEIPT, MigrationReceipt, RECEIPT_KEY_FILE, RECEIPT_SIGNING_KEY_ID,
    RECORD_VERSION, ReceiptBody,
};
use strata::{ActiveHeadSig, MAX_BATCH_FRAMES, StrataError, StrataLog, read_active_head_sig};

#[cfg(test)]
fn find_active_segment(dir: &Path) -> std::path::PathBuf {
    let mut segs: Vec<std::path::PathBuf> = fs::read_dir(dir)
        .expect("read_dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("seg"))
        .collect();
    segs.sort();
    segs.pop().expect("at least one .seg file")
}

#[test]
fn torn_write_every_byte_offset_truncates_unacked_tail_while_acked_corruption_halts() {
    let ref_dir = tempfile::tempdir().expect("ref tempdir");
    let seed = [0x42u8; 32];
    let frame1_len = {
        let log = StrataLog::open_seeded(ref_dir.path(), seed).expect("open ref");
        log.append(7, b"acked-genesis-frame").expect("append 1");
        let seg = find_active_segment(ref_dir.path());
        fs::metadata(&seg).expect("meta 1").len()
    };
    let full_seg_bytes = {
        let log = StrataLog::open_seeded(ref_dir.path(), seed).expect("reopen ref");
        log.append(7, b"unacked-second-frame-payload-for-byte-sweep")
            .expect("append 2");
        let seg = find_active_segment(ref_dir.path());
        fs::read(&seg).expect("read full seg")
    };
    let cut_from = usize::try_from(frame1_len).expect("frame1_len fits usize");
    let unacked_wire = &full_seg_bytes[cut_from..];
    assert!(unacked_wire.len() > 40, "expected full frame wire bytes");

    // 1. Exhaustive byte-offset truncation sweep `1..unacked_wire.len()` above `last_acked_seq`:
    //    - `strata::verify::verify_path` (readonly scan_log) must reject torn unacked tails without mutating disk.
    //    - `StrataLog::open` must truncate the torn final write back to `frame1_len` and resume cleanly.
    for cut in 1..unacked_wire.len() {
        let dir = tempfile::tempdir().expect("cut tempdir");
        {
            let log = StrataLog::open_seeded(dir.path(), seed).expect("open cut");
            log.append(7, b"acked-genesis-frame").expect("append 1");
        }
        let seg = find_active_segment(dir.path());
        {
            let mut f = OpenOptions::new()
                .append(true)
                .open(&seg)
                .expect("open seg");
            f.write_all(&unacked_wire[..cut]).expect("write torn tail");
            f.sync_all().expect("sync torn tail");
        }
        let size_before_scan = fs::metadata(&seg).expect("meta").len();
        let ro_report = strata::verify::verify_path(dir.path());
        assert!(
            !ro_report.ok,
            "readonly verify_path must reject torn tail at cut={cut}: {}",
            ro_report.json
        );
        assert_eq!(
            fs::metadata(&seg).expect("meta after scan").len(),
            size_before_scan,
            "readonly verify_path must never mutate disk at cut={cut}"
        );

        let reopened = StrataLog::open_seeded(dir.path(), seed)
            .unwrap_or_else(|e| panic!("open must recover torn unacked tail at cut={cut}: {e:?}"));
        assert_eq!(reopened.head().last_acked_seq, 1);
        assert_eq!(
            fs::metadata(&seg).expect("meta after open").len(),
            frame1_len,
            "open must truncate torn unacked tail back to frame1_len at cut={cut}"
        );
        let ack2 = reopened
            .append(7, b"fresh-frame-after-torn-recovery")
            .expect("append after recovery");
        assert_eq!(ack2.seq, 2);
    }

    // 2. Truncating or corrupting bytes at/below `last_acked_seq`, or inflating length prefix
    //    on an intact unacked frame (`holds_intact_frame`), MUST Halt!
    {
        let dir = tempfile::tempdir().expect("truncate-acked tempdir");
        {
            let log = StrataLog::open_seeded(dir.path(), seed).expect("open");
            log.append(7, b"acked-genesis-frame").expect("append 1");
        }
        let seg = find_active_segment(dir.path());
        let orig_len = fs::metadata(&seg).expect("meta").len();
        OpenOptions::new()
            .write(true)
            .open(&seg)
            .expect("open")
            .set_len(orig_len - 1)
            .expect("truncate acked");
        match StrataLog::open_seeded(dir.path(), seed) {
            Err(StrataError::Halt(_)) => {}
            other => panic!("truncating acked frame <= watermark must Halt, got {other:?}"),
        }

        let dir2 = tempfile::tempdir().expect("bitflip-acked tempdir");
        {
            let log = StrataLog::open_seeded(dir2.path(), seed).expect("open");
            log.append(7, b"acked-genesis-frame").expect("append 1");
        }
        let seg2 = find_active_segment(dir2.path());
        {
            let mut f = OpenOptions::new()
                .read(true)
                .write(true)
                .open(&seg2)
                .expect("open");
            f.seek(SeekFrom::End(-3)).expect("seek");
            f.write_all(&[0xFF]).expect("corrupt byte");
            f.sync_all().expect("sync");
        }
        match StrataLog::open_seeded(dir2.path(), seed) {
            Err(StrataError::Halt(_)) => {}
            other => panic!("corrupting byte inside acked frame must Halt, got {other:?}"),
        }

        // `holds_intact_frame`: when `head.state` is absent (unknown watermark), a genuine torn
        // write recovers, whereas a complete frame with a corrupted 4-byte length prefix at [0..4]
        // matches `holds_intact_frame` and MUST Halt rather than truncating potentially acked data!
        let dir3 = tempfile::tempdir().expect("intact-frame-corrupt-len");
        {
            let log = StrataLog::open_seeded(dir3.path(), seed).expect("open");
            log.append(7, b"acked-genesis-frame").expect("append 1");
        }
        fs::remove_file(dir3.path().join("head.state")).expect("remove head.state");
        fs::remove_file(dir3.path().join("head.sig")).expect("remove head.sig");
        let seg3 = find_active_segment(dir3.path());
        let mut forged_tail = unacked_wire.to_vec();
        // Frame wire layout starts with 4-byte LE payload length at bytes [0..4].
        forged_tail[0] = forged_tail[0].wrapping_add(17);
        {
            let mut f = OpenOptions::new().append(true).open(&seg3).expect("open");
            f.write_all(&forged_tail).expect("write forged tail");
            f.sync_all().expect("sync");
        }
        match StrataLog::open_seeded(dir3.path(), seed) {
            Err(StrataError::Halt(_)) => {}
            other => panic!(
                "corrupted length prefix on otherwise intact frame without watermark must Halt, got {other:?}"
            ),
        }
    }
}

#[test]
fn active_head_sig_crash_windows_lag_limits_and_cryptographic_tamper_detection() {
    // 1. Lag within `1..=MAX_BATCH_FRAMES` recovers cleanly; lag of `MAX_BATCH_FRAMES + 1` (65) halts!
    for &(lag, should_pass) in &[
        (1usize, true),
        (MAX_BATCH_FRAMES, true),
        (MAX_BATCH_FRAMES + 1, false),
    ] {
        let dir = tempfile::tempdir().expect("head-sig-lag");
        let seed = [0x19u8; 32];
        {
            let log = StrataLog::open_seeded(dir.path(), seed).expect("open");
            log.append(1, b"anchor-frame").expect("append 1");
        }
        let saved_sig = fs::read(dir.path().join("head.sig")).expect("read head.sig at seq 1");
        {
            let log = StrataLog::open_seeded(dir.path(), seed).expect("reopen");
            let batch: Vec<(u8, Vec<u8>)> = (0..lag)
                .map(|i| (1u8, format!("frame-{i}").into_bytes()))
                .collect();
            for chunk in batch.chunks(MAX_BATCH_FRAMES) {
                log.append_batch(chunk.to_vec()).expect("append chunk");
            }
        }
        fs::write(dir.path().join("head.sig"), &saved_sig).expect("restore stale head.sig");

        let ro_report = strata::verify::verify_path(dir.path());
        let open_res = StrataLog::open_seeded(dir.path(), seed);
        if should_pass {
            assert!(
                ro_report.ok,
                "lag={lag} within crash window must pass verify_path: {}",
                ro_report.json
            );
            assert!(
                open_res.is_ok(),
                "lag={lag} within crash window must pass open"
            );
        } else {
            assert!(
                !ro_report.ok,
                "lag={lag} > MAX_BATCH_FRAMES must fail verify_path"
            );
            assert!(
                matches!(open_res, Err(StrataError::Halt(_))),
                "lag={lag} > MAX_BATCH_FRAMES must Halt on open"
            );
        }
    }

    // 2. Forged `head.sig` signed by an alien Ed25519 key halts!
    {
        let dir = tempfile::tempdir().expect("head-sig-forged");
        let seed = [0x33u8; 32];
        {
            let log = StrataLog::open_seeded(dir.path(), seed).expect("open");
            log.append(1, b"signed-payload").expect("append");
        }
        let orig_sig = read_active_head_sig(dir.path())
            .expect("read sig")
            .expect("sig exists");

        let alien_key = ed25519_dalek::SigningKey::from_bytes(&[0x99u8; 32]);
        let forged = ActiveHeadSig::sign(
            &alien_key,
            orig_sig.segment_no,
            orig_sig.segment_id,
            orig_sig.total_seq,
            orig_sig.segment_frame_count,
            orig_sig.last_frame_hash,
            orig_sig.merkle_root,
        );
        fs::write(
            dir.path().join("head.sig"),
            borsh::to_vec(&forged).expect("borsh forged"),
        )
        .expect("write forged head.sig");

        assert!(
            !strata::verify::verify_path(dir.path()).ok,
            "alien-signed head.sig must fail verify_path"
        );
        assert!(
            matches!(
                StrataLog::open_seeded(dir.path(), seed),
                Err(StrataError::Halt(_))
            ),
            "alien-signed head.sig must Halt on open"
        );
    }

    // 3. Segment-roll crash window: `head.sig` points to sealed segment 1 while empty active segment 2 exists.
    {
        let dir = tempfile::tempdir().expect("head-sig-roll");
        let seed = [0x55u8; 32];
        {
            let log = StrataLog::open_seeded(dir.path(), seed).expect("open");
            log.append(1, b"seg1-frame").expect("append");
        }
        let pre_seal_sig = fs::read(dir.path().join("head.sig")).expect("pre-seal sig");
        {
            let log = StrataLog::open_seeded(dir.path(), seed).expect("reopen");
            log.seal().expect("seal seg 1 -> creates empty seg 2");
        }
        fs::write(dir.path().join("head.sig"), &pre_seal_sig).expect("write pre-seal sig");

        let ro = strata::verify::verify_path(dir.path());
        assert!(
            ro.ok,
            "post-seal crash before write_active_head_sig must pass verify_path: {}",
            ro.json
        );
        let reopened = StrataLog::open_seeded(dir.path(), seed).expect("reopen after roll crash");
        let ack2 = reopened.append(1, b"seg2-frame").expect("append in seg 2");
        assert_eq!(ack2.seq, 2);
    }
}

#[test]
fn multi_migration_receipt_key_pin_aligns_with_final_receipt() {
    let dir = tempfile::tempdir().expect("multi-receipt");
    let seed = [0x77u8; 32];
    let alien_signing = ed25519_dalek::SigningKey::from_bytes(&[0xAAu8; 32]);
    let owner_seed = [0xBBu8; 32];
    let owner_signing = ed25519_dalek::SigningKey::from_bytes(&owner_seed);

    let make_receipt_bytes = |sk: &ed25519_dalek::SigningKey, hash_hex: &str| -> Vec<u8> {
        let body = ReceiptBody {
            record_version: RECORD_VERSION,
            source_blake3_before: hash_hex.to_string(),
            source_blake3_after: hash_hex.to_string(),
            schema_version: 39,
            envelope_head: String::new(),
            counts: Vec::new(),
            dropped_vectors: 0,
            dropped_columns: Vec::new(),
            signing_key_id: RECEIPT_SIGNING_KEY_ID.to_string(),
        };
        let receipt = MigrationReceipt::seal(body, sk);
        borsh::to_vec(&receipt).expect("borsh receipt")
    };

    {
        let log = StrataLog::open_seeded(dir.path(), seed).expect("open");
        // Earlier receipt signed by alien key, followed by final receipt signed by owner key.
        log.append(
            KIND_MIGRATION_RECEIPT,
            &make_receipt_bytes(&alien_signing, "1111"),
        )
        .expect("append receipt 1");
        log.append(
            KIND_MIGRATION_RECEIPT,
            &make_receipt_bytes(&owner_signing, "2222"),
        )
        .expect("append receipt 2");
    }

    // Write the 32-byte owner signing seed into `receipt-signing.key` (format expected by load_or_create_receipt_key / pin).
    fs::write(dir.path().join(RECEIPT_KEY_FILE), owner_seed).expect("write receipt-signing.key");

    let report = strata::verify::verify_path(dir.path());
    let val: serde_json::Value = serde_json::from_str(&report.json).expect("parse report");
    assert_eq!(
        val["key_pin"].as_str(),
        Some("receipt-signing.key"),
        "embedded_receipt_key must select the final receipt matching verify_migrated_log: {val}"
    );
    assert!(
        !val["key_pin_note"]
            .as_str()
            .unwrap_or_default()
            .contains("mismatch"),
        "pin note must not report mismatch against superseded earlier receipt: {val}"
    );
}

#[test]
fn fsrs7_algo_v4_checkpoint_detects_short_stability_tamper_and_inverse_bisection_holds() {
    let kernel = Kernel::<ReviewEvent>::for_version(ALGO_V4).expect("ALGO_V4 kernel");
    let mut state = State::default();
    kernel.apply(
        &mut state,
        &ReviewEvent {
            event_seq: 1,
            card_id: 42,
            rating: 3,
        },
    );
    kernel.apply(
        &mut state,
        &ReviewEvent {
            event_seq: 5,
            card_id: 42,
            rating: 1,
        },
    );

    let card = state.cards.get(&42).expect("card 42");
    let s_short_q = state.short_stability_q.get(&42).copied();
    assert!(
        s_short_q.is_some(),
        "ALGO_V4 must populate short_stability_q"
    );

    let r_state = FsrsFold::state_retrievability(&state, 42, 8, ALGO_V4)
        .expect("algo ok")
        .expect("card present");
    let r_v4 = FsrsFold::retrievability_v4(card, s_short_q, 8);
    assert_eq!(r_state.to_bits(), r_v4.to_bits());

    let cp_orig = Checkpoint::seal(ALGO_V4, 5, [0u8; 32], &state);
    let root_orig = state_root(&state);
    let mut tampered = state.clone();
    if let Some(q) = tampered.short_stability_q.get_mut(&42) {
        *q = q.wrapping_add(1);
    }
    assert_ne!(
        state_root(&tampered),
        root_orig,
        "state_root must commit to State::short_stability_q"
    );
    assert_ne!(
        Checkpoint::seal(ALGO_V4, 5, [0u8; 32], &tampered).hash(),
        cp_orig.hash(),
        "Checkpoint::seal hash must detect 1-ulp tamper in short_stability_q"
    );

    for &(target, elapsed) in &[(0.90, 10u64), (0.75, 30), (0.50, 120)] {
        let s_long =
            FsrsFold::stability_for_retrievability(target, elapsed, ALGO_V4).expect("bisect v4");
        assert!((S_MIN..=S_MAX).contains(&s_long));
        let (r_back, _, _) = FsrsFold::r_v4_mixture(s_long, 0.8 * s_long, 5.0, elapsed);
        assert!(
            (r_back - target).abs() < 1e-5,
            "target={target}, elapsed={elapsed}: got s_long={s_long}, r_back={r_back}"
        );
    }
}

proptest! {
    #![proptest_config(ProptestConfig { cases: std::env::var("PROPTEST_CASES").ok().and_then(|v| v.parse().ok()).unwrap_or(96), failure_persistence: None, .. ProptestConfig::default() })]

    #[test]
    fn fsrs7_algo_v4_determinism_bounds_and_monotonic_decay(
        ops in prop::collection::vec((0u64..8, 0u8..=6, 0u64..120), 1..40)
    ) {
        let kernel = Kernel::<ReviewEvent>::for_version(ALGO_V4).expect("ALGO_V4");
        let mut s1 = State::default();
        let mut s2 = State::default();
        let mut seq = 1u64;
        let mut events = Vec::with_capacity(ops.len());
        for (card_id, rating, delta) in ops {
            seq = seq.saturating_add(delta);
            events.push(ReviewEvent {
                event_seq: seq,
                card_id,
                rating,
            });
        }

        kernel.apply_all(&mut s1, &events);
        kernel.apply_all(&mut s2, &events);

        prop_assert_eq!(&s1, &s2);
        prop_assert_eq!(state_root(&s1), state_root(&s2));
        let encoded = borsh::to_vec(&s1).expect("borsh encode");
        let decoded = State::try_from_slice(&encoded).expect("borsh decode");
        prop_assert_eq!(&s1, &decoded);

        for (&cid, card) in &s1.cards {
            let s_long = strata::kernel::canonical::from_q32_32(card.stability_q);
            let d = strata::kernel::canonical::from_q32_32(card.difficulty_q);
            let s_short_q = s1.short_stability_q.get(&cid).copied();
            prop_assert!(s_short_q.is_some());
            let s_short = strata::kernel::canonical::from_q32_32(s_short_q.unwrap_or(0));

            prop_assert!((S_MIN - 1e-6..=S_MAX + 1e-6).contains(&s_long));
            let s_short_cap = (0.8 * s_long).max(S_MIN); prop_assert!((S_MIN - 1e-6..=s_short_cap + 1e-5).contains(&s_short));
            prop_assert!((D_MIN - 1e-6..=D_MAX + 1e-6).contains(&d));

            let r_t0 = FsrsFold::retrievability_v4(card, s_short_q, card.last_seq);
            let r_t1 = FsrsFold::retrievability_v4(card, s_short_q, card.last_seq + 1);
            let r_t30 = FsrsFold::retrievability_v4(card, s_short_q, card.last_seq + 30);
            prop_assert!((0.0..=1.0).contains(&r_t0));
            prop_assert!(r_t0 >= r_t1 - 1e-12);
            prop_assert!(r_t1 >= r_t30 - 1e-12);
        }
    }
}

#[test]
fn missing_head_sig_with_present_head_state_fails_closed_and_torn_genesis_recovers() {
    // 1. Deleting ONLY `head.sig` while leaving `head.state` intact on a non-empty log MUST fail closed.
    let dir = tempfile::tempdir().expect("missing-head-sig-with-state");
    let seed = [0x4Au8; 32];
    {
        let log = StrataLog::open_seeded(dir.path(), seed).expect("open");
        log.append(1, b"committed-payload").expect("append");
    }
    assert!(dir.path().join("head.state").exists());
    assert!(dir.path().join("head.sig").exists());
    fs::remove_file(dir.path().join("head.sig")).expect("delete head.sig only");

    let ro = strata::verify::verify_path(dir.path());
    assert!(
        !ro.ok,
        "verify_path must fail closed when head.state exists without head.sig: {}",
        ro.json
    );
    match StrataLog::open_seeded(dir.path(), seed) {
        Err(StrataError::Halt(_)) => {}
        other => panic!("open must Halt when head.state exists without head.sig, got {other:?}"),
    }

    // 2. Torn unacked genesis batch on segment 0 (genesis `head.sig` at seq 0, NO `head.state`)
    //    must recover cleanly to seq 0 and accept new appends.
    let genesis_dir = tempfile::tempdir().expect("torn-genesis-batch");
    let genesis_seed = [0x5Bu8; 32];
    {
        let _log = StrataLog::open_seeded(genesis_dir.path(), genesis_seed).expect("init genesis");
    }
    assert!(
        !genesis_dir.path().join("head.state").exists(),
        "fresh genesis store has no head.state yet"
    );
    assert!(
        genesis_dir.path().join("head.sig").exists(),
        "fresh genesis store writes signed genesis head.sig"
    );
    let seg0 = find_active_segment(genesis_dir.path());
    {
        // Append a torn/corrupted unacked frame batch exceeding FRAME_FIXED_WIRE_SIZE
        // (declared length 4 bytes + bad payload/CRC so `is_torn_final_write` alone would be false).
        let mut torn_batch = Vec::new();
        torn_batch.extend_from_slice(&4u32.to_le_bytes());
        torn_batch.push(1u8);
        torn_batch.extend_from_slice(b"torn");
        torn_batch.extend_from_slice(&[0xDE; 64]);
        let mut f = OpenOptions::new()
            .append(true)
            .open(&seg0)
            .expect("open seg0");
        f.write_all(&torn_batch).expect("write torn genesis batch");
        f.sync_all().expect("sync seg0");
    }
    {
        let recovered =
            StrataLog::open_seeded(genesis_dir.path(), genesis_seed).expect("recover torn genesis");
        assert_eq!(recovered.head().last_acked_seq, 0);
        let ack = recovered
            .append(1, b"post-genesis-recovery")
            .expect("append after recovery");
        assert_eq!(ack.seq, 1);
    }
    let verify_genesis = strata::verify::verify_path(genesis_dir.path());
    assert!(
        verify_genesis.ok,
        "recovered genesis log must verify green: {}",
        verify_genesis.json
    );

    // 3. Rapid concurrent `head.state`/`head.sig` reads during commits must never fail publish_staged.
    let conc_dir = tempfile::tempdir().expect("publish-staged-concurrent-readers");
    let conc_seed = [0x6Cu8; 32];
    let log = StrataLog::open_seeded(conc_dir.path(), conc_seed).expect("open conc");
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let reader_stop = std::sync::Arc::clone(&stop);
    let reader_path = conc_dir.path().to_path_buf();
    let reader = std::thread::spawn(move || {
        while !reader_stop.load(std::sync::atomic::Ordering::Acquire) {
            let _ = fs::read(reader_path.join("head.state"));
            let _ = fs::read(reader_path.join("head.sig"));
        }
    });
    for i in 0..32u32 {
        log.append(1, format!("concurrent-commit-{i}").as_bytes())
            .expect("publish_staged must survive concurrent readers");
    }
    stop.store(true, std::sync::atomic::Ordering::Release);
    reader.join().expect("reader thread");
}
