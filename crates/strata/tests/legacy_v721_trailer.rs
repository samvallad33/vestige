//! End-to-end regression tests for pre-STRTTRL1 (v7.2.1) 104-byte legacy segment trailers:
//! - Opening a multi-segment store whose segment 0 ends in the 104-byte trailer
//!   (`frame_count || merkle_root || ed25519_sig`) and whose segment 1 chains to `blake3(seg0)`.
//! - Running `strata::verify::verify_path` (`vestige strata-verify`).
//! - Appending and sealing new v7.3.0 segments on top of the v7.2.1 store.
//! - Incremental `Replica::sync_from` preserving the exact 104-byte legacy trailer so
//!   `blake3(replica_seg0) == blake3(source_seg0)` and segment 1 chains cleanly.
//! - Clear diagnostic message when a 104-byte legacy trailer is corrupted.

use std::fs;
use std::path::PathBuf;

use strata::ReplicaLog;
use strata::{StrataLog, TRAILER_MAGIC, TRAILER_WIRE_SIZE};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

fn sorted_segments(dir: &std::path::Path) -> TestResult<Vec<PathBuf>> {
    let mut segs = Vec::new();
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path.extension().is_some_and(|ext| ext == "seg") {
            segs.push(path);
        }
    }
    segs.sort();
    Ok(segs)
}

/// Convert a freshly sealed segment 0 (112-byte `STRTTRL1` trailer) into an exact v7.2.1
/// segment 0 (104-byte legacy trailer: `frame_count || merkle_root || signature`) and
/// re-chain segment 1's `prev_segment_hash` to `blake3(seg0_legacy)`.
fn rewrite_seg0_to_v721_legacy_layout(dir: &std::path::Path) -> TestResult {
    let segs = sorted_segments(dir)?;
    assert_eq!(segs.len(), 2, "expected sealed seg0 + fresh seg1");
    let seg0_path = segs.first().ok_or("missing seg0")?;
    let seg1_path = segs.get(1).ok_or("missing seg1")?;

    // Strip the 8-byte STRTTRL1 magic from seg0's trailer (112 -> 104 bytes).
    let mut seg0 = fs::read(seg0_path)?;
    let trailer_off = seg0
        .len()
        .checked_sub(TRAILER_WIRE_SIZE)
        .ok_or("seg0 shorter than trailer")?;
    let magic = seg0
        .get(trailer_off..trailer_off + 8)
        .ok_or("missing trailer magic")?;
    assert_eq!(magic, &TRAILER_MAGIC);
    let legacy_tail = seg0
        .get(trailer_off + 8..)
        .ok_or("missing legacy trailer tail")?
        .to_vec();
    assert_eq!(legacy_tail.len(), 104);
    seg0.truncate(trailer_off);
    seg0.extend_from_slice(&legacy_tail);
    fs::write(seg0_path, &seg0)?;

    // Update seg1's header prev_segment_hash to blake3(seg0_legacy).
    let new_prev_hash = *blake3::hash(&seg0).as_bytes();
    let mut seg1 = fs::read(seg1_path)?;
    let hdr_slice = seg1
        .get(..strata::HEADER_WIRE_SIZE)
        .ok_or("seg1 shorter than header")?;
    let mut hdr: strata::SegmentHeader = borsh::from_slice(hdr_slice)?;
    hdr.prev_segment_hash = new_prev_hash;
    let hdr_bytes = borsh::to_vec(&hdr)?;
    let hdr_dst = seg1
        .get_mut(..strata::HEADER_WIRE_SIZE)
        .ok_or("seg1 header mut slice missing")?;
    hdr_dst.copy_from_slice(&hdr_bytes);
    fs::write(seg1_path, &seg1)?;
    // Re-sign head.sig for seg1's updated prev_segment_hash using the store's strata.key.
    let key_bytes: [u8; 32] = fs::read(dir.join("strata.key"))?
        .try_into()
        .map_err(|_| "strata.key is not 32 bytes")?;
    let signing = ed25519_dalek::SigningKey::from_bytes(&key_bytes);
    let head_sig = strata::ActiveHeadSig::sign(
        &signing,
        1,
        hdr.segment_id,
        12,
        0,
        strata::header_hash(&hdr),
        strata::merkle_root(&[]),
    );
    fs::write(dir.join("head.sig"), borsh::to_vec(&head_sig)?)?;
    Ok(())
}

#[test]
fn v721_legacy_104_byte_trailer_opens_verifies_appends_and_replicates() -> TestResult {
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path().join("log");

    // 1. Create a 2-segment log, seal seg0, then rewrite seg0 to exact v7.2.1 104-byte trailer layout.
    {
        let log = StrataLog::open(&dir)?;
        for i in 0..12u32 {
            log.append(1, format!("legacy-frame-{i}").as_bytes())?;
        }
        log.seal()?;
    }
    rewrite_seg0_to_v721_legacy_layout(&dir)?;

    // 2. Open with v7.3.0 StrataLog::open, append frames into seg1 (chaining off legacy seg0).
    {
        let log = StrataLog::open(&dir)?;
        assert_eq!(log.head().last_acked_seq, 12);
        for i in 12..20u32 {
            log.append(1, format!("v730-frame-{i}").as_bytes())?;
        }
        assert_eq!(log.head().last_acked_seq, 20);
        log.verify_log()?;
        log.verify_tail()?;
    }

    // 3. `vestige strata-verify` (`strata::verify::verify_path`) must pass cleanly.
    let report = strata::verify::verify_path(&dir);
    assert!(
        report.ok,
        "strata-verify failed on v7.2.1 legacy trailer store: {:?}",
        report.failures
    );

    // 4. Seal seg1 with v7.3.0 (112-byte STRTTRL1 trailer) + append to seg2: mixed v7.2.1 + v7.3.0 store!
    {
        let log = StrataLog::open(&dir)?;
        log.seal()?;
        log.append(1, b"post-seal-seg2-frame")?;
        assert_eq!(log.head().last_acked_seq, 21);
        log.verify_log()?;
    }
    let mixed_report = strata::verify::verify_path(&dir);
    assert!(
        mixed_report.ok,
        "strata-verify failed on mixed v7.2.1 + v7.3.0 store: {:?}",
        mixed_report.failures
    );

    // 5. Incremental Replica::sync_from must preserve seg0's exact 104-byte legacy trailer
    //    so blake3(replica_seg0) == blake3(source_seg0) and seg1 chains cleanly!
    let replica_dir = tmp.path().join("replica");
    let writer_pub = fs::read(dir.join("writer.pub"))?;
    let pub_bytes: [u8; 32] = writer_pub
        .try_into()
        .map_err(|_| "writer.pub is not 32 bytes")?;
    let vk = ed25519_dalek::VerifyingKey::from_bytes(&pub_bytes)?;
    let mut replica = ReplicaLog::open(&replica_dir, vk)?;
    // Incremental partial sync (5 frames) forces extend_budget on legacy seg0, then finishes all 21 frames.
    let step1 = replica.sync_frames(&dir, 5)?;
    assert_eq!(step1.frames_added, 5);
    assert!(!step1.caught_up);
    let step2 = replica.sync_frames(&dir, 1000)?;
    assert!(step2.caught_up, "replica did not catch up on legacy seg0");
    assert_eq!(step1.frames_added + step2.frames_added, 21);

    fs::copy(dir.join("head.sig"), replica_dir.join("head.sig"))?;
    let rep_report = strata::verify::verify_path(&replica_dir);
    assert!(
        rep_report.ok,
        "strata-verify failed on replica of v7.2.1 legacy store: {:?}",
        rep_report.failures
    );
    Ok(())
}

#[test]
fn corrupted_104_byte_legacy_trailer_reports_clear_diagnostic() -> TestResult {
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path().join("log");
    {
        let log = StrataLog::open(&dir)?;
        log.append(1, b"frame-0")?;
        log.seal()?;
    }
    rewrite_seg0_to_v721_legacy_layout(&dir)?;

    // Corrupt the 104-byte legacy trailer's frame_count to a huge u64 so count/merkle fails.
    let segs = sorted_segments(&dir)?;
    let seg0_path = segs.first().ok_or("missing seg0")?;
    let mut seg0 = fs::read(seg0_path)?;
    let tail_start = seg0
        .len()
        .checked_sub(104)
        .ok_or("seg0 shorter than legacy trailer")?;
    let count_dst = seg0
        .get_mut(tail_start..tail_start + 8)
        .ok_or("legacy trailer frame_count slice missing")?;
    count_dst.copy_from_slice(&999_999u64.to_le_bytes());
    fs::write(seg0_path, &seg0)?;

    let err = match StrataLog::open(&dir) {
        Ok(_) => return Err("expected corrupt legacy trailer open to fail".into()),
        Err(e) => e.to_string(),
    };
    assert!(
        err.contains("legacy pre-v7.2.2 104-byte trailer"),
        "expected clear legacy-trailer diagnostic, got: {err}"
    );
    Ok(())
}
