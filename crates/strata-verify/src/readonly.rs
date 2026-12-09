//! Read-only segment scan. Never creates, truncates, or locks anything in
//! the directory it reads: no `StrataLog::open`, no `strata.key`, no segment.

use std::fs;
use std::path::{Path, PathBuf};

use ed25519_dalek::{Signature, SigningKey};
use strata::{
    FRAME_FIXED_WIRE_SIZE, GENESIS_PREV_SEGMENT_HASH, HEADER_WIRE_SIZE, SEGMENT_MAGIC,
    SEGMENT_VERSION, SegmentHeader, SegmentTrailer, TRAILER_WIRE_SIZE, frame_hash, header_hash,
    merkle_root, parse_frame, payload_blake3, read_active_head_sig, signature_message,
};

/// One durable frame, in log order.
pub(crate) struct ScannedFrame {
    pub kind: u8,
    pub payload: Vec<u8>,
}

pub(crate) struct Scan {
    pub frames: Vec<ScannedFrame>,
    pub segments: u32,
    /// Public half of `strata.key`, the key that signed segment trailers.
    pub segment_key: [u8; 32],
}

/// True when `dir` itself (not a child) contains a `*.seg` file.
pub(crate) fn dir_has_segments(dir: &Path) -> bool {
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    entries
        .filter_map(Result::ok)
        .any(|entry| entry.path().extension().is_some_and(|ext| ext == "seg"))
}

/// Walk every segment in `dir`, checking the hash chain, payload hashes,
/// sealed-trailer signatures, and the `head.state` acked watermark. A torn
/// tail is an error: this scanner does not truncate it.
pub(crate) fn scan_log(dir: &Path) -> Result<Scan, String> {
    if !dir.is_dir() {
        return Err(format!("not a directory: {}", dir.display()));
    }
    let verifying = read_verifying_key(dir)?;
    // Optional external key pin (BLAKE3 hex fingerprint of the 32-byte verifying key)
    // stored outside the data directory so swapping `strata.key` inside the folder fails closed.
    if let Ok(pin_hex) = std::env::var("VESTIGE_STRATA_PIN_KEY") {
        let expected = pin_hex.trim().to_ascii_lowercase();
        if !expected.is_empty() {
            let actual = crate::pin::fingerprint(&verifying.to_bytes());
            if actual != expected {
                return Err(format!(
                    "strata.key verifying fingerprint {actual} does not match external VESTIGE_STRATA_PIN_KEY pin {expected}"
                ));
            }
        }
    }
    let segs = list_segments(dir)?;
    if segs.is_empty() {
        return Err(format!("no segment files in {}", dir.display()));
    }

    let mut prev_hash = GENESIS_PREV_SEGMENT_HASH;
    let mut frames = Vec::new();
    let last = segs.len() - 1;
    let mut active_tail: Option<(u32, SegmentHeader, ScannedTail)> = None;
    let mut prev_sealed_summary: Option<(u32, [u8; 16], u64, [u8; 32])> = None;

    for (idx, (no, path)) in segs.iter().enumerate() {
        let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let header = parse_header(&bytes)
            .ok_or_else(|| format!("segment {no}: header unreadable (bad magic/version/length)"))?;
        if header.prev_segment_hash != prev_hash {
            return Err(format!(
                "segment {no}: prev_segment_hash does not match the previous segment"
            ));
        }
        let (stop, scanned) = scan_frames(&bytes, header_hash(&header), &mut frames, *no)?;
        let is_last = idx == last;
        match stop {
            Tail::Trailer { trailer } => {
                validate_trailer(&trailer, &scanned, &header, &verifying)
                    .map_err(|reason| format!("segment {no}: {reason}"))?;
                prev_sealed_summary = Some((
                    *no,
                    header.segment_id,
                    scanned.frame_count,
                    merkle_root(&scanned.leaves),
                ));
                prev_hash = *blake3::hash(&bytes).as_bytes();
            }
            Tail::Clean if is_last => {
                active_tail = Some((*no, header, scanned));
            }
            Tail::Clean => {
                return Err(format!(
                    "segment {no}: sealed segment is missing its trailer"
                ));
            }
            Tail::Torn { offset, reason } => {
                return Err(format!(
                    "segment {no}: damaged at offset {offset}: {reason}"
                ));
            }
        }
    }

    // The log refuses to open when frames the watermark records as acked are
    // gone, or when head.state cannot be read. Report the same.
    match strata::read_head_state(dir) {
        Ok(Some(acked)) if (frames.len() as u64) < acked => {
            return Err(format!(
                "head.state records {acked} acked frames but only {} are present: \
                 acked history is missing",
                frames.len()
            ));
        }
        Ok(_) => {}
        Err(err) => return Err(format!("head.state: {err}")),
    }

    // Verify the active unsealed segment's Ed25519 head signature whenever `head.sig` is present.
    if let Some((active_no, active_header, active_scanned)) = active_tail {
        match read_active_head_sig(dir) {
            Ok(Some(sig)) => {
                sig.verify_active_tail(
                    &verifying,
                    active_no,
                    &active_header.segment_id,
                    &header_hash(&active_header),
                    frames.len() as u64,
                    active_scanned.frame_count,
                    &active_scanned.leaves,
                    &active_scanned.frame_hashes,
                    prev_sealed_summary,
                )?;
            }
            Ok(None) => {}
            Err(err) => return Err(format!("head.sig: {err}")),
        }
    }

    Ok(Scan {
        frames,
        segments: u32::try_from(segs.len()).unwrap_or(u32::MAX),
        segment_key: verifying.to_bytes(),
    })
}

fn read_verifying_key(dir: &Path) -> Result<ed25519_dalek::VerifyingKey, String> {
    let path = dir.join("strata.key");
    let bytes = fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let seed: [u8; 32] = bytes
        .try_into()
        .map_err(|_| "strata.key is not 32 bytes".to_string())?;
    let signing = SigningKey::from_bytes(&seed);
    Ok(signing.verifying_key())
}

fn list_segments(dir: &Path) -> Result<Vec<(u32, PathBuf)>, String> {
    let mut out = Vec::new();
    for entry in fs::read_dir(dir).map_err(|e| format!("read {}: {e}", dir.display()))? {
        let entry = entry.map_err(|e| e.to_string())?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name.starts_with('.') {
            // a file-manager or archive sidecar (`._…seg`, `.DS_Store`), never a segment
            continue;
        }
        let Some(stem) = name.strip_suffix(".seg") else {
            continue;
        };
        let (num, hex) = stem
            .split_once('-')
            .ok_or_else(|| format!("bad segment name: {name}"))?;
        if num.len() != 8
            || !num.bytes().all(|b| b.is_ascii_digit())
            || hex.len() != 32
            || !hex.bytes().all(|b| b.is_ascii_hexdigit())
        {
            return Err(format!("bad segment name: {name}"));
        }
        let no: u32 = num
            .parse()
            .map_err(|_| format!("segment number out of range: {name}"))?;
        out.push((no, entry.path()));
    }
    out.sort_by_key(|(no, _)| *no);
    for (i, (no, _)) in out.iter().enumerate() {
        if u32::try_from(i) != Ok(*no) {
            return Err(format!(
                "segment numbering not dense: expected {i:08}, found {no:08}"
            ));
        }
    }
    Ok(out)
}

fn parse_header(bytes: &[u8]) -> Option<SegmentHeader> {
    let slice = bytes.get(..HEADER_WIRE_SIZE)?;
    let header: SegmentHeader = borsh::from_slice(slice).ok()?;
    if header.magic != SEGMENT_MAGIC || header.version != SEGMENT_VERSION {
        return None;
    }
    Some(header)
}

struct ScannedTail {
    frame_count: u64,
    leaves: Vec<[u8; 32]>,
    frame_hashes: Vec<[u8; 32]>,
}

enum Tail {
    Clean,
    Trailer { trailer: SegmentTrailer },
    Torn { offset: usize, reason: String },
}

fn scan_frames(
    bytes: &[u8],
    header_hash: [u8; 32],
    frames: &mut Vec<ScannedFrame>,
    segment_no: u32,
) -> Result<(Tail, ScannedTail), String> {
    let mut last_frame_hash = header_hash;
    let mut leaves = Vec::new();
    let mut frame_hashes = Vec::new();
    let mut frame_count = 0u64;
    let mut off = HEADER_WIRE_SIZE;
    loop {
        let rem = bytes.len().saturating_sub(off);
        if rem == 0 {
            return Ok((
                Tail::Clean,
                ScannedTail {
                    frame_count,
                    leaves,
                    frame_hashes,
                },
            ));
        }
        let tail = bytes.get(off..).unwrap_or(&[]);
        if rem == TRAILER_WIRE_SIZE {
            // A 35-byte-payload frame is also 104 bytes; a frame that parses,
            // hashes and chains is a frame, as in strata's own recovery.
            if let Ok((frame, used)) = parse_frame(tail)
                && used == rem
                && frame.payload_blake3 == payload_blake3(frame.kind, &frame.payload)
                && frame.prev_frame_hash == last_frame_hash
            {
                let fh = frame_hash(&frame);
                last_frame_hash = fh;
                leaves.push(frame.payload_blake3);
                frame_hashes.push(fh);
                frames.push(ScannedFrame {
                    kind: frame.kind,
                    payload: frame.payload,
                });
                frame_count += 1;
                off += used;
                continue;
            }
            let trailer = borsh::from_slice::<SegmentTrailer>(tail)
                .map_err(|_| format!("segment {segment_no}: trailer-sized tail failed to parse"))?;
            return Ok((
                Tail::Trailer { trailer },
                ScannedTail {
                    frame_count,
                    leaves,
                    frame_hashes,
                },
            ));
        }
        if rem < FRAME_FIXED_WIRE_SIZE {
            return Ok((
                Tail::Torn {
                    offset: off,
                    reason: "short frame header".into(),
                },
                ScannedTail {
                    frame_count,
                    leaves,
                    frame_hashes,
                },
            ));
        }
        let (frame, used) = match parse_frame(tail) {
            Ok(parsed) => parsed,
            Err(e) => {
                return Ok((
                    Tail::Torn {
                        offset: off,
                        reason: format!("frame parse: {e}"),
                    },
                    ScannedTail {
                        frame_count,
                        leaves,
                        frame_hashes,
                    },
                ));
            }
        };
        if frame.payload_blake3 != payload_blake3(frame.kind, &frame.payload) {
            return Ok((
                Tail::Torn {
                    offset: off,
                    reason: "payload blake3 mismatch".into(),
                },
                ScannedTail {
                    frame_count,
                    leaves,
                    frame_hashes,
                },
            ));
        }
        if frame.prev_frame_hash != last_frame_hash {
            return Ok((
                Tail::Torn {
                    offset: off,
                    reason: "frame chain link mismatch".into(),
                },
                ScannedTail {
                    frame_count,
                    leaves,
                    frame_hashes,
                },
            ));
        }
        let fh = frame_hash(&frame);
        last_frame_hash = fh;
        leaves.push(frame.payload_blake3);
        frame_hashes.push(fh);
        frames.push(ScannedFrame {
            kind: frame.kind,
            payload: frame.payload,
        });
        frame_count += 1;
        off += used;
    }
}

fn validate_trailer(
    trailer: &SegmentTrailer,
    scanned: &ScannedTail,
    header: &SegmentHeader,
    verifying: &ed25519_dalek::VerifyingKey,
) -> Result<(), String> {
    if trailer.frame_count != scanned.frame_count {
        return Err(format!(
            "trailer frame_count {} != scanned {}",
            trailer.frame_count, scanned.frame_count
        ));
    }
    let root = merkle_root(&scanned.leaves);
    if trailer.merkle_root != root {
        return Err("trailer merkle root mismatch".into());
    }
    let msg = signature_message(
        &header.segment_id,
        &header.prev_segment_hash,
        &trailer.merkle_root,
    );
    let sig = Signature::from_bytes(&trailer.signature);
    verifying
        .verify_strict(&msg, &sig)
        .map_err(|_| "trailer signature does not match pinned strata.key".to_string())
}

#[cfg(test)]
mod active_head_sig_tests {
    use super::scan_log;
    use strata::{StrataLog, read_active_head_sig};

    #[test]
    fn unsealed_active_segment_tamper_is_caught_by_head_sig_even_after_rehash() {
        let dir = tempfile::tempdir().expect("tempdir");
        let log = StrataLog::open(dir.path()).expect("open");
        log.append(1, b"frame-one").expect("append 1");
        log.append(1, b"frame-two").expect("append 2");
        drop(log);

        assert!(
            read_active_head_sig(dir.path())
                .expect("read head.sig")
                .is_some(),
            "commit_batch must write head.sig"
        );
        let scan = scan_log(dir.path()).expect("valid signed active segment must verify");
        assert_eq!(scan.frames.len(), 2);

        // Tamper with head.sig signature byte -> must fail verification.
        let sig_path = dir.path().join("head.sig");
        let mut raw = std::fs::read(&sig_path).expect("read head.sig bytes");
        let last_idx = raw.len() - 1;
        raw[last_idx] ^= 0x5a;
        std::fs::write(&sig_path, &raw).expect("write tampered head.sig");
        let err = scan_log(dir.path())
            .err()
            .expect("tampered head.sig must fail");
        assert!(err.contains("head.sig"), "{err}");
    }

    #[test]
    fn seal_updates_head_sig_for_new_empty_active_segment() {
        let dir = tempfile::tempdir().expect("tempdir");
        let log = StrataLog::open(dir.path()).expect("open");
        log.append(1, b"sealed-frame").expect("append");
        log.seal().expect("seal");
        drop(log);

        let scan = scan_log(dir.path()).expect("sealed + rolled segment must verify");
        assert_eq!(scan.frames.len(), 1);
        assert_eq!(scan.segments, 2);
    }

    #[test]
    fn active_segment_payload_tamper_with_recomputed_blake3_is_caught_by_head_sig_and_legacy_compat()
     {
        use strata::{
            Frame, HEADER_WIRE_SIZE, SegmentHeader, frame_hash, header_hash, payload_blake3,
        };

        let dir = tempfile::tempdir().expect("tempdir");
        let log = StrataLog::open(dir.path()).expect("open");
        log.append(1, b"authentic-frame").expect("append");
        drop(log);

        // Legacy compatibility: removing head.sig on an intact log still verifies.
        let sig_path = dir.path().join("head.sig");
        let saved_sig = std::fs::read(&sig_path).expect("read head.sig");
        std::fs::remove_file(&sig_path).expect("remove head.sig");
        assert!(
            scan_log(dir.path()).is_ok(),
            "legacy log without head.sig must still verify"
        );
        std::fs::write(&sig_path, &saved_sig).expect("restore head.sig");

        // Tamper with the active segment frame AND recompute valid BLAKE3 payload + chain hashes.
        let seg_path = std::fs::read_dir(dir.path())
            .expect("readdir")
            .filter_map(Result::ok)
            .map(|e| e.path())
            .find(|p| p.extension().is_some_and(|e| e == "seg"))
            .expect("segment file");
        let orig = std::fs::read(&seg_path).expect("read seg");
        let header: SegmentHeader = borsh::from_slice(&orig[..HEADER_WIRE_SIZE]).expect("hdr");
        let forged_payload = b"forged!!--frame".to_vec();
        let forged = Frame {
            kind: 1,
            payload_blake3: payload_blake3(1, &forged_payload),
            payload: forged_payload,
            prev_frame_hash: header_hash(&header),
        };
        let _ = frame_hash(&forged);
        let mut rebuilt = orig[..HEADER_WIRE_SIZE].to_vec();
        rebuilt.extend_from_slice(&borsh::to_vec(&forged).expect("serialize forged"));
        std::fs::write(&seg_path, &rebuilt).expect("write tampered seg");

        // Even though BLAKE3 hashes are self-consistent, head.sig MUST catch the tamper.
        let err = scan_log(dir.path())
            .err()
            .expect("rehashed active-segment tamper must fail against head.sig");
        assert!(err.contains("head.sig mismatch"), "{err}");

        // Corrupt 0xFFFF_FFFF frame length inside a segment file must fail cleanly without OOM.
        let mut oom_seg = orig[..HEADER_WIRE_SIZE].to_vec();
        oom_seg.extend_from_slice(&[0xff, 0xff, 0xff, 0xff, 0x01]);
        oom_seg.extend_from_slice(&[0u8; 64]);
        std::fs::write(&seg_path, &oom_seg).expect("write oom seg");
        let oom_err = scan_log(dir.path())
            .err()
            .expect("0xFFFFFFFF length prefix must fail cleanly without OOM");
        assert!(
            oom_err.contains("damaged") || oom_err.contains("exceeds limit"),
            "{oom_err}"
        );
    }

    #[test]
    fn crash_retained_durable_frame_above_head_sig_verifies_and_refreshes_on_reopen() {
        let dir = tempfile::tempdir().expect("tempdir");
        let log = StrataLog::open(dir.path()).expect("open");
        log.append(1, b"frame-1").expect("append 1");
        let sig_at_1 = std::fs::read(dir.path().join("head.sig")).expect("head.sig at 1");
        let state_at_1 = std::fs::read(dir.path().join("head.state")).expect("head.state at 1");
        log.append(1, b"frame-2-durable-unacked").expect("append 2");
        drop(log);

        // Simulate crash AFTER active segment fsync of frame 2, BEFORE head.state/head.sig update.
        std::fs::write(dir.path().join("head.sig"), &sig_at_1).expect("rewind head.sig");
        std::fs::write(dir.path().join("head.state"), &state_at_1).expect("rewind head.state");

        // Read-only verifier MUST accept the signed prefix + 1 crash-retained tail frame.
        let scan = scan_log(dir.path()).expect("crash-retained frame above head.sig must verify");
        assert_eq!(scan.frames.len(), 2);

        // Reopening StrataLog recovers frame 2 AND refreshes head.sig to frame 2.
        let reopened = StrataLog::open(dir.path()).expect("reopen recovers durable frame 2");
        assert_eq!(reopened.head().next_seq, 3);
        assert_eq!(reopened.read_frames(1).expect("read frames").len(), 2);
        drop(reopened);

        let sig_after = std::fs::read(dir.path().join("head.sig")).expect("refreshed head.sig");
        assert_ne!(
            sig_after, sig_at_1,
            "head.sig must refresh on crash recovery"
        );
        let scan2 = scan_log(dir.path()).expect("verify after reopen");
        assert_eq!(scan2.frames.len(), 2);
    }
}
