use super::{
    ActiveHeadSig, DirLock, FrameRecord, GENESIS_PREV_SEGMENT_HASH, HEADER_WIRE_SIZE, LogReport,
    OpenOptions, Path, Seek, SeekFrom, SigningKey, StrataError, TailStop, WriterState,
    create_segment, format, fs, halt_err, list_segments, parse_header, read_active_head_sig,
    read_head_state, scan_frames, scan_frames_with, truncate_segment, validate_trailer,
    write_active_head_sig,
};

pub(super) fn walk_segments_once(
    dir: &Path,
    signing: &SigningKey,
    min_expected_frames: u64,
    wm: u64,
    mut on_frame: impl FnMut(FrameRecord),
) -> Result<LogReport, StrataError> {
    let segs = list_segments(dir)?;
    if segs.is_empty() {
        return Err(halt_err(wm, 0, 0, "log has no segments"));
    }
    let disk_wm = read_head_state(dir)?.unwrap_or(0);
    let min_expected = min_expected_frames.max(disk_wm).max(wm);
    let last_idx = segs.len() - 1;
    let mut prev_hash_expected = GENESIS_PREV_SEGMENT_HASH;
    let mut seq: u64 = 0;
    let mut sealed_segments = 0u32;
    let mut seg_frames = Vec::new();
    for (idx, (no, path)) in segs.iter().enumerate() {
        let is_last = idx == last_idx;
        let bytes = fs::read(path)?;
        let Some(header) = parse_header(&bytes) else {
            return Err(halt_err(
                wm,
                *no,
                0,
                "segment header unreadable (bad magic/version/length)",
            ));
        };
        if header.prev_segment_hash != prev_hash_expected {
            return Err(halt_err(
                wm,
                *no,
                0,
                format!("segment chain: prev_segment_hash does not match segment {no}'s hash"),
            ));
        }
        seg_frames.clear();
        let (stop, st) = scan_frames_with(&bytes, format::header_hash(&header), |frame, fh| {
            seg_frames.push((frame, fh));
        });
        match stop {
            TailStop::Trailer { trailer, offset } => {
                if let Err(reason) = validate_trailer(&trailer, &st, &header, signing) {
                    return Err(halt_err(
                        wm,
                        *no,
                        offset as u64,
                        format!("segment trailer: {reason}"),
                    ));
                }
                sealed_segments += 1;
                prev_hash_expected = format::hash_slice(&bytes);
            }
            TailStop::Clean if is_last => {}
            TailStop::Clean => {
                return Err(halt_err(
                    wm,
                    *no,
                    bytes.len() as u64,
                    "sealed segment is missing its trailer",
                ));
            }
            TailStop::Torn { offset, reason } => {
                return Err(halt_err(
                    wm,
                    *no,
                    offset as u64,
                    format!(
                        "segment damaged at frame {}: {reason}",
                        seq + st.frame_count + 1
                    ),
                ));
            }
        }
        for (frame, frame_hash) in seg_frames.drain(..) {
            seq += 1;
            on_frame(FrameRecord {
                seq,
                kind: frame.kind,
                payload: frame.payload,
                payload_blake3: frame.payload_blake3,
                prev_frame_hash: frame.prev_frame_hash,
                frame_hash,
            });
        }
    }
    if seq < min_expected {
        return Err(halt_err(
            wm,
            0,
            0,
            format!("log holds {seq} frames on disk but {min_expected} were committed"),
        ));
    }
    Ok(LogReport {
        segments: u32::try_from(segs.len()).unwrap_or(u32::MAX),
        sealed_segments,
        frames: seq,
    })
}

pub(super) fn walk_segments(
    dir: &Path,
    signing: &SigningKey,
    min_expected_frames: u64,
    wm: u64,
    holding_lock: bool,
    mut on_frame: impl FnMut(FrameRecord),
) -> Result<LogReport, StrataError> {
    let mut collected = Vec::new();
    match walk_segments_once(dir, signing, min_expected_frames, wm, |rec| {
        collected.push(rec);
    }) {
        Ok(report) => {
            for rec in collected {
                on_frame(rec);
            }
            Ok(report)
        }
        Err(err) if !holding_lock => {
            if let Ok(_guard) = DirLock::acquire(dir) {
                collected.clear();
                let report = walk_segments_once(dir, signing, min_expected_frames, wm, |rec| {
                    collected.push(rec);
                })?;
                for rec in collected {
                    on_frame(rec);
                }
                Ok(report)
            } else {
                Err(err)
            }
        }
        Err(err) => Err(err),
    }
}

/// Fast-path + delta catch-up bringing `w` up to the latest on-disk tail while holding `DirLock`.
pub(super) fn sync_writer_with_disk(
    dir: &Path,
    signing: &SigningKey,
    seed: Option<&[u8; 32]>,
    w: &mut WriterState,
) -> Result<u64, StrataError> {
    let segs = list_segments(dir)?;
    if segs.is_empty() {
        return Err(halt_err(w.frames_total, 0, 0, "log has no segments"));
    }
    if segs.last().map(|(no, _)| *no) == Some(w.segment_no)
        && let Ok(meta) = w.file.metadata()
        && meta.len() == w.offset
    {
        return Ok(w.frames_total);
    }

    let recorded_wm = read_head_state(dir)?.unwrap_or(0);
    if let Some(sig) = read_active_head_sig(dir)?
        && !sig.verify_strict(&signing.verifying_key())
    {
        return Err(halt_err(
            recorded_wm,
            sig.segment_no,
            0,
            "head.sig: Ed25519 signature does not match strata.key during writer catch-up",
        ));
    }
    let start_idx = usize::try_from(w.segment_no).unwrap_or(0);
    let (mut frames_before, mut prev_hash_expected) = if start_idx < segs.len() {
        (
            w.frames_total.saturating_sub(w.frame_count),
            w.prev_segment_hash,
        )
    } else {
        (0u64, GENESIS_PREV_SEGMENT_HASH)
    };
    let walk_from = if start_idx < segs.len() { start_idx } else { 0 };
    let last_idx = segs.len() - 1;

    for (rel_i, (no, path)) in segs.get(walk_from..).unwrap_or(&[]).iter().enumerate() {
        let idx = walk_from + rel_i;
        let is_last = idx == last_idx;
        let bytes = fs::read(path)?;
        let Some(header) = parse_header(&bytes) else {
            return Err(halt_err(
                recorded_wm,
                *no,
                0,
                "segment header unreadable during writer catch-up",
            ));
        };
        if header.prev_segment_hash != prev_hash_expected {
            return Err(halt_err(
                recorded_wm,
                *no,
                0,
                format!("segment chain mismatch on segment {no} during catch-up"),
            ));
        }
        let (stop, st) = scan_frames(&bytes, format::header_hash(&header));
        if !is_last {
            match stop {
                TailStop::Trailer { trailer, offset } => {
                    validate_trailer(&trailer, &st, &header, signing)
                        .map_err(|r| halt_err(recorded_wm, *no, offset as u64, r))?;
                    prev_hash_expected = format::hash_slice(&bytes);
                    frames_before += st.frame_count;
                }
                _ => {
                    return Err(halt_err(
                        recorded_wm,
                        *no,
                        bytes.len() as u64,
                        "non-final segment unsealed or damaged during catch-up",
                    ));
                }
            }
            continue;
        }

        match stop {
            TailStop::Clean => {
                let mut file = OpenOptions::new().read(true).write(true).open(path)?;
                file.seek(SeekFrom::Start(st.end_offset as u64))?;
                w.file = file;
                w.path.clone_from(path);
                w.segment_no = *no;
                w.segment_id = header.segment_id;
                w.prev_segment_hash = header.prev_segment_hash;
                w.offset = st.end_offset as u64;
                w.frame_count = st.frame_count;
                w.last_frame_hash = st.last_frame_hash;
                w.leaves = st.leaves;
                w.frames_total = frames_before + st.frame_count;
            }
            TailStop::Trailer { trailer, offset } => {
                if validate_trailer(&trailer, &st, &header, signing).is_ok() {
                    let seg_hash = format::hash_slice(&bytes);
                    let total = frames_before + st.frame_count;
                    let (new_path, new_header, new_file) =
                        create_segment(dir, no + 1, seg_hash, seed)?;
                    let rolled_sig = ActiveHeadSig::sign(
                        signing,
                        no + 1,
                        new_header.segment_id,
                        total,
                        0,
                        format::header_hash(&new_header),
                        format::merkle_root(&[]),
                    );
                    write_active_head_sig(dir, &rolled_sig)?;
                    w.file = new_file;
                    w.path = new_path;
                    w.segment_no = no + 1;
                    w.segment_id = new_header.segment_id;
                    w.prev_segment_hash = seg_hash;
                    w.offset = HEADER_WIRE_SIZE as u64;
                    w.frame_count = 0;
                    w.last_frame_hash = format::header_hash(&new_header);
                    w.leaves = Vec::new();
                    w.frames_total = total;
                } else {
                    let last_seq_here = (frames_before + 1 + st.frame_count).saturating_sub(1);
                    if recorded_wm > 0 && last_seq_here >= recorded_wm {
                        truncate_segment(path, offset as u64)?;
                        let mut file = OpenOptions::new().read(true).write(true).open(path)?;
                        file.seek(SeekFrom::Start(offset as u64))?;
                        w.file = file;
                        w.path.clone_from(path);
                        w.segment_no = *no;
                        w.segment_id = header.segment_id;
                        w.prev_segment_hash = header.prev_segment_hash;
                        w.offset = offset as u64;
                        w.frame_count = st.frame_count;
                        w.last_frame_hash = st.last_frame_hash;
                        w.leaves = st.leaves;
                        w.frames_total = frames_before + st.frame_count;
                    } else {
                        return Err(halt_err(
                            recorded_wm,
                            *no,
                            offset as u64,
                            "invalid last segment trailer during catch-up",
                        ));
                    }
                }
            }
            TailStop::Torn { offset, reason } => {
                let bad_seq = frames_before + 1 + st.frame_count;
                if recorded_wm > 0 && bad_seq > recorded_wm {
                    truncate_segment(path, offset as u64)?;
                    let mut file = OpenOptions::new().read(true).write(true).open(path)?;
                    file.seek(SeekFrom::Start(offset as u64))?;
                    w.file = file;
                    w.path.clone_from(path);
                    w.segment_no = *no;
                    w.segment_id = header.segment_id;
                    w.prev_segment_hash = header.prev_segment_hash;
                    w.offset = offset as u64;
                    w.frame_count = st.frame_count;
                    w.last_frame_hash = st.last_frame_hash;
                    w.leaves = st.leaves;
                    w.frames_total = frames_before + st.frame_count;
                } else {
                    return Err(halt_err(recorded_wm, *no, offset as u64, reason));
                }
            }
        }
    }
    Ok(w.frames_total)
}

pub(super) fn check_active_segment_on_disk(w: &WriterState, wm: u64) -> Result<(), StrataError> {
    let bytes = fs::read(&w.path)?;
    let Some(header) = parse_header(&bytes) else {
        return Err(halt_err(
            wm,
            w.segment_no,
            0,
            "seal: active segment header unreadable",
        ));
    };
    let (stop, st) = scan_frames(&bytes, format::header_hash(&header));
    match stop {
        TailStop::Clean => {}
        TailStop::Trailer { offset, .. } => {
            return Err(halt_err(
                wm,
                w.segment_no,
                offset as u64,
                "seal: active segment already ends in a trailer",
            ));
        }
        TailStop::Torn { offset, reason } => {
            return Err(halt_err(
                wm,
                w.segment_no,
                offset as u64,
                format!("seal: active segment damaged: {reason}"),
            ));
        }
    }
    if st.frame_count != w.frame_count
        || st.leaves != w.leaves
        || st.last_frame_hash != w.last_frame_hash
        || st.end_offset as u64 != w.offset
    {
        return Err(halt_err(
            wm,
            w.segment_no,
            st.end_offset as u64,
            "seal: active segment on disk differs from the frames committed to it",
        ));
    }
    Ok(())
}
