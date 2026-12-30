//! Replica filesystem, key-pinning, and trailer-verification helpers.

use std::fs::{self, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use ed25519_dalek::{Signature, VerifyingKey};

use crate::error::StrataError;
use crate::format::{
    self, FrameRecord, GENESIS_PREV_SEGMENT_HASH, SegmentHeader, SegmentTrailer, TRAILER_MAGIC,
};
use crate::log::{
    self, ScanState, TailStop, list_segments, parse_header, scan_frames, scan_frames_with,
};
use crate::sync::{self, SyncPurpose};

const WRITER_PUB: &str = "writer.pub";
const KEY_FILE: &str = "strata.key";

pub(super) fn seg_files(dir: &Path) -> Result<Vec<PathBuf>, StrataError> {
    let mut files = Vec::new();
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(files),
        Err(err) => return Err(err.into()),
    };
    for entry in entries {
        let path = entry?.path();
        if path.extension().and_then(|ext| ext.to_str()) == Some("seg") {
            files.push(path);
        }
    }
    files.sort();
    Ok(files)
}

pub(super) fn stop_of(bytes: &[u8]) -> TailStop {
    match parse_header(bytes) {
        Some(header) => scan_frames(bytes, format::header_hash(&header)).0,
        None => TailStop::Torn {
            offset: 0,
            reason: "header".into(),
        },
    }
}

pub(super) fn check_trailer(
    trailer: &SegmentTrailer,
    state: &ScanState,
    header: &SegmentHeader,
    key: &VerifyingKey,
) -> Result<(), String> {
    if trailer.magic != TRAILER_MAGIC {
        return Err("bad trailer magic".into());
    }
    if trailer.frame_count != state.frame_count {
        return Err(format!(
            "frame_count {} != scanned {}",
            trailer.frame_count, state.frame_count
        ));
    }
    if trailer.merkle_root != format::merkle_root(&state.leaves) {
        return Err("merkle root mismatch".into());
    }
    let msg = format::signature_message(
        &header.segment_id,
        &header.prev_segment_hash,
        &trailer.merkle_root,
    );
    let signature =
        Signature::from_slice(&trailer.signature).map_err(|_| "malformed signature".to_string())?;
    key.verify_strict(&msg, &signature)
        .map_err(|_| "signature invalid".to_string())
}

pub(super) fn frames_on_disk(dir: &Path, key: &VerifyingKey) -> Result<u64, StrataError> {
    let mut total = 0u64;
    let mut expected_prev_hash = [0u8; 32];
    for (seg_no, path) in list_segments_or_empty_if_missing(dir)? {
        let bytes = fs::read(path)?;
        let header = parse_header(&bytes)
            .ok_or_else(|| StrataError::Corrupt("replica segment header does not decode".into()))?;
        if header.prev_segment_hash != expected_prev_hash {
            return Err(StrataError::Corrupt(format!(
                "replica segment {seg_no} prev_segment_hash chain mismatch"
            )));
        }
        let (stop, state) = scan_frames(&bytes, format::header_hash(&header));
        if let TailStop::Trailer { trailer, .. } = &stop {
            check_trailer(trailer, &state, &header, key)
                .map_err(|reason| StrataError::Corrupt(format!("replica trailer: {reason}")))?;
            expected_prev_hash = format::hash_slice(&bytes);
        }
        if matches!(stop, TailStop::Torn { .. }) {
            return Err(StrataError::Corrupt("replica segment is damaged".into()));
        }
        total += state.frame_count;
    }
    Ok(total)
}

pub(super) fn list_segments_or_empty_if_missing(
    dir: &Path,
) -> Result<Vec<(u32, PathBuf)>, StrataError> {
    match list_segments(dir) {
        Ok(segs) => Ok(segs),
        Err(StrataError::Io(err)) if err.kind() == io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(err) => Err(err),
    }
}

pub(super) fn read_frames_in(
    dir: &Path,
    key: &VerifyingKey,
) -> Result<Vec<FrameRecord>, StrataError> {
    refuse_signing_seed(dir)?;
    let segs = list_segments_or_empty_if_missing(dir)?;
    let acked = log::read_head_state(dir)?.unwrap_or(0);
    let mut out = Vec::new();
    let mut prev_file_hash = GENESIS_PREV_SEGMENT_HASH;
    let mut seg_frames = Vec::new();
    for (idx, (_, path)) in segs.iter().enumerate() {
        let bytes = fs::read(path)?;
        let header = parse_header(&bytes)
            .ok_or_else(|| StrataError::Corrupt("replica segment header does not decode".into()))?;
        if header.prev_segment_hash != prev_file_hash {
            return Err(StrataError::Corrupt(
                "replica segment prev_segment_hash does not match the previous file".into(),
            ));
        }
        seg_frames.clear();
        let (stop, state) =
            scan_frames_with(&bytes, format::header_hash(&header), |frame, hashed| {
                seg_frames.push((frame, hashed));
            });
        let last = idx + 1 == segs.len();
        match &stop {
            TailStop::Trailer { trailer, .. } => {
                check_trailer(trailer, &state, &header, key)
                    .map_err(|reason| StrataError::Corrupt(format!("replica trailer: {reason}")))?;
            }
            TailStop::Clean if last => {}
            TailStop::Clean => {
                return Err(StrataError::Corrupt(
                    "replica sealed segment is missing its trailer".into(),
                ));
            }
            TailStop::Torn { reason, .. } => {
                return Err(StrataError::Corrupt(format!(
                    "replica segment is damaged: {reason}"
                )));
            }
        }
        for (frame, frame_hash) in seg_frames.drain(..) {
            let seq = out.len() as u64 + 1;
            if acked == 0 || seq <= acked {
                out.push(FrameRecord {
                    seq,
                    kind: frame.kind,
                    payload: frame.payload,
                    payload_blake3: frame.payload_blake3,
                    prev_frame_hash: frame.prev_frame_hash,
                    frame_hash,
                });
            }
        }
        prev_file_hash = format::hash_slice(&bytes);
    }
    if acked > out.len() as u64 {
        return Err(StrataError::Halt(crate::error::HaltDetail {
            last_acked_seq: acked,
            segment: 0,
            offset: 0,
            reason: format!(
                "replica watermark {acked} exceeds the {} frames that verify",
                out.len()
            ),
        }));
    }
    if acked > 0 {
        out.truncate(usize::try_from(acked).unwrap_or(usize::MAX));
    }
    Ok(out)
}

/// Read a replica directory without holding it open.
pub fn read_replica_frames(
    dir: &Path,
    writer_verifying_key: &VerifyingKey,
) -> Result<Vec<FrameRecord>, StrataError> {
    read_frames_in(dir, writer_verifying_key)
}

pub(super) fn refuse_signing_seed(dir: &Path) -> Result<(), StrataError> {
    if dir.join(KEY_FILE).exists() {
        return Err(StrataError::Corrupt(
            "replica refuses a directory that contains strata.key; the peer signing seed is not read"
                .into(),
        ));
    }
    Ok(())
}

pub(super) fn pin_writer_key(dir: &Path, key: &VerifyingKey) -> Result<(), StrataError> {
    let path = dir.join(WRITER_PUB);
    let bytes = key.to_bytes();
    if path.exists() {
        if fs::read(&path)?.as_slice() != bytes {
            return Err(StrataError::Corrupt(
                "replica writer.pub does not match the pinned verifying key".into(),
            ));
        }
        return Ok(());
    }
    durable_create(&path, dir, &bytes)
}

pub(super) fn durable_create(path: &Path, dir: &Path, bytes: &[u8]) -> Result<(), StrataError> {
    let base_name = path
        .file_name()
        .and_then(std::ffi::OsStr::to_str)
        .unwrap_or("replica");
    let tmp_path = dir.join(format!("{base_name}.tmp.{}", std::process::id()));
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let write_res = opts.open(&tmp_path).and_then(|mut file| {
        file.write_all(bytes)?;
        sync::sync_file(&file, SyncPurpose::Segment)
    });
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path); // SILENT-OK: best-effort temp cleanup before returning original error
        return Err(err.into());
    }
    if let Err(err) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path); // SILENT-OK: best-effort temp cleanup before returning rename error
        return Err(err.into());
    }
    sync::sync_dir(dir)?;
    if fs::read(path)?.as_slice() != bytes {
        let _ = fs::remove_file(path); // SILENT-OK: best-effort rollback unlink before returning Corrupt error
        return Err(StrataError::Corrupt(
            "replica write did not read back".into(),
        ));
    }
    Ok(())
}

pub(super) fn extend_file(path: &Path, offset: u64, bytes: &[u8]) -> Result<(), StrataError> {
    let mut file = OpenOptions::new().read(true).write(true).open(path)?;
    if file.seek(SeekFrom::End(0))? != offset {
        return Err(StrataError::Corrupt(
            "replica append offset is not the end of the segment".into(),
        ));
    }
    let res: Result<(), StrataError> = (|| {
        file.write_all(bytes)?;
        sync::sync_file(&file, SyncPurpose::Segment)?;
        if let Some(parent) = path.parent() {
            sync::sync_dir(parent)?;
        }
        file.seek(SeekFrom::Start(offset))?;
        let mut got = vec![0u8; bytes.len()];
        file.read_exact(&mut got)?;
        if got != bytes {
            return Err(StrataError::Corrupt(
                "replica frame did not read back".into(),
            ));
        }
        Ok(())
    })();
    if let Err(orig_err) = res {
        let rb_len = file.set_len(offset);
        let rb_sync = sync::sync_file(&file, SyncPurpose::Segment);
        if let Err(rb_err) = rb_len.and(rb_sync) {
            return Err(StrataError::Corrupt(format!(
                "{orig_err}; rollback truncate/sync failed: {rb_err}"
            )));
        }
        return Err(orig_err);
    }
    res
}

pub(super) fn truncate_to(path: &Path, len: u64) -> Result<(), StrataError> {
    let file = OpenOptions::new().write(true).open(path)?;
    file.set_len(len)?;
    sync::sync_file(&file, SyncPurpose::Segment)?;
    Ok(())
}
