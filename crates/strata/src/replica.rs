//! Replica of a remote writer's segment chain verified under a pinned public key.

use std::fs::{self, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use ed25519_dalek::{Signature, Verifier, VerifyingKey};

use crate::error::StrataError;
use crate::format::{
    self, Frame, FrameRecord, GENESIS_PREV_SEGMENT_HASH, HEADER_WIRE_SIZE, SEGMENT_MAGIC,
    SEGMENT_VERSION, SegmentHeader, SegmentTrailer, TRAILER_MAGIC, TRAILER_WIRE_SIZE, frame_hash,
    payload_blake3,
};
use crate::lockfile::DirLock;
use crate::log::{
    self, ScanState, SeqAck, TailStop, list_segments, parse_header, scan_frames, scan_frames_with,
    segment_filename, write_head_state,
};
use crate::sync::{self, SyncPurpose};

const WRITER_PUB: &str = "writer.pub";
const KEY_FILE: &str = "strata.key";

type ExtendStep = (u64, Option<(u64, [u8; 32])>, bool);

/// One writer's chain, verified under a pinned public key.
pub struct ReplicaLog {
    dir: PathBuf,
    verifying: VerifyingKey,
}

impl ReplicaLog {
    /// Open a replica directory, creating it if needed and pinning `writer_verifying_key`.
    pub fn open(
        dir: impl AsRef<Path>,
        writer_verifying_key: VerifyingKey,
    ) -> Result<Self, StrataError> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)?;
        refuse_signing_seed(&dir)?;
        {
            let _lock = DirLock::acquire(&dir)?;
            pin_writer_key(&dir, &writer_verifying_key)?;
        }
        let replica = Self {
            dir,
            verifying: writer_verifying_key,
        };
        let _ = replica.read_frames()?;
        Ok(replica)
    }

    /// The pinned verifying key.
    pub fn verifying_key(&self) -> VerifyingKey {
        self.verifying
    }

    /// Directory holding the replica segments and `writer.pub`.
    pub fn directory(&self) -> &Path {
        &self.dir
    }

    /// Highest acked frame seq from `head.state` (0 if missing).
    pub fn last_acked_seq(&self) -> Result<u64, StrataError> {
        Ok(log::read_head_state(&self.dir)?.unwrap_or(0))
    }

    /// Read every acked frame, re-checking links, payload hashes, and trailers.
    pub fn read_frames(&self) -> Result<Vec<FrameRecord>, StrataError> {
        read_frames_in(&self.dir, &self.verifying)
    }

    /// Start a segment with the peer's header.
    pub fn begin_segment(&mut self, header: &SegmentHeader) -> Result<(), StrataError> {
        let _lock = DirLock::acquire(&self.dir)?;
        self.begin_segment_locked(header)
    }

    fn begin_segment_locked(&self, header: &SegmentHeader) -> Result<(), StrataError> {
        if header.magic != SEGMENT_MAGIC || header.version != SEGMENT_VERSION {
            return Err(StrataError::Corrupt(
                "replica refused a segment header with a bad magic or version".into(),
            ));
        }
        let segs = list_segments_or_empty_if_missing(&self.dir)?;
        let expected_prev = match segs.last() {
            None => GENESIS_PREV_SEGMENT_HASH,
            Some((_, path)) => {
                let bytes = fs::read(path)?;
                if !matches!(stop_of(&bytes), TailStop::Trailer { .. }) {
                    return Err(StrataError::Corrupt(
                        "replica cannot open a new segment before the active one is sealed".into(),
                    ));
                }
                format::hash_slice(&bytes)
            }
        };
        if header.prev_segment_hash != expected_prev {
            return Err(StrataError::Corrupt(
                "replica refused a segment header whose prev_segment_hash does not chain".into(),
            ));
        }
        let no = u32::try_from(segs.len())
            .map_err(|_| StrataError::Corrupt("replica segment index exceeds u32".into()))?;
        let wire = borsh::to_vec(header).map_err(|err| {
            StrataError::Corrupt(format!("replica header does not serialize: {err}"))
        })?;
        if wire.len() != HEADER_WIRE_SIZE {
            return Err(StrataError::Corrupt(
                "replica header is not the fixed wire size".into(),
            ));
        }
        durable_create(
            &self.dir.join(segment_filename(no, &header.segment_id)),
            &self.dir,
            &wire,
        )
    }

    /// Append one verified frame extending the active unsealed segment tail.
    pub fn append_frame(&mut self, frame: &Frame) -> Result<SeqAck, StrataError> {
        let _lock = DirLock::acquire(&self.dir)?;
        self.append_frame_locked(frame)
    }

    fn append_frame_locked(&self, frame: &Frame) -> Result<SeqAck, StrataError> {
        if frame.payload_blake3 != payload_blake3(frame.kind, &frame.payload) {
            return Err(StrataError::Corrupt(
                "replica refused a frame whose payload_blake3 does not recompute".into(),
            ));
        }
        let (path, bytes) = self.active_unsealed()?;
        let header = parse_header(&bytes).ok_or_else(|| {
            StrataError::Corrupt("replica active segment header does not decode".into())
        })?;
        let (_, state) = scan_frames(&bytes, format::header_hash(&header));
        if frame.prev_frame_hash != state.last_frame_hash {
            return Err(StrataError::Corrupt(
                "replica refused a frame whose prev_frame_hash does not extend the tail".into(),
            ));
        }
        let wire = borsh::to_vec(frame).map_err(|err| {
            StrataError::Corrupt(format!("replica frame does not serialize: {err}"))
        })?;
        let before = bytes.len() as u64;
        if let Err(err) = extend_file(&path, before, &wire) {
            let _ = truncate_to(&path, before);
            return Err(err);
        }
        let seq = frames_on_disk(&self.dir, &self.verifying)?;
        write_head_state(&self.dir, seq)?;
        Ok(SeqAck {
            seq,
            frame_hash: frame_hash(frame),
        })
    }

    /// Append a verified signed trailer to the active segment.
    pub fn append_trailer(&mut self, trailer: &SegmentTrailer) -> Result<(), StrataError> {
        let _lock = DirLock::acquire(&self.dir)?;
        self.append_trailer_locked(trailer)
    }

    fn append_trailer_locked(&self, trailer: &SegmentTrailer) -> Result<(), StrataError> {
        let (path, bytes) = self.active_unsealed()?;
        let header = parse_header(&bytes).ok_or_else(|| {
            StrataError::Corrupt("replica active segment header does not decode".into())
        })?;
        let (_, state) = scan_frames(&bytes, format::header_hash(&header));
        check_trailer(trailer, &state, &header, &self.verifying).map_err(|reason| {
            StrataError::Corrupt(format!("replica refused a trailer: {reason}"))
        })?;
        let wire = borsh::to_vec(trailer).map_err(|err| {
            StrataError::Corrupt(format!("replica trailer does not serialize: {err}"))
        })?;
        if wire.len() != TRAILER_WIRE_SIZE {
            return Err(StrataError::Corrupt(
                "replica trailer is not the fixed wire size".into(),
            ));
        }
        let before = bytes.len() as u64;
        if let Err(err) = extend_file(&path, before, &wire) {
            let _ = truncate_to(&path, before);
            return Err(err);
        }
        Ok(())
    }

    /// Verify `bytes` as a complete segment and persist it byte-for-byte.
    pub fn ingest_segment(&mut self, bytes: &[u8]) -> Result<u64, StrataError> {
        let _lock = DirLock::acquire(&self.dir)?;
        self.ingest_segment_locked(bytes)
    }

    fn ingest_segment_locked(&self, bytes: &[u8]) -> Result<u64, StrataError> {
        let header = parse_header(bytes).ok_or_else(|| {
            StrataError::Corrupt("replica refused a segment whose header does not decode".into())
        })?;
        let (stop, state) = scan_frames(bytes, format::header_hash(&header));
        match &stop {
            TailStop::Clean => {}
            TailStop::Trailer { trailer, .. } => {
                check_trailer(trailer, &state, &header, &self.verifying).map_err(|reason| {
                    StrataError::Corrupt(format!("replica refused a segment trailer: {reason}"))
                })?;
            }
            TailStop::Torn { reason, .. } => {
                return Err(StrataError::Corrupt(format!(
                    "replica refused a damaged segment: {reason}"
                )));
            }
        }
        let segs = list_segments_or_empty_if_missing(&self.dir)?;
        let expected_prev = match segs.last() {
            None => GENESIS_PREV_SEGMENT_HASH,
            Some((_, path)) => {
                let existing = fs::read(path)?;
                if !matches!(stop_of(&existing), TailStop::Trailer { .. }) {
                    return Err(StrataError::Corrupt(
                        "replica refused a segment while the active tail is unsealed".into(),
                    ));
                }
                format::hash_slice(&existing)
            }
        };
        if header.prev_segment_hash != expected_prev {
            return Err(StrataError::Corrupt(
                "replica refused a segment that does not extend the chain".into(),
            ));
        }
        let no = u32::try_from(segs.len())
            .map_err(|_| StrataError::Corrupt("replica segment index exceeds u32".into()))?;
        let path = self.dir.join(segment_filename(no, &header.segment_id));
        durable_create(&path, &self.dir, bytes)?;
        let acked = self.last_acked_seq()? + state.frame_count;
        if let Err(err) = write_head_state(&self.dir, acked) {
            let _ = fs::remove_file(&path);
            return Err(err.into());
        }
        Ok(state.frame_count)
    }

    fn active_unsealed(&self) -> Result<(PathBuf, Vec<u8>), StrataError> {
        let Some((_, path)) = list_segments(&self.dir)?.into_iter().next_back() else {
            return Err(StrataError::Corrupt(
                "replica has no segment to append to".into(),
            ));
        };
        let bytes = fs::read(&path)?;
        match stop_of(&bytes) {
            TailStop::Trailer { .. } => Err(StrataError::Corrupt(
                "replica active segment is sealed; begin a new segment first".into(),
            )),
            TailStop::Torn { .. } => Err(StrataError::Corrupt(
                "replica active segment is damaged".into(),
            )),
            TailStop::Clean => Ok((path, bytes)),
        }
    }

    /// Bring this replica up to the segment files in `src`.
    pub fn sync_from_dir(&mut self, src: &Path) -> Result<(), StrataError> {
        let _lock = DirLock::acquire(&self.dir)?;
        let sources = seg_files(src)?;
        let locals = list_segments_or_empty_if_missing(&self.dir)?;
        if sources.len() < locals.len() {
            return Err(StrataError::Corrupt(
                "equivocation: source chain is shorter than the replica".into(),
            ));
        }
        for (index, (_, local_path)) in locals.iter().enumerate() {
            let local = fs::read(local_path)?;
            let Some(source_path) = sources.get(index) else {
                return Err(StrataError::Corrupt(
                    "equivocation: source chain is shorter than the replica".into(),
                ));
            };
            let incoming = fs::read(source_path)?;
            if incoming == local {
                continue;
            }
            let last = index + 1 == locals.len();
            let unsealed = !matches!(stop_of(&local), TailStop::Trailer { .. });
            if last && unsealed && incoming.starts_with(&local) {
                let _ = self.extend_budget(&incoming, u64::MAX)?;
                continue;
            }
            return Err(StrataError::Corrupt(
                "equivocation: source segment diverges from the replica prefix".into(),
            ));
        }
        for source in sources.iter().skip(locals.len()) {
            self.ingest_segment_locked(&fs::read(source)?)?;
        }
        Ok(())
    }

    /// Copy at most `max_new_frames` frames from `src`.
    pub fn sync_frames(
        &mut self,
        src: &Path,
        max_new_frames: u64,
    ) -> Result<ReplicaStep, StrataError> {
        let _lock = DirLock::acquire(&self.dir)?;
        if max_new_frames == 0 {
            return Ok(ReplicaStep {
                frames_added: 0,
                last_ack: None,
                caught_up: false,
            });
        }
        let sources = seg_files(src)?;
        let locals = list_segments_or_empty_if_missing(&self.dir)?;
        if sources.len() < locals.len() {
            return Err(StrataError::Corrupt(
                "equivocation: source chain is shorter than the replica".into(),
            ));
        }
        let mut budget = max_new_frames;
        let mut added = 0u64;
        let mut last_ack = None;
        for (index, source) in sources.iter().enumerate() {
            let incoming = fs::read(source)?;
            let locals = list_segments_or_empty_if_missing(&self.dir)?;
            match locals.get(index) {
                Some((_, local_path)) => {
                    let local = fs::read(local_path)?;
                    if incoming == local {
                        continue;
                    }
                    let last = index + 1 == locals.len();
                    let unsealed = !matches!(stop_of(&local), TailStop::Trailer { .. });
                    if !(last && unsealed && incoming.starts_with(&local)) {
                        return Err(StrataError::Corrupt(
                            "equivocation: source segment diverges from the replica prefix".into(),
                        ));
                    }
                }
                None if index == locals.len() => {
                    let header = parse_header(&incoming).ok_or_else(|| {
                        StrataError::Corrupt(
                            "replica refused a segment whose header does not decode".into(),
                        )
                    })?;
                    self.begin_segment_locked(&header)?;
                }
                None => {
                    return Err(StrataError::Corrupt(
                        "equivocation: source chain skips a segment".into(),
                    ));
                }
            }
            let (n, ack, done) = self.extend_budget(&incoming, budget)?;
            added += n;
            budget -= n;
            if ack.is_some() {
                last_ack = ack;
            }
            if !done || budget == 0 {
                return Ok(ReplicaStep {
                    frames_added: added,
                    last_ack,
                    caught_up: false,
                });
            }
        }
        Ok(ReplicaStep {
            frames_added: added,
            last_ack,
            caught_up: self.matches_source(&sources)?,
        })
    }

    fn extend_budget(&self, incoming: &[u8], budget: u64) -> Result<ExtendStep, StrataError> {
        let header = parse_header(incoming).ok_or_else(|| {
            StrataError::Corrupt("replica extension header does not decode".into())
        })?;
        let mut incoming_frames = Vec::new();
        let (stop, _) = scan_frames_with(incoming, format::header_hash(&header), |frame, _| {
            incoming_frames.push(frame);
        });
        if matches!(stop, TailStop::Torn { .. }) {
            return Err(StrataError::Corrupt(
                "replica refused a damaged extension".into(),
            ));
        }
        let locals = list_segments_or_empty_if_missing(&self.dir)?;
        let have = match locals.last() {
            Some((_, path)) => {
                let old = fs::read(path)?;
                let old_header = parse_header(&old).ok_or_else(|| {
                    StrataError::Corrupt("replica tail header does not decode".into())
                })?;
                scan_frames(&old, format::header_hash(&old_header))
                    .1
                    .frame_count
            }
            None => 0,
        };
        let skip = usize::try_from(have).unwrap_or(usize::MAX);
        let mut added = 0u64;
        let mut last = None;
        for frame in incoming_frames.into_iter().skip(skip) {
            if added >= budget {
                return Ok((added, last, false));
            }
            let ack = self.append_frame_locked(&frame)?;
            last = Some((ack.seq, ack.frame_hash));
            added += 1;
        }
        if let TailStop::Trailer { trailer, .. } = stop {
            let sealed = list_segments_or_empty_if_missing(&self.dir)?
                .last()
                .is_some_and(|(_, path)| {
                    fs::read(path)
                        .is_ok_and(|bytes| matches!(stop_of(&bytes), TailStop::Trailer { .. }))
                });
            if !sealed {
                self.append_trailer_locked(&trailer)?;
            }
        }
        Ok((added, last, true))
    }

    fn matches_source(&self, sources: &[PathBuf]) -> Result<bool, StrataError> {
        let locals = list_segments_or_empty_if_missing(&self.dir)?;
        if locals.len() != sources.len() {
            return Ok(false);
        }
        for ((_, local_path), source) in locals.iter().zip(sources) {
            if fs::read(local_path)? != fs::read(source)? {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

/// One paced replica step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplicaStep {
    pub frames_added: u64,
    pub last_ack: Option<(u64, [u8; 32])>,
    pub caught_up: bool,
}

fn seg_files(dir: &Path) -> Result<Vec<PathBuf>, StrataError> {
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

fn stop_of(bytes: &[u8]) -> TailStop {
    match parse_header(bytes) {
        Some(header) => scan_frames(bytes, format::header_hash(&header)).0,
        None => TailStop::Torn {
            offset: 0,
            reason: "header".into(),
        },
    }
}

fn check_trailer(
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
    key.verify(&msg, &signature)
        .map_err(|_| "signature invalid".to_string())
}

fn frames_on_disk(dir: &Path, key: &VerifyingKey) -> Result<u64, StrataError> {
    let mut total = 0u64;
    for (_, path) in list_segments_or_empty_if_missing(dir)? {
        let bytes = fs::read(path)?;
        let header = parse_header(&bytes)
            .ok_or_else(|| StrataError::Corrupt("replica segment header does not decode".into()))?;
        let (stop, state) = scan_frames(&bytes, format::header_hash(&header));
        if let TailStop::Trailer { trailer, .. } = &stop {
            check_trailer(trailer, &state, &header, key)
                .map_err(|reason| StrataError::Corrupt(format!("replica trailer: {reason}")))?;
        }
        if matches!(stop, TailStop::Torn { .. }) {
            return Err(StrataError::Corrupt("replica segment is damaged".into()));
        }
        total += state.frame_count;
    }
    Ok(total)
}

fn list_segments_or_empty_if_missing(dir: &Path) -> Result<Vec<(u32, PathBuf)>, StrataError> {
    match list_segments(dir) {
        Ok(segs) => Ok(segs),
        Err(StrataError::Io(err)) if err.kind() == io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(err) => Err(err),
    }
}

fn read_frames_in(dir: &Path, key: &VerifyingKey) -> Result<Vec<FrameRecord>, StrataError> {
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

fn refuse_signing_seed(dir: &Path) -> Result<(), StrataError> {
    if dir.join(KEY_FILE).exists() {
        return Err(StrataError::Corrupt(
            "replica refuses a directory that contains strata.key; the peer signing seed is not read"
                .into(),
        ));
    }
    Ok(())
}

fn pin_writer_key(dir: &Path, key: &VerifyingKey) -> Result<(), StrataError> {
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

fn durable_create(path: &Path, dir: &Path, bytes: &[u8]) -> Result<(), StrataError> {
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    file.write_all(bytes)?;
    sync::sync_file(&file, SyncPurpose::Segment)?;
    sync::sync_dir(dir)?;
    if fs::read(path)?.as_slice() != bytes {
        let _ = fs::remove_file(path);
        return Err(StrataError::Corrupt(
            "replica write did not read back".into(),
        ));
    }
    Ok(())
}

fn extend_file(path: &Path, offset: u64, bytes: &[u8]) -> Result<(), StrataError> {
    let mut file = OpenOptions::new().read(true).write(true).open(path)?;
    if file.seek(SeekFrom::End(0))? != offset {
        return Err(StrataError::Corrupt(
            "replica append offset is not the end of the segment".into(),
        ));
    }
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
}

fn truncate_to(path: &Path, len: u64) -> Result<(), StrataError> {
    let file = OpenOptions::new().write(true).open(path)?;
    file.set_len(len)?;
    sync::sync_file(&file, SyncPurpose::Segment)?;
    Ok(())
}
