//! Replica of a remote writer's segment chain verified under a pinned public key.

use std::fs;
use std::path::{Path, PathBuf};

use ed25519_dalek::VerifyingKey;

use crate::error::StrataError;
use crate::format::{
    self, Frame, FrameRecord, GENESIS_PREV_SEGMENT_HASH, HEADER_WIRE_SIZE, SEGMENT_MAGIC,
    SEGMENT_VERSION, SegmentHeader, SegmentTrailer, TRAILER_WIRE_SIZE, frame_hash, payload_blake3,
};
use crate::lockfile::DirLock;
use crate::log::{
    self, SeqAck, TailStop, list_segments, parse_header, scan_frames, segment_filename,
    write_head_state,
};

mod helpers;
mod sync;

pub use helpers::read_replica_frames;
pub use sync::ReplicaStep;

use helpers::{
    check_trailer, durable_create, extend_file, frames_on_disk, list_segments_or_empty_if_missing,
    pin_writer_key, read_frames_in, refuse_signing_seed, stop_of, truncate_to,
};

/// One writer's chain, verified under a pinned public key.
pub struct ReplicaLog {
    pub(super) dir: PathBuf,
    pub(super) verifying: VerifyingKey,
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

    pub(super) fn begin_segment_locked(&self, header: &SegmentHeader) -> Result<(), StrataError> {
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

    pub(super) fn append_frame_locked(&self, frame: &Frame) -> Result<SeqAck, StrataError> {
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
            if let Err(rb_err) = truncate_to(&path, before) {
                return Err(StrataError::Corrupt(format!(
                    "{err}; rollback truncate failed: {rb_err}"
                )));
            }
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

    pub(super) fn append_trailer_locked(
        &self,
        trailer: &SegmentTrailer,
    ) -> Result<(), StrataError> {
        self.append_trailer_wire_locked(trailer, None)
    }

    pub(super) fn append_trailer_wire_locked(
        &self,
        trailer: &SegmentTrailer,
        legacy_wire: Option<&[u8]>,
    ) -> Result<(), StrataError> {
        let (path, bytes) = self.active_unsealed()?;
        let header = parse_header(&bytes).ok_or_else(|| {
            StrataError::Corrupt("replica active segment header does not decode".into())
        })?;
        let (_, state) = scan_frames(&bytes, format::header_hash(&header));
        check_trailer(trailer, &state, &header, &self.verifying).map_err(|reason| {
            StrataError::Corrupt(format!("replica refused a trailer: {reason}"))
        })?;
        let wire = if let Some(raw) = legacy_wire {
            let legacy_len = TRAILER_WIRE_SIZE - crate::format::TRAILER_MAGIC.len();
            if raw.len() != legacy_len {
                return Err(StrataError::Corrupt(
                    "replica legacy trailer is not the fixed 104-byte wire size".into(),
                ));
            }
            raw.to_vec()
        } else {
            let serialized = borsh::to_vec(trailer).map_err(|err| {
                StrataError::Corrupt(format!("replica trailer does not serialize: {err}"))
            })?;
            if serialized.len() != TRAILER_WIRE_SIZE {
                return Err(StrataError::Corrupt(
                    "replica trailer is not the fixed wire size".into(),
                ));
            }
            serialized
        };
        let before = bytes.len() as u64;
        if let Err(err) = extend_file(&path, before, &wire) {
            if let Err(rb_err) = truncate_to(&path, before) {
                return Err(StrataError::Corrupt(format!(
                    "{err}; rollback truncate failed: {rb_err}"
                )));
            }
            return Err(err);
        }
        Ok(())
    }

    /// Verify `bytes` as a complete segment and persist it byte-for-byte.
    pub fn ingest_segment(&mut self, bytes: &[u8]) -> Result<u64, StrataError> {
        let _lock = DirLock::acquire(&self.dir)?;
        self.ingest_segment_locked(bytes)
    }

    pub(super) fn ingest_segment_locked(&self, bytes: &[u8]) -> Result<u64, StrataError> {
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
}
