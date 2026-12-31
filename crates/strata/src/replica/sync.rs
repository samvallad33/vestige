//! Paced and full-directory synchronization routines for [`ReplicaLog`].

use std::fs;
use std::path::{Path, PathBuf};

use crate::error::StrataError;
use crate::format;
use crate::lockfile::DirLock;
use crate::log::{TailStop, parse_header, scan_frames, scan_frames_with};

use super::ReplicaLog;
use super::helpers::{list_segments_or_empty_if_missing, seg_files, stop_of};

type ExtendStep = (u64, Option<(u64, [u8; 32])>, bool);

/// One paced replica step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplicaStep {
    pub frames_added: u64,
    pub last_ack: Option<(u64, [u8; 32])>,
    pub caught_up: bool,
}

impl ReplicaLog {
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
                self.extend_budget(&incoming, u64::MAX)?;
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
        if let TailStop::Trailer { trailer, offset } = stop {
            let sealed = match list_segments_or_empty_if_missing(&self.dir)?.last() {
                Some((_, path)) => {
                    let bytes = fs::read(path)?;
                    matches!(stop_of(&bytes), TailStop::Trailer { .. })
                }
                None => false,
            };
            if !sealed {
                let raw_tail = incoming.get(offset..);
                let legacy_len =
                    crate::format::TRAILER_WIRE_SIZE - crate::format::TRAILER_MAGIC.len();
                let legacy_wire = raw_tail.filter(|t| t.len() == legacy_len);
                self.append_trailer_wire_locked(&trailer, legacy_wire)?;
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
