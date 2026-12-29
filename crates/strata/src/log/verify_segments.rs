use super::{
    FrameRecord, HeadInfo, LogReport, StrataError, StrataLog, TailReport, TailStop, TrailerCheck,
    WriterState, check_active_segment_on_disk, cut_file_to, format, fs, halt_err,
    halted_for_writes, list_segments, parse_header, read_active_head_sig, read_head_state,
    scan_frames, scan_frames_with, sync, validate_trailer, walk_segments,
};

impl StrataLog {
    pub(super) fn undo_seal_locked(
        &self,
        files: &mut WriterState,
        sealed_no: u32,
        trailer_at: u64,
        wm: u64,
    ) -> Result<(), StrataError> {
        let segs = list_segments(&self.inner.dir)?;
        if segs.last().map(|(no, _)| *no) != Some(sealed_no) {
            return Err(StrataError::Corrupt(format!(
                "a segment file follows segment {sealed_no:08}"
            )));
        }
        sync::sync_dir(&self.inner.dir)?;

        cut_file_to(&mut files.file, trailer_at)?;
        files.offset = trailer_at;
        check_active_segment_on_disk(files, wm)
    }

    /// Read frames with `seq >= from_seq`, oldest first, verifying every segment along the way.
    pub fn read_frames(&self, from_seq: u64) -> Result<Vec<FrameRecord>, StrataError> {
        let wm = self.inner.lock_group().last_acked_seq;
        let holding_lock = self.inner.has_outer_tx_lock();
        let mut out = Vec::new();
        let result = {
            let files = self.inner.lock_files();
            walk_segments(
                &self.inner.dir,
                &self.inner.signing,
                files.frames_total,
                wm,
                holding_lock,
                |record| {
                    if record.seq >= from_seq {
                        out.push(record);
                    }
                },
            )
        };
        if let Err(err) = &result {
            self.latch_halt(err);
        }
        result.map(|_| out)
    }

    /// Re-verify every segment from disk against this writer's state.
    pub fn verify_log(&self) -> Result<LogReport, StrataError> {
        let wm = self.inner.lock_group().last_acked_seq;
        let holding_lock = self.inner.has_outer_tx_lock();
        let result = {
            let files = self.inner.lock_files();
            let frames_total = files.frames_total;
            (|| {
                let report = walk_segments(
                    &self.inner.dir,
                    &self.inner.signing,
                    frames_total,
                    wm,
                    holding_lock,
                    |_| {},
                )?;
                if let Some(sig) = read_active_head_sig(&self.inner.dir)? {
                    let segs = list_segments(&self.inner.dir)?;
                    let Some((active_no, active_path)) = segs.last() else {
                        return Err(halt_err(
                            wm,
                            sig.segment_no,
                            0,
                            "head.sig: log has no segments",
                        ));
                    };
                    let bytes = fs::read(active_path)?;
                    let Some(header) = parse_header(&bytes) else {
                        return Err(halt_err(
                            wm,
                            *active_no,
                            0,
                            "head.sig verify: active segment header unreadable",
                        ));
                    };
                    let mut frame_hashes = Vec::new();
                    let (_, st) =
                        scan_frames_with(&bytes, format::header_hash(&header), |_, fh| {
                            frame_hashes.push(fh);
                        });
                    let prev_sealed = if segs.len() >= 2
                        && let Some((prev_no, prev_path)) = segs.get(segs.len() - 2)
                    {
                        let pbytes = fs::read(prev_path)?;
                        if let Some(pheader) = parse_header(&pbytes) {
                            let (_, pst) = scan_frames(&pbytes, format::header_hash(&pheader));
                            Some((
                                *prev_no,
                                pheader.segment_id,
                                pst.frame_count,
                                format::merkle_root(&pst.leaves),
                            ))
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    if let Err(msg) = sig.verify_active_tail(
                        &self.inner.signing.verifying_key(),
                        *active_no,
                        &header.segment_id,
                        &format::header_hash(&header),
                        report.frames,
                        st.frame_count,
                        &st.leaves,
                        &frame_hashes,
                        prev_sealed,
                    ) {
                        return Err(halt_err(wm, *active_no, 0, msg));
                    }
                }
                Ok(report)
            })()
        };
        if let Err(err) = &result {
            self.latch_halt(err);
        }
        result
    }

    /// Returns `Ok(())` while the log accepts writes, or the latched halt error.
    pub fn ensure_writable(&self) -> Result<(), StrataError> {
        self.inner
            .lock_group()
            .halted
            .as_ref()
            .map_or(Ok(()), |detail| Err(halted_for_writes(detail)))
    }

    pub(super) fn latch_halt(&self, err: &StrataError) {
        if let StrataError::Halt(detail) = err {
            let mut g = self.inner.lock_group();
            if g.halted.is_none() {
                g.halted = Some(detail.clone());
            }
        }
    }

    /// Advisory point-in-time head snapshot.
    pub fn head(&self) -> HeadInfo {
        let (next_seq, last_acked_seq) = {
            let g = self.inner.lock_group();
            (g.next_seq, g.last_acked_seq)
        };
        let f = self.inner.lock_files();
        let disk_wm = match read_head_state(&self.inner.dir) {
            Ok(Some(v)) => v,
            Ok(None) => 0,
            Err(err) => {
                self.latch_halt(&err);
                eprintln!("strata: failed to read head.state in head(): {err}");
                0
            }
        };
        let effective_total = f.frames_total.max(disk_wm);
        HeadInfo {
            last_acked_seq: last_acked_seq.max(disk_wm),
            next_seq: next_seq.max(effective_total.saturating_add(1)),
            segment_no: f.segment_no,
            segment_id: f.segment_id,
            prev_segment_hash: f.prev_segment_hash,
            frames_in_segment: f.frame_count,
            frames_total: effective_total,
            last_frame_hash: f.last_frame_hash,
        }
    }

    /// Re-verify the active segment's tail from disk without mutating files.
    pub fn verify_tail(&self) -> Result<TailReport, StrataError> {
        let result = self.verify_tail_inner();
        if let Err(err) = &result {
            self.latch_halt(err);
        }
        result
    }

    pub(super) fn verify_tail_inner(&self) -> Result<TailReport, StrataError> {
        let wm = self.inner.lock_group().last_acked_seq;
        let segs = list_segments(&self.inner.dir)?;
        let f = self.inner.lock_files();
        let (seg_no, seg_path) = segs
            .last()
            .cloned()
            .unwrap_or_else(|| (f.segment_no, f.path.clone()));
        let bytes = fs::read(&seg_path)?;
        let Some(header) = parse_header(&bytes) else {
            return Err(halt_err(wm, seg_no, 0, "verify_tail: header unreadable"));
        };
        let (stop, st) = scan_frames(&bytes, format::header_hash(&header));
        let disk_wm = read_head_state(&self.inner.dir)?.unwrap_or(0);
        let total = f.frames_total.max(disk_wm).max(st.frame_count);
        let first_seq = if st.frame_count == 0 {
            total
        } else {
            total.saturating_sub(st.frame_count) + 1
        };
        let last_seq = total;
        match stop {
            TailStop::Clean => Ok(TailReport {
                segment_no: seg_no,
                frames_verified: st.frame_count,
                first_seq,
                last_seq,
                last_frame_hash: st.last_frame_hash,
                trailer: None,
            }),
            TailStop::Trailer { trailer, offset } => {
                validate_trailer(&trailer, &st, &header, &self.inner.signing).map_err(
                    |reason| {
                        halt_err(
                            wm,
                            seg_no,
                            offset as u64,
                            format!("verify_tail: trailer: {reason}"),
                        )
                    },
                )?;
                Ok(TailReport {
                    segment_no: seg_no,
                    frames_verified: st.frame_count,
                    first_seq,
                    last_seq,
                    last_frame_hash: st.last_frame_hash,
                    trailer: Some(TrailerCheck {
                        frame_count: trailer.frame_count,
                        merkle_root: trailer.merkle_root,
                        signature_valid: true,
                    }),
                })
            }
            TailStop::Torn { offset, reason } => Err(halt_err(
                wm,
                seg_no,
                offset as u64,
                format!("verify_tail: {reason}"),
            )),
        }
    }
}
