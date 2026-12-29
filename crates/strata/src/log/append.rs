use super::{
    ActiveHeadSig, DirLock, GROUP_COMMIT_WINDOW, HEADER_WIRE_SIZE, Instant, MAX_BATCH_FRAMES,
    PendingFrame, SealInfo, Seek, SeekFrom, SegmentTrailer, SeqAck, Signer, Site, StrataError,
    StrataLog, SyncPurpose, TRAILER_MAGIC, Write, check_active_segment_on_disk, create_segment,
    cut_file_to, fail_stop_io, fail_stop_msg, format, halted_for_writes, is_storage_full,
    poisoned_panic, read_exact_at, refusal_error, sync, sync_writer_with_disk, take_completed,
    write_active_head_sig,
};

impl StrataLog {
    /// Append one frame; returns [`SeqAck`] after sync, verify, and watermark update.
    pub fn append(&self, kind: u8, payload: &[u8]) -> Result<SeqAck, StrataError> {
        self.append_batch(vec![(kind, payload.to_vec())])?
            .into_iter()
            .next()
            .ok_or_else(|| StrataError::Corrupt("append_batch returned empty ack vec".into()))
    }

    /// Group-commit batch append (chunked at [`MAX_BATCH_FRAMES`]).
    pub fn append_batch(&self, frames: Vec<(u8, Vec<u8>)>) -> Result<Vec<SeqAck>, StrataError> {
        if frames.is_empty() {
            return Ok(Vec::new());
        }
        let mut g = self.inner.lock_group();
        if let Some(ref detail) = g.halted {
            return Err(halted_for_writes(detail));
        }
        let my_epoch = g.epoch;
        let mut mine: Vec<u64> = Vec::with_capacity(frames.len());
        for (kind, payload) in frames {
            g.next_seq = g
                .next_seq
                .checked_add(1)
                .ok_or_else(|| StrataError::Corrupt("strata: sequence space exhausted".into()))?;
            let ticket = g.next_ticket;
            g.next_ticket = g
                .next_ticket
                .checked_add(1)
                .ok_or_else(|| StrataError::Corrupt("strata: ticket space exhausted".into()))?;
            g.queued.push(PendingFrame {
                ticket,
                kind,
                payload,
            });
            mine.push(ticket);
        }
        let mut leader = false;
        let mut first_round = true;
        loop {
            if !leader {
                if let Some(reason) = g.poisoned.clone() {
                    poisoned_panic(&reason, g.last_acked_seq);
                }
                if let Some(acks) = take_completed(&mut g.completed, &mine) {
                    return Ok(acks);
                }
                if g.epoch != my_epoch {
                    g.completed.retain(|(t, _)| !mine.contains(t));
                    return Err(refusal_error(&g));
                }
                if g.flushing {
                    g = self.inner.wait_for_flush(g);
                    continue;
                }
                leader = true;
                g.flushing = true;
                if first_round {
                    first_round = false;
                    if !self.inner.has_outer_tx_lock() {
                        let deadline = Instant::now() + GROUP_COMMIT_WINDOW;
                        while g.queued.len() < MAX_BATCH_FRAMES && Instant::now() < deadline {
                            g = self.inner.wait_until(g, deadline);
                        }
                    }
                }
            }
            if g.queued.is_empty() {
                if let Some(acks) = take_completed(&mut g.completed, &mine) {
                    g.flushing = false;
                    self.inner.cv.notify_all();
                    return Ok(acks);
                }
                fail_stop_msg(
                    g.last_acked_seq,
                    "invariant",
                    "no queued frames but pending appends are unacked",
                );
            }
            g = self.inner.flush_one_batch(
                g,
                "commit batch failed (see the sibling fail-stop panic)",
                &mine,
            )?;
            if let Some(acks) = take_completed(&mut g.completed, &mine) {
                g.flushing = false;
                self.inner.cv.notify_all();
                return Ok(acks);
            }
        }
    }

    /// Seal the active segment with a signed trailer and roll a fresh chained segment.
    pub fn seal(&self) -> Result<SealInfo, StrataError> {
        let mut g = self.inner.lock_group();
        if let Some(reason) = g.poisoned.clone() {
            poisoned_panic(&reason, g.last_acked_seq);
        }
        if let Some(ref detail) = g.halted {
            return Err(halted_for_writes(detail));
        }
        while g.flushing {
            g = self.inner.wait_for_flush(g);
        }
        g.flushing = true;
        while !g.queued.is_empty() {
            g = self.inner.flush_one_batch(
                g,
                "seal flush failed (see the sibling fail-stop panic)",
                &[],
            )?;
        }
        let mut wm = g.last_acked_seq;
        drop(g);

        let release_flushing = || {
            let mut g = self.inner.lock_group();
            g.flushing = false;
            self.inner.cv.notify_all();
        };

        let outer_held = self.inner.has_outer_tx_lock();
        let mut files = self.inner.lock_files();
        let _ephemeral_lock = if outer_held {
            None
        } else {
            match DirLock::acquire(&self.inner.dir) {
                Ok(dl) => Some(dl),
                Err(err) => {
                    drop(files);
                    release_flushing();
                    return Err(err);
                }
            }
        };
        match sync_writer_with_disk(
            &self.inner.dir,
            &self.inner.signing,
            self.inner.seed.as_ref(),
            &mut files,
        ) {
            Ok(disk_total) => {
                wm = wm.max(disk_total);
            }
            Err(err) => {
                drop(files);
                self.latch_halt(&err);
                release_flushing();
                return Err(err);
            }
        }
        if let Err(err) = check_active_segment_on_disk(&files, wm) {
            drop(files);
            self.latch_halt(&err);
            release_flushing();
            return Err(err);
        }
        let merkle = format::merkle_root(&files.leaves);
        let msg = format::signature_message(&files.segment_id, &files.prev_segment_hash, &merkle);
        let trailer = SegmentTrailer {
            magic: TRAILER_MAGIC,
            frame_count: files.frame_count,
            merkle_root: merkle,
            signature: self.inner.signing.sign(&msg).to_bytes(),
        };
        let wire = match borsh::to_vec(&trailer) {
            Ok(wire) => wire,
            Err(err) => {
                drop(files);
                release_flushing();
                return Err(err.into());
            }
        };
        let trailer_at = files.offset;
        if let Err(e) = files.file.seek(SeekFrom::Start(trailer_at)) {
            fail_stop_io(wm, "seal-seek", &e);
        }
        if let Err(e) = sync::guard_space(Site::Trailer).and_then(|()| files.file.write_all(&wire))
        {
            if is_storage_full(&e) {
                if let Err(cut_err) = cut_file_to(&mut files.file, trailer_at) {
                    fail_stop_io(wm, "seal-rollback", &cut_err);
                }
                drop(files);
                release_flushing();
                return Err(e.into());
            }
            fail_stop_io(wm, "seal-write", &e);
        }
        if let Err(e) = sync::sync_file(&files.file, SyncPurpose::Segment) {
            fail_stop_io(wm, "seal-sync", &e);
        }
        let mut readback = vec![0u8; wire.len()];
        if let Err(e) = read_exact_at(&files.file, &mut readback, trailer_at) {
            fail_stop_io(wm, "seal-verify", &e);
        }
        if readback != wire {
            fail_stop_msg(
                wm,
                "seal-verify",
                "trailer readback differs from written bytes",
            );
        }
        files.offset += wire.len() as u64;
        let segment_hash: [u8; 32] = {
            let mut hasher = blake3::Hasher::new();
            let mut buf = vec![0u8; 64 * 1024].into_boxed_slice();
            let mut pos = 0u64;
            while pos < files.offset {
                let to_read = usize::try_from(files.offset - pos)
                    .unwrap_or(usize::MAX)
                    .min(buf.len());
                let Some(chunk) = buf.get_mut(..to_read) else {
                    break;
                };
                if let Err(e) = read_exact_at(&files.file, chunk, pos) {
                    fail_stop_io(wm, "seal-hash", &e);
                }
                hasher.update(chunk);
                pos += to_read as u64;
            }
            hasher.finalize().into()
        };

        let sealed_no = files.segment_no;
        let sealed_id = files.segment_id;
        let frame_count = files.frame_count;

        let Some(next_no) = sealed_no.checked_add(1) else {
            drop(files);
            let mut g = self.inner.lock_group();
            g.flushing = false;
            self.inner.cv.notify_all();
            return Err(StrataError::Corrupt(
                "segment number u32 overflow during seal".into(),
            ));
        };

        let (path, header, file) = match create_segment(
            &self.inner.dir,
            next_no,
            segment_hash,
            self.inner.seed.as_ref(),
        ) {
            Ok(created) => created,
            Err(err) => {
                let still_sealed: Option<String> = if err.is_storage_full() {
                    self.undo_seal_locked(&mut files, sealed_no, trailer_at, wm)
                        .err()
                        .map(|undo_err| format!(" (the seal could not be undone: {undo_err})"))
                } else {
                    Some(String::new())
                };
                drop(files);
                let mut g = self.inner.lock_group();
                g.flushing = false;
                if let Some(why) = still_sealed {
                    g.poisoned = Some(format!(
                        "seal could not create the next segment: {err}{why}"
                    ));
                }
                self.inner.cv.notify_all();
                return Err(err);
            }
        };
        files.file = file;
        files.path = path;
        files.segment_no = next_no;
        files.segment_id = header.segment_id;
        files.prev_segment_hash = segment_hash;
        files.offset = HEADER_WIRE_SIZE as u64;
        files.frame_count = 0;
        files.last_frame_hash = format::header_hash(&header);
        files.leaves = Vec::new();
        let rolled_sig = ActiveHeadSig::sign(
            &self.inner.signing,
            files.segment_no,
            files.segment_id,
            files.frames_total,
            0,
            files.last_frame_hash,
            format::merkle_root(&[]),
        );
        let sig_res = write_active_head_sig(&self.inner.dir, &rolled_sig);
        drop(files);

        release_flushing();
        sig_res?;
        Ok(SealInfo {
            sealed_segment_no: sealed_no,
            segment_id: sealed_id,
            frame_count,
            merkle_root: merkle,
            segment_hash,
        })
    }
}
