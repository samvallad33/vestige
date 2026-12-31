use super::{
    ActiveHeadSig, DirLock, Frame, Group, HEAD_SIG, HEAD_STATE, HeadState, HeldDirLock, Inner,
    Instant, MAX_BATCH_FRAMES, MutexGuard, Path, PendingFrame, Seek, SeekFrom, SeqAck, SigningKey,
    Site, StrataError, SyncPurpose, Write, WriterState, cut_file_to, dir_lock_to_io, fail_stop_io,
    fail_stop_msg, format, fs, head_sig_tmp_name, head_state_tmp_name, io, is_storage_full,
    publish_staged, read_exact_at, stage_borsh, sync, sync_writer_with_disk,
};

impl Inner {
    #[allow(clippy::panic, reason = "fail-stop WAL abort when mutex poisoned")]
    pub(super) fn lock_tx(&self) -> MutexGuard<'_, HeldDirLock> {
        self.tx_lock.lock().unwrap_or_else(|p| {
            panic!("strata: tx lock poisoned after a fail-stop abort: {p}");
        })
    }

    pub(super) fn has_outer_tx_lock(&self) -> bool {
        let held = self.lock_tx();
        held.depth > 0 && held.owner == Some(std::thread::current().id())
    }

    pub(super) fn release_tx_lock(&self) {
        let mut held = self.lock_tx();
        if held.depth > 0 {
            held.depth -= 1;
            if held.depth == 0 {
                held.guard = None;
                held.owner = None;
            }
        }
    }

    #[allow(clippy::panic, reason = "fail-stop WAL abort when mutex poisoned")]
    pub(super) fn lock_group(&self) -> MutexGuard<'_, Group> {
        self.group.lock().unwrap_or_else(|p| {
            panic!("strata: group lock poisoned after a fail-stop abort: {p}");
        })
    }

    #[allow(clippy::panic, reason = "fail-stop WAL abort when mutex poisoned")]
    pub(super) fn lock_files(&self) -> MutexGuard<'_, WriterState> {
        self.files.lock().unwrap_or_else(|p| {
            panic!("strata: writer lock poisoned after a fail-stop abort: {p}");
        })
    }

    pub(super) fn refuse_queued(&self, g: &mut Group, err: &io::Error, next_seq: u64) {
        g.queued.clear();
        g.epoch += 1;
        g.next_seq = next_seq;
        g.refusal = Some((err.kind(), err.to_string()));
        g.flushing = false;
        self.cv.notify_all();
    }

    #[allow(clippy::panic, reason = "fail-stop WAL abort when mutex poisoned")]
    pub(super) fn wait_for_flush<'a>(&self, g: MutexGuard<'a, Group>) -> MutexGuard<'a, Group> {
        self.cv.wait(g).unwrap_or_else(|p| {
            panic!("strata: group lock poisoned after a fail-stop abort: {p}");
        })
    }

    #[allow(clippy::panic, reason = "fail-stop WAL abort when mutex poisoned")]
    pub(super) fn wait_until<'a>(
        &self,
        g: MutexGuard<'a, Group>,
        deadline: Instant,
    ) -> MutexGuard<'a, Group> {
        let timeout = deadline.saturating_duration_since(Instant::now());
        if timeout.is_zero() {
            return g;
        }
        self.cv
            .wait_timeout(g, timeout)
            .unwrap_or_else(|p| {
                panic!("strata: group lock poisoned after a fail-stop abort: {p}");
            })
            .0
    }

    pub(super) fn flush_one_batch<'a>(
        &'a self,
        mut g: MutexGuard<'a, Group>,
        poison_msg: &str,
        discard_on_refusal: &[u64],
    ) -> Result<MutexGuard<'a, Group>, io::Error> {
        let n = g.queued.len().min(MAX_BATCH_FRAMES);
        let batch: Vec<PendingFrame> = g.queued.drain(..n).collect();
        let failed_tickets: Vec<u64> = batch.iter().map(|p| p.ticket).collect();
        let watermark_before = g.last_acked_seq;
        drop(g);

        let outer_held = self.has_outer_tx_lock();
        let (result, tail_seq) = {
            let mut files = self.lock_files();
            let ephemeral_lock = if outer_held {
                Ok(None)
            } else {
                DirLock::acquire(&self.dir)
                    .map(Some)
                    .map_err(dir_lock_to_io)
            };
            match ephemeral_lock {
                Ok(_dir_guard) => {
                    let sync_res = sync_writer_with_disk(
                        &self.dir,
                        &self.signing,
                        self.seed.as_ref(),
                        &mut files,
                    )
                    .map_err(|e| io::Error::other(e.to_string()));
                    match sync_res {
                        Ok(disk_total) => {
                            let effective_wm = watermark_before.max(disk_total);
                            let result =
                                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                    commit_batch(
                                        &self.dir,
                                        &self.signing,
                                        &mut files,
                                        batch,
                                        effective_wm,
                                    )
                                }));
                            (result, files.frames_total + 1)
                        }
                        Err(e) => (Ok(Err(e)), files.frames_total + 1),
                    }
                }
                Err(lock_err) => (Ok(Err(lock_err)), files.frames_total + 1),
            }
        };

        match result {
            Ok(Ok(acks)) => {
                let mut g = self.lock_group();
                let last = acks.last().map_or(watermark_before, |(_, a)| a.seq);
                if last > g.last_acked_seq {
                    g.last_acked_seq = last;
                }
                let min_next = last.saturating_add(1).saturating_add(g.queued.len() as u64);
                if g.next_seq < min_next {
                    g.next_seq = min_next;
                }
                g.completed.extend(acks);
                Ok(g)
            }
            Ok(Err(refused)) => {
                let mut g = self.lock_group();
                self.refuse_queued(&mut g, &refused, tail_seq);
                if !discard_on_refusal.is_empty() {
                    g.completed.retain(|(ticket, _)| {
                        !(discard_on_refusal.contains(ticket) && failed_tickets.contains(ticket))
                    });
                }
                Err(refused)
            }
            Err(payload) => {
                let mut g = self.lock_group();
                g.flushing = false;
                g.poisoned = Some(poison_msg.to_string());
                self.cv.notify_all();
                std::panic::resume_unwind(payload);
            }
        }
    }
}

pub(super) struct WrittenFrame {
    pub(super) ticket: u64,
    pub(super) seq: u64,
    pub(super) offset: u64,
    pub(super) wire: Vec<u8>,
    pub(super) frame_hash: [u8; 32],
}

pub(super) struct WriterSnapshot {
    pub(super) offset: u64,
    pub(super) frame_count: u64,
    pub(super) frames_total: u64,
    pub(super) leaves_len: usize,
    pub(super) last_frame_hash: [u8; 32],
}

impl WriterSnapshot {
    pub(super) fn take(w: &WriterState) -> Self {
        WriterSnapshot {
            offset: w.offset,
            frame_count: w.frame_count,
            frames_total: w.frames_total,
            leaves_len: w.leaves.len(),
            last_frame_hash: w.last_frame_hash,
        }
    }

    pub(super) fn restore(&self, w: &mut WriterState, last_acked_seq: u64) {
        w.offset = self.offset;
        w.frame_count = self.frame_count;
        w.frames_total = self.frames_total;
        w.leaves.truncate(self.leaves_len);
        w.last_frame_hash = self.last_frame_hash;
        if let Err(e) = cut_file_to(&mut w.file, self.offset) {
            fail_stop_io(last_acked_seq, "rollback", &e);
        }
    }
}

pub(super) fn commit_batch(
    dir: &Path,
    signing: &SigningKey,
    w: &mut WriterState,
    batch: Vec<PendingFrame>,
    watermark_before: u64,
) -> Result<Vec<(u64, SeqAck)>, io::Error> {
    let snapshot = WriterSnapshot::take(w);
    let mut written: Vec<WrittenFrame> = Vec::with_capacity(batch.len());
    if let Err(e) = w.file.seek(SeekFrom::Start(w.offset)) {
        fail_stop_io(watermark_before, "seek", &e);
    }

    // WRITING
    for pf in batch {
        let payload_blake3 = format::payload_blake3(pf.kind, &pf.payload);
        let frame = Frame {
            kind: pf.kind,
            payload: pf.payload,
            payload_blake3,
            prev_frame_hash: w.last_frame_hash,
        };
        let wire = match borsh::to_vec(&frame) {
            Ok(b) => b,
            Err(e) => fail_stop_io(watermark_before, "serialize", &e),
        };
        if let Err(e) = sync::guard_space(Site::Frame).and_then(|()| w.file.write_all(&wire)) {
            if is_storage_full(&e) {
                snapshot.restore(w, watermark_before);
                return Err(e);
            }
            fail_stop_io(watermark_before, "write", &e);
        }
        let frame_hash = format::hash_slice(&wire);
        let offset = w.offset;
        w.offset += wire.len() as u64;
        w.frame_count += 1;
        w.frames_total += 1;
        let assigned_seq = w.frames_total;
        w.leaves.push(payload_blake3);
        w.last_frame_hash = frame_hash;
        written.push(WrittenFrame {
            ticket: pf.ticket,
            seq: assigned_seq,
            offset,
            wire,
            frame_hash,
        });
    }

    // SYNCING
    if let Err(e) = sync::sync_file(&w.file, SyncPurpose::Segment) {
        fail_stop_io(watermark_before, "sync", &e);
    }

    // VERIFYING
    let mut readback: Vec<u8> = Vec::new();
    for wr in &written {
        readback.clear();
        readback.resize(wr.wire.len(), 0);
        if let Err(e) = read_exact_at(&w.file, &mut readback, wr.offset) {
            fail_stop_io(watermark_before, "verify-pread", &e);
        }
        if readback != wr.wire {
            fail_stop_msg(
                watermark_before,
                "verify-bytes",
                &format!(
                    "readback differs from written bytes at seq {} offset {}",
                    wr.seq, wr.offset
                ),
            );
        }
        let (frame, used) = match format::parse_frame(&readback) {
            Ok(x) => x,
            Err(e) => fail_stop_io(watermark_before, "verify-parse", &e),
        };
        if used != wr.wire.len() {
            fail_stop_msg(
                watermark_before,
                "verify-length",
                &format!("frame decode length drift at seq {}", wr.seq),
            );
        }
        if frame.payload_blake3 != format::payload_blake3(frame.kind, &frame.payload) {
            fail_stop_msg(
                watermark_before,
                "verify-blake3",
                &format!("recomputed payload blake3 mismatch at seq {}", wr.seq),
            );
        }
    }

    // DURABLE
    let Some(last_written) = written.last() else {
        fail_stop_msg(
            watermark_before,
            "watermark",
            "empty batch in commit pipeline",
        );
    };
    let new_watermark = last_written.seq;
    let head_sig = ActiveHeadSig::sign(
        signing,
        w.segment_no,
        w.segment_id,
        w.frames_total,
        w.frame_count,
        w.last_frame_hash,
        format::merkle_root(&w.leaves),
    );
    let state_tmp = head_state_tmp_name();
    let sig_tmp = head_sig_tmp_name();
    let staged = stage_borsh(
        dir,
        &state_tmp,
        &HeadState {
            last_acked_seq: new_watermark,
        },
    )
    .and_then(|()| stage_borsh(dir, &sig_tmp, &head_sig));
    if let Err(e) = staged {
        let _ = fs::remove_file(dir.join(&state_tmp));
        let _ = fs::remove_file(dir.join(&sig_tmp));
        if is_storage_full(&e) {
            snapshot.restore(w, watermark_before);
            return Err(e);
        }
        fail_stop_io(watermark_before, "watermark", &e);
    }
    if let Err(e) = publish_staged(dir, &sig_tmp, HEAD_SIG) {
        let _ = fs::remove_file(dir.join(&state_tmp)); // SILENT-OK: best-effort tmp cleanup before fail-stop
        fail_stop_io(watermark_before, "head-sig", &e);
    }
    if let Err(e) = publish_staged(dir, &state_tmp, HEAD_STATE) {
        fail_stop_io(watermark_before, "watermark", &e);
    }

    Ok(written
        .into_iter()
        .map(|wr| {
            (
                wr.ticket,
                SeqAck {
                    seq: wr.seq,
                    frame_hash: wr.frame_hash,
                },
            )
        })
        .collect())
}

pub(super) fn take_completed(
    completed: &mut Vec<(u64, SeqAck)>,
    mine: &[u64],
) -> Option<Vec<SeqAck>> {
    if !mine
        .iter()
        .all(|t| completed.iter().any(|(done_t, _)| *done_t == *t))
    {
        return None;
    }
    let mut out = Vec::with_capacity(mine.len());
    for t in mine {
        if let Some(pos) = completed.iter().position(|(done_t, _)| *done_t == *t) {
            out.push(completed.remove(pos).1);
        }
    }
    Some(out)
}

pub(super) fn refusal_error(g: &Group) -> StrataError {
    match &g.refusal {
        Some((kind, msg)) => StrataError::Io(io::Error::new(*kind, msg.clone())),
        None => StrataError::Io(io::Error::from(io::ErrorKind::StorageFull)),
    }
}

#[allow(
    clippy::panic,
    reason = "fail-stop WAL abort when group commit is poisoned"
)]
pub(super) fn poisoned_panic(reason: &str, last_acked_seq: u64) -> ! {
    panic!(
        "strata fail-stop {{ op: group, errno: None, detail: {reason}, \
         last_acked_seq: {last_acked_seq} }} — deliberate abort; no retry, no fallback"
    )
}
