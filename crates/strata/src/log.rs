//! Log engine: lock-free open/reads, per-batch locked fail-stop group-commit pipeline,
//! multi-process WAL catch-up, sealing, and verification.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use borsh::{BorshDeserialize, BorshSerialize};
use ed25519_dalek::{Signature, Signer, SigningKey, Verifier};

use crate::error::{HaltDetail, StrataError};
use crate::format::{
    self, Frame, FrameRecord, GENESIS_PREV_SEGMENT_HASH, HEADER_WIRE_SIZE, SEGMENT_MAGIC,
    SEGMENT_VERSION, SegmentHeader, SegmentTrailer, TRAILER_MAGIC, TRAILER_WIRE_SIZE,
};
use crate::lockfile::DirLock;
use crate::sync::{self, Site, SyncPurpose};

/// Maximum frames sharing one sync (group-commit upper bound).
pub const MAX_BATCH_FRAMES: usize = 64;
/// Group-commit coalescing window, in milliseconds.
pub const GROUP_COMMIT_WINDOW_MS: u64 = 2;
const GROUP_COMMIT_WINDOW: Duration = Duration::from_millis(GROUP_COMMIT_WINDOW_MS);

const KEY_FILE: &str = "strata.key";
const WRITER_PUB: &str = "writer.pub";
const HEAD_STATE: &str = "head.state";
const HEAD_SIG: &str = "head.sig";

/// Domain separator for [`ActiveHeadSig`] Ed25519 signatures over the unsealed active segment.
pub const ACTIVE_HEAD_SIG_DOMAIN: &[u8] = b"vestige.strata.active-head.v1\0";

/// Ed25519 signature over the current unsealed active segment head (`head.sig`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct ActiveHeadSig {
    pub segment_no: u32,
    pub segment_id: [u8; 16],
    pub total_seq: u64,
    pub segment_frame_count: u64,
    pub last_frame_hash: [u8; 32],
    pub merkle_root: [u8; 32],
    pub signature: [u8; 64],
}

impl ActiveHeadSig {
    /// Canonical signing transcript for the active segment head.
    pub fn signing_message(
        segment_no: u32,
        segment_id: &[u8; 16],
        total_seq: u64,
        segment_frame_count: u64,
        last_frame_hash: &[u8; 32],
        merkle_root: &[u8; 32],
    ) -> Vec<u8> {
        let mut msg = Vec::with_capacity(ACTIVE_HEAD_SIG_DOMAIN.len() + 92);
        msg.extend_from_slice(ACTIVE_HEAD_SIG_DOMAIN);
        msg.extend_from_slice(&segment_no.to_le_bytes());
        msg.extend_from_slice(segment_id);
        msg.extend_from_slice(&total_seq.to_le_bytes());
        msg.extend_from_slice(&segment_frame_count.to_le_bytes());
        msg.extend_from_slice(last_frame_hash);
        msg.extend_from_slice(merkle_root);
        msg
    }

    pub fn sign(
        signing: &SigningKey,
        segment_no: u32,
        segment_id: [u8; 16],
        total_seq: u64,
        segment_frame_count: u64,
        last_frame_hash: [u8; 32],
        merkle_root: [u8; 32],
    ) -> Self {
        let msg = Self::signing_message(
            segment_no,
            &segment_id,
            total_seq,
            segment_frame_count,
            &last_frame_hash,
            &merkle_root,
        );
        Self {
            segment_no,
            segment_id,
            total_seq,
            segment_frame_count,
            last_frame_hash,
            merkle_root,
            signature: signing.sign(&msg).to_bytes(),
        }
    }

    pub fn verify_strict(&self, verifying: &ed25519_dalek::VerifyingKey) -> bool {
        let sig = Signature::from_bytes(&self.signature);
        let msg = Self::signing_message(
            self.segment_no,
            &self.segment_id,
            self.total_seq,
            self.segment_frame_count,
            &self.last_frame_hash,
            &self.merkle_root,
        );
        verifying.verify_strict(&msg, &sig).is_ok()
    }

    /// Verify `head.sig` against an active segment's scanned frames (`0..=MAX_BATCH_FRAMES` delta).
    #[allow(
        clippy::too_many_arguments,
        reason = "active segment header and scanned tail invariants verified atomically"
    )]
    pub fn verify_active_tail(
        &self,
        verifying: &ed25519_dalek::VerifyingKey,
        active_no: u32,
        active_id: &[u8; 16],
        active_header_hash: &[u8; 32],
        total_frames: u64,
        active_frame_count: u64,
        active_leaves: &[[u8; 32]],
        active_frame_hashes: &[[u8; 32]],
        prev_sealed: Option<(u32, [u8; 16], u64, [u8; 32])>,
    ) -> Result<(), String> {
        if !self.verify_strict(verifying) {
            return Err("head.sig: Ed25519 signature does not match strata.key".into());
        }
        let mismatch = |op: &str| {
            format!(
                "head.sig mismatch on active segment {active_no}: signed (seg={}, seq={}, frames={}) {op} on-disk (seg={active_no}, seq={total_frames}, frames={active_frame_count})",
                self.segment_no, self.total_seq, self.segment_frame_count,
            )
        };
        if self.segment_no == active_no {
            if &self.segment_id != active_id {
                return Err(format!(
                    "head.sig mismatch on active segment {active_no}: signed segment_id differs from on-disk header"
                ));
            }
            if active_frame_count < self.segment_frame_count || total_frames < self.total_seq {
                return Err(mismatch("exceeds"));
            }
            let seg_delta = active_frame_count - self.segment_frame_count;
            let total_delta = total_frames - self.total_seq;
            if seg_delta != total_delta || seg_delta > MAX_BATCH_FRAMES as u64 {
                return Err(mismatch("!="));
            }
            let signed_n = usize::try_from(self.segment_frame_count)
                .map_err(|_| "head.sig segment_frame_count overflows usize".to_string())?;
            let prefix_leaves = active_leaves
                .get(..signed_n)
                .ok_or_else(|| "head.sig prefix leaves out of bounds".to_string())?;
            let expected_hash = if signed_n == 0 {
                *active_header_hash
            } else {
                active_frame_hashes
                    .get(signed_n - 1)
                    .copied()
                    .ok_or_else(|| "head.sig prefix frame_hashes out of bounds".to_string())?
            };
            if self.last_frame_hash != expected_hash
                || self.merkle_root != format::merkle_root(prefix_leaves)
            {
                return Err(format!(
                    "head.sig mismatch on active segment {active_no}: signed digest/merkle root does not match committed prefix of {signed_n} frame(s)"
                ));
            }
            return Ok(());
        }
        if self.segment_no.saturating_add(1) == active_no
            && let Some((prev_no, prev_id, prev_frames, prev_root)) = prev_sealed
        {
            let total_delta = total_frames.checked_sub(self.total_seq).ok_or_else(|| {
                format!(
                    "head.sig mismatch after segment roll to {active_no}: signed seq {} exceeds on-disk {total_frames}",
                    self.total_seq
                )
            })?;
            if prev_no == self.segment_no
                && prev_id == self.segment_id
                && prev_frames == self.segment_frame_count
                && prev_root == self.merkle_root
                && active_frame_count == total_delta
                && total_delta <= MAX_BATCH_FRAMES as u64
            {
                return Ok(());
            }
        }
        Err(mismatch("!="))
    }
}

fn head_state_tmp_name() -> String {
    format!("head.state.{}.tmp", std::process::id())
}

fn head_sig_tmp_name() -> String {
    format!("head.sig.{}.tmp", std::process::id())
}

fn read_borsh_opt<T: BorshDeserialize>(dir: &Path, name: &str) -> Result<Option<T>, StrataError> {
    match fs::read(dir.join(name)) {
        Ok(b) => borsh::from_slice(&b)
            .map(Some)
            .map_err(|e| StrataError::Corrupt(format!("{name}: {e}"))),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}

fn stage_borsh<T: BorshSerialize>(dir: &Path, tmp_name: &str, value: &T) -> io::Result<()> {
    let tmp = dir.join(tmp_name);
    let staged = (|| {
        sync::guard_space(Site::HeadState)?;
        let mut f = File::create(&tmp)?;
        f.write_all(&borsh::to_vec(value)?)?;
        sync::sync_file(&f, SyncPurpose::Metadata)
    })();
    if staged.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    staged
}

fn publish_staged(dir: &Path, tmp_name: &str, live_name: &str) -> io::Result<()> {
    let src = dir.join(tmp_name);
    let dst = dir.join(live_name);
    #[cfg(windows)]
    {
        let mut delay_ms = 2u64;
        for attempt in 0..24u8 {
            match fs::rename(&src, &dst) {
                Ok(()) => return sync::sync_dir(dir),
                Err(err)
                    if attempt < 23
                        && (err.kind() == io::ErrorKind::PermissionDenied
                            || matches!(err.raw_os_error(), Some(5 | 32 | 33))) =>
                {
                    std::thread::sleep(Duration::from_millis(delay_ms));
                    delay_ms = (delay_ms * 2).min(50);
                }
                Err(err) => return Err(err),
            }
        }
    }
    #[cfg(not(windows))]
    {
        fs::rename(&src, &dst)?;
    }
    sync::sync_dir(dir)
}

/// Read the active segment head signature `head.sig`, or `None` if absent.
pub fn read_active_head_sig(dir: &Path) -> Result<Option<ActiveHeadSig>, StrataError> {
    read_borsh_opt(dir, HEAD_SIG)
}

fn write_active_head_sig(dir: &Path, sig: &ActiveHeadSig) -> io::Result<()> {
    let tmp = head_sig_tmp_name();
    stage_borsh(dir, &tmp, sig)?;
    publish_staged(dir, &tmp, HEAD_SIG)
}

#[derive(BorshSerialize, BorshDeserialize)]
struct HeadState {
    last_acked_seq: u64,
}

/// Read the recorded acked watermark in `dir`, or `None` when `head.state` is absent.
pub fn read_head_state(dir: &Path) -> Result<Option<u64>, StrataError> {
    Ok(read_borsh_opt::<HeadState>(dir, HEAD_STATE)?.map(|s| s.last_acked_seq))
}

pub(crate) fn write_head_state(dir: &Path, seq: u64) -> io::Result<()> {
    let tmp = head_state_tmp_name();
    stage_borsh(
        dir,
        &tmp,
        &HeadState {
            last_acked_seq: seq,
        },
    )?;
    publish_staged(dir, &tmp, HEAD_STATE)
}

/// Acknowledgement for one durably committed frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SeqAck {
    pub seq: u64,
    pub frame_hash: [u8; 32],
}

/// Point-in-time snapshot of log state (advisory; never holds both locks).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeadInfo {
    pub last_acked_seq: u64,
    pub next_seq: u64,
    pub segment_no: u32,
    pub segment_id: [u8; 16],
    pub prev_segment_hash: [u8; 32],
    pub frames_in_segment: u64,
    pub frames_total: u64,
    pub last_frame_hash: [u8; 32],
}

/// Result of sealing the active segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SealInfo {
    pub sealed_segment_no: u32,
    pub segment_id: [u8; 16],
    pub frame_count: u64,
    pub merkle_root: [u8; 32],
    pub segment_hash: [u8; 32],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrailerCheck {
    pub frame_count: u64,
    pub merkle_root: [u8; 32],
    pub signature_valid: bool,
}

/// Result of [`StrataLog::verify_tail`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TailReport {
    pub segment_no: u32,
    pub frames_verified: u64,
    pub first_seq: u64,
    pub last_seq: u64,
    pub last_frame_hash: [u8; 32],
    pub trailer: Option<TrailerCheck>,
}

/// Result of [`StrataLog::verify_log`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LogReport {
    pub segments: u32,
    pub sealed_segments: u32,
    pub frames: u64,
}

#[derive(Clone)]
pub struct StrataLog {
    inner: Arc<Inner>,
}

impl std::fmt::Debug for StrataLog {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StrataLog")
            .field("dir", &self.inner.dir.display().to_string())
            .finish_non_exhaustive()
    }
}

#[derive(Default)]
struct HeldDirLock {
    guard: Option<DirLock>,
    depth: usize,
}

/// Re-entrant transaction scope holding `strata.lock` on [`StrataLog`] across a store mutation.
pub(crate) struct LogExclusiveGuard(StrataLog);

impl Drop for LogExclusiveGuard {
    fn drop(&mut self) {
        self.0.inner.release_tx_lock();
    }
}

struct Inner {
    dir: PathBuf,
    signing: SigningKey,
    seed: Option<[u8; 32]>,
    tx_lock: Mutex<HeldDirLock>,
    files: Mutex<WriterState>,
    group: Mutex<Group>,
    cv: Condvar,
}

fn dir_lock_to_io(err: StrataError) -> io::Error {
    match err {
        StrataError::Io(e) => e,
        other => io::Error::new(io::ErrorKind::WouldBlock, other.to_string()),
    }
}

impl Inner {
    #[allow(clippy::panic, reason = "fail-stop WAL abort when mutex poisoned")]
    fn lock_tx(&self) -> MutexGuard<'_, HeldDirLock> {
        self.tx_lock.lock().unwrap_or_else(|p| {
            panic!("strata: tx lock poisoned after a fail-stop abort: {p}");
        })
    }

    fn has_outer_tx_lock(&self) -> bool {
        self.lock_tx().depth > 0
    }

    fn release_tx_lock(&self) {
        let mut held = self.lock_tx();
        if held.depth > 0 {
            held.depth -= 1;
            if held.depth == 0 {
                held.guard = None;
            }
        }
    }

    #[allow(clippy::panic, reason = "fail-stop WAL abort when mutex poisoned")]
    fn lock_group(&self) -> MutexGuard<'_, Group> {
        self.group.lock().unwrap_or_else(|p| {
            panic!("strata: group lock poisoned after a fail-stop abort: {p}");
        })
    }

    #[allow(clippy::panic, reason = "fail-stop WAL abort when mutex poisoned")]
    fn lock_files(&self) -> MutexGuard<'_, WriterState> {
        self.files.lock().unwrap_or_else(|p| {
            panic!("strata: writer lock poisoned after a fail-stop abort: {p}");
        })
    }

    fn refuse_queued(&self, g: &mut Group, err: &io::Error, next_seq: u64) {
        g.queued.clear();
        g.epoch += 1;
        g.next_seq = next_seq;
        g.refusal = Some((err.kind(), err.to_string()));
        g.flushing = false;
        self.cv.notify_all();
    }

    #[allow(clippy::panic, reason = "fail-stop WAL abort when mutex poisoned")]
    fn wait_for_flush<'a>(&self, g: MutexGuard<'a, Group>) -> MutexGuard<'a, Group> {
        self.cv.wait(g).unwrap_or_else(|p| {
            panic!("strata: group lock poisoned after a fail-stop abort: {p}");
        })
    }

    #[allow(clippy::panic, reason = "fail-stop WAL abort when mutex poisoned")]
    fn wait_until<'a>(&self, g: MutexGuard<'a, Group>, deadline: Instant) -> MutexGuard<'a, Group> {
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

    fn flush_one_batch<'a>(
        &'a self,
        mut g: MutexGuard<'a, Group>,
        poison_msg: &str,
        discard_on_refusal: &[u64],
    ) -> Result<MutexGuard<'a, Group>, io::Error> {
        let n = g.queued.len().min(MAX_BATCH_FRAMES);
        let batch: Vec<PendingFrame> = g.queued.drain(..n).collect();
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
                    g.completed
                        .retain(|(ticket, _)| !discard_on_refusal.contains(ticket));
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

struct Group {
    next_seq: u64,
    next_ticket: u64,
    last_acked_seq: u64,
    queued: Vec<PendingFrame>,
    completed: Vec<(u64, SeqAck)>,
    flushing: bool,
    poisoned: Option<String>,
    halted: Option<HaltDetail>,
    epoch: u64,
    refusal: Option<(io::ErrorKind, String)>,
}

struct PendingFrame {
    ticket: u64,
    kind: u8,
    payload: Vec<u8>,
}

struct WriterState {
    file: File,
    path: PathBuf,
    segment_no: u32,
    segment_id: [u8; 16],
    prev_segment_hash: [u8; 32],
    offset: u64,
    frame_count: u64,
    last_frame_hash: [u8; 32],
    leaves: Vec<[u8; 32]>,
    frames_total: u64,
}

#[allow(
    clippy::panic,
    reason = "fail-stop WAL abort on unrecoverable commit error"
)]
fn fail_stop_io(last_acked_seq: u64, op: &str, err: &io::Error) -> ! {
    panic!(
        "strata fail-stop {{ op: {op}, errno: {:?}, detail: {err}, last_acked_seq: {last_acked_seq} }} \
         — deliberate abort; no retry, no fallback",
        err.raw_os_error()
    )
}

#[allow(
    clippy::panic,
    reason = "fail-stop WAL abort on unrecoverable commit error"
)]
fn fail_stop_msg(last_acked_seq: u64, op: &str, detail: &str) -> ! {
    panic!(
        "strata fail-stop {{ op: {op}, errno: None, detail: {detail}, last_acked_seq: {last_acked_seq} }} \
         — deliberate abort; no retry, no fallback"
    )
}

fn halt_err(
    last_acked_seq: u64,
    segment: u32,
    offset: u64,
    reason: impl Into<String>,
) -> StrataError {
    StrataError::Halt(HaltDetail {
        last_acked_seq,
        segment,
        offset,
        reason: reason.into(),
    })
}

fn fill_random(buf: &mut [u8]) -> io::Result<()> {
    getrandom::fill(buf).map_err(|e| io::Error::other(e.to_string()))
}

fn cut_file_to(file: &mut File, len: u64) -> io::Result<()> {
    file.set_len(len)?;
    file.seek(SeekFrom::Start(len))?;
    sync::sync_file(file, SyncPurpose::Segment)
}

fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(buf, offset)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut handle: &File = file;
        let resume = handle.stream_position()?;
        let mut done = 0usize;
        let read = loop {
            let Some(tail) = buf.get_mut(done..) else {
                break Ok(());
            };
            if tail.is_empty() {
                break Ok(());
            }
            match file.seek_read(tail, offset + done as u64) {
                Ok(0) => {
                    break Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "positioned read reached the end of the segment",
                    ));
                }
                Ok(n) => done += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => break Err(e),
            }
        };
        handle.seek(SeekFrom::Start(resume))?;
        read
    }
    #[cfg(not(any(unix, windows)))]
    {
        use std::io::Read;
        let mut handle: &File = file;
        let resume = handle.stream_position()?;
        handle.seek(SeekFrom::Start(offset))?;
        let read = handle.read_exact(buf);
        handle.seek(SeekFrom::Start(resume))?;
        read
    }
}

fn existing_log_has_writes(dir: &Path) -> Result<bool, StrataError> {
    if !dir.exists() {
        return Ok(false);
    }
    for (_, path) in list_segments(dir)? {
        if fs::metadata(&path)?.len() > HEADER_WIRE_SIZE as u64 {
            return Ok(true);
        }
    }
    Ok(false)
}

fn ensure_writer_pub_on_disk(dir: &Path, signing: &SigningKey) -> io::Result<()> {
    let pub_path = dir.join(WRITER_PUB);
    let pk_bytes = signing.verifying_key().to_bytes();
    if pub_path.exists() {
        return Ok(());
    }
    let tmp = dir.join(format!("{WRITER_PUB}.{}.tmp", std::process::id()));
    let mut f = File::create(&tmp)?;
    f.write_all(&pk_bytes)?;
    sync::sync_file(&f, SyncPurpose::Metadata)?;
    drop(f);
    fs::rename(&tmp, &pub_path)?;
    sync::sync_dir(dir)
}

fn load_or_create_key(
    dir: &Path,
    log_seed: Option<&[u8; 32]>,
    holding_lock: bool,
) -> Result<SigningKey, StrataError> {
    let path = dir.join(KEY_FILE);
    if path.exists() {
        let seed: [u8; 32] = fs::read(&path)?
            .try_into()
            .map_err(|_| StrataError::Corrupt(format!("{KEY_FILE} is not 32 bytes")))?;
        let sk = SigningKey::from_bytes(&seed);
        if holding_lock && !dir.join(WRITER_PUB).exists() {
            let _ = ensure_writer_pub_on_disk(dir, &sk);
        }
        return Ok(sk);
    }
    if existing_log_has_writes(dir)? {
        return Err(StrataError::Corrupt(
            "signing key missing for an existing log; refusing to mint a new key".into(),
        ));
    }
    let mut seed = [0u8; 32];
    match log_seed {
        Some(s) => seed.copy_from_slice(s),
        None => fill_random(&mut seed)?,
    }
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut f = opts.open(&path)?;
    let sk = SigningKey::from_bytes(&seed);
    let written = sync::guard_space(Site::Key)
        .and_then(|()| f.write_all(&seed))
        .and_then(|()| sync::sync_file(&f, SyncPurpose::Metadata))
        .and_then(|()| ensure_writer_pub_on_disk(dir, &sk));
    if let Err(e) = written {
        drop(f);
        let _ = fs::remove_file(&path);
        let _ = fs::remove_file(dir.join(WRITER_PUB));
        return Err(e.into());
    }
    Ok(sk)
}

pub(crate) fn is_storage_full(e: &io::Error) -> bool {
    matches!(
        e.kind(),
        io::ErrorKind::StorageFull | io::ErrorKind::QuotaExceeded
    )
}

pub(crate) fn segment_filename(no: u32, id: &[u8; 16]) -> String {
    use std::fmt::Write;
    let mut hex = String::with_capacity(32);
    for b in id {
        let _ = write!(hex, "{b:02x}");
    }
    format!("{no:08}-{hex}.seg")
}

/// All `NNNNNNNN-<uuid>.seg` files, sorted by number, numbering validated dense.
pub(crate) fn list_segments(dir: &Path) -> Result<Vec<(u32, PathBuf)>, StrataError> {
    let mut out = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let raw_name = entry.file_name();
        let name = raw_name.to_string_lossy();
        if name.starts_with('.') {
            continue;
        }
        let Some(stem) = name.strip_suffix(".seg") else {
            continue;
        };
        let (num, hex) = stem
            .split_once('-')
            .ok_or_else(|| StrataError::Corrupt(format!("bad segment name: {name}")))?;
        if num.len() != 8
            || !num.bytes().all(|b| b.is_ascii_digit())
            || hex.len() != 32
            || !hex.bytes().all(|b| b.is_ascii_hexdigit())
        {
            return Err(StrataError::Corrupt(format!("bad segment name: {name}")));
        }
        let no: u32 = num
            .parse()
            .map_err(|_| StrataError::Corrupt(format!("segment number out of range: {name}")))?;
        out.push((no, entry.path()));
    }
    out.sort_by_key(|(no, _)| *no);
    for (i, (no, _)) in out.iter().enumerate() {
        if usize::try_from(*no).ok() != Some(i) {
            return Err(StrataError::Corrupt(format!(
                "segment numbering not dense: expected {i:08}, found {no:08}"
            )));
        }
    }
    Ok(out)
}

fn seeded_segment_id(seed: &[u8; 32], no: u32) -> [u8; 16] {
    let hash = blake3::Hasher::new_derive_key("vestige strata segment id v1")
        .update(seed)
        .update(&no.to_be_bytes())
        .finalize();
    let mut id = [0u8; 16];
    if let Some(prefix) = hash.as_bytes().get(..16) {
        id.copy_from_slice(prefix);
    }
    id
}

fn create_segment(
    dir: &Path,
    no: u32,
    prev_segment_hash: [u8; 32],
    seed: Option<&[u8; 32]>,
) -> Result<(PathBuf, SegmentHeader, File), StrataError> {
    let id = if let Some(seed) = seed {
        seeded_segment_id(seed, no)
    } else {
        let mut id = [0u8; 16];
        fill_random(&mut id)?;
        id
    };
    let header = SegmentHeader {
        magic: SEGMENT_MAGIC,
        version: SEGMENT_VERSION,
        segment_id: id,
        prev_segment_hash,
    };
    let path = dir.join(segment_filename(no, &id));
    let mut f = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&path)?;
    let wire = borsh::to_vec(&header)?;
    let written = sync::guard_space(Site::SegmentHeader)
        .and_then(|()| f.write_all(&wire))
        .and_then(|()| sync::sync_file(&f, SyncPurpose::Segment))
        .and_then(|()| sync::sync_dir(dir));
    if let Err(e) = written {
        drop(f);
        let _ = fs::remove_file(&path);
        return Err(e.into());
    }
    Ok((path, header, f))
}

fn truncate_segment(path: &Path, len: u64) -> Result<(), StrataError> {
    let f = OpenOptions::new().read(true).write(true).open(path)?;
    f.set_len(len)?;
    sync::sync_file(&f, SyncPurpose::Segment)?;
    Ok(())
}

pub(crate) fn parse_header(bytes: &[u8]) -> Option<SegmentHeader> {
    let h: SegmentHeader = borsh::from_slice(bytes.get(..HEADER_WIRE_SIZE)?).ok()?;
    (h.magic == SEGMENT_MAGIC && h.version == SEGMENT_VERSION).then_some(h)
}

pub(crate) struct ScanState {
    pub(crate) frame_count: u64,
    pub(crate) last_frame_hash: [u8; 32],
    pub(crate) leaves: Vec<[u8; 32]>,
    pub(crate) frame_hashes: Vec<[u8; 32]>,
    pub(crate) end_offset: usize,
}

pub(crate) enum TailStop {
    Clean,
    Trailer {
        trailer: SegmentTrailer,
        offset: usize,
    },
    Torn {
        offset: usize,
        reason: String,
    },
}

/// Segments sealed before [`TRAILER_MAGIC`] existed end in `frame_count ||
/// merkle_root || signature`. Accepted only when the count and root match the
/// scanned frames; `validate_trailer` still checks the signature.
fn legacy_trailer(tail: &[u8], st: &ScanState) -> Option<SegmentTrailer> {
    if tail.len() != TRAILER_WIRE_SIZE - TRAILER_MAGIC.len() {
        return None;
    }
    let trailer: SegmentTrailer = borsh::from_slice(&[&TRAILER_MAGIC[..], tail].concat()).ok()?; // SILENT-OK: not a legacy trailer, the frame scan decides
    (trailer.frame_count == st.frame_count
        && trailer.merkle_root == format::merkle_root(&st.leaves))
    .then_some(trailer)
}

pub(crate) fn scan_frames(bytes: &[u8], header_hash: [u8; 32]) -> (TailStop, ScanState) {
    scan_frames_with(bytes, header_hash, |_, _| {})
}

pub(crate) fn scan_frames_with(
    bytes: &[u8],
    header_hash: [u8; 32],
    mut on_frame: impl FnMut(Frame, [u8; 32]),
) -> (TailStop, ScanState) {
    let mut st = ScanState {
        frame_count: 0,
        last_frame_hash: header_hash,
        leaves: Vec::new(),
        frame_hashes: Vec::new(),
        end_offset: HEADER_WIRE_SIZE,
    };
    let mut off = HEADER_WIRE_SIZE;
    loop {
        let Some(tail) = bytes.get(off..) else {
            st.end_offset = off;
            return (TailStop::Clean, st);
        };
        let rem = tail.len();
        if rem == 0 {
            st.end_offset = off;
            return (TailStop::Clean, st);
        }
        if rem == TRAILER_WIRE_SIZE && tail.starts_with(&TRAILER_MAGIC) {
            st.end_offset = off;
            let stop = match borsh::from_slice::<SegmentTrailer>(tail) {
                Ok(trailer) if trailer.magic == TRAILER_MAGIC => TailStop::Trailer {
                    trailer,
                    offset: off,
                },
                _ => TailStop::Torn {
                    offset: off,
                    reason: "trailer-sized tail failed to parse".into(),
                },
            };
            return (stop, st);
        }
        if let Some(trailer) = legacy_trailer(tail, &st) {
            st.end_offset = off;
            return (
                TailStop::Trailer {
                    trailer,
                    offset: off,
                },
                st,
            );
        }
        if rem < format::FRAME_FIXED_WIRE_SIZE {
            st.end_offset = off;
            return (
                TailStop::Torn {
                    offset: off,
                    reason: "short frame header".into(),
                },
                st,
            );
        }
        let (frame, used) = match format::parse_frame(tail) {
            Ok(parsed) => parsed,
            Err(e) => {
                st.end_offset = off;
                let reason = if rem == TRAILER_WIRE_SIZE {
                    "trailer-sized tail failed to parse".into()
                } else {
                    format!("frame parse: {e}")
                };
                return (
                    TailStop::Torn {
                        offset: off,
                        reason,
                    },
                    st,
                );
            }
        };
        if frame.payload_blake3 != format::payload_blake3(frame.kind, &frame.payload) {
            st.end_offset = off;
            return (
                TailStop::Torn {
                    offset: off,
                    reason: "payload blake3 mismatch".into(),
                },
                st,
            );
        }
        if frame.prev_frame_hash != st.last_frame_hash {
            st.end_offset = off;
            return (
                TailStop::Torn {
                    offset: off,
                    reason: "frame chain link mismatch".into(),
                },
                st,
            );
        }
        let fh = format::frame_hash(&frame);
        st.last_frame_hash = fh;
        st.leaves.push(frame.payload_blake3);
        st.frame_hashes.push(fh);
        st.frame_count += 1;
        on_frame(frame, fh);
        off += used;
    }
}

fn is_torn_final_write(tail: &[u8], chain_tip: &[u8; 32]) -> bool {
    let Some(head) = tail.get(..4) else {
        return !tail.is_empty();
    };
    if tail.len() < format::FRAME_FIXED_WIRE_SIZE {
        return !tail.is_empty();
    }
    let Ok(prefix) = <[u8; 4]>::try_from(head) else {
        return true;
    };
    let declared = u64::from(u32::from_le_bytes(prefix));
    if (tail.len() as u64) >= 4u64 + 1 + declared + 32 + 32 {
        return false;
    }
    !holds_intact_frame(tail, chain_tip)
}

fn holds_intact_frame(tail: &[u8], chain_tip: &[u8; 32]) -> bool {
    let Some(&kind) = tail.get(4) else {
        return false;
    };
    for end in format::FRAME_FIXED_WIRE_SIZE..=tail.len() {
        if tail.get(end - 32..end) != Some(chain_tip.as_slice()) {
            continue;
        }
        let (Some(payload), Some(hash_slice)) =
            (tail.get(5..end - 64), tail.get(end - 64..end - 32))
        else {
            continue;
        };
        if hash_slice == format::payload_blake3(kind, payload).as_slice() {
            return true;
        }
    }
    false
}

fn validate_trailer(
    trailer: &SegmentTrailer,
    st: &ScanState,
    header: &SegmentHeader,
    signing: &SigningKey,
) -> Result<(), String> {
    if trailer.magic != TRAILER_MAGIC {
        return Err("trailer magic invalid".into());
    }
    if trailer.frame_count != st.frame_count {
        return Err(format!(
            "trailer frame_count {} != scanned {}",
            trailer.frame_count, st.frame_count
        ));
    }
    if trailer.merkle_root != format::merkle_root(&st.leaves) {
        return Err("trailer merkle root mismatch".into());
    }
    let msg = format::signature_message(
        &header.segment_id,
        &header.prev_segment_hash,
        &trailer.merkle_root,
    );
    let sig = Signature::from_bytes(&trailer.signature);
    if signing.verifying_key().verify(&msg, &sig).is_err() {
        return Err("trailer signature invalid".into());
    }
    Ok(())
}

fn halted_for_writes(detail: &HaltDetail) -> StrataError {
    StrataError::Halt(HaltDetail {
        last_acked_seq: detail.last_acked_seq,
        segment: detail.segment,
        offset: detail.offset,
        reason: format!(
            "writes are refused after damage was found in the durable log: {}",
            detail.reason
        ),
    })
}

fn walk_segments_once(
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

fn walk_segments(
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
fn sync_writer_with_disk(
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

fn check_active_segment_on_disk(w: &WriterState, wm: u64) -> Result<(), StrataError> {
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

struct WrittenFrame {
    ticket: u64,
    seq: u64,
    offset: u64,
    wire: Vec<u8>,
    frame_hash: [u8; 32],
}

struct WriterSnapshot {
    offset: u64,
    frame_count: u64,
    frames_total: u64,
    leaves_len: usize,
    last_frame_hash: [u8; 32],
}

impl WriterSnapshot {
    fn take(w: &WriterState) -> Self {
        WriterSnapshot {
            offset: w.offset,
            frame_count: w.frame_count,
            frames_total: w.frames_total,
            leaves_len: w.leaves.len(),
            last_frame_hash: w.last_frame_hash,
        }
    }

    fn restore(&self, w: &mut WriterState, last_acked_seq: u64) {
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

fn commit_batch(
    dir: &Path,
    signing: &SigningKey,
    w: &mut WriterState,
    batch: Vec<PendingFrame>,
    watermark_before: u64,
) -> Result<Vec<(u64, SeqAck)>, io::Error> {
    let snapshot = WriterSnapshot::take(w);
    let mut written: Vec<WrittenFrame> = Vec::with_capacity(batch.len());
    let _ = w.file.seek(SeekFrom::Start(w.offset));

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
    if let Err(e) = publish_staged(dir, &state_tmp, HEAD_STATE) {
        let _ = fs::remove_file(dir.join(&sig_tmp));
        fail_stop_io(watermark_before, "watermark", &e);
    }
    if let Err(e) = publish_staged(dir, &sig_tmp, HEAD_SIG) {
        fail_stop_io(new_watermark, "head-sig", &e);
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

fn take_completed(completed: &mut Vec<(u64, SeqAck)>, mine: &[u64]) -> Option<Vec<SeqAck>> {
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

fn refusal_error(g: &Group) -> StrataError {
    match &g.refusal {
        Some((kind, msg)) => StrataError::Io(io::Error::new(*kind, msg.clone())),
        None => StrataError::Io(io::Error::from(io::ErrorKind::StorageFull)),
    }
}

#[allow(
    clippy::panic,
    reason = "fail-stop WAL abort when group commit is poisoned"
)]
fn poisoned_panic(reason: &str, last_acked_seq: u64) -> ! {
    panic!(
        "strata fail-stop {{ op: group, errno: None, detail: {reason}, \
         last_acked_seq: {last_acked_seq} }} — deliberate abort; no retry, no fallback"
    )
}

enum OpenScanOutcome {
    Ready(StrataLog),
    NeedsLockedRecovery,
}

impl StrataLog {
    /// Open (and recover) a log directory without holding a permanent process-lifetime lock.
    pub fn open(dir: impl AsRef<Path>) -> Result<StrataLog, StrataError> {
        Self::open_inner(dir, None)
    }

    /// Open a deterministic log whose signing key and segment ids derive from `seed`.
    pub fn open_seeded(dir: impl AsRef<Path>, seed: [u8; 32]) -> Result<StrataLog, StrataError> {
        Self::open_inner(dir, Some(seed))
    }

    /// Open a replica of another writer's chain.
    pub fn open_replica(
        dir: impl AsRef<Path>,
        writer_verifying_key: ed25519_dalek::VerifyingKey,
    ) -> Result<crate::ReplicaLog, StrataError> {
        crate::ReplicaLog::open(dir, writer_verifying_key)
    }

    /// True when this in-process log handle currently holds the re-entrant transaction lock.
    pub(crate) fn is_exclusively_locked(&self) -> bool {
        self.inner.has_outer_tx_lock()
    }

    /// Acquire a re-entrant exclusive directory lock across a multi-step store transaction.
    pub(crate) fn acquire_exclusive(&self) -> Result<LogExclusiveGuard, StrataError> {
        let mut held = self.inner.lock_tx();
        if held.depth == 0 {
            let dl = DirLock::acquire(&self.inner.dir)?;
            held.guard = Some(dl);
        }
        held.depth += 1;
        drop(held);
        Ok(LogExclusiveGuard(self.clone()))
    }

    /// Catch up in-memory writer & group cursors to the latest durable on-disk tail.
    /// Callers must already hold [`Self::acquire_exclusive`].
    pub(crate) fn sync_with_disk(&self) -> Result<u64, StrataError> {
        let total = {
            let mut files = self.inner.lock_files();
            sync_writer_with_disk(
                &self.inner.dir,
                &self.inner.signing,
                self.inner.seed.as_ref(),
                &mut files,
            )?
        };
        let mut g = self.inner.lock_group();
        if total > g.last_acked_seq {
            g.last_acked_seq = total;
        }
        let min_next = total
            .saturating_add(1)
            .saturating_add(g.queued.len() as u64);
        if g.next_seq < min_next {
            g.next_seq = min_next;
        }
        Ok(total)
    }

    /// Verifying half of this log's signing key.
    pub fn verifying_key(&self) -> ed25519_dalek::VerifyingKey {
        self.inner.signing.verifying_key()
    }

    /// Directory the log was opened from.
    pub fn directory(&self) -> &Path {
        &self.inner.dir
    }

    /// Sign `message` with this log's key.
    pub fn sign_bytes(&self, message: &[u8]) -> [u8; 64] {
        self.inner.signing.sign(message).to_bytes()
    }

    /// Sign a mesh head over the acked frames.
    pub fn sign_mesh_head(&self) -> Result<crate::SignedHead, StrataError> {
        let frames = self.read_frames(1)?;
        let hashes: Vec<[u8; 32]> = frames.iter().map(|frame| frame.payload_blake3).collect();
        let seq = frames.last().map_or(0, |frame| frame.seq);
        let frame_hash = frames.last().map_or([0u8; 32], |frame| frame.frame_hash);
        Ok(crate::mesh_head::sign_head(
            &self.inner.signing,
            seq,
            frame_hash,
            &hashes,
        ))
    }

    fn open_inner(dir: impl AsRef<Path>, seed: Option<[u8; 32]>) -> Result<StrataLog, StrataError> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)?;

        let needs_init = !dir.join(KEY_FILE).exists() || list_segments(&dir)?.is_empty();
        if needs_init {
            let _init_lock = DirLock::acquire(&dir)?;
            return match Self::scan_and_build(&dir, seed, true)? {
                OpenScanOutcome::Ready(log) => Ok(log),
                OpenScanOutcome::NeedsLockedRecovery => Err(StrataError::Corrupt(
                    "locked initialization unexpectedly requested recovery".into(),
                )),
            };
        }

        if !dir.join(WRITER_PUB).exists()
            && let Ok(_quick_lock) = DirLock::try_acquire(&dir, Duration::ZERO)
            && let Ok(sk) = load_or_create_key(&dir, seed.as_ref(), true)
        {
            let _ = ensure_writer_pub_on_disk(&dir, &sk);
        }

        match Self::scan_and_build(&dir, seed, false)? {
            OpenScanOutcome::Ready(log) => Ok(log),
            OpenScanOutcome::NeedsLockedRecovery => {
                let _recover_lock = DirLock::acquire(&dir)?;
                match Self::scan_and_build(&dir, seed, true)? {
                    OpenScanOutcome::Ready(log) => Ok(log),
                    OpenScanOutcome::NeedsLockedRecovery => Err(StrataError::Corrupt(
                        "locked recovery failed to stabilize active segment".into(),
                    )),
                }
            }
        }
    }

    fn scan_and_build(
        dir: &Path,
        seed: Option<[u8; 32]>,
        holding_lock: bool,
    ) -> Result<OpenScanOutcome, StrataError> {
        enum ActiveSetup {
            Existing {
                no: u32,
                path: PathBuf,
                header: SegmentHeader,
                state: ScanState,
            },
            New {
                no: u32,
                prev: [u8; 32],
            },
        }

        let signing = load_or_create_key(dir, seed.as_ref(), holding_lock)?;
        let recorded_watermark = read_head_state(dir)?;
        let existing_head_sig = read_active_head_sig(dir)?;
        let watermark_known = recorded_watermark.is_some() || existing_head_sig.is_some();
        let last_acked_seq = recorded_watermark
            .or_else(|| existing_head_sig.as_ref().map(|sig| sig.total_seq))
            .unwrap_or(0);

        let mut segs = list_segments(dir)?;
        if segs.is_empty() {
            if !holding_lock {
                return Ok(OpenScanOutcome::NeedsLockedRecovery);
            }
            let (_, seg_header, _) =
                create_segment(dir, 0, GENESIS_PREV_SEGMENT_HASH, seed.as_ref())?;
            let genesis_sig = ActiveHeadSig::sign(
                &signing,
                0,
                seg_header.segment_id,
                0,
                0,
                format::header_hash(&seg_header),
                format::merkle_root(&[]),
            );
            write_active_head_sig(dir, &genesis_sig)?;
            segs = list_segments(dir)?;
        }

        let mut prev_hash_expected = GENESIS_PREV_SEGMENT_HASH;
        let mut frames_total: u64 = 0;
        let mut prev_sealed_summary: Option<(u32, [u8; 16], u64, [u8; 32])> = None;
        let mut active: Option<ActiveSetup> = None;

        let last_idx = segs.len() - 1;
        for (idx, (no, path)) in segs.iter().enumerate() {
            let is_last = idx == last_idx;
            let first_seq_here = frames_total + 1;
            let bytes = fs::read(path)?;

            let Some(header) = parse_header(&bytes) else {
                if is_last && frames_total >= last_acked_seq && bytes.len() <= HEADER_WIRE_SIZE {
                    if !holding_lock {
                        return Ok(OpenScanOutcome::NeedsLockedRecovery);
                    }
                    let _ = fs::remove_file(path);
                    active = Some(ActiveSetup::New {
                        no: *no,
                        prev: prev_hash_expected,
                    });
                    break;
                }
                if !holding_lock {
                    return Ok(OpenScanOutcome::NeedsLockedRecovery);
                }
                return Err(halt_err(
                    last_acked_seq,
                    *no,
                    0,
                    "segment header unreadable (bad magic/version/length)",
                ));
            };
            if header.prev_segment_hash != prev_hash_expected {
                if !holding_lock {
                    return Ok(OpenScanOutcome::NeedsLockedRecovery);
                }
                return Err(halt_err(
                    last_acked_seq,
                    *no,
                    0,
                    format!("segment chain: prev_segment_hash does not match segment {no}'s hash"),
                ));
            }

            let (stop, st) = scan_frames(&bytes, format::header_hash(&header));

            if !is_last {
                match stop {
                    TailStop::Trailer { trailer, .. } => {
                        if let Err(reason) = validate_trailer(&trailer, &st, &header, &signing) {
                            if !holding_lock {
                                return Ok(OpenScanOutcome::NeedsLockedRecovery);
                            }
                            return Err(halt_err(
                                last_acked_seq,
                                *no,
                                st.end_offset as u64,
                                format!("sealed segment trailer: {reason}"),
                            ));
                        }
                    }
                    TailStop::Clean => {
                        if !holding_lock {
                            return Ok(OpenScanOutcome::NeedsLockedRecovery);
                        }
                        return Err(halt_err(
                            last_acked_seq,
                            *no,
                            bytes.len() as u64,
                            "sealed segment is missing its trailer",
                        ));
                    }
                    TailStop::Torn { offset, reason } => {
                        if !holding_lock {
                            return Ok(OpenScanOutcome::NeedsLockedRecovery);
                        }
                        return Err(halt_err(
                            last_acked_seq,
                            *no,
                            offset as u64,
                            format!("sealed segment damaged: {reason}"),
                        ));
                    }
                }
                prev_sealed_summary = Some((
                    *no,
                    header.segment_id,
                    st.frame_count,
                    format::merkle_root(&st.leaves),
                ));
                prev_hash_expected = format::hash_slice(&bytes);
                frames_total += st.frame_count;
                continue;
            }

            let wm_note = if watermark_known {
                ""
            } else {
                ", head.state missing"
            };
            match stop {
                TailStop::Clean => {
                    frames_total += st.frame_count;
                    active = Some(ActiveSetup::Existing {
                        no: *no,
                        path: path.clone(),
                        header,
                        state: st,
                    });
                }
                TailStop::Trailer { trailer, offset } => {
                    if !holding_lock {
                        return Ok(OpenScanOutcome::NeedsLockedRecovery);
                    }
                    if let Err(reason) = validate_trailer(&trailer, &st, &header, &signing) {
                        let last_seq_here = (first_seq_here + st.frame_count).saturating_sub(1);
                        if watermark_known && last_seq_here >= last_acked_seq {
                            truncate_segment(path, offset as u64)?;
                            frames_total += st.frame_count;
                            active = Some(ActiveSetup::Existing {
                                no: *no,
                                path: path.clone(),
                                header,
                                state: st,
                            });
                            continue;
                        }
                        return Err(halt_err(
                            last_acked_seq,
                            *no,
                            offset as u64,
                            format!(
                                "last segment trailer: {reason} (frames through seq {last_seq_here}, \
                                 acked watermark {last_acked_seq}{wm_note})"
                            ),
                        ));
                    }
                    prev_sealed_summary = Some((
                        *no,
                        header.segment_id,
                        st.frame_count,
                        format::merkle_root(&st.leaves),
                    ));
                    prev_hash_expected = format::hash_slice(&bytes);
                    frames_total += st.frame_count;
                    active = Some(ActiveSetup::New {
                        no: no + 1,
                        prev: prev_hash_expected,
                    });
                }
                TailStop::Torn { offset, reason } => {
                    if !holding_lock {
                        return Ok(OpenScanOutcome::NeedsLockedRecovery);
                    }
                    let bad_seq = first_seq_here + st.frame_count;
                    let unacked = watermark_known && bad_seq > last_acked_seq;
                    if !is_torn_final_write(bytes.get(offset..).unwrap_or(&[]), &st.last_frame_hash)
                        && !unacked
                    {
                        return Err(halt_err(
                            last_acked_seq,
                            *no,
                            offset as u64,
                            format!(
                                "segment damaged at seq {bad_seq}: {reason} (acked watermark \
                                 {last_acked_seq}{wm_note})"
                            ),
                        ));
                    }
                    if bad_seq <= last_acked_seq {
                        return Err(halt_err(
                            last_acked_seq,
                            *no,
                            offset as u64,
                            format!("damage at/below acked watermark (seq {bad_seq}): {reason}"),
                        ));
                    }
                    truncate_segment(path, offset as u64)?;
                    frames_total += st.frame_count;
                    active = Some(ActiveSetup::Existing {
                        no: *no,
                        path: path.clone(),
                        header,
                        state: st,
                    });
                }
            }
        }

        if frames_total < last_acked_seq {
            if !holding_lock {
                return Ok(OpenScanOutcome::NeedsLockedRecovery);
            }
            return Err(halt_err(
                last_acked_seq,
                0,
                0,
                format!(
                    "acked frames missing: watermark {last_acked_seq} but only \
                     {frames_total} frames survived recovery"
                ),
            ));
        }

        let Some(active_setup) = active else {
            return Err(halt_err(
                last_acked_seq,
                0,
                0,
                "recovery did not terminate on an active segment",
            ));
        };

        // Stores written before `head.sig` existed. Adoption is opt-in, meant for
        // a copy being migrated: every frame has just been scanned and chained,
        // and the count has already met the acked watermark.
        let adopt = std::env::var_os("VESTIGE_ADOPT_LEGACY_HEAD").is_some_and(|v| v == "1")
            && recorded_watermark.is_some();
        if adopt
            && existing_head_sig.is_none()
            && let ActiveSetup::Existing {
                no, header, state, ..
            } = &active_setup
        {
            if !holding_lock {
                return Ok(OpenScanOutcome::NeedsLockedRecovery);
            }
            let sig = ActiveHeadSig::sign(
                &signing,
                *no,
                header.segment_id,
                frames_total,
                state.frame_count,
                state.last_frame_hash,
                format::merkle_root(&state.leaves),
            );
            write_active_head_sig(dir, &sig)?;
        }

        if existing_head_sig.is_none()
            && !adopt
            && frames_total > 0
            && matches!(active_setup, ActiveSetup::Existing { .. })
        {
            if !holding_lock {
                return Ok(OpenScanOutcome::NeedsLockedRecovery);
            }
            let (ActiveSetup::Existing { no, .. } | ActiveSetup::New { no, .. }) = &active_setup;
            let reason = if recorded_watermark.is_some() {
                "head.state exists without head.sig on non-empty active segment"
            } else {
                "head.state and head.sig sidecars are both missing on non-empty active segment"
            };
            return Err(halt_err(last_acked_seq, *no, 0, reason));
        }

        if let Some(ref sig) = existing_head_sig {
            let verifying = signing.verifying_key();
            let verify_res = match &active_setup {
                ActiveSetup::Existing {
                    no, header, state, ..
                } => sig.verify_active_tail(
                    &verifying,
                    *no,
                    &header.segment_id,
                    &format::header_hash(header),
                    frames_total,
                    state.frame_count,
                    &state.leaves,
                    &state.frame_hashes,
                    prev_sealed_summary,
                ),
                ActiveSetup::New { no, .. }
                    if *no == 0
                        && frames_total == 0
                        && sig.segment_no == 0
                        && sig.total_seq == 0
                        && sig.segment_frame_count == 0 =>
                {
                    if sig.verify_strict(&verifying) {
                        Ok(())
                    } else {
                        Err("head.sig: Ed25519 signature does not match strata.key".into())
                    }
                }
                ActiveSetup::New { no, .. } => sig.verify_active_tail(
                    &verifying,
                    *no,
                    &[0u8; 16],
                    &[0u8; 32],
                    frames_total,
                    0,
                    &[],
                    &[],
                    prev_sealed_summary,
                ),
            };
            if let Err(reason) = verify_res {
                if !holding_lock {
                    return Ok(OpenScanOutcome::NeedsLockedRecovery);
                }
                let (ActiveSetup::Existing { no, .. } | ActiveSetup::New { no, .. }) =
                    &active_setup;
                return Err(halt_err(last_acked_seq, *no, 0, reason));
            }
        }

        let (w_no, w_path, w_header, w_state, w_file) = match active_setup {
            ActiveSetup::Existing {
                no,
                path,
                header,
                state,
            } => {
                let mut file = OpenOptions::new().read(true).write(true).open(&path)?;
                file.seek(SeekFrom::Start(state.end_offset as u64))?;
                (no, path, header, state, file)
            }
            ActiveSetup::New { no, prev } => {
                if !holding_lock {
                    return Ok(OpenScanOutcome::NeedsLockedRecovery);
                }
                let (path, header, file) = create_segment(dir, no, prev, seed.as_ref())?;
                let state = ScanState {
                    frame_count: 0,
                    last_frame_hash: format::header_hash(&header),
                    leaves: Vec::new(),
                    frame_hashes: Vec::new(),
                    end_offset: HEADER_WIRE_SIZE,
                };
                (no, path, header, state, file)
            }
        };

        if holding_lock
            && existing_head_sig.as_ref().is_none_or(|prev_sig| {
                prev_sig.segment_no != w_no
                    || prev_sig.segment_id != w_header.segment_id
                    || prev_sig.total_seq != frames_total
                    || prev_sig.segment_frame_count != w_state.frame_count
            })
        {
            let refreshed = ActiveHeadSig::sign(
                &signing,
                w_no,
                w_header.segment_id,
                frames_total,
                w_state.frame_count,
                w_state.last_frame_hash,
                format::merkle_root(&w_state.leaves),
            );
            write_active_head_sig(dir, &refreshed)?;
        }

        let writer = WriterState {
            file: w_file,
            path: w_path,
            segment_no: w_no,
            segment_id: w_header.segment_id,
            prev_segment_hash: w_header.prev_segment_hash,
            offset: w_state.end_offset as u64,
            frame_count: w_state.frame_count,
            last_frame_hash: w_state.last_frame_hash,
            leaves: w_state.leaves,
            frames_total,
        };
        let group = Group {
            next_seq: frames_total + 1,
            next_ticket: 1,
            last_acked_seq: last_acked_seq.max(frames_total),
            queued: Vec::new(),
            completed: Vec::new(),
            flushing: false,
            poisoned: None,
            halted: None,
            epoch: 0,
            refusal: None,
        };
        Ok(OpenScanOutcome::Ready(StrataLog {
            inner: Arc::new(Inner {
                dir: dir.to_path_buf(),
                signing,
                seed,
                tx_lock: Mutex::new(HeldDirLock::default()),
                files: Mutex::new(writer),
                group: Mutex::new(group),
                cv: Condvar::new(),
            }),
        }))
    }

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
        let _ = files.file.seek(SeekFrom::Start(trailer_at));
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

        let (path, header, file) = match create_segment(
            &self.inner.dir,
            sealed_no + 1,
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
        files.segment_no = sealed_no + 1;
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

    fn undo_seal_locked(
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
            if let Some(sig) = read_active_head_sig(&self.inner.dir)?
                && !sig.verify_strict(&self.inner.signing.verifying_key())
            {
                Err(halt_err(
                    wm,
                    sig.segment_no,
                    0,
                    "head.sig: Ed25519 signature does not match strata.key",
                ))
            } else {
                walk_segments(
                    &self.inner.dir,
                    &self.inner.signing,
                    files.frames_total,
                    wm,
                    holding_lock,
                    |_| {},
                )
            }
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

    fn latch_halt(&self, err: &StrataError) {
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
        let disk_wm = read_head_state(&self.inner.dir).ok().flatten().unwrap_or(0);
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

    fn verify_tail_inner(&self) -> Result<TailReport, StrataError> {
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
        let first_seq = total.saturating_sub(st.frame_count) + 1;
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
