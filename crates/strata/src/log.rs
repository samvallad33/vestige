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

#[path = "log/append.rs"]
mod append;
#[path = "log/commit.rs"]
mod commit;
#[path = "log/files.rs"]
mod files;
pub(crate) use files::rename_with_windows_retry;
#[path = "log/head.rs"]
mod head;
#[path = "log/recover.rs"]
mod recover;
#[path = "log/scan.rs"]
mod scan;
#[path = "log/verify_segments.rs"]
mod verify_segments;
#[path = "log/writer_sync.rs"]
mod writer_sync;
use commit::{poisoned_panic, refusal_error, take_completed};
pub(crate) use files::*;
pub use head::*;
pub(crate) use scan::*;
use writer_sync::{check_active_segment_on_disk, sync_writer_with_disk, walk_segments};

/// Maximum frames sharing one sync (group-commit upper bound).
pub const MAX_BATCH_FRAMES: usize = 64;
/// Group-commit coalescing window, in milliseconds.
pub const GROUP_COMMIT_WINDOW_MS: u64 = 2;
const GROUP_COMMIT_WINDOW: Duration = Duration::from_millis(GROUP_COMMIT_WINDOW_MS);

const KEY_FILE: &str = "strata.key";
const WRITER_PUB: &str = "writer.pub";
const HEAD_STATE: &str = "head.state";
const HEAD_SIG: &str = "head.sig";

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
    owner: Option<std::thread::ThreadId>,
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
        let me = std::thread::current().id();
        let mut held = self.inner.lock_tx();
        if held.depth == 0 {
            let dl = DirLock::acquire(&self.inner.dir)?;
            held.guard = Some(dl);
            held.owner = Some(me);
        } else if held.owner != Some(me) {
            return Err(StrataError::Io(io::Error::new(
                io::ErrorKind::WouldBlock,
                "strata: outer tx lock is held by another thread",
            )));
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
            ensure_writer_pub_on_disk(&dir, &sk).map_err(StrataError::Io)?;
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
}
