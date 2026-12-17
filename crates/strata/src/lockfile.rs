//! Per-transaction directory lock on `strata.lock`.
//!
//! The lock is an OS advisory lock (`File::try_lock`) acquired per write batch
//! or recovery transaction rather than held permanently for the process lifetime,
//! allowing multiple IDE tabs, subagents, and CLI invocations to open and share
//! the same store directory concurrently without lockouts.
//!
//! The file carries the active writer's pid as 8 little-endian bytes, written
//! after the lock is taken. It is informational only, used to name the holder
//! in [`StrataError::Locked`]; it is never trusted to decide ownership.
//!
//! The file is never unlinked. Releasing the lock is dropping [`DirLock`]
//! (closing the underlying file descriptor).

use std::fs::{File, OpenOptions, TryLockError};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::time::{Duration, Instant};

use crate::error::StrataError;
use crate::sync::{self, Site};

pub(crate) const LOCK_NAME: &str = "strata.lock";

/// Default write-lock retry budget (`15_000ms`), guaranteeing multi-process
/// concurrent writers succeed under heavy fsync load without `StrataError::Locked`.
pub const DEFAULT_LOCK_BUDGET: Duration = Duration::from_secs(15);

const MIN_POLL: Duration = Duration::from_millis(1);
const MAX_POLL: Duration = Duration::from_millis(10);

/// Scoped OS advisory lock over `strata.lock` in a Strata log directory.
pub struct DirLock {
    /// Holding the open file descriptor holds the advisory lock.
    _file: File,
}

impl std::fmt::Debug for DirLock {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DirLock").finish_non_exhaustive()
    }
}

impl DirLock {
    /// Acquire the exclusive directory lock using [`DEFAULT_LOCK_BUDGET`] (`15_000ms`).
    pub fn acquire(dir: &Path) -> Result<DirLock, StrataError> {
        Self::try_acquire(dir, DEFAULT_LOCK_BUDGET)
    }

    /// Low-level lock primitive attempting to acquire `strata.lock` within `budget`
    /// (pass `Duration::ZERO` for non-blocking instant poll).
    pub fn try_acquire(dir: &Path, budget: Duration) -> Result<DirLock, StrataError> {
        let path = dir.join(LOCK_NAME);
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)?;
        let started = Instant::now();
        let jitter_us = u64::from(std::process::id() & 0x07) * 125;
        let mut poll = MIN_POLL + Duration::from_micros(jitter_us);
        loop {
            match file.try_lock() {
                Ok(()) => {
                    write_pid_and_sync(&mut file)?;
                    return Ok(DirLock { _file: file });
                }
                Err(TryLockError::WouldBlock) => {
                    let elapsed = started.elapsed();
                    if elapsed < budget {
                        let rem = budget.saturating_sub(elapsed);
                        std::thread::sleep(poll.min(rem));
                        poll = (poll.saturating_mul(2)).min(MAX_POLL);
                    } else {
                        return Err(StrataError::Locked {
                            pid: read_pid(&mut file).unwrap_or(0),
                        });
                    }
                }
                Err(TryLockError::Error(e)) => return Err(e.into()),
            }
        }
    }
}

fn write_pid_and_sync(f: &mut File) -> Result<(), StrataError> {
    // A full volume refuses the lock write; dropping the handle releases
    // the OS lock, so nothing is left that blocks the next open.
    sync::guard_space(Site::Lock)?;
    let pid = u64::from(std::process::id());
    f.set_len(0)?;
    f.seek(SeekFrom::Start(0))?;
    f.write_all(&pid.to_le_bytes())?;
    f.flush()?;
    Ok(())
}

/// The pid the holder recorded. `None` when it has not written it yet, or
/// when the platform will not let a second handle read a locked file.
fn read_pid(f: &mut File) -> Option<u64> {
    let mut bytes = Vec::with_capacity(8);
    f.seek(SeekFrom::Start(0)).ok()?;
    f.take(9).read_to_end(&mut bytes).ok()?;
    parse_pid(&bytes)
}

fn parse_pid(bytes: &[u8]) -> Option<u64> {
    let b: [u8; 8] = bytes.try_into().ok()?;
    Some(u64::from_le_bytes(b))
}
