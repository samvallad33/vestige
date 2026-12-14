//! Durability syncs.
//!
//! Linux uses `fdatasync` (`File::sync_data`). macOS uses
//! `fcntl(F_FULLFSYNC)` because on APFS a plain `fsync` only asks the kernel
//! to push its page cache toward the device — it does not make the drive
//! acknowledge the write to stable storage, so a power loss can still lose
//! the data. `F_FULLFSYNC` forces that acknowledgement and is what a
//! fail-stop WAL needs.

use std::fs::File;
use std::io;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SyncPurpose {
    /// Segment data sync — counted by the `failpoints` segment sync hook.
    Segment,
    /// Watermark / lock / metadata sync.
    Metadata,
}

#[cfg(feature = "failpoints")]
static FRAME_WRITE_BUDGET: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(-1);
#[cfg(feature = "failpoints")]
static FULL_SITES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
#[cfg(feature = "failpoints")]
static SYNC_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(feature = "failpoints")]
static FAIL_ON_SYNC_N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(feature = "failpoints")]
static SYNC_TRACE: std::sync::Mutex<Vec<failpoints::SyncBarrier>> =
    std::sync::Mutex::new(Vec::new());

/// A write site that can hit a full disk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
#[cfg_attr(
    not(feature = "failpoints"),
    allow(
        dead_code,
        reason = "variants used when failpoints/test feature is enabled"
    )
)]
pub(crate) enum Site {
    Frame = 0,
    HeadState = 1,
    Lock = 2,
    Key = 3,
    SegmentHeader = 4,
    Trailer = 5,
}

/// Returns a storage-full error when the failpoint for `site` is armed.
/// Compiles to `Ok(())` outside tests and `failpoints` builds.
#[cfg_attr(
    not(feature = "failpoints"),
    allow(
        unused_variables,
        reason = "parameter used when failpoints/test feature is enabled"
    )
)]
#[allow(
    clippy::unnecessary_wraps,
    reason = "failpoints builds return Err on simulated disk full"
)]
pub(crate) fn guard_space(site: Site) -> io::Result<()> {
    #[cfg(feature = "failpoints")]
    {
        use std::sync::atomic::Ordering;
        let full = || io::Error::from(io::ErrorKind::StorageFull);
        if site == Site::Frame {
            let budget = FRAME_WRITE_BUDGET.load(Ordering::SeqCst);
            if budget == 0 {
                return Err(full());
            }
            if budget > 0 {
                FRAME_WRITE_BUDGET.fetch_sub(1, Ordering::SeqCst);
            }
        } else if FULL_SITES.load(Ordering::SeqCst) & (1 << site as u32) != 0 {
            return Err(full());
        }
    }
    Ok(())
}

/// Arm or disarm one non-frame write site.
#[cfg(feature = "failpoints")]
pub(crate) fn set_site_full(site: Site, full: bool) {
    use std::sync::atomic::Ordering;
    let bit = 1u32 << site as u32;
    if full {
        FULL_SITES.fetch_or(bit, Ordering::SeqCst);
    } else {
        FULL_SITES.fetch_and(!bit, Ordering::SeqCst);
    }
}

/// Let `n` more frame writes succeed (`None` = unlimited).
#[cfg(feature = "failpoints")]
pub(crate) fn set_frame_write_budget(n: Option<u32>) {
    use std::sync::atomic::Ordering;
    FRAME_WRITE_BUDGET.store(n.map_or(-1, i64::from), Ordering::SeqCst);
}

/// Public fault-injection hooks for downstream integration tests.
#[cfg(feature = "failpoints")]
pub mod failpoints {
    use std::sync::atomic::Ordering;

    use super::{
        FAIL_ON_SYNC_N, SYNC_COUNT, SYNC_TRACE, Site, set_frame_write_budget, set_site_full,
    };

    /// Recorded durability barrier emitted during commit, seal, or metadata publish.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum SyncBarrier {
        SegmentData,
        MetadataFile,
        Directory,
    }

    /// Non-frame write sites controllable individually in DST tests.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum WriteSite {
        HeadState,
        Lock,
        Key,
        SegmentHeader,
        Trailer,
    }

    impl WriteSite {
        fn to_site(self) -> Site {
            match self {
                Self::HeadState => Site::HeadState,
                Self::Lock => Site::Lock,
                Self::Key => Site::Key,
                Self::SegmentHeader => Site::SegmentHeader,
                Self::Trailer => Site::Trailer,
            }
        }
    }

    /// Let `n` more frame writes succeed, then fail every one with a
    /// storage-full error. `None` disarms the failpoint.
    pub fn frame_writes_succeed(n: Option<u32>) {
        set_frame_write_budget(n);
    }

    /// Arm or disarm a specific non-frame write site.
    pub fn set_write_site_full(site: WriteSite, full: bool) {
        set_site_full(site.to_site(), full);
    }

    /// Fail the lock, key, segment-header, head-state and trailer writes.
    pub fn other_writes_full(full: bool) {
        for site in [
            Site::HeadState,
            Site::Lock,
            Site::Key,
            Site::SegmentHeader,
            Site::Trailer,
        ] {
            set_site_full(site, full);
        }
    }

    /// Reset segment sync counter and optionally inject an I/O error on the `n`-th
    /// (1-indexed) segment sync (`None` or `Some(0)` disarms).
    pub fn fail_on_segment_sync(nth: Option<u64>) {
        SYNC_COUNT.store(0, Ordering::SeqCst);
        FAIL_ON_SYNC_N.store(nth.unwrap_or(0), Ordering::SeqCst);
    }

    /// Clear recorded durability barriers.
    pub fn clear_sync_trace() {
        if let Ok(mut guard) = SYNC_TRACE.lock() {
            guard.clear();
        }
    }

    /// Snapshot recorded durability barriers since last clear.
    pub fn take_sync_trace() -> Vec<SyncBarrier> {
        SYNC_TRACE
            .lock()
            .map(|mut guard| std::mem::take(&mut *guard))
            .unwrap_or_default()
    }
}

pub(crate) fn sync_file(file: &File, purpose: SyncPurpose) -> io::Result<()> {
    #[cfg(feature = "failpoints")]
    {
        use std::sync::atomic::Ordering;
        let barrier = match purpose {
            SyncPurpose::Segment => {
                let n = SYNC_COUNT.fetch_add(1, Ordering::SeqCst) + 1;
                let target = FAIL_ON_SYNC_N.load(Ordering::SeqCst);
                if target != 0 && n == target {
                    return Err(io::Error::other(format!(
                        "failpoint: injected segment sync failure on sync #{n}"
                    )));
                }
                failpoints::SyncBarrier::SegmentData
            }
            SyncPurpose::Metadata => failpoints::SyncBarrier::MetadataFile,
        };
        if let Ok(mut guard) = SYNC_TRACE.lock() {
            guard.push(barrier);
        }
    }
    #[cfg(not(feature = "failpoints"))]
    let _ = purpose;
    platform_sync(file)
}

fn platform_sync(file: &File) -> io::Result<()> {
    #[cfg(target_os = "linux")]
    {
        file.sync_data() // fdatasync
    }
    #[cfg(target_os = "macos")]
    {
        fcntl_fullfsync(file)
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        file.sync_all() // best-effort fallback off the supported platforms
    }
}

/// Durability barrier for directory entries (segment creation, watermark rename).
#[allow(
    clippy::unnecessary_wraps,
    reason = "unix implementation returns io::Result<()> from directory sync"
)]
pub(crate) fn sync_dir(dir: &Path) -> io::Result<()> {
    #[cfg(feature = "failpoints")]
    if let Ok(mut guard) = SYNC_TRACE.lock() {
        guard.push(failpoints::SyncBarrier::Directory);
    }
    #[cfg(unix)]
    {
        std::fs::File::open(dir)?.sync_all()
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
        Ok(())
    }
}

#[cfg(target_os = "macos")]
#[allow(unsafe_code, reason = "macOS F_FULLFSYNC requires libc::fcntl syscall")]
fn fcntl_fullfsync(file: &File) -> io::Result<()> {
    use std::os::unix::io::AsRawFd;
    // SAFETY: fcntl(2) on an fd we own; F_FULLFSYNC takes no argument and
    // transfers no ownership.
    let rc = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_FULLFSYNC) };
    if rc == -1 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}
