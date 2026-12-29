//! Owner-only scratch directories and hex helpers for WAL snapshot copies.

use std::path::{Path, PathBuf};

use crate::migrate::MigrationError;

const SCRATCH_PREFIX: &str = ".strata-scratch-";

/// Owner-only scratch space in the data directory for WAL snapshot copies.
pub struct Scratch {
    parent: PathBuf,
    live: Option<LiveScratch>,
}

struct LiveScratch {
    dir: PathBuf,
    lock_path: PathBuf,
    lock: Option<std::fs::File>,
}

impl Scratch {
    pub fn new(parent: &Path) -> Self {
        Self {
            parent: parent.to_path_buf(),
            live: None,
        }
    }

    pub fn path(&mut self) -> Result<&Path, MigrationError> {
        let live = match self.live {
            Some(ref live) => live,
            None => self.live.insert(LiveScratch::create(&self.parent)?),
        };
        Ok(&live.dir)
    }
}

pub(super) fn push_hex(out: &mut String, byte: u8, upper: bool) {
    let alphabet: &[u8; 16] = if upper {
        b"0123456789ABCDEF"
    } else {
        b"0123456789abcdef"
    };
    out.push(char::from(
        alphabet
            .get(usize::from(byte >> 4))
            .copied()
            .unwrap_or(b'0'),
    ));
    out.push(char::from(
        alphabet
            .get(usize::from(byte & 0x0f))
            .copied()
            .unwrap_or(b'0'),
    ));
}

pub(super) fn hex_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        push_hex(&mut out, byte, false);
    }
    out
}

impl LiveScratch {
    fn create(parent: &Path) -> Result<Self, MigrationError> {
        std::fs::create_dir_all(parent)?;
        sweep_stale_scratch(parent);
        for _ in 0..16 {
            let mut random = [0u8; 8];
            getrandom::fill(&mut random).map_err(|e| {
                MigrationError::Io(std::io::Error::other(format!("no OS entropy: {e}")))
            })?;
            let name = hex_encode(&random);
            let dir = parent.join(format!("{SCRATCH_PREFIX}{name}"));
            let lock_path = parent.join(format!("{SCRATCH_PREFIX}{name}.lock"));
            let mut options = std::fs::OpenOptions::new();
            options.read(true).write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                options.mode(0o600);
            }
            let lock = match options.open(&lock_path) {
                Ok(file) => file,
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(err.into()),
            };
            if lock.try_lock().is_err() {
                continue;
            }
            #[cfg_attr(
                not(unix),
                allow(
                    unused_mut,
                    reason = "DirBuilderExt::mode requires &mut self on Unix only"
                )
            )]
            let mut builder = std::fs::DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                builder.mode(0o700);
            }
            if let Err(err) = builder.create(&dir) {
                drop(lock);
                let _ = std::fs::remove_file(&lock_path); // SILENT-OK: best-effort lock cleanup before returning mkdir error
                return Err(err.into());
            }
            return Ok(Self {
                dir,
                lock_path,
                lock: Some(lock),
            });
        }
        Err(MigrationError::Io(std::io::Error::other(
            "could not create a scratch directory",
        )))
    }
}

impl Drop for LiveScratch {
    fn drop(&mut self) {
        drop(self.lock.take());
        let _ = std::fs::remove_dir_all(&self.dir); // SILENT-OK: Drop cannot return Result; stale dirs are swept later
        let _ = std::fs::remove_file(&self.lock_path); // SILENT-OK: Drop cannot return Result; stale locks are swept later
    }
}

fn sweep_stale_scratch(parent: &Path) {
    let Ok(entries) = std::fs::read_dir(parent) else {
        return;
    };
    for entry in entries.filter_map(Result::ok) {
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(stem) = name.strip_suffix(".lock") else {
            continue;
        };
        if !stem.starts_with(SCRATCH_PREFIX) {
            continue;
        }
        let lock_path = entry.path();
        let Ok(file) = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&lock_path)
        else {
            continue;
        };
        if file.try_lock().is_ok() {
            drop(file);
            let _ = std::fs::remove_dir_all(parent.join(stem)); // SILENT-OK: best-effort GC of unlocked abandoned scratch dir
            let _ = std::fs::remove_file(&lock_path); // SILENT-OK: best-effort GC of unlocked abandoned scratch lock
        }
    }
}

pub(super) fn copy_private(from: &Path, to: &Path) -> std::io::Result<()> {
    let mut input = std::fs::File::open(from)?;
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut output = options.open(to)?;
    std::io::copy(&mut input, &mut output)?;
    output.sync_all()
}
