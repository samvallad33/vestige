use super::{
    File, OpenOptions, Path, PathBuf, SPACE_FACTOR, SystemTime, UNIX_EPOCH, UpgradeError, Write,
    fs, io,
};

pub(super) fn sweep_partial_backups(data_dir: &Path) {
    let Ok(entries) = fs::read_dir(data_dir) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name.contains(".v3-backup-") && name.ends_with(".partial") {
            let _ = fs::remove_file(entry.path());
        }
    }
}

pub(super) fn ensure_space(data_dir: &Path, db_path: &Path) -> Result<(), String> {
    let need = sqlite_family_bytes(db_path).saturating_mul(SPACE_FACTOR);
    match free_bytes(data_dir) {
        Some(free) if free < need => Err(format!(
            "not enough free disk space ({free} bytes free, {need} bytes required)"
        )),
        _ => Ok(()),
    }
}

pub(super) fn sqlite_family_bytes(db_path: &Path) -> u64 {
    sidecar_paths(db_path)
        .iter()
        .map(|path| fs::metadata(path).map_or(0, |m| m.len()))
        .fold(0u64, u64::saturating_add)
}

pub(super) fn sidecar_paths(db_path: &Path) -> Vec<PathBuf> {
    let mut paths = vec![db_path.to_path_buf()];
    for suffix in ["-wal", "-shm"] {
        let mut name = db_path.as_os_str().to_os_string();
        name.push(suffix);
        paths.push(PathBuf::from(name));
    }
    paths
}

pub(super) fn backup_sqlite_family(db_path: &Path) -> io::Result<PathBuf> {
    if let Some(existing) = matching_backup(db_path)? {
        return Ok(existing);
    }
    let stamp = format!(
        "{}-{}",
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_millis()),
        std::process::id()
    );
    let mut primary = None;
    for src in sidecar_paths(db_path) {
        if !src.exists() {
            continue;
        }
        let file_name = src
            .file_name()
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "sqlite path has no file name")
            })?
            .to_string_lossy();
        let parent = src.parent().unwrap_or_else(|| Path::new("."));
        let dest = parent.join(format!("{file_name}.v3-backup-{stamp}"));
        let partial = parent.join(format!("{file_name}.v3-backup-{stamp}.partial"));
        if let Err(e) = copy_file_fsync(&src, &partial).and_then(|()| fs::rename(&partial, &dest)) {
            let _ = fs::remove_file(&partial);
            return Err(e);
        }
        let _ = File::open(parent).and_then(|d| d.sync_all());
        if src == db_path {
            primary = Some(dest);
        }
    }
    primary.ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::NotFound,
            "v3 database disappeared before backup",
        )
    })
}

pub(super) fn matching_backup(db_path: &Path) -> io::Result<Option<PathBuf>> {
    let (Some(parent), Some(file_name)) = (
        db_path.parent(),
        db_path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned()),
    ) else {
        return Ok(None);
    };
    let prefix = format!("{file_name}.v3-backup-");
    let Ok(entries) = fs::read_dir(parent) else {
        return Ok(None);
    };
    let mut stamps: Vec<String> = entries
        .flatten()
        .filter_map(|entry| entry.file_name().to_str().map(str::to_owned))
        .filter_map(|name| name.strip_prefix(&prefix).map(str::to_owned))
        .filter(|stamp| !stamp.ends_with(".partial"))
        .collect();
    stamps.sort();
    'candidate: for stamp in stamps.iter().rev() {
        for src in sidecar_paths(db_path) {
            let Some(name) = src.file_name().map(|n| n.to_string_lossy().into_owned()) else {
                continue 'candidate;
            };
            let copy = parent.join(format!("{name}.v3-backup-{stamp}"));
            match (src.exists(), copy.exists()) {
                (false, false) => {}
                (true, true) if same_bytes(&src, &copy)? => {}
                _ => continue 'candidate,
            }
        }
        return Ok(Some(parent.join(format!("{file_name}.v3-backup-{stamp}"))));
    }
    Ok(None)
}

pub(super) fn same_bytes(a: &Path, b: &Path) -> io::Result<bool> {
    if fs::metadata(a)?.len() != fs::metadata(b)?.len() {
        return Ok(false);
    }
    let (mut a, mut b) = (
        io::BufReader::new(File::open(a)?),
        io::BufReader::new(File::open(b)?),
    );
    let (mut left, mut right) = (vec![0u8; 1 << 20], vec![0u8; 1 << 20]);
    loop {
        let n = io::Read::read(&mut a, &mut left)?;
        if n == 0 {
            return Ok(true);
        }
        if let (Some(l_slice), Some(r_slice)) = (left.get(..n), right.get_mut(..n)) {
            io::Read::read_exact(&mut b, r_slice)?;
            if l_slice != r_slice {
                return Ok(false);
            }
        } else {
            return Ok(false);
        }
    }
}

pub(super) fn copy_file_fsync(src: &Path, dst: &Path) -> io::Result<()> {
    let mut input = File::open(src)?;
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    let mut output = options.open(dst)?;
    io::copy(&mut input, &mut output)?;
    output.sync_all()
}

#[cfg(unix)]
#[allow(
    unsafe_code,
    reason = "POSIX statvfs(2) FFI queries available filesystem bytes before upgrade"
)]
pub(super) fn free_bytes(dir: &Path) -> Option<u64> {
    use std::os::unix::ffi::OsStrExt;
    let c_path = std::ffi::CString::new(dir.as_os_str().as_bytes()).ok()?;
    let mut stat = std::mem::MaybeUninit::<libc::statvfs>::uninit();
    // SAFETY: c_path is a valid NUL-terminated CString and stat is writable MaybeUninit storage.
    let rc = unsafe { libc::statvfs(c_path.as_ptr(), stat.as_mut_ptr()) };
    if rc != 0 {
        return None;
    }
    // SAFETY: statvfs returned 0 above, initializing stat.
    let stat = unsafe { stat.assume_init() };
    #[allow(
        clippy::useless_conversion,
        reason = "statvfs::f_frsize width varies across Unix targets"
    )]
    let frsize = u64::from(stat.f_frsize);
    #[allow(
        clippy::useless_conversion,
        reason = "statvfs::f_bavail is u32 on macOS and u64 on Linux"
    )]
    let avail = u64::from(stat.f_bavail);
    (frsize != 0).then(|| avail.saturating_mul(frsize))
}

#[cfg(windows)]
#[allow(
    unsafe_code,
    reason = "Win32 GetDiskFreeSpaceExW queries available filesystem bytes before upgrade"
)]
pub(super) fn free_bytes(dir: &Path) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt;

    #[link(name = "kernel32")]
    // SAFETY: GetDiskFreeSpaceExW matches the documented Win32 kernel32 ABI signature.
    unsafe extern "system" {
        fn GetDiskFreeSpaceExW(
            directory_name: *const u16,
            free_bytes_available: *mut u64,
            total_number_of_bytes: *mut u64,
            total_number_of_free_bytes: *mut u64,
        ) -> i32;
    }

    let mut wide: Vec<u16> = dir.as_os_str().encode_wide().collect();
    if wide.is_empty() {
        return None;
    }
    wide.push(0);
    let (mut avail, mut total, mut total_free) = (0u64, 0u64, 0u64);
    // SAFETY: `wide` is a non-empty NUL-terminated UTF-16 buffer and all three out-pointers reference valid stack-allocated u64 variables.
    let ok = unsafe {
        GetDiskFreeSpaceExW(
            wide.as_ptr(),
            &raw mut avail,
            &raw mut total,
            &raw mut total_free,
        )
    };
    (ok != 0).then_some(avail)
}

#[cfg(all(not(unix), not(windows)))]
pub(super) fn free_bytes(_dir: &Path) -> Option<u64> {
    None
}

pub fn write_stderr(line: &str) {
    let mut stderr = io::stderr().lock();
    let _ = writeln!(stderr, "{line}");
    let _ = stderr.flush();
}

pub(super) fn note(log_path: &Path, line: &str) {
    write_stderr(line);
    append_log(log_path, line);
}

pub(super) fn append_log(log_path: &Path, line: &str) {
    if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(log_path) {
        let _ = writeln!(file, "{line}");
        let _ = file.sync_all();
    }
}

pub(super) fn fail(log_path: &Path, detail: impl Into<String>) -> UpgradeError {
    let err = UpgradeError {
        log_path: log_path.to_path_buf(),
        detail: detail.into(),
    };
    append_log(log_path, &err.to_string());
    err
}
