use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs::{self, File, OpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use sha2::Digest as _;

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

pub fn blake3_hex(bytes: &[u8]) -> String {
    blake3::hash(bytes).to_hex().to_string()
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(64);
    for b in sha2::Sha256::digest(bytes) {
        let _ = write!(out, "{b:02x}"); // SILENT-OK: fmt::Write to String cannot fail
    }
    out
}

pub fn dual_digest(bytes: &[u8]) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    map.insert("blake3".to_string(), blake3_hex(bytes));
    map.insert("sha256".to_string(), sha256_hex(bytes));
    map
}

pub fn now_ms() -> u64 {
    match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(d) => u64::try_from(d.as_millis()).unwrap_or(u64::MAX),
        Err(_) => 0,
    }
}

pub fn compute_tree_digest(files: &[(String, String)]) -> String {
    let mut sorted: Vec<(&str, &str)> = files
        .iter()
        .map(|(p, h)| (p.as_str(), h.as_str()))
        .collect();
    sorted.sort_unstable();
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"vestige:ablate-tree:v1\0");
    for (rel, hex) in sorted {
        hasher.update((rel.len() as u64).to_le_bytes().as_slice());
        hasher.update(rel.as_bytes());
        hasher.update(b":");
        hasher.update(hex.as_bytes());
        hasher.update(b"\n");
    }
    hasher.finalize().to_hex().to_string()
}

fn is_retryable_win_lock(err: &std::io::Error) -> bool {
    matches!(err.raw_os_error(), Some(5 | 32))
}

/// Windows 11 safe atomic write:
/// - No-op if existing file hashes identically to `bytes` (preserves mtime).
/// - Temp file created beside `path` on the same NTFS volume.
/// - `write_all` + `sync_all` completed before drop.
/// - Bounded jittered exponential backoff (8 retries, 5 ms -> 200 ms) on Windows error 5 / 32.
pub fn atomic_write_file_safe(path: &Path, bytes: &[u8]) -> Result<bool, String> {
    if let Ok(existing) = fs::read(path)
        && blake3::hash(&existing) == blake3::hash(bytes)
    {
        return Ok(false);
    }
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("create_dir_all `{}` failed: {e}", parent.display()))?;
    }
    let tmp_path = sibling_temp_path(path);
    {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
            .map_err(|e| format!("open temp `{}` failed: {e}", tmp_path.display()))?;
        if let Err(err) = file.write_all(bytes).and_then(|()| file.sync_all()) {
            drop(file);
            let _ = fs::remove_file(&tmp_path); // SILENT-OK: temp cleanup before returning write error
            return Err(format!(
                "write/sync temp `{}` failed: {err}",
                tmp_path.display()
            ));
        }
    }
    let mut delay_ms = 5u64;
    let mut last_err: Option<std::io::Error> = None;
    for attempt in 0..8u32 {
        match fs::rename(&tmp_path, path) {
            Ok(()) => return Ok(true),
            Err(err) if attempt < 7 && is_retryable_win_lock(&err) => {
                let jitter = (TMP_SEQ.fetch_add(1, Ordering::Relaxed) % 7) + 1;
                thread::sleep(Duration::from_millis(delay_ms.saturating_add(jitter)));
                delay_ms = delay_ms.saturating_mul(2).min(200);
                last_err = Some(err);
            }
            Err(err) => {
                last_err = Some(err);
                break;
            }
        }
    }
    let _ = fs::remove_file(&tmp_path); // SILENT-OK: temp cleanup after exhausted rename retries
    Err(format!(
        "atomic rename `{}` -> `{}` failed: {}",
        tmp_path.display(),
        path.display(),
        last_err.map_or_else(|| "unknown error".to_string(), |e| e.to_string())
    ))
}

fn sibling_temp_path(path: &Path) -> PathBuf {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("file");
    let pid = std::process::id();
    let stamp = now_ms();
    path.with_file_name(format!(".{name}.vestige-tmp-{pid}-{stamp}-{seq}"))
}

pub struct AdvisoryLock(PathBuf);

impl AdvisoryLock {
    pub fn try_acquire(lock_path: &Path) -> Result<Self, String> {
        if let Some(parent) = lock_path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create lock dir `{}` failed: {e}", parent.display()))?;
        }
        let mut f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(lock_path)
            .map_err(|e| format!("ablate lock held `{}`: {e}", lock_path.display()))?;
        let _ = writeln!(f, "{}", std::process::id()); // SILENT-OK: diagnostic pid marker inside lock file
        let _ = f.flush(); // SILENT-OK: best-effort flush of pid marker
        Ok(Self(lock_path.to_path_buf()))
    }
}

impl Drop for AdvisoryLock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0); // SILENT-OK: advisory lock cleanup on drop
    }
}

pub fn ensure_blob(ablate_dir: &Path, bytes: &[u8]) -> Result<String, String> {
    let hex = blake3_hex(bytes);
    let blob_path = ablate_dir.join("blobs").join(&hex);
    if !blob_path.is_file() {
        atomic_write_file_safe(&blob_path, bytes)?;
    }
    Ok(hex)
}

pub fn read_blob(ablate_dir: &Path, hex: &str) -> Result<Vec<u8>, String> {
    if hex.len() != 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("invalid blob digest `{hex}`"));
    }
    let blob_path = ablate_dir.join("blobs").join(hex);
    let bytes = fs::read(&blob_path)
        .map_err(|e| format!("read blob `{}` failed: {e}", blob_path.display()))?;
    if blake3_hex(&bytes) != hex {
        return Err(format!("blob integrity mismatch for `{hex}`"));
    }
    Ok(bytes)
}

pub fn read_file_lossy_bytes(path: &Path) -> Result<Vec<u8>, String> {
    File::open(path)
        .and_then(|mut f| {
            let mut buf = Vec::new();
            std::io::Read::read_to_end(&mut f, &mut buf)?;
            Ok(buf)
        })
        .map_err(|e| format!("read `{}` failed: {e}", path.display()))
}
