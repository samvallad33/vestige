//! Signed owner waiver store (`<data_dir>/reflex/waivers.json`).
//!
//! Only the human owner in an interactive terminal may write a waiver via `vestige waive <id>`.
//! Both `vestige-hook` and `vestige-mcp` verify the keyed BLAKE3 MAC against
//! `<data_dir>/rules/offline.key` before honoring any waiver entry.

use std::fmt::Write as _;
use std::fs;
use std::io::Write;
#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use chrono::Utc;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WaiverEntry {
    pub id: String,
    #[serde(default)]
    pub reason: String,
    #[serde(default)]
    pub created_at_utc: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct WaiverFile {
    version: u32,
    #[serde(default)]
    entries: Vec<WaiverEntry>,
    #[serde(default)]
    mac_blake3: String,
}

#[derive(Serialize)]
struct WaiverPayload<'a> {
    version: u32,
    entries: &'a [WaiverEntry],
}

pub fn waivers_path(data_dir: &Path) -> PathBuf {
    data_dir.join("reflex").join("waivers.json")
}

pub fn offline_key_path(data_dir: &Path) -> PathBuf {
    data_dir.join("rules").join("offline.key")
}

pub fn short_waiver_id(prefix: &str, raw_key: &str) -> String {
    let hex = blake3::hash(raw_key.as_bytes()).to_hex().to_string();
    let short = hex.get(..8).unwrap_or(hex.as_str());
    format!("{prefix}-{short}")
}

fn read_existing_offline_key(data_dir: &Path) -> Result<[u8; 32], String> {
    let key_path = offline_key_path(data_dir);
    let bytes = fs::read(&key_path).map_err(|e| {
        format!(
            "OP-WAIVER-CORRUPT: cannot read `{}` ({e}); refusing unverified waivers",
            key_path.display()
        )
    })?;
    if bytes.len() != 32 {
        return Err(format!(
            "OP-WAIVER-CORRUPT: invalid `{}` length ({}); expected 32 bytes",
            key_path.display(),
            bytes.len()
        ));
    }
    let mut key = [0u8; 32];
    key.copy_from_slice(&bytes);
    Ok(key)
}

fn compute_waiver_mac_hex(
    key: &[u8; 32],
    version: u32,
    entries: &[WaiverEntry],
) -> Result<String, String> {
    let payload = serde_json::to_vec(&WaiverPayload { version, entries })
        .map_err(|e| format!("OP-WAIVER-CORRUPT: serialize waiver payload failed ({e})"))?;
    let mut h = blake3::Hasher::new_keyed(key);
    h.update(b"vestige:waivers:v2\0");
    h.update(&payload);
    let mac = h.finalize();
    let mut out = String::with_capacity(64);
    for b in mac.as_bytes() {
        let _ = write!(out, "{b:02x}"); // SILENT-OK: writing to a String cannot fail
    }
    Ok(out)
}

fn constant_time_eq_ascii(a: &str, b: &str) -> bool {
    let ab = a.trim().as_bytes();
    let bb = b.trim().as_bytes();
    if ab.len() != bb.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in ab.iter().zip(bb.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

pub fn load_active_waivers(data_dir: &Path) -> Result<Vec<WaiverEntry>, String> {
    let path = waivers_path(data_dir);
    let meta = match fs::symlink_metadata(&path) {
        Ok(m) => m,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(err) => {
            return Err(format!(
                "OP-WAIVER-CORRUPT: cannot inspect `{}` ({err})",
                path.display()
            ));
        }
    };
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err(format!(
            "OP-WAIVER-CORRUPT: `{}` must be a regular file",
            path.display()
        ));
    }
    let raw = fs::read_to_string(&path).map_err(|e| {
        format!(
            "OP-WAIVER-CORRUPT: failed reading `{}` ({e})",
            path.display()
        )
    })?;
    let file: WaiverFile = serde_json::from_str(&raw).map_err(|e| {
        format!(
            "OP-WAIVER-CORRUPT: corrupt JSON in `{}` ({e})",
            path.display()
        )
    })?;
    if file.version == 1 {
        return Err(format!(
            "OP-WAIVER-CORRUPT: unsigned v1 waivers in `{}` are rejected; regenerate signed v2 waivers via `vestige waive`",
            path.display()
        ));
    }
    if file.version != 2 {
        return Err(format!(
            "OP-WAIVER-CORRUPT: unsupported waivers version {} in `{}`",
            file.version,
            path.display()
        ));
    }
    let key = read_existing_offline_key(data_dir)?;
    let expected = compute_waiver_mac_hex(&key, file.version, &file.entries)?;
    if !constant_time_eq_ascii(&file.mac_blake3, &expected) {
        return Err(format!(
            "OP-WAIVER-CORRUPT: BLAKE3 MAC mismatch on `{}`; ignoring unsigned edits and blocking fail-closed",
            path.display()
        ));
    }
    Ok(file.entries)
}

static NONCE: AtomicU64 = AtomicU64::new(1);

fn acquire_waivers_lock(data_dir: &Path) -> Result<fs::File, String> {
    let dir = data_dir.join("reflex");
    fs::create_dir_all(&dir).map_err(|e| format!("create reflex dir {}: {e}", dir.display()))?;
    let lock_path = dir.join("waivers.lock");
    let file = fs::File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&lock_path)
        .map_err(|e| format!("open waivers lock {} failed: {e}", lock_path.display()))?;
    file.lock()
        .map_err(|e| format!("acquire waivers lock {} failed: {e}", lock_path.display()))?;
    Ok(file)
}

pub fn add_owner_waiver_with_key(
    data_dir: &Path,
    new_key: &[u8; 32],
    id: &str,
    reason: &str,
) -> Result<WaiverEntry, String> {
    let clean_id = id.trim();
    if clean_id.is_empty() {
        return Err("waiver id cannot be empty".to_string());
    }
    let _lock = acquire_waivers_lock(data_dir)?;
    let key_path = offline_key_path(data_dir);
    let key: [u8; 32] = match fs::read(&key_path) {
        Ok(existing) if existing.len() == 32 => {
            let mut arr = [0u8; 32];
            arr.copy_from_slice(&existing);
            arr
        }
        Ok(_) => {
            return Err(format!(
                "invalid `{}` key file; refusing to overwrite existing key",
                key_path.display()
            ));
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            if let Some(parent) = key_path.parent() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("create rules dir {}: {e}", parent.display()))?;
            }
            let mut opts = fs::OpenOptions::new();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            opts.mode(0o600);
            let write_res = opts.open(&key_path).and_then(|mut f| {
                f.write_all(new_key)?;
                f.sync_all()
            });
            if let Err(e) = write_res {
                let _ = fs::remove_file(&key_path); // SILENT-OK: cleanup partial key file on error
                return Err(format!("write `{}` failed: {e}", key_path.display()));
            }
            *new_key
        }
        Err(err) => {
            return Err(format!("read `{}` failed: {err}", key_path.display()));
        }
    };

    let mut entries = load_active_waivers(data_dir)?;
    let entry = WaiverEntry {
        id: clean_id.to_string(),
        reason: reason.trim().to_string(),
        created_at_utc: Utc::now().to_rfc3339(),
    };
    entries.retain(|e| !e.id.trim().eq_ignore_ascii_case(clean_id));
    entries.push(entry.clone());

    let mac_blake3 = compute_waiver_mac_hex(&key, 2, &entries)?;
    let wf = WaiverFile {
        version: 2,
        entries,
        mac_blake3,
    };
    let path = waivers_path(data_dir);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("create reflex dir {}: {e}", parent.display()))?;
    }
    let n = NONCE.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_extension(format!("tmp.{}.{n}", std::process::id()));
    let body = serde_json::to_string_pretty(&wf).map_err(|e| format!("serialize: {e}"))?;
    fs::write(&tmp, &body).map_err(|e| format!("write {}: {e}", tmp.display()))?;
    let mut last_err = None;
    let backoffs = [5u64, 10, 20, 40, 80, 160];
    let mut renamed = false;
    for attempt in 0..=backoffs.len() {
        match fs::rename(&tmp, &path) {
            Ok(()) => {
                renamed = true;
                break;
            }
            Err(err)
                if attempt < backoffs.len()
                    && (err.kind() == std::io::ErrorKind::PermissionDenied
                        || matches!(err.raw_os_error(), Some(5 | 32 | 33))) =>
            {
                last_err = Some(err);
                if let Some(&ms) = backoffs.get(attempt) {
                    std::thread::sleep(std::time::Duration::from_millis(ms));
                }
            }
            Err(err) => {
                last_err = Some(err);
                break;
            }
        }
    }
    if !renamed {
        let _ = fs::remove_file(&tmp); // SILENT-OK: leftover temp file only; the rename error is reported
        let detail = last_err.map_or_else(|| "unknown error".to_string(), |e| e.to_string());
        return Err(format!(
            "rename {} -> {}: {detail}",
            tmp.display(),
            path.display()
        ));
    }
    Ok(entry)
}

pub fn is_waived(waivers: &[WaiverEntry], candidates: &[&str]) -> bool {
    waivers.iter().any(|w| {
        let wid = w.id.trim();
        !wid.is_empty()
            && candidates
                .iter()
                .map(|c| c.trim())
                .filter(|c| !c.is_empty())
                .any(|c| wid.eq_ignore_ascii_case(c))
    })
}
