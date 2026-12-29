use std::collections::BTreeSet;
use std::collections::hash_map::RandomState;
use std::fs::{self, File, OpenOptions};
use std::hash::{BuildHasher, Hasher};
#[cfg(unix)]
use std::io::Read;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::Value;

use super::{PassportKeyError, RevocationError};

fn generate_os_csprng_32() -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"vestige-csprng-seed-v2:");
    #[cfg(unix)]
    {
        let mut urandom_buf = [0_u8; 32];
        if let Ok(mut f) = File::open("/dev/urandom")
            && f.read_exact(&mut urandom_buf).is_ok()
        {
            h.update(&urandom_buf);
        }
    }
    // Mix 512 bits of OS-CSPRNG-seeded stdlib SipHash keys (BCryptGenRandom / arc4random / getrandom).
    for idx in 0_u64..8 {
        let rs = RandomState::new();
        let mut sh = rs.build_hasher();
        sh.write_u64(idx ^ u64::from(std::process::id()));
        h.update(&sh.finish().to_le_bytes());
    }
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0_u128, |d| d.as_nanos());
    h.update(&nanos.to_le_bytes());
    *h.finalize().as_bytes()
}

fn derive_from_raw_key_material(raw: &[u8]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"vestige-subagent-passport-root-v2:");
    h.update(raw);
    *h.finalize().as_bytes()
}

/// Fail-closed loader/provisioner for the 32-byte CSPRNG root secret inside `data_dir`.
/// Refuses ephemeral per-process CSPRNG fallbacks and fails on truncated or unreadable key files.
pub fn try_derive_store_passport_secret(data_dir: &Path) -> Result<[u8; 32], PassportKeyError> {
    let base = fs::canonicalize(data_dir).unwrap_or_else(|_| data_dir.to_path_buf());
    for existing_name in ["passport.key", "actor.key", "receipt-signing.key"] {
        let kp = base.join(existing_name);
        match fs::read(&kp) {
            Ok(bytes) if bytes.len() >= 32 => return Ok(derive_from_raw_key_material(&bytes)),
            Ok(bytes) => {
                return Err(PassportKeyError::TruncatedKey(format!(
                    "{} has {} bytes (expected >= 32)",
                    kp.display(),
                    bytes.len()
                )));
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => {
                return Err(PassportKeyError::IoError(format!(
                    "read {} failed: {err}",
                    kp.display()
                )));
            }
        }
    }

    fs::create_dir_all(&base)
        .map_err(|e| PassportKeyError::CreateDirFailed(format!("{}: {e}", base.display())))?;
    let base = fs::canonicalize(&base).unwrap_or(base);
    let key_path = base.join("passport.key");
    match fs::read(&key_path) {
        Ok(bytes) if bytes.len() >= 32 => return Ok(derive_from_raw_key_material(&bytes)),
        Ok(bytes) => {
            return Err(PassportKeyError::TruncatedKey(format!(
                "{} has {} bytes (expected >= 32)",
                key_path.display(),
                bytes.len()
            )));
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => {
            return Err(PassportKeyError::IoError(format!(
                "read {} failed: {err}",
                key_path.display()
            )));
        }
    }

    let fresh = generate_os_csprng_32();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.subsec_nanos());
    let tmp_path = base.join(format!(".passport.key.tmp.{}.{nanos}", std::process::id()));

    let write_res = {
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        opts.open(&tmp_path).and_then(|mut f| {
            f.write_all(&fresh)?;
            f.sync_all()
        })
    };
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path); // SILENT-OK: best-effort temp cleanup after error
        return Err(PassportKeyError::IoError(format!(
            "write temp key {} failed: {err}",
            tmp_path.display()
        )));
    }

    // Atomic link ensures concurrent first-boot readers never observe a 0-byte key file.
    if let Err(link_err) = fs::hard_link(&tmp_path, &key_path)
        && !key_path.exists()
        && let Err(ren_err) = fs::rename(&tmp_path, &key_path)
    {
        let _ = fs::remove_file(&tmp_path); // SILENT-OK: best-effort temp cleanup after failed install
        return Err(PassportKeyError::IoError(format!(
            "install passport key {} failed (link: {link_err}; rename: {ren_err})",
            key_path.display()
        )));
    }
    let _ = fs::remove_file(&tmp_path); // SILENT-OK: temp hard-link alias removed after install

    let bytes = fs::read(&key_path).map_err(|e| {
        PassportKeyError::IoError(format!("re-read {} failed: {e}", key_path.display()))
    })?;
    if bytes.len() < 32 {
        return Err(PassportKeyError::TruncatedKey(format!(
            "{} has {} bytes (expected >= 32)",
            key_path.display(),
            bytes.len()
        )));
    }
    Ok(derive_from_raw_key_material(&bytes))
}

fn revocation_lock_path(data_dir: &Path) -> PathBuf {
    data_dir.join("reflex").join(".revocation.lock")
}

fn revocation_ledger_path(data_dir: &Path) -> PathBuf {
    data_dir.join("reflex").join("revoked-passports.json")
}

fn read_revoked_set_unlocked(data_dir: &Path) -> Result<BTreeSet<String>, RevocationError> {
    let mut set = BTreeSet::new();
    let ledger_path = revocation_ledger_path(data_dir);
    match fs::read_to_string(&ledger_path) {
        Ok(raw) => {
            let parsed: BTreeSet<String> = serde_json::from_str(&raw).map_err(|e| {
                RevocationError::CorruptJson(format!("{}: {e}", ledger_path.display()))
            })?;
            set.extend(parsed);
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => {
            return Err(RevocationError::IoError(format!(
                "read {} failed: {err}",
                ledger_path.display()
            )));
        }
    }
    let rt_path = data_dir.join("reflex/kernel-runtime.json");
    match fs::read_to_string(&rt_path) {
        Ok(rt_raw) => {
            let val: Value = serde_json::from_str(&rt_raw)
                .map_err(|e| RevocationError::CorruptJson(format!("{}: {e}", rt_path.display())))?;
            for key in ["revoked_passports", "revokedPassports"] {
                if let Some(arr) = val.get(key).and_then(Value::as_array) {
                    for item in arr.iter().filter_map(Value::as_str) {
                        set.insert(item.to_string());
                    }
                } else if let Some(obj) = val.get(key).and_then(Value::as_object) {
                    for k in obj.keys() {
                        set.insert(k.clone());
                    }
                }
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => {
            return Err(RevocationError::IoError(format!(
                "read {} failed: {err}",
                rt_path.display()
            )));
        }
    }
    Ok(set)
}

/// Atomically and linearizably records `passport_id` in `<data_dir>/reflex/revoked-passports.json`.
/// Returns `Ok(true)` if newly revoked, or `Ok(false)` if already present in the revocation ledger.
pub fn revoke_passport(data_dir: &Path, passport_id: &str) -> Result<bool, String> {
    let trimmed = passport_id.trim();
    if trimmed.is_empty() {
        return Err("empty passport_id".to_string());
    }
    let reflex_dir = data_dir.join("reflex");
    fs::create_dir_all(&reflex_dir).map_err(|e| format!("create reflex dir failed: {e}"))?;
    let lock_file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(revocation_lock_path(data_dir))
        .map_err(|e| format!("open revocation lock failed: {e}"))?;
    lock_file
        .lock()
        .map_err(|e| format!("acquire revocation lock failed: {e}"))?;

    let mut set = read_revoked_set_unlocked(data_dir).map_err(|e| e.to_string())?;
    let newly_inserted = set.insert(trimmed.to_string());
    let json =
        serde_json::to_vec(&set).map_err(|e| format!("serialize revocation ledger failed: {e}"))?;
    let ledger_path = revocation_ledger_path(data_dir);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.subsec_nanos());
    let tmp = reflex_dir.join(format!(
        ".revoked-passports.json.tmp.{}.{nanos}",
        std::process::id()
    ));
    {
        let mut f = File::create(&tmp).map_err(|e| format!("create temp ledger failed: {e}"))?;
        f.write_all(&json)
            .map_err(|e| format!("write temp ledger failed: {e}"))?;
        if let Err(e) = f.sync_all() {
            let _ = fs::remove_file(&tmp); // SILENT-OK: best-effort tmp cleanup before returning sync error
            return Err(format!("sync temp ledger failed: {e}"));
        }
    }
    fs::rename(&tmp, &ledger_path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("rename revocation ledger failed: {e}")
    })?;
    let _ = lock_file.unlock();
    Ok(newly_inserted)
}

/// Fail-closed revocation check distinguishing absent ledger from corrupt or locked failures.
pub fn try_is_passport_revoked(
    data_dir: &Path,
    passport_id: &str,
) -> Result<bool, RevocationError> {
    let trimmed = passport_id.trim();
    if trimmed.is_empty() {
        return Ok(true);
    }
    let lock_path = revocation_lock_path(data_dir);
    if lock_path.exists() {
        let lock_file = OpenOptions::new()
            .read(true)
            .open(&lock_path)
            .map_err(|e| {
                RevocationError::LockError(format!("open {} failed: {e}", lock_path.display()))
            })?;
        lock_file.lock_shared().map_err(|e| {
            RevocationError::LockError(format!("lock_shared {} failed: {e}", lock_path.display()))
        })?;
        let res = read_revoked_set_unlocked(data_dir).map(|s| s.contains(trimmed));
        let _ = lock_file.unlock();
        return res;
    }
    read_revoked_set_unlocked(data_dir).map(|s| s.contains(trimmed))
}

/// Checks the live revocation ledger under shared file lock; fails closed (`true`) on error.
pub fn is_passport_revoked(data_dir: &Path, passport_id: &str) -> bool {
    try_is_passport_revoked(data_dir, passport_id).unwrap_or(true)
}
