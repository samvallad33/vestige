//! Receipt signing-seed sidecar loader.

use super::{Result, StorageError};
use std::path::Path;

#[cfg(unix)]
fn validate_secure_entry(path: &Path, expect_dir: bool, label: &str) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;
    let meta = std::fs::symlink_metadata(path)
        .map_err(|e| StorageError::Init(format!("stat {label}: {e}")))?;
    let kind_ok = !meta.file_type().is_symlink()
        && if expect_dir {
            meta.is_dir()
        } else {
            meta.is_file()
        };
    if !kind_ok {
        let exp = if expect_dir {
            "a non-symlink directory"
        } else {
            "a regular non-symlink file"
        };
        return Err(StorageError::Init(format!("receipt {label} must be {exp}")));
    }
    if meta.permissions().mode() & 0o077 != 0 {
        return Err(StorageError::Init(format!(
            "receipt {label} permissions must not grant group/other access"
        )));
    }
    Ok(())
}

#[cfg(unix)]
pub fn load_receipt_signing_seed(path: &Path) -> Result<[u8; 32]> {
    use std::io::Read;
    validate_secure_entry(path, false, "signing-key sidecar")?;
    if let Some(dir) = path.parent() {
        validate_secure_entry(dir, true, "signing-key directory")?;
    }
    let mut seed = [0_u8; 32];
    let mut file = std::fs::File::open(path)
        .map_err(|e| StorageError::Init(format!("open signing-key sidecar: {e}")))?;
    file.read_exact(&mut seed)
        .map_err(|e| StorageError::Init(format!("read signing-key seed: {e}")))?;
    let mut trailing = [0_u8; 1];
    if file
        .read(&mut trailing)
        .map_err(|e| StorageError::Init(format!("read signing-key trailer: {e}")))?
        != 0
    {
        return Err(StorageError::Init(
            "receipt signing-key sidecar must contain exactly 32 bytes".into(),
        ));
    }
    Ok(seed)
}

#[cfg(not(unix))]
pub fn load_receipt_signing_seed(_path: &Path) -> Result<[u8; 32]> {
    Err(StorageError::Init(
        "secure receipt signing-key sidecar loading currently requires Unix permission semantics"
            .into(),
    ))
}
