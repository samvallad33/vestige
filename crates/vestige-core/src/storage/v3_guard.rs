//! v3 legacy format guard — detects and refuses unmigrated stores read-only.

use std::io::Read;
use std::path::{Path, PathBuf};

use crate::storage::types::{Result, StorageError};

pub const SQLITE_MAGIC: &[u8; 16] = b"SQLite format 3\0";
pub const MIGRATION_HINT: &str =
    "run: vestige migrate-to-strata --from <path>  (the original is never modified)";

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct V3Info {
    pub path: PathBuf,
    pub schema_version: u32,
}

impl V3Info {
    pub fn refusal_message(&self) -> String {
        if self.schema_version == 0 {
            format!(
                "v3 SQLite store at {} cannot be opened by 4.0. {MIGRATION_HINT}",
                self.path.display()
            )
        } else {
            format!(
                "v3 SQLite store at {} (schema version {}) cannot be opened by 4.0. {MIGRATION_HINT}",
                self.path.display(),
                self.schema_version
            )
        }
    }
}

fn read_header(file: &mut std::fs::File) -> std::io::Result<([u8; 100], usize)> {
    let mut header = [0u8; 100];
    let mut filled = 0usize;
    while let Some(buf) = header.get_mut(filled..) {
        if buf.is_empty() {
            break;
        }
        match file.read(buf) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok((header, filled))
}

pub fn detect_v3(path: &Path) -> Result<Option<V3Info>> {
    let Ok(mut file) = std::fs::File::open(path) else {
        return Ok(None);
    };
    let Ok((header, filled)) = read_header(&mut file) else {
        return Ok(None);
    };
    if filled < SQLITE_MAGIC.len() || !header.starts_with(SQLITE_MAGIC) {
        return Ok(None);
    }
    Ok(Some(V3Info {
        path: path.to_path_buf(),
        schema_version: read_schema_version(&header),
    }))
}

pub fn detect_v3_strict(path: &Path) -> Result<Option<V3Info>> {
    let mut file = match std::fs::File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(unrecognised_store(path, &format!("cannot be opened: {e}"))),
    };
    let (header, filled) = read_header(&mut file)
        .map_err(|e| unrecognised_store(path, &format!("cannot be read: {e}")))?;
    if filled == 0 {
        return Err(unrecognised_store(path, "is empty"));
    }
    if filled < SQLITE_MAGIC.len() || !header.starts_with(SQLITE_MAGIC) {
        return Err(unrecognised_store(path, "is not a plain SQLite database"));
    }
    Ok(Some(V3Info {
        path: path.to_path_buf(),
        schema_version: read_schema_version(&header),
    }))
}

fn unrecognised_store(path: &Path, what: &str) -> StorageError {
    StorageError::Init(format!(
        "{} exists but {what}. It was left untouched and no Strata log was created. \
         Restore a readable copy or move the file away, then retry.",
        path.display()
    ))
}

pub fn refuse_v3(info: &V3Info) -> StorageError {
    StorageError::V3StoreNeedsMigration {
        path: info.path.display().to_string(),
        schema_version: info.schema_version,
        hint: MIGRATION_HINT.to_string(),
    }
}

pub fn ensure_not_v3(path: &Path) -> Result<()> {
    detect_v3(path)?.map_or(Ok(()), |info| Err(refuse_v3(&info)))
}

pub fn v3_rw_guard_armed() -> bool {
    false
}

fn read_schema_version(header: &[u8; 100]) -> u32 {
    header
        .get(60..64)
        .and_then(|s| <[u8; 4]>::try_from(s).ok())
        .map_or(0, u32::from_be_bytes)
}
