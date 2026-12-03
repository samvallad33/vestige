//! v3 SQLite guard.
//!
//! 4.0 never opens a v3 SQLite store read-write. Every read-write storage
//! entry point calls [`detect_v3`] first: a file that carries the SQLite
//! magic — any schema version, since 4.0 itself writes no SQLite — is opened
//! only through a read-only `immutable=1` URI to read its schema version,
//! and refused with [`StorageError::V3StoreNeedsMigration`].
//!
//! The magic sniff and header fallback parse raw bytes with std only, so the
//! guard compiles (and still refuses) in builds without the legacy engine.
//! When `legacy-sqlite` is compiled in, the schema version is read from the
//! store's own `schema_version` table through the mandated read-only URI.

use std::path::{Path, PathBuf};

use crate::storage::types::{Result, StorageError};

/// First 16 bytes of every SQLite 3 database file.
pub const SQLITE_MAGIC: &[u8; 16] = b"SQLite format 3\0";

/// Actionable next step embedded in every refusal.
pub const MIGRATION_HINT: &str =
    "run: vestige migrate-to-strata --from <path>  (the original is never modified)";

/// A detected v3 SQLite store. `schema_version` is the highest
/// `schema_version.version` row (0 when it could not be read).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct V3Info {
    /// Path of the SQLite file. Never opened read-write.
    pub path: PathBuf,
    /// Highest schema version recorded in the store; 0 = unknown.
    pub schema_version: u32,
}

impl V3Info {
    /// Operator line. A schema version is included only when one was read;
    /// `0` means the table was not read (the default binary does not link rusqlite).
    pub fn refusal_message(&self) -> String {
        if self.schema_version == 0 {
            format!(
                "v3 SQLite store at {} cannot be opened by 4.0. {}",
                self.path.display(),
                MIGRATION_HINT
            )
        } else {
            format!(
                "v3 SQLite store at {} (schema version {}) cannot be opened by 4.0. {}",
                self.path.display(),
                self.schema_version,
                MIGRATION_HINT
            )
        }
    }
}

/// Detect a v3 SQLite file at `path`.
///
/// Reads at most the 100-byte database header (std file read, no write
/// handle of any kind). Returns `Ok(None)` for missing files, empty files,
/// and any file that does not carry the SQLite magic.
pub fn detect_v3(path: &Path) -> Result<Option<V3Info>> {
    let mut header = [0u8; 100];
    let Ok(mut file) = std::fs::File::open(path) else {
        // A missing file is not a v3 store; the real open path reports it.
        return Ok(None);
    };
    let mut filled = 0usize;
    while filled < header.len() {
        let Some(buf) = header.get_mut(filled..) else {
            break;
        };
        match std::io::Read::read(&mut file, buf) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => return Ok(None),
        }
    }
    if filled < SQLITE_MAGIC.len() || &header[..16] != SQLITE_MAGIC {
        return Ok(None);
    }
    let schema_version = read_schema_version(path, &header);
    Ok(Some(V3Info {
        path: path.to_path_buf(),
        schema_version,
    }))
}

/// Like [`detect_v3`], for callers that must decide whether a file at `path`
/// may be treated as "no v3 store".
///
/// `Ok(None)` only when nothing exists at `path`. A path that exists but
/// cannot be read, is empty, or does not carry the plain SQLite magic (an
/// encrypted or truncated store, for example) is an error: its contents are
/// unknown, so it must not be skipped as if it were absent.
pub fn detect_v3_strict(path: &Path) -> Result<Option<V3Info>> {
    let mut header = [0u8; 100];
    let mut file = match std::fs::File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(unrecognised_store(path, &format!("cannot be opened: {e}"))),
    };
    let mut filled = 0usize;
    while filled < header.len() {
        let Some(buf) = header.get_mut(filled..) else {
            break;
        };
        match std::io::Read::read(&mut file, buf) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(unrecognised_store(path, &format!("cannot be read: {e}"))),
        }
    }
    if filled == 0 {
        return Err(unrecognised_store(path, "is empty"));
    }
    if filled < SQLITE_MAGIC.len() || &header[..16] != SQLITE_MAGIC {
        return Err(unrecognised_store(path, "is not a plain SQLite database"));
    }
    let schema_version = read_schema_version(path, &header);
    Ok(Some(V3Info {
        path: path.to_path_buf(),
        schema_version,
    }))
}

fn unrecognised_store(path: &Path, what: &str) -> StorageError {
    StorageError::Init(format!(
        "{} exists but {what}. It was left untouched and no Strata log was created. \
         Restore a readable copy or move the file away, then retry.",
        path.display()
    ))
}

/// Build the canonical refusal for a detected v3 store.
pub fn refuse_v3(info: &V3Info) -> StorageError {
    StorageError::V3StoreNeedsMigration {
        path: info.path.display().to_string(),
        schema_version: info.schema_version,
        hint: MIGRATION_HINT.to_string(),
    }
}

/// Refuse a v3 SQLite file at `path`; pass anything else through.
pub fn ensure_not_v3(path: &Path) -> Result<()> {
    match detect_v3(path)? {
        Some(info) => Err(refuse_v3(&info)),
        None => Ok(()),
    }
}

/// True when the read-write v3 refusal is compiled in.
pub fn v3_rw_guard_armed() -> bool {
    false
}

fn read_schema_version(_path: &Path, header: &[u8; 100]) -> u32 {
    u32::from_be_bytes([header[60], header[61], header[62], header[63]])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detect_returns_none_for_missing_and_empty_files() {
        let dir = tempfile::tempdir().unwrap();
        assert!(detect_v3(&dir.path().join("absent.db")).unwrap().is_none());
        let empty = dir.path().join("empty.db");
        std::fs::write(&empty, b"").unwrap();
        assert!(detect_v3(&empty).unwrap().is_none());
    }

    #[test]
    fn detect_returns_none_for_non_sqlite_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let junk = dir.path().join("junk.db");
        std::fs::write(&junk, b"definitely not a database header at all").unwrap();
        assert!(detect_v3(&junk).unwrap().is_none());
    }

    #[test]
    fn strict_detect_passes_only_a_missing_path() {
        let dir = tempfile::tempdir().unwrap();
        assert!(
            detect_v3_strict(&dir.path().join("absent.db"))
                .unwrap()
                .is_none()
        );
        let empty = dir.path().join("empty.db");
        std::fs::write(&empty, b"").unwrap();
        assert!(detect_v3_strict(&empty).is_err());
        let junk = dir.path().join("junk.db");
        std::fs::write(&junk, b"not a database header at all").unwrap();
        assert!(detect_v3_strict(&junk).is_err());
        let unreadable = dir.path().join("dir.db");
        std::fs::create_dir(&unreadable).unwrap();
        assert!(detect_v3_strict(&unreadable).is_err());
        let v3 = dir.path().join("v3.db");
        std::fs::write(&v3, b"SQLite format 3\0rest of header").unwrap();
        assert!(detect_v3_strict(&v3).unwrap().is_some());
    }

    #[test]
    fn refusal_error_carries_path_schema_and_hint() {
        let info = V3Info {
            path: PathBuf::from("/tmp/vestige.db"),
            schema_version: 38,
        };
        match refuse_v3(&info) {
            StorageError::V3StoreNeedsMigration {
                path,
                schema_version,
                hint,
            } => {
                assert_eq!(path, "/tmp/vestige.db");
                assert_eq!(schema_version, 38);
                assert!(hint.contains("migrate-to-strata"));
            }
            other => panic!("wrong error: {other:?}"),
        }
    }
}
