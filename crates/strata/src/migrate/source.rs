//! Read-only source loading (portable-archive JSON or immutable SQLite URI).

use std::path::{Path, PathBuf};

use vestige_core::storage::PortableArchive;
pub use vestige_core::storage::PortableValue;

use crate::migrate::MigrationError;

mod row;
mod scratch;
mod sqlite;

pub use row::{Row, parse_tags, table, timestamp_ms};
pub use scratch::Scratch;
pub use sqlite::{is_sqlite_file, open_readonly, verify_envelope_chain};

use scratch::copy_private;
use sqlite::{finish_snapshot, query_table_exists, read_schema_version, resolve_source, sidecar};

/// Portable-archive format identifier.
pub const PORTABLE_ARCHIVE_FORMAT: &str = "vestige.portable.v1";

/// SQLite file magic (first 16 bytes of every SQLite 3 database).
pub const SQLITE_MAGIC: &[u8; 16] = b"SQLite format 3\0";

/// Tables mirrored into the snapshot in canonical order (`node_embeddings` is excluded so vector blobs are never read).
const PORTABLE_TABLES: &[&str] = &[
    "knowledge_nodes",
    "fsrs_cards",
    "memory_states",
    "memory_connections",
    "memory_access_log",
    "state_transitions",
    "intentions",
    "code_memory_anchors",
    "insights",
    "sessions",
    "fsrs_config",
    "consolidation_history",
    "dream_history",
    "retention_snapshots",
    "sync_tombstones",
    "deletion_tombstones",
    "composition_events",
    "composition_members",
    "composition_outcomes",
];

/// Everything the migration needs from one source store.
pub struct SourceSnapshot {
    pub archive: PortableArchive,
    pub schema_version: u32,
    pub envelope_head: Option<String>,
    pub dropped_vectors: u64,
    pub walk_receipts: Vec<WalkReceiptRow>,
    pub table_counts: Vec<(String, u64)>,
    pub all_nonempty_tables: Vec<(String, Option<u64>)>,
}

/// One V40 `walk_receipts` row; becomes a reference node in the log.
pub struct WalkReceiptRow {
    pub receipt_id: String,
    pub digest: String,
    pub canonical_json: String,
    pub engine_version: String,
    pub created_ms: i64,
}

/// Resolved source files (after any `--accept-wal-snapshot` copy).
pub struct SourceFiles {
    pub db: PathBuf,
    pub wal: Option<PathBuf>,
    pub shm: Option<PathBuf>,
    pub guard: GuardFiles,
}

/// Original db + sidecars covered by the source-change guard.
#[derive(Clone)]
pub struct GuardFiles {
    pub db: PathBuf,
    pub wal: Option<PathBuf>,
    pub shm: Option<PathBuf>,
}

impl GuardFiles {
    /// Canonical BLAKE3 over db → wal → shm (only existing files).
    pub fn blake3_hex(&self) -> Result<String, MigrationError> {
        let mut hasher = blake3::Hasher::new();
        for (tag, path) in [
            ("db", Some(&self.db)),
            ("wal", self.wal.as_ref()),
            ("shm", self.shm.as_ref()),
        ] {
            let Some(path) = path else { continue };
            let bytes = match std::fs::read(path) {
                Ok(b) => b,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                Err(e) => return Err(e.into()),
            };
            hasher.update(format!("{tag}:{}:", bytes.len()).as_bytes());
            hasher.update(&bytes);
        }
        Ok(hasher.finalize().to_hex().to_string())
    }
}

impl SourceFiles {
    /// Canonical BLAKE3 over the original db → wal → shm.
    pub fn blake3_hex(&self) -> Result<String, MigrationError> {
        self.guard.blake3_hex()
    }
}

/// Resolve `<source>`, enforce WAL policy, and snapshot-copy when `accept_wal` is set.
pub fn prepare_source(
    source: &Path,
    accept_wal: bool,
    scratch: &mut Scratch,
) -> Result<(SourceFiles, bool), MigrationError> {
    let db = resolve_source(source)?;
    if !is_sqlite_file(&db)? {
        return Ok((
            SourceFiles {
                guard: GuardFiles {
                    db: db.clone(),
                    wal: None,
                    shm: None,
                },
                db,
                wal: None,
                shm: None,
            },
            false,
        ));
    }

    let wal = sidecar(&db, "-wal");
    let shm = sidecar(&db, "-shm");
    let guard = GuardFiles {
        db: db.clone(),
        wal: wal.clone(),
        shm: shm.clone(),
    };

    let wal_nonempty = wal
        .as_ref()
        .is_some_and(|p| std::fs::metadata(p).is_ok_and(|m| m.len() > 0));
    if wal_nonempty && !accept_wal {
        return Err(MigrationError::WalPresent {
            path: wal
                .as_ref()
                .map_or_else(String::new, |p| p.display().to_string()),
        });
    }

    if !wal_nonempty {
        return Ok((
            SourceFiles {
                db,
                wal,
                shm,
                guard,
            },
            false,
        ));
    }

    let guard_before = guard.blake3_hex()?;
    let scratch_dir = scratch.path()?;
    let db_copy = scratch_dir.join("snapshot.db");
    let wal_copy = scratch_dir.join("snapshot.db-wal");
    let shm_copy = scratch_dir.join("snapshot.db-shm");
    copy_private(&db, &db_copy)?;
    if let Some(wal) = &wal {
        copy_private(wal, &wal_copy)?;
    }
    if let Some(shm) = &shm {
        copy_private(shm, &shm_copy)?;
    }
    let guard_after = guard.blake3_hex()?;
    if guard_before != guard_after {
        return Err(MigrationError::SourceTampered {
            before: guard_before,
            after: guard_after,
        });
    }
    {
        let conn = rusqlite::Connection::open(&db_copy)
            .map_err(|e| MigrationError::Source(format!("checkpoint snapshot copy: {e}")))?;
        let busy: i64 = conn
            .query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |r| r.get(0))
            .map_err(|e| MigrationError::Source(format!("wal_checkpoint failed: {e}")))?;
        if busy != 0 {
            return Err(MigrationError::Source(format!(
                "wal_checkpoint busy={busy}; refusing incomplete snapshot"
            )));
        }
    }
    Ok((
        SourceFiles {
            db: db_copy,
            wal: wal_copy.exists().then_some(wal_copy),
            shm: shm_copy.exists().then_some(shm_copy),
            guard,
        },
        true,
    ))
}

/// Load `<files>` as a snapshot, opening SQLite sources strictly read-only.
pub fn load_snapshot(files: &SourceFiles) -> Result<SourceSnapshot, MigrationError> {
    if !is_sqlite_file(&files.db)? {
        let bytes = std::fs::read(&files.db)?;
        let archive: PortableArchive = serde_json::from_slice(&bytes).map_err(|e| {
            MigrationError::UnsupportedSource(format!("not a portable archive: {e}"))
        })?;
        if archive.archive_format != PORTABLE_ARCHIVE_FORMAT {
            return Err(MigrationError::UnsupportedSource(format!(
                "archive format {:?} is not {:?}",
                archive.archive_format, PORTABLE_ARCHIVE_FORMAT
            )));
        }
        let table_counts: Vec<_> = archive
            .tables
            .iter()
            .filter(|t| !t.rows.is_empty())
            .map(|t| (t.name.clone(), t.rows.len() as u64))
            .collect();
        let all_nonempty_tables = table_counts
            .iter()
            .cloned()
            .map(|(name, rows)| (name, Some(rows)))
            .collect();
        return Ok(SourceSnapshot {
            schema_version: archive.schema_version,
            archive,
            envelope_head: None,
            dropped_vectors: 0,
            walk_receipts: Vec::new(),
            table_counts,
            all_nonempty_tables,
        });
    }

    let conn = open_readonly(&files.db)?;
    let schema_version = read_schema_version(&conn)?;
    let envelope_head = verify_envelope_chain(&conn)?;
    let dropped_vectors = conn
        .query_row("SELECT COUNT(*) FROM node_embeddings", [], |row| {
            row.get::<_, i64>(0)
        })
        .map_or(0, |n| n.max(0).cast_unsigned());

    let mut walk_receipts = Vec::new();
    if query_table_exists(&conn, "walk_receipts")
        .map_err(|e| MigrationError::Source(format!("check walk_receipts table: {e}")))?
    {
        let mut stmt = conn
            .prepare(
                "SELECT receipt_id, digest, canonical_json, engine_version, created_at
                 FROM walk_receipts ORDER BY created_at, receipt_id",
            )
            .map_err(|e| MigrationError::Source(format!("read walk_receipts: {e}")))?;
        let rows = stmt
            .query_map([], |row| {
                Ok(WalkReceiptRow {
                    receipt_id: row.get(0)?,
                    digest: row.get(1)?,
                    canonical_json: row.get(2)?,
                    engine_version: row.get(3)?,
                    created_ms: timestamp_ms(&row.get::<_, String>(4)?).unwrap_or(0),
                })
            })
            .map_err(|e| MigrationError::Source(format!("read walk_receipts: {e}")))?;
        for row in rows {
            walk_receipts
                .push(row.map_err(|e| MigrationError::Corrupt(format!("walk_receipts row: {e}")))?);
        }
    }

    finish_snapshot(
        &conn,
        schema_version,
        envelope_head,
        dropped_vectors,
        walk_receipts,
    )
}
