//! Source loading: turn `<src>` into a migration snapshot — strictly
//! read-only (H10).
//!
//! Path A (preferred): `<src>` is a portable-archive JSON file produced by
//! `vestige portable-export`. Decode it directly.
//!
//! Path B (direct): `<src>` is a SQLite database file (or a data directory
//! containing `vestige.db`). It is opened ONLY through the
//! `file:<p>?mode=ro&immutable=1` URI with `SQLITE_OPEN_READ_ONLY`: SQLite
//! physically cannot write, journal, create `-wal`/`-shm` siblings, run
//! migrations, or chmod the file. The source's BLAKE3 is taken before the
//! first SQL read and re-checked after the migration; any difference is a
//! hard failure.
//!
//! A non-empty `-wal` sibling means the last commits may still sit in the
//! WAL: the migration refuses unless `--accept-wal-snapshot` is given, in
//! which case the db + sidecars are copied to a scratch directory and the
//! COPY is read (the original stays untouched).

use std::path::{Path, PathBuf};

use chrono::DateTime;
use rusqlite::OpenFlags;
use vestige_core::storage::PortableArchive;
use vestige_core::storage::PortableTable;
pub use vestige_core::storage::PortableValue;

/// Portable-archive format identifier (mirrors the ungated constant the v3
/// engine writes; declared locally so this crate needs no sqlite features).
pub const PORTABLE_ARCHIVE_FORMAT: &str = "vestige.portable.v1";

use crate::MigrationError;

/// SQLite file magic (first 16 bytes of every SQLite 3 database).
pub const SQLITE_MAGIC: &[u8; 16] = b"SQLite format 3\0";

/// Tables mirrored into the snapshot, in canonical order. Mirrors
/// `PORTABLE_TABLES` in `vestige-core/src/storage/sqlite/mod.rs` — the v3
/// row-decoding contract — without opening a vestige-core storage handle.
const PORTABLE_TABLES: &[&str] = &[
    "knowledge_nodes",
    // node_embeddings is intentionally NOT selected: its vector blobs are
    // dropped (H1) and must never enter the snapshot. Only COUNT(*) is read
    // (dropped_vectors). (Audit finding: SELECT * hex-encoded blobs into
    // the snapshot while the CLI claimed vector values were never read.)
    "fsrs_cards",
    "memory_states",
    "memory_connections",
    "memory_access_log",
    "state_transitions",
    "intentions",
    // Carried as admitted anchor writes by the upgrade (see Carryover).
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

/// Everything the migration needs to know about one source store.
pub struct SourceSnapshot {
    /// Portable-archive view of the mapped tables (same shape the
    /// `vestige portable-export` path produces).
    pub archive: PortableArchive,
    /// Highest `schema_version.version` row.
    ///
    /// `0` only when the file has no `schema_version` table and no other
    /// user table, or an empty `schema_version` and no other user table.
    /// A bad value, or a missing version on a database that has other
    /// tables, is [`MigrationError::Corrupt`] — never reported as `0`.
    pub schema_version: u32,
    /// Last verified `receipt_envelopes` entry digest (`None` = no
    /// envelopes / legacy-unsigned store). The chain is fully verified
    /// before this is produced.
    pub envelope_head: Option<String>,
    /// `node_embeddings` rows (their vector values are never read; H1).
    pub dropped_vectors: u64,
    /// V40 `walk_receipts` rows, ordered by (created_at, receipt_id).
    pub walk_receipts: Vec<WalkReceiptRow>,
    /// Row count per snapshot table (sorted by table name).
    pub table_counts: Vec<(String, u64)>,
    /// EVERY user table the receipt must account for, from sqlite_master
    /// (audit finding: skipped_tables must be driven by the schema, not by
    /// a hand list, so the receipt never claims a fuller copy than it is).
    ///
    /// The count is `Some(rows)` when `COUNT(*)` succeeded and was greater
    /// than zero. `None` means the table is in the schema but its row count
    /// could not be read: it is still named, so a skipped-tables list cannot
    /// drop it by swallowing the error.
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
    /// The database actually read (the original, or the snapshot copy).
    pub db: PathBuf,
    /// `-wal` sidecar next to `db`, when present.
    pub wal: Option<PathBuf>,
    /// `-shm` sidecar next to `db`, when present.
    pub shm: Option<PathBuf>,
    /// The files the source-change guard hashes: the user's original db and
    /// sidecars, never the scratch snapshot copy. Equal to `db`/`wal`/`shm`
    /// when no snapshot copy was made.
    pub guard: GuardFiles,
}

/// The original db + sidecars covered by the source-change guard.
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
        let candidates = [
            ("db", Some(&self.db)),
            ("wal", self.wal.as_ref()),
            ("shm", self.shm.as_ref()),
        ];
        for (tag, path) in candidates {
            let Some(path) = path else { continue };
            let bytes = match std::fs::read(path) {
                Ok(b) => b,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                Err(e) => return Err(e.into()),
            };
            hasher.update(format!("{tag}:{len}:", len = bytes.len()).as_bytes());
            hasher.update(&bytes);
        }
        Ok(hasher.finalize().to_hex().to_string())
    }
}

impl SourceFiles {
    /// Canonical BLAKE3 over the ORIGINAL db → wal → shm (only existing
    /// files), so a write to the source after the snapshot copy is seen.
    pub fn blake3_hex(&self) -> Result<String, MigrationError> {
        self.guard.blake3_hex()
    }
}

/// Name prefix of scratch directories (and, with a `.lock` suffix, of their
/// lock files) inside the data directory.
const SCRATCH_PREFIX: &str = ".strata-scratch-";

/// Private scratch space for the snapshot copy of a source that has a live
/// WAL. It lives in the data directory (never the system temp dir), the
/// directory and every file in it are owner-only, and it is removed on drop.
/// A process killed mid-run cannot remove it, so each new scratch first
/// removes the ones whose owner is gone: an owner holds an OS file lock on
/// `<scratch>.lock` for its whole life, and the kernel frees that lock when
/// the process dies.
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
    /// Scratch space inside `parent` (the data directory). Nothing is
    /// created until [`Scratch::path`] is called.
    pub fn new(parent: &Path) -> Self {
        Self {
            parent: parent.to_path_buf(),
            live: None,
        }
    }

    /// The scratch directory, created on first use.
    pub fn path(&mut self) -> Result<&Path, MigrationError> {
        let live = match self.live {
            Some(ref live) => live,
            None => self.live.insert(LiveScratch::create(&self.parent)?),
        };
        Ok(&live.dir)
    }
}

fn push_hex_lower(out: &mut String, byte: u8) {
    const HEX: [u8; 16] = *b"0123456789abcdef";
    out.push(char::from(
        HEX.get(usize::from(byte >> 4)).copied().unwrap_or(b'0'),
    ));
    out.push(char::from(
        HEX.get(usize::from(byte & 0x0f)).copied().unwrap_or(b'0'),
    ));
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
            let mut name = String::with_capacity(random.len() * 2);
            for byte in random {
                push_hex_lower(&mut name, byte);
            }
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
            // A sweeper may take the lock of a file it has just listed; then
            // this name is gone, try another.
            if !matches!(lock.try_lock(), Ok(())) {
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
                let _ = std::fs::remove_file(&lock_path);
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
        let _ = std::fs::remove_dir_all(&self.dir);
        let _ = std::fs::remove_file(&self.lock_path);
    }
}

/// Remove scratch directories left by runs that no longer exist.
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
        if file.try_lock().is_err() {
            continue; // its owner is alive
        }
        drop(file);
        let _ = std::fs::remove_dir_all(parent.join(stem));
        let _ = std::fs::remove_file(&lock_path);
    }
}

/// Copy `from` to a new owner-only file `to`.
fn copy_private(from: &Path, to: &Path) -> std::io::Result<()> {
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

/// Resolve `<src>` to concrete files, enforce the WAL policy, and apply the
/// snapshot copy when `accept_wal` is set. `scratch` is only created when a
/// snapshot copy is made.
pub fn prepare_source(
    source: &Path,
    accept_wal: bool,
    scratch: &mut Scratch,
) -> Result<(SourceFiles, bool), MigrationError> {
    let db = resolve_source(source)?;
    if !is_sqlite_file(&db)? {
        // Portable-archive JSON: no SQLite files involved.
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

    if wal_nonempty {
        // Snapshot: copy db + wal + shm into scratch and read the copy so
        // the immutable read sees a consistent image. The originals are
        // only ever read (std::fs::copy opens for reading).
        let guard = GuardFiles {
            db: db.clone(),
            wal: wal.clone(),
            shm: shm.clone(),
        };
        let guard_before = guard.blake3_hex()?;
        let scratch = scratch.path()?;
        // Sidecar names MUST line up with the snapshot db name or SQLite
        // will not associate the copied -wal with it (audit finding: the
        // first cut copied `snapshot-wal`, so the checkpoint saw nothing).
        let db_copy = scratch.join("snapshot.db");
        let wal_copy = scratch.join("snapshot.db-wal");
        let shm_copy = scratch.join("snapshot.db-shm");
        copy_private(&db, &db_copy)?;
        if let Some(wal) = &wal {
            copy_private(wal, &wal_copy)?;
        }
        if let Some(shm) = &shm {
            copy_private(shm, &shm_copy)?;
        }
        // A writer that touched the original while it was being copied would
        // leave the copy inconsistent with the hash: refuse rather than seal.
        let guard_after = guard.blake3_hex()?;
        if guard_before != guard_after {
            return Err(MigrationError::SourceTampered {
                before: guard_before,
                after: guard_after,
            });
        }
        {
            // immutable=1 does NOT see WAL-resident commits (audit finding:
            // a row living only in the -wal was silently dropped). The COPY
            // is checkpointed so its main db is complete; the ORIGINAL is
            // never opened read-write.
            let conn = rusqlite::Connection::open(&db_copy)
                .map_err(|e| MigrationError::Source(format!("checkpoint snapshot copy: {e}")))?;
            let _ = conn.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |row| {
                row.get::<_, i64>(0)
            });
        }
        let files = SourceFiles {
            db: db_copy,
            wal: wal_copy.exists().then_some(wal_copy),
            shm: shm_copy.exists().then_some(shm_copy),
            guard,
        };
        Ok((files, true))
    } else {
        let guard = GuardFiles {
            db: db.clone(),
            wal: wal.clone(),
            shm: shm.clone(),
        };
        Ok((
            SourceFiles {
                db,
                wal,
                shm,
                guard,
            },
            false,
        ))
    }
}

/// Load `<src>` as a snapshot, auto-detecting the path shape. SQLite
/// sources are opened strictly read-only.
pub fn load_snapshot(files: &SourceFiles) -> Result<SourceSnapshot, MigrationError> {
    if !is_sqlite_file(&files.db)? {
        // Path A: portable archive JSON.
        let bytes = std::fs::read(&files.db)?;
        let archive: PortableArchive = parse_archive_json(&bytes)?;
        if archive.archive_format != PORTABLE_ARCHIVE_FORMAT {
            return Err(MigrationError::UnsupportedSource(format!(
                "archive format {:?} is not {:?}",
                archive.archive_format, PORTABLE_ARCHIVE_FORMAT
            )));
        }
        let table_counts = archive
            .tables
            .iter()
            .filter(|t| !t.rows.is_empty())
            .map(|t| (t.name.clone(), t.rows.len() as u64))
            .collect::<Vec<_>>();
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
    {
        // Real v3.1.1 stores (schema <= 39) have no walk_receipts table; it
        // only exists from V40. Missing table = empty vec, same as read_table.
        let has_walk_receipts: bool = conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='walk_receipts'",
                [],
                |row| row.get::<_, i64>(0),
            )
            .is_ok_and(|n| n > 0);
        if !has_walk_receipts {
            return finish_snapshot(
                &conn,
                schema_version,
                envelope_head,
                dropped_vectors,
                walk_receipts,
            );
        }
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
                    created_ms: crate::source::timestamp_ms(&row.get::<_, String>(4)?).unwrap_or(0),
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

/// Double-quote a SQLite identifier. A name from `sqlite_master` is data,
/// not a token we trust.
fn quote_ident(name: &str) -> String {
    format!("\"{}\"", name.replace('"', "\"\""))
}

/// `true` when any user table other than `schema_version` exists.
fn other_user_tables(conn: &rusqlite::Connection) -> Result<bool, MigrationError> {
    let n: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM sqlite_master
             WHERE type = 'table'
               AND name NOT LIKE 'sqlite_%'
               AND name != 'schema_version'",
            [],
            |row| row.get(0),
        )
        .map_err(|e| MigrationError::Corrupt(format!("sqlite_master lookup: {e}")))?;
    Ok(n > 0)
}

/// Highest `schema_version.version`, or `0` for a database with no user
/// tables and no version row.
///
/// A missing table, a NULL aggregate, a negative or non-integer value, a
/// value above `u32`, or a read error used to become `0` and then get
/// signed into the receipt. Only the truly empty case is `0`. Everything
/// else is [`MigrationError::Corrupt`] and names the value.
fn read_schema_version(conn: &rusqlite::Connection) -> Result<u32, MigrationError> {
    let exists: bool = conn
        .query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'schema_version'",
            [],
            |row| row.get::<_, i64>(0),
        )
        .map(|n| n > 0)
        .map_err(|e| MigrationError::Corrupt(format!("schema_version lookup: {e}")))?;
    if !exists {
        return if other_user_tables(conn)? {
            Err(MigrationError::Corrupt(
                "schema_version table is missing and the database has other tables".to_string(),
            ))
        } else {
            Ok(0)
        };
    }

    let value: rusqlite::types::Value = conn
        .query_row("SELECT MAX(version) FROM schema_version", [], |row| {
            row.get(0)
        })
        .map_err(|e| MigrationError::Corrupt(format!("schema_version read: {e}")))?;
    match value {
        rusqlite::types::Value::Null => {
            if other_user_tables(conn)? {
                Err(MigrationError::Corrupt(
                    "schema_version has no version row and the database has other tables"
                        .to_string(),
                ))
            } else {
                Ok(0)
            }
        }
        rusqlite::types::Value::Integer(version) => match u32::try_from(version) {
            Ok(version) => Ok(version),
            Err(_) => Err(MigrationError::Corrupt(format!(
                "schema_version value {version} is not a u32"
            ))),
        },
        other => Err(MigrationError::Corrupt(format!(
            "schema_version value {} is not a u32",
            sqlite_value_text(&other)
        ))),
    }
}

fn sqlite_value_text(value: &rusqlite::types::Value) -> String {
    match value {
        rusqlite::types::Value::Null => "NULL".to_string(),
        rusqlite::types::Value::Integer(n) => n.to_string(),
        rusqlite::types::Value::Real(n) => n.to_string(),
        rusqlite::types::Value::Text(text) => format!("{text:?}"),
        rusqlite::types::Value::Blob(bytes) => format!("blob({} bytes)", bytes.len()),
    }
}

/// Every user table the receipt must name, per sqlite_master.
///
/// A `COUNT(*)` that fails keeps the table with a `None` count. Dropping
/// that error used to erase the table from `skipped_tables`. A failure to
/// read the name list itself is [`MigrationError::Corrupt`]: there is no
/// honest receipt without those names.
fn all_nonempty_tables(
    conn: &rusqlite::Connection,
) -> Result<Vec<(String, Option<u64>)>, MigrationError> {
    let mut stmt = conn
        .prepare(
            "SELECT name FROM sqlite_master WHERE type='table'
             AND name NOT LIKE 'sqlite_%' AND name NOT LIKE 'knowledge_fts%'
             ORDER BY name",
        )
        .map_err(|e| MigrationError::Corrupt(format!("sqlite_master names: {e}")))?;
    let rows = stmt
        .query_map([], |row| row.get::<_, String>(0))
        .map_err(|e| MigrationError::Corrupt(format!("sqlite_master names: {e}")))?;
    let mut names = Vec::new();
    for row in rows {
        names.push(row.map_err(|e| MigrationError::Corrupt(format!("sqlite_master name: {e}")))?);
    }
    drop(stmt);
    let mut tables = Vec::new();
    for name in names {
        let quoted = quote_ident(&name);
        match conn.query_row(&format!("SELECT COUNT(*) FROM {quoted}"), [], |row| {
            row.get::<_, i64>(0)
        }) {
            Ok(n) if n > 0 => {
                let rows = u64::try_from(n).unwrap_or(u64::MAX);
                tables.push((name, Some(rows)));
            }
            Ok(_) => {}
            // Keep the name. The receipt lists this table so a failed
            // COUNT(*) cannot hide it. The error text stays on the count
            // (`None`) rather than aborting a migration whose memories are
            // still readable.
            Err(_) => tables.push((name, None)),
        }
    }
    Ok(tables)
}

/// Build the SourceSnapshot from the already-read scalars: the portable
/// tables (v3 contract list), per-table counts, and the walk receipts.
fn finish_snapshot(
    conn: &rusqlite::Connection,
    schema_version: u32,
    envelope_head: Option<String>,
    dropped_vectors: u64,
    walk_receipts: Vec<WalkReceiptRow>,
) -> Result<SourceSnapshot, MigrationError> {
    let all_nonempty = all_nonempty_tables(conn)?;
    let mut tables = Vec::new();
    let mut table_counts = Vec::new();
    for table_name in PORTABLE_TABLES {
        let Some(table) = read_table(conn, table_name)? else {
            continue;
        };
        table_counts.push((table.name.clone(), table.rows.len() as u64));
        tables.push(table);
    }
    // Vectors are dropped (H1) and the blob column is never selected, but
    // the receipt must still name them.
    if dropped_vectors > 0 {
        table_counts.push(("node_embeddings".to_string(), dropped_vectors));
        table_counts.sort();
    }

    Ok(SourceSnapshot {
        schema_version,
        archive: PortableArchive {
            archive_format: PORTABLE_ARCHIVE_FORMAT.to_string(),
            // Fixed provenance string: the source store carries no usable
            // version column, and this field must be deterministic across
            // runs (identical sources → identical logs).
            vestige_version: "v3-migration-source".to_string(),
            schema_version,
            exported_at: DateTime::from_timestamp(0, 0).unwrap_or_default(),
            mode: "exact".to_string(),
            tables,
        },
        envelope_head,
        dropped_vectors,
        walk_receipts,
        table_counts,
        all_nonempty_tables: all_nonempty,
    })
}

/// Open a SQLite file strictly read-only through the immutable URI. The
/// connection cannot write, journal, or create sidecars — SQLite enforces
/// it at the VFS level, not by convention.
pub fn open_readonly(path: &Path) -> Result<rusqlite::Connection, MigrationError> {
    let uri = format!("file:{}?mode=ro&immutable=1", uri_encode_path(path));
    let flags = OpenFlags::SQLITE_OPEN_READ_ONLY
        | OpenFlags::SQLITE_OPEN_URI
        | OpenFlags::SQLITE_OPEN_NO_MUTEX;
    rusqlite::Connection::open_with_flags(uri, flags)
        .map_err(|e| MigrationError::Source(format!("open read-only: {e}")))
}

/// Verify the `receipt_envelopes` hash chain. Any break aborts the
/// migration with a report. Returns the head (`entry_digest` of the last
/// row in `(chain_id, sequence)` order), or `None` for a store without
/// envelopes (the explicit legacy-unsigned state).
pub fn verify_envelope_chain(
    conn: &rusqlite::Connection,
) -> Result<Option<String>, MigrationError> {
    let exists: bool = conn
        .query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='receipt_envelopes'",
            [],
            |row| row.get::<_, i64>(0),
        )
        .is_ok_and(|n| n > 0);
    if !exists {
        return Ok(None);
    }

    let mut stmt = conn
        .prepare(
            "SELECT chain_id, sequence, previous_entry_digest, payload_type, envelope_json,
                    payload_digest, entry_digest, signing_key_id
             FROM receipt_envelopes
             ORDER BY chain_id, sequence",
        )
        .map_err(|e| MigrationError::Source(format!("read receipt_envelopes: {e}")))?;

    let mut rows = stmt
        .query([])
        .map_err(|e| MigrationError::Source(format!("read receipt_envelopes: {e}")))?;

    let mut head: Option<String> = None;
    let mut current_chain: Option<String> = None;
    let mut expected_seq: i64 = 0;
    let mut prev_digest = String::new();

    while let Some(row) = rows
        .next()
        .map_err(|e| MigrationError::Source(format!("read receipt_envelopes: {e}")))?
    {
        let cell = |idx: usize| -> Result<String, MigrationError> {
            row.get::<_, String>(idx).map_err(|e| {
                MigrationError::Corrupt(format!("receipt_envelopes column {idx}: {e}"))
            })
        };
        let chain_id = cell(0)?;
        let sequence: i64 = row
            .get::<_, i64>(1)
            .map_err(|e| MigrationError::Corrupt(format!("receipt_envelopes column 1: {e}")))?;
        let previous: Option<String> = row
            .get::<_, Option<String>>(2)
            .map_err(|e| MigrationError::Corrupt(format!("receipt_envelopes column 2: {e}")))?;
        let payload_type = cell(3)?;
        let envelope_json = cell(4)?;
        let payload_digest_col = cell(5)?;
        let entry_digest_col = cell(6)?;
        let _signing_key_id = cell(7)?;

        if current_chain.as_deref() != Some(chain_id.as_str()) {
            current_chain = Some(chain_id.clone());
            expected_seq = 0;
            prev_digest.clear();
        }
        if sequence != expected_seq {
            return Err(MigrationError::BrokenEnvelopeChain(format!(
                "chain {chain_id}: expected sequence {expected_seq}, found {sequence}"
            )));
        }
        match (sequence, previous.as_deref()) {
            (0, None) => {}
            (0, Some(_)) => {
                return Err(MigrationError::BrokenEnvelopeChain(format!(
                    "chain {chain_id}: first entry carries a previous digest"
                )));
            }
            (_, None) => {
                return Err(MigrationError::BrokenEnvelopeChain(format!(
                    "chain {chain_id} seq {sequence}: previous digest missing"
                )));
            }
            (_, Some(prev)) if prev == prev_digest => {}
            (_, Some(prev)) => {
                return Err(MigrationError::BrokenEnvelopeChain(format!(
                    "chain {chain_id} seq {sequence}: previous digest {prev} does not link to {prev_digest}"
                )));
            }
        }

        // Recompute both digests from the envelope's own DSSE payload.
        let env: DsseWire = serde_json::from_str(&envelope_json).map_err(|e| {
            MigrationError::BrokenEnvelopeChain(format!(
                "chain {chain_id} seq {sequence}: envelope_json is not DSSE: {e}"
            ))
        })?;
        let payload = decode_b64(&env.payload).map_err(|e| {
            MigrationError::BrokenEnvelopeChain(format!(
                "chain {chain_id} seq {sequence}: payload base64: {e}"
            ))
        })?;
        let (key_id, sig) = match env.signatures.first() {
            Some(s) => (s.keyid.clone().unwrap_or_default(), s.sig.clone()),
            None => (String::new(), String::new()),
        };
        let sig_bytes = decode_b64(&sig).map_err(|e| {
            MigrationError::BrokenEnvelopeChain(format!(
                "chain {chain_id} seq {sequence}: signature base64: {e}"
            ))
        })?;

        if vestige_core::storage::receipt_attestation::payload_digest(&payload)
            != payload_digest_col
        {
            return Err(MigrationError::BrokenEnvelopeChain(format!(
                "chain {chain_id} seq {sequence}: payload_digest mismatch"
            )));
        }
        let recomputed = vestige_core::storage::receipt_attestation::entry_digest(
            &payload_type,
            &payload,
            &key_id,
            &sig_bytes,
        );
        if recomputed != entry_digest_col {
            return Err(MigrationError::BrokenEnvelopeChain(format!(
                "chain {chain_id} seq {sequence}: entry_digest mismatch"
            )));
        }

        prev_digest.clone_from(&entry_digest_col);
        expected_seq = sequence + 1;
        head = Some(entry_digest_col);
    }
    Ok(head)
}

fn decode_b64(raw: &str) -> Result<Vec<u8>, base64::DecodeError> {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD
        .decode(raw.trim())
        .or_else(|_| base64::engine::general_purpose::URL_SAFE.decode(raw.trim()))
}

/// Minimal DSSE envelope shape for digest recomputation.
#[derive(serde::Deserialize)]
struct DsseWire {
    payload: String,
    signatures: Vec<DsseWireSig>,
}

#[derive(serde::Deserialize)]
struct DsseWireSig {
    #[serde(default)]
    keyid: Option<String>,
    sig: String,
}

/// Read one table exactly the way `export_portable_archive` does:
/// `SELECT * ORDER BY rowid`, columns by name.
fn read_table(
    conn: &rusqlite::Connection,
    table_name: &str,
) -> Result<Option<PortableTable>, MigrationError> {
    let exists: bool = conn
        .query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name=?1",
            [table_name],
            |row| row.get::<_, i64>(0),
        )
        .map_err(|e| MigrationError::Source(format!("probe {table_name}: {e}")))?
        > 0;
    if !exists {
        return Ok(None);
    }

    let quoted = format!("\"{table_name}\"");
    let mut stmt = conn
        .prepare(&format!("SELECT * FROM {quoted} ORDER BY rowid"))
        .map_err(|e| MigrationError::Source(format!("read {table_name}: {e}")))?;
    let columns: Vec<String> = stmt.column_names().map(str::to_string).collect();
    let column_count = columns.len();

    let rows = stmt
        .query_map([], |row| {
            let mut values = Vec::with_capacity(column_count);
            for idx in 0..column_count {
                values.push(portable_value(row.get_ref(idx)?));
            }
            Ok(values)
        })
        .map_err(|e| MigrationError::Source(format!("read {table_name}: {e}")))?;

    let mut portable_rows = Vec::new();
    for row in rows {
        portable_rows
            .push(row.map_err(|e| MigrationError::Corrupt(format!("{table_name} row: {e}")))?);
    }
    Ok(Some(PortableTable {
        name: (*table_name).to_string(),
        columns,
        rows: portable_rows,
    }))
}

/// rusqlite value → snapshot value (blobs hex-encoded, matching the
/// portable-archive convention).
fn portable_value(value: rusqlite::types::ValueRef<'_>) -> PortableValue {
    use rusqlite::types::ValueRef;
    match value {
        ValueRef::Null => PortableValue::Null,
        ValueRef::Integer(v) => PortableValue::Integer(v),
        ValueRef::Real(v) => PortableValue::Real(v),
        ValueRef::Text(t) => PortableValue::Text(String::from_utf8_lossy(t).into_owned()),
        ValueRef::Blob(b) => PortableValue::Blob(hex_encode(b)),
    }
}

fn push_hex_upper(out: &mut String, byte: u8) {
    const HEX: [u8; 16] = *b"0123456789ABCDEF";
    out.push(char::from(
        HEX.get(usize::from(byte >> 4)).copied().unwrap_or(b'0'),
    ));
    out.push(char::from(
        HEX.get(usize::from(byte & 0x0f)).copied().unwrap_or(b'0'),
    ));
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        push_hex_lower(&mut out, byte);
    }
    out
}

fn parse_archive_json(bytes: &[u8]) -> Result<PortableArchive, MigrationError> {
    serde_json::from_slice(bytes)
        .map_err(|e| MigrationError::UnsupportedSource(format!("not a portable archive: {e}")))
}

/// Resolve a directory source to its `vestige.db`; pass files through.
fn resolve_source(source: &Path) -> Result<PathBuf, MigrationError> {
    // A symlinked db resolves to the real file: its -wal/-shm live beside
    // the real file, not beside the link.
    let real = |path: &Path| std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    if source.is_dir() {
        let db = source.join("vestige.db");
        if db.is_file() {
            Ok(real(&db))
        } else {
            Err(MigrationError::UnsupportedSource(format!(
                "directory {} has no vestige.db",
                source.display()
            )))
        }
    } else if source.is_file() {
        Ok(real(source))
    } else {
        Err(MigrationError::SourceNotFound(source.display().to_string()))
    }
}

fn sidecar(db: &Path, suffix: &str) -> Option<PathBuf> {
    let mut name = db.file_name()?.to_os_string();
    name.push(suffix);
    let path = db.with_file_name(name);
    path.exists().then_some(path)
}

/// Sniff the SQLite file magic without loading the file.
pub fn is_sqlite_file(path: &Path) -> Result<bool, MigrationError> {
    use std::io::Read;
    let mut file = std::fs::File::open(path)?;
    let mut magic = [0u8; 16];
    let read = file.read(&mut magic)?;
    Ok(read == 16 && &magic == SQLITE_MAGIC)
}

/// Percent-encode a path for use inside a `file:` URI.
fn uri_encode_path(path: &Path) -> String {
    // Raw OS bytes on Unix: a path need not be valid UTF-8, and a lossy
    // conversion would name a different file.
    #[cfg(unix)]
    let bytes: std::borrow::Cow<'_, [u8]> = {
        use std::os::unix::ffi::OsStrExt;
        std::borrow::Cow::Borrowed(path.as_os_str().as_bytes())
    };
    #[cfg(not(unix))]
    let bytes: std::borrow::Cow<'_, [u8]> =
        std::borrow::Cow::Owned(path.to_string_lossy().into_owned().into_bytes());
    let mut out = String::with_capacity(bytes.len());
    for byte in bytes.iter() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'/' | b'.' | b'_' | b'-' | b'~' => {
                out.push(*byte as char);
            }
            _ => {
                out.push('%');
                push_hex_upper(&mut out, *byte);
            }
        }
    }
    out
}

/// Find a table by exact name.
pub fn table<'a>(archive: &'a PortableArchive, name: &str) -> Option<&'a PortableTable> {
    archive.tables.iter().find(|t| t.name == name)
}

/// Value accessor for one row of a [`PortableTable`].
pub struct Row<'a> {
    table: &'a PortableTable,
    index: usize,
}

impl<'a> Row<'a> {
    /// Wrap row `index` of `table`.
    pub fn new(table: &'a PortableTable, index: usize) -> Self {
        Self { table, index }
    }

    /// The table's column names, in order.
    pub fn columns(&self) -> &'a [String] {
        &self.table.columns
    }

    /// Raw value of column `name`.
    pub fn get(&self, name: &str) -> Result<&'a PortableValue, MigrationError> {
        let column = self
            .table
            .columns
            .iter()
            .position(|c| c == name)
            .ok_or_else(|| {
                MigrationError::Corrupt(format!("table {} has no column {}", self.table.name, name))
            })?;
        self.table
            .rows
            .get(self.index)
            .and_then(|row| row.get(column))
            .ok_or_else(|| {
                MigrationError::Corrupt(format!(
                    "table {} row {} is missing column {}",
                    self.table.name, self.index, name
                ))
            })
    }

    /// TEXT column.
    pub fn text(&self, name: &str) -> Result<&'a str, MigrationError> {
        match self.get(name)? {
            PortableValue::Text(s) => Ok(s.as_str()),
            other => Err(type_error(&self.table.name, name, "text", other)),
        }
    }

    /// INTEGER column.
    pub fn integer(&self, name: &str) -> Result<i64, MigrationError> {
        match self.get(name)? {
            PortableValue::Integer(v) => Ok(*v),
            other => Err(type_error(&self.table.name, name, "integer", other)),
        }
    }

    /// REAL column.
    pub fn real(&self, name: &str) -> Result<f64, MigrationError> {
        match self.get(name)? {
            PortableValue::Real(v) => Ok(*v),
            #[expect(
                clippy::cast_precision_loss,
                reason = "SQLite dynamic typing coerces 64-bit integer columns into IEEE-754 f64"
            )]
            PortableValue::Integer(v) => Ok(*v as f64),
            other => Err(type_error(&self.table.name, name, "real", other)),
        }
    }

    /// Nullable TEXT column.
    pub fn opt_text(&self, name: &str) -> Result<Option<&'a str>, MigrationError> {
        match self.get(name)? {
            PortableValue::Null => Ok(None),
            PortableValue::Text(s) => Ok(Some(s.as_str())),
            other => Err(type_error(&self.table.name, name, "text?", other)),
        }
    }

    /// INTEGER column with SQL NULL read as the given default.
    pub fn integer_or(&self, name: &str, default: i64) -> Result<i64, MigrationError> {
        match self.get(name)? {
            PortableValue::Null => Ok(default),
            PortableValue::Integer(v) => Ok(*v),
            other => Err(type_error(&self.table.name, name, "integer?", other)),
        }
    }

    /// REAL column with SQL NULL read as the given default.
    pub fn real_or(&self, name: &str, default: f64) -> Result<f64, MigrationError> {
        match self.get(name)? {
            PortableValue::Null => Ok(default),
            PortableValue::Real(v) => Ok(*v),
            #[expect(
                clippy::cast_precision_loss,
                reason = "SQLite dynamic typing coerces 64-bit integer columns into IEEE-754 f64"
            )]
            PortableValue::Integer(v) => Ok(*v as f64),
            other => Err(type_error(&self.table.name, name, "real?", other)),
        }
    }
}

fn type_error(table: &str, column: &str, wanted: &str, got: &PortableValue) -> MigrationError {
    MigrationError::Corrupt(format!(
        "table {table} column {column}: expected {wanted}, found {got:?}"
    ))
}

/// Parse a legacy timestamp into Unix epoch milliseconds.
///
/// Vestige writes `DateTime<Utc>::to_rfc3339()` for memory rows, and either
/// offset spelling (`Z` or `+00:00`) parses. Rows that SQLite stamped itself
/// (`DEFAULT CURRENT_TIMESTAMP`, `datetime('now')`, e.g. `sync_tombstones.
/// deleted_at` on real stores) use `YYYY-MM-DD HH:MM:SS[.fff]` with no offset,
/// which SQLite defines as UTC; those parse as UTC too. Anything else is
/// corrupt, as before.
pub fn timestamp_ms(raw: &str) -> Result<i64, MigrationError> {
    if let Ok(dt) = DateTime::parse_from_rfc3339(raw) {
        return Ok(dt.timestamp_millis());
    }
    for format in ["%Y-%m-%d %H:%M:%S%.f", "%Y-%m-%dT%H:%M:%S%.f"] {
        if let Ok(naive) = chrono::NaiveDateTime::parse_from_str(raw, format) {
            return Ok(naive.and_utc().timestamp_millis());
        }
    }
    Err(MigrationError::Corrupt(format!(
        "timestamp {raw:?} is neither RFC3339 nor a SQLite UTC datetime"
    )))
}

/// Parse a legacy JSON tag array (`'[]'`, `'["a","b"]'`). Tolerant: a NULL,
/// non-array, or malformed value migrates as no tags rather than failing the
/// whole migration — tags are metadata, not structure.
pub fn parse_tags(raw: Option<&str>) -> Vec<String> {
    let Some(raw) = raw else { return Vec::new() };
    serde_json::from_str::<Vec<String>>(raw).unwrap_or_default()
}

#[cfg(test)]
mod timestamp_tests {
    use super::timestamp_ms;

    #[test]
    fn sqlite_utc_timestamps_parse_as_utc() {
        let rfc = timestamp_ms("2026-05-02T08:09:18+00:00").unwrap();
        assert_eq!(timestamp_ms("2026-05-02T08:09:18Z").unwrap(), rfc);
        // SQLite CURRENT_TIMESTAMP / datetime('now'): UTC, no offset.
        assert_eq!(timestamp_ms("2026-05-02 08:09:18").unwrap(), rfc);
        assert_eq!(timestamp_ms("2026-05-02T08:09:18").unwrap(), rfc);
        assert_eq!(timestamp_ms("2026-05-02 08:09:18.250").unwrap(), rfc + 250);
    }

    #[test]
    fn non_timestamps_stay_corrupt() {
        for raw in [
            "",
            "yesterday",
            "2026-05-02",
            "2026-13-02 08:09:18",
            "08:09:18",
        ] {
            assert!(timestamp_ms(raw).is_err(), "{raw:?} must not parse");
        }
    }
}

#[cfg(all(test, unix))]
mod uri_path_tests {
    use super::uri_encode_path;
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;
    use std::path::Path;

    #[test]
    fn a_non_utf8_path_is_encoded_from_its_raw_bytes() {
        let path = Path::new(OsStr::from_bytes(b"/data/d-\xff\xfe/vestige.db"));
        assert_eq!(uri_encode_path(path), "/data/d-%FF%FE/vestige.db");
    }
}
