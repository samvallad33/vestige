//! Read-only SQLite URI probing, table extraction, and `receipt_envelopes` chain verification.

use std::path::{Path, PathBuf};

use chrono::DateTime;
use rusqlite::OpenFlags;
use vestige_core::storage::{PortableArchive, PortableTable, PortableValue};

use crate::migrate::MigrationError;

use super::scratch::{hex_encode, push_hex};
use super::{
    PORTABLE_ARCHIVE_FORMAT, PORTABLE_TABLES, SQLITE_MAGIC, SourceSnapshot, WalkReceiptRow,
};

pub(super) fn query_table_exists(
    conn: &rusqlite::Connection,
    name: &str,
) -> rusqlite::Result<bool> {
    conn.query_row(
        "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = ?1",
        [name],
        |row| row.get::<_, i64>(0),
    )
    .map(|n| n > 0)
}

fn quote_ident(name: &str) -> String {
    format!("\"{}\"", name.replace('"', "\"\""))
}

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

pub(super) fn read_schema_version(conn: &rusqlite::Connection) -> Result<u32, MigrationError> {
    let exists = query_table_exists(conn, "schema_version")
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
        rusqlite::types::Value::Integer(version) => u32::try_from(version).map_err(|_| {
            MigrationError::Corrupt(format!("schema_version value {version} is not a u32"))
        }),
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

fn all_nonempty_tables(
    conn: &rusqlite::Connection,
) -> Result<Vec<(String, Option<u64>)>, MigrationError> {
    let names: Vec<String> = {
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
        rows.collect::<Result<Vec<_>, _>>()
            .map_err(|e| MigrationError::Corrupt(format!("sqlite_master name: {e}")))?
    };
    let mut tables = Vec::new();
    for name in names {
        let quoted = quote_ident(&name);
        match conn.query_row(&format!("SELECT COUNT(*) FROM {quoted}"), [], |row| {
            row.get::<_, i64>(0)
        }) {
            Ok(n) if n > 0 => tables.push((name, Some(u64::try_from(n).unwrap_or(u64::MAX)))),
            Ok(_) => {}
            Err(_) => tables.push((name, None)),
        }
    }
    Ok(tables)
}

pub(super) fn finish_snapshot(
    conn: &rusqlite::Connection,
    schema_version: u32,
    envelope_head: Option<String>,
    dropped_vectors: u64,
    walk_receipts: Vec<WalkReceiptRow>,
) -> Result<SourceSnapshot, MigrationError> {
    let all_nonempty_tables = all_nonempty_tables(conn)?;
    let mut tables = Vec::new();
    let mut table_counts = Vec::new();
    for table_name in PORTABLE_TABLES {
        if let Some(table) = read_table(conn, table_name)? {
            table_counts.push((table.name.clone(), table.rows.len() as u64));
            tables.push(table);
        }
    }
    if dropped_vectors > 0 {
        table_counts.push(("node_embeddings".to_string(), dropped_vectors));
        table_counts.sort();
    }

    Ok(SourceSnapshot {
        schema_version,
        archive: PortableArchive {
            archive_format: PORTABLE_ARCHIVE_FORMAT.to_string(),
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
        all_nonempty_tables,
    })
}

/// Open a SQLite file strictly read-only through the VFS immutable URI.
pub fn open_readonly(path: &Path) -> Result<rusqlite::Connection, MigrationError> {
    let uri = format!("file:{}?mode=ro&immutable=1", uri_encode_path(path));
    let flags = OpenFlags::SQLITE_OPEN_READ_ONLY
        | OpenFlags::SQLITE_OPEN_URI
        | OpenFlags::SQLITE_OPEN_NO_MUTEX;
    rusqlite::Connection::open_with_flags(uri, flags)
        .map_err(|e| MigrationError::Source(format!("open read-only: {e}")))
}

/// Verify the `receipt_envelopes` hash chain and return the final `entry_digest` (or `None` if absent).
pub fn verify_envelope_chain(
    conn: &rusqlite::Connection,
) -> Result<Option<String>, MigrationError> {
    if !query_table_exists(conn, "receipt_envelopes")
        .map_err(|e| MigrationError::Source(format!("check receipt_envelopes table: {e}")))?
    {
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
        let (key_id, sig) = env.signatures.first().map_or_else(
            || (String::new(), String::new()),
            |s| (s.keyid.clone().unwrap_or_default(), s.sig.clone()),
        );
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

fn read_table(
    conn: &rusqlite::Connection,
    table_name: &str,
) -> Result<Option<PortableTable>, MigrationError> {
    let exists = query_table_exists(conn, table_name)
        .map_err(|e| MigrationError::Source(format!("probe {table_name}: {e}")))?;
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
            (0..column_count)
                .map(|idx| Ok(portable_value(row.get_ref(idx)?)))
                .collect::<rusqlite::Result<Vec<_>>>()
        })
        .map_err(|e| MigrationError::Source(format!("read {table_name}: {e}")))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| MigrationError::Corrupt(format!("{table_name} row: {e}")))?;

    Ok(Some(PortableTable {
        name: (*table_name).to_string(),
        columns,
        rows,
    }))
}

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

pub(super) fn resolve_source(source: &Path) -> Result<PathBuf, MigrationError> {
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

pub(super) fn sidecar(db: &Path, suffix: &str) -> Option<PathBuf> {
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

fn uri_encode_path(path: &Path) -> String {
    #[cfg(unix)]
    let bytes: std::borrow::Cow<'_, [u8]> = {
        use std::os::unix::ffi::OsStrExt;
        std::borrow::Cow::Borrowed(path.as_os_str().as_bytes())
    };
    #[cfg(not(unix))]
    let bytes: std::borrow::Cow<'_, [u8]> =
        std::borrow::Cow::Owned(path.to_string_lossy().into_owned().into_bytes());
    let mut out = String::with_capacity(bytes.len());
    for &byte in bytes.iter() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'/' | b'.' | b'_' | b'-' | b'~' => {
                out.push(byte as char);
            }
            _ => {
                out.push('%');
                push_hex(&mut out, byte, true);
            }
        }
    }
    out
}
