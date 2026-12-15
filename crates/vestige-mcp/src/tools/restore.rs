//! Restore Tool — restores memories from a portable or legacy JSON backup file.

use serde::Deserialize;
use serde_json::{Value, json};
use std::io::Read;
use std::path::Path;
use std::sync::Arc;

use vestige_core::{IngestInput, PortableArchive, PortableImportMode, Storage};

const MAX_RESTORE_BYTES: u64 = 64 * 1024 * 1024;
const MAX_LEGACY_MEMORIES: usize = 10_000;

pub fn schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Path to a regular backup JSON file, at most 64 MiB. Legacy batches are limited to 10000 memories and applied atomically."
            },
            "allowAnyPath": {
                "type": "boolean",
                "description": "Allow restoring from a file outside the active Vestige backups/ or exports/ directories. Only set true for trusted local files.",
                "default": false
            },
            "merge": {
                "type": "boolean",
                "description": "For portable archives, merge into the current database instead of requiring an empty target. Applies sync tombstones and keeps newer local memory rows on conflict.",
                "default": false
            }
        },
        "required": ["path"]
    })
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RestoreArgs {
    path: String,
    #[serde(default)]
    allow_any_path: bool,
    #[serde(default)]
    merge: bool,
}

#[derive(Deserialize)]
struct BackupWrapper {
    #[serde(rename = "type")]
    _type: String,
    text: String,
}

#[derive(Deserialize)]
struct RecallResult {
    results: Vec<MemoryBackup>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct MemoryBackup {
    content: String,
    node_type: Option<String>,
    tags: Option<Vec<String>>,
    source: Option<String>,
}

fn parse_legacy_memories(backup_content: &str) -> Result<Vec<MemoryBackup>, String> {
    if let Ok(wrapper) = serde_json::from_str::<Vec<BackupWrapper>>(backup_content) {
        let first = wrapper
            .first()
            .ok_or_else(|| "Empty backup file".to_string())?;
        return serde_json::from_str::<RecallResult>(&first.text)
            .map(|r| r.results)
            .map_err(|e| format!("Failed to parse backup contents: {e}"));
    }
    if let Ok(recall) = serde_json::from_str::<RecallResult>(backup_content) {
        return Ok(recall.results);
    }
    serde_json::from_str::<Vec<MemoryBackup>>(backup_content).map_err(|_| {
        "Unrecognized backup format. Expected MCP wrapper, RecallResult, or array of memories."
            .to_string()
    })
}

#[allow(
    clippy::unused_async,
    reason = "MCP tool entrypoint keeps async signature for uniform dispatch"
)]
pub async fn execute(storage: &Arc<Storage>, args: Option<Value>) -> Result<Value, String> {
    let v = args.ok_or_else(|| "Missing arguments".to_string())?;
    let args: RestoreArgs =
        serde_json::from_value(v).map_err(|e| format!("Invalid arguments: {e}"))?;

    let path = Path::new(&args.path);
    if !path.exists() {
        return Err(format!("Backup file not found: {}", args.path));
    }
    if !args.allow_any_path {
        ensure_restore_path_allowed(storage, path)?;
    }

    let file = std::fs::File::open(path).map_err(|e| format!("Failed to read backup: {e}"))?;
    if !file.metadata().map_err(|e| e.to_string())?.is_file() {
        return Err("Restore requires a regular file".into());
    }
    let mut backup_bytes = Vec::new();
    file.take(MAX_RESTORE_BYTES + 1)
        .read_to_end(&mut backup_bytes)
        .map_err(|e| format!("Failed to read backup: {e}"))?;
    if u64::try_from(backup_bytes.len()).unwrap_or(u64::MAX) > MAX_RESTORE_BYTES {
        return Err("Restore exceeds the 64 MiB input limit".into());
    }
    if backup_bytes.starts_with(b"SQLite format 3\0") {
        return Err(
            "Restore expected JSON, but this file is a raw SQLite database backup. Use portable export/import for cross-device transfer, or replace the database file manually while Vestige is stopped."
                .to_string(),
        );
    }
    let backup_content = String::from_utf8(backup_bytes)
        .map_err(|_| "Restore file is not UTF-8 JSON".to_string())?;

    if let Ok(archive) = serde_json::from_str::<PortableArchive>(&backup_content)
        && archive.archive_format == vestige_core::PORTABLE_ARCHIVE_FORMAT
    {
        let mode = if args.merge {
            PortableImportMode::Merge
        } else {
            PortableImportMode::EmptyOnly
        };
        let report = storage
            .import_portable_archive(&archive, mode)
            .map_err(|e| e.to_string())?;
        return Ok(json!({
            "tool": "restore",
            "success": true,
            "mode": if args.merge { "portable-merge" } else { "portable" },
            "tables": archive.tables.len(),
            "rows": archive.total_rows(),
            "tablesImported": report.tables_imported,
            "rowsImported": report.rows_imported,
            "tablesSkipped": report.tables_skipped,
            "rowsInserted": report.rows_inserted,
            "rowsUpdated": report.rows_updated,
            "rowsDeleted": report.rows_deleted,
            "rowsSkipped": report.rows_skipped,
            "conflictsKeptLocal": report.conflicts_kept_local,
            "ftsRebuilt": report.fts_rebuilt,
            "message": format!("Imported {} rows from portable archive.", report.rows_imported),
        }));
    }

    let memories = parse_legacy_memories(&backup_content)?;
    let total = memories.len();
    if total > MAX_LEGACY_MEMORIES {
        return Err("Legacy restore exceeds the 10000-memory limit".into());
    }
    if total == 0 {
        return Ok(json!({
            "tool": "restore",
            "success": true,
            "restored": 0,
            "total": 0,
            "message": "No memories found in backup file.",
        }));
    }

    let staging_dir = tempfile::tempdir().map_err(|e| e.to_string())?;
    let staging = vestige_core::open_storage(Some(staging_dir.path().join("restore.db")))
        .map_err(|e| format!("Restore staging failed: {e}"))?;

    for memory in &memories {
        if memory.content.trim().is_empty() {
            return Err("Restore validation failed; target unchanged: empty memory content".into());
        }
        staging
            .ingest(IngestInput {
                content: memory.content.clone(),
                node_type: memory
                    .node_type
                    .clone()
                    .unwrap_or_else(|| "fact".to_string()),
                source: memory.source.clone(),
                sentiment_score: 0.0,
                sentiment_magnitude: 0.0,
                tags: memory.tags.clone().unwrap_or_default(),
                valid_from: None,
                valid_until: None,
                validity_inferred: false,
                source_envelope: None,
            })
            .map_err(|e| format!("Restore validation failed; target unchanged: {e}"))?;
    }

    let mut archive = staging
        .export_portable_archive()
        .map_err(|e| e.to_string())?;
    archive
        .tables
        .retain(|table| table.name == "knowledge_nodes");
    for table in &mut archive.tables {
        if let Some(index) = table.columns.iter().position(|c| c == "has_embedding") {
            for row in &mut table.rows {
                if let Some(slot) = row.get_mut(index) {
                    *slot = vestige_core::storage::PortableValue::Integer(0);
                }
            }
        }
    }
    storage
        .import_portable_archive(&archive, PortableImportMode::Merge)
        .map_err(|e| {
            format!("Restore import reported an error; inspect target before retrying: {e}")
        })?;

    Ok(json!({
        "tool": "restore",
        "success": true,
        "atomic": true,
        "embeddingStatus": "pending",
        "restored": total,
        "errors": 0,
        "total": total,
        "message": format!("Restored {total}/{total} memories from backup."),
    }))
}

fn ensure_restore_path_allowed(storage: &Arc<Storage>, path: &Path) -> Result<(), String> {
    let canonical_path = path
        .canonicalize()
        .map_err(|e| format!("Failed to resolve restore path: {e}"))?;
    let exports_dir = storage.sidecar_dir("exports");
    let backups_dir = storage.sidecar_dir("backups");

    for dir in [&exports_dir, &backups_dir] {
        if dir.exists() {
            let canonical_dir = dir
                .canonicalize()
                .map_err(|e| format!("Failed to resolve allowed restore directory: {e}"))?;
            if canonical_path.starts_with(&canonical_dir) {
                return Ok(());
            }
        }
    }

    Err(format!(
        "MCP restore is restricted to {} and {} by default. Pass allowAnyPath=true only for trusted local files.",
        exports_dir.display(),
        backups_dir.display()
    ))
}
