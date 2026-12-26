//! Maintenance MCP Tools (`system_status`, `consolidate`, `backup`, `export`, `gc`).

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::Mutex;

use chrono::{NaiveDate, Utc};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::cognitive::CognitiveEngine;
use vestige_core::{FSRSScheduler, Storage};

#[path = "maintenance/status.rs"]
mod status;
pub use status::*;

fn create_private_file(path: &Path) -> std::io::Result<std::fs::File> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(path)
    }
    #[cfg(not(unix))]
    {
        std::fs::File::create(path)
    }
}

pub fn consolidate_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "budgetMs": {"type": "integer", "minimum": 1, "maximum": 10000, "default": 1000},
            "phase": {"type": "string", "enum": ["all", "lifecycle", "logs"], "default": "all"},
            "batchSize": {"type": "integer", "minimum": 1, "maximum": 1000, "default": 10,
                "description": "Bounded phases: selected memories or log rows per call."},
            "after": {"type": "string", "description": "Lifecycle phase: nextCursor from the previous page. Omit after a sweep to retry failures and discover earlier inserts."},
            "dry_run": {"type": "boolean", "default": true, "description": "Bounded phases: preview the selected batch without inference or mutation."}
        }
    })
}

pub fn backup_schema() -> Value {
    json!({"type": "object", "properties": {}})
}

pub fn export_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "format": {
                "type": "string",
                "description": "Export format: 'json' (default), 'jsonl', or 'portable' for exact Vestige-to-Vestige transfer",
                "enum": ["json", "jsonl", "portable"],
                "default": "json"
            },
            "tags": {"type": "array", "items": {"type": "string"}, "description": "Filter by tags (ALL must match)"},
            "since": {"type": "string", "description": "Only export memories created after this date (YYYY-MM-DD)"},
            "path": {"type": "string", "description": "Custom filename (not path). File is saved in the active Vestige data directory's exports/ folder. Default: memories-{timestamp}.{format}"}
        }
    })
}

pub fn gc_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "batchSize": {"type": "integer", "minimum": 1, "maximum": 1000, "default": 100},
            "after": {"type": "string", "description": "Live scan cursor from previous page; omit after completing a sweep."},
            "budgetMs": {"type": "integer", "minimum": 1, "maximum": 10000, "default": 1000},
            "min_retention": {
                "type": "number",
                "description": "Legacy engine only: delete memories with retention below this threshold (default: 0.1). Strata lists no candidates and deletes nothing.",
                "default": 0.1,
                "minimum": 0.0,
                "maximum": 1.0
            },
            "max_age_days": {
                "type": "integer",
                "description": "Legacy engine only: only delete memories older than this many days (optional additional filter)",
                "minimum": 1
            },
            "dry_run": {
                "type": "boolean",
                "description": "If true (default), only report what would be deleted without actually deleting",
                "default": true
            }
        }
    })
}

pub fn system_status_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "schema_introspection": {
                "type": "boolean",
                "description": "When true, extends the response with a 'schema' block carrying the SQLite schema version, per-table row counts + column lists, and embedding-coverage convenience fields. Default: false (response shape unchanged). Use this for audit / migration-guard / downstream-upgrade scripts that otherwise have to read SQLite directly.",
                "default": false
            },
            "detail": {
                "type": "string",
                "enum": ["compact", "full"],
                "description": "compact (default) omits scheduler, FSRS and embedding blocks; full returns them.",
                "default": "compact"
            }
        }
    })
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct SystemStatusArgs {
    #[serde(alias = "schema_introspection")]
    schema_introspection: Option<bool>,
    detail: Option<String>,
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ConsolidateArgs {
    phase: Option<String>,
    batch_size: Option<usize>,
    budget_ms: Option<u64>,
    after: Option<String>,
    #[serde(alias = "dry_run")]
    dry_run: Option<bool>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ExportArgs {
    format: Option<String>,
    tags: Option<Vec<String>>,
    since: Option<String>,
    path: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct GcArgs {
    batch_size: Option<usize>,
    after: Option<String>,
    budget_ms: Option<u64>,
    #[serde(alias = "min_retention")]
    min_retention: Option<f64>,
    #[serde(alias = "max_age_days")]
    max_age_days: Option<u64>,
    #[serde(alias = "dry_run")]
    dry_run: Option<bool>,
}

fn i64_to_f64(v: i64) -> f64 {
    let hi = i32::try_from(v >> 32).unwrap_or(0);
    let lo = u32::try_from(v & 0xFFFF_FFFF).unwrap_or(0);
    f64::from(hi) * 4_294_967_296.0 + f64::from(lo)
}

pub async fn execute_consolidate(
    storage: &Arc<Storage>,
    args: Option<Value>,
) -> Result<Value, String> {
    let parsed: ConsolidateArgs = serde_json::from_value(args.unwrap_or_else(|| json!({})))
        .map_err(|error| error.to_string())?;
    let phase = parsed.phase.as_deref().unwrap_or("all");
    if !matches!(phase, "all" | "lifecycle" | "logs") {
        return Err("phase must be all, lifecycle or logs".into());
    }
    if crate::strata_memory::is_strata_backend(storage.as_ref()) {
        return Err(super::unavailable::withheld_in_4_0(
            "maintain action 'consolidate'",
            super::unavailable::CONSOLIDATE_NOOP,
        ));
    }
    match phase {
        "lifecycle" | "logs" => {
            let is_logs = phase == "logs";
            let storage = Arc::clone(storage);
            return tokio::task::spawn_blocking(move || {
                if is_logs {
                    if parsed.after.is_some() || parsed.budget_ms.is_some() {
                        return Err(vestige_core::storage::StorageError::Init(
                            "logs uses repeatable row batches; after and budgetMs are unsupported"
                                .into(),
                        ));
                    }
                    storage.maintain_log_batch(
                        parsed.batch_size.unwrap_or(100),
                        parsed.dry_run.unwrap_or(true),
                    )
                } else {
                    storage.maintain_lifecycle_batch(
                        parsed.batch_size.unwrap_or(100),
                        parsed.after.as_deref(),
                        parsed.budget_ms.unwrap_or(1000),
                        parsed.dry_run.unwrap_or(true),
                    )
                }
            })
            .await
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string());
        }
        "all" => {
            if parsed.batch_size.is_some()
                || parsed.after.is_some()
                || parsed.dry_run.is_some()
                || parsed.budget_ms.is_some()
            {
                return Err("batchSize, after and dry_run require a bounded phase".into());
            }
        }
        _ => return Err("phase must be all, lifecycle or logs".into()),
    }
    let result = storage.run_consolidation().map_err(|e| e.to_string())?;
    Ok(json!({
        "tool": "consolidate",
        "nodesProcessed": result.nodes_processed,
        "nodesPromoted": result.nodes_promoted,
        "nodesPruned": result.nodes_pruned,
        "decayApplied": result.decay_applied,
        "embeddingsGenerated": result.embeddings_generated,
        "duplicatesMerged": result.duplicates_merged,
        "activationsComputed": result.activations_computed,
        "w20Optimized": result.w20_optimized,
        "durationMs": result.duration_ms,
    }))
}

fn path_size(path: &Path) -> u64 {
    let Ok(meta) = std::fs::metadata(path) else {
        return 0;
    };
    if meta.is_dir() {
        std::fs::read_dir(path).map_or(0, |entries| {
            entries.flatten().map(|e| path_size(&e.path())).sum()
        })
    } else {
        meta.len()
    }
}

#[allow(
    clippy::unused_async,
    reason = "MCP tool entrypoint keeps async signature for uniform dispatch"
)]
pub async fn execute_backup(storage: &Arc<Storage>, _args: Option<Value>) -> Result<Value, String> {
    let backup_dir = storage.sidecar_dir("backups");
    std::fs::create_dir_all(&backup_dir)
        .map_err(|e| format!("Failed to create backup directory: {e}"))?;

    let timestamp = Utc::now().format("%Y%m%d-%H%M%S");
    let ext = if crate::strata_memory::is_strata_backend(storage.as_ref()) {
        "strata"
    } else {
        "db"
    };
    let backup_path = backup_dir.join(format!("vestige-{timestamp}.{ext}"));

    storage
        .backup_to(&backup_path)
        .map_err(|e| format!("Failed to create backup: {e}"))?;

    Ok(json!({
        "tool": "backup",
        "path": backup_path.display().to_string(),
        "sizeBytes": path_size(&backup_path),
        "timestamp": Utc::now().to_rfc3339(),
    }))
}

fn resolve_export_path(
    storage: &Storage,
    custom_path: Option<&str>,
    default_name: String,
) -> Result<PathBuf, String> {
    let export_dir = storage.sidecar_dir("exports");
    std::fs::create_dir_all(&export_dir)
        .map_err(|e| format!("Failed to create export directory: {e}"))?;
    if let Some(p) = custom_path {
        let filename = Path::new(p)
            .file_name()
            .ok_or("Invalid export filename: must be a simple filename, not a path")?;
        let name_str = filename.to_str().ok_or("Invalid filename encoding")?;
        if name_str.contains("..") {
            return Err("Invalid export filename: '..' not allowed".to_string());
        }
        Ok(export_dir.join(filename))
    } else {
        Ok(export_dir.join(default_name))
    }
}

#[allow(
    clippy::unused_async,
    reason = "MCP tool entrypoint keeps async signature for uniform dispatch"
)]
pub async fn execute_export(storage: &Arc<Storage>, args: Option<Value>) -> Result<Value, String> {
    let args: ExportArgs = match args {
        Some(v) => serde_json::from_value(v).map_err(|e| format!("Invalid arguments: {e}"))?,
        None => ExportArgs::default(),
    };

    let format = args.format.unwrap_or_else(|| "json".to_string());
    if !matches!(format.as_str(), "json" | "jsonl" | "portable") {
        return Err(format!(
            "Invalid format '{format}'. Must be 'json', 'jsonl', or 'portable'."
        ));
    }

    let timestamp = Utc::now().format("%Y%m%d-%H%M%S");
    if format == "portable" {
        if args.tags.as_ref().is_some_and(|tags| !tags.is_empty()) || args.since.is_some() {
            return Err(
                "Portable export is exact and does not support tags or since filters.".to_string(),
            );
        }
        let export_path = resolve_export_path(
            storage.as_ref(),
            args.path.as_deref(),
            format!("vestige-portable-{timestamp}.json"),
        )?;
        let archive = storage
            .export_portable_archive_to_path(&export_path)
            .map_err(|e| e.to_string())?;
        let file_size = std::fs::metadata(&export_path).map_or(0, |m| m.len());
        return Ok(json!({
            "tool": "export",
            "path": export_path.display().to_string(),
            "format": "portable",
            "archiveFormat": archive.archive_format,
            "schemaVersion": archive.schema_version,
            "tablesExported": archive.tables.len(),
            "rowsExported": archive.total_rows(),
            "sizeBytes": file_size,
        }));
    }

    let since_date = match &args.since {
        Some(date_str) => {
            let naive = NaiveDate::parse_from_str(date_str, "%Y-%m-%d")
                .map_err(|e| format!("Invalid date '{date_str}': {e}. Use YYYY-MM-DD."))?;
            let dt = naive
                .and_hms_opt(0, 0, 0)
                .ok_or_else(|| format!("Invalid date '{date_str}': midnight out of range"))?;
            Some(dt.and_utc())
        }
        None => None,
    };
    let tag_filter: Vec<String> = args.tags.unwrap_or_default();

    let mut all_nodes = Vec::new();
    let mut offset = 0i32;
    loop {
        let batch = storage
            .get_all_nodes(500, offset)
            .map_err(|e| e.to_string())?;
        let batch_len = batch.len();
        all_nodes.extend(batch);
        if batch_len < 500 || all_nodes.len() >= 100_000 {
            break;
        }
        offset += 500;
    }

    let filtered: Vec<&vestige_core::KnowledgeNode> = all_nodes
        .iter()
        .filter(|node| {
            since_date.is_none_or(|since_dt| node.created_at >= since_dt)
                && tag_filter
                    .iter()
                    .all(|tag| node.tags.iter().any(|t| t == tag))
        })
        .collect();

    let export_path = resolve_export_path(
        storage.as_ref(),
        args.path.as_deref(),
        format!("memories-{timestamp}.{format}"),
    )?;
    let file = create_private_file(&export_path)
        .map_err(|e| format!("Failed to create export file: {e}"))?;
    let mut writer = std::io::BufWriter::new(file);

    match format.as_str() {
        "json" => {
            serde_json::to_writer_pretty(&mut writer, &filtered)
                .map_err(|e| format!("Failed to write JSON: {e}"))?;
            writer.write_all(b"\n").map_err(|e| e.to_string())?;
        }
        "jsonl" => {
            for node in &filtered {
                serde_json::to_writer(&mut writer, node)
                    .map_err(|e| format!("Failed to write JSONL: {e}"))?;
                writer.write_all(b"\n").map_err(|e| e.to_string())?;
            }
        }
        other => {
            return Err(format!(
                "unsupported export format: {other:?}. Expected 'json' or 'jsonl'."
            ));
        }
    }
    writer.flush().map_err(|e| e.to_string())?;
    let file_size = std::fs::metadata(&export_path).map_or(0, |m| m.len());

    Ok(json!({
        "tool": "export",
        "path": export_path.display().to_string(),
        "format": format,
        "memoriesExported": filtered.len(),
        "totalMemories": all_nodes.len(),
        "sizeBytes": file_size,
    }))
}

pub async fn execute_gc(storage: &Arc<Storage>, args: Option<Value>) -> Result<Value, String> {
    let args: GcArgs =
        serde_json::from_value(args.unwrap_or_else(|| json!({}))).map_err(|e| e.to_string())?;
    let storage = Arc::clone(storage);
    tokio::task::spawn_blocking(move || {
        storage.maintain_gc_batch(
            args.batch_size.unwrap_or(100),
            args.after.as_deref(),
            args.budget_ms.unwrap_or(1000),
            args.dry_run.unwrap_or(true),
            args.min_retention.unwrap_or(0.1),
            args.max_age_days,
        )
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())
}
