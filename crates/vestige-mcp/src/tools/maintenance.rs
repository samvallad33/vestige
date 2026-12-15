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

#[allow(
    clippy::unused_async,
    reason = "MCP tool entrypoint keeps async signature for uniform dispatch"
)]
pub async fn execute_system_status(
    storage: &Arc<Storage>,
    cognitive: &Arc<Mutex<CognitiveEngine>>,
    args: Option<Value>,
) -> Result<Value, String> {
    const DIAGNOSTIC_ID_LIMIT: usize = 10;

    let parsed: SystemStatusArgs = match args {
        Some(v) => serde_json::from_value(v).map_err(|e| format!("Invalid arguments: {e}"))?,
        None => SystemStatusArgs::default(),
    };
    let include_schema = parsed.schema_introspection.unwrap_or(false);
    let stats = storage.get_stats().map_err(|e| e.to_string())?;

    let status = if stats.total_nodes == 0 {
        "empty"
    } else if stats.average_retention < 0.3 {
        "critical"
    } else if stats.average_retention < 0.5 {
        "degraded"
    } else {
        "healthy"
    };

    let embedding_coverage = if stats.total_nodes > 0 {
        (i64_to_f64(stats.nodes_with_active_embeddings) / i64_to_f64(stats.total_nodes)) * 100.0
    } else {
        0.0
    };
    let embeddings_compiled_in = crate::embeddings_compiled_in();

    let mut warnings = Vec::new();
    if stats.average_retention < 0.5 && stats.total_nodes > 0 {
        warnings.push("Low average retention - promote or review the memories still needed");
    }
    if stats.nodes_due_for_review > 10 {
        warnings.push("Many memories are due for review");
    }
    if embeddings_compiled_in {
        if stats.total_nodes > 0 && stats.nodes_with_active_embeddings == 0 {
            warnings.push("No active-model embeddings generated - semantic search unavailable");
        }
        if embedding_coverage < 50.0 && stats.total_nodes > 10 {
            warnings.push("Low embedding coverage - run consolidate to improve semantic search");
        }
    } else {
        warnings.push(
            "No embedding runtime in this build - memories are found by exact handle only (a full id or an exact tag)",
        );
    }
    if stats.nodes_with_mismatched_embeddings > 0 {
        warnings.push(
            "Stored embeddings from another model are present - run consolidate after changing embedding models",
        );
    }

    let last_consolidation = storage.get_last_consolidation().ok().flatten();
    let last_dream = storage.get_last_dream().ok().flatten();
    let saves_since_last_dream = last_dream.map_or(stats.total_nodes, |dt| {
        storage.count_memories_since(dt).unwrap_or(0)
    });
    let last_backup = storage.last_backup_timestamp();

    let mut diagnostics: Vec<Value> = Vec::new();
    let strata = crate::strata_memory::is_strata_backend(storage.as_ref());
    let upkeep_action = if strata { "dream" } else { "consolidate" };

    let below_30 = storage.count_memories_below_retention(0.3).unwrap_or(0);
    if below_30 > 0 {
        let worst = storage
            .lowest_retention_nodes(DIAGNOSTIC_ID_LIMIT)
            .unwrap_or_default();
        let severity = if stats.total_nodes > 0 && below_30 * 2 >= stats.total_nodes {
            "critical"
        } else {
            "warning"
        };
        diagnostics.push(json!({
            "code": "low_retention",
            "severity": severity,
            "detail": format!("{below_30} memories below 30% retention; worst listed first by id"),
            "count": below_30,
            "memoryIds": worst.iter().map(|(id, _)| id.as_str()).collect::<Vec<_>>(),
            "memoryIdsTruncated": usize::try_from(below_30).is_ok_and(|c| c > DIAGNOSTIC_ID_LIMIT),
            "nextAction": {"tool": "maintain", "args": {"action": upkeep_action}},
        }));
    }

    if stats.nodes_due_for_review > 10 {
        let due_ids = storage
            .due_for_review_node_ids(DIAGNOSTIC_ID_LIMIT)
            .unwrap_or_default();
        diagnostics.push(json!({
            "code": "due_for_review",
            "severity": "warning",
            "detail": format!("{} memories are past their next_review timestamp; oldest due listed first", stats.nodes_due_for_review),
            "count": stats.nodes_due_for_review,
            "memoryIds": due_ids,
            "memoryIdsTruncated": usize::try_from(stats.nodes_due_for_review).is_ok_and(|c| c > DIAGNOSTIC_ID_LIMIT),
            "nextAction": {"tool": "maintain", "args": {"action": upkeep_action}},
        }));
    }

    if embeddings_compiled_in && stats.total_nodes > 0 {
        let missing = stats.total_nodes - stats.nodes_with_active_embeddings;
        if stats.nodes_with_active_embeddings == 0 {
            diagnostics.push(json!({
                "code": "embedding_coverage_gap",
                "severity": "critical",
                "detail": "No memory has an active-model embedding; semantic recall is blind",
                "count": missing,
                "nextAction": {"tool": "maintain", "args": {"action": "consolidate", "phase": "embeddings"}},
            }));
        } else if embedding_coverage < 50.0 && stats.total_nodes > 10 {
            diagnostics.push(json!({
                "code": "embedding_coverage_gap",
                "severity": "warning",
                "detail": format!("Embedding coverage is {embedding_coverage:.1}% ({} of {} memories)", stats.nodes_with_active_embeddings, stats.total_nodes),
                "count": missing,
                "nextAction": {"tool": "maintain", "args": {"action": "consolidate", "phase": "embeddings"}},
            }));
        }
        if stats.nodes_with_mismatched_embeddings > 0 {
            diagnostics.push(json!({
                "code": "embedding_model_mismatch",
                "severity": "warning",
                "detail": format!("{} memories hold embeddings from a model other than the active profile", stats.nodes_with_mismatched_embeddings),
                "count": stats.nodes_with_mismatched_embeddings,
                "nextAction": {"tool": "maintain", "args": {"action": "consolidate"}},
            }));
        }
    }

    if !strata {
        match last_consolidation {
            Some(ts) if (Utc::now() - ts).num_days() > 7 => {
                let age_days = (Utc::now() - ts).num_days();
                diagnostics.push(json!({
                    "code": "stale_consolidation",
                    "severity": "info",
                    "detail": format!("Last consolidation ran {age_days} days ago; FSRS decay scores go stale between runs"),
                    "nextAction": {"tool": "maintain", "args": {"action": "consolidate"}},
                }));
            }
            None if stats.total_nodes > 0 => {
                diagnostics.push(json!({
                    "code": "stale_consolidation",
                    "severity": "info",
                    "detail": "Consolidation has never run on this store",
                    "nextAction": {"tool": "maintain", "args": {"action": "consolidate"}},
                }));
            }
            _ => {}
        }
    }

    if storage.get_retention_trend().unwrap_or_default() == "declining" {
        diagnostics.push(json!({
            "code": "retention_trend_declining",
            "severity": "warning",
            "detail": "Average retention is declining across recent consolidation snapshots",
            "nextAction": {"tool": "memory_status", "args": {"view": "retention"}},
        }));
    }

    let mut recommendations = Vec::new();
    if status == "critical" {
        recommendations
            .push("CRITICAL: Many memories have very low retention. Review important memories.");
    }
    if stats.nodes_due_for_review > 5 {
        recommendations.push("Review due memories to strengthen retention.");
    }
    if embeddings_compiled_in && stats.nodes_with_active_embeddings < stats.total_nodes {
        recommendations.push("Run 'consolidate' to generate active-model embeddings.");
    }
    if stats.total_nodes > 100 && stats.average_retention < 0.7 {
        recommendations.push("Consider reviewing memories periodically.");
    }
    if status == "healthy" && recommendations.is_empty() {
        recommendations.push("The store is healthy.");
    }

    let (active, dormant, silent, unavailable) =
        storage.state_distribution().map_err(|e| e.to_string())?;
    let total = active + dormant + silent + unavailable;

    let scheduler = FSRSScheduler::default();
    let fsrs_preview = storage
        .get_all_nodes(1, 0)
        .map_err(|e| e.to_string())?
        .into_iter()
        .next()
        .map(|rep| {
            let mut state = scheduler.new_card();
            state.difficulty = rep.difficulty;
            state.stability = rep.stability;
            state.reps = rep.reps;
            state.lapses = rep.lapses;
            state.last_review = rep.last_accessed;
            let elapsed = scheduler.days_since_review(&state.last_review);
            let preview = scheduler.preview_reviews(&state, elapsed);
            json!({
                "representativeMemoryId": rep.id,
                "representativeBasis": "newest memory",
                "elapsedDays": format!("{elapsed:.1}"),
                "intervalIfGood": preview.good.interval,
                "intervalIfEasy": preview.easy.interval,
                "intervalIfHard": preview.hard.interval,
                "currentRetrievability": format!("{:.3}", preview.good.retrievability),
            })
        });

    let cognitive_health = cognitive.try_lock().ok().map(|cog| {
        let scheduler_stats = cog.consolidation_scheduler.get_activity_stats();
        json!({
            "activationNetworkSize": cog.activation_network.edge_count(),
            "predictionAccuracy": "0.00",
            "modulesActive": crate::cognitive::COGNITIVE_MODULE_COUNT,
            "schedulerStats": {
                "totalEvents": scheduler_stats.total_events,
                "eventsPerMinute": scheduler_stats.events_per_minute,
                "isIdle": scheduler_stats.is_idle,
                "timeUntilNextConsolidation": format!("{:?}", cog.consolidation_scheduler.time_until_next()),
            },
        })
    });

    let mut response = json!({
        "tool": "system_status",
        "status": status,
        "warnings": warnings,
        "diagnostics": diagnostics,
        "recommendations": recommendations,
        "embeddingReady": false,
        "embeddingsCompiledIn": embeddings_compiled_in,
        "totalMemories": stats.total_nodes,
        "dueForReview": stats.nodes_due_for_review,
        "averageRetention": stats.average_retention,
        "averageStorageStrength": stats.average_storage_strength,
        "averageRetrievalStrength": stats.average_retrieval_strength,
        "withEmbeddings": stats.nodes_with_embeddings,
        "withActiveEmbeddings": stats.nodes_with_active_embeddings,
        "mismatchedEmbeddings": stats.nodes_with_mismatched_embeddings,
        "embeddingCoverage": format!("{embedding_coverage:.1}%"),
        "embeddingModel": stats.embedding_model,
        "activeEmbeddingModel": stats.active_embedding_model,
        "oldestMemory": stats.oldest_memory.map(|dt| dt.to_rfc3339()),
        "newestMemory": stats.newest_memory.map(|dt| dt.to_rfc3339()),
        "stateDistribution": {
            "active": active,
            "dormant": dormant,
            "silent": silent,
            "unavailable": unavailable,
            "sampled": total,
            "basis": "full",
        },
        "fsrsPreview": fsrs_preview,
        "cognitiveHealth": cognitive_health,
        "cognitiveKernel": crate::cognitive_kernel::kernel_telemetry(storage.as_ref()),
        "automationTriggers": {
            "lastDreamTimestamp": last_dream.map(|dt| dt.to_rfc3339()),
            "savesSinceLastDream": saves_since_last_dream,
            "lastBackupTimestamp": last_backup.map(|dt| dt.to_rfc3339()),
            "lastConsolidationTimestamp": last_consolidation.map(|dt| dt.to_rfc3339()),
        },
    });

    if parsed.detail.as_deref() != Some("full") {
        if let Some(object) = response.as_object_mut() {
            object.remove("cognitiveHealth");
            object.remove("fsrsPreview");
            if !embeddings_compiled_in {
                for key in [
                    "embeddingReady",
                    "withEmbeddings",
                    "withActiveEmbeddings",
                    "mismatchedEmbeddings",
                    "embeddingCoverage",
                    "embeddingModel",
                    "activeEmbeddingModel",
                ] {
                    object.remove(key);
                }
            }
        }
        if let Some(warnings) = response.get_mut("warnings").and_then(Value::as_array_mut) {
            warnings.retain(|w| {
                !w.as_str()
                    .unwrap_or("")
                    .to_ascii_lowercase()
                    .contains("embedding")
            });
        }
        if let Some(diagnostics) = response
            .get_mut("diagnostics")
            .and_then(Value::as_array_mut)
        {
            diagnostics.retain(|row| {
                !row.get("code")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .starts_with("embedding_")
            });
        }
    }

    if include_schema {
        let intro = storage.schema_introspection().map_err(|e| e.to_string())?;
        let tables_json: Vec<Value> = intro
            .tables
            .iter()
            .map(|t| json!({"name": t.name, "rows": t.rows, "columns": t.columns}))
            .collect();
        if let Some(obj) = response.as_object_mut() {
            obj.insert(
                "schema".to_string(),
                json!({
                    "schemaVersion": intro.schema_version,
                    "schemaVersionAppliedAt": intro.schema_version_applied_at.map(|dt| dt.to_rfc3339()),
                    "tables": tables_json,
                    "embeddingNullCount": intro.embedding_null_count,
                    "activeEmbeddingModel": intro.active_embedding_model,
                    "activeEmbeddingDimensions": intro.active_embedding_dimensions,
                }),
            );
        }
    }

    Ok(response)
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
