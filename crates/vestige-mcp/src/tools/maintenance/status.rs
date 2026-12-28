use super::{
    Arc, CognitiveEngine, FSRSScheduler, Mutex, Storage, SystemStatusArgs, Utc, Value, i64_to_f64,
    json,
};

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
