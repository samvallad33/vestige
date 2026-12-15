//! `memory://` URI scheme resources for the MCP server.

use std::sync::Arc;

use serde_json::{Value, json};
use vestige_core::Storage;

#[allow(
    clippy::unused_async,
    reason = "async resource handler signature expected by server dispatch"
)]
pub async fn read(storage: &Arc<Storage>, uri: &str) -> Result<String, String> {
    let raw = uri.strip_prefix("memory://").unwrap_or("");
    let (path, query) = match raw.split_once('?') {
        Some((p, q)) => (p, Some(q)),
        None => (raw, None),
    };

    match path {
        "stats" => read_stats(storage),
        "recent" => read_recent(storage, parse_query_param(query, "n", 10)),
        "decaying" => read_decaying(storage),
        "due" => read_due(storage),
        "intentions" => read_intentions(storage),
        "intentions/due" => read_triggered_intentions(storage),
        "proof-header" => crate::resources::proof_header::read(storage.as_ref()),
        "insights" => read_insights(storage),
        "consolidation-log" => read_consolidation_log(storage),
        _ => Err(format!("Unknown memory resource: {path}")),
    }
}

fn pretty(value: &Value) -> Result<String, String> {
    serde_json::to_string_pretty(value).map_err(|e| e.to_string())
}

fn summary_200(content: &str) -> String {
    if content.len() > 200 {
        let end = content.floor_char_boundary(200);
        format!("{}...", content.get(..end).unwrap_or(content))
    } else {
        content.to_string()
    }
}

fn priority_label(priority: i32) -> &'static str {
    match priority {
        1 => "low",
        3 => "high",
        4 => "critical",
        _ => "normal",
    }
}

fn parse_query_param(query: Option<&str>, key: &str, default: i32) -> i32 {
    query
        .and_then(|q| {
            q.split('&').find_map(|pair| {
                let (k, v) = pair.split_once('=')?;
                (k == key).then(|| v.parse().ok()).flatten()
            })
        })
        .unwrap_or(default)
        .clamp(1, 100)
}

#[allow(
    clippy::cast_precision_loss,
    reason = "node counts for percentage telemetry fit comfortably within f64 52-bit mantissa"
)]
fn count_pct(part: i64, total: i64) -> f64 {
    if total > 0 {
        (part as f64 / total as f64) * 100.0
    } else {
        0.0
    }
}

fn read_stats(storage: &Arc<Storage>) -> Result<String, String> {
    let stats = storage.get_stats().map_err(|e| e.to_string())?;
    let embedding_coverage = count_pct(stats.nodes_with_embeddings, stats.total_nodes);
    let status = if stats.total_nodes == 0 {
        "empty"
    } else if stats.average_retention < 0.3 {
        "critical"
    } else if stats.average_retention < 0.5 {
        "degraded"
    } else {
        "healthy"
    };

    pretty(&json!({
        "status": status,
        "totalNodes": stats.total_nodes,
        "nodesDueForReview": stats.nodes_due_for_review,
        "averageRetention": stats.average_retention,
        "averageStorageStrength": stats.average_storage_strength,
        "averageRetrievalStrength": stats.average_retrieval_strength,
        "oldestMemory": stats.oldest_memory.map(|d| d.to_rfc3339()),
        "newestMemory": stats.newest_memory.map(|d| d.to_rfc3339()),
        "nodesWithEmbeddings": stats.nodes_with_embeddings,
        "embeddingCoverage": format!("{embedding_coverage:.1}%"),
        "embeddingModel": stats.embedding_model,
        "embeddingServiceReady": false,
    }))
}

fn read_recent(storage: &Arc<Storage>, limit: i32) -> Result<String, String> {
    let nodes = storage.get_all_nodes(limit, 0).map_err(|e| e.to_string())?;
    let items: Vec<Value> = nodes
        .iter()
        .map(|n| {
            json!({
                "id": n.id,
                "summary": summary_200(&n.content),
                "nodeType": n.node_type,
                "tags": n.tags,
                "createdAt": n.created_at.to_rfc3339(),
                "retentionStrength": n.retention_strength,
            })
        })
        .collect();
    pretty(&json!({ "total": nodes.len(), "items": items }))
}

fn read_decaying(storage: &Arc<Storage>) -> Result<String, String> {
    let mut decaying: Vec<_> = storage
        .get_all_nodes(100, 0)
        .map_err(|e| e.to_string())?
        .into_iter()
        .filter(|n| n.retention_strength < 0.5)
        .collect();
    decaying.sort_by(|a, b| {
        a.retention_strength
            .partial_cmp(&b.retention_strength)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let now = chrono::Utc::now();
    let items: Vec<Value> = decaying
        .iter()
        .take(20)
        .map(|n| {
            json!({
                "id": n.id,
                "summary": summary_200(&n.content),
                "retentionStrength": n.retention_strength,
                "daysSinceAccess": (now - n.last_accessed).num_days(),
                "lastAccessed": n.last_accessed.to_rfc3339(),
                "hint": if n.retention_strength < 0.2 {
                    "Critical - review immediately!"
                } else {
                    "Should be reviewed soon"
                },
            })
        })
        .collect();

    let recommendation = if decaying.is_empty() {
        "All memories are healthy!"
    } else if decaying.len() > 10 {
        "Many memories are decaying. Consider reviewing the most important ones."
    } else {
        "Some memories need attention. Review to strengthen retention."
    };

    pretty(&json!({
        "total": decaying.len(),
        "showing": items.len(),
        "items": items,
        "recommendation": recommendation,
    }))
}

fn read_due(storage: &Arc<Storage>) -> Result<String, String> {
    let nodes = storage.get_review_queue(20).map_err(|e| e.to_string())?;
    let items: Vec<Value> = nodes
        .iter()
        .map(|n| {
            json!({
                "id": n.id,
                "summary": summary_200(&n.content),
                "nodeType": n.node_type,
                "retentionStrength": n.retention_strength,
                "difficulty": n.difficulty,
                "reps": n.reps,
                "nextReview": n.next_review.map(|d| d.to_rfc3339()),
            })
        })
        .collect();
    pretty(&json!({
        "total": nodes.len(),
        "items": items,
        "instruction": "Use mark_reviewed with rating 1-4 to complete review",
    }))
}

fn read_intentions(storage: &Arc<Storage>) -> Result<String, String> {
    let intentions = storage.get_active_intentions().map_err(|e| e.to_string())?;
    let now = chrono::Utc::now();
    let mut overdue_count = 0usize;
    let items: Vec<Value> = intentions
        .iter()
        .map(|i| {
            let is_overdue = i.deadline.is_some_and(|d| d < now);
            overdue_count += usize::from(is_overdue);
            json!({
                "id": i.id,
                "description": i.content,
                "status": i.status,
                "priority": priority_label(i.priority),
                "createdAt": i.created_at.to_rfc3339(),
                "deadline": i.deadline.map(|d| d.to_rfc3339()),
                "isOverdue": is_overdue,
                "snoozedUntil": i.snoozed_until.map(|d| d.to_rfc3339()),
            })
        })
        .collect();

    pretty(&json!({
        "total": intentions.len(),
        "overdueCount": overdue_count,
        "items": items,
        "tip": "Use set_intention to add new intentions, complete_intention to mark done",
    }))
}

fn read_triggered_intentions(storage: &Arc<Storage>) -> Result<String, String> {
    let overdue = storage
        .get_overdue_intentions()
        .map_err(|e| e.to_string())?;
    let now = chrono::Utc::now();
    let items: Vec<Value> = overdue
        .iter()
        .map(|i| {
            let overdue_by = i.deadline.map(|d| {
                let dur = now - d;
                if dur.num_days() > 0 {
                    format!("{} days", dur.num_days())
                } else if dur.num_hours() > 0 {
                    format!("{} hours", dur.num_hours())
                } else {
                    format!("{} minutes", dur.num_minutes())
                }
            });
            json!({
                "id": i.id,
                "description": i.content,
                "priority": priority_label(i.priority),
                "deadline": i.deadline.map(|d| d.to_rfc3339()),
                "overdueBy": overdue_by,
            })
        })
        .collect();

    pretty(&json!({
        "triggered": items.len(),
        "items": items,
        "message": if items.is_empty() {
            "No overdue intentions!"
        } else {
            "These intentions need attention"
        },
    }))
}

fn read_insights(storage: &Arc<Storage>) -> Result<String, String> {
    let insights = storage.get_insights(50).map_err(|e| e.to_string())?;
    let pending_review = insights.iter().filter(|i| i.feedback.is_none()).count();
    let accepted = insights
        .iter()
        .filter(|i| i.feedback.as_deref() == Some("accepted"))
        .count();
    let items: Vec<Value> = insights
        .iter()
        .map(|i| {
            json!({
                "id": i.id,
                "insight": i.insight,
                "type": i.insight_type,
                "confidence": i.confidence,
                "noveltyScore": i.novelty_score,
                "sourceMemories": i.source_memories,
                "generatedAt": i.generated_at.to_rfc3339(),
                "feedback": i.feedback,
            })
        })
        .collect();

    pretty(&json!({
        "total": insights.len(),
        "pendingReview": pending_review,
        "accepted": accepted,
        "items": items,
        "tip": "These insights were discovered during memory consolidation",
    }))
}

fn read_consolidation_log(storage: &Arc<Storage>) -> Result<String, String> {
    let history = storage
        .get_consolidation_history(20)
        .map_err(|e| e.to_string())?;
    let last_run = storage
        .get_last_consolidation()
        .map_err(|e| e.to_string())?;
    let items: Vec<Value> = history
        .iter()
        .map(|h| {
            json!({
                "id": h.id,
                "completedAt": h.completed_at.to_rfc3339(),
                "durationMs": h.duration_ms,
                "memoriesReplayed": h.memories_replayed,
                "connectionsFound": h.connections_found,
                "connectionsStrengthened": h.connections_strengthened,
                "connectionsPruned": h.connections_pruned,
                "insightsGenerated": h.insights_generated,
            })
        })
        .collect();

    pretty(&json!({
        "lastRun": last_run.map(|d| d.to_rfc3339()),
        "totalRuns": history.len(),
        "history": items,
    }))
}
