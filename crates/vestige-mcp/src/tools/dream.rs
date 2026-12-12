//! Dream tool — Explicit dream trigger that replays recorded edges and folds FSRS.
//!
//! The Strata path does not score content. It consolidates one id page by
//! replaying recorded edges whose strength meets the floor, then folds one
//! FSRS review per endpoint from that card's state alone.

use std::sync::Arc;
use tokio::sync::Mutex;

use crate::cognitive::CognitiveEngine;
use vestige_core::Storage;

pub fn schema() -> serde_json::Value {
    serde_json::json!({
        "type": "object",
        "properties": {
            "scope":{"type":"string","default":"user"},
            "after":{"type":"string","description":"ID cursor from previous dream page. Cross-page pairs are outside this page's analysis."},
            "max_pairs":{"type":"integer","minimum":10,"maximum":124_750,"default":1225,"description":"Upper bound for within-page memory pairs; reduces selected memory count."},
            "memory_count": {
                "type": "integer",
                "description": "Maximum memories in a scoped ID page (default: 50)",
                "default": 50, "minimum":5, "maximum":500
            },
            "min_similarity": {
                "type": "number",
                "description": "Strata: the minimum strength a recorded edge needs to be replayed, echoed back as edgeStrengthFloor. 0.0-1.0, default 0.5.",
                "minimum": 0.0,
                "maximum": 1.0,
                "default": 0.5
            }
        }
    })
}

#[allow(
    clippy::unused_async,
    reason = "MCP tool entrypoint keeps async signature for uniform dispatch"
)]
pub async fn execute(
    storage: &Arc<Storage>,
    _cognitive: &Arc<Mutex<CognitiveEngine>>,
    args: Option<serde_json::Value>,
) -> Result<serde_json::Value, String> {
    #[derive(serde::Deserialize, Default)]
    struct Args {
        memory_count: Option<usize>,
        min_similarity: Option<f64>,
        max_pairs: Option<usize>,
        after: Option<String>,
        scope: Option<String>,
    }
    let parsed: Args = serde_json::from_value(args.unwrap_or_else(|| serde_json::json!({})))
        .map_err(|e| e.to_string())?;
    let requested = parsed.memory_count.unwrap_or(50);
    let max_pairs = parsed.max_pairs.unwrap_or(1225);
    if !(5..=500).contains(&requested)
        || !(10..=124_750).contains(&max_pairs)
        || parsed
            .min_similarity
            .is_some_and(|n| !n.is_finite() || !(0.0..=1.0).contains(&n))
    {
        return Err("invalid memory_count, max_pairs or min_similarity".into());
    }
    let mut memory_count = requested;
    while memory_count * (memory_count - 1) / 2 > max_pairs {
        memory_count -= 1;
    }
    let scope = parsed.scope.unwrap_or_else(|| "user".into());
    if scope.trim().is_empty() {
        return Err("scope must not be empty".into());
    }
    execute_strata(
        storage,
        &StrataDreamArgs {
            scope,
            memory_count,
            max_pairs,
            after: parsed.after,
            edge_strength_floor: parsed.min_similarity.unwrap_or(0.5),
        },
    )
}

struct StrataDreamArgs {
    scope: String,
    memory_count: usize,
    max_pairs: usize,
    after: Option<String>,
    edge_strength_floor: f64,
}

/// Replay recorded edges and fold FSRS. Content, tags, and names are not read.
fn execute_strata(
    storage: &Arc<Storage>,
    args: &StrataDreamArgs,
) -> Result<serde_json::Value, String> {
    let started = std::time::Instant::now();
    let (page, has_more) = storage
        .maintenance_memory_page(args.memory_count, args.after.as_deref(), &args.scope)
        .map_err(|e| e.to_string())?;
    let next_cursor = page.last().map(|node| node.id.clone());
    let mut live: Vec<vestige_core::KnowledgeNode> = page
        .into_iter()
        .filter(|node| node.suppression_count == 0 && node.is_currently_valid())
        .collect();
    live.sort_by(|left, right| left.id.cmp(&right.id));
    if live.len() < 5 {
        return Ok(serde_json::json!({
            "hasMore": has_more,
            "nextCursor": next_cursor,
            "scope": args.scope,
            "maxPairs": args.max_pairs,
            "status": "insufficient_memories",
            "message": format!("Need at least 5 memories to dream. Current count: {}", live.len()),
            "count": live.len()
        }));
    }

    let page_ids: std::collections::BTreeSet<&str> =
        live.iter().map(|node| node.id.as_str()).collect();
    let mut qualifying = Vec::new();
    for edge in storage.get_all_connections().map_err(|e| e.to_string())? {
        if edge.strength < args.edge_strength_floor {
            continue;
        }
        if page_ids.contains(edge.source_id.as_str()) && page_ids.contains(edge.target_id.as_str())
        {
            qualifying.push(edge);
        }
    }
    qualifying.sort_by(|left, right| {
        (&left.source_id, &left.target_id, &left.link_type).cmp(&(
            &right.source_id,
            &right.target_id,
            &right.link_type,
        ))
    });

    let mut pairs = std::collections::BTreeSet::new();
    let mut endpoints = std::collections::BTreeSet::new();
    for edge in &qualifying {
        let (first, second) = if edge.source_id <= edge.target_id {
            (edge.source_id.clone(), edge.target_id.clone())
        } else {
            (edge.target_id.clone(), edge.source_id.clone())
        };
        pairs.insert((first, second));
        endpoints.insert(edge.source_id.clone());
        endpoints.insert(edge.target_id.clone());
    }

    let by_id: std::collections::HashMap<&str, &vestige_core::KnowledgeNode> =
        live.iter().map(|node| (node.id.as_str(), node)).collect();
    let mut reviews = Vec::with_capacity(endpoints.len());
    let mut memories_strengthened = 0u64;
    for id in &endpoints {
        let node = by_id
            .get(id.as_str())
            .ok_or_else(|| format!("recorded edge endpoint {id} left the page"))?;
        let rating = fsrs_replay_rating(node);
        if rating.as_i32() >= 3 {
            memories_strengthened += 1;
        }
        reviews.push(serde_json::json!({
            "id": id,
            "rating": rating.as_i32(),
            "retention": node.retention_strength,
            "stability": node.stability,
            "repsBefore": node.reps,
            "lapses": node.lapses,
        }));
        storage
            .mark_reviewed(id, rating)
            .map_err(|e| e.to_string())?;
    }

    let elapsed_ms = started.elapsed().as_millis();
    let dream_record = vestige_core::DreamHistoryRecord {
        dreamed_at: chrono::Utc::now(),
        duration_ms: i64::try_from(elapsed_ms).unwrap_or(i64::MAX),
        memories_replayed: i32::try_from(live.len()).unwrap_or(i32::MAX),
        connections_found: i32::try_from(pairs.len()).unwrap_or(i32::MAX),
        insights_generated: 0,
        memories_strengthened: i32::try_from(reviews.len()).unwrap_or(i32::MAX),
        memories_compressed: 0,
        phase_nrem1_ms: None,
        phase_nrem3_ms: None,
        phase_rem_ms: None,
        phase_integration_ms: None,
        summaries_generated: None,
        emotional_memories_processed: None,
        creative_connections_found: None,
    };
    let dream_recorded = storage.save_dream_history(&dream_record).is_ok();
    let duration_ms_u64 = u64::try_from(elapsed_ms).unwrap_or(u64::MAX);

    Ok(serde_json::json!({
        "hasMore": has_more,
        "nextCursor": next_cursor,
        "scope": args.scope,
        "maxPairs": args.max_pairs,
        "status": "completed",
        "dreamRecorded": dream_recorded,
        "basis": "recorded_edges_fsrs",
        "selection": "recorded_edges_fsrs",
        "edgeStrengthFloor": args.edge_strength_floor,
        "memoriesReplayed": live.len(),
        "edgesConsidered": qualifying.len(),
        "edgesConsolidated": pairs.len(),
        "memoriesReviewed": reviews.len(),
        "memoriesStrengthened": memories_strengthened,
        "connectionsFound": pairs.len(),
        "discovery": super::unavailable::part(
            super::unavailable::EMBEDDINGS_UNAVAILABLE,
            "Finding new connections between memories needs embeddings, which this build does not ship. A dream here replays and re-weights edges the log already recorded.",
        ),
        "emptyBecause": if qualifying.is_empty() {
            Some(format!(
                "no recorded edge with strength >= {} joins two memories on this page, so there was nothing to replay; record typed edges, or lower min_similarity (the edge-strength floor)",
                args.edge_strength_floor
            ))
        } else {
            None
        },
        "insights": [],
        "connectionsPersisted": 0,
        "insightsPersisted": 0,
        "wakingTagsProcessed": 0,
        "wakingTagsCleared": 0,
        "reviews": reviews,
        "durationMs": duration_ms_u64,
        "stats": {
            "new_connections_found": 0,
            "connections_persisted": 0,
            "insights_persisted": 0,
            "memories_strengthened": memories_strengthened,
            "memories_compressed": 0,
            "insights_generated": 0,
            "duration_ms": duration_ms_u64,
        }
    }))
}

fn fsrs_replay_rating(node: &vestige_core::KnowledgeNode) -> vestige_core::Rating {
    if node.lapses > node.reps {
        vestige_core::Rating::Again
    } else if node.retention_strength >= 0.9 && node.stability >= 1.0 {
        vestige_core::Rating::Easy
    } else if node.retention_strength >= 0.5 {
        vestige_core::Rating::Good
    } else if node.retention_strength >= 0.2 {
        vestige_core::Rating::Hard
    } else {
        vestige_core::Rating::Again
    }
}
