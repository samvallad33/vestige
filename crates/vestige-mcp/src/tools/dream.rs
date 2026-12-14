//! Dream tool — explicit dream trigger that replays recorded edges and folds FSRS.

use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;
use tokio::sync::Mutex;

use crate::cognitive::CognitiveEngine;
use vestige_core::{DreamHistoryRecord, KnowledgeNode, Rating, Storage};

#[derive(Deserialize, Default)]
struct DreamArgs {
    memory_count: Option<usize>,
    min_similarity: Option<f64>,
    max_pairs: Option<usize>,
    after: Option<String>,
    scope: Option<String>,
}

pub fn schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "scope": { "type": "string", "default": "user" },
            "after": {
                "type": "string",
                "description": "ID cursor from previous dream page. Cross-page pairs are outside this page's analysis."
            },
            "max_pairs": {
                "type": "integer",
                "minimum": 10,
                "maximum": 124_750,
                "default": 1225,
                "description": "Upper bound for within-page memory pairs; reduces selected memory count."
            },
            "memory_count": {
                "type": "integer",
                "description": "Maximum memories in a scoped ID page (default: 50)",
                "default": 50,
                "minimum": 5,
                "maximum": 500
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
    args: Option<Value>,
) -> Result<Value, String> {
    let parsed: DreamArgs =
        serde_json::from_value(args.unwrap_or_else(|| json!({}))).map_err(|e| e.to_string())?;
    let mut memory_count = parsed.memory_count.unwrap_or(50);
    let max_pairs = parsed.max_pairs.unwrap_or(1225);
    if !(5..=500).contains(&memory_count)
        || !(10..=124_750).contains(&max_pairs)
        || parsed
            .min_similarity
            .is_some_and(|n| !n.is_finite() || !(0.0..=1.0).contains(&n))
    {
        return Err("invalid memory_count, max_pairs or min_similarity".into());
    }
    while memory_count * (memory_count - 1) / 2 > max_pairs {
        memory_count -= 1;
    }
    let scope = parsed.scope.unwrap_or_else(|| "user".into());
    if scope.trim().is_empty() {
        return Err("scope must not be empty".into());
    }
    let edge_strength_floor = parsed.min_similarity.unwrap_or(0.5);

    let started = std::time::Instant::now();
    let (page, has_more) = storage
        .maintenance_memory_page(memory_count, parsed.after.as_deref(), &scope)
        .map_err(|e| e.to_string())?;
    let next_cursor = page.last().map(|node| node.id.clone());
    let mut live: Vec<KnowledgeNode> = page
        .into_iter()
        .filter(|node| node.suppression_count == 0 && node.is_currently_valid())
        .collect();
    live.sort_by(|left, right| left.id.cmp(&right.id));
    if live.len() < 5 {
        return Ok(json!({
            "hasMore": has_more,
            "nextCursor": next_cursor,
            "scope": scope,
            "maxPairs": max_pairs,
            "status": "insufficient_memories",
            "message": format!("Need at least 5 memories to dream. Current count: {}", live.len()),
            "count": live.len()
        }));
    }

    let page_ids: BTreeSet<&str> = live.iter().map(|node| node.id.as_str()).collect();
    let mut qualifying: Vec<_> = storage
        .get_all_connections()
        .map_err(|e| e.to_string())?
        .into_iter()
        .filter(|e| {
            e.strength >= edge_strength_floor
                && page_ids.contains(e.source_id.as_str())
                && page_ids.contains(e.target_id.as_str())
        })
        .collect();
    qualifying.sort_by(|l, r| {
        (&l.source_id, &l.target_id, &l.link_type).cmp(&(&r.source_id, &r.target_id, &r.link_type))
    });

    let mut pairs = BTreeSet::new();
    let mut endpoints = BTreeSet::new();
    for edge in &qualifying {
        let pair = if edge.source_id <= edge.target_id {
            (edge.source_id.clone(), edge.target_id.clone())
        } else {
            (edge.target_id.clone(), edge.source_id.clone())
        };
        pairs.insert(pair);
        endpoints.insert(edge.source_id.clone());
        endpoints.insert(edge.target_id.clone());
    }

    let by_id: HashMap<&str, &KnowledgeNode> =
        live.iter().map(|node| (node.id.as_str(), node)).collect();
    let mut reviews = Vec::with_capacity(endpoints.len());
    let mut memories_strengthened = 0_u64;
    for id in &endpoints {
        let node = by_id
            .get(id.as_str())
            .ok_or_else(|| format!("recorded edge endpoint {id} left the page"))?;
        let rating = fsrs_replay_rating(node);
        if rating.as_i32() >= 3 {
            memories_strengthened += 1;
        }
        reviews.push(json!({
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
    let dream_recorded = storage
        .save_dream_history(&DreamHistoryRecord {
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
        })
        .is_ok();
    let duration_ms_u64 = u64::try_from(elapsed_ms).unwrap_or(u64::MAX);

    Ok(json!({
        "hasMore": has_more,
        "nextCursor": next_cursor,
        "scope": scope,
        "maxPairs": max_pairs,
        "status": "completed",
        "dreamRecorded": dream_recorded,
        "basis": "recorded_edges_fsrs",
        "selection": "recorded_edges_fsrs",
        "edgeStrengthFloor": edge_strength_floor,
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
        "emptyBecause": qualifying.is_empty().then(|| format!(
            "no recorded edge with strength >= {edge_strength_floor} joins two memories on this page, so there was nothing to replay; record typed edges, or lower min_similarity (the edge-strength floor)"
        )),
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

fn fsrs_replay_rating(node: &KnowledgeNode) -> Rating {
    if node.lapses > node.reps {
        Rating::Again
    } else if node.retention_strength >= 0.9 && node.stability >= 1.0 {
        Rating::Easy
    } else if node.retention_strength >= 0.5 {
        Rating::Good
    } else if node.retention_strength >= 0.2 {
        Rating::Hard
    } else {
        Rating::Again
    }
}
