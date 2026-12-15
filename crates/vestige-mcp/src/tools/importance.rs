//! Importance Score Tool — structural score from recorded edges and FSRS reviews on Strata,
//! with legacy free-text heuristic fallback on legacy stores.

use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::sync::Arc;
use tokio::sync::Mutex;

use crate::cognitive::CognitiveEngine;
use vestige_core::neuroscience::importance_signals::TEXT_SCORING_COMPILED_IN;
use vestige_core::{ImportanceContext, Storage};

pub fn schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "id": {
                "type": "string",
                "description": "Full id of the memory to score from its recorded structure: typed-edge counts and FSRS review counts, each returned with the score."
            },
            "content": {
                "type": "string",
                "description": "Legacy engine only: free text to score with the v3 word heuristics. Refused on Strata; pass id."
            },
            "context_topics": {
                "type": "array",
                "items": { "type": "string" },
                "description": "Legacy engine only, with content: topics for novelty detection."
            },
            "project": {
                "type": "string",
                "description": "Legacy engine only, with content: project name for context."
            }
        }
    })
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ImportanceArgs {
    id: Option<String>,
    content: Option<String>,
    #[serde(alias = "context_topics")]
    context_topics: Option<Vec<String>>,
    project: Option<String>,
}

const FORMULA: &str = "edges.total + reviews.count - reviews.lapses";
const STRUCTURE_NOTE: &str = "Counted from the log: the typed edges that touch this memory, and its FSRS reviews (the save itself, each promote, each demote, each dream replay). A lapse is a review rated 1, which is what demote records. No content, tag or name is read.";
const TEXT_SCORING_REFUSAL: &str = "scoring free text needs word heuristics (novelty against a learned word model, an emotion lexicon), which are not Strata operations; pass id, the full id of a memory, to score it from its recorded edges and reviews";

pub async fn execute(
    storage: &Arc<Storage>,
    cognitive: &Arc<Mutex<CognitiveEngine>>,
    args: Option<Value>,
) -> Result<Value, String> {
    let v = args.ok_or_else(|| "Missing arguments".to_string())?;
    let args: ImportanceArgs =
        serde_json::from_value(v).map_err(|e| format!("Invalid arguments: {e}"))?;

    let id = args
        .id
        .as_deref()
        .map(str::trim)
        .filter(|id| !id.is_empty());
    let has_content = args
        .content
        .as_deref()
        .is_some_and(|c| !c.trim().is_empty());

    if let Some(id) = id {
        if has_content {
            return Err(
                "Pass id or content, not both: id scores a stored memory from its recorded structure; content is the legacy text scorer"
                    .to_string(),
            );
        }
        return structural_score(storage, id);
    }
    if !has_content {
        return Err(
            "importance_score needs id: the full id of the memory to score from its recorded edges and reviews"
                .to_string(),
        );
    }
    if !TEXT_SCORING_COMPILED_IN || crate::strata_memory::is_strata_backend(storage.as_ref()) {
        return Err(super::unavailable::withheld_in_4_0(
            "maintain action 'importance_score' with free-text 'content'",
            TEXT_SCORING_REFUSAL,
        ));
    }
    legacy_text_score(cognitive, args).await
}

fn structural_score(storage: &Arc<Storage>, id: &str) -> Result<Value, String> {
    let node = storage
        .get_node(id)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| {
            format!(
                "Memory not found: {id}. importance_score takes a full memory id; recall with handle resolves a tag or an id prefix to one."
            )
        })?;
    let edges = storage
        .get_connections_for_memory(&node.id)
        .map_err(|e| e.to_string())?;

    let mut by_kind: BTreeMap<String, u64> = BTreeMap::new();
    let (mut incoming, mut outgoing) = (0_u64, 0_u64);
    for edge in &edges {
        *by_kind.entry(edge.link_type.clone()).or_default() += 1;
        if edge.source_id == node.id {
            outgoing += 1;
        }
        if edge.target_id == node.id {
            incoming += 1;
        }
    }
    let total = u64::try_from(edges.len()).unwrap_or(u64::MAX);
    let reviews = u64::try_from(node.reps).unwrap_or(0);
    let lapses = u64::try_from(node.lapses).unwrap_or(0);
    let score = i64::try_from(total.saturating_add(reviews)).unwrap_or(i64::MAX)
        - i64::try_from(lapses).unwrap_or(i64::MAX);
    let latest_receipt = storage
        .get_receipt(&node.id)
        .ok()
        .flatten()
        .map(|r| r.receipt_id);

    Ok(json!({
        "id": node.id,
        "nodeType": node.node_type,
        "basis": "recorded_structure",
        "score": score,
        "formula": FORMULA,
        "computedFrom": {
            "edges": {
                "total": total,
                "incoming": incoming,
                "outgoing": outgoing,
                "byKind": by_kind,
            },
            "reviews": {
                "count": reviews,
                "lapses": lapses,
            },
        },
        "latestReceiptId": latest_receipt,
        "note": STRUCTURE_NOTE,
    }))
}

async fn legacy_text_score(
    cognitive: &Arc<Mutex<CognitiveEngine>>,
    args: ImportanceArgs,
) -> Result<Value, String> {
    let content = args.content.unwrap_or_default();
    let mut context = ImportanceContext::current();
    if let Some(project) = args.project {
        context = context.with_project(project);
    }
    if let Some(topics) = args.context_topics {
        context = context.with_tags(topics);
    }

    let (score, emotional_markers) = {
        let cog = cognitive.lock().await;
        (
            cog.importance_signals
                .compute_importance(&content, &context),
            cog.arousal_signal.detect_emotional_markers(&content),
        )
    };

    let markers_json: Vec<Value> = emotional_markers
        .iter()
        .map(|m| json!({ "type": format!("{:?}", m.marker_type), "text": m.text, "intensity": m.intensity }))
        .collect();

    Ok(json!({
        "basis": "text_heuristics",
        "composite": score.composite,
        "channels": {
            "novelty": score.novelty,
            "arousal": score.arousal,
            "reward": score.reward,
            "attention": score.attention
        },
        "encodingBoost": score.encoding_boost,
        "consolidationPriority": format!("{:?}", score.consolidation_priority),
        "weightsUsed": {
            "novelty": score.weights_used.novelty,
            "arousal": score.weights_used.arousal,
            "reward": score.weights_used.reward,
            "attention": score.weights_used.attention
        },
        "explanations": {
            "novelty": score.novelty_explanation.as_ref().map(|e| format!("{e:?}")),
            "arousal": score.arousal_explanation.as_ref().map(|e| format!("{e:?}")),
            "reward": score.reward_explanation.as_ref().map(|e| format!("{e:?}")),
            "attention": score.attention_explanation.as_ref().map(|e| format!("{e:?}"))
        },
        "emotionalMarkers": markers_json,
        "summary": score.summary(),
        "dominantSignal": score.dominant_signal()
    }))
}
