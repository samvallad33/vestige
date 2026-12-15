//! First-class contradiction surface over recorded Strata tension edges.

use chrono::{DateTime, Utc};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::HashSet;
use std::sync::Arc;

use vestige_core::{DEFAULT_MEMORY_SCOPE, KnowledgeNode, Storage};

pub fn schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "topic": {
                "type": "string",
                "description": "Optional topic/query to scope contradiction detection. If omitted, scans recent memories."
            },
            "since": {
                "type": "string",
                "description": "Optional RFC3339 timestamp; only memories updated after this time are considered."
            },
            "min_trust": {
                "type": "number",
                "description": "Minimum trust score for both sides of a contradiction.",
                "minimum": 0.0,
                "maximum": 1.0,
                "default": 0.3
            },
            "limit": {
                "type": "integer",
                "description": "Maximum memories to analyze before pairwise contradiction detection.",
                "minimum": 2,
                "maximum": 200,
                "default": 50
            },
            "scope": { "type": "string", "description": "Memory namespace. Defaults to 'user'." },
            "includeCrossScope": {
                "type": "boolean",
                "description": "Inspect all namespaces only when explicitly true.",
                "default": false
            }
        }
    })
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ContradictionArgs {
    topic: Option<String>,
    since: Option<String>,
    #[serde(alias = "min_trust")]
    min_trust: Option<f64>,
    limit: Option<i32>,
    scope: Option<String>,
    #[serde(alias = "include_cross_scope")]
    include_cross_scope: Option<bool>,
}

const SUPPORTED_FIELDS: &[&str] = &[
    "mode",
    "topic",
    "since",
    "min_trust",
    "minTrust",
    "limit",
    "scope",
    "includeCrossScope",
    "include_cross_scope",
    "runId",
    "run_id",
];

const TENSION_EDGES: &[&str] = &["corrects", "supersedes", "contradicts", "closed_by"];

const STRATA_TOPIC_REQUIRED: &str = concat!(
    "similarity_disabled: recall(mode=\"contradictions\"): ",
    "Unscoped contradiction scan requires pairwise similarity; ",
    "pass an exact handle (memory id or exact tag) in topic ",
    "to inspect recorded tension edges"
);

fn validate_envelope(value: &Value) -> Result<(), String> {
    let object = value
        .as_object()
        .ok_or_else(|| "Contradictions-mode arguments must be an object".to_string())?;
    let unsupported: Vec<&str> = object
        .keys()
        .map(String::as_str)
        .filter(|field| !SUPPORTED_FIELDS.contains(field))
        .collect();
    if !unsupported.is_empty() {
        return Err(format!(
            "Unsupported recall contradictions-mode field(s): {}. Use mode='lookup' or mode='reason' for those controls.",
            unsupported.join(", ")
        ));
    }
    Ok(())
}

fn parse_scope(args: &ContradictionArgs) -> Result<(String, bool), String> {
    let scope = args
        .scope
        .as_deref()
        .unwrap_or(DEFAULT_MEMORY_SCOPE)
        .trim()
        .to_string();
    if scope.is_empty() || scope.len() > 200 || scope.chars().any(char::is_control) {
        return Err(
            "Invalid scope: expected a non-empty identifier of at most 200 visible characters"
                .to_string(),
        );
    }
    Ok((scope, args.include_cross_scope.unwrap_or(false)))
}

fn node_trust(n: &KnowledgeNode) -> f64 {
    super::cross_reference::compute_trust(n.retention_strength, n.stability, n.reps, n.lapses)
}

#[allow(
    clippy::unused_async,
    reason = "MCP tool entrypoint keeps async signature for uniform dispatch"
)]
pub async fn execute(storage: &Arc<Storage>, args: Option<Value>) -> Result<Value, String> {
    let args: ContradictionArgs = match args {
        Some(value) => {
            validate_envelope(&value)?;
            serde_json::from_value(value).map_err(|e| format!("Invalid arguments: {e}"))?
        }
        None => ContradictionArgs::default(),
    };

    let (scope, cross_scope) = parse_scope(&args)?;
    let since_dt = args
        .since
        .as_deref()
        .map(|raw| {
            DateTime::parse_from_rfc3339(raw)
                .map(|dt| dt.with_timezone(&Utc))
                .map_err(|e| format!("Invalid since timestamp: {e}"))
        })
        .transpose()?;

    if !crate::strata_memory::is_strata_backend(storage.as_ref()) {
        return Err(
            "similarity_disabled: contradictions are not a recorded edge; embeddings, cosine, BM25, FTS, Jaccard, and keyword or name matching are not Strata operations"
                .into(),
        );
    }

    let topic = args
        .topic
        .as_deref()
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .ok_or_else(|| STRATA_TOPIC_REQUIRED.to_string())?;
    let resolved = storage.resolve_handle(topic);
    if resolved.ids.is_empty() {
        return Err(STRATA_TOPIC_REQUIRED.into());
    }
    let tf: HashSet<String> = resolved.ids.into_iter().collect();
    let retired = storage.superseded_node_ids().map_err(|e| e.to_string())?;
    let min_trust = args.min_trust.unwrap_or(0.0).clamp(0.0, 1.0);
    let max_pairs = usize::try_from(args.limit.unwrap_or(50).clamp(2, 200)).unwrap_or(50);

    let mut edges: Vec<_> = storage
        .get_all_connections()
        .map_err(|e| e.to_string())?
        .into_iter()
        .filter(|e| TENSION_EDGES.contains(&e.link_type.as_str()) && e.source_id != e.target_id)
        .collect();
    edges.sort_by_key(|e| std::cmp::Reverse(e.created_at));

    let mut seen = HashSet::new();
    let mut pairs = Vec::new();
    let mut supersessions = Vec::new();
    for edge in edges {
        if pairs.len() + supersessions.len() >= max_pairs {
            break;
        }
        if !tf.contains(&edge.source_id) && !tf.contains(&edge.target_id) {
            continue;
        }
        // Orthogonal separation: `supersedes` edges replace their target (so target is
        // in `retired` by definition). Never self-cancel `supersedes`; report them under
        // `supersessions` while keeping `contradictions` strictly for active overlapping intervals.
        let is_supersedes = edge.link_type == "supersedes";
        if !is_supersedes
            && (retired.contains(&edge.source_id) || retired.contains(&edge.target_id))
        {
            continue;
        }
        if !cross_scope
            && (!storage
                .node_is_in_scope(&edge.source_id, &scope)
                .unwrap_or(false)
                || !storage
                    .node_is_in_scope(&edge.target_id, &scope)
                    .unwrap_or(false))
        {
            continue;
        }
        let (Some(source), Some(target)) = (
            storage
                .get_node(&edge.source_id)
                .map_err(|e| e.to_string())?,
            storage
                .get_node(&edge.target_id)
                .map_err(|e| e.to_string())?,
        ) else {
            continue;
        };
        if let Some(since) = since_dt
            && source.updated_at < since
            && target.updated_at < since
            && edge.created_at < since
        {
            continue;
        }
        let (trust_src, trust_tgt) = (node_trust(&source), node_trust(&target));
        if trust_src < min_trust
            || trust_tgt < min_trust
            || !seen.insert((
                edge.source_id.clone(),
                edge.target_id.clone(),
                edge.link_type.clone(),
            ))
        {
            continue;
        }
        if is_supersedes {
            supersessions.push(json!({
                "head_id": source.id,
                "head_preview": source.content.chars().take(200).collect::<String>(),
                "superseded_id": target.id,
                "replaced_at": edge.created_at.to_rfc3339(),
                "relation": "supersedes",
                "tension_kind": "supersedes",
            }));
            continue;
        }
        let (a, ta, b, tb) = if source.created_at <= target.created_at {
            (&source, trust_src, &target, trust_tgt)
        } else {
            (&target, trust_tgt, &source, trust_src)
        };
        pairs.push(json!({
            "memory_a_id": a.id,
            "memory_b_id": b.id,
            "memory_a_preview": a.content.chars().take(200).collect::<String>(),
            "memory_b_preview": b.content.chars().take(200).collect::<String>(),
            "memory_a_type": a.node_type,
            "memory_b_type": b.node_type,
            "memory_a_created": a.created_at.to_rfc3339(),
            "memory_b_created": b.created_at.to_rfc3339(),
            "memory_a_tags": a.tags,
            "memory_b_tags": b.tags,
            "trust_a": (ta * 100.0).round() / 100.0,
            "trust_b": (tb * 100.0).round() / 100.0,
            "strength": edge.strength.clamp(0.0, 1.0),
            "relation": edge.link_type,
            "tension_kind": "contradicts",
            "source_id": edge.source_id,
            "target_id": edge.target_id,
            "recorded_at": edge.created_at.to_rfc3339(),
        }));
    }

    Ok(json!({
        "contradictions": pairs,
        "supersessions": supersessions,
        "total": pairs.len(),
        "supersessions_total": supersessions.len(),
        "scope": if cross_scope { "all" } else { scope.as_str() },
        "source": "recorded_tension_edges",
    }))
}
