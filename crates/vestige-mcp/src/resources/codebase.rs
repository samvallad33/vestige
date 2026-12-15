//! `codebase://` URI scheme resources for the MCP server.

use std::collections::HashSet;
use std::sync::Arc;

use serde_json::{Value, json};
use vestige_core::{RecallInput, SearchMode, Storage};

#[allow(
    clippy::unused_async,
    reason = "MCP resource handler awaited by server::read_resource"
)]
pub async fn read(storage: &Arc<Storage>, uri: &str) -> Result<String, String> {
    let raw = uri.strip_prefix("codebase://").unwrap_or("");
    let (path, query) = match raw.split_once('?') {
        Some((p, q)) => (p, Some(q)),
        None => (raw, None),
    };

    match path {
        "structure" => read_structure(storage),
        "patterns" => read_typed_nodes(storage, query, "pattern", "pattern", "patterns"),
        "decisions" => read_typed_nodes(
            storage,
            query,
            "decision",
            "decision architecture",
            "decisions",
        ),
        _ => Err(format!("Unknown codebase resource: {path}")),
    }
}

fn parse_codebase_param(query: Option<&str>) -> Option<String> {
    query.and_then(|q| {
        q.split('&').find_map(|pair| {
            let (k, v) = pair.split_once('=')?;
            (k == "codebase").then(|| v.to_string())
        })
    })
}

fn keyword_recall(
    storage: &Arc<Storage>,
    query: String,
    limit: i32,
) -> Vec<vestige_core::KnowledgeNode> {
    storage
        .recall(RecallInput {
            query,
            limit,
            min_retention: 0.0,
            search_mode: SearchMode::Keyword,
            valid_at: None,
        })
        .unwrap_or_default()
}

fn read_structure(storage: &Arc<Storage>) -> Result<String, String> {
    let mut nodes = Vec::new();
    let mut seen_ids = HashSet::new();
    for term in ["pattern", "decision", "architecture"] {
        for node in keyword_recall(storage, term.to_string(), 100) {
            if seen_ids.insert(node.id.clone()) {
                nodes.push(node);
            }
        }
    }

    let codebases: HashSet<String> = nodes
        .iter()
        .flat_map(|n| n.tags.iter())
        .filter_map(|tag| tag.strip_prefix("codebase:").map(str::to_string))
        .collect();
    let pattern_count = nodes.iter().filter(|n| n.node_type == "pattern").count();
    let decision_count = nodes.iter().filter(|n| n.node_type == "decision").count();

    serde_json::to_string_pretty(&json!({
        "knownCodebases": codebases.into_iter().collect::<Vec<_>>(),
        "totalPatterns": pattern_count,
        "totalDecisions": decision_count,
        "totalMemories": nodes.len(),
        "hint": "Use codebase://patterns?codebase=NAME or codebase://decisions?codebase=NAME for specific codebase context",
    }))
    .map_err(|e| e.to_string())
}

fn read_typed_nodes(
    storage: &Arc<Storage>,
    query: Option<&str>,
    node_type: &str,
    query_prefix: &str,
    list_key: &str,
) -> Result<String, String> {
    let codebase = parse_codebase_param(query);
    let search_query = match &codebase {
        Some(cb) => format!("{query_prefix} codebase:{cb}"),
        None => query_prefix.to_string(),
    };
    let items: Vec<Value> = keyword_recall(storage, search_query, 50)
        .into_iter()
        .filter(|n| n.node_type == node_type)
        .map(|n| {
            json!({
                "id": n.id,
                "content": n.content,
                "tags": n.tags,
                "retentionStrength": n.retention_strength,
                "createdAt": n.created_at.to_rfc3339(),
                "source": n.source,
            })
        })
        .collect();

    let mut result = serde_json::Map::new();
    result.insert("codebase".into(), json!(codebase));
    result.insert("total".into(), json!(items.len()));
    result.insert(list_key.into(), Value::Array(items));
    serde_json::to_string_pretty(&Value::Object(result)).map_err(|e| e.to_string())
}
