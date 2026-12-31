//! Unified `exhume` Tool — handle-based exact/prefix resolution and legacy lookup/reason/contradictions dispatch.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use tokio::sync::Mutex;

use chrono::{DateTime, Utc};
use serde_json::{Value, json};
use vestige_core::neuroscience::ActiveForgettingSystem;
use vestige_core::retrieval::{Params, Query, RankRequest, Session, Turn, TurnLink, rank};
use vestige_core::storage::{HANDLE_REQUIRED_DETAIL, HandleKind, HandleResolution, MAX_CANDIDATES};
use vestige_core::{KnowledgeNode, OutputConfig, Storage};

use crate::cognitive::CognitiveEngine;

#[path = "exhume/handle.rs"]
mod handle;
#[path = "exhume/ranking.rs"]
mod ranking;
use handle::{filter_resolution_scope, handle_flow};
pub use ranking::*;

const MAX_NEIGHBOR_EDGES: usize = 20;
const DEFAULT_TAG_LIMIT: usize = 20;

fn prefix_descriptions(props: &mut serde_json::Map<String, Value>, fields: &[&str], prefix: &str) {
    for &field in fields {
        if let Some(property) = props.get_mut(field).and_then(Value::as_object_mut) {
            let prior = property
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or_default();
            property.insert(
                "description".to_string(),
                json!(format!("{prefix} {prior}")),
            );
        }
    }
}

pub fn schema() -> Value {
    let mut schema = super::search_unified::schema();
    if let Some(obj) = schema.as_object_mut() {
        obj.insert(
            "description".to_string(),
            json!("Deterministic memory exhume by exact id, handle, batch handles[], file path, tag_prefix, or recent=true. Zero vectors, zero hallucination."),
        );
        obj.remove("required");
        if let Some(props) = obj.get_mut("properties").and_then(Value::as_object_mut) {
            // Strip dead legacy SQLite-only fields so agents don't burn tokens or trigger unsupported-field errors on Strata.
            for legacy_key in [
                "min_similarity",
                "rank_native_fusion",
                "concrete",
                "context_topics",
                "retrieval_mode",
                "source_system",
                "source_project",
                "source_id",
                "source_type",
                "source_author",
                "source_updated_after",
                "source_updated_before",
                "source_status",
            ] {
                props.remove(legacy_key);
            }
            props.insert(
                "id".into(),
                json!({"type": "string", "description": "Exact memory id; alias for handle."}),
            );
            props.insert(
                "file".into(),
                json!({"type": "string", "description": "File path alias (auto-strips ./, :line, #symbol); resolves file:<path> handle."}),
            );
            props.insert(
                "handle".into(),
                json!({
                    "type": "string",
                    "description": "Exact memory id, unique 8+ char id prefix, or tag (e.g. file:src/auth.rs, symbol:verify, incident, vst:focusing)."
                }),
            );
            props.insert(
                "handles".into(),
                json!({
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": 16,
                    "description": "Batch lookup of up to 16 exact handles/ids/files in a single O(1) MCP call."
                }),
            );
            props.insert(
                "recent".into(),
                json!({
                    "type": "boolean",
                    "default": false,
                    "description": "When true, returns the top-N live memories in scope ranked by salience and recency (fast post-compaction re-grounding)."
                }),
            );
            props.insert(
                "tag_prefix".into(),
                json!({
                    "type": "string",
                    "description": "Exact tag prefix filter (e.g. 'file:crates/strata/' or 'incident') returning matching live memories in scope."
                }),
            );
            props.insert(
                "mode".into(),
                json!({
                    "type": "string",
                    "enum": ["lookup", "reason", "contradictions"],
                    "default": "lookup",
                    "description": "'lookup' (default): by handle; a free-text 'query' is legacy engine only. 'reason': legacy engine only; scoped supersession and contradiction analysis of 'query'; verify material claims against current sources. 'contradictions': legacy engine only; disagreement pairs for a 'topic', or recent memories."
                }),
            );
            props.insert(
                "depth".into(),
                json!({
                    "type": "integer",
                    "description": "[reason mode] How many memories to analyze (default 20, max 50).",
                    "minimum": 5,
                    "maximum": 50
                }),
            );
            props.insert(
                "topic".into(),
                json!({
                    "type": "string",
                    "description": "[contradictions mode] Topic to scope contradiction detection. If omitted, scans recent memories."
                }),
            );
            props.insert(
                "since".into(),
                json!({
                    "type": "string",
                    "description": "[contradictions mode] RFC3339 timestamp; only memories updated after this are considered."
                }),
            );
            props.insert(
                "min_trust".into(),
                json!({
                    "type": "number",
                    "minimum": 0.0,
                    "maximum": 1.0,
                    "description": "[contradictions mode] Minimum trust for both sides of a contradiction (default 0.3)."
                }),
            );

            prefix_descriptions(
                props,
                &[
                    "detail_level",
                    "context_topics",
                    "retrieval_mode",
                    "concrete",
                    "rank_native_fusion",
                ],
                "[lookup mode only; reason returns an unsupported-field error]",
            );
            prefix_descriptions(
                props,
                &[
                    "query",
                    "min_retention",
                    "min_similarity",
                    "exclude_types",
                    "include_types",
                    "token_budget",
                    "tag_prefix",
                    "validAt",
                    "source_system",
                    "source_project",
                    "source_id",
                    "source_type",
                    "source_author",
                    "source_updated_after",
                    "source_updated_before",
                    "source_status",
                ],
                "[lookup and reason modes; contradictions returns an unsupported-field error]",
            );
        }
    }
    schema
}

pub async fn execute(
    storage: &Arc<Storage>,
    cognitive: &Arc<Mutex<CognitiveEngine>>,
    output_config: &OutputConfig,
    args: Option<Value>,
) -> Result<Value, String> {
    let mode = args
        .as_ref()
        .and_then(|a| a.get("mode"))
        .and_then(Value::as_str)
        .unwrap_or("lookup");

    if mode == "lookup"
        && let Some(handled) = handle_flow(storage, &args)
    {
        return handled;
    }

    match mode {
        "lookup" => {
            if let Some(object) = args.as_ref().and_then(Value::as_object) {
                let wrong: Vec<&str> = ["depth", "topic", "since", "min_trust", "minTrust"]
                    .into_iter()
                    .filter(|field| object.contains_key(*field))
                    .collect();
                if !wrong.is_empty() {
                    return Err(format!(
                        "Unsupported exhume lookup-mode field(s): {}.",
                        wrong.join(", ")
                    ));
                }
            }
            super::search_unified::execute(storage, cognitive, output_config, args).await
        }
        "reason" => super::cross_reference::execute(storage, cognitive, args).await,
        "contradictions" => super::contradictions::execute(storage, args).await,
        other => Err(format!(
            "Unknown exhume mode '{other}'. Use lookup|reason|contradictions."
        )),
    }
}

pub fn rank_nodes_lexical(storage: &Storage, query: &str, top_k: usize) -> Vec<(String, f32)> {
    rank_nodes_lexical_scoped(storage, None, false, None, query, top_k)
}

fn handle_required_payload(storage: &Arc<Storage>, free_text: &str, scope: Option<&str>) -> Value {
    let mut candidates: Vec<(String, HandleKind)> = Vec::new();
    let text = free_text.trim();
    if !text.is_empty() {
        let mut queries: Vec<&str> = vec![text];
        if !crate::strata_memory::is_strata_backend(storage.as_ref()) {
            queries.extend(
                text.split(|c: char| {
                    !(c.is_alphanumeric() || c == '_' || c == '.' || c == '/' || c == '-')
                })
                .filter(|t| t.len() >= 3)
                .take(8),
            );
        }
        for q in queries {
            let r = filter_resolution_scope(storage.as_ref(), storage.resolve_handle(q), scope);
            for (id, kind) in r.ids.into_iter().map(|id| (id, r.kind)).chain(r.candidates) {
                if !candidates.iter().any(|(existing, _)| *existing == id) {
                    candidates.push((id, kind));
                }
            }
            if candidates.len() >= MAX_CANDIDATES {
                break;
            }
        }
        candidates.truncate(MAX_CANDIDATES);
    }
    json!({
        "error": "handle_required",
        "detail": HANDLE_REQUIRED_DETAIL,
        "candidates": candidates
            .iter()
            .map(|(id, kind)| json!({"id": id, "kind": kind.as_str()}))
            .collect::<Vec<_>>(),
        "discovered_handles": candidates
            .iter()
            .map(|(id, kind)| json!({"id": id, "kind": kind.as_str(), "handle": id}))
            .collect::<Vec<_>>(),
    })
}

fn truncate_content(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        text.to_string()
    } else {
        let mut s: String = text.chars().take(max_chars).collect();
        s.push('…');
        s
    }
}

fn node_payload_with_detail(node: &KnowledgeNode, detail_level: &str) -> Value {
    let currently_valid = node.is_currently_valid();
    let mut v = match detail_level {
        "brief" => json!({
            "id": node.id,
            "stability": node.stability,
            "type": node.node_type,
            "tags": node.tags,
            "createdAt": node.created_at.to_rfc3339(),
        }),
        "summary" => {
            let parsed_why = vestige_core::codebase::DecisionWhy::parse_from_content(&node.content);
            let content_cap = if parsed_why.is_some() { 2_400 } else { 240 };
            let mut summary_obj = json!({
                "id": node.id,
                "stability": node.stability,
                "type": node.node_type,
                "content": truncate_content(&node.content, content_cap),
                "tags": node.tags,
                "createdAt": node.created_at.to_rfc3339(),
            });
            if let (Some(dw), Some(map)) = (parsed_why, summary_obj.as_object_mut()) {
                map.insert("decisionWhy".to_string(), json!(dw));
            }
            summary_obj
        }
        _ => json!({
            "id": node.id,
            "stability": node.stability,
            "type": node.node_type,
            "content": node.content,
            "tags": node.tags,
            "createdAt": node.created_at.to_rfc3339(),
        }),
    };
    if !currently_valid && let Value::Object(map) = &mut v {
        map.insert("currentlyValid".to_string(), Value::Bool(false));
    }
    v
}

fn neighbor_node_payload(
    storage: &Storage,
    other: &str,
    full_neighbors: bool,
    seen_nodes: &mut HashSet<String>,
) -> Option<Value> {
    let first_seen = seen_nodes.insert(other.to_string());
    let max_chars = if full_neighbors {
        None
    } else if first_seen {
        Some(200)
    } else {
        Some(80)
    };
    let node = storage.get_node(other).ok().flatten()?;
    let currently_valid = node.is_currently_valid();
    let content = match max_chars {
        Some(lim) => truncate_content(&node.content, lim),
        None => node.content,
    };
    let mut v = json!({
        "id": node.id,
        "type": node.node_type,
        "content": content,
        "tags": node.tags,
        "createdAt": node.created_at.to_rfc3339(),
    });
    if !currently_valid && let Value::Object(map) = &mut v {
        map.insert("currentlyValid".to_string(), Value::Bool(false));
    }
    Some(v)
}

fn one_hop_neighbors(
    storage: &Arc<Storage>,
    ids: &[String],
    detail_level: &str,
    scope: Option<&str>,
) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::new();
    let mut seen_edges: HashSet<(String, String)> = HashSet::new();
    let mut seen_nodes: HashSet<String> = ids.iter().cloned().collect();
    let full_neighbors = detail_level == "full_neighbors";
    for id in ids {
        let Ok(connections) = storage.get_connections_for_memory(id) else {
            continue;
        };
        for edge in connections {
            if out.len() >= MAX_NEIGHBOR_EDGES {
                return out;
            }
            let other = if edge.source_id == *id {
                edge.target_id.as_str()
            } else {
                edge.source_id.as_str()
            };
            if scope.is_some_and(|sc| !storage.node_is_in_scope(other, sc).unwrap_or(false)) {
                continue;
            }
            if !seen_edges.insert((edge.source_id.clone(), edge.target_id.clone())) {
                continue;
            }
            let node =
                neighbor_node_payload(storage.as_ref(), other, full_neighbors, &mut seen_nodes);
            out.push(json!({
                "from": edge.source_id,
                "to": edge.target_id,
                "link_type": edge.link_type,
                "strength": edge.strength,
                "direction": if edge.source_id == *id { "outgoing" } else { "incoming" },
                "node": node,
            }));
        }
    }
    if out.len() < MAX_NEIGHBOR_EDGES
        && let Ok(receipts) = storage.salience_receipts()
    {
        let id_set: HashSet<&str> = ids.iter().map(String::as_str).collect();
        for (row, trig, mem) in active_receipt_pairs(&receipts) {
            if out.len() >= MAX_NEIGHBOR_EDGES {
                break;
            }
            let (other, direction) = if id_set.contains(trig) {
                (mem, "outgoing")
            } else if id_set.contains(mem) {
                (trig, "incoming")
            } else {
                continue;
            };
            if scope.is_some_and(|sc| !storage.node_is_in_scope(other, sc).unwrap_or(false)) {
                continue;
            }
            if !seen_edges.insert((trig.to_string(), mem.to_string())) {
                continue;
            }
            let node =
                neighbor_node_payload(storage.as_ref(), other, full_neighbors, &mut seen_nodes);
            out.push(json!({
                "from": trig,
                "to": mem,
                "link_type": "backfill",
                "strength": 1.0,
                "direction": direction,
                "receipt_id": row.get("receipt_id").cloned().unwrap_or(Value::Null),
                "shared_entity": row.get("shared_entity").cloned().unwrap_or(Value::Null),
                "node": node,
            }));
        }
    }
    out
}
