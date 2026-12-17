//! Unified `recall` Tool — handle-based exact/prefix resolution and legacy lookup/reason/contradictions dispatch.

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
            json!("Pass handle: a full memory id or an exact tag. Every other field belongs to the legacy engine's lookup, reason and contradictions modes; Strata returns similarity_disabled for them. reason takes query, depth, limit, scope/includeCrossScope, the retention/score/type/tag/validAt/source filters and token_budget, and rejects lookup-only controls. contradictions takes topic, since, min_trust, limit and scope/includeCrossScope, and rejects token_budget and the lookup/reason filters instead of silently ignoring them."),
        );
        obj.remove("required");
        if let Some(props) = obj.get_mut("properties").and_then(Value::as_object_mut) {
            props.insert(
                "id".into(),
                json!({"type": "string", "description": "Exact memory id; alias for handle."}),
            );
            props.insert("file".into(), json!({"type": "string", "description": "File path alias; resolves file:<path> handle."}));
            props.insert(
                "handle".into(),
                json!({
                    "type": "string",
                    "description": "[handle mode] Exact memory id or case-sensitive tag, including explicit person:Maya entities; a unique id prefix of 8+ characters also resolves. No fuzzy or lexical matching. Multi-memory results rank by updated salience, then recency, before limit, with recorded-edge neighbors."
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
                        "Unsupported recall lookup-mode field(s): {}.",
                        wrong.join(", ")
                    ));
                }
            }
            super::search_unified::execute(storage, cognitive, output_config, args).await
        }
        "reason" => super::cross_reference::execute(storage, cognitive, args).await,
        "contradictions" => super::contradictions::execute(storage, args).await,
        other => Err(format!(
            "Unknown recall mode '{other}'. Use lookup|reason|contradictions."
        )),
    }
}

pub fn rank_nodes_lexical(storage: &Storage, query: &str, top_k: usize) -> Vec<(String, f32)> {
    rank_nodes_lexical_scoped(storage, None, false, None, query, top_k)
}

pub fn rank_nodes_lexical_scoped(
    storage: &Storage,
    scope: Option<&str>,
    include_superseded: bool,
    valid_at: Option<DateTime<Utc>>,
    query: &str,
    top_k: usize,
) -> Vec<(String, f32)> {
    let mut nodes = match scope {
        Some(sc) => storage
            .get_all_nodes_in_scope(sc, i32::MAX, 0)
            .unwrap_or_default(),
        None => storage.get_all_nodes(i32::MAX, 0).unwrap_or_default(),
    };
    if nodes.is_empty() || query.trim().is_empty() {
        return Vec::new();
    }
    if !include_superseded && let Ok(retired) = storage.superseded_node_ids() {
        nodes.retain(|n| !retired.contains(&n.id));
    }
    if let Some(check_ts) = valid_at {
        nodes.retain(|n| {
            n.valid_from.is_none_or(|t| t <= check_ts) && n.valid_until.is_none_or(|t| t > check_ts)
        });
        return if nodes.is_empty() {
            Vec::new()
        } else {
            rank_loaded_nodes_total_recall(storage, &nodes, query, top_k)
        };
    }
    let (active_nodes, inactive_nodes): (Vec<KnowledgeNode>, Vec<KnowledgeNode>) = nodes
        .into_iter()
        .partition(KnowledgeNode::is_currently_valid);
    let mut out = if active_nodes.is_empty() {
        Vec::new()
    } else {
        rank_loaded_nodes_total_recall(storage, &active_nodes, query, top_k)
    };
    if out.len() < top_k && !inactive_nodes.is_empty() {
        let rem = top_k - out.len();
        let min_active = out.iter().map(|&(_, sc)| sc).fold(f32::INFINITY, f32::min);
        let cap = if min_active.is_finite() {
            (min_active * 0.5).max(1e-6)
        } else {
            0.01
        };
        let expired_hits = rank_loaded_nodes_total_recall(storage, &inactive_nodes, query, rem);
        let max_exp = expired_hits
            .iter()
            .map(|&(_, sc)| sc)
            .fold(0.0f32, f32::max)
            .max(1.0);
        for (id, sc) in expired_hits {
            if out.len() >= top_k {
                break;
            }
            out.push((id, ((sc / max_exp) * cap * 0.5).max(1e-7)));
        }
    }
    out
}

pub(crate) fn rank_loaded_nodes_total_recall(
    storage: &Storage,
    raw_nodes: &[KnowledgeNode],
    query: &str,
    top_k: usize,
) -> Vec<(String, f32)> {
    let receipts = storage.salience_receipts().unwrap_or_default();
    rank_loaded_nodes_preloaded(raw_nodes, None, &receipts, Some(storage), query, top_k)
}

fn active_receipt_pairs(receipts: &[Value]) -> Vec<(&Value, &str, &str)> {
    let undone: HashSet<&str> = receipts
        .iter()
        .filter_map(|row| {
            row.get("undo_of")
                .and_then(Value::as_str)
                .filter(|id| !id.is_empty())
        })
        .collect();
    receipts
        .iter()
        .filter_map(|row| {
            if row.get("undo_of").is_some_and(|v| !v.is_null()) {
                return None;
            }
            if row
                .get("receipt_id")
                .and_then(Value::as_str)
                .is_some_and(|id| undone.contains(id))
            {
                return None;
            }
            let mem = row.get("memory_id").and_then(Value::as_str).unwrap_or("");
            let trig = row.get("trigger_id").and_then(Value::as_str).unwrap_or("");
            (!mem.is_empty() && !trig.is_empty() && mem != trig).then_some((row, trig, mem))
        })
        .collect()
}

pub(crate) fn rank_loaded_nodes_preloaded(
    raw_nodes: &[KnowledgeNode],
    preloaded_links: Option<&HashMap<String, Vec<TurnLink>>>,
    receipts: &[Value],
    storage_fallback: Option<&Storage>,
    query: &str,
    top_k: usize,
) -> Vec<(String, f32)> {
    if raw_nodes.is_empty() || query.trim().is_empty() {
        return Vec::new();
    }
    let mut nodes: Vec<&KnowledgeNode> = raw_nodes.iter().collect();
    nodes.sort_by(|a, b| a.created_at.cmp(&b.created_at).then(a.id.cmp(&b.id)));
    let forgetting = ActiveForgettingSystem::default();
    let penalty_by_id: HashMap<&str, f32> = nodes
        .iter()
        .filter(|n| n.suppression_count > 0)
        .map(|n| {
            #[allow(
                clippy::cast_possible_truncation,
                reason = "retrieval penalty is bounded in [0, 1]"
            )]
            let p = forgetting.retrieval_penalty(n.suppression_count) as f32;
            (n.id.as_str(), p)
        })
        .collect();

    let mut links_of: HashMap<String, Vec<TurnLink>> = HashMap::new();
    let mut tag_members: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for node in &nodes {
        if let Some(pre) = preloaded_links {
            if let Some(conns) = pre.get(&node.id)
                && !conns.is_empty()
            {
                links_of.insert(node.id.clone(), conns.clone());
            }
        } else if let Some(storage) = storage_fallback
            && let Ok(conns) = storage.get_connections_for_memory(&node.id)
        {
            for edge in conns {
                let other = if edge.source_id == node.id {
                    edge.target_id
                } else if edge.target_id == node.id {
                    edge.source_id
                } else {
                    continue;
                };
                if !other.is_empty() && other != node.id {
                    links_of.entry(node.id.clone()).or_default().push(TurnLink {
                        kind: edge.link_type,
                        to: other,
                        degree: 2,
                    });
                }
            }
        }
        for tag in &node.tags {
            if tag.contains(':') {
                tag_members
                    .entry(tag.as_str())
                    .or_default()
                    .push(node.id.as_str());
            }
        }
    }
    for (_, trigger, memory) in active_receipt_pairs(receipts) {
        links_of
            .entry(trigger.to_string())
            .or_default()
            .push(TurnLink {
                kind: "backfill".into(),
                to: memory.to_string(),
                degree: 2,
            });
    }
    for ids in tag_members.values_mut() {
        ids.sort_unstable();
        ids.dedup();
        if let [canonical, rest @ ..] = ids.as_slice()
            && !rest.is_empty()
        {
            let degree = u32::try_from(ids.len()).unwrap_or(u32::MAX);
            for &id in rest {
                links_of.entry(id.to_string()).or_default().push(TurnLink {
                    kind: "tag".into(),
                    to: (*canonical).to_string(),
                    degree,
                });
            }
        }
    }

    let mut by_day: BTreeMap<String, (i64, String, Vec<Turn>)> = BTreeMap::new();
    for node in nodes {
        let day = node.created_at.format("%Y-%m-%d").to_string();
        let role = if node.tags.iter().any(|t| t == "assistant" || t == "system") {
            "assistant".to_string()
        } else if let Some(person) = node.tags.iter().find_map(|t| {
            t.strip_prefix("person:")
                .or_else(|| t.strip_prefix("speaker:"))
                .filter(|s| !s.trim().is_empty())
        }) {
            person.trim().to_string()
        } else {
            "user".to_string()
        };
        let entry = by_day.entry(day).or_insert_with(|| {
            (
                node.created_at.timestamp(),
                node.created_at.to_rfc3339(),
                Vec::new(),
            )
        });
        entry.2.push(Turn {
            id: node.id.clone(),
            role,
            content: format!("{} {}", node.content, node.tags.join(" ")),
            links: links_of.remove(&node.id).unwrap_or_default(),
            #[allow(
                clippy::cast_possible_truncation,
                reason = "FSRS stability fits in f32"
            )]
            stability: node.stability as f32,
        });
    }
    let sessions = by_day
        .into_iter()
        .map(|(id, (timestamp, date, turns))| Session {
            id,
            date,
            timestamp,
            turns,
        })
        .collect();

    let resp = rank(&RankRequest {
        sessions,
        queries: vec![Query {
            text: query.to_string(),
            date: Utc::now().to_rfc3339(),
        }],
        top_k: top_k.max(1),
        params: Params::default(),
    });
    let Some(q_res) = resp.results.into_iter().next() else {
        return Vec::new();
    };
    let top_raw = q_res
        .turns
        .iter()
        .map(|h| h.score)
        .fold(0.0_f32, f32::max)
        .max(1e-4);
    let mut scored: Vec<(String, f32)> = q_res
        .turns
        .into_iter()
        .enumerate()
        .filter_map(|(rk, hit)| {
            if hit.score <= 0.0 {
                return None;
            }
            #[allow(clippy::cast_precision_loss, reason = "rank index fits in f32")]
            let rank_preserving = top_raw / (1.0 + 0.05 * (rk as f32));
            let mult = 1.0 - penalty_by_id.get(hit.id.as_str()).copied().unwrap_or(0.0);
            let adj = rank_preserving * mult;
            (adj > 0.0).then_some((hit.id, adj))
        })
        .collect();
    if !penalty_by_id.is_empty() {
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    }
    scored.truncate(top_k);
    scored
}

fn filter_resolution_scope(
    storage: &Storage,
    mut res: HandleResolution,
    scope: Option<&str>,
) -> HandleResolution {
    let Some(sc) = scope else {
        return res;
    };
    res.ids
        .retain(|id| storage.node_is_in_scope(id, sc).unwrap_or(false));
    res.candidates
        .retain(|(id, _)| storage.node_is_in_scope(id, sc).unwrap_or(false));
    if res.ids.is_empty() && res.candidates.len() == 1 {
        let (id, kind) = res.candidates.remove(0);
        res.kind = kind;
        res.ids.push(id);
    }
    res
}

fn normalize_file_handle(raw: &str) -> String {
    let stripped = raw.strip_prefix("file:").unwrap_or(raw);
    stripped
        .replace('\\', "/")
        .trim_start_matches("./")
        .split('#')
        .next()
        .unwrap_or(stripped)
        .to_string()
}

#[derive(Clone, Copy)]
struct ResolutionOptions<'a> {
    limit: Option<usize>,
    detail_level: Option<&'a str>,
    offset: usize,
    scope: Option<&'a str>,
    valid_at: Option<DateTime<Utc>>,
}

#[allow(
    clippy::ref_option,
    reason = "callers hold Option<Value> from execute()"
)]
fn handle_flow(storage: &Arc<Storage>, args: &Option<Value>) -> Option<Result<Value, String>> {
    let object = args.as_ref()?.as_object()?;
    let limit = object
        .get("limit")
        .and_then(Value::as_u64)
        .map(|n| usize::try_from(n).unwrap_or(usize::MAX).max(1));
    let detail_level = object
        .get("detail_level")
        .or_else(|| object.get("detailLevel"))
        .and_then(Value::as_str);
    let offset = object
        .get("offset")
        .and_then(Value::as_u64)
        .map_or(0, |n| usize::try_from(n).unwrap_or(usize::MAX));
    let include_cross_scope = object
        .get("includeCrossScope")
        .or_else(|| object.get("include_cross_scope"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let explicit_scope: Option<&str> = if include_cross_scope {
        None
    } else if let Some(raw_sc_val) = object.get("scope") {
        let Some(raw_sc) = raw_sc_val.as_str() else {
            return Some(Err("Invalid scope: expected a string".to_string()));
        };
        let trimmed = raw_sc.trim();
        if trimmed.is_empty() || trimmed.len() > 200 || trimmed.chars().any(char::is_control) {
            return Some(Err(
                "Invalid scope: expected a non-empty identifier of at most 200 visible characters"
                    .to_string(),
            ));
        }
        Some(trimmed)
    } else {
        None
    };
    let raw_valid_at = object
        .get("validAt")
        .or_else(|| object.get("valid_at"))
        .and_then(Value::as_str);
    let valid_at = match super::search_unified::parse_valid_at(raw_valid_at) {
        Ok(ts) => ts,
        Err(e) => return Some(Err(e)),
    };
    let opts = ResolutionOptions {
        limit,
        detail_level,
        offset,
        scope: explicit_scope,
        valid_at,
    };
    let resolve_scoped = |q: &str| {
        filter_resolution_scope(storage.as_ref(), storage.resolve_handle(q), explicit_scope)
    };

    if let Some(handle_val) = object.get("handle") {
        let handle = handle_val.as_str().map_or("", str::trim);
        if handle.is_empty() {
            let free_text = object
                .get("query")
                .and_then(Value::as_str)
                .unwrap_or_default();
            return Some(Ok(handle_required_payload(
                storage,
                free_text,
                explicit_scope,
            )));
        }
        let mut resolved_handle = handle.to_string();
        let mut resolution = resolve_scoped(&resolved_handle);
        if resolution.ids.is_empty()
            && resolution.candidates.is_empty()
            && !handle.contains(':')
            && !handle.chars().any(char::is_whitespace)
            && (handle.contains('/') || handle.contains('\\') || handle.contains('.'))
        {
            let file_tag = format!("file:{}", normalize_file_handle(handle));
            let fallback = resolve_scoped(&file_tag);
            if !fallback.ids.is_empty() || !fallback.candidates.is_empty() {
                resolved_handle = file_tag;
                resolution = fallback;
            }
        }
        return Some(Ok(handle_resolution_payload(
            storage,
            &resolved_handle,
            resolution,
            opts,
        )));
    }

    if let Some(id) = object.get("id").and_then(Value::as_str).map(str::trim)
        && !id.is_empty()
    {
        return Some(Ok(handle_resolution_payload(
            storage,
            id,
            resolve_scoped(id),
            opts,
        )));
    }
    if let Some(raw_file) = object.get("file").and_then(Value::as_str).map(str::trim)
        && !raw_file.is_empty()
    {
        let norm = normalize_file_handle(raw_file);
        let file_handle = format!("file:{norm}");
        let mut resolved_handle = file_handle;
        let mut resolution = resolve_scoped(&resolved_handle);
        if resolution.ids.is_empty() && resolution.candidates.is_empty() {
            let raw_res = resolve_scoped(&norm);
            if !raw_res.ids.is_empty() || !raw_res.candidates.is_empty() {
                resolved_handle = norm;
                resolution = raw_res;
            }
        }
        return Some(Ok(handle_resolution_payload(
            storage,
            &resolved_handle,
            resolution,
            opts,
        )));
    }
    let query = object
        .get("query")
        .and_then(Value::as_str)
        .map_or("", str::trim);
    if query.is_empty() || !crate::strata_memory::is_strata_backend(storage.as_ref()) {
        return None;
    }
    let resolution = resolve_scoped(query);
    if resolution.ids.is_empty() && resolution.candidates.is_empty() {
        Some(Ok(handle_required_payload(storage, query, explicit_scope)))
    } else {
        Some(Ok(handle_resolution_payload(
            storage, query, resolution, opts,
        )))
    }
}

fn handle_resolution_payload(
    storage: &Arc<Storage>,
    handle: &str,
    resolution: HandleResolution,
    opts: ResolutionOptions<'_>,
) -> Value {
    let single = resolution.ids.len() == 1;
    let detail_level = opts
        .detail_level
        .unwrap_or(if single { "full" } else { "summary" });
    let limit = opts
        .limit
        .or_else(|| (!single).then_some(DEFAULT_TAG_LIMIT));
    if !resolution.ids.is_empty() {
        let mut indexed_nodes: Vec<(String, KnowledgeNode)> = resolution
            .ids
            .iter()
            .filter_map(|id| {
                storage
                    .get_node(id)
                    .ok()
                    .flatten()
                    .filter(|n| {
                        opts.valid_at.is_none_or(|ts| {
                            n.valid_from.is_none_or(|t| t <= ts)
                                && n.valid_until.is_none_or(|t| t > ts)
                        })
                    })
                    .map(|node| (id.clone(), node))
            })
            .collect();
        let total_nodes = indexed_nodes.len();
        if indexed_nodes.len() > 1 {
            let salience = super::memory_packet::scores(storage.as_ref());
            indexed_nodes.sort_by(|(_, a), (_, b)| {
                b.is_currently_valid()
                    .cmp(&a.is_currently_valid())
                    .then_with(|| super::memory_packet::compare(a, b, &salience))
            });
        }
        if opts.offset > 0 {
            indexed_nodes.drain(..opts.offset.min(indexed_nodes.len()));
        }
        if let Some(l) = limit {
            indexed_nodes.truncate(l);
        }
        let active_ids: Vec<String> = indexed_nodes.iter().map(|(id, _)| id.clone()).collect();
        let raw_nodes: Vec<KnowledgeNode> = indexed_nodes.into_iter().map(|(_, n)| n).collect();
        let tier = super::wire_codec::DetailTier::parse(opts.detail_level);
        let compact = super::wire_codec::build_compact_recall_packet(
            &raw_nodes,
            tier,
            None,
            &std::collections::BTreeSet::new(),
        );
        let nodes: Vec<Value> = raw_nodes
            .into_iter()
            .map(|n| node_payload_with_detail(&n, detail_level))
            .collect();
        let neighbors = one_hop_neighbors(storage, &active_ids, detail_level, opts.scope);
        let mut out = json!({
            "handle": handle,
            "kind": resolution.kind.as_str(),
            "exact": resolution.exact,
            "etag": compact.etag,
            "toon": compact.toon,
            "nodes": nodes,
            "neighbors": neighbors,
        });
        if let Some(obj) = out.as_object_mut() {
            if nodes.len() < total_nodes {
                obj.insert("totalNodes".to_string(), json!(total_nodes));
                let shown_through = opts.offset + nodes.len();
                if shown_through < total_nodes {
                    obj.insert(
                        "next".to_string(),
                        json!({
                            "handle": handle,
                            "offset": shown_through,
                            "limit": limit,
                            "detail_level": detail_level,
                        }),
                    );
                }
            }
            if !single && detail_level == "summary" {
                obj.insert("detailLevel".to_string(), json!("summary"));
            }
        }
        return out;
    }
    if !resolution.candidates.is_empty() {
        let cands: Vec<Value> = resolution
            .candidates
            .iter()
            .map(|(id, kind)| json!({"id": id, "kind": kind.as_str()}))
            .collect();
        return json!({
            "error": "ambiguous",
            "detail": format!(
                "handle prefix matched {} record(s); pass a longer prefix or the full id",
                resolution.candidates.len()
            ),
            "handle": handle,
            "kind": resolution.kind.as_str(),
            "candidates": cands,
            "discovered_handles": cands,
        });
    }
    let detail = resolution
        .handle_required
        .unwrap_or_else(|| HANDLE_REQUIRED_DETAIL.to_string());
    json!({
        "error": "handle_required",
        "detail": detail,
        "candidates": [],
        "discovered_handles": [],
    })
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
