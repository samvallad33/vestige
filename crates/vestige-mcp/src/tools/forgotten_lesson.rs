//! `forgotten_lesson` MCP tool — decayed corrective-memory detection.

use std::collections::{HashSet, VecDeque};
use std::sync::Arc;

use chrono::{DateTime, Utc};
use serde::Deserialize;
use serde_json::{Value, json};

use vestige_core::advanced::retroactive_backfill::extract_entities;
use vestige_core::fsrs::retrievability;
use vestige_core::{ConnectionRecord, KnowledgeNode, Storage};

pub const FORGOTTEN_THRESHOLD: f64 = 0.5;
const CAUSAL_EDGE_TYPES: &[&str] = &["closed_by", "corrects", "derived_from", "evidence_of"];
const CAUSAL_WALK_MAX_DEPTH: u32 = 8;
const MAX_LESSONS: usize = 20;

pub fn lesson_tagged(tags: &[String]) -> bool {
    tags.iter().any(|t| {
        let t = t.trim();
        t.eq_ignore_ascii_case("lesson")
            || t.get(..7)
                .is_some_and(|p| p.eq_ignore_ascii_case("lesson:"))
    })
}

#[derive(Debug, Clone, PartialEq)]
pub struct ForgottenLesson {
    pub lesson_id: String,
    pub recorded_at: DateTime<Utc>,
    pub retention: f64,
    pub shared_anchor: String,
    pub shared_anchors: Vec<String>,
}

pub fn detect_lesson<S: std::hash::BuildHasher>(
    node: &KnowledgeNode,
    failure_anchors: &HashSet<String, S>,
    failure_at: DateTime<Utc>,
) -> Option<ForgottenLesson> {
    if !lesson_tagged(&node.tags) {
        return None;
    }
    let node_anchors: HashSet<String> = extract_entities(&node.content, &node.tags)
        .into_iter()
        .collect();
    let mut shared: Vec<String> = failure_anchors
        .iter()
        .filter(|a| node_anchors.contains(a.as_str()))
        .cloned()
        .collect();
    if shared.is_empty() {
        return None;
    }
    shared.sort();
    let elapsed_secs = (failure_at - node.last_accessed).num_seconds();
    let elapsed_days = f64::from(i32::try_from(elapsed_secs).unwrap_or(if elapsed_secs < 0 {
        i32::MIN
    } else {
        i32::MAX
    })) / 86_400.0;
    let retention = retrievability(node.stability, elapsed_days);
    if retention >= FORGOTTEN_THRESHOLD {
        return None;
    }
    Some(ForgottenLesson {
        lesson_id: node.id.clone(),
        recorded_at: node.created_at,
        retention,
        shared_anchor: shared.first().cloned().unwrap_or_default(),
        shared_anchors: shared,
    })
}

#[derive(Clone)]
struct CausalStep {
    source_id: String,
    target_id: String,
    link_type: String,
}

struct WalkHit {
    node: KnowledgeNode,
    retention: f64,
    path: Vec<CausalStep>,
}

struct WalkFrame {
    id: String,
    depth: u32,
    path: Vec<CausalStep>,
}

fn is_earlier(node: &KnowledgeNode, failure: &KnowledgeNode) -> bool {
    match node.created_at.cmp(&failure.created_at) {
        std::cmp::Ordering::Less => true,
        std::cmp::Ordering::Equal => node.id < failure.id,
        std::cmp::Ordering::Greater => false,
    }
}

fn walk_recorded_causes(
    storage: &Storage,
    failure: &KnowledgeNode,
    scope: &str,
    scan_limit: usize,
) -> Result<(Vec<WalkHit>, usize), String> {
    let mut queue = VecDeque::from([WalkFrame {
        id: failure.id.clone(),
        depth: 0,
        path: Vec::new(),
    }]);
    let mut seen = HashSet::from([failure.id.clone()]);
    let mut scanned = 1usize;
    let mut hits = Vec::new();

    while let Some(frame) = queue.pop_front() {
        if scanned >= scan_limit || frame.depth >= CAUSAL_WALK_MAX_DEPTH {
            continue;
        }
        let mut edges: Vec<(String, ConnectionRecord)> = storage
            .get_connections_for_memory(&frame.id)
            .map_err(|e| e.to_string())?
            .into_iter()
            .filter_map(|edge| {
                if edge.source_id == edge.target_id
                    || !CAUSAL_EDGE_TYPES.contains(&edge.link_type.as_str())
                {
                    return None;
                }
                let next = vestige_core::causal::upstream_end(
                    &edge.link_type,
                    &edge.source_id,
                    &edge.target_id,
                    &frame.id,
                )?
                .to_string();
                Some((next, edge))
            })
            .collect();
        edges.sort_by(|a, b| a.1.link_type.cmp(&b.1.link_type).then(a.0.cmp(&b.0)));

        for (next, edge) in edges {
            if !seen.insert(next.clone()) {
                continue;
            }
            let Some(node) = storage.get_node(&next).map_err(|e| e.to_string())? else {
                continue;
            };
            if !storage
                .node_is_in_scope(&node.id, scope)
                .map_err(|e| e.to_string())?
            {
                continue;
            }
            if scanned >= scan_limit {
                break;
            }
            scanned += 1;
            let mut path = Vec::with_capacity(frame.path.len() + 1);
            path.push(CausalStep {
                source_id: edge.source_id,
                target_id: edge.target_id,
                link_type: edge.link_type,
            });
            path.extend(frame.path.iter().cloned());
            let id = node.id.clone();
            if is_earlier(&node, failure) {
                // Bitemporal pre-failure FSRS retrievability at `failure.created_at`
                // via `vestige_core::causal::retrievability_at_ms_q16`, so post-failure
                // reviews never mask lessons that were forgotten when the failure happened.
                let ret_q16 = vestige_core::causal::retrievability_at_ms_q16(
                    node.stability,
                    node.last_accessed.timestamp_millis(),
                    failure.created_at.timestamp_millis(),
                );
                let retention = f64::from(ret_q16) / 65_536.0;
                hits.push(WalkHit {
                    retention,
                    node,
                    path: path.clone(),
                });
            }
            queue.push_back(WalkFrame {
                id,
                depth: frame.depth + 1,
                path,
            });
        }
    }

    hits.sort_by(|a, b| {
        a.retention
            .total_cmp(&b.retention)
            .then_with(|| a.node.id.cmp(&b.node.id))
    });
    hits.truncate(MAX_LESSONS);
    Ok((hits, scanned))
}

pub fn schema() -> Value {
    json!({
        "type": "object",
        "description": "Recorded causal edges from a failure, lowest FSRS R first. Legacy engine only: exact-anchor fix/lesson memories with R below 0.5.",
        "properties": {
            "failure_id": {"type": "string", "description": "Failure memory to inspect."},
            "scope": {"type": "string", "default": "user", "description": "Exact project namespace of the failure. Defaults to user."},
            "scan_limit": {"type": "integer", "minimum": 10, "maximum": 5000, "default": 1000, "description": "Max memories scanned in the walk."}
        },
        "required": ["failure_id"]
    })
}

#[derive(Deserialize, Default)]
struct Args {
    failure_id: Option<String>,
    scope: Option<String>,
    scan_limit: Option<i32>,
}

fn load_failure(
    storage: &Storage,
    args: Option<Value>,
) -> Result<(KnowledgeNode, String, usize), String> {
    let args: Args = match args {
        Some(v) => serde_json::from_value(v).map_err(|e| e.to_string())?,
        None => Args::default(),
    };
    let scan_limit =
        usize::try_from(args.scan_limit.unwrap_or(1000).clamp(10, 5000)).unwrap_or(1000);
    let scope = args.scope.as_deref().unwrap_or("user").trim().to_string();
    if scope.is_empty() {
        return Err("scope must not be empty".into());
    }
    let failure_id = args
        .failure_id
        .as_deref()
        .map(str::trim)
        .filter(|id| !id.is_empty())
        .ok_or_else(|| "failure_id is required".to_string())?;

    if !storage
        .node_is_in_scope(failure_id, &scope)
        .map_err(|e| e.to_string())?
    {
        return Err("failure memory not found in requested scope".into());
    }
    let failure = storage
        .get_node(failure_id)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| "failure memory not found in requested scope".to_string())?;
    Ok((failure, scope, scan_limit))
}

#[allow(
    clippy::unused_async,
    reason = "MCP tool entrypoint keeps async signature for uniform dispatch"
)]
pub async fn execute(storage: &Arc<Storage>, args: Option<Value>) -> Result<Value, String> {
    let (failure, scope, scan_limit) = load_failure(storage.as_ref(), args)?;

    if crate::strata_memory::is_strata_backend(storage.as_ref()) {
        let (hits, scanned) = walk_recorded_causes(storage.as_ref(), &failure, &scope, scan_limit)?;
        let lessons: Vec<Value> = hits
            .iter()
            .map(|hit| {
                json!({
                    "lesson_id": hit.node.id,
                    "recorded_at": hit.node.created_at.to_rfc3339(),
                    "retention_pct": (hit.retention * 1000.0).round() / 10.0,
                    "edge_path": hit.path.iter().map(|step| json!({
                        "source_id": step.source_id,
                        "target_id": step.target_id,
                        "link_type": step.link_type,
                    })).collect::<Vec<_>>(),
                    "content_preview": hit.node.content.chars().take(140).collect::<String>(),
                })
            })
            .collect();
        return Ok(json!({
            "tool": "forgotten_lesson",
            "failure_id": failure.id,
            "scope": scope,
            "threshold": FORGOTTEN_THRESHOLD,
            "scanned": scanned,
            "count": lessons.len(),
            "forgotten_lessons": lessons,
            "note": "Backward walk over recorded causal edges only: from a memory to what it is derived_from, and along corrects in either direction (a lesson, or a git revert to the commit it names), and to the records that are evidence_of it or that it closed. A newer record is not a lesson, and the walk continues through it to an older commit. Ranked by existing FSRS retrievability, lowest first. No entity overlap, keyword or FTS search, embeddings, or inferred edges.",
        }));
    }

    let failure_anchors: HashSet<String> = extract_entities(&failure.content, &failure.tags)
        .into_iter()
        .collect();

    let mut detected: Vec<ForgottenLesson> = Vec::new();
    let mut scanned = 0usize;
    let mut offset = 0i32;
    loop {
        let page = storage
            .get_all_nodes_in_scope(&scope, 500, offset)
            .map_err(|e| e.to_string())?;
        let page_len = page.len();
        for node in &page {
            scanned += 1;
            if node.id != failure.id
                && node.created_at < failure.created_at
                && let Some(lesson) = detect_lesson(node, &failure_anchors, failure.created_at)
            {
                detected.push(lesson);
            }
        }
        if page_len < 500 || scanned >= scan_limit {
            break;
        }
        offset += 500;
    }

    detected.sort_by(|a, b| a.retention.total_cmp(&b.retention));
    detected.truncate(MAX_LESSONS);

    let lessons: Vec<Value> = detected
        .iter()
        .map(|l| {
            let preview = storage
                .get_node(&l.lesson_id)
                .ok()
                .flatten()
                .map_or_default(|n| n.content.chars().take(140).collect::<String>());
            json!({
                "lesson_id": l.lesson_id,
                "recorded_at": l.recorded_at.to_rfc3339(),
                "retention_pct": (l.retention * 1000.0).round() / 10.0,
                "shared_anchor": l.shared_anchor,
                "shared_anchors": l.shared_anchors,
                "content_preview": preview,
            })
        })
        .collect();

    Ok(json!({
        "tool": "forgotten_lesson",
        "failure_id": failure.id,
        "scope": scope,
        "threshold": FORGOTTEN_THRESHOLD,
        "scanned": scanned,
        "count": lessons.len(),
        "forgotten_lessons": lessons,
        "note": "Each entry shares >=1 exact anchor with the failure and had FSRS retrievability < 0.5 at failure time (stored stability, elapsed since last_accessed). A decayed corrective memory, not a proven cause.",
    }))
}
