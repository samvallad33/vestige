//! Unified `dedup` Tool — exact-equality duplicate cluster detection and tag/merge action dispatch.

use std::collections::HashMap;
use std::sync::Arc;
use tokio::sync::Mutex;

use serde::Deserialize;
use serde_json::{Value, json};
use vestige_core::{DEFAULT_MEMORY_SCOPE, KnowledgeNode, Storage};

use crate::cognitive::CognitiveEngine;

pub fn schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "limit": {
                "type": "integer",
                "description": "Maximum number of duplicate clusters to return (default: 20)",
                "default": 20,
                "minimum": 1,
                "maximum": 100
            },
            "tags": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional: only check memories with these tags (ANY match)"
            }
        }
    })
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct DedupArgs {
    limit: Option<usize>,
    tags: Option<Vec<String>>,
}

fn uf_find(parent: &mut [usize], x: usize) -> usize {
    let mut root = x;
    while let Some(&p) = parent.get(root) {
        if p == root {
            break;
        }
        root = p;
    }
    let mut cur = x;
    while let Some(&next) = parent.get(cur) {
        if next == root {
            break;
        }
        if let Some(slot) = parent.get_mut(cur) {
            *slot = root;
        }
        cur = next;
    }
    root
}

fn node_dedup_keys(node: &KnowledgeNode) -> (String, Option<String>) {
    let env = node.source_envelope.as_ref();
    let content_key = env
        .and_then(|e| e.content_hash.clone())
        .unwrap_or_else(|| node.content.clone());
    let source_key = env.and_then(|e| {
        Some(format!(
            "{}:{}:{}",
            e.source_system.as_deref()?,
            e.source_project.as_deref().unwrap_or(""),
            e.source_id.as_deref()?
        ))
    });
    (content_key, source_key)
}

#[allow(
    clippy::unused_async,
    reason = "MCP tool entrypoint keeps async signature for uniform dispatch"
)]
pub async fn execute(storage: &Arc<Storage>, args: Option<Value>) -> Result<Value, String> {
    let args: DedupArgs = match args {
        Some(v) => serde_json::from_value(v).map_err(|e| format!("Invalid arguments: {e}"))?,
        None => DedupArgs::default(),
    };
    let limit = args.limit.unwrap_or(20);
    let tag_filter = args.tags.unwrap_or_default();

    let mut all_nodes = Vec::new();
    let mut offset = 0i32;
    loop {
        let batch = storage
            .get_all_nodes(500, offset)
            .map_err(|e| format!("Failed to load nodes: {e}"))?;
        let batch_len = batch.len();
        all_nodes.extend(batch);
        if batch_len < 500 {
            break;
        }
        offset += 500;
    }

    let filtered: Vec<&KnowledgeNode> = all_nodes
        .iter()
        .filter(|n| tag_filter.is_empty() || tag_filter.iter().any(|t| n.tags.contains(t)))
        .collect();
    let n = filtered.len();

    let mut parent: Vec<usize> = (0..n).collect();
    let mut by_content: HashMap<String, Vec<usize>> = HashMap::new();
    let mut by_source: HashMap<String, Vec<usize>> = HashMap::new();
    for (i, node) in filtered.iter().enumerate() {
        let (content_key, source_key) = node_dedup_keys(node);
        by_content.entry(content_key).or_default().push(i);
        if let Some(sk) = source_key {
            by_source.entry(sk).or_default().push(i);
        }
    }
    for group in by_content.values().chain(by_source.values()) {
        for pair in group.windows(2) {
            if let [a, b] = *pair {
                let ra = uf_find(&mut parent, a);
                let rb = uf_find(&mut parent, b);
                if ra != rb
                    && let Some(slot) = parent.get_mut(ra)
                {
                    *slot = rb;
                }
            }
        }
    }

    let mut cluster_map: HashMap<usize, Vec<usize>> = HashMap::new();
    for i in 0..n {
        let root = uf_find(&mut parent, i);
        cluster_map.entry(root).or_default().push(i);
    }

    let mut clusters: Vec<Vec<usize>> = cluster_map.into_values().filter(|c| c.len() > 1).collect();
    clusters.sort_by_key(|b| std::cmp::Reverse(b.len()));
    clusters.truncate(limit);

    let cluster_results: Vec<Value> = clusters
        .iter()
        .enumerate()
        .filter_map(|(ci, members)| {
            let &anchor = members.first()?;
            let anchor_node = filtered.get(anchor)?;
            let (anchor_content_key, anchor_source_key) = node_dedup_keys(anchor_node);
            let member_results: Vec<Value> = members
                .iter()
                .filter_map(|&idx| {
                    let node = filtered.get(idx)?;
                    let c = node.content.replace('\n', " ");
                    let content_preview = if c.len() > 120 {
                        let prefix = c.get(..c.floor_char_boundary(120)).unwrap_or(&c);
                        format!("{prefix}...")
                    } else {
                        c
                    };
                    let (member_content_key, member_source_key) = node_dedup_keys(node);
                    let relation = if idx == anchor {
                        "anchor"
                    } else if member_content_key == anchor_content_key {
                        "content"
                    } else if member_source_key.as_deref() == anchor_source_key.as_deref() {
                        "source_key"
                    } else {
                        "transitive"
                    };

                    Some(json!({
                        "id": node.id,
                        "contentPreview": content_preview,
                        "retention": node.retention_strength,
                        "createdAt": node.created_at.to_rfc3339(),
                        "tags": &node.tags,
                        "matchRelation": relation
                    }))
                })
                .collect();

            Some(json!({
                "clusterId": ci,
                "size": members.len(),
                "members": member_results,
                "suggestedAction": if members.len() > 3 { "review" } else { "merge" }
            }))
        })
        .collect();

    Ok(json!({
        "clusters": cluster_results,
        "totalClusters": cluster_results.len(),
        "totalMemories": all_nodes.len(),
        "totalScanned": n,
        "note": "Exact-equality grouping only: identical content hash (or byte-identical content) and identical declared source keys. Similarity-based clustering was removed."
    }))
}

pub fn unified_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["scan", "plan_merge", "plan_supersede", "apply", "undo", "verdict", "tag_rename", "tag_merge", "protect", "policy"],
                "default": "scan",
                "description": "'scan' (default, read-only): exact-equality duplicate clusters; the legacy engine adds merge candidates and pending reconsolidation plans. 'undo': reverse an operation_id, or list the reflog. 'tag_rename' / 'tag_merge': preview-token gated. 'policy': thresholds. Legacy engine only: 'plan_merge' / 'plan_supersede' (preview a reversible plan), 'apply' (run a plan_id), 'verdict' (approve|reject|quarantine a reconsolidation plan), 'protect' (pin a memory)."
            },
            "limit": {"type": "integer", "description": "[scan] Max clusters and candidates (default 20).", "minimum": 1, "maximum": 100},
            "tags": {"type": "array", "items": {"type": "string"}, "description": "[scan] Only memories with any of these tags."},
            "member_ids": {"type": "array", "items": {"type": "string"}, "description": "[plan_merge] Two or more memory ids; the survivor is kept, the rest invalidated."},
            "survivor_id": {"type": "string", "description": "[plan_merge] Member to keep (default: highest retention)."},
            "old_id": {"type": "string", "description": "[plan_supersede] Memory being superseded (kept, marked invalid)."},
            "new_id": {"type": "string", "description": "[plan_supersede] Memory that supersedes it."},
            "plan_id": {"type": "string", "description": "[apply, verdict] Plan id from plan_merge, plan_supersede, or a reconsolidation plan surfaced by smart_ingest/scan."},
            "verdict": {
                "type": "string",
                "enum": ["approve", "reject", "quarantine"],
                "description": "[verdict] Reconsolidation verdict: approve applies the plan (old memory superseded, rollback via undo); reject discards it (memory stays); quarantine suppresses the memory (existing suppress path) and closes the plan."
            },
            "confirm": {"type": "boolean", "default": false, "description": "[apply, undo, tag_*] Explicit confirmation. On Strata, undo of a logged write needs confirm=true. Tag actions preview when false and need preview_token when true."},
            "operation_id": {"type": "string", "description": "[undo] Operation to reverse. Omit to list recent operations plus tagOperations."},
            "source_tag": {"type": "string", "description": "[tag_rename] Exact source tag to rename."},
            "source_tags": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 50, "description": "[tag_merge] Two or more exact source tags."},
            "target_tag": {"type": "string", "description": "[tag_rename/tag_merge] Exact destination tag."},
            "scope": {"type": "string", "default": "user", "description": "[tag_*] Project scope (default 'user')."},
            "all_scopes": {"type": "boolean", "default": false, "description": "[tag_*] Operate across every scope. Default false."},
            "preview_token": {"type": "string", "description": "[tag_* confirm=true] Token from the matching preview."},
            "reason": {"type": "string", "minLength": 1, "maxLength": 1000, "description": "[tag_* confirm=true] Audit reason, required."},
            "id": {"type": "string", "description": "[protect] Memory id to protect/unprotect."},
            "protected": {"type": "boolean", "default": true, "description": "[protect] true to pin, false to unpin."},
            "match_threshold": {"type": "number", "minimum": 0.0, "maximum": 1.0, "description": "[policy] Score >= this => 'match'."},
            "possible_threshold": {"type": "number", "minimum": 0.0, "maximum": 1.0, "description": "[policy] Score in [possible, match) => review."},
            "auto_apply": {"type": "boolean", "description": "[policy] Apply 'match' plans without confirm. Default false."}
        }
    })
}

pub async fn execute_unified(
    storage: &Arc<Storage>,
    cognitive: Option<&Arc<Mutex<CognitiveEngine>>>,
    args: Option<Value>,
) -> Result<Value, String> {
    let action = args
        .as_ref()
        .and_then(|a| a.get("action"))
        .and_then(Value::as_str)
        .unwrap_or("scan");

    match action {
        "scan" => {
            let clusters = execute(storage, args.clone()).await?;
            let candidates = super::merge::execute(storage, "merge_candidates", args).await?;
            let next_step = if super::unavailable::is_unavailable(&candidates) {
                "Exact duplicates are listed under duplicateClusters. Merge planning (plan_merge, plan_supersede, apply, verdict) is withheld in this build, so there is nothing to apply; use action='tag_rename' or 'tag_merge' (preview first) for tag cleanup, or action='undo' to list recent reversible operations."
            } else {
                "Use action='plan_merge' (member_ids) or action='plan_supersede' (old_id,new_id) to preview a reversible plan, then action='apply' (plan_id). Reconsolidation plans take action='verdict' (verdict=approve|reject|quarantine)."
            };
            Ok(json!({
                "action": "scan",
                "duplicateClusters": clusters,
                "mergeCandidates": candidates,
                "reconsolidationPlans": [],
                "nextStep": next_step
            }))
        }
        "plan_merge" => super::merge::execute(storage, "plan_merge", args).await,
        "plan_supersede" => super::merge::execute(storage, "plan_supersede", args).await,
        "apply" => super::merge::execute(storage, "apply_plan", args).await,
        "undo" => super::merge::execute(storage, "merge_undo", args).await,
        "verdict" => {
            let _ = (storage, cognitive, args);
            Err("Reconsolidation verdicts require embeddings and vector-search features.".into())
        }
        "tag_rename" => execute_tag_mutation(storage, args.as_ref(), false),
        "tag_merge" => execute_tag_mutation(storage, args.as_ref(), true),
        "protect" => super::merge::execute(storage, "protect", args).await,
        "policy" => super::merge::execute(storage, "merge_policy", args).await,
        other => Err(format!(
            "Unknown dedup action '{other}'. Use scan|plan_merge|plan_supersede|apply|undo|verdict|tag_rename|tag_merge|protect|policy."
        )),
    }
}

fn execute_tag_mutation(
    storage: &Arc<Storage>,
    args: Option<&Value>,
    merge: bool,
) -> Result<Value, String> {
    let args = args
        .and_then(Value::as_object)
        .ok_or("tag action arguments must be an object")?;
    let target_tag = args
        .get("target_tag")
        .and_then(Value::as_str)
        .ok_or("target_tag is required")?;
    let source_tags = if merge {
        let tags = args
            .get("source_tags")
            .and_then(Value::as_array)
            .ok_or("source_tags is required for tag_merge")?
            .iter()
            .map(|v| {
                v.as_str()
                    .map(str::to_string)
                    .ok_or("source_tags must contain only strings")
            })
            .collect::<Result<Vec<_>, _>>()?;
        if tags.len() < 2 {
            return Err("tag_merge requires at least two source_tags".into());
        }
        tags
    } else {
        vec![
            args.get("source_tag")
                .and_then(Value::as_str)
                .ok_or("source_tag is required for tag_rename")?
                .to_string(),
        ]
    };
    let all_scopes = args
        .get("all_scopes")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if all_scopes && args.get("scope").is_some_and(|v| !v.is_null()) {
        return Err("pass either scope or all_scopes=true, not both".into());
    }
    let scope = (!all_scopes).then(|| {
        args.get("scope")
            .and_then(Value::as_str)
            .unwrap_or(DEFAULT_MEMORY_SCOPE)
    });
    let confirm = args
        .get("confirm")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let op_type = if merge { "tag_merge" } else { "tag_rename" };

    if !confirm {
        let mut preview = storage
            .preview_tag_mutation(&source_tags, target_tag, scope)
            .map_err(|e| e.to_string())?;
        if let Some(object) = preview.as_object_mut() {
            object.insert("action".into(), Value::String(op_type.into()));
            object.insert(
                "nextStep".into(),
                Value::String(format!(
                    "Review this preview, then call dedup action='{op_type}' with confirm=true, this preview_token, and a nonempty reason."
                )),
            );
        }
        return Ok(preview);
    }

    let preview_token = args
        .get("preview_token")
        .and_then(Value::as_str)
        .ok_or("preview_token is required when confirm=true")?;
    let reason = args
        .get("reason")
        .and_then(Value::as_str)
        .ok_or("reason is required when confirm=true")?;
    let operation = storage
        .apply_tag_mutation(
            &source_tags,
            target_tag,
            scope,
            preview_token,
            op_type,
            reason,
        )
        .map_err(|e| e.to_string())?;
    let sig = operation.signals.as_ref();
    let operation_id = operation.id;
    Ok(json!({
        "action": op_type,
        "status": "applied",
        "operationId": operation_id,
        "affectedMemoryCount": operation.affected_ids.len(),
        "affectedMemoryIds": operation.affected_ids,
        "scope": sig.and_then(|s| s.get("scope")).and_then(Value::as_str),
        "allScopes": sig.and_then(|s| s.get("allScopes")).and_then(Value::as_bool).unwrap_or(all_scopes),
        "sourceTags": sig.and_then(|s| s.get("sourceTags")).cloned().unwrap_or_else(|| json!(source_tags)),
        "targetTag": sig.and_then(|s| s.get("targetTag")).cloned().unwrap_or_else(|| Value::String(target_tag.to_string())),
        "reason": operation.reason,
        "reversible": true,
        "nextStep": format!("To reverse this operation without overwriting later tag edits, call dedup action='undo' with operation_id='{operation_id}'."),
    }))
}
