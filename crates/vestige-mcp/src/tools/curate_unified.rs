//! `curate` MCP tool — Graph & State Mutation.
//!
//! Absorbs: `memory(edit | promote | demote | state)` + `suppress` + `graph` + `ghostlink` + CLI `vestige connect`.
//! Actions: "promote" | "demote" | "edit" | "link" | "bridge" | "connect_identities" | "suppress".

use serde::Deserialize;
use serde_json::{Value, json};
use std::sync::Arc;
use tokio::sync::Mutex;
use vestige_core::Storage;

use crate::cognitive::CognitiveEngine;
use crate::tools;

pub fn schema() -> Value {
    let mut schema = json!({
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["promote", "demote", "edit", "link", "bridge", "connect_identities", "suppress", "focus", "memory", "graph", "ghostlink", "dream", "maintain"],
                "description": "'promote'/'demote': FSRS-6 review updates; 'edit': replace node content with successor; 'link': add typed edge; 'bridge': ghostlink cross-domain connection; 'connect_identities': unify identifiers; 'suppress': hide node from reads; 'focus': Gendlin 6-movement Focusing cycle."
            },
            "params": {"type":"object", "description":"Complete native payload for focus, memory, graph, ghostlink, dream, or maintain, including its own action/mode."},
            "scope": {"type":"string", "default":"user", "description":"Both link endpoints must be live in this namespace."},
            "id": { "type": "string", "description": "Target memory ID." },
            "source_id": { "type": "string", "description": "Source memory ID for link/bridge." },
            "target_id": { "type": "string", "description": "Target memory ID for link/bridge." },
            "link_type": { "type": "string", "enum":["derived_from", "evidence_of", "closes", "supersedes", "reopened"], "description": "Native declared edge kind. 'closes' records target -closed_by-> source. An edge alone does not retire a memory." },
            "content": { "type": "string", "description": "New content for 'edit'." },
            "reason": { "type": "string", "description": "Reason for promote/demote/suppress." },
            "role": { "type": "string", "description": "Claimed role for promote/demote provenance." },
            "identity_a": { "type": "string", "description": "For 'connect_identities': first identity tag/handle." },
            "identity_b": { "type": "string", "description": "For 'connect_identities': second identity tag/handle." },
            "confirm": { "type": "boolean", "default": true, "description": "Required confirmation for destructive mutations like suppress." }
        },
        "required": ["action"]
    });
    // hardcode-scan: protocol (JSON-RPC / JSON-schema keys)
    if let Some(obj) = schema.as_object_mut() {
        let focus_subschema = json!({
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": ["open", "propose_handle", "reject_handle", "attach_facet", "cross_facets", "untangle", "carry_forward", "status"],
                    "description": "Gendlin Focusing movement: open DirectReferent from cleared space, propose/reject candidate handles, attach/cross concrete evidence facets, untangle Cornell conflicts, or carry_forward with an execution receipt."
                },
                "process_key": { "type": "string", "description": "Optional Focusing process key; defaults to referent_handle." },
                "referent_handle": { "type": "string", "description": "Exact Strata handle anchored as the Direct Referent." },
                "anchor_instance": { "type": "string", "description": "[open] Concrete failure or observation instance." },
                "crux_tension": { "type": "string", "description": "[open] Paradoxical crux where rules or expectations collide." },
                "candidate_id": { "type": "string", "description": "[propose_handle] Candidate handle identifier." },
                "phrasing": { "type": "string", "description": "[propose_handle] Provisional conceptual phrasing." },
                "reason": { "type": "string", "description": "[reject_handle] Why the active phrasing misses the referent." },
                "facet_id": { "type": "string", "description": "[attach_facet] Concrete evidence facet identifier." },
                "observation": { "type": "string", "description": "[attach_facet] Factual observation summary." },
                "witness_handles": { "type": "array", "items": { "type": "string" }, "description": "[attach_facet] Exact file/memory/receipt witness handles." },
                "supports": { "type": "boolean", "description": "[attach_facet] True if supporting, false if falsifying talk-back." },
                "reconciled": { "type": "boolean", "description": "[attach_facet] True once a counter-facet talk-back discrepancy is resolved." },
                "primary_facet_id": { "type": "string", "description": "[cross_facets] Primary facet ID." },
                "lens_facet_id": { "type": "string", "description": "[cross_facets] Lens facet ID." },
                "inherent_link": { "type": "string", "description": "[cross_facets] Shared structural middle." },
                "emergent_pattern": { "type": "string", "description": "[cross_facets] Fresh crossed invariant." },
                "pole_a_handle": { "type": "string", "description": "[untangle] First conflicting constraint handle." },
                "pole_b_handle": { "type": "string", "description": "[untangle] Second conflicting constraint handle." },
                "protective_concern_a": { "type": "string", "description": "[untangle] Invariant protected by pole A." },
                "protective_concern_b": { "type": "string", "description": "[untangle] Invariant protected by pole B." },
                "scope_a": { "type": "string", "description": "[untangle] Scope governed by pole A." },
                "scope_b": { "type": "string", "description": "[untangle] Scope governed by pole B." },
                "execution_receipt": { "type": "string", "description": "[carry_forward] Execution receipt ID witnessing the Felt Shift." },
                "statement": { "type": "string", "description": "[carry_forward] Carried-forward resolution text." },
                "retroactive_affected_handles": { "type": "array", "items": { "type": "string" }, "description": "[carry_forward] Handles retroactively re-contextualized by the shift." }
            },
            "required": ["mode"]
        });
        let rules = [
            ("focus", focus_subschema),
            ("memory", tools::memory_unified::schema()),
            ("graph", tools::graph_unified::schema()),
            ("ghostlink", tools::ghostlink::schema()),
            ("dream", tools::dream::schema()),
            ("maintain", tools::maintain::schema()),
        ]
        .into_iter()
        .enumerate()
        .map(|(idx, (action, sub))| tools::session_unified::action_param_rule(action, sub, idx))
        .collect::<Vec<_>>();
        obj.insert("allOf".to_string(), Value::Array(rules));
    }
    schema
}

#[derive(Debug, Deserialize)]
struct CurateArgs {
    action: String,
    params: Option<Value>,
    #[serde(alias = "memoryId", alias = "memory_id", alias = "node_id")]
    id: Option<String>,
    source_id: Option<String>,
    target_id: Option<String>,
    link_type: Option<String>,
    scope: Option<String>,
    content: Option<String>,
    reason: Option<String>,
    role: Option<String>,
    identity_a: Option<String>,
    identity_b: Option<String>,
    #[serde(default = "default_confirm")]
    confirm: bool,
}

fn default_confirm() -> bool {
    true
}

pub async fn execute(
    storage: &Arc<Storage>,
    cognitive: &Arc<Mutex<CognitiveEngine>>,
    args: Option<Value>,
) -> Result<Value, String> {
    let args: CurateArgs = match args {
        Some(v) => {
            serde_json::from_value(v).map_err(|e| format!("Invalid curate arguments: {e}"))?
        }
        None => return Err("Missing curate arguments".to_string()),
    };

    match args.action.as_str() {
        "promote" => {
            let id = args.id.ok_or("promote requires 'id'")?;
            if let Some(ref sc) = args.scope
                && storage.get_node(&id).ok().flatten().is_some()
                && !storage.node_is_in_scope(&id, sc).unwrap_or(false)
            {
                return Err(format!("Memory '{id}' is not in scope '{sc}'"));
            }
            tools::memory_unified::execute(
                storage,
                cognitive,
                Some(json!({
                    "action": "promote",
                    "id": id,
                    "reason": args.reason,
                    "role": args.role,
                })),
            )
            .await
        }
        "demote" => {
            let id = args.id.ok_or("demote requires 'id'")?;
            if let Some(ref sc) = args.scope
                && storage.get_node(&id).ok().flatten().is_some()
                && !storage.node_is_in_scope(&id, sc).unwrap_or(false)
            {
                return Err(format!("Memory '{id}' is not in scope '{sc}'"));
            }
            let res = tools::memory_unified::execute(
                storage,
                cognitive,
                Some(json!({
                    "action": "demote",
                    "id": id,
                    "reason": args.reason,
                    "role": args.role,
                })),
            )
            .await?;
            let _ = vestige_hook::rules::remove_memory_rules(storage.data_dir(), &id);
            Ok(res)
        }
        "edit" => {
            let id = args.id.ok_or("edit requires 'id'")?;
            if let Some(ref sc) = args.scope
                && storage.get_node(&id).ok().flatten().is_some()
                && !storage.node_is_in_scope(&id, sc).unwrap_or(false)
            {
                return Err(format!("Memory '{id}' is not in scope '{sc}'"));
            }
            let content = args.content.ok_or("edit requires 'content'")?;
            let mut res = tools::memory_unified::execute(
                storage,
                cognitive,
                Some(json!({
                    "action": "edit",
                    "id": id,
                    "content": content,
                })),
            )
            .await?;
            let _ = vestige_hook::rules::remove_memory_rules(storage.data_dir(), &id);
            let new_id = res
                .get("nodeId")
                .and_then(Value::as_str)
                .unwrap_or(&id)
                .to_string();
            if let Ok(Some(node)) = storage.get_node(&new_id) {
                let stored_scope = crate::strata_memory::read_store(storage.as_ref(), |store| {
                    store.get_node(&node.id).map(|n| n.scope)
                })
                .flatten();
                let scope_for_edit = stored_scope
                    .as_deref()
                    .or(args.scope.as_deref())
                    .unwrap_or("user");
                if let Ok(compiled) = vestige_hook::rules::upsert_memory_rules(
                    storage.data_dir(),
                    &node.id,
                    &node.content,
                    &node.node_type,
                    &node.tags,
                    scope_for_edit,
                    chrono::Utc::now().timestamp_millis(),
                ) && let Some(obj) = res.as_object_mut()
                {
                    obj.insert("compiled_rules_count".to_string(), json!(compiled.len()));
                }
                let intake = crate::cognitive_kernel::compile_ingest_write(
                    storage.as_ref(),
                    &crate::cognitive_kernel::IntakeWriteRequest {
                        node_id: &node.id,
                        content: &node.content,
                        node_type: &node.node_type,
                        tags: &node.tags,
                        scope: scope_for_edit,
                        repo_path: None,
                        files: &[],
                    },
                );
                if let Some(obj) = res.as_object_mut() {
                    if !intake.conflict_holds.is_empty() {
                        obj.insert("conflicts".to_string(), json!(intake.conflict_holds));
                    }
                    obj.insert("intake_compile".to_string(), json!(intake));
                }
            }
            Ok(res)
        }
        "suppress" => {
            let id = args.id.ok_or("suppress requires 'id'")?;
            if let Some(ref sc) = args.scope
                && storage.get_node(&id).ok().flatten().is_some()
                && !storage.node_is_in_scope(&id, sc).unwrap_or(false)
            {
                return Err(format!("Memory '{id}' is not in scope '{sc}'"));
            }
            let res = tools::suppress::execute(
                storage,
                Some(json!({
                    "id": id,
                    "reason": args.reason,
                    "confirm": args.confirm,
                })),
            )
            .await?;
            let _ = vestige_hook::rules::remove_memory_rules(storage.data_dir(), &id);
            crate::cognitive_kernel::on_node_suppressed(storage.as_ref(), &id);
            if let Some(entries) = res
                .pointer("/cascadeDerivedFrom/entries")
                .and_then(Value::as_array)
            {
                for entry in entries {
                    if entry.get("outcome").and_then(Value::as_str) == Some("suppressed")
                        && let Some(cid) = entry.get("id").and_then(Value::as_str)
                    {
                        let _ = vestige_hook::rules::remove_memory_rules(storage.data_dir(), cid);
                        crate::cognitive_kernel::on_node_suppressed(storage.as_ref(), cid);
                    }
                }
            }
            Ok(res)
        }
        "link" => {
            let src = args
                .source_id
                .or(args.id)
                .ok_or("link requires 'source_id' or 'id'")?;
            let tgt = args.target_id.ok_or("link requires 'target_id'")?;
            let ltype = args.link_type.ok_or("link requires 'link_type'")?;
            let kind = crate::strata_memory::DeclaredLink::parse(&ltype).ok_or(
                "link_type must be derived_from, evidence_of, closes, supersedes, or reopened",
            )?;
            if src == tgt {
                return Err("a memory cannot link to itself".into());
            }
            let scope = args.scope.as_deref().unwrap_or("user");
            // Validate BOTH endpoints before writing, including retirement and
            // scope boundaries, then use the existing native gated edge path.
            crate::strata_memory::check_links(
                storage.as_ref(),
                scope,
                &[(kind, src.clone()), (kind, tgt.clone())],
            )?;
            let links = crate::strata_memory::save_links(storage.as_ref(), &src, &[(kind, tgt)])?;
            Ok(json!({"action":"link", "success":true, "links":links}))
        }
        "bridge" => {
            let src = args.source_id.or(args.id);
            let tgt = args.target_id;
            let payload = if src.is_some() || tgt.is_some() {
                json!({
                    "mode": "explore",
                    "kind": "bridges",
                    "from": src,
                    "to": tgt,
                })
            } else {
                let mut obj = json!({
                    "mode": "propose",
                    "lens": "bridge",
                });
                if let (Some(sc), Some(map)) = (args.scope, obj.as_object_mut()) {
                    map.insert("scope".to_string(), json!(sc));
                }
                obj
            };
            tools::ghostlink::execute(storage, cognitive, Some(payload)).await
        }
        "connect_identities" => {
            let id_a = args
                .identity_a
                .ok_or("connect_identities requires 'identity_a'")?;
            let id_b = args
                .identity_b
                .ok_or("connect_identities requires 'identity_b'")?;
            let a_trim = id_a.trim();
            let b_trim = id_b.trim();
            if a_trim.is_empty() || b_trim.is_empty() {
                return Err("identity_a and identity_b must be non-empty handles".into());
            }
            if a_trim == b_trim {
                return Err("connect_identities requires two distinct handles".into());
            }
            let scope = args.scope.as_deref().unwrap_or("user").trim();
            let res_a = storage.resolve_handle(a_trim);
            let res_b = storage.resolve_handle(b_trim);
            let node_a = res_a
                .ids
                .into_iter()
                .find(|id| storage.node_is_in_scope(id, scope).unwrap_or(false))
                .ok_or_else(|| {
                    format!(
                        "identity_a '{a_trim}' did not resolve to a live memory in scope '{scope}'"
                    )
                })?;
            let node_b = res_b
                .ids
                .into_iter()
                .find(|id| *id != node_a && storage.node_is_in_scope(id, scope).unwrap_or(false))
                .ok_or_else(|| format!("identity_b '{b_trim}' did not resolve to a distinct live memory in scope '{scope}'"))?;
            let kind = crate::strata_memory::DeclaredLink::EvidenceOf;
            crate::strata_memory::check_links(
                storage.as_ref(),
                scope,
                &[(kind, node_a.clone()), (kind, node_b.clone())],
            )?;
            let links = crate::strata_memory::save_links(
                storage.as_ref(),
                &node_a,
                &[(kind, node_b.clone())],
            )?;
            Ok(json!({
                "action": "connect_identities",
                "success": true,
                "identity_a": a_trim,
                "identity_b": b_trim,
                "source_id": node_a,
                "target_id": node_b,
                "links": links,
            }))
        }
        "focus" => {
            let scope = args.scope.as_deref().unwrap_or("user").trim();
            let params = args
                .params
                .ok_or("focus requires 'params' object with 'mode'")?;
            let mut cog = cognitive.lock().await;
            crate::cognitive_kernel::execute_focusing_movement(
                storage.as_ref(),
                Some(&mut *cog),
                scope,
                &params,
            )
        }
        other => Err(format!(
            "unknown curate action '{other}'; use promote, demote, edit, link, bridge, connect_identities, suppress, or focus"
        )),
    }
}
