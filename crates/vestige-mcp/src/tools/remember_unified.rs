//! `remember` MCP tool — The Single Gated Write & Inline Backfill.
//!
//! Absorbs: `smart_ingest` + `codebase(remember_pattern | remember_decision)` + `backfill` + inline dedup.
//! Upgrades:
//! - If `repo_path` or `files` are passed, automatically anchors as a codebase record.
//! - Runs Retroactive Salience Backfill inline on every save and returns `backfilled_handles: [...]` receipt in the response.
//! - If tagged "pinned", automatically re-compiles the CLAUDE.md fence on save.

use chrono::Utc;
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::Path;
use std::sync::Arc;
use tokio::sync::Mutex;
use vestige_core::Storage;
use vestige_core::intention_graph::{Command, Priority};
use vestige_core::retrieval::{standing_policy_id, utterance_is_standing_policy};

use crate::cognitive::CognitiveEngine;
use crate::tools;

pub fn schema() -> Value {
    let mut schema = json!({
        "type": "object",
        "properties": {
            "action": {"type":"string", "enum":["save"], "default":"save"},
            "content": { "type": "string", "description": "Text of the memory or research finding to save." },
            "source": { "type": "string", "description": "Origin witness: URL, doc/tool source, or directive handle." },
            "source_url": { "type": "string", "description": "Canonical URL or URI of the external research source." },
            "evidence": { "type": "string", "description": "Mandatory for research saves without decision_why: concrete observation, measurement, or quote." },
            "implication": { "type": "string", "description": "Mandatory for research saves without decision_why: why this finding matters and what choice or constraint it drives." },
            "supersedes": {
                "type": "array",
                "items": { "type": "string" },
                "description": "Existing memory IDs to atomically supersede and retire with this record."
            },
            "closes": {
                "type": "array",
                "items": { "type": "string" },
                "description": "Open Operator stop, tangle, intention, or failure memory IDs closed by this verified record."
            },
            "outputProfile": { "type": "string", "enum": ["compact", "standard", "full"] },
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "content": { "type": "string" },
                        "node_type": { "type": "string" },
                        "tags": { "type": "array", "items": { "type": "string" } },
                        "files": { "type": "array", "items": { "type": "string" } },
                        "source": { "type": "string" },
                        "source_url": { "type": "string" },
                        "evidence": { "type": "string" },
                        "implication": { "type": "string" },
                        "decision_why": { "type": "object" }
                    },
                    "required": ["content"]
                },
                "description": "Batch save of up to 20 memories (each validated individually)."
            },
            "node_type": {
                "type": "string",
                "enum": ["fact", "pattern", "decision", "note", "preference"],
                "default": "note",
                "description": "Kind of knowledge record."
            },
            "tags": {
                "type": "array",
                "items": { "type": "string" },
                "description": "Exact tag handles for retrieval (e.g. ['pinned', 'auth'])."
            },
            "repo_path": { "type": "string", "description": "Git repository path to anchor codebase memory." },
            "files": {
                "type": "array",
                "items": { "type": "string" },
                "description": "Source file anchors (e.g. ['src/auth.rs#verify_token'])."
            },
            "symbols": {
                "type": "array",
                "items": { "type": "string" },
                "description": "Optional symbol handles (e.g. ['src/auth.rs::verify_token'])."
            },
            "decision_why": {
                "type": "object",
                "description": "Mandatory for engineering decision/pattern saves: root_cause, invariant, rejected_alternatives ([{alternative, why_rejected}]), verification."
            },
            "root_cause": { "type": "string", "description": "Triggering failure or constraint." },
            "invariant": { "type": "string", "description": "Non-negotiable condition to preserve." },
            "rejected_alternatives": {
                "type": "array",
                "description": "Counterfactual options and concrete failure reasons."
            },
            "verification": { "type": "string", "description": "Test, command, or receipt proving invariant." },
            "allow_secrets": { "type": "boolean", "default": false, "description": "Override refusal for secret-shaped content." },
            "scope": { "type": "string", "default": "user", "description": "Project or user namespace." }
        }
    });
    // Admission fields (entities, declared links, attributes, provenance, etc.)
    // remain available through the single write tool, not just through an alias.
    if let Some(properties) = tools::smart_ingest::schema()
        .get("properties")
        .and_then(Value::as_object)
        && let Some(target_props) = schema
            .pointer_mut("/properties")
            .and_then(Value::as_object_mut)
    {
        for (name, value) in properties {
            target_props.insert(name.clone(), value.clone());
        }
    }
    schema
}

// hardcode-scan: protocol (closed memory node_type enum)
const ALLOWED_NODE_TYPES: &[&str] = &[
    "fact",
    "pattern",
    "decision",
    "note",
    "preference",
    "event",
    "rule",
    "lesson",
    "correction",
    "bookmark",
    "concept",
    "state",
    "intention",
];

const RESEARCH_WHY_HEADER: &str = "[RESEARCH-WHY]";
const HAS_RESEARCH_WHY_TAG: &str = "has:research-why";

#[derive(Debug, Deserialize)]
struct RememberArgs {
    action: Option<String>,
    tags: Option<Vec<String>>,
    #[serde(alias = "repoPath")]
    repo_path: Option<String>,
    files: Option<Vec<String>>,
    symbols: Option<Vec<String>>,
    supersedes: Option<Vec<String>>,
    closes: Option<Vec<String>>,
    source: Option<String>,
    #[serde(alias = "sourceUrl")]
    source_url: Option<String>,
    #[serde(default)]
    allow_secrets: bool,
    scope: Option<String>,
}

pub(crate) fn scan_value_for_concealed_unicode(val: &Value, path: &str) -> Result<(), String> {
    match val {
        Value::String(s) => {
            let hits = crate::tools::bot_fleet::scan_concealed_unicode(s);
            if let Some(first) = hits.first() {
                let where_label = if path.is_empty() { "input" } else { path };
                return Err(format!(
                    "UNICODE_CONCEALMENT_REJECTED: refused invisible {} ({}) in {where_label} at char offset {} — nothing was written to Strata.",
                    first.kind, first.codepoint, first.char_offset
                ));
            }
            Ok(())
        }
        Value::Array(arr) => {
            for (idx, item) in arr.iter().enumerate() {
                let child = if path.is_empty() {
                    format!("[{idx}]")
                } else {
                    format!("{path}[{idx}]")
                };
                scan_value_for_concealed_unicode(item, &child)?;
            }
            Ok(())
        }
        Value::Object(map) => {
            for (k, v) in map {
                let hits = crate::tools::bot_fleet::scan_concealed_unicode(k);
                if let Some(first) = hits.first() {
                    return Err(format!(
                        "UNICODE_CONCEALMENT_REJECTED: refused invisible {} ({}) in key '{k}' at char offset {} — nothing was written to Strata.",
                        first.kind, first.codepoint, first.char_offset
                    ));
                }
                let child = if path.is_empty() {
                    k.clone()
                } else {
                    format!("{path}.{k}")
                };
                scan_value_for_concealed_unicode(v, &child)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn has_unsafe_rel_components(rel_path: &str) -> bool {
    if rel_path.is_empty()
        || rel_path.starts_with('/')
        || rel_path.starts_with('\\')
        || rel_path.as_bytes().get(1) == Some(&b':')
        || rel_path.contains('\0')
    {
        return true;
    }
    Path::new(rel_path).components().any(|c| {
        matches!(
            c,
            std::path::Component::ParentDir
                | std::path::Component::RootDir
                | std::path::Component::Prefix(_)
        )
    })
}

fn safe_existing_repo_file(repo_root: &Path, rel_path: &str) -> Option<std::path::PathBuf> {
    if has_unsafe_rel_components(rel_path) {
        return None;
    }
    let canon_root = std::fs::canonicalize(repo_root).ok()?;
    let joined = repo_root.join(rel_path);
    let canon_file = std::fs::canonicalize(&joined).ok()?;
    if canon_file.starts_with(&canon_root) && canon_file.is_file() {
        Some(canon_file)
    } else {
        None
    }
}

pub async fn execute(
    storage: &Arc<Storage>,
    cognitive: &Arc<Mutex<CognitiveEngine>>,
    args: Option<Value>,
) -> Result<Value, String> {
    execute_with_authority(storage, cognitive, args, false).await
}

pub async fn execute_with_authority(
    storage: &Arc<Storage>,
    cognitive: &Arc<Mutex<CognitiveEngine>>,
    args: Option<Value>,
    is_control_plane: bool,
) -> Result<Value, String> {
    let mut raw_args = args.unwrap_or_else(|| json!({}));
    let parsed: RememberArgs = serde_json::from_value(raw_args.clone())
        .map_err(|e| format!("Invalid remember arguments: {e}"))?;

    match parsed.action.as_deref() {
        None | Some("save") => {}
        Some("backfill") if is_control_plane => {
            let params = raw_args
                .get("params")
                .filter(|p| p.is_object())
                .cloned()
                .ok_or_else(|| "remember action=backfill requires object 'params'".to_string())?;
            return tools::backfill::execute(storage, Some(params)).await;
        }
        Some("backfill") => {
            return Err(
                "remember action 'backfill' is not exposed to agents; salience backfill executes inline automatically on every save."
                    .to_string(),
            );
        }
        Some(other) => {
            return Err(format!(
                "Invalid remember action '{other}': expected 'save'"
            ));
        }
    }

    // Invisible Unicode Concealment & Trojan Source Firewall: recursively inspect every
    // string field in raw_args (`content`, `items`, `tags`, `decision_why`, `source`, etc.)
    // before writing any bytes.
    scan_value_for_concealed_unicode(&raw_args, "")?;

    // Normalize and validate node_type case-insensitively on top-level and batch items.
    normalize_and_validate_node_types(&mut raw_args)?;

    // Pre-validate `supersedes` targets and normalize shorthand string `links`.
    let mut supersedes_ids: Vec<String> = parsed
        .supersedes
        .clone()
        .unwrap_or_default()
        .into_iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    let mut closes_ids: Vec<String> = parsed
        .closes
        .clone()
        .unwrap_or_default()
        .into_iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    normalize_raw_links_and_collect(&mut raw_args, &mut supersedes_ids, &mut closes_ids);

    let mut supersedes_requires_decision_why = false;
    let mut supersedes_has_code_anchors = false;
    for old_id in &supersedes_ids {
        let old_node = storage
            .get_node(old_id)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| {
                format!("SUPERSESSION_TARGET_NOT_FOUND: memory '{old_id}' does not exist")
            })?;
        let old_nt = old_node.node_type.trim().to_ascii_lowercase();
        if matches!(
            old_nt.as_str(),
            "decision" | "pattern" | "rule" | "lesson" | "correction"
        ) || old_node
            .tags
            .iter()
            .any(|t| t == vestige_core::codebase::HAS_DECISION_WHY_TAG)
        {
            supersedes_requires_decision_why = true;
        }
        if old_node.tags.iter().any(|t| t.starts_with("file:"))
            || !storage
                .code_anchors_for_node(old_id)
                .unwrap_or_default()
                .is_empty()
        {
            supersedes_has_code_anchors = true;
            supersedes_requires_decision_why = true;
        }
    }

    if !is_control_plane
        && has_force_create_flag(&raw_args)
        && supersedes_ids.is_empty()
        && !has_explicit_causal_link(&raw_args)
    {
        return Err(
            "FORCE_CREATE_REQUIRES_LINEAGE: `forceCreate` / `batchMergePolicy: 'force_create'` is refused without explicit `supersedes` or `derived_from` causal links."
                .to_string(),
        );
    }

    let is_codebase =
        parsed.repo_path.is_some() || parsed.files.as_ref().is_some_and(|f| !f.is_empty());
    let machine_receipt = is_machine_receipt(&raw_args, &parsed, is_control_plane);

    // Reject reserved system/authority tags on public MCP remember writes so an
    // untrusted agent cannot self-mint waivers, human-git authority, or operator receipts.
    // `commit-receipt` / `commit-receipt-auto` are permitted ONLY on top-level `event`
    // writes that passed `is_machine_receipt` (`git rev-parse --verify <sha>^{commit}`)
    // so `vestige hook post-commit` works over daemon-attach IPC while `vestige-mcp` runs.
    // hardcode-scan: protocol — reserved authority and machine-receipt tag handles
    let unconditional_reserved_tags: &[&str] = &[
        "owner-waiver",
        "waiver",
        "actor:human-git",
        "reflex-witness",
        "operator-stop",
        "operator-rule",
        "owner-directive",
        "auto-reflex-directive",
    ];
    let commit_receipt_tags: &[&str] = &["commit-receipt", "commit-receipt-auto"];
    let check_reserved_tags = |tags: &[String],
                               allow_verified_commit_receipt: bool|
     -> Result<(), String> {
        for tag in tags {
            let low = tag.trim().to_ascii_lowercase();
            if unconditional_reserved_tags.contains(&low.as_str())
                || (!allow_verified_commit_receipt && commit_receipt_tags.contains(&low.as_str()))
            {
                return Err(format!(
                    "Reserved system/authority tag '{tag}' cannot be minted via public MCP remember."
                ));
            }
        }
        Ok(())
    };
    if let Some(tags) = parsed.tags.as_deref() {
        check_reserved_tags(tags, machine_receipt)?;
    }
    if let Some(items) = raw_args.get("items").and_then(Value::as_array) {
        for item in items {
            if let Some(tags) = item.get("tags").and_then(Value::as_array) {
                let tag_strs: Vec<String> = tags
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect();
                check_reserved_tags(&tag_strs, false)?;
            }
        }
    }
    let mut extra_tags = Vec::new();
    let mut extracted_file_anchors = Vec::new();
    let mut extracted_symbol_anchors: Vec<String> = Vec::new();
    let mut anchor_drafts: Vec<vestige_core::codebase::AnchorDraft> = Vec::new();
    let repo_dir_opt = fence_base_dir(&raw_args, &parsed);

    if is_codebase && let Some(files) = &parsed.files {
        for f in files {
            let norm = normalize_file_anchor(f);
            if !norm.is_empty() {
                let tag = format!("file:{norm}");
                if !extra_tags.contains(&tag) {
                    extra_tags.push(tag);
                }
                let draft = vestige_core::codebase::AnchorDraft::parse(&f.replace('\\', "/"));
                if let Some(ref sym) = draft.symbol {
                    let sh = vestige_core::codebase::symbol_handle(&norm, sym);
                    if !extra_tags.contains(&sh) {
                        extra_tags.push(sh.clone());
                    }
                    if !extracted_symbol_anchors.contains(&sh) {
                        extracted_symbol_anchors.push(sh);
                    }
                }
                if !anchor_drafts.contains(&draft) && anchor_drafts.len() < 24 {
                    anchor_drafts.push(draft);
                }
            }
        }
    }
    if let Some(symbols) = &parsed.symbols {
        for raw_sym in symbols {
            let trimmed = raw_sym.trim();
            if trimmed.is_empty() {
                continue;
            }
            let sh = if trimmed.starts_with("symbol:") {
                trimmed.to_string()
            } else if let Some((file, sym)) = trimmed.split_once("::") {
                vestige_core::codebase::symbol_handle(&normalize_file_anchor(file), sym.trim())
            } else {
                format!("symbol:{trimmed}")
            };
            if !extra_tags.contains(&sh) {
                extra_tags.push(sh.clone());
            }
            if !extracted_symbol_anchors.contains(&sh) {
                extracted_symbol_anchors.push(sh);
            }
        }
    }
    if let Some(content) = raw_args.get("content").and_then(Value::as_str) {
        for (path, start_line, end_line) in extract_inline_file_spans(content) {
            let tag = format!("file:{path}");
            if !extra_tags.contains(&tag) {
                extra_tags.push(tag);
            }
            if !extracted_file_anchors.contains(&path) {
                extracted_file_anchors.push(path.clone());
            }
            let span_draft =
                vestige_core::codebase::AnchorDraft::new(&path).with_lines(start_line, end_line);
            if !anchor_drafts.contains(&span_draft) && anchor_drafts.len() < 24 {
                anchor_drafts.push(span_draft);
            }
            if let Some(repo_root) = repo_dir_opt
                && let Some(safe_file) = safe_existing_repo_file(Path::new(repo_root), &path)
                && let Ok(source) = std::fs::read_to_string(safe_file)
            {
                for sym in vestige_core::codebase::symbols_overlapping_lines(
                    &path, &source, start_line, end_line,
                ) {
                    if !extra_tags.contains(&sym.handle) {
                        extra_tags.push(sym.handle.clone());
                    }
                    if !extracted_symbol_anchors.contains(&sym.handle) {
                        extracted_symbol_anchors.push(sym.handle);
                    }
                    let sym_draft =
                        vestige_core::codebase::AnchorDraft::new(&path).with_symbol(&sym.name);
                    if !anchor_drafts.contains(&sym_draft) && anchor_drafts.len() < 24 {
                        anchor_drafts.push(sym_draft);
                    }
                }
            }
        }
    }

    let raw_content_str = raw_args
        .get("content")
        .and_then(Value::as_str)
        .unwrap_or("");
    let validated_decision_why = if machine_receipt {
        None
    } else {
        vestige_core::codebase::DecisionWhy::from_args_or_content(&raw_args, raw_content_str)
    };
    if let Some(ref dw) = validated_decision_why {
        for dw_tag in dw.index_tags() {
            if !extra_tags.contains(&dw_tag) {
                extra_tags.push(dw_tag);
            }
        }
    }

    // Auto-bind HEAD commit receipt lineage (`derived_from` + `commit:<short7>`) whenever a git
    // repo path is supplied so every decision/failure/fix enters `causal_walk`'s full-depth
    // lineage graph automatically instead of stopping behind the 1-`touched`-edge cap.
    let head_lineage = if machine_receipt {
        None
    } else {
        fence_base_dir(&raw_args, &parsed)
            .and_then(|repo| resolve_head_commit_lineage(storage.as_ref(), repo))
    };
    let mut auto_linked_head_receipt: Option<String> = None;

    let mut ingest_payload = raw_args.clone();
    if let Some(obj) = ingest_payload.as_object_mut() {
        if parsed.allow_secrets {
            obj.insert("allowSecrets".into(), json!(true));
        }
        if let Some((ref sha, ref receipt_id)) = head_lineage {
            let short_tag = format!("commit:{}", &sha[..sha.len().min(7)]);
            let caller_has_commit_tag =
                obj.get("tags")
                    .and_then(Value::as_array)
                    .is_some_and(|arr| {
                        arr.iter()
                            .filter_map(Value::as_str)
                            .any(|t| t.starts_with("commit:"))
                    });
            if !caller_has_commit_tag && !extra_tags.contains(&short_tag) {
                extra_tags.push(short_tag);
            }
            if let Some(rid) = receipt_id {
                let links_val = obj.entry("links".to_string()).or_insert_with(|| json!([]));
                if let Some(arr) = links_val.as_array_mut() {
                    let already_linked = arr.iter().any(|item| {
                        item.as_str() == Some(rid.as_str())
                            || item.get("to").and_then(Value::as_str) == Some(rid.as_str())
                    });
                    if !already_linked && arr.len() < 16 {
                        arr.push(json!({ "kind": "derived_from", "to": rid }));
                        auto_linked_head_receipt = Some(rid.clone());
                    }
                }
            }
        }
        if !extra_tags.is_empty() {
            let existing_tags = obj.entry("tags".to_string()).or_insert_with(|| json!([]));
            if let Some(arr) = existing_tags.as_array_mut() {
                for t in extra_tags {
                    if !arr.iter().any(|v| v.as_str() == Some(&t)) {
                        arr.push(json!(t));
                    }
                }
            }
        }
        if let Some(ref dw) = validated_decision_why
            && let Some(cur_content) = obj
                .get("content")
                .and_then(Value::as_str)
                .map(str::to_string)
        {
            obj.insert(
                "content".to_string(),
                Value::String(dw.embed_into_content(&cur_content)),
            );
        }
        // Bind top-level source_url -> source if source was omitted, and inject supersedes/closes edges.
        if obj
            .get("source")
            .and_then(Value::as_str)
            .is_none_or(|s| s.trim().is_empty())
            && let Some(ref surl) = parsed.source_url
            && !surl.trim().is_empty()
        {
            obj.insert("source".to_string(), Value::String(surl.trim().to_string()));
        }
        if !supersedes_ids.is_empty() || !closes_ids.is_empty() {
            let links_val = obj.entry("links".to_string()).or_insert_with(|| json!([]));
            if let Some(arr) = links_val.as_array_mut() {
                for sid in &supersedes_ids {
                    let exists = arr.iter().any(|v| {
                        v.get("kind").and_then(Value::as_str) == Some("supersedes")
                            && v.get("to").and_then(Value::as_str) == Some(sid.as_str())
                    });
                    if !exists && arr.len() < 16 {
                        arr.push(json!({ "kind": "supersedes", "to": sid }));
                    }
                }
                for cid in &closes_ids {
                    if storage.get_node(cid).ok().flatten().is_some() {
                        let exists = arr.iter().any(|v| {
                            v.get("kind").and_then(Value::as_str) == Some("closes")
                                && v.get("to").and_then(Value::as_str) == Some(cid.as_str())
                        });
                        if !exists && arr.len() < 16 {
                            arr.push(json!({ "kind": "closes", "to": cid }));
                        }
                    }
                }
            }
        }
        if validated_decision_why.is_none()
            && let Some((src_txt, ev_txt, imp_txt)) =
                extract_research_why_fields(&raw_args, raw_content_str)
            && !src_txt.is_empty()
            && !ev_txt.is_empty()
            && !imp_txt.is_empty()
            && let Some(cur_content) = obj
                .get("content")
                .and_then(Value::as_str)
                .map(str::to_string)
        {
            obj.insert(
                "content".to_string(),
                Value::String(embed_research_why(
                    &cur_content,
                    &src_txt,
                    &ev_txt,
                    &imp_txt,
                )),
            );
            let existing_tags = obj.entry("tags".to_string()).or_insert_with(|| json!([]));
            if let Some(arr) = existing_tags.as_array_mut()
                && !arr.iter().any(|v| v.as_str() == Some(HAS_RESEARCH_WHY_TAG))
            {
                arr.push(json!(HAS_RESEARCH_WHY_TAG));
            }
        }
        let batch_fallback_src = obj
            .get("source")
            .or_else(|| obj.get("source_url"))
            .or_else(|| obj.get("sourceUrl"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        if !machine_receipt && let Some(items) = obj.get_mut("items").and_then(Value::as_array_mut)
        {
            for item in items.iter_mut() {
                let item_content = item
                    .get("content")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let item_dw =
                    vestige_core::codebase::DecisionWhy::validate_required(item, &item_content)
                        .ok();
                if let Some(ref dw) = item_dw
                    && let Some(item_obj) = item.as_object_mut()
                {
                    item_obj.insert(
                        "content".to_string(),
                        Value::String(dw.embed_into_content(&item_content)),
                    );
                    let item_tags = item_obj
                        .entry("tags".to_string())
                        .or_insert_with(|| json!([]));
                    if let Some(arr) = item_tags.as_array_mut() {
                        for t in dw.index_tags() {
                            if !arr.iter().any(|v| v.as_str() == Some(&t)) {
                                arr.push(json!(t));
                            }
                        }
                    }
                } else if let Some((mut src_txt, ev_txt, imp_txt)) =
                    extract_research_why_fields(item, &item_content)
                    && let Some(item_obj) = item.as_object_mut()
                {
                    if src_txt.is_empty() && !batch_fallback_src.is_empty() {
                        src_txt.clone_from(&batch_fallback_src);
                    }
                    if src_txt.is_empty() || ev_txt.is_empty() || imp_txt.is_empty() {
                        continue;
                    }
                    if item_obj
                        .get("source")
                        .and_then(Value::as_str)
                        .is_none_or(|s| s.trim().is_empty())
                        && !src_txt.is_empty()
                    {
                        item_obj.insert("source".to_string(), Value::String(src_txt.clone()));
                    }
                    item_obj.insert(
                        "content".to_string(),
                        Value::String(embed_research_why(
                            &item_content,
                            &src_txt,
                            &ev_txt,
                            &imp_txt,
                        )),
                    );
                    let item_tags = item_obj
                        .entry("tags".to_string())
                        .or_insert_with(|| json!([]));
                    if let Some(arr) = item_tags.as_array_mut()
                        && !arr.iter().any(|v| v.as_str() == Some(HAS_RESEARCH_WHY_TAG))
                    {
                        arr.push(json!(HAS_RESEARCH_WHY_TAG));
                    }
                }
            }
        }
    }

    // Hard-Fail Causal & Research Completeness Gates: reject incomplete engineering/codebase
    // OR bare un-explained research saves BEFORE writing to Strata.
    let needs_code_gate = if is_control_plane {
        parsed.repo_path.is_some()
            || raw_args.get("repoPath").is_some()
            || parsed.files.as_ref().is_some_and(|f| !f.is_empty())
    } else {
        requires_causal_completeness(&raw_args, &parsed)
    };
    if !machine_receipt {
        if needs_code_gate {
            let gate_repo_dir = if is_control_plane {
                fence_base_dir(&raw_args, &parsed)
            } else {
                explicit_repo_dir(&raw_args, &parsed)
            };
            enforce_causal_completeness(&CausalCompletenessCtx {
                raw: &raw_args,
                parsed: &parsed,
                repo_dir: gate_repo_dir,
                extracted_file_anchors: &extracted_file_anchors,
                head_lineage: head_lineage.as_ref(),
                auto_linked_head_receipt: auto_linked_head_receipt.as_deref(),
                has_supersedes_or_closes: !supersedes_ids.is_empty() || !closes_ids.is_empty(),
                is_control_plane,
            })?;
        } else {
            enforce_non_code_completeness(
                &raw_args,
                &parsed,
                supersedes_requires_decision_why,
                supersedes_has_code_anchors,
                !supersedes_ids.is_empty() || !closes_ids.is_empty(),
                is_control_plane,
            )?;
        }
    }

    let explicit_links: Vec<String> = ingest_payload
        .get("links")
        .or_else(|| raw_args.get("links"))
        .and_then(Value::as_array)
        .map_or_default(|arr| {
            arr.iter()
                .filter_map(|v| {
                    v.as_str()
                        .or_else(|| v.get("to").and_then(Value::as_str))
                        .map(str::to_owned)
                })
                .collect()
        });

    // Pre-commit SubagentPassport capability gate & speculative branch quarantine.
    let caller_subagent = raw_args
        .get("agent_id")
        .or_else(|| raw_args.get("agentId"))
        .or_else(|| raw_args.get("subagent_id"))
        .or_else(|| raw_args.get("agent"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    let env_passport_tok = std::env::var(vestige_hook::passport::PASSPORT_ENV_VAR)
        .ok()
        .filter(|s| !s.trim().is_empty());
    let caller_passport_tok = raw_args
        .get("vestige_passport")
        .or_else(|| raw_args.get("passport"))
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(str::to_string)
        .or(env_passport_tok);
    let caller_session = raw_args
        .get("session_id")
        .or_else(|| raw_args.get("sessionId"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let scope_ns = parsed.scope.as_deref();
    if !caller_subagent.is_empty() || caller_passport_tok.is_some() {
        crate::cognitive_kernel::verify_subagent_tool_ext(
            storage.as_ref(),
            caller_session,
            &caller_subagent,
            caller_passport_tok.as_deref(),
            "remember",
            repo_dir_opt,
            &extracted_file_anchors,
            repo_dir_opt.map(Path::new),
            scope_ns,
            true,
        )?;
    }
    let decoded_passport = caller_passport_tok
        .as_deref()
        .and_then(|t| vestige_hook::passport::SubagentPassport::decode_token(t).ok());
    let effective_subagent = if caller_subagent.is_empty() {
        decoded_passport
            .as_ref()
            .map_or_else(String::new, |p| p.child_agent_id.clone())
    } else {
        caller_subagent
    };
    let content_marks_unverified = raw_content_str.to_ascii_uppercase().contains("UNVERIFIED:")
        || parsed
            .tags
            .as_ref()
            .is_some_and(|ts| ts.iter().any(|t| t.eq_ignore_ascii_case("unverified")));
    let is_subagent_quarantined = !effective_subagent.is_empty() || content_marks_unverified;
    if !effective_subagent.is_empty()
        && let Some(obj) = ingest_payload.as_object_mut()
    {
        let existing_tags = obj.entry("tags".to_string()).or_insert_with(|| json!([]));
        if let Some(arr) = existing_tags.as_array_mut()
            && !arr.iter().any(|v| v.as_str() == Some("quarantined"))
        {
            arr.push(json!("quarantined"));
        }
    }

    let mut explicit_files: Vec<String> = parsed.files.clone().unwrap_or_default();
    for path in &extracted_file_anchors {
        if !explicit_files.contains(path) {
            explicit_files.push(path.clone());
        }
    }
    let passport_digest = decoded_passport.as_ref().map(|p| p.signature_tag);

    // Step 1: Execute Smart Ingest
    let ingest_res = tools::smart_ingest::execute(storage, cognitive, Some(ingest_payload)).await?;

    let active_receipt_hash = ingest_res
        .get("receiptId")
        .and_then(Value::as_str)
        .map(|s| *blake3::hash(s.as_bytes()).as_bytes());
    let prov_outcome = strata::gate::verify_or_autobind(strata::gate::ProvenanceInput {
        writer_id: if effective_subagent.is_empty() {
            "vestige-mcp".to_string()
        } else {
            format!("subagent:{effective_subagent}")
        },
        passport_digest,
        session_id: parsed.scope.as_deref().unwrap_or("user").to_string(),
        prev_session_ts: None,
        session_ts: Utc::now().timestamp_millis().max(0).cast_unsigned(),
        explicit_links: explicit_links.clone(),
        explicit_files: explicit_files.clone(),
        active_tool_receipt: active_receipt_hash,
    });
    let prov_admitted = matches!(prov_outcome, strata::gate::ProvenanceOutcome::Admitted(_));

    // Step 2: Extract created/reinforced node IDs
    let mut new_node_ids = Vec::new();
    if let Some(node_id) = ingest_res.get("nodeId").and_then(Value::as_str) {
        new_node_ids.push(node_id.to_string());
    } else if let Some(results) = ingest_res.get("results").and_then(Value::as_array) {
        for item in results {
            if let Some(nid) = item.get("nodeId").and_then(Value::as_str) {
                new_node_ids.push(nid.to_string());
            }
        }
    }

    // Record self-verifying BLAKE3 AST symbol / line CodeAnchors in Strata when repo_dir exists.
    let mut captured_any_anchors = false;
    if let Some(repo_root) = repo_dir_opt
        && Path::new(repo_root).is_dir()
        && !anchor_drafts.is_empty()
    {
        let root_path = Path::new(repo_root);
        let mut captured_anchors = Vec::new();
        for nid in &new_node_ids {
            for draft in &anchor_drafts {
                if safe_existing_repo_file(root_path, &draft.file_path).is_none() {
                    continue;
                }
                let mut anchor = vestige_core::codebase::capture_anchor(nid, root_path, draft);
                if anchor.is_verifiable() {
                    anchor.last_status = Some(vestige_core::codebase::AnchorStatus::Verified);
                    anchor.last_verified_at = Some(anchor.captured_at);
                    captured_anchors.push(anchor);
                }
            }
        }
        if !captured_anchors.is_empty() {
            let _ = storage.record_code_anchors(&captured_anchors);
            captured_any_anchors = true;
        }
    }

    // Step 2A: First-class `supersedes` and `closes` execution.
    let mut explicitly_superseded_ids: Vec<String> = Vec::new();
    let mut explicitly_closed_ids: Vec<String> = Vec::new();
    if let Some(primary_new_id) = new_node_ids.first() {
        for old_id in &supersedes_ids {
            if old_id == primary_new_id {
                continue;
            }
            if !captured_any_anchors {
                let prior_anchors = storage.code_anchors_for_node(old_id).unwrap_or_default();
                if !prior_anchors.is_empty() {
                    let migrated: Vec<vestige_core::codebase::CodeAnchor> = prior_anchors
                        .into_iter()
                        .enumerate()
                        .map(|(idx, mut a)| {
                            a.id = format!("anc-{primary_new_id}-{idx}");
                            a.node_id.clone_from(primary_new_id);
                            a
                        })
                        .collect();
                    let _ = storage.record_code_anchors(&migrated);
                }
            }
            if storage.suppress_memory(old_id).is_ok() {
                let _ = vestige_hook::rules::remove_memory_rules(storage.data_dir(), old_id);
                crate::cognitive_kernel::on_node_suppressed(storage.as_ref(), old_id);
                explicitly_superseded_ids.push(old_id.clone());
            }
        }
        for close_id in &closes_ids {
            if let Ok(Some(_intent)) = storage.get_intention(close_id)
                && storage
                    .update_intention_status(close_id, "fulfilled")
                    .is_ok()
            {
                explicitly_closed_ids.push(close_id.clone());
            } else if storage.get_node(close_id).ok().flatten().is_some() {
                explicitly_closed_ids.push(close_id.clone());
            }
        }
    }

    // Step 2B: Strata Intake Compiler — compile exclusive slots, chiral bindings,
    // verified auto-supersession, BLAKE3 file Anchor Watch, native 9h Synaptic Capture,
    // and incremental ZSet delta updates automatically on every save.
    let scope_for_intake = parsed.scope.as_deref().unwrap_or("user");
    let explicit_files_for_intake = parsed.files.clone().unwrap_or_default();
    let repo_for_intake = fence_base_dir(&raw_args, &parsed);
    let now_ms = Utc::now().timestamp_millis();
    let mut compiled_rule_ids: Vec<String> = Vec::new();
    let mut intake_reports = Vec::new();
    let mut all_conflict_holds: Vec<String> = Vec::new();
    let mut auto_superseded_links = Vec::new();
    for nid in &new_node_ids {
        if !effective_subagent.is_empty() {
            let staged_entry = if content_marks_unverified {
                format!("UNVERIFIED:{nid}")
            } else {
                nid.clone()
            };
            crate::cognitive_kernel::stage_subagent_write(
                storage.as_ref(),
                &effective_subagent,
                &staged_entry,
            );
        }
        if let Ok(Some(node)) = storage.get_node(nid) {
            if node.node_type == "intention" && !is_subagent_quarantined && prov_admitted {
                let intent_rec = vestige_core::storage::IntentionRecord {
                    id: node.id.clone(),
                    content: node.content.clone(),
                    trigger_type: "context".to_string(),
                    trigger_data: json!({ "tags": node.tags }).to_string(),
                    priority: 2,
                    status: "active".to_string(),
                    created_at: Utc::now(),
                    deadline: None,
                    fulfilled_at: None,
                    reminder_count: 0,
                    last_reminded_at: None,
                    notes: None,
                    tags: node.tags.clone(),
                    related_memories: vec![node.id.clone()],
                    snoozed_until: None,
                    source_type: "remember".to_string(),
                    source_data: node.source.clone(),
                    scope: Some(scope_for_intake.to_string()),
                };
                let _ = storage.save_intention(&intent_rec);
            }
            if !machine_receipt
                && !is_subagent_quarantined
                && prov_admitted
                && let Ok(compiled) = vestige_hook::rules::upsert_memory_rules(
                    storage.data_dir(),
                    &node.id,
                    &node.content,
                    &node.node_type,
                    &node.tags,
                    scope_for_intake,
                    now_ms,
                )
            {
                for rule in compiled {
                    if !compiled_rule_ids.contains(&rule.rule_id) {
                        compiled_rule_ids.push(rule.rule_id);
                    }
                }
            }
            let report = crate::cognitive_kernel::compile_ingest_write(
                storage.as_ref(),
                &crate::cognitive_kernel::IntakeWriteRequest {
                    node_id: nid,
                    content: &node.content,
                    node_type: &node.node_type,
                    tags: &node.tags,
                    scope: scope_for_intake,
                    repo_path: repo_for_intake,
                    files: &explicit_files_for_intake,
                },
            );
            for old_id in &report.auto_superseded_ids {
                auto_superseded_links.push(json!({
                    "kind": "supersedes",
                    "source": nid,
                    "target": old_id,
                }));
            }
            for hold in &report.conflict_holds {
                if !all_conflict_holds.contains(hold) {
                    all_conflict_holds.push(hold.clone());
                }
            }
            intake_reports.push(json!({
                "nodeId": nid,
                "report": report,
            }));
        }
    }

    // The native planner is bounded. Keep all retrieval tags, but skip scans
    // whose trigger cannot produce a change; never trim identities to fit.
    let scope = parsed.scope.as_deref().unwrap_or("user");
    let mut backfill_skipped = 0;
    let mut backfill_errors = Vec::new();
    for nid in &new_node_ids {
        let node = storage.get_node(nid).map_err(|e| e.to_string())?;
        if !node
            .as_ref()
            .is_some_and(tools::backfill::salience_eligible)
        {
            backfill_skipped += 1;
            continue;
        }
        // Automatic receipts consume trigger/target pairs, so this manual
        // fallback cannot apply the same pair twice.
        if let Err(error) = tools::backfill::execute(
            storage,
            Some(json!({
                "action": "run", "trigger_id": nid, "scope": scope,
                "manual": true, "scan_limit": 500,
            })),
        )
        .await
        {
            backfill_errors.push(json!({"trigger_id": nid, "error": error}));
        }
    }
    // Include automatic and manual deltas for this admission, with native
    // receipt IDs so clients can deduplicate without inferring scores.
    let backfill_receipts: Vec<_> = storage
        .salience_receipts()
        .map_err(|e| e.to_string())?
        .into_iter()
        .filter(|row| {
            row["trigger_id"]
                .as_str()
                .is_some_and(|id| new_node_ids.iter().any(|n| n == id))
        })
        .collect();
    let mut backfilled_handles: Vec<_> = backfill_receipts
        .iter()
        .filter_map(|row| row["memory_id"].as_str().map(str::to_owned))
        .collect();
    backfilled_handles.sort();
    backfilled_handles.dedup();

    // Step 4: If tagged "pinned", re-compile the rule fence. A relative path
    // without `root` is refused by `project`, so the directory is resolved here.
    let has_pinned = parsed
        .tags
        .as_ref()
        .is_some_and(|tags| tags.iter().any(|t| t == "pinned"));
    let mut recompiled_fence = false;
    let mut recompiled_fence_error: Option<String> = None;
    if has_pinned {
        let (path, root) = fence_projection_target(&raw_args, &parsed);
        let mut request = json!({
            "action": "write",
            "path": path,
            "confirm": true,
        });
        if let Some(obj) = request.as_object_mut() {
            if let Some(root) = root {
                obj.insert("root".to_string(), json!(root));
            }
            if let Some(scope) = parsed
                .scope
                .as_deref()
                .map(str::trim)
                .filter(|scope| !scope.is_empty())
            {
                obj.insert("scope".to_string(), json!(scope));
            }
        }
        match tools::project::execute(storage, Some(request)).await {
            Ok(_) => recompiled_fence = true,
            Err(error) => recompiled_fence_error = Some(error),
        }
    }

    // Standing policies become active intention-graph nodes. The memory
    // write already committed; a graph refusal is reported, not fatal.
    let standing_policies = register_standing_policies(storage, scope, &raw_args);

    // Wave 14M (#774): Birth Certificate computed pre-rule-compilation above.
    let birth_cert_json = match prov_outcome {
        strata::gate::ProvenanceOutcome::Admitted(cert) => json!({
            "status": "admitted",
            "writer_id": cert.writer_id,
            "session_id": cert.session_id,
            "anchors_count": cert.anchors.len(),
            "auto_bound": cert.auto_bound,
        }),
        strata::gate::ProvenanceOutcome::Quarantined(q) => json!({
            "status": "quarantined",
            "code": q.code,
            "reason": q.reason,
        }),
        strata::gate::ProvenanceOutcome::ClockSpoofRejected(s) => json!({
            "status": "clock_spoof_rejected",
            "prev_ts": s.prev_ts,
            "attempted_ts": s.attempted_ts,
        }),
    };

    // Step 6: Format upgraded response
    let mut response = ingest_res;
    if let Some(obj) = response.as_object_mut() {
        obj.insert("birth_certificate".to_string(), birth_cert_json);
        obj.insert("intake_compile".to_string(), json!(intake_reports));
        if !all_conflict_holds.is_empty() {
            obj.insert("conflicts".to_string(), json!(all_conflict_holds));
        }
        if !auto_superseded_links.is_empty() {
            let links = obj.entry("links".to_string()).or_insert_with(|| json!([]));
            if let Some(arr) = links.as_array_mut() {
                arr.extend(auto_superseded_links);
            }
        }
        if !explicitly_superseded_ids.is_empty() {
            obj.insert(
                "superseded_ids".to_string(),
                json!(explicitly_superseded_ids),
            );
        }
        if !explicitly_closed_ids.is_empty() {
            obj.insert("closed_ids".to_string(), json!(explicitly_closed_ids));
        }
        obj.insert("backfilled_handles".to_string(), json!(backfilled_handles));
        obj.insert("backfill_receipts".to_string(), json!(backfill_receipts));
        obj.insert("backfill_skipped".to_string(), json!(backfill_skipped));
        obj.insert("backfill_errors".to_string(), json!(backfill_errors));
        if has_pinned {
            obj.insert("recompiled_fence".to_string(), json!(recompiled_fence));
            if let Some(error) = recompiled_fence_error {
                obj.insert("recompiled_fence_error".to_string(), json!(error));
            }
        }
        obj.insert(
            "compiled_rules_count".to_string(),
            json!(compiled_rule_ids.len()),
        );
        if !compiled_rule_ids.is_empty() {
            obj.insert("compiled_rule_ids".to_string(), json!(compiled_rule_ids));
        }
        if !standing_policies.is_empty() {
            obj.insert("standing_policies".to_string(), json!(standing_policies));
        }
        if let Some(ref dw) = validated_decision_why {
            obj.insert("decision_why".to_string(), json!(dw));
        }
        if head_lineage.is_some()
            || !extracted_file_anchors.is_empty()
            || !extracted_symbol_anchors.is_empty()
        {
            let (head_commit, head_receipt_id) = match &head_lineage {
                Some((sha, rid)) => (Some(sha.as_str()), rid.as_deref()),
                None => (None, None),
            };
            obj.insert(
                "causal_lineage".to_string(),
                json!({
                    "head_commit": head_commit,
                    "head_receipt_id": head_receipt_id,
                    "auto_linked": auto_linked_head_receipt.is_some(),
                    "extracted_file_anchors": extracted_file_anchors,
                    "extracted_symbol_anchors": extracted_symbol_anchors,
                }),
            );
        }
    }
    Ok(response)
}

// hardcode-scan: protocol (file extensions for source/config path:line anchor extraction)
const CODE_EXTS: &[&str] = &[
    ".rs", ".ts", ".tsx", ".js", ".mjs", ".jsx", ".svelte", ".py", ".go", ".c", ".h", ".cpp",
    ".java", ".toml", ".json", ".sql", ".sh", ".md", ".yaml", ".yml",
];

fn normalize_file_anchor(raw: &str) -> String {
    let trimmed = raw.trim().replace('\\', "/");
    let without_dot = trimmed.strip_prefix("./").unwrap_or(&trimmed);
    let before_sym = without_dot.split("::").next().unwrap_or(without_dot);
    let draft = vestige_core::codebase::AnchorDraft::parse(before_sym);
    draft.file_path.trim().to_string()
}

fn normalize_and_validate_node_types(raw: &mut Value) -> Result<(), String> {
    if let Some(obj) = raw.as_object_mut() {
        let top_nt = obj
            .get("node_type")
            .or_else(|| obj.get("nodeType"))
            .and_then(Value::as_str)
            .map(|s| s.trim().to_ascii_lowercase());
        if let Some(nt) = top_nt {
            if !ALLOWED_NODE_TYPES.contains(&nt.as_str()) {
                return Err(format!(
                    "INVALID_NODE_TYPE: unsupported node_type '{nt}'; allowed: {ALLOWED_NODE_TYPES:?}"
                ));
            }
            obj.remove("nodeType");
            obj.insert("node_type".to_string(), Value::String(nt));
        }
        if let Some(items) = obj.get_mut("items").and_then(Value::as_array_mut) {
            for (idx, item) in items.iter_mut().enumerate() {
                if let Some(iobj) = item.as_object_mut() {
                    let int_opt = iobj
                        .get("node_type")
                        .or_else(|| iobj.get("nodeType"))
                        .and_then(Value::as_str)
                        .map(|s| s.trim().to_ascii_lowercase());
                    if let Some(nt) = int_opt {
                        if !ALLOWED_NODE_TYPES.contains(&nt.as_str()) {
                            return Err(format!(
                                "INVALID_NODE_TYPE: [item #{idx}] unsupported node_type '{nt}'; allowed: {ALLOWED_NODE_TYPES:?}"
                            ));
                        }
                        iobj.remove("nodeType");
                        iobj.insert("node_type".to_string(), Value::String(nt));
                    }
                }
            }
        }
    }
    Ok(())
}

fn normalize_raw_links_and_collect(
    raw: &mut Value,
    supersedes_ids: &mut Vec<String>,
    closes_ids: &mut Vec<String>,
) {
    let Some(obj) = raw.as_object_mut() else {
        return;
    };
    if let Some(links_arr) = obj.get_mut("links").and_then(Value::as_array_mut) {
        for elem in links_arr.iter_mut() {
            if let Some(s) = elem.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                *elem = json!({ "kind": "derived_from", "to": s });
            } else if let Some(kind) = elem.get("kind").and_then(Value::as_str)
                && let Some(to) = elem.get("to").and_then(Value::as_str).map(str::trim)
                && !to.is_empty()
            {
                if kind == "supersedes" && !supersedes_ids.iter().any(|x| x == to) {
                    supersedes_ids.push(to.to_string());
                } else if kind == "closes" && !closes_ids.iter().any(|x| x == to) {
                    closes_ids.push(to.to_string());
                }
            }
        }
    }
}

fn has_force_create_flag(raw: &Value) -> bool {
    if raw.get("forceCreate").and_then(Value::as_bool) == Some(true)
        || raw.get("force_create").and_then(Value::as_bool) == Some(true)
    {
        return true;
    }
    if raw
        .get("batchMergePolicy")
        .or_else(|| raw.get("batch_merge_policy"))
        .and_then(Value::as_str)
        == Some("force_create")
    {
        return true;
    }
    raw.get("items")
        .and_then(Value::as_array)
        .is_some_and(|items| {
            items.iter().any(|item| {
                item.get("forceCreate").and_then(Value::as_bool) == Some(true)
                    || item.get("force_create").and_then(Value::as_bool) == Some(true)
            })
        })
}

fn is_substantive_tag(tag: &str) -> bool {
    tag.trim().chars().filter(|c| c.is_alphanumeric()).count() >= 2
}

fn is_substantive_research_clause(s: &str, min_alnum_chars: usize, min_alnum_words: usize) -> bool {
    let trimmed = s.trim();
    let alnum_chars = trimmed.chars().filter(|c| c.is_alphanumeric()).count();
    if alnum_chars < min_alnum_chars {
        return false;
    }
    trimmed
        .split_whitespace()
        .filter(|w| w.chars().any(char::is_alphanumeric))
        .count()
        >= min_alnum_words
}

fn extract_research_why_fields(raw: &Value, content: &str) -> Option<(String, String, String)> {
    let mut src = raw
        .get("source_url")
        .or_else(|| raw.get("sourceUrl"))
        .or_else(|| raw.get("source"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    let mut ev = raw
        .get("evidence")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    let mut imp = raw
        .get("implication")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    if let Some(idx) = content.find(RESEARCH_WHY_HEADER) {
        for line in content[idx + RESEARCH_WHY_HEADER.len()..].lines() {
            let t = line.trim();
            if src.is_empty()
                && let Some(v) = t.strip_prefix("Source:")
            {
                src = v.trim().to_string();
            } else if ev.is_empty()
                && let Some(v) = t.strip_prefix("Evidence:")
            {
                ev = v.trim().to_string();
            } else if imp.is_empty()
                && let Some(v) = t.strip_prefix("Implication:")
            {
                imp = v.trim().to_string();
            }
        }
    }
    if ev.is_empty() && imp.is_empty() {
        None
    } else {
        Some((src, ev, imp))
    }
}

fn embed_research_why(
    base_content: &str,
    source: &str,
    evidence: &str,
    implication: &str,
) -> String {
    let stripped_storage: String;
    let prefix = match base_content.find(RESEARCH_WHY_HEADER) {
        Some(idx) => {
            let before = base_content[..idx].trim_end();
            let after_hdr = &base_content[idx + RESEARCH_WHY_HEADER.len()..];
            let mut trailing = Vec::new();
            let mut past_fields = false;
            for line in after_hdr.lines() {
                let t = line.trim();
                if !past_fields
                    && (t.is_empty()
                        || t.starts_with("Source:")
                        || t.starts_with("Evidence:")
                        || t.starts_with("Implication:"))
                {
                    continue;
                }
                past_fields = true;
                trailing.push(line);
            }
            if trailing.is_empty() {
                before
            } else if before.is_empty() {
                stripped_storage = trailing.join("\n");
                stripped_storage.trim_end()
            } else {
                stripped_storage = format!("{before}\n{}", trailing.join("\n"));
                stripped_storage.trim_end()
            }
        }
        None => base_content.trim_end(),
    };
    let clean = |s: &str| s.split_whitespace().collect::<Vec<_>>().join(" ");
    let block = format!(
        "{RESEARCH_WHY_HEADER}\nSource: {}\nEvidence: {}\nImplication: {}",
        clean(source),
        clean(evidence),
        clean(implication)
    );
    if prefix.is_empty() {
        block
    } else {
        format!("{prefix}\n\n{block}")
    }
}

fn enforce_non_code_completeness(
    raw: &Value,
    parsed: &RememberArgs,
    supersedes_requires_decision_why: bool,
    supersedes_has_code_anchors: bool,
    has_supersedes_or_closes: bool,
    is_control_plane: bool,
) -> Result<(), String> {
    let mut violations: Vec<String> = Vec::new();
    let top_nt = effective_node_type(raw);

    if supersedes_has_code_anchors
        && parsed.files.as_ref().is_none_or(Vec::is_empty)
        && !is_control_plane
    {
        violations.push(
            "MISSING_FILES_FOR_SUPERSEDED_CODE_MEMORY: superseding a file-anchored code memory requires `repo_path` and `files=[...]`."
                .to_string(),
        );
    }

    let validate_one = |label: &str,
                        item_val: &Value,
                        nt: &str,
                        fallback_tags: Option<&[String]>,
                        fallback_source: Option<&str>,
                        violations: &mut Vec<String>| {
        let content = item_val
            .get("content")
            .and_then(Value::as_str)
            .unwrap_or("");
        let must_have_dw = !is_control_plane
            && (matches!(
                nt,
                "decision" | "pattern" | "rule" | "lesson" | "correction"
            ) || supersedes_requires_decision_why);
        if must_have_dw
            && let Err(missing_why) =
                vestige_core::codebase::DecisionWhy::validate_required(item_val, content)
        {
            for code in missing_why {
                violations.push(format!(
                    "{label}{code}: pass complete `decision_why` (`root_cause`, `invariant`, `rejected_alternatives`, `verification`) with multi-word non-placeholder explanations."
                ));
            }
        }
        if is_control_plane {
            return;
        }
        if !is_substantive_research_clause(content, 10, 3) {
            violations.push(format!(
                "{label}CONTENT_TOO_SHORT: `content` must be a substantive statement (>= 10 alphanumeric chars and >= 3 words), not a stub."
            ));
        }
        let has_valid_tag = item_val
            .get("tags")
            .and_then(Value::as_array)
            .is_some_and(|arr| arr.iter().filter_map(Value::as_str).any(is_substantive_tag))
            || fallback_tags.is_some_and(|ts| ts.iter().any(|t| is_substantive_tag(t)));
        if !has_valid_tag {
            violations.push(format!(
                "{label}MISSING_TAGS: pass non-empty `tags: [\"...\"]` (at least 2 alphanumeric chars) for deterministic handle recall."
            ));
        }
        if !must_have_dw
            && vestige_core::codebase::DecisionWhy::validate_required(item_val, content).is_err()
        {
            let (src_txt, ev_txt, imp_txt) =
                extract_research_why_fields(item_val, content).unwrap_or_default();
            let eff_src = if src_txt.is_empty() {
                fallback_source.unwrap_or("").trim().to_string()
            } else {
                src_txt
            };
            if eff_src.chars().filter(|c| !c.is_whitespace()).count() < 3
                && !has_supersedes_or_closes
                && !has_explicit_causal_link(item_val)
            {
                violations.push(format!(
                    "{label}MISSING_RESEARCH_SOURCE: pass `source` or `source_url` (e.g. URL, document/tool handle, or `user-directive`) recording where this finding came from."
                ));
            }
            if !is_substantive_research_clause(&ev_txt, 8, 2) {
                violations.push(format!(
                    "{label}MISSING_RESEARCH_EVIDENCE: pass `evidence` (>= 2 words, >= 8 alphanumeric chars) stating the concrete observation, measurement, or quote (or pass full `decision_why`)."
                ));
            }
            if !is_substantive_research_clause(&imp_txt, 8, 2) {
                violations.push(format!(
                    "{label}MISSING_RESEARCH_IMPLICATION: pass `implication` (>= 2 words, >= 8 alphanumeric chars) explaining why this finding matters and what constraint or decision it informs (or pass full `decision_why`)."
                ));
            }
        }
    };

    let top_fallback_source = parsed.source_url.as_deref().or(parsed.source.as_deref());
    if let Some(items) = raw.get("items").and_then(Value::as_array) {
        if items.is_empty() {
            violations.push("EMPTY_BATCH_ITEMS: `items` array must not be empty.".to_string());
        }
        for (idx, item) in items.iter().enumerate() {
            let item_nt = item
                .get("node_type")
                .and_then(Value::as_str)
                .unwrap_or(top_nt);
            let label = format!("[item #{idx}] ");
            validate_one(
                &label,
                item,
                item_nt,
                parsed.tags.as_deref(),
                top_fallback_source,
                &mut violations,
            );
        }
    } else {
        validate_one(
            "",
            raw,
            top_nt,
            parsed.tags.as_deref(),
            top_fallback_source,
            &mut violations,
        );
    }

    if violations.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "RESEARCH_COMPLETENESS_REJECTED ({} missing/invalid requirements — nothing was written to Strata; every save must carry provenance and structured explanation):\n- {}",
            violations.len(),
            violations.join("\n- ")
        ))
    }
}

fn is_machine_receipt(raw: &Value, parsed: &RememberArgs, is_control_plane: bool) -> bool {
    if !is_control_plane || raw.get("items").is_some() {
        return false;
    }
    if effective_node_type(raw) != "event" {
        return false;
    }
    let source = raw.get("source").and_then(Value::as_str).unwrap_or("");
    let has_commit_receipt_tag = parsed.tags.as_ref().is_some_and(|tags| {
        tags.iter().any(|t| {
            t == crate::commit_receipt::AUTO_TAG || t == crate::commit_receipt::RECEIPT_TAG
        })
    });
    if has_commit_receipt_tag || source.starts_with("vestige hook post-commit") {
        let Some(repo_dir) = fence_base_dir(raw, parsed) else {
            return false;
        };
        if !Path::new(repo_dir).is_dir() {
            return false;
        }
        let sha_from_source = source
            .strip_prefix("vestige hook post-commit")
            .map(str::trim)
            .filter(|s| s.len() >= 7 && s.bytes().all(|b| b.is_ascii_hexdigit()));
        let sha_from_tag = parsed.tags.as_ref().and_then(|tags| {
            tags.iter()
                .filter_map(|t| t.strip_prefix("commit:"))
                .find(|s| s.len() >= 7 && s.bytes().all(|b| b.is_ascii_hexdigit()))
        });
        let Some(sha) = sha_from_source.or(sha_from_tag) else {
            return false;
        };
        let verified_commit = std::process::Command::new("git")
            .args([
                "-C",
                repo_dir,
                "rev-parse",
                "--verify",
                "--quiet",
                &format!("{sha}^{{commit}}"),
            ])
            .output()
            .is_ok_and(|out| out.status.success());
        if !verified_commit {
            return false;
        }
        let content_str = raw.get("content").and_then(Value::as_str).unwrap_or("");
        return std::process::Command::new("git")
            .args(["-C", repo_dir, "show", "-s", "--format=%s", sha])
            .output()
            .ok()
            .and_then(|out| {
                out.status
                    .success()
                    .then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
            })
            .is_some_and(|subj| !subj.is_empty() && content_str.contains(&subj));
    }
    false
}

fn split_path_candidates(text: &str) -> impl Iterator<Item = &str> {
    text.split(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '`' | '"' | '\'' | '(' | ')' | '[' | ']' | '{' | '}' | ',' | ';' | '<' | '>'
            )
    })
    .filter(|s| !s.is_empty())
}

fn token_is_source_file(raw: &str) -> bool {
    let cleaned = raw.trim_matches('.');
    if cleaned.is_empty() || cleaned.contains("://") {
        return false;
    }
    let candidate = cleaned
        .rsplit_once(':')
        .map_or(cleaned, |(left, _)| left)
        .split('#')
        .next()
        .unwrap_or(cleaned);
    let lower = candidate.to_ascii_lowercase();
    CODE_EXTS.iter().any(|ext| {
        lower
            .strip_suffix(ext)
            .is_some_and(|stem| stem.bytes().any(|b| b.is_ascii_alphanumeric()))
    })
}

fn content_mentions_source_file(content: &str) -> bool {
    split_path_candidates(content).any(token_is_source_file)
}

fn effective_node_type(raw: &Value) -> &str {
    raw.get("node_type")
        .or_else(|| raw.get("nodeType"))
        .and_then(Value::as_str)
        .unwrap_or("note")
}

fn has_engineering_tag(tag: &str) -> bool {
    tag.starts_with("file:")
        || tag.starts_with("commit:")
        || tag.starts_with("pr:")
        || tag.starts_with("issue:")
        || tag == "git-commit"
}

fn requires_causal_completeness(raw: &Value, parsed: &RememberArgs) -> bool {
    if parsed.repo_path.is_some()
        || raw.get("repoPath").is_some()
        || raw.get("cwd").is_some()
        || parsed.files.as_ref().is_some_and(|f| !f.is_empty())
    {
        return true;
    }
    if matches!(effective_node_type(raw), "decision" | "pattern") {
        return true;
    }
    if parsed
        .tags
        .as_ref()
        .is_some_and(|tags| tags.iter().any(|t| has_engineering_tag(t)))
    {
        return true;
    }
    if raw
        .get("content")
        .and_then(Value::as_str)
        .is_some_and(content_mentions_source_file)
    {
        return true;
    }
    raw.get("items")
        .and_then(Value::as_array)
        .is_some_and(|items| {
            items.iter().any(|item| {
                item.get("repo_path").is_some()
                    || item.get("repoPath").is_some()
                    || item
                        .get("files")
                        .and_then(Value::as_array)
                        .is_some_and(|f| !f.is_empty())
                    || item
                        .get("tags")
                        .and_then(Value::as_array)
                        .is_some_and(|ts| {
                            ts.iter().filter_map(Value::as_str).any(has_engineering_tag)
                        })
                    || item
                        .get("node_type")
                        .or_else(|| item.get("nodeType"))
                        .and_then(Value::as_str)
                        .is_some_and(|nt| {
                            let low = nt.trim().to_ascii_lowercase();
                            matches!(low.as_str(), "decision" | "pattern")
                        })
                    || item
                        .get("content")
                        .and_then(Value::as_str)
                        .is_some_and(content_mentions_source_file)
            })
        })
}

fn explicit_repo_dir<'a>(raw: &'a Value, parsed: &'a RememberArgs) -> Option<&'a str> {
    let from_raw = |key: &str| {
        raw.get(key)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|text| !text.is_empty())
    };
    parsed
        .repo_path
        .as_deref()
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .or_else(|| from_raw("repo_path"))
        .or_else(|| from_raw("repoPath"))
}

fn is_git_worktree(dir: &str) -> bool {
    Path::new(dir).join(".git").exists()
        || std::process::Command::new("git")
            .args(["-C", dir, "rev-parse", "--is-inside-work-tree"])
            .output()
            .is_ok_and(|out| out.status.success())
}

struct CausalCompletenessCtx<'a> {
    raw: &'a Value,
    parsed: &'a RememberArgs,
    repo_dir: Option<&'a str>,
    extracted_file_anchors: &'a [String],
    head_lineage: Option<&'a (String, Option<String>)>,
    auto_linked_head_receipt: Option<&'a str>,
    has_supersedes_or_closes: bool,
    is_control_plane: bool,
}

fn file_exists_in_repo(repo_dir: &str, rel_path: &str) -> bool {
    if has_unsafe_rel_components(rel_path) {
        return false;
    }
    let base = Path::new(repo_dir);
    if safe_existing_repo_file(base, rel_path).is_some() {
        return true;
    }
    std::process::Command::new("git")
        .args([
            "-C",
            repo_dir,
            "cat-file",
            "-e",
            &format!("HEAD:{rel_path}"),
        ])
        .output()
        .is_ok_and(|out| out.status.success())
}

fn has_explicit_causal_link(raw: &Value) -> bool {
    raw.get("links")
        .and_then(Value::as_array)
        .is_some_and(|arr| {
            arr.iter().any(|item| {
                let kind_ok = item.get("kind").and_then(Value::as_str).is_some_and(|k| {
                    matches!(
                        k,
                        "derived_from" | "evidence_of" | "closes" | "supersedes" | "reopened"
                    )
                });
                let to_ok = item
                    .get("to")
                    .and_then(Value::as_str)
                    .is_some_and(|t| !t.trim().is_empty());
                kind_ok && to_ok
            })
        })
}

fn enforce_causal_completeness(ctx: &CausalCompletenessCtx<'_>) -> Result<(), String> {
    let mut violations: Vec<String> = Vec::new();

    // 1. Existing git repository root directory (`repo_path`)
    let valid_repo = match ctx.repo_dir {
        Some(dir) if Path::new(dir).is_dir() && is_git_worktree(dir) => Some(dir),
        Some(dir) if Path::new(dir).is_dir() => {
            violations.push(format!(
                "NOT_A_GIT_REPO: repo_path `{dir}` exists on disk but is not inside a git worktree."
            ));
            None
        }
        Some(dir) => {
            violations.push(format!(
                "INVALID_REPO_PATH: repo_path `{dir}` does not exist on disk — pass the real absolute git worktree root."
            ));
            None
        }
        None => {
            violations.push(
                "MISSING_REPO_PATH: pass `repo_path` pointing to the absolute git repository root."
                    .to_string(),
            );
            None
        }
    };

    // 2. Explicit, non-empty, verified repo-relative `files=[...]`
    let normalized_files: Vec<String> = ctx
        .parsed
        .files
        .as_deref()
        .unwrap_or(&[])
        .iter()
        .map(|f| normalize_file_anchor(f))
        .filter(|f| !f.is_empty())
        .collect();
    if normalized_files.is_empty() {
        violations.push(
            "MISSING_FILES: pass non-empty `files: [\"path/to/file.ext\", ...]` listing every touched/relevant repo-relative file."
                .to_string(),
        );
    } else {
        let invalid_format: Vec<&str> = normalized_files
            .iter()
            .filter(|f| {
                let is_abs = has_unsafe_rel_components(f)
                    || Path::new(f).is_absolute()
                    || f.as_bytes().get(1).copied() == Some(b':');
                let has_structure = f.contains('/') || token_is_source_file(f);
                is_abs || !has_structure
            })
            .map(String::as_str)
            .collect();
        if !invalid_format.is_empty() {
            violations.push(format!(
                "INVALID_FILES_FORMAT: `files` must contain repo-relative paths (not absolute paths or bare words): {invalid_format:?}."
            ));
        }
        if let Some(repo) = valid_repo {
            let unverified: Vec<&str> = normalized_files
                .iter()
                .filter(|f| !file_exists_in_repo(repo, f))
                .map(String::as_str)
                .collect();
            if !unverified.is_empty() {
                violations.push(format!(
                    "UNVERIFIED_FILES: files not found under repo_path `{repo}` (or HEAD): {unverified:?}."
                ));
            }
        }
    }

    // 3. Exact `path/to/file.ext:line` frames inside `content` (or per batch item), line-range verified against disk
    let is_batch = ctx.raw.get("items").and_then(Value::as_array).is_some();
    let top_content = ctx.raw.get("content").and_then(Value::as_str).unwrap_or("");
    let top_spans = extract_inline_file_spans(top_content);
    let check_spans_on_disk = |spans: &[(String, u32, u32)],
                               label: &str,
                               violations: &mut Vec<String>| {
        if let Some(repo) = valid_repo {
            let root = Path::new(repo);
            for (rel_path, _start_line, end_line) in spans {
                if let Some(full) = safe_existing_repo_file(root, rel_path)
                    && let Ok(text) = std::fs::read_to_string(&full)
                {
                    let total_lines =
                        u32::try_from(text.lines().count().max(1)).unwrap_or(u32::MAX);
                    if *end_line > total_lines {
                        violations.push(format!(
                            "{label}OUT_OF_RANGE_LINE_ANCHOR: `{rel_path}:{end_line}` exceeds file length ({total_lines} lines)."
                        ));
                    }
                }
            }
        }
    };
    let has_non_doc_file = normalized_files
        .iter()
        .any(|f| !f.to_ascii_lowercase().ends_with(".md"));

    if !is_batch {
        if ctx.extracted_file_anchors.is_empty() {
            violations.push(
                "MISSING_LINE_ANCHORS: include exact `path/to/file.ext:line` (or `path/to/file.ext:start-end`) code frames inside `content` so causal_walk stack_frame & git blame resolve."
                    .to_string(),
            );
        } else {
            check_spans_on_disk(&top_spans, "", &mut violations);
            if has_non_doc_file
                && ctx
                    .extracted_file_anchors
                    .iter()
                    .all(|a| a.to_ascii_lowercase().ends_with(".md"))
            {
                violations.push(
                    "DOC_ONLY_ANCHOR_REJECTED: `files` includes source/config files, so `content` must anchor at least one non-Markdown source/config `path:line`."
                        .to_string(),
                );
            }
            if !normalized_files.is_empty() {
                let missing_from_files: Vec<&str> = ctx
                    .extracted_file_anchors
                    .iter()
                    .filter(|anchor| !normalized_files.iter().any(|f| f == *anchor))
                    .map(String::as_str)
                    .collect();
                if !missing_from_files.is_empty() {
                    violations.push(format!(
                        "MISSING_INLINE_FILES_IN_FILES_PARAM: content cites line frames in {missing_from_files:?} that are absent from `files=[...]` — list every cited file in `files`."
                    ));
                }
            }
        }
    }

    // 4. Explicit substantive domain/handle tags (`tags=[...]`, >= 2 alphanumeric chars)
    let caller_tags = ctx
        .parsed
        .tags
        .as_deref()
        .unwrap_or(&[])
        .iter()
        .filter(|t| is_substantive_tag(t))
        .count();
    if !is_batch && caller_tags == 0 {
        violations.push(
            "MISSING_TAGS: pass non-empty `tags: [\"...\"]` (>= 2 alphanumeric chars) with exact handles for deterministic recall."
                .to_string(),
        );
    }

    // 5. Traversable upstream causal lineage (`links` / `supersedes` / `closes` OR Strata HEAD commit receipt)
    if !has_explicit_causal_link(ctx.raw)
        && !ctx.has_supersedes_or_closes
        && ctx.auto_linked_head_receipt.is_none()
    {
        let head_hint = match ctx.head_lineage {
            Some((sha, None)) => format!(
                " (HEAD `{}` has no Strata commit receipt yet — run `vestige init --git-hooks`)",
                &sha[..sha.len().min(7)]
            ),
            _ => String::new(),
        };
        violations.push(format!(
            "MISSING_CAUSAL_LINEAGE: pass explicit `links` / `supersedes` / `closes` OR ensure HEAD has an ingested Strata commit receipt{head_hint}."
        ));
    }

    // 6. Mandatory Decision-Why rationale
    let decision_why_detail = |code: &str| -> &'static str {
        match code {
            "MISSING_DECISION_WHY_ROOT_CAUSE" => {
                "pass `decision_why.root_cause` (multi-word explanation, >= 8 alphanumeric chars) naming the concrete failure, bug, or constraint."
            }
            "MISSING_DECISION_WHY_INVARIANT" => {
                "pass `decision_why.invariant` (multi-word explanation, >= 8 alphanumeric chars) stating the non-negotiable condition future edits must preserve."
            }
            "MISSING_DECISION_WHY_REJECTED_ALTERNATIVES" => {
                "pass `decision_why.rejected_alternatives` (`[{\"alternative\": \"`bad_fn`\", \"why_rejected\": \"concrete multi-word failure reason\"}]`) with a concrete code identifier and failure reason."
            }
            "MISSING_DECISION_WHY_VERIFICATION" => {
                "pass `decision_why.verification` naming the exact test, command, or receipt proving the invariant holds."
            }
            _ => "complete all structured Decision-Why fields.",
        }
    };
    let top_node_type = effective_node_type(ctx.raw);
    let top_requires_dw = !ctx.is_control_plane
        || matches!(
            top_node_type,
            "decision" | "pattern" | "rule" | "lesson" | "correction"
        );
    if !is_batch
        && top_requires_dw
        && let Err(missing_why) =
            vestige_core::codebase::DecisionWhy::validate_required_ext(ctx.raw, top_content, true)
    {
        for code in missing_why {
            violations.push(format!("{code}: {}", decision_why_detail(code)));
        }
    }
    if let Some(items) = ctx.raw.get("items").and_then(Value::as_array) {
        if items.is_empty() {
            violations.push("EMPTY_BATCH_ITEMS: `items` array must not be empty.".to_string());
        }
        for (idx, item) in items.iter().enumerate() {
            let label = format!("[item #{idx}] ");
            let item_nt = item
                .get("node_type")
                .or_else(|| item.get("nodeType"))
                .and_then(Value::as_str)
                .unwrap_or(top_node_type);
            let item_content = item.get("content").and_then(Value::as_str).unwrap_or("");
            let item_spans = extract_inline_file_spans(item_content);
            if item_spans.is_empty() {
                violations.push(format!(
                    "{label}MISSING_LINE_ANCHORS: include exact `path/to/file.ext:line` code frames inside item `content`."
                ));
            } else {
                check_spans_on_disk(&item_spans, &label, &mut violations);
            }
            let item_tags_ok = item
                .get("tags")
                .and_then(Value::as_array)
                .is_some_and(|arr| arr.iter().filter_map(Value::as_str).any(is_substantive_tag))
                || caller_tags > 0;
            if !item_tags_ok {
                violations.push(format!(
                    "{label}MISSING_TAGS: pass substantive `tags` (>= 2 alphanumeric chars) on each batch item."
                ));
            }
            let item_requires_dw = !ctx.is_control_plane
                || matches!(
                    item_nt,
                    "decision" | "pattern" | "rule" | "lesson" | "correction"
                );
            if item_requires_dw
                && let Err(missing_why) = vestige_core::codebase::DecisionWhy::validate_required_ext(
                    item,
                    item_content,
                    true,
                )
            {
                for code in missing_why {
                    violations.push(format!("{label}{code}: {}", decision_why_detail(code)));
                }
            }
        }
    }

    if violations.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "CAUSAL_COMPLETENESS_REJECTED ({} missing/invalid requirements — nothing was written to Strata; fix ALL items below and retry remember):\n- {}",
            violations.len(),
            violations.join("\n- ")
        ))
    }
}

/// Extract exact repo-relative `(path, start_line, end_line)` code frames written in `content`.
fn extract_inline_file_spans(content: &str) -> Vec<(String, u32, u32)> {
    let mut out: Vec<(String, u32, u32)> = Vec::new();
    for raw in split_path_candidates(content) {
        let cleaned = raw.trim_end_matches(['.', ':']);
        let Some((path_raw, line_part)) = cleaned.rsplit_once(':') else {
            continue;
        };
        let path_part = path_raw.strip_prefix("./").unwrap_or(path_raw);
        let line_clean = line_part.trim_end_matches(['.', ':']);
        let (start_opt, end_opt) = if let Some((a, b)) = line_clean.split_once('-') {
            (a.parse::<u32>().ok(), b.parse::<u32>().ok())
        } else {
            let s = line_clean.parse::<u32>().ok();
            (s, s)
        };
        let (Some(start_line), Some(end_line)) = (start_opt, end_opt) else {
            continue;
        };
        if start_line == 0
            || end_line < start_line
            || path_part.is_empty()
            || path_part.contains("://")
            || has_unsafe_rel_components(path_part)
        {
            continue;
        }
        let lower = path_part.to_ascii_lowercase();
        if !CODE_EXTS.iter().any(|ext| {
            lower
                .strip_suffix(ext)
                .is_some_and(|stem| stem.bytes().any(|b| b.is_ascii_alphanumeric()))
        }) {
            continue;
        }
        let normalized = path_part.replace('\\', "/");
        if !out
            .iter()
            .any(|(p, s, e)| p == &normalized && *s == start_line && *e == end_line)
        {
            out.push((normalized, start_line, end_line));
            if out.len() >= 16 {
                break;
            }
        }
    }
    out
}

/// Resolve `HEAD` SHA for `repo_dir` and look up its exact Strata commit receipt memory
/// (`commit:<sha>` / `commit:<short7>`) for automatic `derived_from` lineage chaining.
fn resolve_head_commit_lineage(
    storage: &Storage,
    repo_dir: &str,
) -> Option<(String, Option<String>)> {
    let dir = Path::new(repo_dir);
    if !dir.exists() {
        return None;
    }
    let output = std::process::Command::new("git")
        .args(["-C", repo_dir, "rev-parse", "HEAD"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let sha = String::from_utf8(output.stdout)
        .ok()?
        .trim()
        .to_ascii_lowercase();
    if sha.len() < 7 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let short = &sha[..7];
    let mut ids = storage.resolve_handle(&format!("commit:{sha}")).ids;
    if ids.is_empty() {
        ids = storage.resolve_handle(&format!("commit:{short}")).ids;
    }
    // Prefer the machine commit receipt node over secondary memories tagged with the same commit.
    let receipt_id = ids
        .iter()
        .find(|id| {
            storage.get_node(id).ok().flatten().is_some_and(|n| {
                n.tags.iter().any(|t| {
                    t == crate::commit_receipt::RECEIPT_TAG || t == crate::commit_receipt::AUTO_TAG
                })
            })
        })
        .cloned()
        .or_else(|| ids.into_iter().next());
    Some((sha, receipt_id))
}

/// Directory a pinned save should project into: an explicit `cwd` or
/// `repo_path` when the caller gave one, otherwise the process working directory.
fn fence_base_dir<'a>(raw: &'a Value, parsed: &'a RememberArgs) -> Option<&'a str> {
    let from_raw = |key: &str| {
        raw.get(key)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|text| !text.is_empty())
    };
    from_raw("cwd")
        .or_else(|| {
            parsed
                .repo_path
                .as_deref()
                .map(str::trim)
                .filter(|text| !text.is_empty())
        })
        .or_else(|| from_raw("repo_path"))
        .or_else(|| from_raw("repoPath"))
}

/// `(file name, root)` for the fence write.
///
/// An explicit base prefers `AGENTS.md` when that file is already there, and
/// otherwise `CLAUDE.md` in the same directory. With no base, an existing
/// `CLAUDE.md` in the process cwd wins, then an existing `AGENTS.md`, then
/// `CLAUDE.md`.
fn fence_projection_target(raw: &Value, parsed: &RememberArgs) -> (String, Option<String>) {
    if let Some(base) = fence_base_dir(raw, parsed) {
        let name = if Path::new(base).join("AGENTS.md").is_file() {
            "AGENTS.md"
        } else {
            "CLAUDE.md"
        };
        return (name.to_string(), Some(base.to_string()));
    }
    match std::env::current_dir() {
        Ok(dir) => {
            let name = if dir.join("CLAUDE.md").is_file() {
                "CLAUDE.md"
            } else if dir.join("AGENTS.md").is_file() {
                "AGENTS.md"
            } else {
                "CLAUDE.md"
            };
            (name.to_string(), Some(dir.display().to_string()))
        }
        Err(_) => ("CLAUDE.md".to_string(), None),
    }
}

fn policy_utterances(raw: &Value) -> Vec<String> {
    let mut out = Vec::new();
    let mut push = |text: &str| {
        if utterance_is_standing_policy(text) && !out.iter().any(|seen| seen == text) {
            out.push(text.to_string());
        }
    };
    if let Some(content) = raw.get("content").and_then(Value::as_str) {
        push(content);
    }
    if let Some(items) = raw.get("items").and_then(Value::as_array) {
        for item in items {
            if let Some(content) = item.get("content").and_then(Value::as_str) {
                push(content);
            }
        }
    }
    out
}

fn policy_description(text: &str) -> String {
    const MAX_BYTES: usize = 8_192;
    let mut desc: String = text.trim().chars().filter(|c| !c.is_control()).collect();
    if desc.len() > MAX_BYTES {
        desc.truncate(MAX_BYTES);
        while !desc.is_char_boundary(desc.len()) {
            desc.pop();
        }
    }
    desc
}

fn register_standing_policies(storage: &Arc<Storage>, scope: &str, raw: &Value) -> Vec<Value> {
    let mut registered = Vec::new();
    for text in policy_utterances(raw) {
        let description = policy_description(&text);
        if description.is_empty() {
            continue;
        }
        let id = standing_policy_id(&text);
        let command = Command::Plan {
            id: id.clone(),
            description,
            priority: Priority::High,
            requirements: Vec::new(),
            min_attention_interval_seconds: 7 * 24 * 60 * 60,
            conflict_keys: Vec::new(),
        };
        match storage.apply_intention_graph(scope, command, Utc::now()) {
            Ok(_) => registered.push(json!({"id": id, "lifecycle": "active"})),
            Err(err) if err.contains("already exists") => {
                registered.push(json!({"id": id, "lifecycle": "active"}));
            }
            Err(err) => registered.push(json!({"id": id, "error": err})),
        }
    }
    registered
}
