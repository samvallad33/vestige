//! `remember` MCP tool — Single Gated Write & Inline Salience Backfill.

use chrono::Utc;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use std::path::{Component, Path, PathBuf};
use std::process::{Command as ProcessCommand, Stdio};
use std::sync::Arc;
use tokio::sync::Mutex;
use vestige_core::Storage;
use vestige_core::codebase::{
    AnchorDraft, AnchorStatus, CodeAnchor, DecisionWhy, HAS_DECISION_WHY_TAG, capture_anchor,
    symbol_handle, symbols_overlapping_lines,
};
use vestige_core::intention_graph::{Command, Priority};
use vestige_core::retrieval::{standing_policy_id, utterance_is_standing_policy};

use crate::cognitive::CognitiveEngine;
use crate::tools;

#[path = "remember_unified/causal.rs"]
mod causal;
#[path = "remember_unified/completeness.rs"]
mod completeness;
#[path = "remember_unified/lineage_policy.rs"]
mod lineage_policy;
#[path = "remember_unified/normalize.rs"]
mod normalize;
use causal::{
    CausalCompletenessCtx, effective_node_type, enforce_causal_completeness, explicit_repo_dir,
    has_explicit_causal_link, is_git_worktree, is_machine_receipt, requires_causal_completeness,
    split_path_candidates,
};
pub use completeness::*;
use lineage_policy::{
    extract_inline_file_spans, fence_base_dir, fence_projection_target, register_standing_policies,
    resolve_head_commit_lineage,
};
use normalize::{
    collect_context_only_lines, content_contains_rule_directive, embed_item_rationale,
    enforce_supersession_and_closure_authority, extract_string_tags,
    normalize_and_validate_node_types, normalize_file_anchor, normalize_raw_links_and_collect,
    validate_remember_rule_syntax,
};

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

const CODE_EXTS: &[&str] = &[
    ".rs", ".ts", ".tsx", ".js", ".mjs", ".jsx", ".svelte", ".py", ".go", ".c", ".h", ".cpp",
    ".java", ".toml", ".json", ".sql", ".sh", ".md", ".yaml", ".yml",
];

const RESEARCH_WHY_HEADER: &str = "[RESEARCH-WHY]";
const HAS_RESEARCH_WHY_TAG: &str = "has:research-why";

pub fn schema() -> Value {
    let mut schema = json!({
        "type": "object",
        "properties": {
            "action": {"type":"string", "enum":["save"], "default":"save"},
            "content": { "type": "string", "description": "Text of the memory or research finding to save. Only the owner makes rules: a RULE: line you save is a proposal and is not enforced until the owner approves it. Put rejected values in backticks inside decision_why.rejected_alternatives so Vestige enforces them." },
            "source": { "type": "string", "description": "Origin witness: URL, doc/tool source, or directive handle." },
            "source_url": { "type": "string", "description": "Canonical URL or URI of the external research source." },
            "evidence": { "type": "string", "description": "Mandatory for research saves without decision_why: concrete observation, measurement, or quote." },
            "implication": { "type": "string", "description": "Mandatory for research saves without decision_why: why this finding matters and what choice or constraint it drives." },
            "supersedes": { "type": "array", "items": { "type": "string" }, "description": "Existing memory IDs to atomically supersede and retire with this record." },
            "closes": { "type": "array", "items": { "type": "string" }, "description": "Open Operator stop, tangle, intention, or failure memory IDs closed by this verified record." },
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
            "node_type": { "type": "string", "default": "note", "description": "Kind of knowledge record (e.g. fact, pattern, decision, note, preference, rule, lesson, correction, event, intention)." },
            "tags": { "type": "array", "items": { "type": "string" }, "description": "Exact tag handles for retrieval (e.g. ['pinned', 'auth'])." },
            "repo_path": { "type": "string", "description": "Git repository path to anchor codebase memory." },
            "files": { "type": "array", "items": { "type": "string" }, "description": "Source file anchors (e.g. ['src/auth.rs#verify_token'])." },
            "symbols": { "type": "array", "items": { "type": "string" }, "description": "Optional symbol handles (e.g. ['src/auth.rs::verify_token'])." },
            "decision_why": { "type": "object", "description": "Mandatory for engineering decision/pattern saves: root_cause, invariant, rejected_alternatives ([{alternative, why_rejected}]), verification." },
            "root_cause": { "type": "string", "description": "Triggering failure or constraint." },
            "invariant": { "type": "string", "description": "Non-negotiable condition to preserve." },
            "rejected_alternatives": { "type": "array", "description": "Counterfactual options and concrete failure reasons." },
            "verification": { "type": "string", "description": "Test, command, or receipt proving invariant." },
            "allow_secrets": { "type": "boolean", "default": false, "description": "Override refusal for secret-shaped content." },
            "scope": { "type": "string", "default": "user", "description": "Project or user namespace." }
        }
    });
    let smart_schema = tools::smart_ingest::schema();
    if let Some(properties) = smart_schema.get("properties").and_then(Value::as_object)
        && let Some(target_props) = schema
            .pointer_mut("/properties")
            .and_then(Value::as_object_mut)
    {
        for (name, value) in properties {
            if !matches!(name.as_str(), "content" | "node_type" | "allowSecrets")
                && !target_props.contains_key(name)
            {
                target_props.insert(name.clone(), value.clone());
            }
        }
    }
    if let Some(item_properties) = smart_schema
        .pointer("/properties/items/items/properties")
        .and_then(Value::as_object)
        && let Some(target_item_props) = schema
            .pointer_mut("/properties/items/items/properties")
            .and_then(Value::as_object_mut)
    {
        for (name, value) in item_properties {
            if !target_item_props.contains_key(name) {
                target_item_props.insert(name.clone(), value.clone());
            }
        }
    }
    schema
}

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

fn push_unique<T: PartialEq>(vec: &mut Vec<T>, item: T) {
    if !vec.contains(&item) {
        vec.push(item);
    }
}

fn push_unique_capped<T: PartialEq>(vec: &mut Vec<T>, item: T, cap: usize) {
    if vec.len() < cap && !vec.contains(&item) {
        vec.push(item);
    }
}

fn ensure_json_tags<I, S>(obj: &mut Map<String, Value>, tags: I)
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let entry = obj.entry("tags".to_string()).or_insert_with(|| json!([]));
    if let Some(arr) = entry.as_array_mut() {
        for tag in tags {
            let t = tag.as_ref();
            if !arr.iter().any(|v| v.as_str() == Some(t)) {
                arr.push(json!(t));
            }
        }
    }
}

/// Tags every rule in an agent's save as a proposal: `RULE:` lines, `forbid:` tags and `rule`
/// records, at the top level and in batch items. The owner approves one with
/// `vestige approve-rule <id>`. Returns whether it tagged anything.
fn mark_agent_rules_as_proposals(payload: &mut Map<String, Value>) -> bool {
    fn text<'a>(obj: &'a Map<String, Value>, key: &str) -> Option<&'a str> {
        obj.get(key).and_then(Value::as_str)
    }
    fn node_type(obj: &Map<String, Value>) -> Option<&str> {
        text(obj, "node_type").or_else(|| text(obj, "nodeType"))
    }
    fn proposes_rule(content: &str, node_type: &str, tags: &[String]) -> bool {
        node_type.trim().eq_ignore_ascii_case("rule")
            || content_contains_rule_directive(content)
            || !vestige_hook::rules::compile_memory_to_rules(
                "proposal", content, node_type, tags, "user", 0,
            )
            .is_empty()
    }
    let top_tags = extract_string_tags(Some(&Value::Object(payload.clone())));
    let top_type = node_type(payload).unwrap_or("note").to_string();
    let mut tagged = false;
    if proposes_rule(text(payload, "content").unwrap_or(""), &top_type, &top_tags) {
        ensure_json_tags(payload, [vestige_hook::rules::PROPOSAL_TAG]);
        tagged = true;
    }
    for item in payload
        .get_mut("items")
        .and_then(Value::as_array_mut)
        .into_iter()
        .flatten()
    {
        let mut tags = top_tags.clone();
        for tag in extract_string_tags(Some(item)) {
            push_unique(&mut tags, tag);
        }
        if let Some(obj) = item.as_object_mut()
            && proposes_rule(
                text(obj, "content").unwrap_or(""),
                node_type(obj).unwrap_or(&top_type),
                &tags,
            )
        {
            ensure_json_tags(obj, [vestige_hook::rules::PROPOSAL_TAG]);
            tagged = true;
        }
    }
    tagged
}

fn ensure_json_link(
    obj: &mut Map<String, Value>,
    kind: &str,
    to: &str,
    match_any_kind: bool,
) -> bool {
    let entry = obj.entry("links".to_string()).or_insert_with(|| json!([]));
    let Some(arr) = entry.as_array_mut() else {
        return false;
    };
    let exists = arr.iter().any(|v| {
        if match_any_kind {
            v.as_str() == Some(to) || v.get("to").and_then(Value::as_str) == Some(to)
        } else {
            v.get("kind").and_then(Value::as_str) == Some(kind)
                && v.get("to").and_then(Value::as_str) == Some(to)
        }
    });
    if !exists && arr.len() < 16 {
        arr.push(json!({ "kind": kind, "to": to }));
        return true;
    }
    false
}

fn first_trimmed_str<'a>(val: &'a Value, keys: &[&str]) -> Option<&'a str> {
    keys.iter().find_map(|k| {
        val.get(*k)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
    })
}

fn trimmed_nonempty_list(list: Option<&Vec<String>>) -> Vec<String> {
    list.map_or_else(Vec::new, |items| {
        items
            .iter()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect()
    })
}

fn short_sha(sha: &str) -> &str {
    sha.get(..7).unwrap_or(sha)
}

fn requires_dw_node_type(nt: &str) -> bool {
    matches!(
        nt,
        "decision" | "pattern" | "rule" | "lesson" | "correction"
    )
}

fn has_code_ext(lower: &str) -> bool {
    CODE_EXTS.iter().any(|ext| {
        lower
            .strip_suffix(ext)
            .is_some_and(|stem| stem.bytes().any(|b| b.is_ascii_alphanumeric()))
    })
}

pub(crate) fn scan_value_for_concealed_unicode(val: &Value, path: &str) -> Result<(), String> {
    crate::unicode_firewall::scan_value_for_concealed_unicode(val, path)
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
            Component::ParentDir | Component::RootDir | Component::Prefix(_)
        )
    })
}

fn safe_existing_repo_file(repo_root: &Path, rel_path: &str) -> Option<PathBuf> {
    if has_unsafe_rel_components(rel_path) {
        return None;
    }
    let canon_root = std::fs::canonicalize(repo_root).ok()?;
    let canon_file = std::fs::canonicalize(repo_root.join(rel_path)).ok()?;
    (canon_file.starts_with(&canon_root) && canon_file.is_file()).then_some(canon_file)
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

    let is_preflight = raw_args
        .get("previewTagSuggestions")
        .or_else(|| raw_args.get("preview_tag_suggestions"))
        .and_then(Value::as_bool)
        == Some(true)
        || raw_args
            .get("items")
            .and_then(Value::as_array)
            .is_some_and(|items| {
                items.iter().any(|item| {
                    item.get("previewTagSuggestions")
                        .or_else(|| item.get("preview_tag_suggestions"))
                        .and_then(Value::as_bool)
                        == Some(true)
                })
            });
    if is_preflight && raw_args.get("items").is_some() {
        return Err("previewTagSuggestions is not supported with batch items".to_string());
    }

    scan_value_for_concealed_unicode(&raw_args, "")?;
    normalize_and_validate_node_types(&mut raw_args)?;

    let mut supersedes_ids = trimmed_nonempty_list(parsed.supersedes.as_ref());
    let mut closes_ids = trimmed_nonempty_list(parsed.closes.as_ref());
    normalize_raw_links_and_collect(&mut raw_args, &mut supersedes_ids, &mut closes_ids);

    let mut supersedes_requires_decision_why = false;
    let mut supersedes_has_code_anchors = false;
    let mut supersede_target_nodes = Vec::with_capacity(supersedes_ids.len());
    for old_id in &supersedes_ids {
        let old_node = storage
            .get_node(old_id)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| {
                format!("SUPERSESSION_TARGET_NOT_FOUND: memory '{old_id}' does not exist")
            })?;
        let old_nt = old_node.node_type.trim().to_ascii_lowercase();
        if requires_dw_node_type(&old_nt) || old_node.tags.iter().any(|t| t == HAS_DECISION_WHY_TAG)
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
        supersede_target_nodes.push(old_node);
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

    if !machine_receipt {
        validate_remember_rule_syntax(&raw_args)?;
    }

    // Reject reserved system/authority tags, attributes, and entities on public MCP
    // remember writes so an untrusted agent cannot self-mint waivers, human-git authority,
    // pinned/owner rules, or operator receipts (`smart_ingest::personal_metadata` folds
    // attributes/entities -> tags). `commit-receipt` / `commit-receipt-auto` are permitted
    // ONLY on top-level `event` writes that passed `is_machine_receipt`.
    crate::provenance::reject_reserved_provenance_claims_ext(
        &raw_args,
        machine_receipt,
        is_control_plane,
        is_preflight,
    )?;
    let mut extra_tags = Vec::new();
    let mut extracted_file_anchors = Vec::new();
    let mut extracted_symbol_anchors: Vec<String> = Vec::new();
    let mut anchor_drafts: Vec<AnchorDraft> = Vec::new();
    let repo_dir_opt = fence_base_dir(&raw_args, &parsed);

    if let Some(repo_dir) = repo_dir_opt
        && Path::new(repo_dir).is_dir()
        && is_git_worktree(repo_dir)
    {
        let mut cur = std::fs::canonicalize(repo_dir).unwrap_or_else(|_| PathBuf::from(repo_dir));
        let mut git_root = cur.clone();
        for _ in 0..32 {
            if cur.join(".git").exists() {
                git_root = cur;
                break;
            }
            let Some(parent) = cur.parent() else {
                break;
            };
            cur = parent.to_path_buf();
        }
        let mut norm_root = git_root.to_string_lossy().replace('\\', "/");
        if let Some(rest) = norm_root.strip_prefix("//?/") {
            norm_root = rest.to_string();
        }
        let clean_root = norm_root.trim_end_matches('/');
        if !clean_root.is_empty() {
            push_unique(&mut extra_tags, format!("git-root:{clean_root}"));
        }
    }

    if is_codebase && let Some(files) = &parsed.files {
        for f in files {
            let norm = normalize_file_anchor(f);
            if !norm.is_empty() {
                push_unique(&mut extra_tags, format!("file:{norm}"));
                let draft = AnchorDraft::parse(&f.replace('\\', "/"));
                if let Some(ref sym) = draft.symbol {
                    let sh = symbol_handle(&norm, sym);
                    push_unique(&mut extra_tags, sh.clone());
                    push_unique(&mut extracted_symbol_anchors, sh);
                }
                push_unique_capped(&mut anchor_drafts, draft, 24);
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
                symbol_handle(&normalize_file_anchor(file), sym.trim())
            } else {
                format!("symbol:{trimmed}")
            };
            push_unique(&mut extra_tags, sh.clone());
            push_unique(&mut extracted_symbol_anchors, sh);
        }
    }
    if let Some(content) = raw_args.get("content").and_then(Value::as_str) {
        let declared: Vec<String> = parsed
            .files
            .iter()
            .flatten()
            .map(|f| normalize_file_anchor(f))
            .collect();
        for (path, start_line, end_line) in extract_inline_file_spans(content, &declared) {
            push_unique(&mut extra_tags, format!("file:{path}"));
            push_unique(&mut extracted_file_anchors, path.clone());
            push_unique_capped(
                &mut anchor_drafts,
                AnchorDraft::new(&path).with_lines(start_line, end_line),
                24,
            );
            if let Some(repo_root) = repo_dir_opt
                && let Some(safe_file) = safe_existing_repo_file(Path::new(repo_root), &path)
                && let Ok(source) = std::fs::read_to_string(safe_file)
            {
                for sym in symbols_overlapping_lines(&path, &source, start_line, end_line) {
                    push_unique(&mut extra_tags, sym.handle.clone());
                    push_unique(&mut extracted_symbol_anchors, sym.handle);
                    push_unique_capped(
                        &mut anchor_drafts,
                        AnchorDraft::new(&path).with_symbol(&sym.name),
                        24,
                    );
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
        DecisionWhy::from_args_or_content(&raw_args, raw_content_str)
    };
    if let Some(ref dw) = validated_decision_why {
        for dw_tag in dw.index_tags() {
            push_unique(&mut extra_tags, dw_tag);
        }
    }

    let head_lineage = if machine_receipt {
        None
    } else {
        repo_dir_opt.and_then(|repo| resolve_head_commit_lineage(storage.as_ref(), repo))
    };
    let mut auto_linked_head_receipt: Option<String> = None;

    let mut ingest_payload = raw_args.clone();
    if let Some(obj) = ingest_payload.as_object_mut() {
        if is_preflight {
            obj.remove("preview_tag_suggestions");
            obj.insert("previewTagSuggestions".into(), json!(true));
        }
        if parsed.allow_secrets {
            obj.insert("allowSecrets".into(), json!(true));
        }
        if let Some((ref sha, ref receipt_id)) = head_lineage {
            let short_tag = format!("commit:{}", short_sha(sha));
            let caller_has_commit_tag =
                obj.get("tags")
                    .and_then(Value::as_array)
                    .is_some_and(|arr| {
                        arr.iter()
                            .filter_map(Value::as_str)
                            .any(|t| t.starts_with("commit:"))
                    });
            if !caller_has_commit_tag {
                push_unique(&mut extra_tags, short_tag);
            }
            if let Some(rid) = receipt_id
                && ensure_json_link(obj, "derived_from", rid, true)
            {
                auto_linked_head_receipt = Some(rid.clone());
            }
        }
        if !extra_tags.is_empty() {
            ensure_json_tags(obj, &extra_tags);
        }
        if let Some(ref dw) = validated_decision_why
            && let Some(cur) = obj
                .get("content")
                .and_then(Value::as_str)
                .map(str::to_string)
        {
            obj.insert(
                "content".to_string(),
                Value::String(dw.embed_into_content(&cur)),
            );
        }
        if obj
            .get("source")
            .and_then(Value::as_str)
            .is_none_or(|s| s.trim().is_empty())
            && let Some(surl) = parsed
                .source_url
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
        {
            obj.insert("source".to_string(), Value::String(surl.to_string()));
        }
        for sid in &supersedes_ids {
            ensure_json_link(obj, "supersedes", sid, false);
        }
        for cid in &closes_ids {
            if storage.get_node(cid).ok().flatten().is_some() {
                ensure_json_link(obj, "closes", cid, false);
            }
        }
        if validated_decision_why.is_none()
            && let Some((src_txt, ev_txt, imp_txt)) =
                extract_research_why_fields(&raw_args, raw_content_str)
            && !src_txt.is_empty()
            && !ev_txt.is_empty()
            && !imp_txt.is_empty()
            && let Some(cur) = obj
                .get("content")
                .and_then(Value::as_str)
                .map(str::to_string)
        {
            obj.insert(
                "content".to_string(),
                Value::String(embed_research_why(&cur, &src_txt, &ev_txt, &imp_txt)),
            );
            ensure_json_tags(obj, [HAS_RESEARCH_WHY_TAG]);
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
            for item in items {
                embed_item_rationale(item, &batch_fallback_src);
            }
        }
    }

    // Hard-Fail Causal & Research Completeness Gates: reject incomplete engineering/codebase
    // OR bare un-explained research saves BEFORE writing to Strata.
    // Dry-run tag-suggestion preflight (`previewTagSuggestions: true`) writes zero bytes
    // and short-circuits before pre-commit clock advancement and post-ingest side effects.
    let needs_code_gate = if is_control_plane {
        parsed.repo_path.is_some()
            || raw_args.get("repoPath").is_some()
            || parsed.files.as_ref().is_some_and(|f| !f.is_empty())
    } else {
        requires_causal_completeness(&raw_args, &parsed)
    };
    let has_supersedes_or_closes = !supersedes_ids.is_empty() || !closes_ids.is_empty();
    if !machine_receipt && !is_preflight {
        if needs_code_gate {
            let gate_repo_dir = if is_control_plane {
                repo_dir_opt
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
                has_supersedes_or_closes,
                is_control_plane,
            })?;
        } else {
            enforce_non_code_completeness(
                &raw_args,
                &parsed,
                supersedes_requires_decision_why,
                supersedes_has_code_anchors,
                has_supersedes_or_closes,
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

    let caller_subagent =
        first_trimmed_str(&raw_args, &["agent_id", "agentId", "subagent_id", "agent"])
            .unwrap_or("")
            .to_string();
    let env_passport_tok = std::env::var(vestige_hook::passport::PASSPORT_ENV_VAR)
        .ok()
        .filter(|s| !s.trim().is_empty());
    let caller_passport_tok = first_trimmed_str(&raw_args, &["vestige_passport", "passport"])
        .map(str::to_string)
        .or(env_passport_tok);
    let caller_session = raw_args
        .get("session_id")
        .or_else(|| raw_args.get("sessionId"))
        .and_then(Value::as_str)
        .unwrap_or("");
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
            parsed.scope.as_deref(),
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
            .is_some_and(|ts| ts.iter().any(|t| t.eq_ignore_ascii_case("unverified")))
        || raw_args
            .get("items")
            .and_then(Value::as_array)
            .is_some_and(|items| {
                items.iter().any(|item| {
                    item.get("content")
                        .and_then(Value::as_str)
                        .is_some_and(|c| c.to_ascii_uppercase().contains("UNVERIFIED:"))
                        || item
                            .get("tags")
                            .and_then(Value::as_array)
                            .is_some_and(|ts| {
                                ts.iter()
                                    .filter_map(Value::as_str)
                                    .any(|t| t.eq_ignore_ascii_case("unverified"))
                            })
                })
            });
    let is_subagent_quarantined = !effective_subagent.is_empty() || content_marks_unverified;
    if !is_preflight {
        enforce_supersession_and_closure_authority(
            storage.as_ref(),
            &raw_args,
            &parsed,
            &supersede_target_nodes,
            &closes_ids,
            validated_decision_why.is_some(),
            is_subagent_quarantined,
            is_control_plane,
        )?;
    }
    if !effective_subagent.is_empty()
        && let Some(obj) = ingest_payload.as_object_mut()
    {
        ensure_json_tags(obj, ["quarantined"]);
    }
    let has_rule_proposal = !is_control_plane
        && ingest_payload
            .as_object_mut()
            .is_some_and(mark_agent_rules_as_proposals);

    let explicit_files_for_intake = parsed.files.clone().unwrap_or_default();
    let mut explicit_files = explicit_files_for_intake.clone();
    for path in &extracted_file_anchors {
        push_unique(&mut explicit_files, path.clone());
    }
    let passport_digest = decoded_passport.as_ref().map(|p| p.signature_tag);
    if is_preflight {
        return tools::smart_ingest::execute(storage, cognitive, Some(ingest_payload)).await;
    }

    let scope = parsed.scope.as_deref().unwrap_or("user");
    let prov_session_id = raw_args
        .get("session_id")
        .or_else(|| raw_args.get("sessionId"))
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .or(parsed.scope.as_deref())
        .unwrap_or("user")
        .to_string();
    let explicit_session_ts = raw_args
        .get("session_ts")
        .or_else(|| raw_args.get("sessionTs"))
        .and_then(Value::as_u64);
    let prov_session_ts =
        explicit_session_ts.unwrap_or_else(|| Utc::now().timestamp_millis().max(0).cast_unsigned());
    let has_receipt_content = !raw_content_str.trim().is_empty() || raw_args.get("items").is_some();
    let active_receipt_hash = has_receipt_content.then(|| {
        *blake3::hash(
            format!("precommit:{prov_session_id}:{prov_session_ts}:{raw_content_str}").as_bytes(),
        )
        .as_bytes()
    });
    let store_segment =
        crate::strata_memory::read_store(storage.as_ref(), |store| store.log().head().segment_id);
    let bound_proof = crate::provenance::verify_pre_commit_gate_for_store(
        store_segment,
        explicit_session_ts.is_some(),
        has_receipt_content.then_some(raw_content_str),
        strata::gate::ProvenanceInput {
            writer_id: if effective_subagent.is_empty() {
                "vestige-mcp".to_string()
            } else {
                format!("subagent:{effective_subagent}")
            },
            passport_digest,
            session_id: prov_session_id,
            prev_session_ts: None,
            session_ts: prov_session_ts,
            explicit_links: explicit_links.clone(),
            explicit_files: explicit_files.clone(),
            active_tool_receipt: active_receipt_hash,
        },
    )?;
    let prov_admitted = true;

    // Step 1: Execute Smart Ingest
    let ingest_res = tools::smart_ingest::execute(storage, cognitive, Some(ingest_payload)).await?;
    if ingest_res.get("replayed").and_then(Value::as_bool) == Some(true)
        || ingest_res.get("decision").and_then(Value::as_str) == Some("preflight")
    {
        return Ok(ingest_res);
    }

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
                let mut anchor = capture_anchor(nid, root_path, draft);
                if anchor.is_verifiable() {
                    if !is_subagent_quarantined {
                        anchor.last_status = Some(AnchorStatus::Verified);
                        anchor.last_verified_at = Some(anchor.captured_at);
                    }
                    captured_anchors.push(anchor);
                }
            }
        }
        if !captured_anchors.is_empty() {
            match storage.record_code_anchors(&captured_anchors) {
                Ok(_) => {
                    captured_any_anchors = true;
                }
                Err(err) => {
                    tracing::error!(error = %err, "record_code_anchors failed");
                }
            }
        }
    }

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
                    let migrated: Vec<CodeAnchor> = prior_anchors
                        .into_iter()
                        .enumerate()
                        .map(|(idx, mut a)| {
                            a.id = format!("anc-{primary_new_id}-{idx}");
                            a.node_id.clone_from(primary_new_id);
                            a
                        })
                        .collect();
                    if let Err(err) = storage.record_code_anchors(&migrated) {
                        tracing::error!(old_id = %old_id, error = %err, "migrating code anchors failed");
                    }
                }
            }
            let retired_ok = match crate::strata_memory::supersede_with_successor(
                storage.as_ref(),
                old_id,
                primary_new_id,
            ) {
                Ok(true) => true,
                Ok(false) => match storage.suppress_memory(old_id) {
                    Ok(_) => true,
                    Err(err) => {
                        tracing::error!(old_id = %old_id, error = %err, "suppress_memory fallback failed");
                        false
                    }
                },
                Err(err) => {
                    tracing::error!(old_id = %old_id, error = %err, "supersede_with_successor failed");
                    false
                }
            };
            if retired_ok {
                if let Err(err) =
                    vestige_hook::rules::remove_memory_rules(storage.data_dir(), old_id)
                {
                    tracing::error!(old_id = %old_id, error = %err, "remove_memory_rules failed");
                }
                crate::cognitive_kernel::on_node_suppressed(storage.as_ref(), old_id);
                explicitly_superseded_ids.push(old_id.clone());
            }
        }
        for close_id in &closes_ids {
            if let Ok(Some(_)) = storage.get_intention(close_id)
                && storage
                    .update_intention_status(close_id, "fulfilled")
                    .is_ok()
            {
                crate::cognitive_kernel::on_node_suppressed(storage.as_ref(), close_id);
                explicitly_closed_ids.push(close_id.clone());
            } else if close_id != primary_new_id
                && matches!(storage.get_node(close_id), Ok(Some(_)))
            {
                let closed_ok = match crate::strata_memory::supersede_with_successor(
                    storage.as_ref(),
                    close_id,
                    primary_new_id,
                ) {
                    Ok(true) => true,
                    Ok(false) => storage.suppress_memory(close_id).is_ok(),
                    Err(_) => false,
                };
                if closed_ok {
                    crate::cognitive_kernel::on_node_suppressed(storage.as_ref(), close_id);
                    explicitly_closed_ids.push(close_id.clone());
                }
            }
        }
    }

    let now_ms = Utc::now().timestamp_millis();
    let mut compiled_rule_ids: Vec<String> = Vec::new();
    let mut enforced_rule_entries: Vec<Value> = Vec::new();
    let mut context_only_lines: Vec<String> = Vec::new();
    let mut proposal_ids: Vec<String> = Vec::new();
    let mut intake_reports = Vec::new();
    let mut all_conflict_holds: Vec<String> = Vec::new();
    let mut auto_superseded_links = Vec::new();
    let mut bootstrapped_rules = false;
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
                    scope: Some(scope.to_string()),
                };
                let _ = storage.save_intention(&intent_rec);
            }
            if !machine_receipt && !is_subagent_quarantined && prov_admitted {
                if !bootstrapped_rules {
                    crate::tools::reflex::ensure_compiled_rules_bootstrapped(storage.as_ref());
                    bootstrapped_rules = true;
                }
                let compiled = vestige_hook::rules::upsert_memory_rules(
                    storage.data_dir(),
                    &node.id,
                    &node.content,
                    &node.node_type,
                    &node.tags,
                    scope,
                    now_ms,
                )?;
                for rule in compiled {
                    push_unique(&mut compiled_rule_ids, rule.rule_id.clone());
                    enforced_rule_entries.push(json!({
                        "rule_id": rule.rule_id,
                        "source_memory_id": rule.source_memory_id,
                        "summary": rule.summary,
                        "where": format!("{:?}", rule.surface),
                    }));
                }
                if vestige_hook::rules::is_unapproved_proposal(&node.tags) {
                    push_unique(&mut proposal_ids, node.id.clone());
                } else {
                    collect_context_only_lines(
                        &node.id,
                        &node.content,
                        &node.node_type,
                        &node.tags,
                        scope,
                        now_ms,
                        &mut context_only_lines,
                    );
                }
            }
            if !is_subagent_quarantined && prov_admitted {
                let report = crate::cognitive_kernel::compile_ingest_write(
                    storage.as_ref(),
                    &crate::cognitive_kernel::IntakeWriteRequest {
                        node_id: nid,
                        content: &node.content,
                        node_type: &node.node_type,
                        tags: &node.tags,
                        scope,
                        repo_path: repo_dir_opt,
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
                    push_unique(&mut all_conflict_holds, hold.clone());
                }
                intake_reports.push(json!({ "nodeId": nid, "report": report }));
            }
        }
    }
    if !new_node_ids.is_empty()
        || !explicitly_superseded_ids.is_empty()
        || !explicitly_closed_ids.is_empty()
    {
        crate::tools::reflex::sync_offline_lessons_snapshot(storage.as_ref());
    }

    let mut backfill_skipped = 0;
    let mut backfill_errors = Vec::new();
    if !is_subagent_quarantined {
        for nid in &new_node_ids {
            let node = storage.get_node(nid).map_err(|e| e.to_string())?;
            if !node
                .as_ref()
                .is_some_and(tools::backfill::salience_eligible)
            {
                backfill_skipped += 1;
                continue;
            }
            if let Err(error) = tools::backfill::execute(
                storage,
                Some(json!({
                    "action": "run",
                    "trigger_id": nid,
                    "scope": scope,
                    "manual": true,
                    "scan_limit": 500,
                })),
            )
            .await
            {
                backfill_errors.push(json!({"trigger_id": nid, "error": error}));
            }
        }
    }
    let backfill_receipts: Vec<_> = storage
        .salience_receipts()
        .map_err(|e| e.to_string())?
        .into_iter()
        .filter(|row| {
            row.get("trigger_id")
                .and_then(Value::as_str)
                .is_some_and(|id| new_node_ids.iter().any(|n| n == id))
        })
        .collect();
    let mut backfilled_handles: Vec<_> = backfill_receipts
        .iter()
        .filter_map(|row| {
            row.get("memory_id")
                .and_then(Value::as_str)
                .map(str::to_owned)
        })
        .collect();
    backfilled_handles.sort();
    backfilled_handles.dedup();

    let has_pinned = parsed
        .tags
        .as_ref()
        .is_some_and(|tags| tags.iter().any(|t| t == "pinned"));
    let mut recompiled_fence = false;
    let mut recompiled_fence_error: Option<String> = None;
    if has_pinned && is_control_plane {
        let (path, root) = fence_projection_target(&raw_args, &parsed);
        let mut request = json!({ "action": "write", "path": path, "confirm": true });
        if let Some(obj) = request.as_object_mut() {
            if let Some(root) = root {
                obj.insert("root".to_string(), json!(root));
            }
            if let Some(s) = parsed
                .scope
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                obj.insert("scope".to_string(), json!(s));
            }
        }
        match tools::project::execute(storage, Some(request)).await {
            Ok(_) => recompiled_fence = true,
            Err(error) => recompiled_fence_error = Some(error),
        }
    }

    let standing_policies = if is_subagent_quarantined {
        Vec::new()
    } else {
        register_standing_policies(storage, scope, &raw_args)
    };
    // Wave 14M (#774): Birth Certificate bound pre-commit via provenance gate.
    let cert = bound_proof.certificate;
    let birth_cert_json = json!({
        "status": "admitted",
        "writer_id": cert.writer_id,
        "session_id": cert.session_id,
        "anchors_count": cert.anchors.len(),
        "auto_bound": cert.auto_bound,
    });

    let mut response = ingest_res;
    if let Some(obj) = response.as_object_mut() {
        let primary_id = new_node_ids.first().map_or("batch", String::as_str);
        let op_name = obj
            .get("decision")
            .and_then(Value::as_str)
            .unwrap_or("saved");
        let log_seq = crate::strata_memory::read_store(storage.as_ref(), |store| {
            store.log().head().last_acked_seq
        })
        .unwrap_or(0);
        let compact_ack = tools::wire_codec::format_remember_ack_compact(
            primary_id,
            op_name,
            explicit_links.len() + explicitly_superseded_ids.len() + explicitly_closed_ids.len(),
            log_seq,
        );
        obj.insert("compactAck".to_string(), json!(compact_ack));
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
        let enforced_lessons: Vec<Value> =
            validated_decision_why.as_ref().map_or_else(Vec::new, |dw| {
                dw.rejected_tokens()
                    .into_iter()
                    .map(|(token, reason)| {
                        json!({
                            "token": token,
                            "why_rejected": reason,
                            "where": "PreToolUse/PostToolUse/Stop (OP-REJECTED-ALT)",
                        })
                    })
                    .collect()
            });
        if let Some(ref dw) = validated_decision_why {
            let enforced_toks: Vec<(String, String)> = dw.rejected_tokens();
            for alt in &dw.rejected_alternatives {
                let has_enforced = enforced_toks
                    .iter()
                    .any(|(_, why)| why == &alt.why_rejected)
                    && alt.alternative.chars().any(|c| {
                        c == '`' || c == '_' || c == '=' || c == '/' || c == ':' || c == '-'
                    });
                if enforced_toks.is_empty() || !has_enforced {
                    push_unique(
                        &mut context_only_lines,
                        format!("{} (no enforceable code token)", alt.alternative),
                    );
                }
            }
        }
        if !enforced_rule_entries.is_empty() || !enforced_lessons.is_empty() {
            obj.insert("enforcement".to_string(), json!("enforced"));
            if !enforced_rule_entries.is_empty() {
                obj.insert("enforced_rules".to_string(), json!(enforced_rule_entries));
            }
            if !enforced_lessons.is_empty() {
                obj.insert("enforced_lessons".to_string(), json!(enforced_lessons));
            }
            if !context_only_lines.is_empty() {
                obj.insert("context_only".to_string(), json!(context_only_lines));
            }
        } else {
            obj.insert("enforcement".to_string(), json!("record_only"));
            obj.insert(
                "enforcement_label".to_string(),
                json!("stored in Strata for recall only; not enforced as a rule"),
            );
            if !context_only_lines.is_empty() {
                obj.insert("context_only".to_string(), json!(context_only_lines));
            }
        }
        if has_rule_proposal && !proposal_ids.is_empty() {
            obj.insert(
                "rule_proposals".to_string(),
                json!({
                    "status": "saved, not enforced: only the owner can approve a rule",
                    "owner_runs": proposal_ids
                        .iter()
                        .map(|id| format!("vestige approve-rule {id}"))
                        .collect::<Vec<_>>(),
                }),
            );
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
