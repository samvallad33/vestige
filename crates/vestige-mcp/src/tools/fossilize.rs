//! `fossilize` MCP tool — Single Gated Write & Inline Salience Backfill.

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

#[path = "fossilize/causal.rs"]
mod causal;
#[path = "fossilize/completeness.rs"]
mod completeness;
#[path = "fossilize/execute.rs"]
mod execute;
#[path = "fossilize/lineage_policy.rs"]
mod lineage_policy;
#[path = "fossilize/normalize.rs"]
mod normalize;
#[path = "fossilize/post_ingest.rs"]
mod post_ingest;

use causal::{
    CausalCompletenessCtx, effective_node_type, enforce_causal_completeness, explicit_repo_dir,
    has_explicit_causal_link, is_git_worktree, is_machine_receipt, requires_causal_completeness,
    split_path_candidates,
};
pub use completeness::*;
pub use execute::execute_with_authority;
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
            "source": { "type": "string", "description": "Origin witness: URL, doc/tool source, or directive handle. Auto-defaults to 'codebase' when files/symbols are passed." },
            "source_url": { "type": "string", "description": "Canonical URL or URI of the external research source." },
            "evidence": { "type": "string", "description": "Concrete observation, measurement, or quote (required on explicit research saves without code anchors or decision_why)." },
            "implication": { "type": "string", "description": "Why this finding matters and what choice or constraint it drives." },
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
                "description": "Batch save of up to 20 memories (each validated individually; per-item files auto-mint file:/symbol: tags)."
            },
            "node_type": { "type": "string", "default": "note", "description": "Kind of knowledge record (e.g. fact, pattern, decision, note, preference, rule, lesson, correction, event, intention)." },
            "tags": { "type": "array", "items": { "type": "string" }, "description": "Exact tag handles for retrieval (e.g. ['pinned', 'auth']). Auto-derived when files/symbols are passed." },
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
