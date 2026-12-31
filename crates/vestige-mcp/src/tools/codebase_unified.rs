//! Unified Codebase Tool (`remember_pattern`, `remember_decision`, `get_context`, `verify`, `reanchor`, `ingest_repo`).

use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::Mutex;

use serde::Deserialize;
use serde_json::{Value, json};

use crate::cognitive::CognitiveEngine;
use vestige_core::advanced::cross_project::ProjectContext;
use vestige_core::codebase::staleness::{StalenessObservation, StalenessPredictor};
use vestige_core::codebase::{AnchorDraft, CodeAnchor, DecisionWhy, capture_anchor};
use vestige_core::{IngestInput, KnowledgeNode, OutputConfig, Storage};

use super::code_context::{self, ScopeCounts, code_scopes, verification_json, verify_nodes};
use super::search_unified::apply_output_masks;

#[path = "codebase_unified/context_verify.rs"]
mod context_verify;
use context_verify::{execute_get_context, execute_verify};

const DEFAULT_VERIFY_LIMIT: i32 = 200;
const MAX_VERIFY_LIMIT: i32 = 1000;

pub fn schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["remember_pattern", "remember_decision", "get_context", "verify", "reanchor", "ingest_repo"],
                "description": "Save, list, and re-check code knowledge. 'remember_pattern' stores a code pattern, 'remember_decision' an architectural decision, 'get_context' returns both with a current-or-stale mark, 'verify' checks a bounded set of anchored memories (with a codebase, its change records too), 'reanchor' explicitly replaces reviewed source anchors for memoryId, 'ingest_repo' turns the commits of a local checkout (repoPath) into anchored change records in their own scope; it previews unless dryRun=false"
            },
            "name": {"type": "string", "description": "Pattern name (remember_pattern)."},
            "description": {"type": "string", "description": "Pattern description (remember_pattern)."},
            "decision": {"type": "string", "description": "The decision made (remember_decision)."},
            "rationale": {"type": "string", "description": "Why it was made (remember_decision)."},
            "alternatives": {"type": "array", "items": {"type": "string"}, "description": "Alternatives considered (optional)."},
            "files": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Files touched: 'src/a.py', 'src/a.py#symbol', or 'src/a.py:10-20'. Anything beyond a bare path is content-hashed so staleness is detectable."
            },
            "anchors": {
                "type": "array",
                "description": "Structured form of 'files'; each anchor is content-hashed at save time.",
                "items": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Repository-relative file path."},
                        "symbol": {"type": "string", "description": "Function, type or class this is about. Prefer over line numbers, which rot."},
                        "symbolKind": {"type": "string", "description": "Optional display kind, e.g. 'fn', 'class'"},
                        "startLine": {"type": "integer", "description": "1-based start line, when known."},
                        "endLine": {"type": "integer", "description": "1-based inclusive end line"}
                    },
                    "required": ["path"]
                }
            },
            "memoryId": {"type": "string", "description": "Existing code memory to reanchor after reviewing its advice against source"},
            "scope": {"type": "string", "description": "Memory namespace (default: user; for ingest_repo, the codebase name). get_context reads exactly this scope; its response lists every other scope that holds matching code memories."},
            "allScopes": {
                "type": "boolean",
                "default": false,
                "description": "get_context only: read code memories from every scope, each item tagged with its scope. Pass this or scope, not both."
            },
            "repoPath": {
                "type": "string",
                "description": "Checkout for code evidence. Required for verify and reanchor; get_context uses it for evidence; remember actions fall back to the server working directory when it is omitted."
            },
            "verify": {
                "type": "boolean",
                "description": "Re-check returned code memories against the source and flag stale ones (default true).",
                "default": true
            },
            "codebase": {
                "type": "string",
                "description": "Codebase or project identifier (ingest_repo default: the checkout's directory name)."
            },
            "limit": {
                "type": "integer",
                "description": "get_context: max items per category (default 10). verify: max memories checked per type (default 200, max 1000). ingest_repo: max commits read (default 100, max 500).",
                "default": 10
            },
            "dryRun": {
                "type": "boolean",
                "default": true,
                "description": "ingest_repo: preview only (default true). The log is append-only, so a bulk write cannot be undone; pass false to write."
            },
            "rev": {"type": "string", "description": "ingest_repo: git revision or range to read (default HEAD), e.g. 'v1.2..v1.3' or '<sha>~1' to page further back."},
            "since": {"type": "string", "description": "ingest_repo: only commits after this date (git date syntax)."},
            "until": {"type": "string", "description": "ingest_repo: only commits before this date (git date syntax)."},
            "decision_why": {"type": "object", "description": "Required for remember_pattern / remember_decision: root_cause, invariant, rejected_alternatives ([{alternative, why_rejected}]), verification."},
            "root_cause": {"type": "string", "description": "Triggering failure or constraint."},
            "invariant": {"type": "string", "description": "Non-negotiable condition future edits must preserve."},
            "rejected_alternatives": {"type": "array", "description": "Counterfactual options and concrete failure reasons."},
            "verification": {"type": "string", "description": "Test, command, or receipt proving the invariant."}
        },
        "required": ["action"]
    })
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct CodebaseArgs {
    action: String,
    memory_id: Option<String>,
    name: Option<String>,
    description: Option<String>,
    decision: Option<String>,
    rationale: Option<String>,
    alternatives: Option<Vec<String>>,
    files: Option<Vec<String>>,
    anchors: Option<Vec<AnchorArg>>,
    repo_path: Option<String>,
    scope: Option<String>,
    codebase: Option<String>,
    limit: Option<i32>,
    verify: Option<bool>,
    #[serde(alias = "all_scopes")]
    all_scopes: Option<bool>,
    #[serde(alias = "decision_why")]
    decision_why: Option<Value>,
    #[serde(alias = "root_cause")]
    root_cause: Option<String>,
    invariant: Option<String>,
    #[serde(alias = "rejected_alternatives")]
    rejected_alternatives: Option<Value>,
    verification: Option<String>,
    #[serde(alias = "dry_run")]
    dry_run: Option<bool>,
    rev: Option<String>,
    since: Option<String>,
    until: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct AnchorArg {
    path: String,
    symbol: Option<String>,
    symbol_kind: Option<String>,
    start_line: Option<u32>,
    end_line: Option<u32>,
}

pub async fn execute(
    storage: &Arc<Storage>,
    cognitive: &Arc<Mutex<CognitiveEngine>>,
    output_config: &OutputConfig,
    args: Option<Value>,
) -> Result<Value, String> {
    let args: CodebaseArgs = match args {
        Some(v) => serde_json::from_value(v).map_err(|e| format!("Invalid arguments: {e}"))?,
        None => return Err("Missing arguments".to_string()),
    };

    match args.action.as_str() {
        "remember_pattern" => execute_remember_pattern(storage, cognitive, &args),
        "remember_decision" => execute_remember_decision(storage, cognitive, &args),
        "get_context" => execute_get_context(storage, cognitive, output_config, &args),
        "verify" => execute_verify(storage, &args),
        "reanchor" => execute_reanchor(storage, &args),
        "ingest_repo" => execute_ingest_repo(storage, &args).await,
        _ => Err(format!(
            "Invalid action '{}'. Must be one of: remember_pattern, remember_decision, get_context, verify, reanchor, ingest_repo",
            args.action
        )),
    }
}

fn require_codebase_decision_why(
    args: &CodebaseArgs,
    content: &str,
) -> Result<DecisionWhy, String> {
    let mut raw = serde_json::Map::new();
    if let Some(ref dw) = args.decision_why {
        raw.insert("decision_why".to_string(), dw.clone());
    }
    for (k, val) in [
        ("root_cause", args.root_cause.as_ref()),
        ("invariant", args.invariant.as_ref()),
        ("verification", args.verification.as_ref()),
    ] {
        if let Some(v) = val {
            raw.insert(k.to_string(), Value::String(v.clone()));
        }
    }
    if let Some(ref alts) = args.rejected_alternatives {
        raw.insert("rejected_alternatives".to_string(), alts.clone());
    }
    DecisionWhy::validate_required(&Value::Object(raw), content).map_err(|missing| {
        format!(
            "CAUSAL_COMPLETENESS_REJECTED ({} missing Decision-Why fields — nothing was written to Strata; pass `decision_why` with `root_cause`, `invariant`, `rejected_alternatives`, and `verification` or embed a `[DECISION-WHY]` block): {}",
            missing.len(),
            missing.join(", ")
        )
    })
}

fn append_bullet_section(out: &mut String, heading: &str, items: Option<&[String]>) {
    if let Some(list) = items
        && !list.is_empty()
    {
        let _ = writeln!(out, "\n\n## {heading}:");
        for item in list {
            let _ = writeln!(out, "- {item}");
        }
    }
}

fn ingest_code_memory(
    storage: &Arc<Storage>,
    cognitive: &Arc<Mutex<CognitiveEngine>>,
    args: &CodebaseArgs,
    node_type: &str,
    base_tags: &[&str],
    raw_content: &str,
) -> Result<(String, Value), String> {
    let dw = require_codebase_decision_why(args, raw_content)?;
    let content = dw.embed_into_content(raw_content);

    let mut tags: Vec<String> = base_tags.iter().map(|s| (*s).to_string()).collect();
    if let Some(ref codebase) = args.codebase {
        tags.push(format!("codebase:{codebase}"));
    }
    for extra in dw.index_tags() {
        if !tags.contains(&extra) {
            tags.push(extra);
        }
    }

    let scope = args.scope.as_deref().unwrap_or("user");
    let node = storage
        .ingest_in_scope(
            IngestInput {
                content,
                node_type: node_type.to_string(),
                source: args.codebase.clone(),
                sentiment_score: 0.0,
                sentiment_magnitude: 0.0,
                tags,
                valid_from: None,
                valid_until: None,
                validity_inferred: false,
                source_envelope: None,
            },
            scope,
        )
        .map_err(|e| e.to_string())?;
    let node_id = node.id;

    if scope.trim() == "user"
        && let Ok(cog) = cognitive.try_lock()
    {
        cog.cross_project.record_project_memory(
            &node_id,
            args.codebase.as_deref().unwrap_or("default"),
            None,
        );
    }

    let anchors = capture_and_record(storage, &node_id, args);
    if let Some(err) = anchors.get("error").and_then(Value::as_str) {
        return Err(format!("record_code_anchors failed: {err}"));
    }
    Ok((node_id, anchors))
}

fn execute_remember_pattern(
    storage: &Arc<Storage>,
    cognitive: &Arc<Mutex<CognitiveEngine>>,
    args: &CodebaseArgs,
) -> Result<Value, String> {
    let name = args
        .name
        .as_ref()
        .ok_or("'name' is required for remember_pattern action")?;
    let description = args
        .description
        .as_ref()
        .ok_or("'description' is required for remember_pattern action")?;
    if name.trim().is_empty() {
        return Err("Pattern name cannot be empty".to_string());
    }

    let mut content = format!("# Code Pattern: {name}\n\n{description}");
    append_bullet_section(&mut content, "Files", args.files.as_deref());

    let (node_id, anchors) = ingest_code_memory(
        storage,
        cognitive,
        args,
        "pattern",
        &["pattern", "codebase"],
        &content,
    )?;

    Ok(json!({
        "action": "remember_pattern",
        "success": true,
        "nodeId": node_id,
        "patternName": name,
        "anchors": anchors,
        "message": format!("Pattern '{name}' remembered successfully"),
    }))
}

fn execute_remember_decision(
    storage: &Arc<Storage>,
    cognitive: &Arc<Mutex<CognitiveEngine>>,
    args: &CodebaseArgs,
) -> Result<Value, String> {
    let decision = args
        .decision
        .as_ref()
        .ok_or("'decision' is required for remember_decision action")?;
    let rationale = args
        .rationale
        .as_ref()
        .ok_or("'rationale' is required for remember_decision action")?;
    if decision.trim().is_empty() {
        return Err("Decision cannot be empty".to_string());
    }
    if rationale.trim().is_empty() {
        return Err("Rationale cannot be empty".to_string());
    }

    let title = decision
        .get(..decision.floor_char_boundary(50))
        .unwrap_or(decision);
    let mut content =
        format!("# Decision: {title}\n\n## Context\n\n{rationale}\n\n## Decision\n\n{decision}");
    append_bullet_section(
        &mut content,
        "Alternatives Considered",
        args.alternatives.as_deref(),
    );
    append_bullet_section(&mut content, "Affected Files", args.files.as_deref());

    let (node_id, anchors) = ingest_code_memory(
        storage,
        cognitive,
        args,
        "decision",
        &["decision", "architecture", "codebase"],
        &content,
    )?;

    Ok(json!({
        "action": "remember_decision",
        "success": true,
        "nodeId": node_id,
        "anchors": anchors,
        "message": "Architectural decision remembered successfully",
    }))
}

async fn execute_ingest_repo(storage: &Arc<Storage>, args: &CodebaseArgs) -> Result<Value, String> {
    let repo_path = explicit_repo_root(args).ok_or(
        "ingest_repo requires an explicit `repoPath` pointing at the checkout to read; it does not fall back to the server working directory.",
    )?;
    let limit = match args.limit {
        None => None,
        Some(limit) if limit >= 1 => Some(usize::try_from(limit).unwrap_or(1)),
        Some(_) => return Err("limit must be at least 1".into()),
    };
    super::repo_ingest::execute(
        storage,
        super::repo_ingest::Request {
            repo_path,
            codebase: args.codebase.clone(),
            scope: args.scope.clone(),
            rev: args.rev.clone(),
            since: args.since.clone(),
            until: args.until.clone(),
            limit,
            dry_run: args.dry_run.unwrap_or(true),
            budget: None,
        },
    )
    .await
}

fn execute_reanchor(storage: &Arc<Storage>, args: &CodebaseArgs) -> Result<Value, String> {
    let id = args
        .memory_id
        .as_deref()
        .ok_or("reanchor requires memoryId")?;
    let scope = args.scope.as_deref().unwrap_or("user");
    if !storage
        .node_is_in_scope(id, scope)
        .map_err(|e| e.to_string())?
    {
        return Err("Code memory not found in requested scope".into());
    }
    let raw_root = args
        .repo_path
        .as_deref()
        .filter(|p| !p.trim().is_empty())
        .ok_or("reanchor requires explicit repoPath")?;
    let root =
        std::fs::canonicalize(raw_root).map_err(|_| "reanchor requires an available checkout")?;
    if !root.is_dir() {
        return Err("repoPath must be a directory".into());
    }
    let drafts = collect_drafts(args);
    if drafts.is_empty() {
        return Err("reanchor requires explicit files or anchors reviewed by the caller".into());
    }
    let anchors: Vec<_> = drafts
        .iter()
        .map(|d| capture_anchor(id, &root, d))
        .collect();
    if anchors.iter().any(|a| !a.is_verifiable()) {
        return Err(
            "Could not capture every requested anchor; existing evidence was preserved".into(),
        );
    }
    let count = storage
        .replace_code_anchors(id, scope, &anchors)
        .map_err(|e| e.to_string())?;
    Ok(json!({
        "action": "reanchor",
        "nodeId": id,
        "scope": scope,
        "anchorsReplaced": count,
        "hashVersion": "v2",
        "claimVerified": false,
        "memoryContentChanged": false,
    }))
}

fn explicit_repo_root(args: &CodebaseArgs) -> Option<PathBuf> {
    args.repo_path
        .as_deref()
        .map(str::trim)
        .filter(|raw| !raw.is_empty())
        .map(PathBuf::from)
}

fn resolve_repo_root(args: &CodebaseArgs) -> Option<PathBuf> {
    explicit_repo_root(args).or_else(|| std::env::current_dir().ok())
}

fn collect_drafts(args: &CodebaseArgs) -> Vec<AnchorDraft> {
    let mut drafts: Vec<AnchorDraft> = Vec::new();
    if let Some(anchors) = args.anchors.as_ref() {
        for a in anchors {
            if !a.path.trim().is_empty() {
                drafts.push(AnchorDraft {
                    file_path: a.path.trim().to_string(),
                    symbol: a.symbol.clone().filter(|s| !s.trim().is_empty()),
                    symbol_kind: a.symbol_kind.clone(),
                    start_line: a.start_line,
                    end_line: a.end_line,
                });
            }
        }
    }
    if let Some(files) = args.files.as_ref() {
        for f in files {
            if !f.trim().is_empty() {
                drafts.push(AnchorDraft::parse(f));
            }
        }
    }
    drafts.dedup_by(|a, b| {
        a.file_path == b.file_path && a.symbol == b.symbol && a.start_line == b.start_line
    });
    drafts
}

fn capture_and_record(storage: &Arc<Storage>, node_id: &str, args: &CodebaseArgs) -> Value {
    let drafts = collect_drafts(args);
    if drafts.is_empty() {
        return json!({
            "count": 0,
            "verifiable": 0,
            "items": [],
            "note": "No files were anchored, so this memory cannot self-check. Pass `files: [\"src/x.rs#my_symbol\"]` or `anchors` to make it verifiable.",
        });
    }
    let Some(repo_root) = resolve_repo_root(args) else {
        return json!({
            "count": 0,
            "verifiable": 0,
            "items": [],
            "note": "Could not determine a repository root, so no anchors were captured. Pass `repoPath` to enable staleness detection.",
        });
    };

    let anchors: Vec<CodeAnchor> = drafts
        .iter()
        .map(|d| capture_anchor(node_id, &repo_root, d))
        .collect();
    let items: Vec<Value> = anchors
        .iter()
        .map(|a| {
            json!({
                "path": a.file_path,
                "symbol": a.symbol,
                "startLine": a.start_line,
                "endLine": a.end_line,
                "verifiable": a.is_verifiable(),
                "reason": if a.is_verifiable() {
                    Value::Null
                } else if a.symbol.is_some() {
                    Value::String("the symbol could not be located in that file, so no content hash was stored".into())
                } else {
                    Value::String("path-only anchor: no symbol or line span, so only file existence can be checked later".into())
                },
            })
        })
        .collect();

    let verifiable = anchors.iter().filter(|a| a.is_verifiable()).count();
    let recorded = storage.record_code_anchors(&anchors);

    let mut result = json!({
        "count": anchors.len(),
        "verifiable": verifiable,
        "items": items,
        "recorded": recorded.as_ref().map_or(0, |n| i64::try_from(*n).unwrap_or(i64::MAX)),
        "error": recorded.err().map(|e| e.to_string()),
    });
    if verifiable < anchors.len()
        && let Some(obj) = result.as_object_mut()
    {
        obj.insert(
            "note".to_string(),
            json!(format!(
                "{} of {} anchors are not content-verifiable (path-only, symbol not found, or unreadable file). Re-save with `files: [\"src/x.py#symbol\"]` or an explicit `path:start-end` span so this memory can be checked against the code later.",
                anchors.len() - verifiable,
                anchors.len()
            )),
        );
    }
    result
}
