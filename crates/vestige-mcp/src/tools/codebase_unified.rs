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
            "until": {"type": "string", "description": "ingest_repo: only commits before this date (git date syntax)."}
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

fn fetch_code_nodes(
    storage: &Arc<Storage>,
    kind: &str,
    codebase: Option<&str>,
    scopes: &[String],
    limit: i32,
) -> Result<Vec<(String, KnowledgeNode)>, String> {
    let cap = usize::try_from(limit).unwrap_or(0);
    let mut out = Vec::new();
    for scope in scopes {
        for node in code_context::current_nodes(storage, kind, codebase, scope, limit)? {
            if out.len() >= cap {
                return Ok(out);
            }
            out.push((scope.clone(), node));
        }
    }
    Ok(out)
}

fn empty_answer_note(
    rows: &[ScopeCounts],
    scope: &str,
    all_scopes: bool,
    codebase: Option<&str>,
) -> Option<String> {
    let of_codebase = codebase.map_or_default(|c| format!(" for codebase '{c}'"));
    if rows.is_empty() {
        return Some(format!("No code memories{of_codebase} in any scope."));
    }
    let mut note: Vec<String> = Vec::new();
    let advice_elsewhere: Vec<String> = rows
        .iter()
        .filter(|row| !all_scopes && row.scope != scope && row.has_advice())
        .map(|row| {
            format!(
                "'{}' ({} patterns, {} decisions)",
                row.scope, row.patterns, row.decisions
            )
        })
        .collect();
    if !advice_elsewhere.is_empty() {
        note.push(format!(
            "No code memories{of_codebase} in scope '{scope}', but other scopes hold some: {}. Pass scope=<name> to read one, or allScopes=true to read them all.",
            advice_elsewhere.join(", ")
        ));
    }
    let with_events: Vec<&ScopeCounts> = rows.iter().filter(|row| row.events > 0).collect();
    if let Some(codebase) = codebase
        && !with_events.is_empty()
    {
        if advice_elsewhere.is_empty() {
            note.push(format!(
                "No patterns or decisions{of_codebase} are recorded."
            ));
        }
        let listed = with_events
            .iter()
            .map(|row| format!("'{}' ({})", row.scope, row.events))
            .collect::<Vec<_>>()
            .join(", ");
        let (scopes_word, verify_scope) = match with_events.as_slice() {
            [only] => ("scope", only.scope.as_str()),
            _ => ("scopes", "<scope>"),
        };
        note.push(format!(
            "get_context lists patterns and decisions only; the change records (event memories) for codebase '{codebase}' are in {scopes_word} {listed}. Check them with session action='codebase' params={{action:'verify',codebase:'{codebase}',scope:'{verify_scope}',repoPath:<checkout>}}, or find one with recall handle='commit:<sha>'."
        ));
    }
    (!note.is_empty()).then(|| note.join(" "))
}

fn execute_get_context(
    storage: &Arc<Storage>,
    cognitive: &Arc<Mutex<CognitiveEngine>>,
    output_config: &OutputConfig,
    args: &CodebaseArgs,
) -> Result<Value, String> {
    let limit = output_config.resolve_limit(args.limit, 10).clamp(1, 50);
    let all_scopes = args.all_scopes.unwrap_or(false);
    let requested = args
        .scope
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    if all_scopes && requested.is_some() {
        return Err("pass either scope or allScopes=true, not both".into());
    }
    let scope = requested.unwrap_or("user");

    let known = code_scopes(storage, args.codebase.as_deref());
    let read_scopes: Vec<String> = if all_scopes {
        known
            .as_ref()
            .map_err(|e| format!("allScopes needs a scope listing: {e}"))?
            .iter()
            .map(|row| row.scope.clone())
            .collect()
    } else {
        vec![scope.to_string()]
    };

    let format_items = |rows: &[(String, KnowledgeNode)]| -> Vec<Value> {
        let mut out: Vec<Value> = rows
            .iter()
            .map(|(item_scope, n)| {
                json!({
                    "id": n.id,
                    "scope": item_scope,
                    "content": n.content,
                    "tags": n.tags,
                    "retentionStrength": n.retention_strength,
                    "createdAt": n.created_at.to_rfc3339(),
                })
            })
            .collect();
        apply_output_masks(&mut out, output_config);
        out
    };

    let patterns = fetch_code_nodes(
        storage,
        "pattern",
        args.codebase.as_deref(),
        &read_scopes,
        limit,
    )?;
    let decisions = fetch_code_nodes(
        storage,
        "decision",
        args.codebase.as_deref(),
        &read_scopes,
        limit,
    )?;

    let mut items = format_items(&patterns);
    let pattern_count = items.len();
    items.extend(format_items(&decisions));

    let mut universal_patterns = Vec::new();
    if let Some(codebase_name) = &args.codebase
        && (all_scopes || scope == "user")
        && let Ok(cog) = cognitive.try_lock()
    {
        let context = ProjectContext {
            path: None,
            name: Some(codebase_name.clone()),
            languages: Vec::new(),
            frameworks: Vec::new(),
            file_types: HashSet::new(),
            dependencies: Vec::new(),
            structure: Vec::new(),
        };
        for knowledge in cog.cross_project.detect_applicable(&context) {
            universal_patterns.push(json!({"pattern": format!("{knowledge:?}")}));
        }
    }

    let verification = code_context::annotate(
        storage,
        &mut items,
        args.repo_path.as_deref(),
        args.verify.unwrap_or(true),
    )?;
    let stale_ids: Vec<String> = items
        .iter()
        .filter(|v| v.get("stale").and_then(Value::as_bool) == Some(true))
        .filter_map(|v| v.get("id").and_then(Value::as_str).map(str::to_owned))
        .collect();
    let formatted_decisions = items.split_off(pattern_count);
    let formatted_patterns = items;

    let in_view = |row: &ScopeCounts| all_scopes || row.scope == scope;
    let is_empty = formatted_patterns.is_empty() && formatted_decisions.is_empty();
    let (scopes_json, total_patterns, total_decisions, note) = match &known {
        Ok(rows) => {
            let listed: Vec<Value> = rows
                .iter()
                .map(|row| {
                    let mut entry = row.json();
                    if let Some(obj) = entry.as_object_mut() {
                        obj.insert(
                            "requested".to_string(),
                            json!(!all_scopes && row.scope == scope),
                        );
                    }
                    entry
                })
                .collect();
            let total_patterns: usize = rows.iter().filter(|r| in_view(r)).map(|r| r.patterns).sum();
            let total_decisions: usize =
                rows.iter().filter(|r| in_view(r)).map(|r| r.decisions).sum();
            let note = is_empty
                .then(|| empty_answer_note(rows, scope, all_scopes, args.codebase.as_deref()))
                .flatten();
            (
                Value::Array(listed),
                Some(total_patterns),
                Some(total_decisions),
                note,
            )
        }
        Err(reason) => (
            json!({"status": "unavailable", "reason": reason}),
            None,
            None,
            is_empty.then(|| {
                format!(
                    "No code memories found in scope '{scope}'; other scopes could not be listed on this backend."
                )
            }),
        ),
    };

    Ok(json!({
        "action": "get_context",
        "scope": if all_scopes { Value::Null } else { json!(scope) },
        "allScopes": all_scopes,
        "codebase": args.codebase,
        "profile": output_config.profile.as_str(),
        "scopes": scopes_json,
        "note": note,
        "verification": verification,
        "staleMemories": stale_ids,
        "patterns": {
            "count": formatted_patterns.len(),
            "total": total_patterns,
            "items": formatted_patterns,
        },
        "decisions": {
            "count": formatted_decisions.len(),
            "total": total_decisions,
            "items": formatted_decisions,
        },
        "crossProjectInsights": universal_patterns,
    }))
}

fn execute_verify(storage: &Arc<Storage>, args: &CodebaseArgs) -> Result<Value, String> {
    let repo_root = explicit_repo_root(args).ok_or(
        "verify requires an explicit `repoPath` pointing at the checkout to verify against; it does not fall back to the server working directory.",
    )?;

    let limit = args
        .limit
        .unwrap_or(DEFAULT_VERIFY_LIMIT)
        .clamp(1, MAX_VERIFY_LIMIT);
    let scope = args.scope.as_deref().unwrap_or("user").trim();
    let codebase = args.codebase.as_deref();
    let kinds: &[&str] = if codebase.is_some() {
        &["pattern", "decision", "event"]
    } else {
        &["pattern", "decision"]
    };
    let mut nodes: Vec<KnowledgeNode> = Vec::new();
    for kind in kinds {
        nodes.extend(code_context::current_nodes(
            storage, kind, codebase, scope, limit,
        )?);
    }

    let node_ids: Vec<String> = nodes.iter().map(|n| n.id.clone()).collect();
    let verified = verify_nodes(storage, &repo_root, &node_ids)?;

    let mut checked_by_type: BTreeMap<String, usize> = BTreeMap::new();
    for node in &nodes {
        *checked_by_type.entry(node.node_type.clone()).or_default() += 1;
    }

    let held = code_scopes(storage, codebase)?;
    let in_scope = held.iter().find(|row| row.scope == scope);
    let mut total_by_type: BTreeMap<String, usize> = BTreeMap::new();
    let mut unchecked_by_type: BTreeMap<String, usize> = BTreeMap::new();
    for kind in kinds {
        let total = in_scope.map_or(0, |row| match *kind {
            "pattern" => row.patterns,
            "decision" => row.decisions,
            _ => row.events,
        });
        let checked = checked_by_type.get(*kind).copied().unwrap_or(0);
        if total > checked {
            unchecked_by_type.insert((*kind).to_string(), total - checked);
        }
        total_by_type.insert((*kind).to_string(), total);
    }
    let unchecked: usize = unchecked_by_type.values().sum();

    let mut stale = Vec::new();
    let mut fresh = 0usize;
    let mut unanchored: Vec<(String, f64)> = Vec::new();
    let mut staleness_observations = Vec::new();
    let now = chrono::Utc::now();

    for node in &nodes {
        #[allow(
            clippy::cast_precision_loss,
            reason = "age in seconds fits within f64 52-bit mantissa"
        )]
        let age_days = (now - node.created_at).num_seconds() as f64 / 86_400.0;
        match verified.get(&node.id) {
            Some((status, verdicts)) if status.is_stale() => {
                staleness_observations.push(StalenessObservation {
                    age_days,
                    drifted: true,
                });
                stale.push(json!({
                    "id": node.id,
                    "nodeType": node.node_type,
                    "status": status.as_str(),
                    "content": node.content,
                    "anchors": verdicts.iter().map(verification_json).collect::<Vec<_>>(),
                }));
            }
            Some((status, _)) if status.is_fresh() => {
                staleness_observations.push(StalenessObservation {
                    age_days,
                    drifted: false,
                });
                fresh += 1;
            }
            _ => unanchored.push((node.id.clone(), age_days)),
        }
    }

    let predictor = StalenessPredictor::fit(&staleness_observations);
    let unverifiable_memories: Vec<Value> = unanchored
        .iter()
        .map(|(id, age_days)| match &predictor {
            Some(fitted) => json!({
                "id": id,
                "predictedStaleProbability":
                    (fitted.predict_stale_probability(*age_days) * 1000.0).round() / 1000.0,
            }),
            None => json!({"id": id}),
        })
        .collect();
    let staleness_prediction = match &predictor {
        Some(fitted) => json!({
            "fitted": true,
            "driftEventsObserved": fitted.events(),
            "verificationsObserved": fitted.observations(),
            "basis": "Kaplan-Meier over this sweep's anchored verdicts (stale = event, fresh = censored)",
        }),
        None => json!({
            "fitted": false,
            "reason": "insufficient verification history: predictions need at least 12 anchored verdicts including 4 observed drift events",
        }),
    };

    let mut message = if stale.is_empty() {
        format!(
            "{fresh} of {} code memories still match their source. Nothing was modified or deleted.",
            nodes.len()
        )
    } else {
        format!(
            "{} of {} code memories no longer match the code they describe. They are listed in full and left untouched - review them, do not assume they are correct.",
            stale.len(),
            nodes.len()
        )
    };
    if unchecked > 0 {
        let _ = write!(
            message,
            " {unchecked} more were not checked; raise limit (max {MAX_VERIFY_LIMIT})."
        );
    }

    Ok(json!({
        "action": "verify",
        "codebase": args.codebase,
        "repoPath": repo_root.display().to_string(),
        "checked": nodes.len(),
        "checkedByType": checked_by_type,
        "totalByType": total_by_type,
        "uncheckedByType": unchecked_by_type,
        "truncated": unchecked > 0,
        "fresh": fresh,
        "stale": stale.len(),
        "unverifiable": unanchored.len(),
        "staleMemories": stale,
        "unverifiableMemories": unverifiable_memories,
        "stalenessPrediction": staleness_prediction,
        "message": message,
    }))
}
