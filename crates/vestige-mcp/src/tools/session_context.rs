//! Session Context Tool — One-call token-budgeted session initialization.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use tokio::sync::Mutex;

use chrono::{DateTime, Duration, Utc};
use serde::Deserialize;
use serde_json::{Value, json};

use super::code_context;
use crate::cognitive::CognitiveEngine;
use vestige_core::{KnowledgeNode, OutputConfig, Storage};

#[path = "session_context/helpers.rs"]
mod helpers;
use helpers::{
    budget_id_lines, check_intention_triggered, code_elsewhere_notice, context_cwd, fits_budget,
    strata_changed_file_lines, strata_prediction_lines,
};

const ELSEWHERE_NAMED: usize = 5;

pub fn schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "memory_hook": {
                "type": "object",
                "description": "Read-only hook packet: exact-token BM25 full records, about 3000 tokens.",
                "properties": {
                    "prompt": {"type": "string", "maxLength": 65536},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 24},
                    "trigger": {"type": "object"}
                }
            },
            "queries": {
                "type": "array",
                "items": {"type": "string"},
                "maxItems": 16,
                "description": "Legacy engine only: search queries to run (default [\"user preferences\"]). Strata ignores them with a notice; use recall with an exact handle."
            },
            "token_budget": {
                "type": "integer",
                "description": "Serialized response budget in estimated tokens (UTF-8 bytes / 4, rounded up; not a model tokenizer). Includes metadata. Default: 1000.",
                "default": 1000,
                "minimum": 100,
                "maximum": 100_000
            },
            "scope": {"type": "string", "description": "Memory namespace (default: user)"},
            "context": {
                "type": "object",
                "description": "Current context for intention matching and code evidence",
                "properties": {
                    "codebase": {"type": "string"},
                    "repoPath": {"type": "string", "description": "Explicit checkout for code evidence; unavailable when omitted"},
                    "topics": {"type": "array", "items": {"type": "string"}},
                    "file": {"type": "string"}
                }
            },
            "include_status": {"type": "boolean", "description": "Include store status (default: true)", "default": true},
            "include_intentions": {"type": "boolean", "description": "Include triggered intentions (default: true)", "default": true},
            "include_predictions": {
                "type": "boolean",
                "description": "Include predicted memories (default: true). On Strata, ghostlink predict ranks exact code anchors for context.file and changed_files. An explicit true with no anchor returns a notice.",
                "default": true
            },
            "changed_files": {
                "type": "array",
                "items": {"type": "string"},
                "maxItems": 200,
                "description": "Repository-relative paths changed in this working tree. On Strata, memories with an exact file:<path> handle, an exact path tag, a code anchor on that path, or a git-commit files: entry equal to the path are listed (failure, bug, and decision memories first). When none match, the response carries a notice. Absent = section skipped."
            },
            "format": {
                "type": "string",
                "enum": ["capsule"],
                "description": "capsule: a byte-stable projection of the log head (exact handles only). Other calls omit this."
            },
            "source": {
                "type": "string",
                "enum": ["startup", "resume", "clear", "compact", "fork"],
                "description": "Session boundary for format=capsule. Any other value yields an empty body."
            },
            "mode": {"type": "string", "description": "Work mode for format=capsule: normal, merge, rebase or bisect."},
            "branch": {"type": "string"},
            "head_commit": {"type": "string"},
            "since": {"type": "integer", "description": "Log seq of the previous capsule head. resume and fork emit records created after it."},
            "codebase": {"type": "string", "description": "Exact codebase:<name> tag filter for format=capsule."}
        }
    })
}

#[derive(Debug, Deserialize, Default)]
struct SessionContextArgs {
    memory_hook: Option<Value>,
    queries: Option<Vec<String>>,
    token_budget: Option<i32>,
    scope: Option<String>,
    context: Option<ContextSpec>,
    include_status: Option<bool>,
    include_intentions: Option<bool>,
    include_predictions: Option<bool>,
    #[serde(default, alias = "changedFiles")]
    changed_files: Option<Vec<String>>,
}

#[derive(Debug, Deserialize, Default)]
struct ContextSpec {
    #[serde(rename = "repoPath", alias = "repo_path")]
    repo_path: Option<String>,
    codebase: Option<String>,
    topics: Option<Vec<String>>,
    file: Option<String>,
}

fn first_sentence(content: &str) -> String {
    let content = content.trim();
    let end = content
        .find(". ")
        .map(|i| i + 1)
        .or_else(|| content.find('\n'))
        .unwrap_or(content.len())
        .min(150);
    let end = content.floor_char_boundary(end);
    content.get(..end).unwrap_or(content).to_string()
}

pub async fn execute(
    storage: &Arc<Storage>,
    cognitive: &Arc<Mutex<CognitiveEngine>>,
    output_config: &OutputConfig,
    args: Option<Value>,
) -> Result<Value, String> {
    if args
        .as_ref()
        .and_then(|v| v.get("format"))
        .and_then(Value::as_str)
        == Some("capsule")
    {
        return crate::capsule::session_tool(storage.as_ref(), args.as_ref());
    }
    let args: SessionContextArgs = match args {
        Some(v) => serde_json::from_value(v).map_err(|e| format!("Invalid arguments: {e}"))?,
        None => SessionContextArgs::default(),
    };
    if let Some(hook) = &args.memory_hook {
        let scope = args.scope.as_deref().unwrap_or("user").trim().to_string();
        if scope.is_empty() || scope.len() > 200 || scope.chars().any(char::is_control) {
            return Err("invalid hook scope".into());
        }
        let storage_bg = Arc::clone(storage);
        let hook_bg = hook.clone();
        return tokio::task::spawn_blocking(move || {
            super::memory_packet::packet_all_stores(storage_bg.as_ref(), &scope, &hook_bg)
        })
        .await
        .map_err(|e| format!("memory_hook worker failed: {e}"))?;
    }

    let _ = cognitive;
    let per_query_limit = output_config.resolve_limit(None, 5).clamp(1, 25);
    let show_dates = output_config.show_timestamps;
    let token_budget =
        usize::try_from(args.token_budget.unwrap_or(1000).clamp(100, 100_000)).unwrap_or(1000);
    let budget_chars = token_budget * 4;
    let include_status = args.include_status.unwrap_or(true);
    let include_intentions = args.include_intentions.unwrap_or(true);
    let include_predictions = args.include_predictions.unwrap_or(true);

    let is_strata = crate::strata_memory::is_strata_backend(storage.as_ref());
    let mut notices: Vec<String> = Vec::new();
    let queries = args.queries.clone().unwrap_or_else(|| {
        if is_strata {
            Vec::new()
        } else {
            vec!["user preferences".to_string()]
        }
    });
    if queries.len() > 16 {
        return Err("At most 16 startup queries are supported per call".into());
    }
    let queries = if is_strata && !queries.is_empty() {
        notices.push(format!(
            "queries ignored ({}): Strata finds memories by exact handle only. Call recall with a full memory id or an exact tag instead.",
            queries.len()
        ));
        Vec::new()
    } else {
        queries
    };

    let scope = args.scope.as_deref().unwrap_or("user").trim();
    if scope.is_empty() || scope.len() > 200 || scope.chars().any(char::is_control) {
        return Err("scope must be a non-empty identifier of at most 200 visible bytes".into());
    }
    let superseded = storage.superseded_node_ids().map_err(|e| e.to_string())?;
    let cwd = context_cwd(args.context.as_ref());

    let changed_hits = if is_strata && let Some(files) = args.changed_files.as_deref() {
        let lines = strata_changed_file_lines(storage.as_ref(), scope, files, cwd, &superseded);
        if lines.is_empty() {
            notices.push(
                "changed_files ignored: open-failure matching is not available on Strata."
                    .to_string(),
            );
        }
        lines
    } else {
        Vec::new()
    };

    let prediction_hits = if is_strata && include_predictions {
        let lines = strata_prediction_lines(storage.as_ref(), &args, scope, cwd, &superseded);
        if lines.is_empty() && args.include_predictions == Some(true) {
            notices.push("predictions are not available on Strata.".to_string());
        }
        lines
    } else {
        Vec::new()
    };

    let mut code_items: Vec<Value> = Vec::new();
    let mut context_parts: Vec<String> = Vec::new();
    let mut expandable_ids: Vec<String> = Vec::new();
    let mut char_count = 0usize;
    let mut seen_ids = HashSet::new();
    let mut memory_lines: Vec<String> = Vec::new();

    for query in queries.iter().take(16) {
        let results = storage
            .hybrid_search(query, per_query_limit, 0.3, 0.7)
            .map_err(|e| e.to_string())?;
        for r in results {
            let now = Utc::now();
            if !storage
                .node_is_in_scope(&r.node.id, scope)
                .map_err(|e| e.to_string())?
                || superseded.contains(&r.node.id)
                || r.node.valid_from.is_some_and(|t| t > now)
                || r.node.valid_until.is_some_and(|t| t <= now)
                || seen_ids.contains(&r.node.id)
            {
                continue;
            }
            if code_context::is_code_memory(&r.node) {
                let project = args.context.as_ref().and_then(|c| c.codebase.as_deref());
                if project.is_none_or(|cb| r.node.tags.contains(&format!("codebase:{cb}"))) {
                    code_items.push(json!({
                        "id": r.node.id,
                        "kind": r.node.node_type,
                        "summary": code_context::summary(&r.node.content)
                    }));
                    seen_ids.insert(r.node.id);
                }
                continue;
            }
            let summary = first_sentence(&r.node.content);
            let line = if show_dates {
                format!(
                    "- [{}] ({}) {summary}",
                    r.node.id,
                    r.node.updated_at.format("%b %d, %Y")
                )
            } else {
                format!("- [{}] {summary}", r.node.id)
            };
            let line_len = line.len() + 1;
            if char_count + line_len > budget_chars {
                expandable_ids.push(r.node.id.clone());
            } else {
                memory_lines.push(line);
                char_count += line_len;
            }
            seen_ids.insert(r.node.id);
        }
    }

    if !memory_lines.is_empty() {
        context_parts.push(format!("**Memories:**\n{}", memory_lines.join("\n")));
    }
    for (heading, hits) in [
        ("**Changed files:**", changed_hits),
        ("**Predicted:**", prediction_hits),
    ] {
        let kept = budget_id_lines(
            hits,
            &mut char_count,
            budget_chars,
            &mut expandable_ids,
            &mut seen_ids,
        );
        if !kept.is_empty() {
            context_parts.push(format!("{heading}\n{}", kept.join("\n")));
        }
    }

    if include_intentions {
        let intentions = storage
            .get_active_intentions_in_scope(scope)
            .map_err(|e| e.to_string())?;
        let now = Utc::now();
        let empty_context = ContextSpec::default();
        let ctx = args.context.as_ref().unwrap_or(&empty_context);
        let mut triggered_lines: Vec<String> = Vec::new();
        for intention in &intentions {
            let is_overdue = intention.deadline.is_some_and(|d| d < now);
            if is_overdue
                || check_intention_triggered(intention, ctx, now)
                || intention.priority >= 3
            {
                let priority_str = match intention.priority {
                    4 => " (critical)",
                    3 => " (high)",
                    _ => "",
                };
                let deadline_str = intention
                    .deadline
                    .map_or_default(|d| format!(" [due {}]", d.format("%b %d, %Y")));
                let overdue_str = if is_overdue { " OVERDUE" } else { "" };
                let line = format!(
                    "- [{}] {}{priority_str}{deadline_str}{overdue_str}",
                    intention.id,
                    first_sentence(&intention.content),
                );
                let line_len = line.len() + 1;
                if char_count + line_len <= budget_chars {
                    triggered_lines.push(line);
                    char_count += line_len;
                }
            }
        }
        if !triggered_lines.is_empty() {
            context_parts.push(format!("**Triggered:**\n{}", triggered_lines.join("\n")));
        }
    }

    let stats = storage.get_stats().map_err(|e| e.to_string())?;
    let status = if stats.total_nodes == 0 {
        "empty"
    } else if stats.average_retention < 0.3 {
        "critical"
    } else if stats.average_retention < 0.5 {
        "degraded"
    } else {
        "healthy"
    };

    let last_dream = storage.get_last_dream().ok().flatten();
    let saves_since_last_dream = last_dream.map_or(stats.total_nodes, |dt| {
        storage.count_memories_since(dt).unwrap_or(0)
    });
    let now = Utc::now();
    let needs_dream =
        last_dream.is_none_or(|dt| now - dt > Duration::hours(24) || saves_since_last_dream > 50);
    let needs_backup = storage
        .last_backup_timestamp()
        .is_none_or(|dt| now - dt > Duration::days(7));
    let needs_gc = status == "degraded" || status == "critical";

    if include_status {
        let status_line = format!("**Status:** {} memories | {status}", stats.total_nodes);
        if char_count + status_line.len() < budget_chars {
            char_count += status_line.len() + 1;
            context_parts.push(status_line);
        }
        let mut needs = Vec::new();
        if needs_dream {
            needs.push("dream");
        }
        if needs_backup {
            needs.push("backup");
        }
        if needs_gc {
            needs.push("gc");
        }
        if !needs.is_empty() {
            let needs_line = format!("**Needs:** {}", needs.join(", "));
            if char_count + needs_line.len() < budget_chars {
                context_parts.push(needs_line);
            }
        }
    }

    let mut code_elsewhere: Option<Value> = None;
    if let Some(codebase) = args.context.as_ref().and_then(|c| c.codebase.as_deref()) {
        for kind in ["pattern", "decision"] {
            for node in code_context::current_nodes(storage, kind, Some(codebase), scope, 3)? {
                if seen_ids.insert(node.id.clone()) {
                    code_items.push(json!({
                        "id": node.id,
                        "kind": kind,
                        "summary": code_context::summary(&node.content)
                    }));
                }
            }
        }
        if code_items.is_empty()
            && let Ok(rows) = code_context::code_scopes(storage, Some(codebase))
        {
            let others: Vec<&code_context::ScopeCounts> =
                rows.iter().filter(|row| row.scope != scope).collect();
            if !others.is_empty() {
                notices.push(code_elsewhere_notice(codebase, scope, &others));
                code_elsewhere = Some(Value::Array(others.iter().map(|row| row.json()).collect()));
            }
        }
    }

    let repo_path = args.context.as_ref().and_then(|c| c.repo_path.as_deref());
    let verification =
        code_context::annotate_with(storage, &mut code_items, repo_path, true, false)?;
    let header = format!("## Session ({} memories, {status})", stats.total_nodes);
    let initially_omitted = expandable_ids.len();
    let codebase_label = args.context.as_ref().and_then(|c| c.codebase.as_deref());
    let mut result = json!({
        "context": "",
        "profile": output_config.profile.as_str(),
        "tokensUsed": 0,
        "tokenBudget": token_budget,
        "budgetUnit": "utf8_bytes_div_4_ceiling",
        "expandable": expandable_ids,
        "omitted": initially_omitted,
        "codeContext": {"scope": scope, "codebase": codebase_label, "verification": verification, "items": code_items},
        "automationTriggers": {"needsDream": needs_dream, "needsBackup": needs_backup, "needsGc": needs_gc},
    });
    if let Some(elsewhere) = code_elsewhere
        && let Some(code_ctx) = result.get_mut("codeContext").and_then(Value::as_object_mut)
    {
        code_ctx.insert("elsewhere".to_string(), elsewhere);
    }
    if !notices.is_empty()
        && let Some(obj) = result.as_object_mut()
    {
        obj.insert("notices".to_string(), json!(notices));
    }

    loop {
        let code_lines: Vec<String> = result
            .get("codeContext")
            .and_then(|c| c.get("items"))
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .map(|item| {
                format!(
                    "- [{}] [{} / {}] {}",
                    item.get("id").and_then(Value::as_str).unwrap_or(""),
                    item.get("kind").and_then(Value::as_str).unwrap_or("code"),
                    item.get("evidence")
                        .and_then(|e| e.get("state"))
                        .and_then(Value::as_str)
                        .unwrap_or("unavailable"),
                    item.get("summary").and_then(Value::as_str).unwrap_or("")
                )
            })
            .collect();
        let mut sections = vec![header.clone()];
        if !code_lines.is_empty() {
            sections.push(format!(
                "**Code evidence ({}):**\n{}",
                codebase_label.unwrap_or("query"),
                code_lines.join("\n")
            ));
        }
        sections.extend(context_parts.iter().cloned());
        if let Some(obj) = result.as_object_mut() {
            obj.insert("context".to_string(), Value::String(sections.join("\n\n")));
        }
        if fits_budget(&mut result, budget_chars) {
            break;
        }
        let bump_omitted = |res: &mut Value| {
            let next = res.get("omitted").and_then(Value::as_u64).unwrap_or(0) + 1;
            if let Some(obj) = res.as_object_mut() {
                obj.insert("omitted".to_string(), json!(next));
            }
        };
        if context_parts.pop().is_some() {
            bump_omitted(&mut result);
            continue;
        }
        if let Some(item) = result
            .get_mut("codeContext")
            .and_then(|c| c.get_mut("items"))
            .and_then(Value::as_array_mut)
            .and_then(Vec::pop)
        {
            if let Some(id_val) = item.get("id").cloned()
                && let Some(expandable) = result.get_mut("expandable").and_then(Value::as_array_mut)
            {
                expandable.push(id_val);
            }
            bump_omitted(&mut result);
            continue;
        }
        if result
            .get_mut("expandable")
            .and_then(Value::as_array_mut)
            .and_then(Vec::pop)
            .is_some()
            || result
                .as_object_mut()
                .and_then(|obj| obj.remove("codeContext"))
                .is_some()
        {
            continue;
        }
        if let Some(obj) = result.as_object_mut() {
            obj.insert(
                "context".to_string(),
                json!("Context omitted to fit budget; increase token_budget."),
            );
            obj.remove("automationTriggers");
        }
        fits_budget(&mut result, budget_chars);
        break;
    }

    let rendered = result.get("context").and_then(Value::as_str).unwrap_or("");
    let mut visible: Vec<&str> = seen_ids
        .iter()
        .filter(|id| rendered.contains(id.as_str()))
        .map(String::as_str)
        .collect();
    visible.sort_unstable();
    let _ = storage.record_batch_retrieval(&visible);
    Ok(result)
}
