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
            super::memory_packet::packet(storage_bg.as_ref(), &scope, &hook_bg)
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

fn code_elsewhere_notice(
    codebase: &str,
    scope: &str,
    others: &[&code_context::ScopeCounts],
) -> String {
    let mut named: Vec<String> = others
        .iter()
        .take(ELSEWHERE_NAMED)
        .map(|row| {
            format!(
                "'{}' ({} patterns, {} decisions, {} events)",
                row.scope, row.patterns, row.decisions, row.events
            )
        })
        .collect();
    if others.len() > ELSEWHERE_NAMED {
        named.push(format!("{} more", others.len() - ELSEWHERE_NAMED));
    }
    format!(
        "codeContext: nothing for codebase '{codebase}' in scope '{scope}', but other scopes hold its code memories: {}. Read patterns and decisions with session action='codebase' params={{action:'get_context',codebase:'{codebase}',scope:<name>}}; check change records (events) with session action='codebase' params={{action:'verify',codebase:'{codebase}',scope:<name>,repoPath:<checkout>}}.",
        named.join(", ")
    )
}

fn fits_budget(result: &mut Value, bytes: usize) -> bool {
    for _ in 0..4 {
        let Ok(encoded) = serde_json::to_vec(result) else {
            return false;
        };
        let used = encoded.len().div_ceil(4);
        if u64::try_from(used).ok() == result.get("tokensUsed").and_then(Value::as_u64) {
            return used * 4 <= bytes;
        }
        if let Some(obj) = result.as_object_mut() {
            obj.insert("tokensUsed".to_string(), json!(used));
        }
    }
    serde_json::to_vec(result).is_ok_and(|encoded| encoded.len() <= bytes)
}

fn check_intention_triggered(
    intention: &vestige_core::IntentionRecord,
    ctx: &ContextSpec,
    now: DateTime<Utc>,
) -> bool {
    let Ok(Some(trigger)) = crate::tools::intention_unified::stored_prospective_trigger(intention)
    else {
        return false;
    };
    let mut prospective_ctx = vestige_core::neuroscience::ProspectiveContext::new();
    prospective_ctx.timestamp = now;
    if let Some(codebase) = &ctx.codebase {
        prospective_ctx.project_name = Some(codebase.clone());
    }
    if let Some(file) = &ctx.file {
        prospective_ctx.active_files = vec![file.clone()];
    }
    if let Some(topics) = &ctx.topics {
        prospective_ctx.active_topics.clone_from(topics);
    }
    trigger.is_triggered(&prospective_ctx, &[])
}

fn context_cwd(spec: Option<&ContextSpec>) -> Option<&str> {
    spec.and_then(|s| s.repo_path.as_deref())
        .map(str::trim)
        .filter(|cwd| !cwd.is_empty())
}

fn normalize_repo_path(raw: &str) -> String {
    raw.trim().replace('\\', "/")
}

fn push_unique(out: &mut Vec<String>, value: String) {
    if !value.is_empty() && !out.contains(&value) {
        out.push(value);
    }
}

fn path_variants(raw: &str, cwd: Option<&str>) -> Vec<String> {
    let mut out = Vec::new();
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return out;
    }
    push_unique(&mut out, trimmed.to_string());
    let slash = normalize_repo_path(trimmed);
    push_unique(&mut out, slash.clone());
    if let Some(relative) = slash.strip_prefix("./") {
        push_unique(&mut out, relative.to_string());
    }
    if let Some(cwd) = cwd {
        let cwd = normalize_repo_path(cwd).trim_end_matches('/').to_string();
        if !cwd.is_empty() {
            let prefix = format!("{cwd}/");
            push_unique(&mut out, format!("{prefix}{slash}"));
            if let Some(relative) = slash.strip_prefix(&prefix) {
                push_unique(&mut out, relative.to_string());
            }
        }
    }
    out
}

fn tags_name_file(tags: &[String], variants: &[String]) -> bool {
    tags.iter().any(|tag| {
        variants
            .iter()
            .any(|v| tag == v || tag == &format!("file:{v}"))
    })
}

fn content_names_file(content: &str, variants: &[String]) -> bool {
    content.lines().any(|line| {
        let Some(rest) = line.trim().strip_prefix("files:") else {
            return false;
        };
        let rest = rest.split("(+").next().unwrap_or(rest);
        rest.split(',').any(|tok| {
            let token = normalize_repo_path(tok);
            !token.is_empty()
                && variants
                    .iter()
                    .any(|v| v == &token || normalize_repo_path(v) == token)
        })
    })
}

fn anchor_names_file(file_path: &str, variants: &[String]) -> bool {
    let slash = normalize_repo_path(file_path);
    variants
        .iter()
        .any(|v| file_path == v || slash == *v || slash == normalize_repo_path(v))
}

fn strata_node_selectable(
    storage: &Storage,
    node: &KnowledgeNode,
    scope: &str,
    superseded: &HashSet<String>,
    now: DateTime<Utc>,
) -> bool {
    !superseded.contains(&node.id)
        && node.valid_from.is_none_or(|t| t <= now)
        && node.valid_until.is_none_or(|t| t > now)
        && storage.node_is_in_scope(&node.id, scope).unwrap_or(false)
}

fn file_hit_rank_and_label(node: &KnowledgeNode) -> (u8, String) {
    if node.node_type == "bug" {
        (0, "bug".to_string())
    } else if node.node_type == "failure" || super::backfill::looks_like_failure(node) {
        (0, "failure".to_string())
    } else if node.node_type == "decision" {
        (1, "decision".to_string())
    } else {
        (2, node.node_type.clone())
    }
}

fn strata_changed_file_lines(
    storage: &Storage,
    scope: &str,
    files: &[String],
    cwd: Option<&str>,
    superseded: &HashSet<String>,
) -> Vec<(String, String)> {
    let mut variants = Vec::new();
    for file in files {
        for v in path_variants(file, cwd) {
            push_unique(&mut variants, v);
        }
    }
    if variants.is_empty() {
        return Vec::new();
    }

    let mut nodes: HashMap<String, KnowledgeNode> = HashMap::new();
    for variant in &variants {
        for query in [format!("file:{variant}"), variant.clone()] {
            let resolved = storage.resolve_handle(&query);
            if resolved.exact {
                for id in resolved.ids {
                    if !nodes.contains_key(&id)
                        && let Ok(Some(node)) = storage.get_node(&id)
                    {
                        nodes.insert(id, node);
                    }
                }
            }
        }
    }

    let mut offset = 0i32;
    while let Ok(batch) = storage.get_all_nodes_in_scope(scope, 500, offset) {
        let count = batch.len();
        if count == 0 {
            break;
        }
        let ids: Vec<String> = batch.iter().map(|n| n.id.clone()).collect();
        let anchors = storage.code_anchors_for_nodes(&ids).unwrap_or_default();
        for node in batch {
            let touches = tags_name_file(&node.tags, &variants)
                || content_names_file(&node.content, &variants)
                || anchors.get(&node.id).is_some_and(|rows| {
                    rows.iter()
                        .any(|a| anchor_names_file(&a.file_path, &variants))
                });
            if touches {
                nodes.insert(node.id.clone(), node);
            }
        }
        let next = offset.saturating_add(500);
        if count < 500 || next == offset {
            break;
        }
        offset = next;
    }

    let now = Utc::now();
    let mut hits: Vec<KnowledgeNode> = nodes
        .into_values()
        .filter(|node| strata_node_selectable(storage, node, scope, superseded, now))
        .collect();
    hits.sort_by(|a, b| {
        file_hit_rank_and_label(a)
            .0
            .cmp(&file_hit_rank_and_label(b).0)
            .then_with(|| a.id.cmp(&b.id))
    });
    hits.into_iter()
        .map(|node| {
            let (_, label) = file_hit_rank_and_label(&node);
            let line = format!(
                "- [{}] ({label}) {}",
                node.id,
                first_sentence(&node.content)
            );
            (node.id, line)
        })
        .collect()
}

fn strata_prediction_lines(
    storage: &Storage,
    args: &SessionContextArgs,
    scope: &str,
    cwd: Option<&str>,
    superseded: &HashSet<String>,
) -> Vec<(String, String)> {
    let mut targets = Vec::new();
    if let Some(file) = args.context.as_ref().and_then(|s| s.file.as_deref()) {
        for v in path_variants(file, cwd) {
            push_unique(&mut targets, v);
        }
    }
    if let Some(files) = &args.changed_files {
        for file in files {
            for v in path_variants(file, cwd) {
                push_unique(&mut targets, v);
            }
        }
    }
    if targets.is_empty() {
        return Vec::new();
    }

    let now = Utc::now();
    let mut seen = HashSet::new();
    let mut ranked: Vec<(f64, String, String)> = Vec::new();
    let codebase = args.context.as_ref().and_then(|s| s.codebase.as_ref());
    for file in targets.into_iter().take(16) {
        let mut context = json!({"current_file": file});
        if let Some(obj) = context.as_object_mut() {
            if let Some(cb) = codebase {
                obj.insert("codebase".to_string(), Value::String(cb.clone()));
            }
            if let Some(cwd) = cwd {
                obj.insert("cwd".to_string(), Value::String(cwd.to_string()));
            }
        }
        let Ok(predicted) = crate::strata_memory::ghostlink::predict(storage, Some(&context))
        else {
            continue;
        };
        let Some(rows) = predicted.get("predictions").and_then(Value::as_array) else {
            continue;
        };
        for row in rows {
            let Some(id) = row.get("memory_id").and_then(Value::as_str) else {
                continue;
            };
            if !seen.insert(id.to_string()) {
                continue;
            }
            let Ok(Some(node)) = storage.get_node(id) else {
                continue;
            };
            if !strata_node_selectable(storage, &node, scope, superseded, now) {
                continue;
            }
            let preview = row
                .get("content_preview")
                .and_then(Value::as_str)
                .filter(|t| !t.is_empty())
                .map_or_else(|| first_sentence(&node.content), str::to_string);
            let confidence = row.get("confidence").and_then(Value::as_f64).unwrap_or(0.0);
            ranked.push((confidence, id.to_string(), format!("- [{id}] {preview}")));
        }
    }
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    ranked.into_iter().map(|(_, id, line)| (id, line)).collect()
}

fn budget_id_lines(
    lines: Vec<(String, String)>,
    char_count: &mut usize,
    budget_chars: usize,
    expandable_ids: &mut Vec<String>,
    seen_ids: &mut HashSet<String>,
) -> Vec<String> {
    let mut kept = Vec::new();
    for (id, line) in lines {
        let line_len = line.len() + 1;
        if *char_count + line_len > budget_chars {
            expandable_ids.push(id);
        } else {
            *char_count += line_len;
            seen_ids.insert(id);
            kept.push(line);
        }
    }
    kept
}
