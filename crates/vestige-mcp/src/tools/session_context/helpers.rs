use super::{
    ContextSpec, DateTime, ELSEWHERE_NAMED, HashMap, HashSet, KnowledgeNode, SessionContextArgs,
    Storage, Utc, Value, code_context, first_sentence, json,
};

pub(super) fn code_elsewhere_notice(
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

pub(super) fn fits_budget(result: &mut Value, bytes: usize) -> bool {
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

pub(super) fn check_intention_triggered(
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

pub(super) fn context_cwd(spec: Option<&ContextSpec>) -> Option<&str> {
    spec.and_then(|s| s.repo_path.as_deref())
        .map(str::trim)
        .filter(|cwd| !cwd.is_empty())
}

pub(super) fn normalize_repo_path(raw: &str) -> String {
    raw.trim().replace('\\', "/")
}

pub(super) fn push_unique(out: &mut Vec<String>, value: String) {
    if !value.is_empty() && !out.contains(&value) {
        out.push(value);
    }
}

pub(super) fn path_variants(raw: &str, cwd: Option<&str>) -> Vec<String> {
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

pub(super) fn tags_name_file(tags: &[String], variants: &[String]) -> bool {
    tags.iter().any(|tag| {
        variants
            .iter()
            .any(|v| tag == v || tag == &format!("file:{v}"))
    })
}

pub(super) fn content_names_file(content: &str, variants: &[String]) -> bool {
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

pub(super) fn anchor_names_file(file_path: &str, variants: &[String]) -> bool {
    let slash = normalize_repo_path(file_path);
    variants
        .iter()
        .any(|v| file_path == v || slash == *v || slash == normalize_repo_path(v))
}

pub(super) fn strata_node_selectable(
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

pub(super) fn file_hit_rank_and_label(node: &KnowledgeNode) -> (u8, String) {
    if node.node_type == "bug" {
        (0, "bug".to_string())
    } else if node.node_type == "failure" || super::super::backfill::looks_like_failure(node) {
        (0, "failure".to_string())
    } else if node.node_type == "decision" {
        (1, "decision".to_string())
    } else {
        (2, node.node_type.clone())
    }
}

pub(super) fn strata_changed_file_lines(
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

pub(super) fn strata_prediction_lines(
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

pub(super) fn budget_id_lines(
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
