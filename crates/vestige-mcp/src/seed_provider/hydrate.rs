use super::{
    BTreeSet, CompiledRuleSet, EdgeDirection, EdgeKind, GuardEvalRequest, MAX_COMPILED_SUMMARIES,
    MAX_FILE_ANCHORS, MAX_INTENTIONS, MAX_PINNED, MAX_RATIONALE_NODE_CHARS, NodeRecord, Path,
    PathBuf, RuleEngine, StrataHydrationContext, StrataStore, Value, json, sanitize_channel_text,
};

pub(super) fn resolve_data_dir() -> Option<PathBuf> {
    std::env::var("VESTIGE_DATA_DIR")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .or_else(vestige_core::data_dir::default_data_dir)
}

pub(super) fn hydrate_compiled_rules(
    req: &GuardEvalRequest,
    compiled: &CompiledRuleSet,
    ctx: &mut StrataHydrationContext,
) {
    if compiled.rules.is_empty() {
        return;
    }
    let engine = RuleEngine::new(compiled);
    ctx.compiled_violations = engine.evaluate_tool_payload(
        &req.tool_name,
        req.file_path.as_deref(),
        (!req.payload_json.is_empty()).then_some(req.payload_json.as_str()),
        req.command.as_deref(),
        req.cwd.as_deref().map(Path::new),
    );
    ctx.compiled_violations.extend(engine.evaluate_tool_order(
        &req.tool_name,
        req.command.as_deref(),
        &req.completed_tools,
    ));
    for rule in compiled.rules.iter().take(MAX_COMPILED_SUMMARIES) {
        ctx.compiled_rule_summaries.push(format!(
            "{} ({}): {}",
            sanitize_channel_text(&rule.rule_id, 32),
            sanitize_channel_text(&rule.source_memory_id, 28),
            sanitize_channel_text(&rule.summary, 110)
        ));
    }
}

pub(super) fn build_file_tags(
    cwd: Option<&str>,
    file_path: Option<&str>,
    command: Option<&str>,
) -> Vec<String> {
    let mut tags: BTreeSet<String> = BTreeSet::new();
    let cwd_norm = cwd.map(|c| c.replace('\\', "/").trim_end_matches('/').to_string());
    let mut add_path = |raw: &str| {
        let clean = raw.trim().trim_matches(['"', '\'']).replace('\\', "/");
        if clean.is_empty() || clean == "none" {
            return;
        }
        tags.insert(format!("file:{clean}"));
        if let Some(ref root) = cwd_norm
            && let Some(rel) = clean.strip_prefix(root).map(|s| s.trim_start_matches('/'))
            && !rel.is_empty()
        {
            tags.insert(format!("file:{rel}"));
        }
    };

    if let Some(fp) = file_path {
        add_path(fp);
    }
    if let Some(cmd) = command {
        for tok in cmd.split_whitespace().take(12) {
            let has_ext = Path::new(tok).extension().is_some_and(|ext| {
                ext.eq_ignore_ascii_case("rs") || ext.eq_ignore_ascii_case("py")
            });
            if tok.contains(['/', '\\']) || has_ext {
                add_path(tok);
            }
        }
    }
    tags.into_iter().take(2).collect()
}

pub(super) fn classify_hydrated_node<'a>(
    id: &str,
    content: &str,
    mut tags: impl Iterator<Item = &'a str>,
    edge_labels: &[String],
    is_file_query: bool,
    dedup: bool,
    ctx: &mut StrataHydrationContext,
) {
    let tag_vec: Vec<&str> = tags.by_ref().collect();
    if tag_vec
        .iter()
        .any(|t| t.starts_with("fail-") || *t == "unresolved")
    {
        ctx.has_unresolved_failure = true;
    }
    let clean_id = sanitize_channel_text(id, 32);
    let clean_body = sanitize_channel_text(content, MAX_RATIONALE_NODE_CHARS);
    if tag_vec.contains(&"owner-waiver") {
        if !dedup || !ctx.waivers.iter().any(|(k, _)| k == &clean_id) {
            ctx.waivers.push((clean_id, clean_body));
        }
    } else if tag_vec
        .iter()
        .any(|t| matches!(*t, "antibody" | "strata-antibody" | "op-antibody"))
    {
        if !dedup || !ctx.antibodies.iter().any(|(k, _)| k == &clean_id) {
            ctx.antibodies.push((clean_id, clean_body));
        }
    } else if is_file_query {
        if (dedup || ctx.file_anchors.len() < MAX_FILE_ANCHORS)
            && (!dedup || !ctx.file_anchors.iter().any(|(k, _, _)| k == &clean_id))
        {
            ctx.file_anchors
                .push((clean_id, clean_body, edge_labels.to_vec()));
        }
    } else if ctx.pinned_rules.len() < MAX_PINNED
        && (!dedup || !ctx.pinned_rules.iter().any(|(k, _)| k == &clean_id))
    {
        ctx.pinned_rules.push((clean_id, clean_body));
    }
}

pub(super) fn hydrate_via_owner_ipc(
    data_dir: &Path,
    file_tags: &[String],
    ctx: &mut StrataHydrationContext,
) {
    if let Ok(intent_val) = crate::attach::call_tool_blocking(
        data_dir,
        "session",
        json!({ "action": "check_intentions" }),
    ) {
        for key in ["triggered", "pending"] {
            if let Some(arr) = intent_val.get(key).and_then(Value::as_array) {
                for item in arr {
                    if ctx.active_intentions.len() >= MAX_INTENTIONS {
                        break;
                    }
                    if item.get("status").and_then(Value::as_str) == Some("active")
                        && let Some(desc) = item.get("description").and_then(Value::as_str)
                    {
                        ctx.active_intentions.push(sanitize_channel_text(desc, 140));
                    }
                }
            }
        }
    }

    for handle in [
        "pinned",
        "antibody",
        "strata-antibody",
        "op-antibody",
        "owner-waiver",
    ] {
        if let Ok(val) = crate::attach::call_tool_blocking(
            data_dir,
            "recall",
            json!({ "handle": handle, "detail_level": "full", "limit": 6 }),
        ) {
            ingest_recall_nodes(&val, ctx, false);
        }
    }

    for tag in file_tags {
        if ctx.file_anchors.len() >= MAX_FILE_ANCHORS {
            break;
        }
        if let Ok(file_val) = crate::attach::call_tool_blocking(
            data_dir,
            "recall",
            json!({ "handle": tag, "detail_level": "full", "limit": 4 }),
        ) {
            ingest_recall_nodes(&file_val, ctx, true);
        }
    }
}

pub(super) fn ingest_recall_nodes(
    val: &Value,
    ctx: &mut StrataHydrationContext,
    is_file_query: bool,
) {
    let mut edge_labels: Vec<String> = Vec::new();
    if let Some(neighbors) = val.get("neighbors").and_then(Value::as_array) {
        for edge in neighbors {
            if let Some(link) = edge.get("link_type").and_then(Value::as_str) {
                if link == "reopened" {
                    ctx.has_unresolved_failure = true;
                }
                if !edge_labels.iter().any(|l| l == link) && edge_labels.len() < 4 {
                    edge_labels.push(link.to_string());
                }
            }
        }
    }

    let Some(nodes) = val.get("nodes").and_then(Value::as_array) else {
        return;
    };
    for node in nodes {
        let (Some(id), Some(content)) = (
            node.get("id").and_then(Value::as_str),
            node.get("content").and_then(Value::as_str),
        ) else {
            continue;
        };
        let tags = node
            .get("tags")
            .and_then(Value::as_array)
            .map_or(&[] as &[Value], Vec::as_slice)
            .iter()
            .filter_map(Value::as_str);
        classify_hydrated_node(id, content, tags, &edge_labels, is_file_query, false, ctx);
    }
}

pub(super) fn hydrate_via_local_store(
    data_dir: &Path,
    file_tags: &[String],
    ctx: &mut StrataHydrationContext,
) {
    let Ok(store) = StrataStore::open(data_dir) else {
        return;
    };

    let mut active: Vec<_> = store
        .intentions()
        .into_iter()
        .filter(|i| i.status == "active")
        .collect();
    active.sort_by(|a, b| {
        b.priority
            .cmp(&a.priority)
            .then_with(|| b.created_at_ms.cmp(&a.created_at_ms))
    });
    for intent in active.into_iter().take(MAX_INTENTIONS) {
        ctx.active_intentions
            .push(sanitize_channel_text(&intent.content, 140));
    }

    let push_rec =
        |node: &NodeRecord, labels: &[String], ctx: &mut StrataHydrationContext, is_file: bool| {
            if node.is_live() {
                classify_hydrated_node(
                    &node.id,
                    &node.content,
                    node.tags.iter().map(String::as_str),
                    labels,
                    is_file,
                    true,
                    ctx,
                );
            }
        };

    for tag in ["owner-waiver", "antibody", "strata-antibody", "op-antibody"] {
        for id in store.live_node_ids_with_tag(tag) {
            if let Some(node) = store.get_node(&id) {
                push_rec(&node, &[], ctx, false);
            }
        }
    }
    for id in store
        .live_node_ids_with_tag("pinned")
        .into_iter()
        .take(MAX_PINNED)
    {
        if let Some(node) = store.get_node(&id) {
            push_rec(&node, &[], ctx, false);
        }
    }
    for tag in file_tags {
        for id in store.live_node_ids_with_tag(tag) {
            if ctx.file_anchors.len() >= MAX_FILE_ANCHORS {
                break;
            }
            if let Some(node) = store.get_node(&id) {
                let mut labels: Vec<String> = Vec::new();
                for edge in store.get_edges_for(&id, EdgeDirection::Both, None) {
                    if edge.link_type == EdgeKind::Reopened.as_str() {
                        ctx.has_unresolved_failure = true;
                    }
                    if !labels.contains(&edge.link_type) && labels.len() < 4 {
                        labels.push(edge.link_type);
                    }
                }
                push_rec(&node, &labels, ctx, true);
            }
        }
    }
}
