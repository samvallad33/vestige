use super::{
    ALLOWED_NODE_TYPES, AnchorDraft, DecisionWhy, HAS_DECISION_WHY_TAG, HAS_RESEARCH_WHY_TAG, Map,
    RememberArgs, Storage, Value, effective_node_type, embed_research_why, ensure_json_tags,
    extract_research_why_fields, json, push_unique,
};

pub(super) fn embed_item_rationale(item: &mut Value, batch_fallback_src: &str) {
    let item_content = item
        .get("content")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    if let Ok(dw) = DecisionWhy::validate_required(item, &item_content)
        && let Some(item_obj) = item.as_object_mut()
    {
        item_obj.insert(
            "content".to_string(),
            Value::String(dw.embed_into_content(&item_content)),
        );
        ensure_json_tags(item_obj, dw.index_tags());
    } else if let Some((mut src_txt, ev_txt, imp_txt)) =
        extract_research_why_fields(item, &item_content)
        && let Some(item_obj) = item.as_object_mut()
    {
        if src_txt.is_empty() && !batch_fallback_src.is_empty() {
            src_txt = batch_fallback_src.to_string();
        }
        if src_txt.is_empty() || ev_txt.is_empty() || imp_txt.is_empty() {
            return;
        }
        if item_obj
            .get("source")
            .and_then(Value::as_str)
            .is_none_or(|s| s.trim().is_empty())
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
        ensure_json_tags(item_obj, [HAS_RESEARCH_WHY_TAG]);
    }
}

pub(super) fn normalize_file_anchor(raw: &str) -> String {
    let trimmed = raw.trim().replace('\\', "/");
    let without_dot = trimmed.strip_prefix("./").unwrap_or(&trimmed);
    let before_sym = without_dot.split("::").next().unwrap_or(without_dot);
    AnchorDraft::parse(before_sym).file_path.trim().to_string()
}

pub(super) fn normalize_obj_node_type(
    obj: &mut Map<String, Value>,
    prefix: &str,
) -> Result<(), String> {
    let nt = obj
        .get("node_type")
        .or_else(|| obj.get("nodeType"))
        .and_then(Value::as_str)
        .map(|s| s.trim().to_ascii_lowercase());
    if let Some(nt) = nt {
        if !ALLOWED_NODE_TYPES.contains(&nt.as_str()) {
            return Err(format!(
                "INVALID_NODE_TYPE: {prefix}unsupported node_type '{nt}'; allowed: {ALLOWED_NODE_TYPES:?}"
            ));
        }
        obj.remove("nodeType");
        obj.insert("node_type".to_string(), Value::String(nt));
    }
    Ok(())
}

pub(super) fn normalize_and_validate_node_types(raw: &mut Value) -> Result<(), String> {
    if let Some(obj) = raw.as_object_mut() {
        normalize_obj_node_type(obj, "")?;
        if let Some(items) = obj.get_mut("items").and_then(Value::as_array_mut) {
            for (idx, item) in items.iter_mut().enumerate() {
                if let Some(iobj) = item.as_object_mut() {
                    normalize_obj_node_type(iobj, &format!("[item #{idx}] "))?;
                }
            }
        }
    }
    Ok(())
}

pub(super) fn collect_links_from_obj(
    obj: &mut Map<String, Value>,
    supersedes_ids: &mut Vec<String>,
    closes_ids: &mut Vec<String>,
) {
    if let Some(arr) = obj.get("supersedes").and_then(Value::as_array) {
        for v in arr {
            if let Some(s) = v.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                push_unique(supersedes_ids, s.to_string());
            }
        }
    }
    if let Some(arr) = obj.get("closes").and_then(Value::as_array) {
        for v in arr {
            if let Some(s) = v.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                push_unique(closes_ids, s.to_string());
            }
        }
    }
    let Some(links_arr) = obj.get_mut("links").and_then(Value::as_array_mut) else {
        return;
    };
    for elem in links_arr {
        if let Some(s) = elem.as_str().map(str::trim).filter(|s| !s.is_empty()) {
            *elem = json!({ "kind": "derived_from", "to": s });
        } else if let Some(kind) = elem.get("kind").and_then(Value::as_str)
            && let Some(to) = elem.get("to").and_then(Value::as_str).map(str::trim)
            && !to.is_empty()
        {
            if kind == "supersedes" {
                push_unique(supersedes_ids, to.to_string());
            } else if kind == "closes" {
                push_unique(closes_ids, to.to_string());
            }
        }
    }
}

pub(super) fn normalize_raw_links_and_collect(
    raw: &mut Value,
    supersedes_ids: &mut Vec<String>,
    closes_ids: &mut Vec<String>,
) {
    let Some(obj) = raw.as_object_mut() else {
        return;
    };
    collect_links_from_obj(obj, supersedes_ids, closes_ids);
    if let Some(items) = obj.get_mut("items").and_then(Value::as_array_mut) {
        for item in items {
            if let Some(item_obj) = item.as_object_mut() {
                collect_links_from_obj(item_obj, supersedes_ids, closes_ids);
            }
        }
    }
}

pub(super) fn extract_string_tags(val: Option<&Value>) -> Vec<String> {
    val.and_then(|v| v.get("tags"))
        .and_then(Value::as_array)
        .map_or_else(Vec::new, |arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
}

pub(super) fn collect_context_only_lines(
    node_id: &str,
    content: &str,
    node_type: &str,
    tags: &[String],
    scope: &str,
    now_ms: i64,
    out: &mut Vec<String>,
) {
    let trimmed_content = content.trim();
    if trimmed_content.is_empty() {
        return;
    }
    let has_policy_intent = node_type.eq_ignore_ascii_case("rule")
        || tags
            .iter()
            .any(|t| vestige_hook::rules::is_authority_tag(t));
    if !has_policy_intent {
        return;
    }
    for raw_line in trimmed_content.lines() {
        let line = raw_line.trim();
        if line.is_empty()
            || line.starts_with("[DECISION WHY]")
            || line.starts_with("Root Cause:")
            || line.starts_with("Invariant:")
            || line.starts_with("Rejected Alternatives:")
            || line.starts_with("Verification:")
        {
            continue;
        }
        let compiled_line = vestige_hook::rules::compile_memory_to_rules(
            node_id, line, node_type, tags, scope, now_ms,
        );
        if compiled_line.is_empty() {
            push_unique(out, line.to_string());
        }
    }
}

pub(super) fn validate_remember_rule_syntax(raw: &Value) -> Result<(), String> {
    let top_tags = extract_string_tags(Some(raw));
    if let Some(content) = raw.get("content").and_then(Value::as_str) {
        vestige_hook::rules::validate_rule_lines_with_authority(content, &top_tags)
            .map_err(|e| format!("INVALID_RULE_SYNTAX: {e}"))?;
    }
    if let Some(items) = raw.get("items").and_then(Value::as_array) {
        for (idx, item) in items.iter().enumerate() {
            let mut item_tags = top_tags.clone();
            for t in extract_string_tags(Some(item)) {
                push_unique(&mut item_tags, t);
            }
            if let Some(content) = item.get("content").and_then(Value::as_str) {
                vestige_hook::rules::validate_rule_lines_with_authority(content, &item_tags)
                    .map_err(|e| format!("INVALID_RULE_SYNTAX: [item #{idx}] {e}"))?;
            }
        }
    }
    Ok(())
}

pub(super) fn content_contains_rule_directive(content: &str) -> bool {
    content.lines().any(|line| {
        let trimmed = line
            .trim()
            .trim_start_matches(['-', '*', '>', '+', ' ', '\t'])
            .trim_start_matches(|c: char| c.is_ascii_digit() || c == '.' || c == ')')
            .trim()
            .trim_start_matches(['*', '_']);
        trimmed
            .get(..5)
            .is_some_and(|head| head.eq_ignore_ascii_case("RULE:"))
    })
}

pub(super) fn is_hard_blocking_rule_node(
    node: &vestige_core::KnowledgeNode,
    has_compiled_rule: bool,
) -> bool {
    if has_compiled_rule {
        return true;
    }
    let is_owner_tagged = node.tags.iter().any(|t| {
        vestige_hook::rules::is_authority_tag(t) && !t.trim().eq_ignore_ascii_case("pinned")
    });
    if node
        .tags
        .iter()
        .any(|t| t.trim().eq_ignore_ascii_case(vestige_hook::rules::PROPOSAL_TAG))
        && !is_owner_tagged
    {
        return false;
    }
    node.node_type.trim().eq_ignore_ascii_case("rule")
        || content_contains_rule_directive(&node.content)
        || is_owner_tagged
}

pub(super) fn shares_typed_slot_key(old_tags: &[String], new_tags: &[String]) -> bool {
    fn slot_key(tag: &str) -> Option<&str> {
        let rest = tag.trim().strip_prefix("slot:")?;
        let key = rest.split('=').next().unwrap_or(rest).trim();
        (!key.is_empty()).then_some(key)
    }
    old_tags.iter().filter_map(|t| slot_key(t)).any(|ok| {
        new_tags
            .iter()
            .filter_map(|t| slot_key(t))
            .any(|nk| nk == ok)
    })
}

#[allow(
    clippy::too_many_arguments,
    reason = "supersession/closure authority gate inspects target nodes, provenance, and surface"
)]
pub(super) fn enforce_supersession_and_closure_authority(
    storage: &Storage,
    raw_args: &Value,
    parsed: &RememberArgs,
    supersede_targets: &[vestige_core::KnowledgeNode],
    closes_ids: &[String],
    successor_has_decision_why: bool,
    is_subagent_quarantined: bool,
    is_control_plane: bool,
) -> Result<(), String> {
    if supersede_targets.is_empty() && closes_ids.is_empty() {
        return Ok(());
    }
    if is_subagent_quarantined {
        return Err(
            "OWNER_APPROVAL_REQUIRED: quarantined or unverified agent memory cannot supersede or close existing memories."
                .to_string(),
        );
    }
    if is_control_plane {
        return Ok(());
    }

    let compiled_snap = vestige_hook::rules::try_load_snapshot(storage.data_dir());
    let has_compiled_rule = |id: &str| match &compiled_snap {
        Ok(Some(snap)) => snap.rules.iter().any(|r| r.source_memory_id == id),
        Ok(None) => false,
        Err(_) => true,
    };

    let successor_is_anchored_decision = effective_node_type(raw_args)
        .eq_ignore_ascii_case("decision")
        && successor_has_decision_why
        && parsed.repo_path.is_some()
        && parsed.files.as_ref().is_some_and(|f| !f.is_empty());
    let successor_tags = parsed.tags.as_deref().unwrap_or(&[]);

    let is_owner_authored_node = |node: &vestige_core::KnowledgeNode| {
        node.tags.iter().any(|t| {
            let low = t.trim().to_ascii_lowercase();
            low.starts_with("actor:human-")
                || matches!(low.as_str(), "owner-directive" | "owner-rule" | "owner")
        })
    };

    for old_node in supersede_targets {
        let old_id = &old_node.id;
        let hard_rule = is_hard_blocking_rule_node(old_node, has_compiled_rule(old_id));
        let is_pinned = old_node
            .tags
            .iter()
            .any(|t| t.trim().eq_ignore_ascii_case("pinned"));
        let is_owner_locked = is_owner_authored_node(old_node);
        let is_decision_why = old_node.tags.iter().any(|t| t == HAS_DECISION_WHY_TAG)
            || DecisionWhy::parse_from_content(&old_node.content).is_some();

        if hard_rule {
            return Err(format!(
                "OWNER_APPROVAL_REQUIRED: agent cannot supersede or close blocking rule/decision '{old_id}'; owner terminal confirmation required."
            ));
        }
        if is_pinned {
            let allowed_slot_reconciliation = successor_is_anchored_decision
                && shares_typed_slot_key(&old_node.tags, successor_tags);
            if !allowed_slot_reconciliation {
                return Err(format!(
                    "OWNER_APPROVAL_REQUIRED: agent cannot supersede or close blocking rule/decision '{old_id}'; owner terminal confirmation required."
                ));
            }
        } else if is_decision_why && is_owner_locked {
            let old_rejected: Vec<String> = DecisionWhy::parse_from_content(&old_node.content)
                .map_or_default(|dw| {
                    dw.rejected_tokens()
                        .into_iter()
                        .map(|(tok, _)| tok.to_ascii_lowercase())
                        .collect()
                });
            let old_has_blocking_checks = !old_rejected.is_empty();
            if old_has_blocking_checks {
                let successor_content = raw_args
                    .get("content")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let successor_rejected: Vec<String> = raw_args
                    .get("decision_why")
                    .or_else(|| raw_args.get("decisionWhy"))
                    .and_then(|v| serde_json::from_value::<DecisionWhy>(v.clone()).ok())
                    .or_else(|| DecisionWhy::parse_from_content(successor_content))
                    .map_or_default(|dw| {
                        dw.rejected_tokens()
                            .into_iter()
                            .map(|(tok, _)| tok.to_ascii_lowercase())
                            .collect()
                    });
                let carries_all_rejected = old_rejected
                    .iter()
                    .all(|tok| successor_rejected.contains(tok));
                let old_files: Vec<String> = old_node
                    .tags
                    .iter()
                    .filter_map(|t| t.strip_prefix("file:"))
                    .map(|f| normalize_file_anchor(f).to_ascii_lowercase())
                    .filter(|f| !f.is_empty())
                    .collect();
                let new_files: Vec<String> = parsed
                    .files
                    .as_deref()
                    .unwrap_or(&[])
                    .iter()
                    .map(|f| normalize_file_anchor(f).to_ascii_lowercase())
                    .filter(|f| !f.is_empty())
                    .collect();
                let carries_all_files = old_files.iter().all(|f| new_files.contains(f));
                let allowed_slot_reconciliation = successor_is_anchored_decision
                    && carries_all_files
                    && shares_typed_slot_key(&old_node.tags, successor_tags);
                if !allowed_slot_reconciliation
                    && (!successor_is_anchored_decision
                        || !carries_all_rejected
                        || !carries_all_files)
                {
                    return Err(format!(
                        "OWNER_APPROVAL_REQUIRED: agent cannot supersede or close blocking rule/decision '{old_id}' without carrying over its file anchors and rejected checks; owner terminal confirmation required."
                    ));
                }
            } else if !successor_is_anchored_decision {
                return Err(format!(
                    "OWNER_APPROVAL_REQUIRED: agent cannot supersede or close blocking rule/decision '{old_id}'; owner terminal confirmation required."
                ));
            }
        }
    }

    for close_id in closes_ids {
        if let Ok(Some(old_node)) = storage.get_node(close_id) {
            let hard_rule = is_hard_blocking_rule_node(&old_node, has_compiled_rule(close_id));
            let is_pinned = old_node
                .tags
                .iter()
                .any(|t| t.trim().eq_ignore_ascii_case("pinned"));
            if hard_rule || is_pinned || is_owner_authored_node(&old_node) {
                return Err(format!(
                    "OWNER_APPROVAL_REQUIRED: agent cannot supersede or close blocking rule/decision '{close_id}'; owner terminal confirmation required."
                ));
            }
        }
    }

    Ok(())
}
