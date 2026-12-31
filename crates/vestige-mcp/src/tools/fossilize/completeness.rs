use super::{
    Arc, CognitiveEngine, DecisionWhy, Mutex, RESEARCH_WHY_HEADER, RememberArgs, Storage, Value,
    effective_node_type, execute_with_authority, first_trimmed_str, has_explicit_causal_link,
    is_machine_receipt, json, requires_dw_node_type,
};

pub(super) fn has_item_force_flag(v: &Value) -> bool {
    v.get("forceCreate").and_then(Value::as_bool) == Some(true)
        || v.get("force_create").and_then(Value::as_bool) == Some(true)
}

pub(super) fn has_force_create_flag(raw: &Value) -> bool {
    has_item_force_flag(raw)
        || raw
            .get("batchMergePolicy")
            .or_else(|| raw.get("batch_merge_policy"))
            .and_then(Value::as_str)
            == Some("force_create")
        || raw
            .get("items")
            .and_then(Value::as_array)
            .is_some_and(|items| items.iter().any(has_item_force_flag))
}

pub(super) fn is_substantive_tag(tag: &str) -> bool {
    tag.trim().chars().filter(|c| c.is_alphanumeric()).count() >= 2
}

pub(super) fn is_substantive_research_clause(
    s: &str,
    min_alnum_chars: usize,
    min_alnum_words: usize,
) -> bool {
    let trimmed = s.trim();
    trimmed.chars().filter(|c| c.is_alphanumeric()).count() >= min_alnum_chars
        && trimmed
            .split_whitespace()
            .filter(|w| w.chars().any(char::is_alphanumeric))
            .count()
            >= min_alnum_words
}

pub(super) fn extract_research_why_fields(
    raw: &Value,
    content: &str,
) -> Option<(String, String, String)> {
    let mut src = first_trimmed_str(raw, &["source_url", "sourceUrl", "source"])
        .unwrap_or("")
        .to_string();
    let mut ev = first_trimmed_str(raw, &["evidence"])
        .unwrap_or("")
        .to_string();
    let mut imp = first_trimmed_str(raw, &["implication"])
        .unwrap_or("")
        .to_string();
    if let Some((_, after)) = content.split_once(RESEARCH_WHY_HEADER) {
        for line in after.lines() {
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
    (!ev.is_empty() || !imp.is_empty()).then_some((src, ev, imp))
}

pub(super) fn embed_research_why(
    base_content: &str,
    source: &str,
    evidence: &str,
    implication: &str,
) -> String {
    let stripped_storage: String;
    let prefix = match base_content.split_once(RESEARCH_WHY_HEADER) {
        Some((before_raw, after_hdr)) => {
            let before = before_raw.trim_end();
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

pub(super) fn enforce_non_code_completeness(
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
        let must_have_dw =
            !is_control_plane && (requires_dw_node_type(nt) || supersedes_requires_decision_why);
        if must_have_dw && let Err(missing_why) = DecisionWhy::validate_required(item_val, content)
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
        let has_item_code_anchor =
            item_val
                .get("files")
                .and_then(Value::as_array)
                .is_some_and(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .any(|s| !s.trim().is_empty())
                })
                || item_val
                    .get("symbols")
                    .and_then(Value::as_array)
                    .is_some_and(|arr| {
                        arr.iter()
                            .filter_map(Value::as_str)
                            .any(|s| !s.trim().is_empty())
                    })
                || parsed.files.as_ref().is_some_and(|f| !f.is_empty())
                || parsed.symbols.as_ref().is_some_and(|s| !s.is_empty());
        let has_valid_tag = has_item_code_anchor
            || item_val
                .get("tags")
                .and_then(Value::as_array)
                .is_some_and(|arr| arr.iter().filter_map(Value::as_str).any(is_substantive_tag))
            || fallback_tags.is_some_and(|ts| ts.iter().any(|t| is_substantive_tag(t)));
        if must_have_dw && !has_valid_tag {
            violations.push(format!(
                "{label}MISSING_TAGS: pass non-empty `tags: [\"...\"]` (or `files`/`symbols`) for deterministic handle recall."
            ));
        }
        let is_research_tag = |t: &str| {
            let tl = t.to_ascii_lowercase();
            tl == "research" || tl.starts_with("research-") || tl.starts_with("research:")
        };
        let is_explicit_research = item_val
            .get("tags")
            .and_then(Value::as_array)
            .is_some_and(|arr| arr.iter().filter_map(Value::as_str).any(is_research_tag))
            || fallback_tags.is_some_and(|ts| ts.iter().any(|t| is_research_tag(t)));
        if !must_have_dw
            && is_explicit_research
            && !has_item_code_anchor
            && DecisionWhy::validate_required(item_val, content).is_err()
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
                .or_else(|| item.get("nodeType"))
                .and_then(Value::as_str)
                .unwrap_or(top_nt);
            validate_one(
                &format!("[item #{idx}] "),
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

pub(super) fn is_hex_sha_prefix(s: &str) -> bool {
    s.len() >= 7 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

pub async fn execute_commit_receipt(
    storage: &Arc<Storage>,
    cognitive: &Arc<Mutex<CognitiveEngine>>,
    args: Option<Value>,
) -> Result<Value, String> {
    let raw = args.unwrap_or_else(|| json!({}));
    let Some(obj) = raw.as_object() else {
        return Err("COMMIT_RECEIPT_CHANNEL_REJECTED: arguments must be a JSON object".into());
    };
    if let Some(act) = obj.get("action").and_then(Value::as_str)
        && act != "save"
    {
        return Err(format!(
            "COMMIT_RECEIPT_CHANNEL_REJECTED: invalid action '{act}'; only commit receipt saves are allowed"
        ));
    }
    if obj.get("items").is_some_and(|v| !v.is_null()) {
        return Err("COMMIT_RECEIPT_CHANNEL_REJECTED: batch items are not permitted".into());
    }
    let has_nonempty = |key: &str| {
        obj.get(key)
            .and_then(Value::as_array)
            .is_some_and(|arr| !arr.is_empty())
    };
    if has_nonempty("supersedes") || has_nonempty("closes") {
        return Err(
            "COMMIT_RECEIPT_CHANNEL_REJECTED: commit receipt channel cannot supersede or close memories"
                .into(),
        );
    }
    if let Some(links) = obj.get("links").and_then(Value::as_array) {
        for link in links {
            let kind = link
                .get("kind")
                .or_else(|| link.get("type"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            if matches!(kind.as_str(), "supersedes" | "closes") {
                return Err(
                    "COMMIT_RECEIPT_CHANNEL_REJECTED: superseding or closing links are not permitted"
                        .into(),
                );
            }
        }
    }
    if effective_node_type(&raw) != "event" {
        return Err("COMMIT_RECEIPT_CHANNEL_REJECTED: node_type must be 'event'".into());
    }
    let source = obj.get("source").and_then(Value::as_str).unwrap_or("");
    if !source.starts_with("vestige hook post-commit") {
        return Err(
            "COMMIT_RECEIPT_CHANNEL_REJECTED: source must be 'vestige hook post-commit <sha>'"
                .into(),
        );
    }
    if obj.get("attributes").is_some_and(|v| !v.is_null())
        || obj.get("entities").is_some_and(|v| !v.is_null())
    {
        return Err(
            "COMMIT_RECEIPT_CHANNEL_REJECTED: attributes/entities are not permitted on commit receipts"
                .into(),
        );
    }
    let Some(tags_arr) = obj.get("tags").and_then(Value::as_array) else {
        return Err("COMMIT_RECEIPT_CHANNEL_REJECTED: commit receipt tags are required".into());
    };
    let mut has_receipt_tag = false;
    for tag_val in tags_arr {
        let Some(tag) = tag_val.as_str() else {
            return Err("COMMIT_RECEIPT_CHANNEL_REJECTED: tags must be strings".into());
        };
        let lower = tag.trim().to_ascii_lowercase();
        if lower == crate::commit_receipt::RECEIPT_TAG || lower == crate::commit_receipt::AUTO_TAG {
            has_receipt_tag = true;
            continue;
        }
        if vestige_hook::rules::is_authority_tag(&lower)
            || matches!(
                lower.as_str(),
                "writing-style"
                    | "auto-reflex-directive"
                    | "verified"
                    | "verified-lesson"
                    | "operator-stop"
                    | "operator-waiver"
                    | "actor:human-owner"
            )
            || lower.starts_with("forbid:")
            || lower.starts_with("waive:")
        {
            return Err(format!(
                "COMMIT_RECEIPT_CHANNEL_REJECTED: forbidden tag '{tag}' on commit receipt"
            ));
        }
    }
    if !has_receipt_tag {
        return Err(
            "COMMIT_RECEIPT_CHANNEL_REJECTED: must carry 'commit-receipt' or 'commit-receipt-auto'"
                .into(),
        );
    }
    let parsed: RememberArgs = serde_json::from_value(raw.clone())
        .map_err(|e| format!("COMMIT_RECEIPT_CHANNEL_REJECTED: invalid arguments: {e}"))?;
    if !is_machine_receipt(&raw, &parsed, true) {
        return Err(
            "COMMIT_RECEIPT_CHANNEL_REJECTED: payload failed git commit verification against repo_path"
                .into(),
        );
    }
    execute_with_authority(storage, cognitive, Some(raw), true).await
}
