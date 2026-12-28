use super::{
    AUTO_CONNECT_PAIRS_SHOWN, Arc, BTreeMap, CognitiveEngine, DEFAULT_MEMORY_SCOPE, HashSet,
    MAX_DECLARED_LINKS, MAX_ECHO_TAGS, Map, Mutex, PendingLinks, Storage, TagSuggestionReport,
    Value, compact_proof_response, execute_verbose, json, lean_response, personal_metadata,
    scan_secrets, set_field, strata_memory,
};

pub(super) fn apply_accepted_tag_suggestions(
    tags: Vec<String>,
    report: &TagSuggestionReport,
    accepted: Option<&BTreeMap<String, String>>,
) -> Result<Vec<String>, String> {
    let Some(accepted) = accepted else {
        return Ok(tags);
    };
    if accepted.iter().any(|(input, existing)| {
        [input.as_str(), existing.as_str()]
            .into_iter()
            .any(|val| scan_secrets(val).into_iter().any(|f| f.blocks_ingestion()))
    }) {
        return Err(
            "Refused acceptedTagSuggestions containing a probable credential; secret bytes were not stored, logged, or returned"
                .to_string(),
        );
    }
    for (input, existing) in accepted {
        let valid = report.suggestions.iter().any(|s| {
            s.get("inputTag").and_then(Value::as_str) == Some(input.as_str())
                && s.get("similarExistingTag").and_then(Value::as_str) == Some(existing.as_str())
        });
        if !valid {
            return Err(format!(
                "acceptedTagSuggestions mapping '{input}' -> '{existing}' is not a current same-scope suggestion; run previewTagSuggestions again"
            ));
        }
        if !tags.iter().any(|tag| tag == input) {
            return Err(format!(
                "acceptedTagSuggestions source '{input}' is not present in tags"
            ));
        }
    }

    let mut rewritten = Vec::with_capacity(tags.len());
    let mut seen = HashSet::new();
    for tag in tags {
        let canonical = accepted.get(&tag).cloned().unwrap_or(tag);
        if seen.insert(canonical.clone()) {
            rewritten.push(canonical);
        }
    }
    Ok(rewritten)
}

pub async fn execute(
    storage: &Arc<Storage>,
    cognitive: &Arc<Mutex<CognitiveEngine>>,
    args: Option<Value>,
) -> Result<Value, String> {
    let args = personal_metadata(args)?;
    let compact_profile = args
        .as_ref()
        .and_then(|v| v.get("outputProfile").or_else(|| v.get("output_profile")))
        .and_then(Value::as_str)
        .is_none_or(|p| p.eq_ignore_ascii_case("compact"));
    let (args, links) = take_links(storage, args)?;
    let (args, intents) = take_intent_ids(args)?;
    let mut value = execute_verbose(storage, cognitive, args, &intents).await?;
    let is_no_write = value.get("replayed").and_then(Value::as_bool) == Some(true)
        || value.get("decision").and_then(Value::as_str) == Some("preflight");
    if !is_no_write {
        write_links(storage, &mut value, &links);
        auto_connect_saved(storage, &mut value);
    }
    lean_response(&mut value);
    if compact_profile {
        compact_proof_response(&mut value);
    }
    if let Some(results) = value.get_mut("results").and_then(Value::as_array_mut) {
        for item in results {
            lean_response(item);
            if compact_profile {
                compact_proof_response(item);
            }
        }
    }
    Ok(value)
}

pub(super) fn take_links(
    storage: &Arc<Storage>,
    args: Option<Value>,
) -> Result<(Option<Value>, PendingLinks), String> {
    let Some(mut args) = args else {
        return Ok((None, Vec::new()));
    };
    let default_scope = args
        .get("scope")
        .and_then(Value::as_str)
        .unwrap_or(DEFAULT_MEMORY_SCOPE)
        .to_string();
    let mut pending: PendingLinks = Vec::new();
    if let Some(raw) = args.as_object_mut().and_then(|map| map.remove("links")) {
        pending.push((None, parse_links(&raw)?));
    }
    if let Some(items) = args.get_mut("items").and_then(Value::as_array_mut) {
        for (index, item) in items.iter_mut().enumerate() {
            if let Some(raw) = item.as_object_mut().and_then(|map| map.remove("links")) {
                pending.push((Some(index), parse_links(&raw)?));
            }
        }
    }
    pending.retain(|(_, links)| !links.is_empty());
    if pending.is_empty() {
        return Ok((Some(args), pending));
    }
    if !strata_memory::is_strata_backend(storage.as_ref()) {
        return Err("links need a Strata log; this store has none".into());
    }
    for (index, links) in &pending {
        let scope = index
            .and_then(|i| {
                args.get("items")
                    .and_then(Value::as_array)
                    .and_then(|items| items.get(i))
                    .and_then(|item| item.get("scope"))
                    .and_then(Value::as_str)
            })
            .unwrap_or(&default_scope);
        strata_memory::check_links(storage.as_ref(), scope, links)?;
    }
    Ok((Some(args), pending))
}

pub(super) fn parse_links(
    raw: &Value,
) -> Result<Vec<(strata_memory::DeclaredLink, String)>, String> {
    let entries = raw
        .as_array()
        .ok_or("links must be an array of {kind, to}")?;
    if entries.len() > MAX_DECLARED_LINKS {
        return Err(format!("at most {MAX_DECLARED_LINKS} links per memory"));
    }
    entries
        .iter()
        .map(|entry| {
            let raw_kind = entry.get("kind").and_then(Value::as_str).unwrap_or("");
            let kind = strata_memory::DeclaredLink::parse(raw_kind).ok_or_else(|| {
                format!(
                    "link kind '{raw_kind}' is not declarable; use one of {}",
                    strata_memory::DeclaredLink::NAMES.join(", ")
                )
            })?;
            let to = entry
                .get("to")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|to| !to.is_empty())
                .ok_or("each link needs `to`: the id of an existing memory")?;
            Ok((kind, to.to_string()))
        })
        .collect()
}

#[derive(Debug, Default)]
pub(super) struct TakenIntents {
    pub(super) single: Option<String>,
    pub(super) items: Vec<Option<String>>,
}

pub(super) fn remove_intent_id(map: &mut Map<String, Value>) -> Option<Value> {
    let primary = map.remove("intent_id");
    let alias = map.remove("intentId");
    primary.or(alias)
}

pub(super) fn take_intent_ids(
    args: Option<Value>,
) -> Result<(Option<Value>, TakenIntents), String> {
    let Some(mut args) = args else {
        return Ok((None, TakenIntents::default()));
    };
    let mut intents = TakenIntents::default();
    if let Some(raw) = args.as_object_mut().and_then(remove_intent_id) {
        intents.single = Some(validate_intent_id(&raw)?);
    }
    if let Some(items) = args.get_mut("items").and_then(Value::as_array_mut) {
        for item in items {
            let raw = item.as_object_mut().and_then(remove_intent_id);
            intents
                .items
                .push(raw.as_ref().map(validate_intent_id).transpose()?);
        }
    }
    Ok((Some(args), intents))
}

pub(super) fn validate_intent_id(raw: &Value) -> Result<String, String> {
    let id = raw.as_str().ok_or("intent_id must be a string")?;
    if id.is_empty() || id.len() > 128 {
        return Err("intent_id must be 1 to 128 characters".to_string());
    }
    if !id
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b':' | b'-'))
    {
        return Err("intent_id may only contain the characters [A-Za-z0-9._:-]".to_string());
    }
    Ok(id.to_string())
}

pub(super) fn write_links(storage: &Arc<Storage>, value: &mut Value, pending: &PendingLinks) {
    for (index, links) in pending {
        let slot = match index {
            None => Some(&mut *value),
            Some(i) => {
                let target_idx = u64::try_from(*i).ok();
                value
                    .get_mut("results")
                    .and_then(Value::as_array_mut)
                    .and_then(|results| {
                        results
                            .iter_mut()
                            .find(|r| r.get("index").and_then(Value::as_u64) == target_idx)
                    })
            }
        };
        let Some(slot) = slot else { continue };
        let Some(node_id) = slot
            .get("nodeId")
            .or_else(|| slot.get("echoNodeId"))
            .and_then(Value::as_str)
            .map(str::to_owned)
        else {
            set_field(
                slot,
                "linkError",
                json!("nothing was saved, so no link was written"),
            );
            continue;
        };
        match strata_memory::save_links(storage.as_ref(), &node_id, links) {
            Ok(written) => {
                let mut all = slot
                    .get("links")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                if let Some(arr) = json!(written).as_array() {
                    all.extend(arr.iter().cloned());
                }
                set_field(slot, "links", Value::Array(all));
            }
            Err(err) => set_field(slot, "linkError", json!(err)),
        }
    }
}

pub(super) fn bounded_echo_tags(stored: &[String]) -> Vec<String> {
    let mut extras: Vec<String> = stored
        .iter()
        .map(|tag| tag.trim().to_string())
        .filter(|tag| !tag.is_empty() && tag != "duplicate")
        .collect();
    extras.sort_unstable();
    extras.dedup();
    extras.truncate(MAX_ECHO_TAGS.saturating_sub(1));
    let mut tags = Vec::with_capacity(1 + extras.len());
    tags.push("duplicate".to_string());
    tags.extend(extras);
    tags.sort_unstable();
    tags.dedup();
    tags
}

pub(super) fn auto_connect_saved(storage: &Arc<Storage>, value: &mut Value) {
    if let Some(node_id) = value
        .get("nodeId")
        .and_then(Value::as_str)
        .map(str::to_owned)
    {
        let scope = value
            .get("scope")
            .and_then(Value::as_str)
            .unwrap_or(DEFAULT_MEMORY_SCOPE)
            .to_string();
        auto_connect_slot(storage, value, &node_id, &scope);
    }
    if let Some(results) = value.get_mut("results").and_then(Value::as_array_mut) {
        for slot in results {
            let Some(node_id) = slot
                .get("nodeId")
                .and_then(Value::as_str)
                .map(str::to_owned)
            else {
                continue;
            };
            let scope = slot
                .get("scope")
                .and_then(Value::as_str)
                .unwrap_or(DEFAULT_MEMORY_SCOPE)
                .to_string();
            auto_connect_slot(storage, slot, &node_id, &scope);
        }
    }
}

pub(super) fn auto_connect_slot(
    storage: &Arc<Storage>,
    slot: &mut Value,
    node_id: &str,
    scope: &str,
) {
    let node = match storage.get_node(node_id) {
        Ok(Some(node)) => node,
        Ok(None) => return,
        Err(err) => {
            set_field(
                slot,
                "autoConnectError",
                json!(format!("auto-connect could not read {node_id} back: {err}")),
            );
            return;
        }
    };
    match crate::auto_connect::auto_connect_new_memory(
        storage.as_ref(),
        node_id,
        scope,
        &node.content,
        &node.tags,
    ) {
        Ok(report) if report.edges > 0 || !report.skipped.is_empty() => {
            let mut auto_obj = json!({
                "edges": report.edges,
                "sharedIdentities": report.shared_identities,
                "pairsTotal": report.pairs.len(),
                "pairsShown": report.pairs.len().min(AUTO_CONNECT_PAIRS_SHOWN),
                "pairs": report
                    .pairs
                    .iter()
                    .take(AUTO_CONNECT_PAIRS_SHOWN)
                    .map(|p| json!({
                        "source": p.source_id,
                        "target": p.target_id,
                        "joinedOn": p.identities,
                    }))
                    .collect::<Vec<_>>(),
                "receiptId": report.receipt_id,
            });
            if let Some(obj) = auto_obj.as_object_mut() {
                if !report.skipped_common_tags.is_empty() {
                    obj.insert(
                        "skippedCommonTags".to_string(),
                        json!(report.skipped_common_tags),
                    );
                }
                if !report.skipped.is_empty() {
                    obj.insert(
                        "skipped".to_string(),
                        json!(
                            report
                                .skipped
                                .iter()
                                .map(|s| json!({
                                    "tag": s.tag,
                                    "carriers": s.carriers,
                                    "scopeSize": s.scope_size,
                                    "reason": s.reason.to_string(),
                                }))
                                .collect::<Vec<_>>()
                        ),
                    );
                }
                if report.not_linked > 0 {
                    obj.insert("notLinked".to_string(), json!(report.not_linked));
                }
            }
            set_field(slot, "autoConnect", auto_obj);
        }
        Ok(_) => {}
        Err(err) => set_field(slot, "autoConnectError", json!(err)),
    }
}
