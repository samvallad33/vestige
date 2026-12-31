use super::*;

pub(super) fn successor_of(
    storage: &Arc<Storage>,
    handle: &str,
    sup: &SupersessionIndex,
) -> Option<String> {
    match classify_handle_with_index(storage, &[], handle, sup) {
        HandleDisposition::Replaced(succ) => Some(succ),
        _ => None,
    }
}

pub(super) fn held_ids(g: &Global, session: &str, agent: &str) -> HashSet<String> {
    g.sessions
        .get(session)
        .and_then(|s| s.contexts.get(agent))
        .map_or_default(|c| c.ids().into_iter().collect())
}

pub(super) fn swap_handle_keys(
    value: &mut Value,
    parent_key: Option<&str>,
    storage: &Arc<Storage>,
    sup: &mut Option<SupersessionIndex>,
    swapped: &mut Vec<String>,
) -> Result<(), String> {
    match value {
        Value::Object(map) => {
            let link_kind_is_mutation = map
                .get("kind")
                .and_then(Value::as_str)
                .is_some_and(|k| matches!(k, "supersedes" | "closes"));
            for (k, v) in map.iter_mut() {
                if link_kind_is_mutation && k == "to" {
                    continue;
                }
                swap_handle_keys(v, Some(k.as_str()), storage, sup, swapped)?;
            }
        }
        Value::Array(arr) => {
            for item in arr.iter_mut() {
                swap_handle_keys(item, parent_key, storage, sup, swapped)?;
            }
        }
        Value::String(s) if parent_key.is_some_and(|k| HANDLE_KEYS.contains(&k)) => {
            let handles = memory_handles(s);
            if handles.is_empty() {
                return Ok(());
            }
            if sup.is_none() {
                *sup = Some(SupersessionIndex::load(storage)?);
            }
            let Some(sup_ref) = sup.as_ref() else {
                return Ok(());
            };
            for handle in handles {
                if let Some(successor) = successor_of(storage, &handle, sup_ref)
                    && !successor.is_empty()
                    && successor != handle
                    && s.as_str() == handle
                {
                    s.clone_from(&successor);
                    push_unique(swapped, &format!("{handle} -> {successor}"));
                    break;
                }
            }
        }
        _ => {}
    }
    Ok(())
}

pub(super) fn swap_replaced(inp: &Input, storage: &Arc<Storage>) -> Option<(Value, String)> {
    let leaf = tool_leaf(&inp.tool);
    if !matches!(
        leaf,
        "fossilize" | "curate" | "memory" | "smart_ingest" | "ghostlink"
    ) || !inp.tool_input.is_object()
    {
        return None;
    }
    if leaf == "curate"
        && matches!(
            v_str(&inp.tool_input, &["action"]).unwrap_or(""),
            "suppress" | "edit" | "supersede" | "close" | "retire"
        )
    {
        return None;
    }
    let mut updated = inp.tool_input.clone();
    let mut swapped = Vec::new();
    let mut sup = None;
    if let Err(err) = swap_handle_keys(&mut updated, None, storage, &mut sup, &mut swapped) {
        tracing::warn!(error = %err, "swap_replaced skipped due to supersession index error");
        return None;
    }
    (!swapped.is_empty()).then(|| {
        (
            updated,
            format!(
                "Vestige ledger: replaced id swapped for its successor ({}).",
                swapped.join(", ")
            ),
        )
    })
}

pub(super) fn path_matches_covered(edited: &str, covered: &str) -> bool {
    if covered == edited {
        return true;
    }
    (covered.contains('/') && edited.ends_with(&format!("/{covered}")))
        || (edited.contains('/') && covered.ends_with(&format!("/{edited}")))
}

pub(super) fn is_memory_write(inp: &Input) -> bool {
    let action = v_str(&inp.tool_input, &["action"]).unwrap_or("save");
    match tool_leaf(&inp.tool) {
        "fossilize" => {
            (action.is_empty() || action.eq_ignore_ascii_case("save"))
                && receipt_present(&inp.tool_response)
        }
        "curate" => matches!(action, "edit" | "supersede") && receipt_present(&inp.tool_response),
        _ => false,
    }
}

pub(super) fn obj_covers_research(obj: &serde_json::Map<String, Value>) -> bool {
    obj.get("tags")
        .and_then(Value::as_array)
        .is_some_and(|arr| {
            arr.iter().filter_map(Value::as_str).any(|t| {
                matches!(
                    t.trim().to_ascii_lowercase().as_str(),
                    "research" | "finding" | "web-research"
                )
            })
        })
}

pub(super) fn memory_write_covers_research(tool_input: &Value) -> bool {
    let Some(obj) = tool_input.as_object() else {
        return false;
    };
    if obj.is_empty() {
        return false;
    }
    obj_covers_research(obj)
        || obj
            .get("items")
            .and_then(Value::as_array)
            .is_some_and(|arr| {
                arr.iter()
                    .filter_map(Value::as_object)
                    .any(obj_covers_research)
            })
}

/// The files a `fossilize` call names, each with the repo the call names it in.
pub(super) fn extract_remember_covered_files(
    tool_input: &Value,
    cwd: &str,
) -> Vec<(String, Option<String>)> {
    // The directory `fossilize` anchors to, in the order it reads them.
    let named = v_str(tool_input, &["cwd", "repo_path", "repoPath"])
        .map(str::trim)
        .filter(|dir| !dir.is_empty())
        .map(|dir| Path::new(cwd).join(dir).to_string_lossy().into_owned());
    let anchor = named.as_deref().map(find_git_root_for);
    let base = named.as_deref().unwrap_or(cwd);
    let mut out = Vec::new();
    let mut push_raw = |raw: &str| {
        let trimmed = raw.trim();
        let stripped = trimmed
            .strip_prefix("file:")
            .or_else(|| trimmed.strip_prefix("FILE:"))
            .unwrap_or(trimmed);
        let before_sym = stripped.split("::").next().unwrap_or(stripped);
        let parsed = vestige_core::codebase::AnchorDraft::parse(before_sym);
        let covered = (
            normalize_repo_path(&parsed.file_path, cwd),
            // A call anchored to one repo does not speak for a file in another.
            edit_repo_root(&parsed.file_path, base).filter(|found| {
                anchor
                    .as_ref()
                    .is_none_or(|root| root.as_ref() == Some(found))
            }),
        );
        if !out.contains(&covered) {
            out.push(covered);
        }
    };
    let collect_obj = |obj: &serde_json::Map<String, Value>, push: &mut dyn FnMut(&str)| {
        if let Some(arr) = obj.get("files").and_then(Value::as_array) {
            arr.iter().filter_map(Value::as_str).for_each(&mut *push);
        }
        if let Some(arr) = obj.get("tags").and_then(Value::as_array) {
            for t in arr.iter().filter_map(Value::as_str) {
                if t.starts_with("file:") || t.contains('/') {
                    push(t);
                }
            }
        }
        if let Some(content) = obj.get("content").and_then(Value::as_str) {
            for fh in file_handles(content) {
                push(&fh);
            }
        }
    };
    if let Some(obj) = tool_input.as_object() {
        collect_obj(obj, &mut push_raw);
        if let Some(items) = obj.get("items").and_then(Value::as_array) {
            for it in items.iter().filter_map(Value::as_object) {
                collect_obj(it, &mut push_raw);
            }
        }
    }
    out
}

pub(super) fn is_git_commit(command: &str) -> bool {
    super::super::shell_ast::is_git_commit_ast(command)
}

pub(super) fn is_git_history_write(command: &str) -> bool {
    super::super::shell_ast::is_git_history_write_ast(command)
}

pub(super) fn detect_shell_control_or_git_bypass(command: &str) -> Option<String> {
    super::super::shell_ast::detect_git_or_control_bypass_ast(command)
}

pub(super) fn receipt_present(v: &Value) -> bool {
    v_str(v, &["nodeId"]).is_some_and(is_memory_id)
        || v.get("results")
            .and_then(Value::as_array)
            .is_some_and(|rows| {
                rows.iter()
                    .any(|row| v_str(row, &["nodeId"]).is_some_and(is_memory_id))
            })
}

pub(super) fn is_prove(inp: &Input) -> bool {
    matches!(tool_leaf(&inp.tool), "retrotrace" | "prove")
        && v_str(&inp.tool_input, &["action"]) == Some("prove")
}

pub(super) fn is_causal_walk_fence(inp: &Input) -> bool {
    if tool_leaf(&inp.tool) != "retrotrace" {
        return false;
    }
    inp.tool_input
        .get("action")
        .and_then(Value::as_str)
        .is_some_and(|a| a.eq_ignore_ascii_case("fence"))
}

pub(super) fn is_causal_walk_tool(inp: &Input) -> bool {
    tool_leaf(&inp.tool).eq_ignore_ascii_case("retrotrace")
}

pub(super) fn causal_walk_response_is_empty(resp: &Value) -> bool {
    fn inspect_obj(v: &Value) -> Option<bool> {
        const NON_EMPTY_ARRAY_KEYS: &[&str] =
            &["causes", "lessons", "nodes", "matches", "hits", "results"];
        let obj = v.as_object()?;
        if let Some(sc) = obj.get("structuredContent")
            && let Some(decided) = inspect_obj(sc)
        {
            return Some(decided);
        }
        let mut saw_known_array = false;
        for k in NON_EMPTY_ARRAY_KEYS {
            if let Some(arr) = obj.get(*k).and_then(Value::as_array) {
                saw_known_array = true;
                if !arr.is_empty() {
                    return Some(false);
                }
            }
        }
        if let Some(status) = obj.get("status").and_then(Value::as_str)
            && matches!(status, "no_causes" | "needs_report" | "empty")
        {
            return Some(true);
        }
        if saw_known_array {
            return Some(true);
        }
        if let Some(eb) = obj.get("empty_because").and_then(Value::as_str)
            && !eb.trim().is_empty()
        {
            return Some(true);
        }
        if let Some(arr) = obj.get("content").and_then(Value::as_array) {
            for item in arr {
                if let Some(txt) = item.get("text").and_then(Value::as_str) {
                    if let Ok(parsed) = serde_json::from_str::<Value>(txt)
                        && let Some(decided) = inspect_obj(&parsed)
                    {
                        return Some(decided);
                    }
                    let low = txt.to_ascii_lowercase();
                    if low.contains("no_causes") || low.contains("no recorded") {
                        return Some(true);
                    }
                }
            }
        }
        None
    }

    if let Some(decided) = inspect_obj(resp) {
        return decided;
    }
    if let Some(txt) = resp.as_str() {
        if let Ok(parsed) = serde_json::from_str::<Value>(txt)
            && let Some(decided) = inspect_obj(&parsed)
        {
            return decided;
        }
        let low = txt.to_ascii_lowercase();
        return low.contains("no_causes") || low.contains("no recorded");
    }
    false
}
