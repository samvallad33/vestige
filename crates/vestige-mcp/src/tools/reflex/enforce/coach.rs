use super::*;

/// A test run that failed although its shell reported success.
pub(super) fn hides_failed_tests(inp: &Input) -> bool {
    pairing::is_shell(&inp.tool)
        && is_test_execution_command(&inp.command)
        && super::super::spiral::hides_failed_tests(
            &inp.command,
            &format!("{}\n{}", inp.stdout, inp.stderr),
        )
}

pub(super) fn spiral_counts_failure(inp: &Input) -> bool {
    if is_vestige_tool_name(&inp.tool) {
        return false;
    }
    let text = if inp.stderr.trim().is_empty() {
        inp.error.clone()
    } else {
        format!("{}\n{}", inp.error, inp.stderr)
    };
    pairing::classify(&inp.tool, &inp.command, &text, inp.interrupt).is_some()
}

pub(in crate::tools::reflex) fn is_vestige_tool_name(tool: &str) -> bool {
    let trimmed = tool.trim();
    let is_srv = |srv: &str| {
        matches!(
            srv.to_ascii_lowercase().as_str(),
            "vestige"
                | "vestige-mcp"
                | "vestige_mcp"
                | "vestige_vestige"
                | "plugin_vestige_vestige"
        )
    };
    let is_leaf = |leaf: &str| {
        matches!(
            leaf,
            "session"
                | "remember"
                | "recall"
                | "causal_walk"
                | "curate"
                | "precedent"
                | "memory"
                | "smart_ingest"
                | "ghostlink"
        )
    };
    if let Some(rest) = trimmed.strip_prefix("mcp__") {
        let Some((srv, leaf)) = rest.split_once("__") else {
            return false;
        };
        return is_srv(srv) && is_leaf(leaf);
    }
    if trimmed.len() > 12
        && trimmed
            .as_bytes()
            .get(..12)
            .is_some_and(|p| p.eq_ignore_ascii_case(b"mcp_vestige_"))
    {
        return is_leaf(trimmed.get(12..).unwrap_or(""));
    }
    if let Some((prefix, leaf)) = trimmed
        .split_once("__")
        .or_else(|| trimmed.split_once(':'))
        .or_else(|| trimmed.split_once('/'))
    {
        return is_srv(prefix) && is_leaf(leaf);
    }
    matches!(
        trimmed,
        "session"
            | "remember"
            | "recall"
            | "causal_walk"
            | "curate"
            | "precedent"
            | "smart_ingest"
            | "ghostlink"
    )
}

pub(super) fn coach_check_limits(inp: &Input) -> Result<(), String> {
    if !is_vestige_tool_name(&inp.tool) {
        return Ok(());
    }
    let leaf = tool_leaf(&inp.tool);
    let Some(obj) = inp.tool_input.as_object() else {
        return Ok(());
    };
    if matches!(leaf, "curate" | "memory")
        && matches!(
            v_str(&inp.tool_input, &["action"]),
            Some("delete" | "purge")
        )
    {
        return Err("Call Coach [CC-010]: Strata is append-only; delete/purge are unavailable_in_4_0. Use curate(action=\"suppress\", ...) to hide a record permanently or curate(action=\"supersede\", ...) to replace a belief.".to_string());
    }
    if leaf == "remember"
        && v_str(&inp.tool_input, &["action"]).is_none_or(|a| a == "save")
        && !obj.contains_key("items")
        && let Some(content) = v_str(&inp.tool_input, &["content"])
        && content.trim().is_empty()
    {
        return Err("Call Coach [CC-011]: remember `content` is empty or whitespace-only. Provide non-empty `content` or `items`.".to_string());
    }
    Ok(())
}

pub(super) fn coach_rewrite_input(tool: &str, tool_input: &Value) -> Option<(Value, String)> {
    let (updated, note, _, _) = coach_rewrite_detailed(tool, tool_input)?;
    Some((updated, note))
}

pub(super) fn rename_first_present(
    next: &mut serde_json::Map<String, Value>,
    target: &str,
    candidates: &[&str],
    code: &'static str,
    notes: &mut Vec<String>,
    rules: &mut Vec<&'static str>,
) -> bool {
    let has = |m: &serde_json::Map<String, Value>, k: &str| m.get(k).is_some_and(|v| !v.is_null());
    if has(next, target) {
        return false;
    }
    for &k in candidates {
        if has(next, k)
            && let Some(val) = next.remove(k)
        {
            next.insert(target.into(), val);
            notes.push(format!("[{code}] renamed {k} -> {target}"));
            rules.push(code);
            return true;
        }
    }
    false
}

pub(super) fn coach_rewrite_detailed(
    tool: &str,
    tool_input: &Value,
) -> Option<(Value, String, Vec<&'static str>, u64)> {
    if !is_vestige_tool_name(tool) {
        return None;
    }
    let leaf = tool_leaf(tool);
    let mut next = tool_input.as_object()?.clone();
    let mut notes = Vec::new();
    let mut rules = Vec::new();
    let mut saved_chars = 0u64;
    let has =
        |map: &serde_json::Map<String, Value>, k: &str| map.get(k).is_some_and(|v| !v.is_null());

    if leaf == "curate"
        && next
            .get("action")
            .and_then(Value::as_str)
            .is_some_and(|a| a.eq_ignore_ascii_case("update"))
    {
        next.insert("action".into(), Value::String("edit".into()));
        notes.push("[CC-016] renamed curate action update -> edit".to_string());
        rules.push("CC-016");
    }
    if matches!(leaf, "memory" | "curate")
        && !rename_first_present(
            &mut next,
            "memoryId",
            &["memory_id"],
            "CC-001",
            &mut notes,
            &mut rules,
        )
        && leaf == "curate"
        && matches!(
            next.get("action").and_then(Value::as_str),
            Some("demote" | "promote" | "suppress")
        )
    {
        rename_first_present(
            &mut next,
            "memoryId",
            &["node_id"],
            "CC-001",
            &mut notes,
            &mut rules,
        );
    }
    if leaf == "recall" && !has(&next, "query") {
        rename_first_present(
            &mut next,
            "handle",
            &["id", "tag"],
            "CC-006",
            &mut notes,
            &mut rules,
        );
    }
    if leaf == "remember" && !has(&next, "items") {
        rename_first_present(
            &mut next,
            "content",
            &["text", "message"],
            "CC-007",
            &mut notes,
            &mut rules,
        );
    }
    if leaf == "causal_walk" && !has(&next, "start_points") {
        rename_first_present(
            &mut next,
            "from_handle",
            &["handle", "memory_id", "memoryId"],
            "CC-008",
            &mut notes,
            &mut rules,
        );
    }
    if leaf == "precedent"
        && (!has(&next, "action")
            || matches!(
                next.get("action").and_then(Value::as_str),
                Some("get" | "inspect")
            )
            || matches!(
                next.get("query").and_then(Value::as_str),
                Some("receipt" | "replay")
            ))
    {
        rename_first_present(
            &mut next,
            "receipt_id",
            &["id", "digest"],
            "CC-009",
            &mut notes,
            &mut rules,
        );
    }
    if leaf == "session" {
        let mut session_touched = false;
        if next.get("view").and_then(Value::as_str) == Some("tools")
            && !has(&next, "tool")
            && let Some(val) = next.remove("tool_name").filter(|v| !v.is_null())
        {
            next.insert("tool".into(), val);
            session_touched = true;
        }
        if !has(&next, "action") && (next.is_empty() || has(&next, "view")) {
            next.insert("action".into(), json!("status"));
            session_touched = true;
        }
        if session_touched {
            notes.push("[CC-012] normalized session status/tool selector".to_string());
            rules.push("CC-012");
        }
    }
    let is_lookup_mode = next
        .get("mode")
        .and_then(Value::as_str)
        .is_none_or(|m| m.trim().is_empty() || m == "lookup");
    if leaf == "recall"
        && is_lookup_mode
        && !has(&next, "handle")
        && !has(&next, "id")
        && !has(&next, "tag")
    {
        let mut changed = false;
        if !next.contains_key("limit") {
            next.insert("limit".into(), json!(10));
            changed = true;
            saved_chars += 2400;
        }
        if !next.contains_key("detail_level") {
            next.insert("detail_level".into(), json!("summary"));
            changed = true;
            saved_chars += 3600;
        }
        if changed {
            notes.push("[CC-003] defaulted recall limit=10, detail_level=\"summary\"".to_string());
            rules.push("CC-003");
        }
    }
    if leaf == "smart_ingest" && !next.contains_key("output_profile") {
        next.insert("output_profile".into(), json!("compact"));
        notes.push("[CC-004] defaulted smart_ingest output_profile=\"compact\"".to_string());
        rules.push("CC-004");
        saved_chars += 1800;
    }
    if leaf == "causal_walk" && !next.contains_key("scan_limit") {
        next.insert("scan_limit".into(), json!(500));
        notes.push("[CC-005] defaulted causal_walk scan_limit=500".to_string());
        rules.push("CC-005");
        saved_chars += 2000;
    }

    (!notes.is_empty()).then(|| {
        (
            Value::Object(next),
            format!("Vestige Call Coach: {}.", notes.join("; ")),
            rules,
            saved_chars,
        )
    })
}

pub fn coach_replay_jsonl(paths: &[PathBuf]) -> Value {
    #[derive(Default)]
    struct Tally {
        prevented_failures: u64,
        rewritten_calls: u64,
        saved_chars: u64,
        receipts: Vec<String>,
    }
    let mut by_rule: BTreeMap<String, Tally> = BTreeMap::new();
    let mut total_calls = 0u64;
    for path in paths {
        let Ok(text) = std::fs::read_to_string(path) else {
            continue;
        };
        for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
            let Ok(row) = serde_json::from_str::<Value>(line) else {
                continue;
            };
            total_calls += 1;
            let tool = v_str(&row, &["tool_name", "tool"]).unwrap_or("");
            let tool_input = row
                .get("tool_input")
                .or_else(|| row.get("arguments"))
                .cloned()
                .unwrap_or(Value::Null);
            let receipt = v_str(&row, &["receipt_id", "receipt", "call_id", "tool_use_id"])
                .unwrap_or("unreceipted")
                .to_string();
            let inp = Input {
                tool: tool.to_string(),
                tool_input: tool_input.clone(),
                ..Input::default()
            };
            if let Err(err) = coach_check_limits(&inp) {
                let code = err
                    .split('[')
                    .nth(1)
                    .and_then(|s| s.split(']').next())
                    .unwrap_or("CC-002")
                    .to_string();
                let entry = by_rule.entry(code).or_default();
                entry.prevented_failures += 1;
                entry.receipts.push(receipt);
                continue;
            }
            if let Some((_, _, rules, saved_chars)) = coach_rewrite_detailed(tool, &tool_input) {
                for rid in rules {
                    let entry = by_rule.entry(rid.to_string()).or_default();
                    if matches!(
                        rid,
                        "CC-001" | "CC-006" | "CC-007" | "CC-008" | "CC-009" | "CC-012"
                    ) {
                        entry.prevented_failures += 1;
                    }
                    entry.rewritten_calls += 1;
                    entry.saved_chars += saved_chars;
                    if entry.receipts.len() < 100 {
                        entry.receipts.push(receipt.clone());
                    }
                }
            }
        }
    }
    let rules: Vec<Value> = by_rule
        .into_iter()
        .map(|(rule, t)| {
            json!({
                "rule": rule,
                "prevented_failures": t.prevented_failures,
                "rewritten_calls": t.rewritten_calls,
                "saved_chars": t.saved_chars,
                "receipts": t.receipts,
            })
        })
        .collect();
    json!({
        "total_calls": total_calls,
        "rules": rules,
    })
}
