use super::*;

pub fn fold(
    conn: &ConnectionState,
    storage: &Arc<Storage>,
    tool: &str,
    args: Option<&Value>,
    call: Option<&str>,
    result: &mut Value,
) {
    if tool == NAME || !result.is_object() {
        return;
    }
    let Some(call) = call.filter(|c| !c.is_empty()) else {
        return;
    };
    let started = Instant::now();
    let global = match try_global_for(storage) {
        Ok(g) => g,
        Err(err) => {
            tracing::warn!(error = %err, "reflex state unavailable");
            return;
        }
    };
    let pending_ledger = {
        let Ok(mut g) = global.lock() else {
            return;
        };
        let Some((session, agent)) = find_call_snapshot(&g, conn, call) else {
            return;
        };
        let seq_now = g.p.retire_seq;
        let s = g.session(&session);
        let written = result
            .get("nodeId")
            .and_then(Value::as_str)
            .or_else(|| {
                result
                    .get("results")
                    .and_then(Value::as_array)
                    .and_then(|r| r.iter().rev().find_map(|x| x.get("nodeId")?.as_str()))
            })
            .filter(|id| is_memory_id(id))
            .map(str::to_string);
        if let Some(id) = written {
            s.last_write = Some(id);
        }
        let turn = s.turn;
        let explicit = named_ids(args);
        let original = result.to_string();
        let ctx = s.context(&agent);
        ctx.seq_now = seq_now;
        let folded = fold_value(ctx, turn, tool, &explicit, result);
        let manifest = ctx.digest();
        let held = ctx.held.len();
        g.dirty = true;
        if folded.is_empty() {
            return;
        }
        let block = attach_fold_block(&original, &folded, result);
        let sent = result.to_string().len();
        let inp = Input {
            event: "Fold".into(),
            session,
            host: "claude".into(),
            tool: tool.to_string(),
            call: call.to_string(),
            agent,
            ..Input::default()
        };
        prepare_ledger_write(
            &mut g,
            &inp,
            0,
            &[],
            &[],
            started.elapsed().as_millis(),
            json!({"fold": block, "sentChars": sent, "manifest": manifest, "held": held}),
        )
    };
    if let Err(err) = flush_ledger_write(&pending_ledger) {
        tracing::error!(error = %err, "reflex ledger write failed");
    }
}

pub(super) fn attach_fold_block(original: &str, folded: &[String], result: &mut Value) -> Value {
    let block = json!({
        "folded": folded,
        "originalChars": original.len(),
        "foldedChars": result.to_string().len(),
        "originalSha256": sha256_hex(original),
        "note": "These memories are already in your context word for word, so their bodies are folded. exhume(id=..., detail_level='full') returns any of them whole.",
    });
    if let Some(o) = result.as_object_mut() {
        o.insert("reflexFold".into(), block.clone());
    }
    block
}

pub fn replay(paths: &[PathBuf]) -> Value {
    #[derive(Default)]
    struct Tally {
        calls: u64,
        folded_calls: u64,
        folds: u64,
        before: u64,
        after: u64,
    }
    let mut by_tool: BTreeMap<String, Tally> = BTreeMap::new();
    let (mut files, mut unreadable, mut compactions, mut not_json) = (0u64, 0u64, 0u64, 0u64);
    for path in paths {
        let Ok(text) = std::fs::read_to_string(path) else {
            unreadable += 1;
            continue;
        };
        files += 1;
        let mut contexts: HashMap<String, Context> = HashMap::new();
        let mut uses: HashMap<String, (String, Value)> = HashMap::new();
        let mut turn = 0u32;
        for line in text.lines() {
            let Ok(r) = serde_json::from_str::<Value>(line) else {
                continue;
            };
            if v_str(&r, &["type"]) == Some("system")
                && v_str(&r, &["subtype"]) == Some("compact_boundary")
            {
                contexts.clear();
                compactions += 1;
                continue;
            }
            let agent = if r.get("isSidechain").and_then(Value::as_bool) == Some(true) {
                v_str(&r, &["agentId"]).unwrap_or("sidechain").to_string()
            } else {
                String::new()
            };
            let msg_content = r.get("message").and_then(|m| m.get("content"));
            let blocks = msg_content
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            if v_str(&r, &["type"]) == Some("user")
                && agent.is_empty()
                && r.get("isCompactSummary").and_then(Value::as_bool) != Some(true)
                && (msg_content.is_some_and(Value::is_string)
                    || !blocks
                        .iter()
                        .any(|b| v_str(b, &["type"]) == Some("tool_result")))
            {
                turn += 1;
            }
            for b in blocks {
                let b_type = v_str(&b, &["type"]);
                if b_type == Some("tool_use") {
                    if let Some(tool) =
                        v_str(&b, &["name"]).and_then(|n| n.strip_prefix("mcp__vestige__"))
                        && let Some(id) = v_str(&b, &["id"])
                    {
                        uses.insert(
                            id.to_string(),
                            (
                                tool.to_string(),
                                b.get("input").cloned().unwrap_or(Value::Null),
                            ),
                        );
                    }
                    continue;
                }
                if b_type != Some("tool_result") {
                    continue;
                }
                let Some((tool, input)) = v_str(&b, &["tool_use_id"]).and_then(|id| uses.get(id))
                else {
                    continue;
                };
                let body = match b.get("content") {
                    Some(Value::String(s)) => s.clone(),
                    Some(Value::Array(parts)) => parts
                        .iter()
                        .filter_map(|p| v_str(p, &["text"]))
                        .collect::<Vec<_>>()
                        .join(""),
                    _ => continue,
                };
                let Ok(mut v) = serde_json::from_str::<Value>(&body) else {
                    not_json += 1;
                    continue;
                };
                if !v.is_object() {
                    not_json += 1;
                    continue;
                }
                let original = v.to_string();
                let explicit = named_ids(Some(input));
                let ctx = contexts.entry(agent.clone()).or_default();
                let folded = fold_value(ctx, turn, tool, &explicit, &mut v);
                if !folded.is_empty() {
                    attach_fold_block(&original, &folded, &mut v);
                }
                let t = by_tool.entry(tool.clone()).or_default();
                t.calls += 1;
                t.before += usize_to_u64(original.len());
                t.after += usize_to_u64(v.to_string().len());
                if !folded.is_empty() {
                    t.folded_calls += 1;
                    t.folds += usize_to_u64(folded.len());
                }
            }
        }
    }
    let pct = |before: u64, after: u64| {
        if before == 0 {
            0.0
        } else {
            #[allow(
                clippy::cast_precision_loss,
                reason = "byte counts fit comfortably within f64 52-bit mantissa"
            )]
            let val =
                ((before.saturating_sub(after)) as f64 * 1000.0 / before as f64).round() / 10.0;
            val
        }
    };
    let (mut before, mut after, mut calls, mut folds) = (0u64, 0u64, 0u64, 0u64);
    let tools: serde_json::Map<String, Value> = by_tool
        .iter()
        .map(|(tool, t)| {
            before += t.before;
            after += t.after;
            calls += t.calls;
            folds += t.folds;
            (
                tool.clone(),
                json!({
                    "calls": t.calls,
                    "foldedCalls": t.folded_calls,
                    "memoriesFolded": t.folds,
                    "charsSent": t.before,
                    "charsWithFold": t.after,
                    "charsSaved": t.before.saturating_sub(t.after),
                    "savedPct": pct(t.before, t.after),
                }),
            )
        })
        .collect();
    json!({
        "transcripts": files,
        "unreadable": unreadable,
        "compactions": compactions,
        "resultsNotJson": not_json,
        "vestigeCalls": calls,
        "memoriesFolded": folds,
        "charsSent": before,
        "charsWithFold": after,
        "charsSaved": before.saturating_sub(after),
        "savedPct": pct(before, after),
        "byTool": tools,
        "method": "Each recorded Vestige result, in order, folded against what that agent already held word for word; one context per transcript and per subagent sidechain, emptied at each compaction; calls that named a memory by id never fold it.",
    })
}
