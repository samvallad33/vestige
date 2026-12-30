use super::*;

pub(super) const MEMORY_HOLD_DECAY_TURNS: u32 = 25;

pub(super) fn is_standing_rule_row(row: &Value) -> bool {
    let kind = v_str(row, &["node_type", "type"]).unwrap_or("");
    if matches!(kind, "rule" | "correction" | "decision") {
        return true;
    }
    row.get("tags")
        .and_then(Value::as_array)
        .is_some_and(|tags| {
            tags.iter().filter_map(Value::as_str).any(|t| {
                vestige_hook::rules::is_authority_tag(t)
                    || t.trim().eq_ignore_ascii_case("compiled-rule")
                    || t.trim()
                        .get(..7)
                        .is_some_and(|p| p.eq_ignore_ascii_case("forbid:"))
            })
        })
}

pub fn admit_injection(storage: &Arc<Storage>, hook: &Value, result: &mut Value) {
    let session = field(hook, &["session", "session_id"]);
    if session.is_empty() {
        return;
    }
    let event = match field(hook, &["event"]).as_str() {
        "session" | "SessionStart" => "SessionStart",
        "prompt" | "UserPromptSubmit" => "UserPromptSubmit",
        "tool" | "PostToolUse" => "PostToolUse",
        _ => "MemoryHook",
    }
    .to_string();
    let source = field(hook, &["source"]);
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
        let seq_now = g.p.retire_seq;
        let s = g.session(&session);
        let now = Utc::now().timestamp();
        if event == "UserPromptSubmit" {
            let prompt_hash = sha256_prefix(&field(hook, &["prompt"]), 12);
            s.start_turn_for_prompt(now, &prompt_hash);
        }
        if matches!(source.as_str(), "clear" | "compact") {
            s.forget_all();
        }
        let mut room = TURN_BUDGET
            .saturating_sub(s.turn_chars)
            .saturating_sub(NOTICE_RESERVE);
        let turn = s.turn;
        let via = format!("hook:{event}");
        let ctx = s.context("");
        ctx.seq_now = seq_now;
        let (mut injected, mut skipped, mut dropped, mut refreshed) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut spent = 0usize;
        let fresh_cutoff_ms = Utc::now().timestamp_millis() - 120_000;
        let came_back: HashSet<String> = result
            .get("backfill_receipts")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter(|r| {
                v_str(r, &["direction"]) == Some("raise")
                    && r.get("timestamp_ms")
                        .and_then(Value::as_i64)
                        .is_none_or(|ts| ts >= fresh_cutoff_ms)
            })
            .filter_map(|r| v_str(r, &["memory_id"]).map(str::to_string))
            .collect();
        if let Some(rows) = result.get_mut("memories").and_then(Value::as_array_mut) {
            rows.retain_mut(|row| {
                let Some(id) = v_str(row, &["id"]).map(str::to_string) else {
                    return true;
                };
                if is_standing_rule_row(row) {
                    injected.push(id);
                    return true;
                }
                let body = v_str(row, &["content"]).unwrap_or("").to_string();
                let body_hash = sha256_prefix(&body, 16);
                let decay_turns = MEMORY_HOLD_DECAY_TURNS;
                let existing = ctx.get(&id).cloned();
                let decayed = existing
                    .as_ref()
                    .is_some_and(|h| turn.saturating_sub(h.turn) >= decay_turns);
                let held_fresh = existing.as_ref().is_some_and(|h| {
                    let same_body = if h.hash.is_empty() {
                        h.chars >= body.len()
                    } else {
                        h.hash == body_hash
                    };
                    same_body && !decayed
                });
                if !came_back.contains(&id) && held_fresh {
                    skipped.push(id);
                    return false;
                }
                let line = json!({"id": id, "text": body, "entities": row.get("tags")})
                    .to_string()
                    .len()
                    + 1;
                if line <= room {
                    room -= line;
                    spent += line;
                    ctx.hold(&id, turn, &via, Some(&body));
                    if decayed {
                        refreshed.push(id.clone());
                    }
                    injected.push(id);
                    return true;
                }
                // Fold oversized memories to a compact pointer stub instead of dropping to empty.
                if room >= 320 {
                    let preview_cap = room.saturating_sub(180).min(240);
                    let preview: String = body.chars().take(preview_cap).collect();
                    let stub = format!("{preview}… [call recall(handle='{id}') for full text]");
                    let stub_line = json!({"id": id, "text": stub, "entities": row.get("tags")})
                        .to_string()
                        .len()
                        + 1;
                    if stub_line <= room {
                        if let Some(obj) = row.as_object_mut() {
                            obj.insert("content".into(), Value::String(stub.clone()));
                        }
                        room -= stub_line;
                        spent += stub_line;
                        ctx.hold(&id, turn, &via, Some(&stub));
                        if decayed {
                            refreshed.push(id.clone());
                        }
                        injected.push(id);
                        return true;
                    }
                }
                dropped.push(id);
                false
            });
        }
        let skip_reason: Option<&'static str> = if injected.is_empty() {
            let selection = v_str(result, &["selection"]).unwrap_or("");
            if selection == "none_empty_prompt" {
                Some("empty_prompt")
            } else if !skipped.is_empty() {
                Some("all_already_held")
            } else if !dropped.is_empty() {
                Some("turn_budget_exhausted")
            } else if selection == "abstained_below_floor" {
                Some("abstained_below_floor")
            } else {
                Some("no_candidates")
            }
        } else {
            None
        };
        let manifest = ctx.digest();
        let held = ctx.held.len();
        s.turn_chars += spent;
        if let Some(o) = result.as_object_mut() {
            let mut rfx_meta = json!({
                "injected": injected,
                "skippedAlreadyHeld": skipped,
                "droppedForTurnBudget": dropped,
                "refreshedAfterDecay": refreshed,
                "turnBudgetLeft": room,
            });
            if let (Some(obj), Some(reason)) = (rfx_meta.as_object_mut(), skip_reason) {
                obj.insert("skipReason".into(), json!(reason));
            }
            o.insert("reflex".into(), rfx_meta);
        }
        g.dirty = true;
        let inp = Input {
            event: "MemoryHook".into(),
            session,
            host: field(hook, &["host", "client"]),
            source,
            ..Input::default()
        };
        let mut ledger_extra = json!({
            "hook": event,
            "injected": injected,
            "skipped": skipped,
            "dropped": dropped,
            "refreshed": refreshed,
            "manifest": manifest,
            "held": held,
        });
        if let (Some(obj), Some(reason)) = (ledger_extra.as_object_mut(), skip_reason) {
            obj.insert("skipReason".into(), json!(reason));
        }
        prepare_ledger_write(
            &mut g,
            &inp,
            spent,
            &[],
            &[],
            started.elapsed().as_millis(),
            ledger_extra,
        )
    };
    if let Err(err) = flush_ledger_write(&pending_ledger) {
        tracing::error!(error = %err, "reflex ledger write failed");
    }
}

pub(super) fn named_ids(args: Option<&Value>) -> Vec<String> {
    let mut out = Vec::new();
    let Some(a) = args else {
        return out;
    };
    for key in [
        "id",
        "ids",
        "handle",
        "memoryId",
        "memory_id",
        "nodeId",
        "node_id",
        "center_id",
    ] {
        let mut push = |s: &str| {
            if is_memory_id(s) && !out.iter().any(|o| o == s) {
                out.push(s.to_string());
            }
        };
        match a.get(key) {
            Some(Value::String(s)) => push(s),
            Some(Value::Array(items)) => items.iter().filter_map(Value::as_str).for_each(push),
            _ => {}
        }
    }
    out
}

pub(super) fn fold_value(
    ctx: &mut Context,
    turn: u32,
    via: &str,
    explicit: &[String],
    v: &mut Value,
) -> Vec<String> {
    let mut folded = Vec::new();
    walk(ctx, turn, via, explicit, v, &mut folded, 0);
    folded
}

pub(super) fn walk(
    ctx: &mut Context,
    turn: u32,
    via: &str,
    explicit: &[String],
    v: &mut Value,
    folded: &mut Vec<String>,
    depth: usize,
) {
    if depth > 16 {
        return;
    }
    match v {
        Value::Object(map) => {
            let id = ["id", "nodeId", "memoryId", "node_id"]
                .iter()
                .find_map(|k| {
                    map.get(*k)
                        .and_then(Value::as_str)
                        .filter(|s| is_memory_id(s))
                        .map(str::to_string)
                });
            if let Some(id) = &id {
                match map
                    .get("content")
                    .and_then(Value::as_str)
                    .map(str::to_string)
                {
                    Some(body) => {
                        let short = ctx
                            .get(id)
                            .filter(|h| h.hashes.contains(&fingerprint(&body)))
                            .cloned()
                            .map(|h| stub(&body, id, &h));
                        match short {
                            Some(short)
                                if body.len() >= FOLD_MIN
                                    && short.len() < body.len()
                                    && !explicit.contains(id) =>
                            {
                                map.insert("content".into(), Value::String(short));
                                if !folded.contains(id) {
                                    folded.push(id.clone());
                                }
                            }
                            _ => ctx.hold(id, turn, via, Some(&body)),
                        }
                    }
                    None => ctx.hold(id, turn, via, None),
                }
            }
            for (k, x) in map.iter_mut() {
                if k == "content" && x.is_string() {
                    continue;
                }
                walk(ctx, turn, via, explicit, x, folded, depth + 1);
            }
        }
        Value::Array(items) => {
            for x in items {
                walk(ctx, turn, via, explicit, x, folded, depth + 1);
            }
        }
        _ => {}
    }
}
