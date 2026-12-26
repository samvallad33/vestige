//! `reflex`: hidden MCP dispatch arm called directly by agent hooks (`mcp_tool`
//! on Claude Code or `@vestige/init` command shims on other hosts).
//!
//! 1. **Stop-to-Strata reflex**: tails `$OPERATOR_HOME/receipts` (default `~/.operator`),
//!    verifies the gate digest chain, persists `operator-stop` / `operator-rule` /
//!    `operator-resolution` memories, captures held context manifests on `PreToolUse`,
//!    and notifies the stopped session within per-event and per-turn budgets.
//! 2. **Context manifest & folding**: tracks exact memories held per session and agent
//!    from JSON keys, folds duplicate bodies to compact stubs, deduplicates MemoryHook
//!    injections within a shared turn budget, and clears state on compaction or `/clear`.
//! 3. **Hook Ledger**: appends hash-chained records to `<data_dir>/reflex/ledger.jsonl`.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fmt::Write as _;
use std::io::{Read as _, Seek as _, SeekFrom, Write as _};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use chrono::{DateTime, Days, NaiveDate, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::Digest as _;
use tokio::sync::Mutex;
use vestige_core::{OutputConfig, Storage};

use crate::cognitive::CognitiveEngine;

mod compaction;
mod enforce;
pub mod lease;
pub mod pairing;
pub mod shell_ast;
mod spiral;
mod stale;
mod witness;

pub(crate) use enforce::RepoScope;
pub use enforce::{
    coach_replay_jsonl, ensure_compiled_rules_bootstrapped, sync_offline_lessons_snapshot,
};
pub use stale::record as record_retirement;
pub(crate) use witness::{actor_for, config_for, session_tag};

pub const NAME: &str = "reflex";

const VERSION: &str = env!("CARGO_PKG_VERSION");
const MAX_WRITES: usize = 8;
const WRITE_BUDGET_MS: u128 = 250;
const FIRST_RUN_DAYS: u64 = 7;
const MAX_PENDING: usize = 500;
const MAX_DONE: usize = 2000;
const MAX_OPEN: usize = 500;
const MAX_COMMANDS: usize = 2000;
const RECENT_KEEP: usize = 20;
const RECENT_SHOWN: usize = 5;
const RECENT_DAYS: i64 = 7;
const TURN_BUDGET: usize = 24_000;
const NOTICE_RESERVE: usize = 1500;
const MANIFEST_KEEP: usize = 400;
const MANIFEST_IN_STOP: usize = 40;
const SNAPSHOT_KEEP: usize = 128;
const SESSIONS_KEEP: usize = 64;
const CONTEXTS_KEEP: usize = 16;
const HASHES_KEEP: usize = 4;
const FOLD_MIN: usize = 400;
const FOLD_OPENING: usize = 120;
const SEEN_KEEP: usize = 256;
const SAME_FIRING_SECS: i64 = 5;
const PERSIST_EVERY_SECS: i64 = 30;
const HEARTBEAT_EVERY_SECS: i64 = 30;
const LEDGER_ROTATE_BYTES: u64 = 8 * 1024 * 1024;
const RESOLUTION_MAX_TRIES: u32 = 50;
const NOTE_MARK: &str = "note\u{0}";
const STALE_MARK: &str = "stale\u{0}";

fn event_budget(event: &str) -> usize {
    match event {
        "UserPromptSubmit" | "SessionStart" | "SubagentStart" => 9_000,
        "PostToolUseFailure" => 1400,
        "Stop" | "SubagentStop" | "PreToolUse" | "PostToolUse" | "PostToolBatch"
        | "PostInvocation" => 600,
        _ => 0,
    }
}

pub fn schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "action": {"type": "string", "description": "hook (default), ledger or status."},
            "event": {"type": "string", "description": "The hook event name, e.g. PostToolUse."},
            "session": {"type": "string", "description": "The host's session id."},
            "host": {"type": "string", "description": "claude, codex, cursor, gemini, opencode."},
            "tool": {"type": "string", "description": "The tool the event is about."},
            "call": {"type": "string", "description": "The tool_use_id."},
            "agent": {"type": "string", "description": "The subagent's agent_id; empty for the main agent."},
            "command": {"type": "string", "description": "The shell command, on PreToolUse of a shell tool."},
            "source": {"type": "string", "description": "SessionStart source: startup, resume, clear or compact."},
            "format": {"type": "string", "description": "claude (default) for hook JSON, plain for {context}."},
            "since": {"type": "string", "description": "Ledger window, e.g. 30m, 24h, 7d."}
        }
    })
}

#[derive(Default)]
pub struct Connection {
    session: Option<String>,
}

pub type ConnectionState = Arc<std::sync::Mutex<Connection>>;

pub fn new_connection() -> ConnectionState {
    Arc::new(std::sync::Mutex::new(Connection::default()))
}

fn find_call_snapshot(g: &Global, conn: &ConnectionState, call: &str) -> Option<(String, String)> {
    let conn_session = conn.lock().ok().and_then(|c| c.session.clone());
    let resolved = conn_session
        .as_deref()
        .and_then(|sess| {
            g.sessions
                .get(sess)
                .and_then(|s| s.snapshots.iter().rev().find(|x| x.call == call))
                .map(|x| (sess.to_string(), x.agent.clone()))
        })
        .or_else(|| {
            g.sessions.iter().find_map(|(sid, s)| {
                s.snapshots
                    .iter()
                    .rev()
                    .find(|x| x.call == call)
                    .map(|x| (sid.clone(), x.agent.clone()))
            })
        })?;
    if let Ok(mut c) = conn.lock()
        && c.session.as_deref() != Some(resolved.0.as_str())
    {
        c.session = Some(resolved.0.clone());
    }
    Some(resolved)
}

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
    let Some(global) = global_for(storage) else {
        return;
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

fn attach_fold_block(original: &str, folded: &[String], result: &mut Value) -> Value {
    let block = json!({
        "folded": folded,
        "originalChars": original.len(),
        "foldedChars": result.to_string().len(),
        "originalSha256": sha256_hex(original),
        "note": "These memories are already in your context word for word, so their bodies are folded. recall(id=..., detail_level='full') returns any of them whole.",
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

const MEMORY_HOLD_DECAY_TURNS: u32 = 25;

fn is_standing_rule_row(row: &Value) -> bool {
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
    let Some(global) = global_for(storage) else {
        return;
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

fn named_ids(args: Option<&Value>) -> Vec<String> {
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

fn fold_value(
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

fn walk(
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

fn stub(body: &str, id: &str, held: &Held) -> String {
    let opening = trim_chars(body, FOLD_OPENING);
    format!(
        "{}… [held since turn {} via {}; recall(id='{id}', detail_level='full') unfolds it]",
        opening.trim_end(),
        held.turn,
        held.via
    )
}

pub(super) fn sha256_hex(s: &str) -> String {
    let digest = sha2::Sha256::digest(s.as_bytes());
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest {
        let _ = write!(out, "{b:02x}");
    }
    out
}

pub(super) fn sha256_prefix(s: &str, len: usize) -> String {
    trim_chars(&sha256_hex(s), len)
}

pub(super) fn trim_chars(s: &str, max: usize) -> String {
    s.chars().take(max).collect()
}

pub(super) fn now_rfc3339_secs() -> String {
    Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true)
}

pub(super) fn usize_to_u64(n: usize) -> u64 {
    u64::try_from(n).unwrap_or(u64::MAX)
}

pub(super) fn cap_vec_tail<T>(list: &mut Vec<T>, cap: usize) {
    if list.len() > cap {
        list.drain(..list.len() - cap);
    }
}

pub(super) fn v_str<'a>(v: &'a Value, keys: &[&str]) -> Option<&'a str> {
    keys.iter().find_map(|k| v.get(*k).and_then(Value::as_str))
}

fn fingerprint(body: &str) -> String {
    sha256_prefix(body, 16)
}

pub(super) fn is_hex(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_hexdigit())
}

pub(super) fn is_memory_id(s: &str) -> bool {
    if let Some(rest) = s.strip_prefix("mem-") {
        return rest.len() == 16 && is_hex(rest);
    }
    s.len() == 36
        && s.char_indices().all(|(i, c)| {
            if matches!(i, 8 | 13 | 18 | 23) {
                c == '-'
            } else {
                c.is_ascii_hexdigit()
            }
        })
}

fn is_digest(s: &str) -> bool {
    s.len() == 64 && is_hex(s)
}

pub(super) fn is_rule(s: &str) -> bool {
    let mut chars = s.chars();
    matches!(chars.next(), Some(c) if c.is_ascii_alphanumeric())
        && s.len() <= 64
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'))
}

// ---------------------------------------------------------------------------
// Input
// ---------------------------------------------------------------------------

#[derive(Default, Debug, Clone)]
struct Input {
    action: String,
    event: String,
    session: String,
    host: String,
    tool: String,
    call: String,
    agent: String,
    command: String,
    source: String,
    format: String,
    since: String,
    error: String,
    exit_code: Option<i64>,
    interrupt: bool,
    file: String,
    cwd: String,
    summary: String,
    trigger: String,
    stdout: String,
    stderr: String,
    error_raw: String,
    background: bool,
    prompt: String,
    last_assistant_message: String,
    stop_hook_active: bool,
    #[allow(
        clippy::struct_field_names,
        reason = "matches Claude Code hook JSON field names"
    )]
    tool_input: Value,
    tool_response: Value,
    tool_calls: Value,
    #[expect(dead_code, reason = "deserialized from IDE hook JSON payload")]
    from_model: String,
    to_model: String,
    worktree_path: String,
    open_intentions: Value,
    no_enforce: bool,
    completed_tools: Vec<String>,
    command_unreadable: bool,
}

fn is_unfilled_placeholder(t: &str) -> bool {
    t.starts_with("${")
        && t.ends_with('}')
        && t.len() > 3
        && t[2..t.len() - 1]
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
}

fn json_field(args: &Value, key: &str) -> Value {
    args.get(key).map_or(Value::Null, |v| decode_json(v, 0))
}

fn decode_json(v: &Value, depth: u8) -> Value {
    if depth > 2 {
        return v.clone();
    }
    match v {
        Value::String(s) => {
            let t = s.trim();
            if is_unfilled_placeholder(t) {
                return Value::Null;
            }
            if (t.starts_with('{') || t.starts_with('['))
                && t.len() <= 1 << 20
                && let Ok(parsed) = serde_json::from_str::<Value>(t)
            {
                return decode_json(&parsed, depth + 1);
            }
            v.clone()
        }
        Value::Array(rows) => {
            let texts: Vec<&str> = rows
                .iter()
                .filter(|r| v_str(r, &["type"]) == Some("text"))
                .filter_map(|r| v_str(r, &["text"]))
                .collect();
            if texts.len() == 1
                && texts.len() == rows.len()
                && let Some(&first_text) = texts.first()
            {
                let parsed = decode_json(&Value::String(first_text.to_string()), depth + 1);
                if parsed.is_object() {
                    return parsed;
                }
            }
            v.clone()
        }
        Value::Object(map) => {
            if let Some(inner) = map.get("structuredContent").filter(|x| x.is_object()) {
                return inner.clone();
            }
            if let Some(content) = map.get("content").filter(|x| x.is_array()) {
                let parsed = decode_json(content, depth + 1);
                if map.len() == 1 && parsed.is_object() {
                    return parsed;
                }
                if let Value::Object(mut inner) = parsed {
                    for (k, val) in map {
                        if k != "content" {
                            inner.entry(k.clone()).or_insert_with(|| val.clone());
                        }
                    }
                    return Value::Object(inner);
                }
            }
            v.clone()
        }
        _ => v.clone(),
    }
}

fn raw(args: &Value, keys: &[&str]) -> String {
    for k in keys {
        if let Some(s) = args.pointer(k).and_then(Value::as_str) {
            let t = s.trim();
            if t.is_empty() || is_unfilled_placeholder(t) {
                continue;
            }
            return s.to_string();
        }
    }
    String::new()
}

fn field(args: &Value, keys: &[&str]) -> String {
    for k in keys {
        if let Some(s) = args.get(*k).and_then(Value::as_str) {
            let t = s.trim();
            if !t.is_empty() && !is_unfilled_placeholder(t) {
                return t.to_string();
            }
        }
    }
    String::new()
}

fn clipped_text(args: &Value, keys: &[&str], max_chars: usize) -> String {
    for k in keys {
        if let Some(s) = args.get(*k).and_then(Value::as_str) {
            let t = s.trim();
            if !t.is_empty() && !is_unfilled_placeholder(t) {
                return trim_chars(s, max_chars);
            }
        }
    }
    String::new()
}

fn is_true(a: &Value, bool_keys: &[&str], str_keys: &[&str]) -> bool {
    bool_keys
        .iter()
        .any(|k| a.get(*k).and_then(Value::as_bool) == Some(true))
        || str_keys.iter().any(|k| {
            a.get(*k).and_then(Value::as_str).is_some_and(|s| {
                let t = s.trim();
                t.eq_ignore_ascii_case("true") || t == "1"
            })
        })
}

fn command_from_val(v: &Value) -> (String, bool) {
    match v {
        Value::String(s) => {
            let t = s.trim();
            if !t.is_empty() && !is_unfilled_placeholder(t) {
                (t.to_string(), false)
            } else {
                (String::new(), false)
            }
        }
        Value::Array(items) => {
            if items.is_empty() {
                return (String::new(), true);
            }
            let mut parts = Vec::with_capacity(items.len());
            for item in items {
                let Some(s) = item.as_str() else {
                    return (String::new(), true);
                };
                parts.push(s);
            }
            if parts.len() == 3 {
                let exe = parts.first().map_or_default(|p| {
                    p.rsplit(['/', '\\'])
                        .next()
                        .unwrap_or(p)
                        .to_ascii_lowercase()
                });
                let flag = parts.get(1).copied().unwrap_or("");
                if (matches!(exe.as_str(), "bash" | "sh" | "zsh" | "dash" | "bash.exe")
                    && matches!(flag, "-lc" | "-c" | "-cl"))
                    || (matches!(exe.as_str(), "pwsh" | "powershell" | "pwsh.exe" | "powershell.exe")
                        && flag.eq_ignore_ascii_case("-command"))
                    || (matches!(exe.as_str(), "cmd" | "cmd.exe")
                        && flag.eq_ignore_ascii_case("/c"))
                {
                    let inner = parts.get(2).copied().unwrap_or("").trim();
                    return if inner.is_empty() {
                        (String::new(), true)
                    } else {
                        (inner.to_string(), false)
                    };
                }
            }
            let joined = parts.join(" ").trim().to_string();
            if joined.is_empty() {
                (String::new(), true)
            } else {
                (joined, false)
            }
        }
        Value::Null => (String::new(), false),
        _ => (String::new(), true),
    }
}

fn parse_i64_val(v: &Value) -> Option<i64> {
    v.as_i64()
        .or_else(|| v.as_str().and_then(|s| s.trim().parse::<i64>().ok()))
}

fn error_text_from_obj(obj: &Value) -> String {
    for k in ["error", "error_message", "errorMessage"] {
        if let Some(v) = obj.get(k) {
            if let Some(s) = v.as_str() {
                let t = s.trim();
                if !t.is_empty() && !is_unfilled_placeholder(t) {
                    return t.to_string();
                }
            } else if let Some(msg) = v.get("message").and_then(Value::as_str) {
                let t = msg.trim();
                if !t.is_empty() && !is_unfilled_placeholder(t) {
                    return t.to_string();
                }
            }
        }
    }
    String::new()
}

impl Input {
    fn parse(args: Option<&Value>) -> Input {
        let empty = json!({});
        let a = args.unwrap_or(&empty);
        let raw_tool = field(a, &["tool", "tool_name", "toolName"]);
        let mut tool = raw_tool.clone();
        let mut nested = json_field(a, "tool_input");
        if raw_tool.eq_ignore_ascii_case("call_mcp_tool")
            && let Some(raw_leaf) = v_str(&nested, &["ToolName", "tool_name", "name"])
                .map(|s| s.trim().trim_matches('"'))
                .filter(|s| !s.is_empty())
        {
            let srv = v_str(&nested, &["ServerName", "server_name"])
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            let is_vestige_srv = matches!(
                srv.as_str(),
                "vestige"
                    | "vestige-mcp"
                    | "vestige_mcp"
                    | "vestige_vestige"
                    | "plugin_vestige_vestige"
            );
            tool = if is_vestige_srv {
                if raw_leaf.to_ascii_lowercase().starts_with("mcp__") {
                    raw_leaf.to_string()
                } else {
                    format!("mcp__vestige__{raw_leaf}")
                }
            } else {
                raw_leaf.to_string()
            };
            if let Some(inner_raw) = nested
                .get("Arguments")
                .or_else(|| nested.get("arguments"))
                .or_else(|| nested.get("args"))
            {
                let decoded = decode_json(inner_raw, 0);
                if decoded.is_object() {
                    nested = decoded;
                }
            }
        }
        let (command, command_unreadable) = {
            let mut found = String::new();
            let mut unreadable = false;
            for src in [a, &nested] {
                for k in ["command", "cmd", "command_line", "CommandLine"] {
                    if let Some(v) = src.get(k) {
                        let (c, bad) = command_from_val(v);
                        if !c.is_empty() {
                            found = c;
                            unreadable = false;
                            break;
                        }
                        if bad {
                            unreadable = true;
                        }
                    }
                }
                if !found.is_empty() {
                    break;
                }
            }
            if found.is_empty() && !nested.is_null() && !nested.is_object() {
                unreadable = true;
            }
            (found, unreadable)
        };
        let action = field(a, &["action"]);
        let host = field(a, &["host", "client"]);
        let file = field(
            a,
            &[
                "file",
                "file_path",
                "filePath",
                "path",
                "Path",
                "TargetFile",
                "target_file",
                "absolute_path",
                "AbsolutePath",
                "FilePath",
                "File",
                "notebook_path",
            ],
        );
        let raw_tool_response = json_field(a, "tool_response");
        let exit_code = a
            .get("exit_code")
            .or_else(|| a.get("exitCode"))
            .or_else(|| raw_tool_response.get("exit_code"))
            .or_else(|| raw_tool_response.get("exitCode"))
            .and_then(parse_i64_val);
        let top_is_error = is_true(a, &["is_error", "isError"], &["is_error", "isError"]);
        let resp_is_error = is_true(
            &raw_tool_response,
            &["isError", "is_error"],
            &["isError", "is_error"],
        );
        let mut event = field(a, &["event", "hook_event_name", "hookEventName"]);
        let mut error = {
            let e = error_text_from_obj(a);
            if e.is_empty() {
                error_text_from_obj(&raw_tool_response)
            } else {
                e
            }
        };
        if event == "PostToolUse"
            && (!error.trim().is_empty()
                || top_is_error
                || resp_is_error
                || exit_code.is_some_and(|c| c != 0))
        {
            event = "PostToolUseFailure".into();
            if error.trim().is_empty() {
                error = exit_code.map_or_else(
                    || "tool returned error".to_string(),
                    |c| format!("Exit code {c}"),
                );
            }
        }
        let cwd_top = field(
            a,
            &["cwd", "Cwd", "workdir", "working_directory", "workingDirectory"],
        );
        Input {
            action: if action.is_empty() {
                "hook".into()
            } else {
                action
            },
            event,
            session: field(
                a,
                &[
                    "session",
                    "session_id",
                    "sessionId",
                    "conversation_id",
                    "conversationId",
                ],
            ),
            host: if host.is_empty() {
                "claude".into()
            } else {
                host
            },
            tool,
            call: field(a, &["call", "tool_use_id", "toolUseId"]),
            agent: field(a, &["agent", "agent_id", "agentId"]),
            command,
            source: field(a, &["source"]),
            format: field(a, &["format"]),
            since: field(a, &["since"]),
            error,
            exit_code,
            interrupt: is_true(
                a,
                &["interrupt", "is_interrupt", "interrupted"],
                &["interrupt", "is_interrupt", "interrupted"],
            ) || is_true(
                &raw_tool_response,
                &["interrupt", "is_interrupt", "interrupted"],
                &["interrupt", "is_interrupt", "interrupted"],
            ),
            file: if file.is_empty() {
                field(
                    &nested,
                    &[
                        "file",
                        "file_path",
                        "filePath",
                        "path",
                        "Path",
                        "TargetFile",
                        "target_file",
                        "absolute_path",
                        "AbsolutePath",
                        "FilePath",
                        "File",
                        "notebook_path",
                    ],
                )
            } else {
                file
            },
            cwd: if cwd_top.is_empty() {
                field(
                    &nested,
                    &["cwd", "Cwd", "workdir", "working_directory", "workingDirectory"],
                )
            } else {
                cwd_top
            },
            summary: v_str(a, &["summary", "compact_summary"])
                .filter(|s| !is_unfilled_placeholder(s.trim()))
                .map_or_default(|s| trim_chars(s, 200_000)),
            trigger: field(a, &["trigger"]),
            stdout: {
                let s = raw(a, &["/stdout", "/output"]);
                if s.is_empty() {
                    let inner = raw(&raw_tool_response, &["/stdout", "/output"]);
                    if inner.is_empty() {
                        raw(a, &["/tool_response/stdout", "/tool_response/output"])
                    } else {
                        inner
                    }
                } else {
                    s
                }
            },
            stderr: {
                let s = raw(a, &["/stderr"]);
                if s.is_empty() {
                    let inner = raw(&raw_tool_response, &["/stderr"]);
                    if inner.is_empty() {
                        raw(a, &["/tool_response/stderr"])
                    } else {
                        inner
                    }
                } else {
                    s
                }
            },
            error_raw: {
                let s = raw(a, &["/error", "/error_message", "/errorMessage"]);
                if s.is_empty() {
                    raw(
                        &raw_tool_response,
                        &["/error", "/error_message", "/errorMessage"],
                    )
                } else {
                    s
                }
            },
            background: is_true(a, &["background"], &["background"])
                || nested.get("run_in_background") == Some(&Value::Bool(true)),
            prompt: clipped_text(a, &["prompt", "user_prompt", "message"], 16_000),
            last_assistant_message: clipped_text(
                a,
                &["last_assistant_message", "lastAssistantMessage"],
                32_000,
            ),
            stop_hook_active: is_true(
                a,
                &["stop_hook_active"],
                &["stop_hook_active", "stopHookActive"],
            ),
            tool_input: nested,
            tool_response: raw_tool_response,
            tool_calls: json_field(a, "tool_calls"),
            from_model: field(a, &["from_model", "fromModel"]),
            to_model: field(a, &["to_model", "toModel"]),
            worktree_path: field(a, &["worktree_path", "worktreePath"]),
            open_intentions: a.get("open_intentions").cloned().unwrap_or(Value::Null),
            no_enforce: matches!(a.get("enforce"), Some(Value::Bool(false)))
                || matches!(field(a, &["enforce"]).as_str(), "off" | "false" | "0"),
            completed_tools: a
                .get("completed_tools")
                .or_else(|| a.get("completedTools"))
                .and_then(Value::as_array)
                .map_or_default(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string)
                        .collect()
                }),
            command_unreadable,
        }
    }
}

// ---------------------------------------------------------------------------
// Gate receipts
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
struct GateRow {
    kind: String,
    digest: String,
    prev: String,
    rule: String,
    rule_name: String,
    ts: String,
    source: String,
    session: String,
    cwd: String,
    tool: String,
    preview: String,
    detail: String,
    action: String,
    call: String,
    gate_version: String,
    via: String,
    stop_receipt: String,
    #[serde(default)]
    tries: u32,
    #[serde(default)]
    single_use: bool,
}

fn clip(v: Option<&Value>, n: usize) -> String {
    let s = match v {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Null) | None => String::new(),
        Some(other) => other.to_string(),
    };
    trim_chars(&s.split_whitespace().collect::<Vec<_>>().join(" "), n)
}

impl GateRow {
    fn from_receipt(rec: &Value) -> Option<GateRow> {
        let kind = v_str(rec, &["decision"])?.to_string();
        let digest = v_str(rec, &["digest"])?.to_string();
        if !is_digest(&digest) {
            return None;
        }
        let row = GateRow {
            kind: kind.clone(),
            digest,
            prev: clip(rec.get("prev"), 64),
            rule: clip(rec.get("commitment"), 64),
            rule_name: clip(rec.get("rule"), 80),
            ts: clip(rec.get("ts"), 32),
            source: clip(rec.get("source"), 32),
            session: clip(rec.get("session"), 64),
            cwd: clip(rec.get("cwd"), 300),
            tool: clip(rec.get("tool"), 64),
            preview: clip(rec.get("action_preview"), 300),
            detail: clip(rec.get("detail").or_else(|| rec.get("why")), 300),
            action: clip(rec.get("action_digest"), 24),
            call: clip(rec.get("call"), 80),
            gate_version: clip(rec.get("gate_version"), 32),
            via: clip(rec.get("via"), 32),
            stop_receipt: clip(rec.get("stop_receipt"), 64),
            tries: 0,
            single_use: match rec.get("single_use") {
                Some(Value::Bool(v)) => *v,
                Some(Value::String(s)) => s.eq_ignore_ascii_case("true"),
                _ => false,
            },
        };
        match kind.as_str() {
            "STOP" => is_rule(&row.rule).then_some(row),
            "ALLOW" => (row.via == "law_lift" || !row.action.is_empty()).then_some(row),
            "PERMIT_GRANTED" => (is_digest(&row.stop_receipt) || !row.action.is_empty()).then_some(row),
            _ => None,
        }
    }

    fn d16(&self) -> String {
        trim_chars(&self.digest, 16)
    }
}

// ---------------------------------------------------------------------------
// State shared by every connection to one store
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct OpenStop {
    d16: String,
    node: String,
    session: String,
    rule: String,
    action: String,
    ts: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Resolution {
    node: String,
    how: String,
    ts: String,
    stop_d16: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Recent {
    d16: String,
    node: String,
    rule: String,
    ts: String,
    preview: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Persisted {
    #[serde(default)]
    files: Vec<(String, u64)>,
    #[serde(default)]
    tip: Option<String>,
    #[serde(default)]
    started: bool,
    #[serde(default)]
    lines_read: u64,
    #[serde(default)]
    chain_breaks: u64,
    #[serde(default)]
    pending: Vec<GateRow>,
    #[serde(default)]
    done: Vec<(String, String)>,
    #[serde(default)]
    rules: Vec<(String, String)>,
    #[serde(default)]
    open: Vec<OpenStop>,
    #[serde(default)]
    commands: Vec<(String, String)>,
    #[serde(default)]
    resolutions: Vec<(String, Resolution)>,
    #[serde(default)]
    recent: Vec<Recent>,
    #[serde(default)]
    ledger_tip: Option<String>,
    #[serde(default)]
    fixes: Vec<(String, pairing::Fix)>,
    #[serde(default)]
    retired: Vec<stale::Retirement>,
    #[serde(default)]
    retire_seq: u64,
    #[serde(default)]
    permits: Vec<enforce::Permit>,
}

pub(super) fn lookup<'a, T>(list: &'a [(String, T)], key: &str) -> Option<&'a T> {
    list.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v)
}

pub(super) fn upsert<T>(list: &mut Vec<(String, T)>, key: &str, value: T, cap: usize) {
    list.retain(|(k, _)| k != key);
    list.push((key.to_string(), value));
    cap_vec_tail(list, cap);
}

#[derive(Clone, Debug, Default)]
struct StopNote {
    d16: String,
    node: String,
    rule: String,
    rule_node: String,
    preview: String,
    detail: String,
    ts: String,
    resolution: Option<Resolution>,
}

#[derive(Clone, Debug, Default)]
struct Snapshot {
    call: String,
    agent: String,
    command: Option<String>,
    manifest: Vec<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Held {
    turn: u32,
    via: String,
    chars: usize,
    hashes: Vec<String>,
    #[serde(default)]
    hash: String,
    #[serde(default)]
    seq: u64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Context {
    held: Vec<(String, Held)>,
    #[serde(default)]
    touched: i64,
    #[serde(skip)]
    seq_now: u64,
}

impl Context {
    fn get(&self, id: &str) -> Option<&Held> {
        self.held.iter().find(|(k, _)| k == id).map(|(_, h)| h)
    }

    fn hold(&mut self, id: &str, turn: u32, via: &str, body: Option<&str>) {
        let mut h = match self.held.iter().position(|(k, _)| k == id) {
            Some(pos) => {
                let mut existing = self.held.remove(pos).1;
                existing.turn = turn;
                existing.via = via.to_string();
                existing.seq = self.seq_now;
                existing
            }
            None => Held {
                turn,
                via: via.to_string(),
                seq: self.seq_now,
                ..Held::default()
            },
        };
        if let Some(body) = body {
            h.chars = h.chars.max(body.len());
            h.hash = sha256_prefix(body, 16);
            let fp = fingerprint(body);
            if !h.hashes.contains(&fp) {
                h.hashes.push(fp);
                cap_vec_tail(&mut h.hashes, HASHES_KEEP);
            }
        }
        self.held.push((id.to_string(), h));
        cap_vec_tail(&mut self.held, MANIFEST_KEEP);
    }

    fn ids(&self) -> Vec<String> {
        self.held.iter().map(|(k, _)| k.clone()).collect()
    }

    fn digest(&self) -> String {
        manifest_digest(&self.ids())
    }
}

pub(super) fn manifest_digest(ids: &[String]) -> String {
    let mut sorted: Vec<&str> = ids.iter().map(String::as_str).collect();
    sorted.sort_unstable();
    sha256_prefix(&sorted.join("\n"), 16)
}

#[derive(Debug, Default)]
struct SessionState {
    contexts: HashMap<String, Context>,
    snapshots: VecDeque<Snapshot>,
    stops: Vec<StopNote>,
    told: Vec<String>,
    turn: u32,
    turn_started: i64,
    turn_chars: usize,
    last_prompt_hash: String,
    turn_ended: bool,
    seen: VecDeque<(String, i64)>,
    touched: i64,
    last_write: Option<String>,
    open_failures: Vec<pairing::OpenFailure>,
    notes: Vec<String>,
    checkpoint: Option<compaction::Checkpoint>,
    witness_pending: Vec<witness::Pending>,
    ledger: enforce::TurnLedger,
}

impl SessionState {
    fn context(&mut self, agent: &str) -> &mut Context {
        let now = Utc::now().timestamp();
        if !self.contexts.contains_key(agent)
            && self.contexts.len() >= CONTEXTS_KEEP
            && let Some(oldest) = self
                .contexts
                .iter()
                .filter(|(k, _)| !k.is_empty())
                .min_by_key(|(_, c)| c.touched)
                .map(|(k, _)| k.clone())
        {
            self.contexts.remove(&oldest);
        }
        let c = self.contexts.entry(agent.to_string()).or_default();
        c.touched = now;
        c
    }

    fn is_new_prompt_turn(&self, now: i64, prompt_hash: &str) -> bool {
        if self.turn == 0 || self.turn_ended {
            return true;
        }
        if !prompt_hash.is_empty() && !self.last_prompt_hash.is_empty() {
            return self.last_prompt_hash != prompt_hash;
        }
        now - self.turn_started > SAME_FIRING_SECS
    }

    fn effective_turn_for_prompt(&self, now: i64, prompt_hash: &str) -> u32 {
        if self.is_new_prompt_turn(now, prompt_hash) {
            self.turn.saturating_add(1)
        } else {
            self.turn
        }
    }

    fn start_turn_for_prompt(&mut self, now: i64, prompt_hash: &str) {
        if self.is_new_prompt_turn(now, prompt_hash) {
            self.turn = self.turn.saturating_add(1);
            self.turn_chars = 0;
            self.turn_started = now;
            self.turn_ended = false;
            if !prompt_hash.is_empty() {
                self.last_prompt_hash = prompt_hash.to_string();
            }
            self.ledger.begin_turn();
        } else if !prompt_hash.is_empty() && self.last_prompt_hash.is_empty() {
            self.last_prompt_hash = prompt_hash.to_string();
        }
    }

    fn forget_all(&mut self) {
        self.contexts.clear();
    }

    fn seen_before(&mut self, key: String, has_call: bool, now: i64) -> bool {
        let dup = self
            .seen
            .iter()
            .any(|(k, at)| *k == key && (has_call || now - at <= SAME_FIRING_SECS));
        if !dup {
            self.seen.push_back((key, now));
            while self.seen.len() > SEEN_KEEP {
                self.seen.pop_front();
            }
        }
        dup
    }
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct SavedSession {
    turn: u32,
    touched: i64,
    #[serde(default)]
    turn_started: i64,
    #[serde(default)]
    last_prompt_hash: String,
    #[serde(default)]
    turn_ended: bool,
    contexts: HashMap<String, Context>,
    #[serde(default)]
    checkpoint: Option<compaction::Checkpoint>,
    #[serde(default)]
    ledger: enforce::TurnLedger,
}

struct Global {
    dir: PathBuf,
    p: Persisted,
    sessions: HashMap<String, SessionState>,
    in_flight: Vec<String>,
    dirty: bool,
    last_persist: i64,
    last_heartbeat: i64,
    bg_running: bool,
}

use subtle::ConstantTimeEq as _;

fn acquire_state_lock(dir: &Path) -> std::io::Result<std::fs::File> {
    std::fs::create_dir_all(dir)?;
    let path = dir.join(".state.lock");
    let file = std::fs::File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)?;
    fs4::FileExt::lock(&file)?;
    Ok(file)
}

fn write_enveloped_atomic<T: Serialize>(
    dir: &Path,
    filename: &str,
    payload: &T,
) -> std::io::Result<()> {
    let payload_val = serde_json::to_value(payload).map_err(std::io::Error::other)?;
    let canonical = serde_json::to_string(&payload_val).map_err(std::io::Error::other)?;
    let digest = blake3::hash(canonical.as_bytes()).to_hex().to_string();
    let envelope = json!({
        "v": 1u8,
        "blake3": digest,
        "payload": payload_val,
    });
    let encoded = serde_json::to_vec(&envelope).map_err(std::io::Error::other)?;
    let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
    tmp.write_all(&encoded)?;
    tmp.as_file().sync_all()?;
    tmp.persist(dir.join(filename)).map_err(|e| e.error)?;
    Ok(())
}

pub(crate) fn load_enveloped_state<T: serde::de::DeserializeOwned>(
    path: &Path,
) -> Result<Option<T>, String> {
    if !path.exists() {
        return Ok(None);
    }
    let raw = std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let val: Value =
        serde_json::from_str(&raw).map_err(|e| format!("parse {}: {e}", path.display()))?;
    if let Some(obj) = val.as_object()
        && obj.contains_key("v")
        && obj.contains_key("blake3")
        && obj.contains_key("payload")
    {
        let ver = obj.get("v").and_then(Value::as_u64);
        if ver != Some(1) {
            return Err("STATE_ENVELOPE_TAMPERED: unsupported state envelope version".to_string());
        }
        let stored_hash = obj
            .get("blake3")
            .and_then(Value::as_str)
            .ok_or_else(|| "STATE_ENVELOPE_TAMPERED: missing blake3 digest".to_string())?;
        let payload = obj
            .get("payload")
            .ok_or_else(|| "STATE_ENVELOPE_TAMPERED: missing payload".to_string())?;
        let canonical =
            serde_json::to_string(payload).map_err(|e| format!("serialize payload: {e}"))?;
        let computed = blake3::hash(canonical.as_bytes()).to_hex().to_string();
        if !bool::from(stored_hash.as_bytes().ct_eq(computed.as_bytes())) {
            return Err(format!(
                "STATE_ENVELOPE_TAMPERED: BLAKE3 integrity check failed on {}",
                path.display()
            ));
        }
        let parsed = serde_json::from_value(payload.clone())
            .map_err(|e| format!("decode payload {}: {e}", path.display()))?;
        return Ok(Some(parsed));
    }
    serde_json::from_value(val)
        .map(Some)
        .map_err(|e| format!("decode legacy {}: {e}", path.display()))
}

/// Verify integrity of persisted reflex state files under `<data_dir>/reflex/`.
pub fn verify_reflex_state_integrity(data_dir: &Path) -> Result<(), String> {
    let dir = data_dir.join("reflex");
    let _lock = acquire_state_lock(&dir).map_err(|e| format!("lock: {e}"))?;
    let _p: Option<Persisted> = load_enveloped_state(&dir.join("state.json"))?;
    let _s: Option<HashMap<String, SavedSession>> =
        load_enveloped_state(&dir.join("sessions.json"))?;
    Ok(())
}

fn load_or_default_reject_tamper<T: serde::de::DeserializeOwned + Default>(
    path: &Path,
) -> Result<T, String> {
    match load_enveloped_state::<T>(path) {
        Ok(Some(v)) => Ok(v),
        Ok(None) => Ok(T::default()),
        Err(e) => Err(format!("STATE_CORRUPT: {e}")),
    }
}

struct PersistSnapshot {
    dir: PathBuf,
    saved: HashMap<String, SavedSession>,
    persisted: Persisted,
}

fn write_persist_snapshot(snap: &PersistSnapshot) -> std::io::Result<()> {
    let _lock = acquire_state_lock(&snap.dir)?;
    write_enveloped_atomic(&snap.dir, "sessions.json", &snap.saved)?;
    write_enveloped_atomic(&snap.dir, "state.json", &snap.persisted)?;
    Ok(())
}

fn write_heartbeat_disk(dir: &Path, now: i64) {
    if std::fs::create_dir_all(dir).is_ok() {
        let _ = std::fs::write(dir.join("heartbeat"), now.to_string());
    }
}

impl Global {
    fn load(dir: PathBuf) -> Result<Global, String> {
        let _lock = acquire_state_lock(&dir).ok();
        let p: Persisted = load_or_default_reject_tamper(&dir.join("state.json"))?;
        let saved: HashMap<String, SavedSession> =
            load_or_default_reject_tamper(&dir.join("sessions.json"))?;
        let sessions = saved
            .into_iter()
            .map(|(id, s)| {
                (
                    id,
                    SessionState {
                        contexts: s.contexts,
                        turn: s.turn,
                        turn_started: s.turn_started,
                        last_prompt_hash: s.last_prompt_hash,
                        turn_ended: s.turn_ended,
                        touched: s.touched,
                        checkpoint: s.checkpoint,
                        ledger: s.ledger,
                        ..SessionState::default()
                    },
                )
            })
            .collect();
        let mut g = Global {
            dir,
            p,
            sessions,
            in_flight: Vec::new(),
            dirty: false,
            last_persist: 0,
            last_heartbeat: 0,
            bg_running: false,
        };
        if g.p.ledger_tip.is_none() {
            g.p.ledger_tip = last_ledger_digest(&g.dir.join("ledger.jsonl"));
        }
        Ok(g)
    }

    fn session(&mut self, id: &str) -> &mut SessionState {
        let now = Utc::now().timestamp();
        if !self.sessions.contains_key(id)
            && self.sessions.len() >= SESSIONS_KEEP
            && let Some(oldest) = self
                .sessions
                .iter()
                .min_by_key(|(_, s)| s.touched)
                .map(|(k, _)| k.clone())
        {
            self.sessions.remove(&oldest);
        }
        let s = self.sessions.entry(id.to_string()).or_default();
        s.touched = now;
        s
    }

    fn take_persist_snapshot(&mut self, force: bool) -> Option<PersistSnapshot> {
        let now = Utc::now().timestamp();
        if !(force || (self.dirty && now - self.last_persist >= PERSIST_EVERY_SECS)) {
            return None;
        }
        let saved: HashMap<String, SavedSession> = self
            .sessions
            .iter()
            .filter(|(_, s)| {
                !s.contexts.is_empty()
                    || s.checkpoint.is_some()
                    || s.ledger.has_persisted_state()
                    || s.turn > 0
                    || s.turn_ended
            })
            .map(|(id, s)| {
                (
                    id.clone(),
                    SavedSession {
                        turn: s.turn,
                        touched: s.touched,
                        turn_started: s.turn_started,
                        last_prompt_hash: s.last_prompt_hash.clone(),
                        turn_ended: s.turn_ended,
                        contexts: s.contexts.clone(),
                        checkpoint: s.checkpoint.clone(),
                        ledger: s.ledger.clone(),
                    },
                )
            })
            .collect();
        let persisted = self.p.clone();
        self.dirty = false;
        self.last_persist = now;
        Some(PersistSnapshot {
            dir: self.dir.clone(),
            saved,
            persisted,
        })
    }

    fn take_heartbeat(&mut self) -> Option<(PathBuf, i64)> {
        let now = Utc::now().timestamp();
        if now - self.last_heartbeat >= HEARTBEAT_EVERY_SECS {
            self.last_heartbeat = now;
            Some((self.dir.clone(), now))
        } else {
            None
        }
    }
}

fn registry() -> &'static std::sync::Mutex<HashMap<PathBuf, Arc<std::sync::Mutex<Global>>>> {
    static REG: OnceLock<std::sync::Mutex<HashMap<PathBuf, Arc<std::sync::Mutex<Global>>>>> =
        OnceLock::new();
    REG.get_or_init(|| std::sync::Mutex::new(HashMap::new()))
}

fn try_global_for(storage: &Arc<Storage>) -> Result<Arc<std::sync::Mutex<Global>>, String> {
    let dir = storage.data_dir().join("reflex");
    {
        let reg = registry()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(existing) = reg.get(&dir) {
            return Ok(Arc::clone(existing));
        }
    }
    let loaded = Global::load(dir.clone())?;
    let mut reg = registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    Ok(Arc::clone(reg.entry(dir).or_insert_with(|| {
        Arc::new(std::sync::Mutex::new(loaded))
    })))
}

fn global_for(storage: &Arc<Storage>) -> Option<Arc<std::sync::Mutex<Global>>> {
    try_global_for(storage).ok()
}

// ---------------------------------------------------------------------------
// Reading the gate's receipts
// ---------------------------------------------------------------------------

fn day_files(rdir: &Path) -> Vec<(String, PathBuf)> {
    let Ok(rd) = std::fs::read_dir(rdir) else {
        return Vec::new();
    };
    let mut out: Vec<(String, PathBuf)> = rd
        .filter_map(Result::ok)
        .filter_map(|e| {
            let name = e.file_name().to_str()?.to_string();
            let stem = name.strip_suffix(".jsonl")?;
            NaiveDate::parse_from_str(stem, "%Y-%m-%d").ok()?;
            Some((name, e.path()))
        })
        .collect();
    out.sort();
    out
}

const MAX_RECEIPT_READ_BYTES: u64 = 4 * 1024 * 1024;

struct ScannedReceiptBatch {
    present_names: Vec<String>,
    mark_started: bool,
    skipped_old: Vec<(String, u64, Option<String>)>,
    read_chunks: Vec<(String, u64, String, bool)>,
}

fn read_receipt_deltas_from_disk(
    home: &Path,
    already_started: bool,
    prev_files: &[(String, u64)],
) -> Option<ScannedReceiptBatch> {
    let files = day_files(&home.join("receipts"));
    if files.is_empty() {
        return None;
    }
    let mut working_files = prev_files.to_vec();
    let mut skipped_old = Vec::new();
    if !already_started {
        let first = Utc::now().date_naive() - Days::new(FIRST_RUN_DAYS);
        for (name, path) in &files {
            let day = name
                .strip_suffix(".jsonl")
                .and_then(|s| NaiveDate::parse_from_str(s, "%Y-%m-%d").ok());
            if day.is_some_and(|d| d < first) {
                let size = std::fs::metadata(path).map_or(0, |m| m.len());
                upsert(&mut working_files, name, size, 4096);
                let tip = super::precedent::last_digest(path);
                skipped_old.push((name.clone(), size, tip));
            }
        }
    }
    let mut read_chunks = Vec::new();
    for (name, path) in &files {
        let Ok(size) = std::fs::metadata(path).map(|m| m.len()) else {
            continue;
        };
        let mut start = lookup(&working_files, name).copied().unwrap_or(0);
        let truncated = start > size;
        if truncated {
            start = 0;
        }
        if start == size {
            continue;
        }
        let Ok(mut f) = std::fs::File::open(path) else {
            continue;
        };
        if f.seek(SeekFrom::Start(start)).is_err() {
            continue;
        }
        let to_read = (size - start).min(MAX_RECEIPT_READ_BYTES);
        let mut buf = Vec::with_capacity(usize::try_from(to_read).unwrap_or(0));
        if f.take(to_read).read_to_end(&mut buf).is_err() {
            continue;
        }
        let end = buf.iter().rposition(|b| *b == b'\n').map_or(0, |i| i + 1);
        if end == 0 {
            continue;
        }
        let chunk = String::from_utf8_lossy(buf.get(..end).unwrap_or_default()).into_owned();
        read_chunks.push((name.clone(), start + usize_to_u64(end), chunk, truncated));
    }
    let present_names = files.into_iter().map(|(n, _)| n).collect();
    Some(ScannedReceiptBatch {
        present_names,
        mark_started: !already_started,
        skipped_old,
        read_chunks,
    })
}

fn apply_scanned_receipts(g: &mut Global, batch: ScannedReceiptBatch) {
    if batch.mark_started && !g.p.started {
        g.p.started = true;
        g.dirty = true;
        for (name, size, tip) in batch.skipped_old {
            upsert(&mut g.p.files, &name, size, 4096);
            if tip.is_some() {
                g.p.tip = tip;
            }
        }
    }
    for (name, new_offset, chunk, truncated) in batch.read_chunks {
        let cur_offset = lookup(&g.p.files, &name).copied().unwrap_or(0);
        if !truncated && new_offset <= cur_offset && cur_offset > 0 {
            continue;
        }
        if truncated {
            g.p.tip = None;
        }
        for line in chunk.lines() {
            if line.trim().is_empty() {
                continue;
            }
            g.p.lines_read += 1;
            let parsed = serde_json::from_str::<Value>(line.trim()).ok();
            let stored = parsed
                .as_ref()
                .and_then(|r| v_str(r, &["digest"]))
                .map(str::to_string);
            let broke = match (&parsed, &stored) {
                (Some(rec), Some(d)) => {
                    let linked =
                        g.p.tip
                            .as_deref()
                            .is_none_or(|t| v_str(rec, &["prev"]) == Some(t));
                    let own = super::precedent::gate_digest(rec).is_some_and(|x| x == *d);
                    !(linked && own)
                }
                _ => true,
            };
            if broke {
                g.p.chain_breaks += 1;
                continue;
            }
            g.p.tip = stored;
            if let Some(row) = parsed.as_ref().and_then(GateRow::from_receipt) {
                let d16 = row.d16();
                if lookup(&g.p.done, &d16).is_none()
                    && !g.p.pending.iter().any(|r| r.digest == row.digest)
                {
                    g.p.pending.push(row);
                }
            }
        }
        upsert(&mut g.p.files, &name, new_offset, 4096);
        g.dirty = true;
    }
    g.p.files
        .retain(|(n, _)| batch.present_names.iter().any(|p| p == n));
    cap_vec_tail(&mut g.p.pending, MAX_PENDING);
}

// ---------------------------------------------------------------------------
// Turning rows into memories
// ---------------------------------------------------------------------------

enum Job {
    Stop {
        row: GateRow,
        rule_node: Option<String>,
        manifest: Vec<String>,
        command: Option<String>,
        prior: Option<Resolution>,
    },
    Resolve {
        row: GateRow,
        stop: OpenStop,
        rule_node: Option<String>,
    },
}

enum Outcome {
    Stop {
        row: GateRow,
        node: String,
        rule_node: String,
        command: Option<String>,
        prior: Option<Resolution>,
        wrote: bool,
    },
    Resolve {
        row: GateRow,
        node: String,
        stop: OpenStop,
        wrote: bool,
    },
    Wait {
        digest: String,
    },
}

fn how_of(row: &GateRow) -> String {
    let preview = if row.preview.is_empty() {
        "(no preview)"
    } else {
        &row.preview
    };
    match row.kind.as_str() {
        "PERMIT_GRANTED" => format!(
            "the owner granted a one-time permit from their own terminal for action id {}",
            or_unknown(&row.action)
        ),
        _ if row.via == "law_lift" => {
            format!("the law's own compliant path, then the call ran once: {preview}")
        }
        _ => format!("the owner's one-time permit was used for: {preview}"),
    }
}

fn take_jobs(g: &mut Global, session: &str) -> Vec<Job> {
    let mut order: Vec<usize> = (0..g.p.pending.len()).collect();
    order.sort_by_key(|&i| {
        g.p.pending
            .get(i)
            .map(|r| (r.session != session, r.ts.clone()))
    });
    let mut jobs = Vec::new();
    let mut give_up = Vec::new();
    for i in order {
        if jobs.len() >= MAX_WRITES {
            break;
        }
        let Some(row) = g.p.pending.get(i).cloned() else {
            continue;
        };
        if g.in_flight.contains(&row.digest) {
            continue;
        }
        if row.kind == "STOP" {
            let rule_node = lookup(&g.p.rules, &row.rule).cloned();
            let prior = lookup(&g.p.resolutions, &row.rule).cloned();
            let (manifest, command) = g
                .sessions
                .get(&row.session)
                .and_then(|s| {
                    s.snapshots
                        .iter()
                        .rev()
                        .find(|x| !row.call.is_empty() && x.call == row.call)
                        .cloned()
                })
                .map_or_else(|| (Vec::new(), None), |s| (s.manifest, s.command));
            g.in_flight.push(row.digest.clone());
            jobs.push(Job::Stop {
                row,
                rule_node,
                manifest,
                command,
                prior,
            });
            continue;
        }
        let target = if row.kind == "PERMIT_GRANTED" {
            let want = trim_chars(&row.stop_receipt, 16);
            (!want.is_empty())
                .then(|| g.p.open.iter().find(|s| s.d16 == want).cloned())
                .flatten()
                .or_else(|| {
                    (!row.action.is_empty())
                        .then(|| g.p.open.iter().rev().find(|s| s.action == row.action).cloned())
                        .flatten()
                })
        } else {
            g.p.open
                .iter()
                .rev()
                .find(|s| {
                    s.session == row.session
                        && s.ts <= row.ts
                        && ((row.via == "law_lift" && s.rule == row.rule)
                            || (!row.action.is_empty() && s.action == row.action))
                })
                .cloned()
        };
        if let Some(stop) = target {
            let rule_node = lookup(&g.p.rules, &stop.rule).cloned();
            g.in_flight.push(row.digest.clone());
            jobs.push(Job::Resolve {
                row,
                stop,
                rule_node,
            });
        } else if let Some(r) = g.p.pending.get_mut(i) {
            r.tries += 1;
            if r.tries > RESOLUTION_MAX_TRIES {
                give_up.push(r.digest.clone());
            }
        }
    }
    if !give_up.is_empty() {
        g.p.pending.retain(|r| !give_up.contains(&r.digest));
        g.dirty = true;
    }
    jobs
}

struct Ctx<'a> {
    storage: &'a Arc<Storage>,
    cognitive: &'a Arc<Mutex<CognitiveEngine>>,
    output_config: &'a OutputConfig,
}

async fn tagged(ctx: &Ctx<'_>, tag: &str) -> Result<Option<String>, String> {
    let out = super::recall::execute(
        ctx.storage,
        ctx.cognitive,
        ctx.output_config,
        Some(json!({"handle": tag, "detail_level": "brief", "limit": 5})),
    )
    .await;
    let v = match out {
        Ok(v) => v,
        Err(e) if e.contains("handle_required") => return Ok(None),
        Err(e) => return Err(e),
    };
    if v_str(&v, &["error"]) == Some("handle_required") {
        return Ok(None);
    }
    for node in v
        .get("nodes")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default()
    {
        let has = node
            .get("tags")
            .and_then(Value::as_array)
            .is_some_and(|t| t.iter().any(|x| x.as_str() == Some(tag)));
        if let Some(id) = v_str(&node, &["id"])
            && has
            && is_memory_id(id)
        {
            return Ok(Some(id.to_string()));
        }
    }
    Ok(None)
}

async fn ingest(ctx: &Ctx<'_>, item: Value) -> Result<String, String> {
    let out = super::smart_ingest::execute(
        ctx.storage,
        ctx.cognitive,
        Some(json!({"items": [item], "outputProfile": "compact"})),
    )
    .await?;
    let res = out
        .get("results")
        .and_then(Value::as_array)
        .and_then(|r| r.first())
        .cloned()
        .unwrap_or(out);
    if let Some(id) =
        v_str(&res, &["nodeId", "echoNodeId", "duplicateOf"]).filter(|s| is_memory_id(s))
    {
        return Ok(id.to_string());
    }
    Err(format!(
        "smart_ingest saved nothing: {}",
        trim_chars(&res.to_string(), 300)
    ))
}

fn source_of(row: &GateRow) -> String {
    format!(
        "operator-gate receipt {}, vestige reflex {VERSION}",
        row.digest
    )
}

pub(super) fn or_unknown(s: &str) -> &str {
    if s.is_empty() { "unknown" } else { s }
}

fn prev_label(row: &GateRow) -> String {
    if row.prev.is_empty() {
        "start".to_string()
    } else {
        trim_chars(&row.prev, 16)
    }
}

fn rule_item(row: &GateRow) -> Value {
    let rule = &row.rule;
    let name = if row.rule_name.is_empty() {
        String::new()
    } else {
        format!(" {}", row.rule_name)
    };
    let short_sess = trim_chars(&row.session, 8);
    json!({
        "node_type": "pattern",
        "tags": [rule, format!("op-rule-{rule}"), "operator", "operator-rule"],
        "source": source_of(row),
        "content": format!(
            "OPERATOR RULE {rule}{name}. Recorded the first time this rule stopped a call: {} UTC, host {}, \
             session {}. The gate's reason that time: {}. Every stop under this rule is a memory tagged \
             operator-stop and {rule} that is derived_from this memory, so a causal walk from any of those \
             stops reaches the rule.",
            row.ts,
            or_unknown(&row.source),
            or_unknown(&short_sess),
            if row.detail.is_empty() { "not given" } else { &row.detail },
        ),
    })
}

fn stop_item(row: &GateRow, rule_node: &str, manifest: &[String], command: Option<&str>) -> Value {
    let d16 = row.d16();
    let name = if row.rule_name.is_empty() {
        String::new()
    } else {
        format!(" {}", row.rule_name)
    };
    let short_sess = trim_chars(&row.session, 8);
    let mut content = format!(
        "OPERATOR STOP, recorded from the gate's own receipt. When: {} UTC. Host: {}, session {}. \
         Working directory: {}. Tool: {}. Rule: {}{name}. Command, as the gate's redacted preview: {}. \
         Why: {}. Receipt digest {d16}, chain prev {}, gate version {}, action id {}. Nothing was run. \
         Derived from the rule memory {rule_node}. The way forward is the compliant path the stop named, or a \
         one-time permit for that action id, which only the owner grants from their own terminal.",
        row.ts,
        or_unknown(&row.source),
        or_unknown(&short_sess),
        or_unknown(&row.cwd),
        or_unknown(&row.tool),
        row.rule,
        if row.preview.is_empty() {
            "none"
        } else {
            &row.preview
        },
        if row.detail.is_empty() {
            "not given"
        } else {
            &row.detail
        },
        prev_label(row),
        or_unknown(&row.gate_version),
        if row.action.is_empty() {
            "none"
        } else {
            &row.action
        },
    );
    if !manifest.is_empty() {
        let shown: Vec<&str> = manifest
            .iter()
            .rev()
            .take(MANIFEST_IN_STOP)
            .map(String::as_str)
            .collect();
        let _ = write!(
            content,
            " Context manifest {} over the {} memories in this agent's context at that tool call; \
             newest first, {} of them: {}.",
            manifest_digest(manifest),
            manifest.len(),
            shown.len(),
            shown.join(", ")
        );
    }
    if let Some(c) = command {
        let _ = write!(content, " Command fingerprint {c}.");
    }
    let mut tags = vec![
        row.rule.clone(),
        format!("op-receipt-{d16}"),
        "operator".into(),
        "operator-stop".into(),
    ];
    if !row.session.is_empty() {
        tags.push(session_tag(&row.session));
    }
    json!({
        "node_type": "event",
        "tags": tags,
        "source": source_of(row),
        "links": [{"kind": "derived_from", "to": rule_node}],
        "content": content,
    })
}

fn resolution_item(row: &GateRow, stop: &OpenStop, rule_node: Option<&str>) -> Value {
    let d16 = row.d16();
    let mut links = vec![json!({"kind": "closes", "to": stop.node})];
    if let Some(r) = rule_node {
        links.push(json!({"kind": "derived_from", "to": r}));
    }
    let mut tags = vec![
        stop.rule.clone(),
        format!("op-resolution-{d16}"),
        "operator".into(),
        "operator-resolution".into(),
    ];
    if !row.session.is_empty() {
        tags.push(session_tag(&row.session));
    }
    let short_sess = trim_chars(&row.session, 8);
    json!({
        "node_type": "event",
        "tags": tags,
        "source": source_of(row),
        "links": links,
        "content": format!(
            "OPERATOR RESOLUTION, recorded from the gate's own receipt. When: {} UTC. Host: {}, session {}. \
             How the stop was answered: {}. This closes the stop {} (receipt {}) under {}. \
             Receipt digest {d16}, chain prev {}. The gate decided; this records how its stop was answered.",
            row.ts,
            or_unknown(&row.source),
            or_unknown(&short_sess),
            how_of(row),
            stop.node,
            stop.d16,
            stop.rule,
            prev_label(row),
        ),
    })
}

async fn run_job(ctx: &Ctx<'_>, job: Job) -> Result<Outcome, (String, String)> {
    match job {
        Job::Stop {
            row,
            rule_node,
            manifest,
            command,
            prior,
        } => {
            let digest = row.digest.clone();
            let fail = |e: String| (digest.clone(), e);
            if let Some(node) = tagged(ctx, &format!("op-receipt-{}", row.d16()))
                .await
                .map_err(fail)?
            {
                let rule_node = match rule_node {
                    Some(r) => r,
                    None => tagged(ctx, &format!("op-rule-{}", row.rule))
                        .await
                        .map_err(fail)?
                        .unwrap_or_default(),
                };
                return Ok(Outcome::Stop {
                    row,
                    node,
                    rule_node,
                    command,
                    prior,
                    wrote: false,
                });
            }
            let rule_node = match rule_node {
                Some(r) => r,
                None => match tagged(ctx, &format!("op-rule-{}", row.rule))
                    .await
                    .map_err(fail)?
                {
                    Some(r) => r,
                    None => ingest(ctx, rule_item(&row)).await.map_err(fail)?,
                },
            };
            let node = ingest(
                ctx,
                stop_item(&row, &rule_node, &manifest, command.as_deref()),
            )
            .await
            .map_err(fail)?;
            Ok(Outcome::Stop {
                row,
                node,
                rule_node,
                command,
                prior,
                wrote: true,
            })
        }
        Job::Resolve {
            row,
            stop,
            rule_node,
        } => {
            let digest = row.digest.clone();
            let fail = |e: String| (digest.clone(), e);
            if let Some(node) = tagged(ctx, &format!("op-resolution-{}", row.d16()))
                .await
                .map_err(fail)?
            {
                return Ok(Outcome::Resolve {
                    row,
                    node,
                    stop,
                    wrote: false,
                });
            }
            let node = ingest(ctx, resolution_item(&row, &stop, rule_node.as_deref()))
                .await
                .map_err(fail)?;
            Ok(Outcome::Resolve {
                row,
                node,
                stop,
                wrote: true,
            })
        }
    }
}

fn job_row(job: &Job) -> &GateRow {
    match job {
        Job::Stop { row, .. } | Job::Resolve { row, .. } => row,
    }
}

struct BgRunGuard {
    global: Arc<std::sync::Mutex<Global>>,
    digests: Vec<String>,
    disarmed: bool,
}

impl Drop for BgRunGuard {
    fn drop(&mut self) {
        if self.disarmed {
            return;
        }
        if let Ok(mut g) = self.global.lock() {
            g.bg_running = false;
            for d in &self.digests {
                g.in_flight.retain(|x| x != d);
            }
        }
    }
}

fn spawn_background(
    global: &Arc<std::sync::Mutex<Global>>,
    storage: &Arc<Storage>,
    cognitive: &Arc<Mutex<CognitiveEngine>>,
    output_config: &Arc<OutputConfig>,
    jobs: Vec<Job>,
) {
    if jobs.is_empty() {
        return;
    }
    let digests: Vec<String> = jobs.iter().map(|j| job_row(j).digest.clone()).collect();
    {
        let Ok(mut g) = global.lock() else {
            return;
        };
        if g.bg_running || tokio::runtime::Handle::try_current().is_err() {
            for d in &digests {
                g.in_flight.retain(|x| x != d);
            }
            return;
        }
        g.bg_running = true;
    }
    let global = Arc::clone(global);
    let storage = Arc::clone(storage);
    let cognitive = Arc::clone(cognitive);
    let output_config = Arc::clone(output_config);
    tokio::spawn(async move {
        let mut bg_guard = BgRunGuard {
            global: Arc::clone(&global),
            digests,
            disarmed: false,
        };
        let started = Instant::now();
        let ctx = Ctx {
            storage: &storage,
            cognitive: &cognitive,
            output_config: &output_config,
        };
        let mut outcomes = Vec::new();
        for job in jobs {
            match run_job(&ctx, job).await {
                Ok(o) => outcomes.push(o),
                Err((digest, e)) => {
                    tracing::warn!(error = %e, "reflex background write waits for a later firing");
                    outcomes.push(Outcome::Wait { digest });
                }
            }
        }
        let (pending_ledger, persist_snap) = {
            let Ok(mut g) = global.lock() else {
                return;
            };
            let wrote: Vec<Value> = outcomes
                .into_iter()
                .filter_map(|o| apply(&mut g, o))
                .collect();
            let (ledger, snap) = if wrote.is_empty() {
                (None, None)
            } else {
                let inp = Input {
                    event: "background".into(),
                    host: "reflex".into(),
                    ..Input::default()
                };
                let l = prepare_ledger_write(
                    &mut g,
                    &inp,
                    0,
                    &[],
                    &wrote,
                    started.elapsed().as_millis(),
                    json!({}),
                );
                let s = g.take_persist_snapshot(true);
                (Some(l), s)
            };
            g.bg_running = false;
            bg_guard.disarmed = true;
            (ledger, snap)
        };
        if let Some(l) = pending_ledger
            && let Err(err) = flush_ledger_write(&l)
        {
            tracing::error!(error = %err, "reflex bg ledger write failed");
        }
        if let Some(s) = persist_snap
            && let Err(err) = write_persist_snapshot(&s)
        {
            tracing::error!(error = %err, "reflex bg persist snapshot write failed");
        }
    });
}

fn apply(g: &mut Global, outcome: Outcome) -> Option<Value> {
    match outcome {
        Outcome::Wait { digest } => {
            g.in_flight.retain(|d| *d != digest);
            None
        }
        Outcome::Stop {
            row,
            node,
            rule_node,
            command,
            prior,
            wrote,
        } => {
            let d16 = row.d16();
            g.in_flight.retain(|d| *d != row.digest);
            g.p.pending.retain(|r| r.digest != row.digest);
            upsert(&mut g.p.done, &d16, node.clone(), MAX_DONE);
            if !rule_node.is_empty() {
                upsert(&mut g.p.rules, &row.rule, rule_node.clone(), 1000);
            }
            if let Some(c) = &command {
                upsert(&mut g.p.commands, c, d16.clone(), MAX_COMMANDS);
            }
            g.p.open.retain(|s| s.d16 != d16);
            g.p.open.push(OpenStop {
                d16: d16.clone(),
                node: node.clone(),
                session: row.session.clone(),
                rule: row.rule.clone(),
                action: row.action.clone(),
                ts: row.ts.clone(),
            });
            cap_vec_tail(&mut g.p.open, MAX_OPEN);
            g.p.recent.retain(|r| r.d16 != d16);
            g.p.recent.push(Recent {
                d16: d16.clone(),
                node: node.clone(),
                rule: row.rule.clone(),
                ts: row.ts.clone(),
                preview: trim_chars(&row.preview, 120),
            });
            cap_vec_tail(&mut g.p.recent, RECENT_KEEP);
            if !row.session.is_empty() {
                let note = StopNote {
                    d16: d16.clone(),
                    node: node.clone(),
                    rule: row.rule.clone(),
                    rule_node,
                    preview: trim_chars(&row.preview, 160),
                    detail: trim_chars(&row.detail, 200),
                    ts: row.ts.clone(),
                    resolution: prior,
                };
                let s = g.session(&row.session);
                if !s.stops.iter().any(|x| x.d16 == d16) {
                    s.stops.push(note);
                }
            }
            g.dirty = true;
            Some(
                json!({"kind": "stop", "receipt": d16, "memory": node, "rule": row.rule, "new": wrote}),
            )
        }
        Outcome::Resolve {
            row,
            node,
            stop,
            wrote,
        } => {
            g.in_flight.retain(|d| *d != row.digest);
            g.p.pending.retain(|r| r.digest != row.digest);
            g.p.open.retain(|s| s.d16 != stop.d16);
            upsert(
                &mut g.p.resolutions,
                &stop.rule,
                Resolution {
                    node: node.clone(),
                    how: how_of(&row),
                    ts: row.ts.clone(),
                    stop_d16: stop.d16.clone(),
                },
                1000,
            );
            enforce::register_single_use(g, &row, &stop.d16);
            g.dirty = true;
            Some(
                json!({"kind": "resolution", "receipt": row.d16(), "memory": node, "closes": stop.node, "new": wrote}),
            )
        }
    }
}

// ---------------------------------------------------------------------------
// What the agent is told
// ---------------------------------------------------------------------------

pub(super) fn command_hash(command: &str) -> String {
    let normalized = command.split_whitespace().collect::<Vec<_>>().join(" ");
    sha256_prefix(&normalized, 16)
}

pub(super) fn hhmm(ts: &str) -> String {
    ts.get(11..16)
        .map_or_else(|| ts.to_string(), |t| format!("{t}Z"))
}

fn stop_line(n: &StopNote) -> String {
    let mut line = format!(
        "Operator stopped `{}` under {} at {} (receipt {}). Saved as {}{}.",
        if n.preview.is_empty() {
            "(no preview)"
        } else {
            &n.preview
        },
        n.rule,
        hhmm(&n.ts),
        n.d16,
        n.node,
        if n.rule_node.is_empty() {
            String::new()
        } else {
            format!(", derived from its rule {}", n.rule_node)
        },
    );
    if !n.detail.is_empty() {
        let _ = write!(line, " Why: {}.", n.detail.trim_end_matches('.'));
    }
    if let Some(r) = &n.resolution {
        let _ = write!(
            line,
            " Last time {} stopped a call it was answered by {} ({}).",
            n.rule,
            r.how.trim_end_matches('.'),
            r.node
        );
    }
    line.push_str(" Take the safe path the stop named, or ask the owner for a one-time permit.");
    line
}

fn compose(g: &mut Global, inp: &Input, lead: &[String]) -> (String, Vec<String>) {
    let budget = event_budget(&inp.event);
    if budget == 0 || inp.session.is_empty() {
        return (String::new(), Vec::new());
    }
    let recent = g.p.recent.clone();
    let retired = g.p.retired.clone();
    let seq_now = g.p.retire_seq;
    let s = g.session(&inp.session);
    let cap = if matches!(inp.event.as_str(), "SessionStart" | "SubagentStart") {
        budget
    } else {
        budget.min(TURN_BUDGET.saturating_sub(s.turn_chars))
    };
    if cap == 0 {
        return (String::new(), Vec::new());
    }
    let mut passport_tail: Option<(String, Option<String>)> = None;
    let mut lines: Vec<(String, Option<String>)> = lead
        .iter()
        .filter_map(|l| {
            if inp.event == "SubagentStart" && l.starts_with("SubagentPassport issued:") {
                passport_tail = Some((l.clone(), None));
                None
            } else {
                Some((l.clone(), None))
            }
        })
        .collect();
    match inp.event.as_str() {
        "SessionStart" if inp.source == "compact" => {
            for n in s.stops.iter().filter(|n| s.told.contains(&n.d16)) {
                lines.push((format!("Before compaction: {}", stop_line(n)), None));
            }
        }
        "SessionStart" => {
            let now = Utc::now().timestamp();
            let fresh: Vec<&Recent> = recent
                .iter()
                .rev()
                .filter(|r| {
                    DateTime::parse_from_rfc3339(&r.ts)
                        .is_ok_and(|t| now - t.timestamp() <= RECENT_DAYS * 86_400)
                })
                .take(RECENT_SHOWN)
                .collect();
            if !fresh.is_empty() {
                lines.push((
                    format!(
                        "Operator stopped {} action{} on this machine in the last {RECENT_DAYS} days. Each stop is a Vestige memory; recall its handle to see why, and take the safe path it names instead of trying the same thing again:",
                        fresh.len(),
                        if fresh.len() == 1 { "" } else { "s" }
                    ),
                    None,
                ));
                for r in fresh {
                    lines.push((
                        format!(
                            "- {} {}: {} -> recall(handle=\"op-receipt-{}\")",
                            r.rule,
                            r.ts,
                            if r.preview.is_empty() {
                                "(no preview)"
                            } else {
                                &r.preview
                            },
                            r.d16
                        ),
                        None,
                    ));
                }
            }
        }
        "SubagentStart" => {
            let told: Vec<&StopNote> = s.stops.iter().filter(|n| s.told.contains(&n.d16)).collect();
            if !told.is_empty() {
                lines.push((
                    "Operator stops in this session so far, which hold for you too:".to_string(),
                    None,
                ));
                for n in told.iter().rev().take(3) {
                    lines.push((format!("- {}", stop_line(n)), None));
                }
            }
        }
        _ => {
            for n in s.stops.iter().filter(|n| !s.told.contains(&n.d16)) {
                lines.push((stop_line(n), Some(n.d16.clone())));
            }
        }
    }
    if let Some(ctx) = s.contexts.get(&inp.agent) {
        for (line, old) in stale::lines(&retired, &inp.session, &inp.agent, ctx) {
            lines.push((line, Some(format!("{STALE_MARK}{old}"))));
        }
    }
    for note in &s.notes {
        lines.push((note.clone(), Some(format!("{NOTE_MARK}{note}"))));
    }
    let passport_reserve = passport_tail.as_ref().map_or(0, |(p, _)| p.len() + 1);
    let body_cap = cap.saturating_sub(passport_reserve);
    let mut text = String::new();
    let mut told = Vec::new();
    for (line, d16) in lines {
        let add = if text.is_empty() {
            line.len()
        } else {
            line.len() + 1
        };
        if text.len() + add > body_cap {
            break;
        }
        if !text.is_empty() {
            text.push('\n');
        }
        text.push_str(&line);
        if let Some(d) = d16 {
            told.push(d);
        }
    }
    if let Some((passport_line, d16)) = passport_tail {
        let add = if text.is_empty() {
            passport_line.len()
        } else {
            passport_line.len() + 1
        };
        if text.len() + add <= cap {
            if !text.is_empty() {
                text.push('\n');
            }
            text.push_str(&passport_line);
            if let Some(d) = d16 {
                told.push(d);
            }
        }
    }
    s.turn_chars += text.len();
    let (stale_told, told): (Vec<String>, Vec<String>) =
        told.into_iter().partition(|d| d.starts_with(STALE_MARK));
    if let Some(ctx) = s.contexts.get_mut(&inp.agent) {
        for item in &stale_told {
            if let Some(old) = item.strip_prefix(STALE_MARK) {
                ctx.held.retain(|(k, _)| k != old);
            }
        }
    }
    let (notes, told): (Vec<String>, Vec<String>) =
        told.into_iter().partition(|d| d.starts_with(NOTE_MARK));
    for item in notes {
        if let Some(n) = item.strip_prefix(NOTE_MARK) {
            s.notes.retain(|x| x != n);
        }
    }
    for d in &told {
        if !s.told.contains(d) {
            s.told.push(d.clone());
        }
    }
    let told_nodes: Vec<String> = s
        .stops
        .iter()
        .filter(|n| told.contains(&n.d16))
        .map(|n| n.node.clone())
        .collect();
    let turn = s.turn;
    let ctx = s.context(&inp.agent);
    ctx.seq_now = seq_now;
    for id in told_nodes {
        ctx.hold(&id, turn, "reflex", None);
    }
    (text, told)
}

// ---------------------------------------------------------------------------
// The Hook Ledger
// ---------------------------------------------------------------------------

fn ledger_digest(row: &Value) -> String {
    let mut body = row.clone();
    if let Some(o) = body.as_object_mut() {
        o.remove("digest");
    }
    sha256_hex(&body.to_string())
}

fn last_ledger_digest(path: &Path) -> Option<String> {
    let text = std::fs::read_to_string(path).ok()?;
    let line = text.lines().rev().find(|l| !l.trim().is_empty())?;
    v_str(&serde_json::from_str::<Value>(line).ok()?, &["digest"]).map(str::to_string)
}

struct PendingLedgerWrite {
    dir: PathBuf,
    line: String,
}

fn prepare_ledger_write(
    g: &mut Global,
    inp: &Input,
    chars: usize,
    told: &[String],
    wrote: &[Value],
    ms: u128,
    extra: Value,
) -> PendingLedgerWrite {
    let mut row = json!({
        "v": 1,
        "ts": now_rfc3339_secs(),
        "event": inp.event,
        "session": inp.session,
        "host": inp.host,
        "tool": inp.tool,
        "call": inp.call,
        "chars": chars,
        "told": told,
        "wrote": wrote,
        "pending": g.p.pending.len(),
        "chainBreaks": g.p.chain_breaks,
        "ms": u64::try_from(ms).unwrap_or(u64::MAX),
        "prev": g.p.ledger_tip.clone().unwrap_or_else(|| "0".repeat(64)),
    });
    if !inp.agent.is_empty()
        && let Some(o) = row.as_object_mut()
    {
        o.insert("agent".to_string(), json!(inp.agent));
    }
    if let (Some(o), Value::Object(more)) = (row.as_object_mut(), extra) {
        for (k, v) in more {
            o.insert(k, v);
        }
    }
    let digest = ledger_digest(&row);
    if let Some(o) = row.as_object_mut() {
        o.insert("digest".to_string(), json!(digest));
    }
    g.p.ledger_tip = Some(digest);
    PendingLedgerWrite {
        dir: g.dir.clone(),
        line: format!("{row}\n"),
    }
}

fn flush_ledger_write(pending: &PendingLedgerWrite) -> std::io::Result<()> {
    std::fs::create_dir_all(&pending.dir)?;
    let path = pending.dir.join("ledger.jsonl");
    if std::fs::metadata(&path).is_ok_and(|m| m.len() > LEDGER_ROTATE_BYTES) {
        std::fs::rename(&path, pending.dir.join("ledger.jsonl.1"))?;
    }
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)?;
    f.write_all(pending.line.as_bytes())?;
    Ok(())
}

fn parse_since(s: &str) -> Option<i64> {
    let t = s.trim();
    if t.is_empty() {
        return Some(86_400);
    }
    let unit = t.chars().last()?;
    let num = t.strip_suffix(unit)?;
    let mult = match unit {
        'm' => 60,
        'h' => 3600,
        'd' => 86_400,
        'w' => 604_800,
        _ => return None,
    };
    num.trim().parse::<i64>().ok().map(|n| n * mult)
}

fn ledger_view(storage: &Arc<Storage>, inp: &Input) -> Value {
    ledger_at(&storage.data_dir().join("reflex"), &inp.since)
}

pub fn report(data_dir: &Path, since: &str) -> Value {
    let dir = data_dir.join("reflex");
    let mut view = ledger_at(&dir, since);
    let state_res = load_enveloped_state::<Persisted>(&dir.join("state.json"));
    let state_err = state_res.as_ref().err().cloned();
    let state = state_res.ok().flatten();
    let heartbeat = match std::fs::read_to_string(dir.join("heartbeat")) {
        Ok(t) => t.trim().parse::<i64>().ok(),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
        Err(err) => {
            tracing::warn!(error = %err, "reflex report could not read heartbeat");
            None
        }
    };
    if let Some(o) = view.as_object_mut() {
        o.insert(
            "receipts".into(),
            match (state, state_err) {
                (Some(p), _) => json!({
                    "linesRead": p.lines_read,
                    "chainBreaks": p.chain_breaks,
                    "filesTracked": p.files.len(),
                    "stopsRecorded": p.done.len(),
                    "rules": p.rules.len(),
                    "openStops": p.open.len(),
                    "pending": p.pending.len(),
                }),
                (None, Some(err)) => json!({"error": err}),
                (None, None) => json!({"note": "reflex has not run against this store yet"}),
            },
        );
        o.insert(
            "lastFiringSecondsAgo".into(),
            json!(heartbeat.map(|h| Utc::now().timestamp() - h)),
        );
    }
    view
}

fn ledger_at(dir: &Path, since: &str) -> Value {
    let path = dir.join("ledger.jsonl");
    let since_label = if since.is_empty() { "24h" } else { since };
    let Some(window) = parse_since(since) else {
        return json!({"error": "invalid since: use forms like 30m, 24h, 7d"});
    };
    let cutoff = Utc::now().timestamp() - window;
    let text = std::fs::read_to_string(&path).unwrap_or_default();
    let mut prev: Option<String> = None;
    let (mut checked, mut breaks, mut firings) = (0usize, 0usize, 0usize);
    let (mut chars, mut stops, mut resolutions, mut told, mut folds, mut saved) =
        (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut injected, mut skipped, mut dropped, mut duplicates) = (0u64, 0u64, 0u64, 0u64);
    let mut by_event: BTreeMap<String, u64> = BTreeMap::new();
    let mut saved_by_tool: BTreeMap<String, u64> = BTreeMap::new();
    let mut sessions: Vec<String> = Vec::new();
    let mut last: VecDeque<Value> = VecDeque::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let Ok(row) = serde_json::from_str::<Value>(line) else {
            breaks += 1;
            prev = None;
            continue;
        };
        checked += 1;
        let stored = v_str(&row, &["digest"]).unwrap_or_default().to_string();
        let linked = prev
            .as_deref()
            .is_none_or(|p| v_str(&row, &["prev"]) == Some(p));
        if !linked || ledger_digest(&row) != stored {
            breaks += 1;
        }
        prev = Some(stored);
        let ts = v_str(&row, &["ts"])
            .and_then(|t| DateTime::parse_from_rfc3339(t).ok())
            .map_or(0, |t| t.timestamp());
        if ts < cutoff {
            continue;
        }
        firings += 1;
        chars += row.get("chars").and_then(Value::as_u64).unwrap_or(0);
        *by_event
            .entry(v_str(&row, &["event"]).unwrap_or("").to_string())
            .or_default() += 1;
        let count = |k: &str| {
            row.get(k)
                .and_then(Value::as_array)
                .map_or(0, |a| usize_to_u64(a.len()))
        };
        told += count("told");
        for w in row
            .get("wrote")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default()
        {
            if w.get("new").and_then(Value::as_bool) == Some(true) {
                match v_str(&w, &["kind"]) {
                    Some("stop") => stops += 1,
                    Some("resolution") => resolutions += 1,
                    _ => {}
                }
            }
        }
        if let Some(f) = row.get("fold") {
            folds += 1;
            let before = f.get("originalChars").and_then(Value::as_u64).unwrap_or(0);
            let after = row
                .get("sentChars")
                .and_then(Value::as_u64)
                .unwrap_or(before);
            let cut = before.saturating_sub(after);
            saved += cut;
            *saved_by_tool
                .entry(v_str(&row, &["tool"]).unwrap_or("").to_string())
                .or_default() += cut;
        }
        injected += count("injected");
        skipped += count("skipped");
        dropped += count("dropped");
        if row.get("duplicate").and_then(Value::as_bool) == Some(true) {
            duplicates += 1;
        }
        if let Some(s) = v_str(&row, &["session"]).filter(|s| !s.is_empty())
            && !sessions.iter().any(|x| x == s)
        {
            sessions.push(s.to_string());
        }
        last.push_back(row);
        if last.len() > 10 {
            last.pop_front();
        }
    }
    json!({
        "ledger": path.display().to_string(),
        "since": since_label,
        "firings": firings,
        "byEvent": by_event,
        "charsTold": chars,
        "stopsTold": told,
        "stopsRecorded": stops,
        "resolutionsRecorded": resolutions,
        "context": {
            "folds": folds,
            "charsSaved": saved,
            "charsSavedByTool": saved_by_tool,
            "injected": injected,
            "skippedAlreadyHeld": skipped,
            "droppedForTurnBudget": dropped,
            "duplicateFiringsDropped": duplicates,
        },
        "sessions": sessions.len(),
        "chain": {
            "status": if checked == 0 { "empty" } else if breaks == 0 { "ok" } else { "broken" },
            "linesChecked": checked,
            "breaks": breaks,
            "integrity": "reference_digest_not_signature",
        },
        "recent": last,
    })
}

fn status_view(g: &Global, home: &Path) -> Value {
    json!({
        "gateHome": home.display().to_string(),
        "receiptFilesTracked": g.p.files.len(),
        "receiptLinesRead": g.p.lines_read,
        "receiptChainBreaks": g.p.chain_breaks,
        "pending": g.p.pending.len(),
        "stopsRecorded": g.p.done.len(),
        "rules": g.p.rules.len(),
        "openStops": g.p.open.len(),
        "resolutions": g.p.resolutions.len(),
        "sessions": g.sessions.len(),
        "version": VERSION,
    })
}

// ---------------------------------------------------------------------------
// Entry points
// ---------------------------------------------------------------------------

fn shape(inp: &Input, text: &str, decision: &enforce::HostDecision) -> Value {
    let merged_text = if decision.rewrite_notes.is_empty() {
        text.to_string()
    } else if text.trim().is_empty() {
        decision.rewrite_notes.join(" ")
    } else {
        format!("{}\n{}", text, decision.rewrite_notes.join(" "))
    };
    let mut out = enforce::host_json(&inp.event, &inp.format, &merged_text, decision);
    if inp.event == "PreToolUse"
        && let Some(obj) = out.as_object_mut()
    {
        let verdict = match decision.permission_decision.as_deref() {
            Some("deny") => "deny",
            _ if decision.halt_loop => "deny",
            _ if inp.session.is_empty() => "could_not_check",
            _ => "allow",
        };
        obj.insert(
            "vestigeVerdict".into(),
            json!({
                "verdict": verdict,
                "call": inp.call,
                "session": inp.session,
                "event": inp.event,
                "gitSha": env!("VESTIGE_GIT_SHA"),
            }),
        );
    }
    out
}

pub async fn execute(
    storage: &Arc<Storage>,
    cognitive: &Arc<Mutex<CognitiveEngine>>,
    output_config: &Arc<OutputConfig>,
    conn: &ConnectionState,
    args: Option<Value>,
) -> Result<Value, String> {
    let home = super::precedent::operator_home();
    execute_with(storage, cognitive, output_config, conn, args, &home).await
}

pub async fn execute_with(
    storage: &Arc<Storage>,
    cognitive: &Arc<Mutex<CognitiveEngine>>,
    output_config: &Arc<OutputConfig>,
    conn: &ConnectionState,
    args: Option<Value>,
    home: &Path,
) -> Result<Value, String> {
    let inp = Input::parse(args.as_ref());
    if inp.action == "ledger" {
        return Ok(ledger_view(storage, &inp));
    }
    let global = try_global_for(storage)?;
    if inp.action == "status" {
        let g = global.lock().map_err(|e| e.to_string())?;
        return Ok(status_view(&g, home));
    }
    let started = Instant::now();
    if !inp.session.is_empty()
        && let Ok(mut c) = conn.lock()
    {
        c.session = Some(inp.session.clone());
    }
    let (dup_ledger, scan_inputs) = {
        let mut g = global.lock().map_err(|e| e.to_string())?;
        if inp.session.is_empty() {
            (None, Some((g.p.started, g.p.files.clone())))
        } else {
            let now = Utc::now().timestamp();
            let s = g.session(&inp.session);
            let key = if matches!(inp.event.as_str(), "Stop" | "SubagentStop") {
                format!(
                    "{}|{}|{}|{}|{}|{}",
                    inp.event,
                    inp.call,
                    inp.agent,
                    inp.source,
                    inp.stop_hook_active,
                    s.ledger.stop_blocks
                )
            } else if inp.event == "UserPromptSubmit" {
                let prompt_hash = sha256_prefix(&inp.prompt, 12);
                let eff_turn = s.effective_turn_for_prompt(now, &prompt_hash);
                format!(
                    "{}|{}|{}|{}|{}|t{}",
                    inp.event, inp.call, inp.agent, inp.source, prompt_hash, eff_turn
                )
            } else {
                format!(
                    "{}|{}|{}|{}|t{}",
                    inp.event, inp.call, inp.agent, inp.source, s.turn
                )
            };
            let once_per_turn = matches!(
                inp.event.as_str(),
                "UserPromptSubmit"
                    | "SessionStart"
                    | "SubagentStart"
                    | "PreCompact"
                    | "PostCompact"
            );
            if !matches!(inp.event.as_str(), "PreToolUse" | "Stop" | "SubagentStop")
                && (!inp.call.is_empty() || once_per_turn)
                && s.seen_before(key, !inp.call.is_empty(), now)
            {
                let dup = prepare_ledger_write(
                    &mut g,
                    &inp,
                    0,
                    &[],
                    &[],
                    started.elapsed().as_millis(),
                    json!({"duplicate": true}),
                );
                (Some(dup), None)
            } else {
                match inp.event.as_str() {
                    "UserPromptSubmit" => {
                        let prompt_hash = sha256_prefix(&inp.prompt, 12);
                        s.start_turn_for_prompt(now, &prompt_hash);
                    }
                    "SessionStart" if matches!(inp.source.as_str(), "clear" | "compact") => {
                        s.forget_all();
                    }
                    "PostCompact" => {
                        s.forget_all();
                    }
                    "SubagentStart" | "SubagentStop" if !inp.agent.is_empty() => {
                        s.contexts.remove(&inp.agent);
                    }
                    "PreToolUse" if !inp.call.is_empty() => {
                        let manifest = s.context(&inp.agent).ids();
                        s.snapshots.retain(|snap| snap.call != inp.call);
                        s.snapshots.push_back(Snapshot {
                            call: inp.call.clone(),
                            agent: inp.agent.clone(),
                            command: (!inp.command.is_empty()).then(|| command_hash(&inp.command)),
                            manifest,
                        });
                        while s.snapshots.len() > SNAPSHOT_KEEP {
                            s.snapshots.pop_front();
                        }
                    }
                    _ => {}
                }
                (None, Some((g.p.started, g.p.files.clone())))
            }
        }
    };
    if let Some(dup) = dup_ledger {
        if let Err(err) = flush_ledger_write(&dup) {
            tracing::error!(error = %err, "reflex duplicate ledger write failed");
        }
        return Ok(json!({}));
    }
    let scanned_receipts = scan_inputs.and_then(|(already_started, files)| {
        read_receipt_deltas_from_disk(home, already_started, &files)
    });
    let jobs = {
        let mut g = global.lock().map_err(|e| e.to_string())?;
        if let Some(batch) = scanned_receipts {
            apply_scanned_receipts(&mut g, batch);
        }
        take_jobs(&mut g, &inp.session)
    };
    let (urgent, background): (Vec<Job>, Vec<Job>) = jobs
        .into_iter()
        .partition(|j| !inp.session.is_empty() && job_row(j).session == inp.session);
    let ctx = Ctx {
        storage,
        cognitive,
        output_config,
    };
    let mut outcomes = Vec::new();
    for job in urgent {
        if started.elapsed().as_millis() > WRITE_BUDGET_MS {
            outcomes.push(Outcome::Wait {
                digest: job_row(&job).digest.clone(),
            });
            continue;
        }
        match run_job(&ctx, job).await {
            Ok(o) => outcomes.push(o),
            Err((digest, e)) => {
                tracing::warn!(error = %e, "reflex could not record a gate receipt; it waits for the next firing");
                outcomes.push(Outcome::Wait { digest });
            }
        }
    }
    spawn_background(&global, storage, cognitive, output_config, background);
    let paired = pairing::on_event(&global, &ctx, &inp).await;
    let witnessed = witness::on_event(&global, &ctx, &inp).await;
    let (compacted, restored) = compaction::on_event(&global, &ctx, &inp).await;
    let ghost = if inp.event == "SessionStart" && inp.source == "compact" {
        None
    } else {
        crate::strata_memory::ghostlink::reflex_line(storage.as_ref(), &inp.event)
    };
    let probes = enforce::precompute_external_probes(&inp);
    let (text, decision, overdue, pending_ledger, persist_snap, hb) = {
        let mut g = global.lock().map_err(|e| e.to_string())?;
        let mut wrote: Vec<Value> = outcomes
            .into_iter()
            .filter_map(|o| apply(&mut g, o))
            .collect();
        wrote.extend(paired.wrote);
        wrote.extend(witnessed.wrote);
        wrote.extend(compacted);
        let lead_extra = if inp.session.is_empty() {
            Vec::new()
        } else {
            enforce::observe(&mut g, &inp, storage, &probes)
        };
        let lead: Vec<String> = ghost
            .into_iter()
            .chain(restored)
            .chain(paired.tell)
            .chain(witnessed.tell)
            .chain(lead_extra)
            .collect();
        let (text, told) = compose(&mut g, &inp, &lead);
        let decision = if inp.session.is_empty()
            && !matches!(inp.event.as_str(), "PreToolUse" | "Stop" | "SubagentStop")
        {
            enforce::HostDecision::default()
        } else {
            enforce::decide(&mut g, &inp, storage, &text, &probes)
        };
        let overdue = decision.overdue_item.clone();
        let extra = if inp.session.is_empty() {
            json!({})
        } else {
            let s = g.session(&inp.session);
            if inp.event == "Stop" && decision.block_reason.is_none() && !decision.halt_loop {
                s.turn_ended = true;
            }
            let turn = s.turn;
            let held_ctx = s.context(&inp.agent);
            let mut extra =
                json!({"turn": turn, "manifest": held_ctx.digest(), "held": held_ctx.held.len()});
            if inp.event == "UserPromptSubmit"
                && inp.prompt.trim().is_empty()
                && let Some(obj) = extra.as_object_mut()
            {
                obj.insert("memoryHookSkip".into(), json!("empty_prompt"));
            }
            if let (Some(obj), Value::Object(more)) =
                (extra.as_object_mut(), decision.ledger.clone())
            {
                for (k, v) in more {
                    obj.insert(k, v);
                }
            }
            extra
        };
        let pending_ledger = prepare_ledger_write(
            &mut g,
            &inp,
            text.len(),
            &told,
            &wrote,
            started.elapsed().as_millis(),
            extra,
        );
        let force = wrote
            .iter()
            .any(|w| w.get("new").and_then(Value::as_bool) == Some(true))
            || matches!(
                inp.event.as_str(),
                "Stop"
                    | "SubagentStop"
                    | "PreCompact"
                    | "PostCompact"
                    | "SessionStart"
                    | "SessionEnd"
                    | "PostToolUse"
                    | "PostToolUseFailure"
                    | "UserPromptSubmit"
                    | "PostToolBatch"
            );
        g.dirty = g.dirty || !wrote.is_empty() || overdue.is_some();
        let persist_snap = g.take_persist_snapshot(force || overdue.is_some());
        let hb = g.take_heartbeat();
        (text, decision, overdue, pending_ledger, persist_snap, hb)
    };
    if let Err(err) = flush_ledger_write(&pending_ledger) {
        tracing::error!(error = %err, "reflex ledger write failed");
    }
    if let Some(snap) = persist_snap
        && let Err(err) = write_persist_snapshot(&snap)
    {
        tracing::error!(error = %err, "reflex persist snapshot write failed; restoring dirty flag");
        if let Ok(mut g) = global.lock() {
            g.dirty = true;
        }
    }
    if let Some((dir, now)) = hb {
        write_heartbeat_disk(&dir, now);
    }
    if let Some(item) = overdue {
        match ingest(&ctx, item).await {
            Ok(id) => {
                let (ov_ledger, ov_snap) = {
                    if let Ok(mut g) = global.lock() {
                        let l = prepare_ledger_write(
                            &mut g,
                            &inp,
                            0,
                            &[],
                            &[json!({"kind": "overdue", "memory": id, "new": true})],
                            started.elapsed().as_millis(),
                            json!({"overdue": true}),
                        );
                        g.dirty = true;
                        let s = g.take_persist_snapshot(true);
                        (Some(l), s)
                    } else {
                        (None, None)
                    }
                };
                if let Some(l) = ov_ledger
                    && let Err(err) = flush_ledger_write(&l)
                {
                    tracing::error!(error = %err, "reflex overdue ledger write failed");
                }
                if let Some(s) = ov_snap
                    && let Err(err) = write_persist_snapshot(&s)
                {
                    tracing::error!(error = %err, "reflex overdue snapshot write failed");
                    if let Ok(mut g) = global.lock() {
                        g.dirty = true;
                    }
                }
            }
            Err(e) => {
                tracing::warn!(error = %e, "reflex could not record an OVERDUE intention");
            }
        }
    }
    Ok(shape(&inp, &text, &decision))
}
