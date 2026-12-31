//! Compaction survival: checkpoints exact held memory ids on `PreCompact`,
//! audits kept/dropped ids and Bartlett Anomaly Pins on `PostCompact`, and
//! restores dropped memories by current handle after `SessionStart(source="compact")`.

use super::*;

const BACK_MAX: usize = 12;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(super) struct Checkpoint {
    pub ids: Vec<String>,
    pub turn: u32,
    pub node: Option<String>,
    pub dropped: Option<Vec<String>>,
    pub audit: Option<String>,
    #[serde(default)]
    pub ready: bool,
    #[serde(default)]
    pub done: Vec<DoneEntry>,
    #[serde(default)]
    pub anomaly_pins: Vec<String>,
    #[serde(default)]
    pub dropped_anomalies: Option<Vec<String>>,
}

impl Checkpoint {
    fn receipt(&self) -> &str {
        self.audit
            .as_deref()
            .or(self.node.as_deref())
            .unwrap_or("unreceipted")
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub(super) struct DoneEntry {
    pub tool: String,
    pub file: String,
    pub command: String,
    pub call: String,
}

pub(super) fn ids_in(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for token in text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '-')) {
        if is_memory_id(token) && !out.iter().any(|o| o == token) {
            out.push(token.to_string());
        }
    }
    out
}

pub(super) fn extract_bartlett_anomaly_pins(
    done: &[DoneEntry],
    extra_texts: &[&str],
) -> Vec<String> {
    let mut pins: Vec<String> = Vec::new();
    let mut scan_text = |text: &str| {
        for raw in text.split_whitespace() {
            let clean = raw
                .trim_matches(|c: char| {
                    matches!(
                        c,
                        '`' | '"' | '\'' | '(' | ')' | '[' | ']' | '{' | '}' | ',' | ';'
                    )
                })
                .trim_end_matches('.');
            if clean.is_empty() || pins.len() >= 16 || pins.iter().any(|p| p == clean) {
                continue;
            }
            let is_handle = is_memory_id(clean)
                || clean.starts_with("eff-")
                || clean.starts_with("fail-")
                || clean.starts_with("pass-");
            let is_rule_or_err = clean.starts_with("OP-")
                || clean.strip_prefix("E0").is_some_and(|rest| {
                    rest.len() == 3 && rest.bytes().all(|b| b.is_ascii_digit())
                });
            let is_file_line = clean.rsplit_once(':').is_some_and(|(lhs, rhs)| {
                !lhs.is_empty()
                    && (lhs.contains('/') || lhs.contains('.'))
                    && !lhs.starts_with("http")
                    && !rhs.is_empty()
                    && rhs.bytes().all(|b| b.is_ascii_digit() || b == b'-')
                    && rhs.bytes().any(|b| b.is_ascii_digit())
            });
            let is_hex_sha = (7..=40).contains(&clean.len())
                && clean.bytes().all(|b| b.is_ascii_hexdigit())
                && clean.bytes().any(|b| b.is_ascii_digit())
                && clean.bytes().any(|b| b.is_ascii_alphabetic());
            if is_handle || is_rule_or_err || is_file_line || is_hex_sha {
                pins.push(clean.to_string());
            }
        }
    };
    for d in done {
        scan_text(&d.file);
        scan_text(&d.command);
    }
    for extra in extra_texts {
        scan_text(extra);
    }
    pins
}

fn checkpoint_item(inp: &Input, ids: &[String]) -> Value {
    let short_sess = trim_chars(&inp.session, 8);
    json!({
        "node_type": "event",
        "scope": format!("session:{}", inp.session),
        "tags": ["reflex-compaction", "compaction-checkpoint"],
        "source": format!("reflex {VERSION}, PreCompact"),
        "content": format!(
            "COMPACTION CHECKPOINT, recorded by Reflex. When: {} UTC. Session {}, trigger {}. The agent held {} \
             memories when compaction started, by exact id: {}. Manifest {}.",
            now_rfc3339_secs(),
            or_unknown(&short_sess),
            or_unknown(&inp.trigger),
            ids.len(),
            ids.join(", "),
            manifest_digest(ids),
        ),
    })
}

fn audit_item(inp: &Input, checkpoint: &str, kept: &[String], dropped: &[String]) -> Value {
    let mut tags = vec![
        "reflex-compaction".to_string(),
        "compaction-audit".to_string(),
    ];
    tags.extend(dropped.iter().map(|id| format!("dropped:{id}")));
    let short_sess = trim_chars(&inp.session, 8);
    let fmt_list = |items: &[String]| {
        if items.is_empty() {
            "none".to_string()
        } else {
            items.join(", ")
        }
    };
    json!({
        "node_type": "event",
        "scope": format!("session:{}", inp.session),
        "tags": tags,
        "source": format!("reflex {VERSION}, PostCompact"),
        "links": [{"kind": "derived_from", "to": checkpoint}],
        "content": format!(
            "COMPACTION AUDIT, recorded by Reflex. When: {} UTC. Session {}. Of the memories in checkpoint {checkpoint}, \
             the summary kept {} by exact id: {}. It dropped {}: {}. The dropped ones come back by handle when the \
             session starts again.",
            now_rfc3339_secs(),
            or_unknown(&short_sess),
            kept.len(),
            fmt_list(kept),
            dropped.len(),
            fmt_list(dropped),
        ),
    })
}

fn current(id: &str, retired: &[stale::Retirement]) -> Option<String> {
    let mut id = id.to_string();
    for _ in 0..8 {
        match retired.iter().rev().find(|r| r.old == id) {
            Some(r) => id = r.new.clone()?,
            None => return Some(id),
        }
    }
    Some(id)
}

async fn describe(ctx: &Ctx<'_>, id: &str) -> Option<(String, String)> {
    let out = super::super::exhume::execute(
        ctx.storage,
        ctx.cognitive,
        ctx.output_config,
        Some(json!({"handle": id, "detail_level": "summary", "limit": 1})),
    )
    .await
    .ok()?;
    let node = out.get("nodes").and_then(Value::as_array)?.first()?;
    let kind = v_str(node, &["type", "nodeType"])
        .unwrap_or("memory")
        .to_string();
    let opening = trim_chars(v_str(node, &["content"]).unwrap_or(""), 140);
    Some((kind, opening))
}

fn rank(kind: &str) -> u8 {
    match kind {
        "decision" => 0,
        "correction" => 1,
        "fact" => 2,
        _ => 3,
    }
}

async fn restore_lines(
    ctx: &Ctx<'_>,
    cp: &Checkpoint,
    retired: &[stale::Retirement],
) -> (Vec<String>, usize, Vec<String>) {
    let wanted = cp.dropped.as_ref().unwrap_or(&cp.ids);
    let mut back: Vec<(u8, String, String)> = Vec::new();
    let mut seen: Vec<String> = Vec::new();
    for id in wanted.iter().rev().take(64) {
        let Some(cur) = current(id, retired) else {
            continue;
        };
        if seen.contains(&cur) {
            continue;
        }
        seen.push(cur.clone());
        if let Some((kind, opening)) = describe(ctx, &cur).await {
            let note = if cur == *id {
                String::new()
            } else {
                format!(" (current version of {id})")
            };
            let line = format!("- {cur} [{kind}]{note}: {opening}");
            back.push((rank(&kind), cur, line));
        }
    }
    back.sort_by_key(|(r, _, _)| *r);
    let remaining: Vec<String> = back
        .iter()
        .skip(BACK_MAX)
        .map(|(_, id, _)| id.clone())
        .collect();
    back.truncate(BACK_MAX);
    let told = back.len();
    let mut lines = Vec::new();
    if !back.is_empty() {
        lines.push(format!(
            "Reflex: compaction {} {} memor{} you held. Here they are by handle; exhume(handle=...) reads one whole{}:",
            if cp.dropped.is_some() { "dropped" } else { "may have dropped" },
            back.len(),
            if back.len() == 1 { "y" } else { "ies" },
            cp.audit
                .as_deref()
                .map_or_default(|a| format!(", audit {a}")),
        ));
        lines.extend(back.into_iter().map(|(_, _, l)| l));
    }
    (lines, told, remaining)
}

fn is_readonly_inspection_tool(tool: &str) -> bool {
    let leaf = tool.rsplit("__").next().unwrap_or(tool);
    matches!(
        leaf.to_ascii_lowercase().as_str(),
        "read"
            | "read_file"
            | "view_file"
            | "grep"
            | "grep_search"
            | "glob"
            | "find_by_name"
            | "list_dir"
            | "ls"
            | "search"
    )
}

fn note_done(global: &Arc<std::sync::Mutex<Global>>, inp: &Input) {
    let is_effectful = super::enforce::is_edit_tool(&inp.tool)
        || (super::pairing::is_shell(&inp.tool) && !inp.command.trim().is_empty());
    if inp.event != "PostToolUse"
        || inp.interrupt
        || !inp.error.is_empty()
        || !is_effectful
        || is_readonly_inspection_tool(&inp.tool)
        || (inp.file.is_empty() && inp.command.is_empty())
    {
        return;
    }
    let entry = DoneEntry {
        tool: inp.tool.clone(),
        file: inp.file.clone(),
        command: inp.command.clone(),
        call: inp.call.clone(),
    };
    let Ok(mut g) = global.lock() else {
        return;
    };
    let pushed = {
        let checkpoint = g
            .session(&inp.session)
            .checkpoint
            .get_or_insert_with(Checkpoint::default);
        let duplicate =
            !entry.call.is_empty() && checkpoint.done.iter().any(|done| done.call == entry.call);
        if duplicate || checkpoint.done.len() >= 32 {
            false
        } else {
            checkpoint.done.push(entry);
            checkpoint.anomaly_pins = extract_bartlett_anomaly_pins(&checkpoint.done, &[]);
            true
        }
    };
    if pushed {
        g.dirty = true;
    }
}

fn redo_line(global: &Arc<std::sync::Mutex<Global>>, inp: &Input) -> Option<String> {
    if inp.event != "PreToolUse"
        || inp.file.is_empty()
        || !super::enforce::is_edit_tool(&inp.tool)
        || is_readonly_inspection_tool(&inp.tool)
    {
        return None;
    }
    let g = global.lock().ok()?;
    let cp = g.sessions.get(&inp.session)?.checkpoint.as_ref()?;
    let hit = cp.done.iter().find(|done| done.file == inp.file)?;
    Some(format!(
        "Redo flagged: `{}` is already finished ({}, call {}). Receipt `{}`.",
        hit.file,
        hit.tool,
        hit.call,
        cp.receipt()
    ))
}

fn ledger_lines(cp: &Checkpoint) -> Vec<String> {
    let mut lines = Vec::new();
    let pins_to_restore = cp.dropped_anomalies.as_ref().unwrap_or(&cp.anomaly_pins);
    if !pins_to_restore.is_empty() {
        lines.push(format!(
            "Bartlett Anomaly Pins (preserved across compaction): {}",
            pins_to_restore.join(", ")
        ));
    }
    if cp.done.is_empty() {
        return lines;
    }
    lines.push(format!(
        "Done ledger: {} finished effect{} in this session. Do not redo them. Receipt `{}`.",
        cp.done.len(),
        if cp.done.len() == 1 { "" } else { "s" },
        cp.receipt()
    ));
    for done in &cp.done {
        if done.file.is_empty() {
            lines.push(format!(
                "- run `{}` tool {} call {}",
                done.command, done.tool, done.call
            ));
        } else {
            lines.push(format!(
                "- edit `{}` tool {} call {}",
                done.file, done.tool, done.call
            ));
        }
    }
    lines
}

pub(super) async fn on_event(
    global: &Arc<std::sync::Mutex<Global>>,
    ctx: &Ctx<'_>,
    inp: &Input,
) -> (Vec<Value>, Vec<String>) {
    let (mut wrote, mut tell) = (Vec::new(), Vec::new());
    if inp.session.is_empty() {
        return (wrote, tell);
    }
    if let Some(line) = redo_line(global, inp) {
        tell.push(line);
    }
    note_done(global, inp);
    match inp.event.as_str() {
        "PreCompact" => {
            let (ids, turn, prior_done, anomaly_pins) = {
                let Ok(mut g) = global.lock() else {
                    return (wrote, tell);
                };
                let s = g.session(&inp.session);
                let s_turn = s.turn;
                let mut ids = Vec::new();
                for c in s.contexts.values() {
                    for cid in c.ids() {
                        if !ids.contains(&cid) {
                            ids.push(cid);
                        }
                    }
                }
                let prior_done = s.checkpoint.clone().map_or_default(|cp| cp.done);
                let mut extra_signals: Vec<String> =
                    s.open_failures.iter().map(|f| f.sig.clone()).collect();
                if !s.ledger.spiral_sig.is_empty() {
                    extra_signals.push(s.ledger.spiral_sig.clone());
                }
                if !inp.summary.is_empty() {
                    extra_signals.push(inp.summary.clone());
                }
                let refs: Vec<&str> = extra_signals.iter().map(String::as_str).collect();
                let mut pins = extract_bartlett_anomaly_pins(&prior_done, &refs);
                if let Some(existing_cp) = s.checkpoint.as_ref() {
                    for p in &existing_cp.anomaly_pins {
                        if pins.len() < 16 && !pins.contains(p) {
                            pins.push(p.clone());
                        }
                    }
                }
                if ids.is_empty() && (!prior_done.is_empty() || !pins.is_empty()) {
                    s.checkpoint = Some(Checkpoint {
                        turn: s_turn,
                        done: prior_done.clone(),
                        anomaly_pins: pins.clone(),
                        ..Checkpoint::default()
                    });
                    g.dirty = true;
                }
                (ids, s_turn, prior_done, pins)
            };
            if ids.is_empty() {
                return (wrote, tell);
            }
            let node = ingest(ctx, checkpoint_item(inp, &ids)).await.ok();
            if let Some(n) = &node {
                wrote.push(json!({"kind": "compaction-checkpoint", "memory": n, "held": ids.len(), "new": true}));
            }
            if let Ok(mut g) = global.lock() {
                g.session(&inp.session).checkpoint = Some(Checkpoint {
                    ids,
                    turn,
                    node,
                    done: prior_done,
                    anomaly_pins,
                    ..Checkpoint::default()
                });
                g.dirty = true;
            }
        }
        "PostCompact" => {
            let cp = global
                .lock()
                .ok()
                .and_then(|mut g| g.session(&inp.session).checkpoint.clone());
            let Some(cp) = cp else {
                return (wrote, tell);
            };
            let (kept, dropped, dropped_anomalies) = if inp.summary.is_empty() {
                (Vec::new(), cp.ids.clone(), cp.anomaly_pins.clone())
            } else {
                let found = ids_in(&inp.summary);
                let (k, d): (Vec<String>, Vec<String>) =
                    cp.ids.iter().cloned().partition(|id| found.contains(id));
                let da: Vec<String> = cp
                    .anomaly_pins
                    .iter()
                    .filter(|pin| !inp.summary.contains(pin.as_str()))
                    .cloned()
                    .collect();
                (k, d, da)
            };
            let audit = match &cp.node {
                Some(n) => ingest(ctx, audit_item(inp, n, &kept, &dropped)).await.ok(),
                None => None,
            };
            if let Some(a) = &audit {
                wrote.push(json!({"kind": "compaction-audit", "memory": a, "kept": kept.len(), "dropped": dropped.len(), "new": true}));
            }
            if let Ok(mut g) = global.lock() {
                if let Some(c) = g.session(&inp.session).checkpoint.as_mut() {
                    c.dropped = Some(dropped);
                    c.dropped_anomalies = Some(dropped_anomalies);
                    c.audit = audit;
                }
                g.dirty = true;
            }
        }
        "SessionStart" if inp.source == "compact" => {
            if let Ok(mut g) = global.lock()
                && let Some(c) = g.session(&inp.session).checkpoint.as_mut()
            {
                c.ready = true;
                g.dirty = true;
            }
        }
        event if event_budget(event) > 0 => {
            let (cp, retired) = {
                let Ok(mut g) = global.lock() else {
                    return (wrote, tell);
                };
                let retired = g.p.retired.clone();
                let s = g.session(&inp.session);
                if !s.checkpoint.as_ref().is_some_and(|c| c.ready) {
                    return (wrote, tell);
                }
                (s.checkpoint.take(), retired)
            };
            let Some(cp) = cp else {
                return (wrote, tell);
            };
            let (lines, told, remaining) = restore_lines(ctx, &cp, &retired).await;
            tell.extend(lines);
            tell.extend(ledger_lines(&cp));
            if (!cp.done.is_empty() || !remaining.is_empty())
                && let Ok(mut g) = global.lock()
            {
                g.session(&inp.session).checkpoint = Some(Checkpoint {
                    ids: remaining.clone(),
                    dropped: (!remaining.is_empty()).then_some(remaining.clone()),
                    ready: !remaining.is_empty(),
                    done: cp.done,
                    node: cp.node,
                    audit: cp.audit.clone(),
                    anomaly_pins: cp.anomaly_pins,
                    dropped_anomalies: cp.dropped_anomalies,
                    ..Checkpoint::default()
                });
                g.dirty = true;
            }
            wrote.push(json!({"kind": "compaction-restore", "told": told, "audit": cp.audit, "new": false}));
        }
        _ => {}
    }
    (wrote, tell)
}
