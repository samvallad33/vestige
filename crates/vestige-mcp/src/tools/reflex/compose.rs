use super::*;

pub(super) fn apply(g: &mut Global, outcome: Outcome) -> Option<Value> {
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

pub(in crate::tools) fn command_hash(command: &str) -> String {
    let normalized = command.split_whitespace().collect::<Vec<_>>().join(" ");
    sha256_prefix(&normalized, 16)
}

pub(in crate::tools) fn hhmm(ts: &str) -> String {
    ts.get(11..16)
        .map_or_else(|| ts.to_string(), |t| format!("{t}Z"))
}

pub(super) fn stop_line(n: &StopNote) -> String {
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

pub(super) fn compose(g: &mut Global, inp: &Input, lead: &[String]) -> (String, Vec<String>) {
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
            for n in &s.stops {
                let tag = (!s.told.contains(&n.d16)).then(|| n.d16.clone());
                lines.push((format!("Before compaction: {}", stop_line(n)), tag));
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
                            "- {} {}: {} -> exhume(handle=\"op-receipt-{}\")",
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
            for note in &s.notes {
                lines.push((note.clone(), Some(format!("{NOTE_MARK}{note}"))));
            }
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
    if matches!(
        inp.event.as_str(),
        "PreCompact" | "SessionStart" | "SubagentStart"
    ) {
        for note in &s.notes {
            lines.push((note.clone(), Some(format!("{NOTE_MARK}{note}"))));
        }
    }
    let passport_reserve = passport_tail.as_ref().map_or(0, |(p, _)| p.len() + 1);
    let body_cap = cap.saturating_sub(passport_reserve);
    let mut text = String::new();
    let mut told = Vec::new();
    let mut skipped_count: usize = 0;
    let mut requeue: Vec<String> = Vec::new();
    for (line, d16) in lines {
        let sep = usize::from(!text.is_empty());
        let add = line.len() + sep;
        if text.len() + add > body_cap {
            let remaining = body_cap.saturating_sub(text.len() + sep);
            let is_critical = d16.is_some()
                || line.starts_with("Vestige Reflex:")
                || line.starts_with("Paired fix:")
                || line.starts_with("Reflex:");
            if remaining >= 48 && is_critical {
                if !text.is_empty() {
                    text.push('\n');
                }
                let mut end = remaining.saturating_sub(3).min(line.len());
                while end > 0 && !line.is_char_boundary(end) {
                    end -= 1;
                }
                text.push_str(line.get(..end).unwrap_or(""));
                text.push_str("...");
                if let Some(d) = d16 {
                    told.push(d);
                }
            } else {
                skipped_count += 1;
                if is_critical && !s.notes.contains(&line) && !requeue.contains(&line) {
                    requeue.push(line);
                }
            }
            continue;
        }
        if !text.is_empty() {
            text.push('\n');
        }
        text.push_str(&line);
        if let Some(d) = d16 {
            told.push(d);
        }
    }
    for line in requeue {
        if s.notes.len() < 32 {
            s.notes.push(line);
        }
    }
    if skipped_count > 0 {
        let marker = format!("(+{skipped_count} reflex lines deferred to next turn)");
        let sep = usize::from(!text.is_empty());
        if text.len() + sep + marker.len() <= body_cap {
            if !text.is_empty() {
                text.push('\n');
            }
            text.push_str(&marker);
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

#[cfg(test)]
mod tests {
    use super::*;

    fn test_global() -> Global {
        Global {
            dir: PathBuf::from("."),
            p: Persisted::default(),
            sessions: HashMap::new(),
            in_flight: Vec::new(),
            dirty: false,
            last_persist: 0,
            last_heartbeat: 0,
            bg_running: false,
        }
    }

    #[test]
    fn compose_truncates_or_requeues_critical_lines_under_budget() {
        let mut g = test_global();
        let inp = Input {
            event: "PostToolUse".into(),
            session: "s-budget".into(),
            ..Input::default()
        };
        let filler = format!("note {}", "x".repeat(560));
        let alert = format!("Paired fix: {}", "y".repeat(120));
        let (text, _) = compose(&mut g, &inp, &[filler, alert.clone()]);
        assert_ne!(text, "");
        assert!(
            g.session("s-budget").notes.contains(&alert) || text.contains("Paired fix:"),
            "critical Paired fix line must be truncated or re-queued, never silently dropped: text={text:?} notes={:?}",
            g.session("s-budget").notes
        );

        let mut g2 = test_global();
        g2.session("s-compact").stops.push(StopNote {
            d16: "deadbeef12345678".into(),
            rule: "OP-005".into(),
            node: "mem-0000000000000001".into(),
            preview: "blocked".into(),
            detail: "protected".into(),
            ts: "2026-12-30T00:00:00Z".into(),
            ..StopNote::default()
        });
        let compact_inp = Input {
            event: "SessionStart".into(),
            source: "compact".into(),
            session: "s-compact".into(),
            ..Input::default()
        };
        let (ctext, ctold) = compose(&mut g2, &compact_inp, &[]);
        assert!(ctext.contains("Before compaction:"));
        assert_eq!(ctold, vec!["deadbeef12345678".to_string()]);
    }
}
