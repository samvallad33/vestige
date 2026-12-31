use super::*;

pub(super) fn status_view(g: &Global, home: &Path) -> Value {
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

pub(super) fn shape(inp: &Input, text: &str, decision: &enforce::HostDecision) -> Value {
    let merged_text = if decision.rewrite_notes.is_empty() {
        text.to_string()
    } else if text.trim().is_empty() {
        decision.rewrite_notes.join(" ")
    } else {
        format!("{}\n{}", text, decision.rewrite_notes.join(" "))
    };
    let mut out = enforce::host_json(&inp.event, &inp.format, &merged_text, decision);
    if matches!(inp.event.as_str(), "PreToolUse" | "Stop" | "SubagentStop")
        && let Some(obj) = out.as_object_mut()
    {
        let verdict = if inp.event == "PreToolUse" {
            match decision.permission_decision.as_deref() {
                Some("deny") => "deny",
                _ if decision.halt_loop => "deny",
                _ if inp.session.is_empty() => "could_not_check",
                _ => "allow",
            }
        } else if obj.get("decision").and_then(Value::as_str) == Some("block") {
            "deny"
        } else {
            "allow"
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
    let home = super::super::precedent::operator_home();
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
                let agent_blocks = if inp.agent.is_empty() {
                    s.ledger.stop_blocks
                } else {
                    s.ledger
                        .agent_stop_blocks
                        .get(&inp.agent)
                        .copied()
                        .unwrap_or(0)
                };
                format!(
                    "{}|{}|{}|{}|{}|{}",
                    inp.event, inp.call, inp.agent, inp.source, inp.stop_hook_active, agent_blocks
                )
            } else if matches!(inp.event.as_str(), "UserPromptSubmit" | "PreInvocation") {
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
                    | "PreInvocation"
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
                    "UserPromptSubmit" | "PreInvocation" => {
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
    let is_hot_tool_hook = matches!(
        inp.event.as_str(),
        "PreToolUse" | "PostToolUse" | "PostToolUseFailure"
    );
    let (urgent, background): (Vec<Job>, Vec<Job>) = if is_hot_tool_hook {
        (Vec::new(), jobs)
    } else {
        jobs.into_iter()
            .partition(|j| !inp.session.is_empty() && job_row(j).session == inp.session)
    };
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
        let lead: Vec<String> = paired
            .tell
            .into_iter()
            .chain(ghost)
            .chain(restored)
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
        let proactive_injections = if inp.session.is_empty() {
            Vec::new()
        } else {
            std::mem::take(&mut g.session(&inp.session).ledger.last_proactive_injections)
        };
        let mut extra = if inp.session.is_empty() {
            decision.ledger.clone()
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
        if !proactive_injections.is_empty() {
            if !extra.is_object() {
                extra = json!({});
            }
            if let Some(obj) = extra.as_object_mut() {
                let items: Vec<Value> = proactive_injections
                    .iter()
                    .map(enforce::ProactiveInjection::to_json)
                    .collect();
                obj.insert("reflexInjections".into(), Value::Array(items));
            }
        }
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
                "Stop" | "SubagentStop" | "PreCompact" | "PostCompact" | "SessionEnd"
            );
        g.dirty = g.dirty || !wrote.is_empty() || overdue.is_some();
        let persist_snap = g.take_persist_snapshot(force || overdue.is_some());
        let hb = g.take_heartbeat();
        (text, decision, overdue, pending_ledger, persist_snap, hb)
    };
    if let Err(err) = flush_ledger_write(&pending_ledger) {
        tracing::error!(error = %err, "reflex ledger write failed");
    }
    if let Some(snap) = persist_snap {
        if is_hot_tool_hook && tokio::runtime::Handle::try_current().is_ok() {
            let global_bg = Arc::clone(&global);
            tokio::task::spawn_blocking(move || {
                if let Err(err) = write_persist_snapshot(&snap) {
                    tracing::error!(error = %err, "reflex async persist snapshot write failed; restoring dirty flag");
                    if let Ok(mut g) = global_bg.lock() {
                        g.dirty = true;
                    }
                }
            });
        } else if let Err(err) = write_persist_snapshot(&snap) {
            tracing::error!(error = %err, "reflex persist snapshot write failed; restoring dirty flag");
            if let Ok(mut g) = global.lock() {
                g.dirty = true;
            }
        }
    }
    if let Some((dir, now)) = hb {
        if is_hot_tool_hook && tokio::runtime::Handle::try_current().is_ok() {
            tokio::task::spawn_blocking(move || write_heartbeat_disk(&dir, now));
        } else {
            write_heartbeat_disk(&dir, now);
        }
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
