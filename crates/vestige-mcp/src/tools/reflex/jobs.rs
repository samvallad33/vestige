use super::*;

pub(super) fn stop_item(
    row: &GateRow,
    rule_node: &str,
    manifest: &[String],
    command: Option<&str>,
) -> Value {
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

pub(super) fn resolution_item(row: &GateRow, stop: &OpenStop, rule_node: Option<&str>) -> Value {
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

pub(super) async fn run_job(ctx: &Ctx<'_>, job: Job) -> Result<Outcome, (String, String)> {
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

pub(super) fn job_row(job: &Job) -> &GateRow {
    match job {
        Job::Stop { row, .. } | Job::Resolve { row, .. } => row,
    }
}

pub(super) struct BgRunGuard {
    pub(super) global: Arc<std::sync::Mutex<Global>>,
    pub(super) digests: Vec<String>,
    pub(super) disarmed: bool,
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

pub(super) fn spawn_background(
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
