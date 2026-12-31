use super::*;

pub(super) fn read_receipt_deltas_from_disk(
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
                let tip = super::super::precedent::last_digest(path);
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
        permit_key: vestige_hook::permit::load_key(&home.join(vestige_hook::permit::KEY_FILE)),
    })
}

pub(super) fn apply_scanned_receipts(g: &mut Global, batch: ScannedReceiptBatch) {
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
            let parsed = match serde_json::from_str::<Value>(line.trim()) {
                Ok(v) => Some(v),
                Err(err) => {
                    tracing::warn!(error = %err, "malformed JSON line in receipt verification");
                    None
                }
            };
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
                    let own = super::super::precedent::gate_digest(rec).is_some_and(|x| x == *d);
                    !(linked && own)
                }
                _ => true,
            };
            if broke {
                g.p.chain_breaks += 1;
                continue;
            }
            g.p.tip = stored;
            if let Some(row) = parsed
                .as_ref()
                .and_then(|rec| GateRow::from_receipt(rec, batch.permit_key.as_ref()))
            {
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

pub(super) enum Job {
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

pub(super) enum Outcome {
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

pub(super) fn how_of(row: &GateRow) -> String {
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

pub(super) fn take_jobs(g: &mut Global, session: &str) -> Vec<Job> {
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
                        .then(|| {
                            g.p.open
                                .iter()
                                .rev()
                                .find(|s| s.action == row.action)
                                .cloned()
                        })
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

pub(super) struct Ctx<'a> {
    pub(super) storage: &'a Arc<Storage>,
    pub(super) cognitive: &'a Arc<Mutex<CognitiveEngine>>,
    pub(super) output_config: &'a OutputConfig,
}

pub(super) async fn tagged(ctx: &Ctx<'_>, tag: &str) -> Result<Option<String>, String> {
    let out = super::super::exhume::execute(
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

pub(super) async fn ingest(ctx: &Ctx<'_>, item: Value) -> Result<String, String> {
    let out = super::super::smart_ingest::execute(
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

pub(super) fn source_of(row: &GateRow) -> String {
    format!(
        "operator-gate receipt {}, vestige reflex {VERSION}",
        row.digest
    )
}

pub(in crate::tools) fn or_unknown(s: &str) -> &str {
    if s.is_empty() { "unknown" } else { s }
}

pub(super) fn prev_label(row: &GateRow) -> String {
    if row.prev.is_empty() {
        "start".to_string()
    } else {
        trim_chars(&row.prev, 16)
    }
}

pub(super) fn rule_item(row: &GateRow) -> Value {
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
