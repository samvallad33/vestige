use super::*;

pub(in crate::tools::reflex) async fn on_event(
    global: &Arc<std::sync::Mutex<Global>>,
    ctx: &Ctx<'_>,
    inp: &Input,
) -> Paired {
    let mut out = Paired::default();
    if inp.session.is_empty() {
        return out;
    }
    match inp.event.as_str() {
        "PostToolUseFailure" => {
            if super::super::enforce::is_vestige_tool_name(&inp.tool) {
                return out;
            }
            let mut parts = Vec::new();
            if !inp.error.trim().is_empty() {
                parts.push(inp.error.as_str());
            }
            if !inp.stderr.trim().is_empty() {
                parts.push(inp.stderr.as_str());
            }
            if !inp.stdout.trim().is_empty() {
                parts.push(inp.stdout.as_str());
            }
            let combined_err = parts.join("\n");
            let Some(f) = classify(&inp.tool, &inp.command, &combined_err, inp.interrupt) else {
                return out;
            };
            let (known, last_write) = {
                let Ok(mut g) = global.lock() else {
                    return out;
                };
                (
                    lookup(&g.p.fixes, &f.sig).cloned(),
                    g.session(&inp.session).last_write.clone(),
                )
            };
            let earlier = match known {
                Some(fx) => Some((
                    fx.failure,
                    fx.fix,
                    format!("Command that worked: `{}`", fx.command),
                )),
                None => stored_fix(ctx, &f.sig).await,
            };
            let reopen_of = earlier.as_ref().map(|(_, fix, _)| fix.clone());
            if let Some((failure, fix, how)) = earlier {
                out.tell.push(format!(
                    "Reflex: this exact failure happened before (signature fail-{}). Failure {failure} was fixed, \
                     recorded as {fix} through a closed_by edge. {} Try that first.",
                    f.sig,
                    how.trim_end_matches('.')
                ));
            }
            match ingest(
                ctx,
                failure_item(inp, &f, last_write.as_deref(), reopen_of.as_deref()),
            )
            .await
            {
                Ok(node) => {
                    out.wrote.push(
                        json!({"kind": "failure", "memory": node, "signature": f.sig, "new": true}),
                    );
                    if let Ok(mut g) = global.lock() {
                        let s = g.session(&inp.session);
                        let mut extra_nodes = Vec::new();
                        let mut prior_edited = Vec::new();
                        s.open_failures.retain(|o| {
                            if o.sig != f.sig {
                                return true;
                            }
                            if !o.node.is_empty() && !extra_nodes.contains(&o.node) {
                                extra_nodes.push(o.node.clone());
                            }
                            for ex in &o.extra_nodes {
                                if !extra_nodes.contains(ex) {
                                    extra_nodes.push(ex.clone());
                                }
                            }
                            for ed in &o.edited {
                                if !prior_edited.contains(ed) && prior_edited.len() < EDITED_KEEP {
                                    prior_edited.push(ed.clone());
                                }
                            }
                            false
                        });
                        cap_vec_tail(&mut extra_nodes, EXTRA_KEEP);
                        let fail_target = if super::super::enforce::is_edit_tool(&inp.tool) {
                            super::super::enforce::normalize_repo_path(&inp.file, &inp.cwd)
                        } else {
                            inp.command.split_whitespace().collect::<Vec<_>>().join(" ")
                        };
                        s.open_failures.push(OpenFailure {
                            sig: f.sig.clone(),
                            node: node.clone(),
                            extra_nodes,
                            tool: f.tool.clone(),
                            words: f.words.clone(),
                            target: fail_target,
                            agent: inp.agent.clone(),
                            edited: prior_edited,
                        });
                        cap_vec_tail(&mut s.open_failures, OPEN_KEEP);
                    }
                    spawn_lessons(global, ctx, inp.session.clone(), node);
                }
                Err(e) => tracing::warn!(error = %e, "reflex could not record a tool failure"),
            }
        }
        "PostToolUse" => {
            let edits = super::super::enforce::is_edit_tool(&inp.tool);
            let matched_opens: Vec<OpenFailure> = {
                let Ok(mut g) = global.lock() else {
                    return out;
                };
                let s = g.session(&inp.session);
                if edits && !inp.file.is_empty() {
                    let norm_file = super::super::enforce::normalize_repo_path(&inp.file, &inp.cwd);
                    for o in s.open_failures.iter_mut().filter(|o| o.agent == inp.agent) {
                        if !o.edited.contains(&norm_file) && o.edited.len() < EDITED_KEEP {
                            o.edited.push(norm_file.clone());
                        }
                    }
                }
                let words = words_of(&inp.tool, &inp.command);
                if words.is_empty() {
                    Vec::new()
                } else {
                    let pass_target = if edits {
                        super::super::enforce::normalize_repo_path(&inp.file, &inp.cwd)
                    } else {
                        inp.command.split_whitespace().collect::<Vec<_>>().join(" ")
                    };
                    let (closed, kept): (Vec<_>, Vec<_>) =
                        s.open_failures.drain(..).partition(|o| {
                            if o.tool != inp.tool || o.agent != inp.agent || o.words != words {
                                return false;
                            }
                            if o.target.is_empty() || pass_target.is_empty() {
                                return true;
                            }
                            if edits {
                                o.target == pass_target
                            } else {
                                o.target == pass_target
                                    || super::super::enforce::command_clears_unpaired(
                                        &o.target,
                                        &pass_target,
                                    )
                            }
                        });
                    s.open_failures = kept;
                    closed
                }
            };
            for open in matched_opens {
                match ingest(ctx, fix_item(inp, &open)).await {
                    Ok(fix) => {
                        out.wrote.push(json!({"kind": "fix", "memory": fix, "closes": open.node, "signature": open.sig, "new": true}));
                        if let Ok(mut g) = global.lock() {
                            upsert(
                                &mut g.p.fixes,
                                &open.sig,
                                Fix {
                                    failure: open.node.clone(),
                                    fix,
                                    command: redact(&inp.command),
                                    files: open.edited,
                                    ts: now_rfc3339_secs(),
                                },
                                MAX_FIXES,
                            );
                            g.dirty = true;
                        }
                    }
                    Err(e) => tracing::warn!(error = %e, "reflex could not record a fix"),
                }
            }
        }
        _ => {}
    }
    out
}
