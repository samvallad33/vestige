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
                let alert = format!(
                    "Reflex: this exact failure happened before (signature fail-{}). Failure {failure} was fixed, \
                     recorded as {fix} through a closed_by edge. {} Try that first.",
                    f.sig,
                    how.trim_end_matches('.')
                );
                if let Ok(mut g) = global.lock() {
                    let s = g.session(&inp.session);
                    if !s.notes.iter().any(|n| n == &alert) && s.notes.len() < 32 {
                        s.notes.push(alert.clone());
                        g.dirty = true;
                    }
                }
                out.tell.push(alert);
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
            if !edits && is_shell(&inp.tool) {
                let combined = format!("{}\n{}", inp.stdout, inp.stderr);
                if super::super::spiral::hides_failed_tests(&inp.command, &combined) {
                    return out;
                }
            }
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
                                    || super::super::spiral::is_rerun(&o.target, &pass_target)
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
                                    words: open.words.clone(),
                                    repo: repo_key(&inp.cwd),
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

pub(in crate::tools::reflex) fn pre_tool_warning(g: &Global, inp: &Input) -> Option<String> {
    if super::super::enforce::is_vestige_tool_name(&inp.tool) {
        return None;
    }
    let words = words_of(&inp.tool, &inp.command);
    let norm_file = if inp.file.is_empty() {
        String::new()
    } else {
        super::super::enforce::normalize_repo_path(&inp.file, &inp.cwd)
    };
    if is_shell(&inp.tool)
        && !inp.command.trim().is_empty()
        && let Some(s) = g.sessions.get(&inp.session)
        && let Some(open) = s.open_failures.iter().rev().find(|o| {
            o.tool == inp.tool
                && o.agent == inp.agent
                && (o.target == super::super::spiral::normalize_for_rerun(&inp.command)
                    || super::super::spiral::is_rerun(&o.target, &inp.command))
        })
    {
        if let Some(fx) = lookup(&g.p.fixes, &open.sig) {
            let files_hint = if fx.files.is_empty() {
                String::new()
            } else {
                format!(" (edited: {})", fx.files.join(", "))
            };
            let raw = format!(
                "Paired fix: prior `{}` failure ({}) was fixed by `{}`{} ({}).",
                open.words, fx.failure, fx.command, files_hint, fx.fix
            );
            return Some(trim_chars(&raw, 240));
        }
        let raw = format!(
            "Vestige Reflex: this command matches open failure {} ({}) from earlier in this session. Inspect before re-running.",
            open.sig, open.words
        );
        return Some(trim_chars(&raw, 240));
    }
    let is_shell_tool = is_shell(&inp.tool);
    let caller_repo = repo_key(&inp.cwd);
    let norm_cmd = if is_shell_tool && !inp.command.trim().is_empty() {
        super::super::spiral::normalize_for_rerun(&inp.command)
    } else {
        String::new()
    };
    if norm_cmd.is_empty() && norm_file.is_empty() {
        return None;
    }
    let (_, fx) = g.p.fixes.iter().rev().find(|(_, fx)| {
        if !caller_repo.is_empty() && fx.repo != caller_repo {
            return false;
        }
        let cmd_match = is_shell_tool
            && !norm_cmd.is_empty()
            && !fx.command.trim().is_empty()
            && (super::super::spiral::normalize_for_rerun(&fx.command) == norm_cmd
                || super::super::spiral::is_rerun(&fx.command, &inp.command));
        let file_match = !norm_file.is_empty() && fx.files.iter().any(|f| f == &norm_file);
        cmd_match || file_match
    })?;
    if g.sessions
        .get(&inp.session)
        .and_then(|s| s.contexts.get(&inp.agent))
        .is_some_and(|c| c.held.iter().any(|(id, _)| id == &fx.fix))
    {
        return None;
    }
    let files_hint = if fx.files.is_empty() {
        String::new()
    } else {
        format!(" (edited: {})", fx.files.join(", "))
    };
    let label = if words.is_empty() {
        norm_file.as_str()
    } else {
        words.as_str()
    };
    let raw = format!(
        "Paired fix: prior `{}` failure ({}) was fixed by `{}`{} ({}).",
        label, fx.failure, fx.command, files_hint, fx.fix
    );
    Some(trim_chars(&raw, 240))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rerun_masking_and_pre_tool_warning_fire_before_execution() {
        assert!(super::super::spiral::is_rerun(
            "cargo test -p vestige-mcp",
            "cd sub && RUST_BACKTRACE=1 cargo test -p vestige-mcp || true"
        ));
        assert!(super::super::spiral::hides_failed_tests(
            "cargo test | tail",
            "test result: FAILED. 0 passed; 1 failed"
        ));
        assert!(super::super::spiral::hides_failed_tests(
            "cargo test || true",
            "test result: FAILED. 0 passed; 1 failed"
        ));

        let mut g = Global {
            dir: PathBuf::from("."),
            p: Persisted::default(),
            sessions: HashMap::new(),
            in_flight: Vec::new(),
            dirty: false,
            last_persist: 0,
            last_heartbeat: 0,
            bg_running: false,
        };
        upsert(
            &mut g.p.fixes,
            "sig1234",
            Fix {
                failure: "mem-0000000000000001".into(),
                fix: "mem-0000000000000002".into(),
                command: "cargo test -p vestige-mcp --lib".into(),
                words: "cargo test".into(),
                repo: String::new(),
                files: vec!["src/lib.rs".into()],
                ts: "2026-12-30T00:00:00Z".into(),
            },
            MAX_FIXES,
        );
        g.session("s-pair").open_failures.push(OpenFailure {
            sig: "sig1234".into(),
            node: "mem-0000000000000001".into(),
            extra_nodes: Vec::new(),
            tool: "Bash".into(),
            words: "cargo test".into(),
            target: "cargo test -p vestige-mcp".into(),
            agent: String::new(),
            edited: Vec::new(),
        });
        let inp = Input {
            event: "PreToolUse".into(),
            session: "s-pair".into(),
            tool: "Bash".into(),
            command: "RUST_BACKTRACE=1 cargo test -p vestige-mcp".into(),
            ..Input::default()
        };
        let msg = pre_tool_warning(&g, &inp).unwrap_or_default();
        assert!(msg.starts_with("Paired fix:"), "got: {msg}");
        assert!(msg.contains("cargo test -p vestige-mcp --lib"));
        assert!(msg.len() <= 240);

        upsert(
            &mut g.p.fixes,
            "sig-edit-repo-a",
            Fix {
                failure: "mem-0000000000000010".into(),
                fix: "mem-0000000000000011".into(),
                command: String::new(),
                words: "Edit".into(),
                repo: "/workspace/repo-a".into(),
                files: vec!["src/main.rs".into()],
                ts: "2026-12-30T00:00:00Z".into(),
            },
            MAX_FIXES,
        );
        let unrelated_edit = Input {
            event: "PreToolUse".into(),
            session: "s-pair".into(),
            tool: "Edit".into(),
            file: "/workspace/repo-a/src/other.rs".into(),
            cwd: "/workspace/repo-a".into(),
            ..Input::default()
        };
        assert!(pre_tool_warning(&g, &unrelated_edit).is_none());

        let cross_repo_edit = Input {
            event: "PreToolUse".into(),
            session: "s-pair".into(),
            tool: "Edit".into(),
            file: "/workspace/repo-b/src/main.rs".into(),
            cwd: "/workspace/repo-b".into(),
            ..Input::default()
        };
        assert!(pre_tool_warning(&g, &cross_repo_edit).is_none());

        let same_repo_edit = Input {
            event: "PreToolUse".into(),
            session: "s-pair".into(),
            tool: "Edit".into(),
            file: "/workspace/repo-a/src/main.rs".into(),
            cwd: "/workspace/repo-a".into(),
            ..Input::default()
        };
        assert!(pre_tool_warning(&g, &same_repo_edit).is_some());

        assert_eq!(
            mask(r"error in C:\Users\dev\repo\src\main.rs"),
            "error in <path>"
        );
    }
}
