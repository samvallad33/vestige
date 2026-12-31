use super::*;

pub(super) fn settle_receipts(ledger: &mut TurnLedger, blob: &str) {
    let lower = blob.to_ascii_lowercase();
    for sha in ledger.unreceipted.clone() {
        if !lower.contains(&sha.to_ascii_lowercase()) {
            continue;
        }
        let missing = ledger
            .commits
            .iter()
            .find(|c| c.sha.eq_ignore_ascii_case(&sha))
            .map_or_else(
                || vec!["missing commit facts for verification".to_string()],
                |c| c.missing_in(blob, &ledger.gates),
            );
        ledger
            .receipt_gaps
            .retain(|(s, _)| !s.eq_ignore_ascii_case(&sha));
        if missing.is_empty() {
            ledger.unreceipted.retain(|x| !x.eq_ignore_ascii_case(&sha));
        } else {
            ledger.receipt_gaps.push((sha, missing));
        }
    }
}

pub(super) fn note_gate(g: &mut Global, inp: &Input, storage: &Arc<Storage>) {
    let command = inp.command.trim();
    if command.is_empty() || inp.cwd.is_empty() || !pairing::is_shell(&inp.tool) {
        return;
    }
    let Some(root) = witness::repo_root(Path::new(&inp.cwd)) else {
        return;
    };
    if witness::config_for(storage.data_dir(), Some(&root)).is_allowed(command) {
        push_unique(&mut g.session(&inp.session).ledger.gates, command);
    }
}

pub(super) fn note_store_receipts(g: &mut Global, inp: &Input, storage: &Arc<Storage>) {
    if matches!(tool_leaf(&inp.tool), "fossilize" | "curate") {
        settle_from_store(g, &inp.session, &inp.cwd, storage);
    }
}

pub(super) fn settle_from_store(g: &mut Global, session: &str, cwd: &str, storage: &Arc<Storage>) {
    let Ok(retired) = storage.superseded_node_ids() else {
        tracing::error!("settle_from_store: failed to load superseded_node_ids; failing closed");
        return;
    };
    // A debt is judged in the repo it was recorded in. The cwd stands in only when none was:
    // it may be a scratch folder that matches no repo's memories.
    let cwd_repo = RepoScope::new(cwd);
    let node_settles_with_receipts =
        |node: &vestige_core::KnowledgeNode, repo: &RepoScope, allow_receipt_tags: bool| -> bool {
            !retired.contains(&node.id)
                && node.suppression_count == 0
                && node.is_currently_valid()
                && repo.matches(&node.tags)
                && !node.tags.iter().any(|t| {
                    t == "operator-stop"
                        || (!allow_receipt_tags
                            && (t == crate::commit_receipt::AUTO_TAG
                                || t == crate::commit_receipt::RECEIPT_TAG))
                })
        };
    let node_settles = |node: &vestige_core::KnowledgeNode, repo: &RepoScope| -> bool {
        node_settles_with_receipts(node, repo, false)
    };
    for sha in g.session(session).ledger.unreceipted.clone() {
        let commit_repo = g
            .session(session)
            .ledger
            .commit_roots
            .get(&sha)
            .map(|root| RepoScope::new(root));
        let repo = commit_repo.as_ref().unwrap_or(&cwd_repo);
        let mut texts = Vec::new();
        for id in storage
            .resolve_handle(&format!("commit:{sha}"))
            .ids
            .iter()
            .rev()
            .take(16)
        {
            if let Some(node) = storage.get_node(id).ok().flatten()
                && node_settles_with_receipts(&node, repo, true)
            {
                texts.push(node.content);
            }
        }
        if !texts.is_empty() {
            let s = g.session(session);
            for text in texts {
                settle_receipts(&mut s.ledger, &format!("{sha} {text}"));
            }
        }
    }
    let (unsaved_paths, turn_started_ms) = {
        let s = g.session(session);
        let paths: Vec<(String, Vec<String>)> = s
            .ledger
            .edited
            .iter()
            .filter(|p| !s.ledger.saved.iter().any(|sv| path_matches_covered(p, sv)))
            .map(|p| {
                let roots = s.ledger.edited_roots.get(p).cloned();
                (p.clone(), roots.unwrap_or_default())
            })
            .collect();
        (paths, s.ledger.turn_started_ms)
    };
    if turn_started_ms > 0 && !unsaved_paths.is_empty() {
        let mut newly_saved = Vec::new();
        for (path, roots) in unsaved_paths {
            let handle = format!("file:{path}");
            let recent: Vec<_> = storage
                .resolve_handle(&handle)
                .ids
                .iter()
                .rev()
                .take(16)
                .filter_map(|id| storage.get_node(id).ok().flatten())
                .filter(|node| node.created_at.timestamp_millis() >= turn_started_ms)
                .collect();
            // A memory that names no repo matches every repo, so it pays for none of them.
            let settled_in = |repo: &RepoScope| {
                recent.iter().any(|node| {
                    node.tags.iter().any(|tag| {
                        ["git-root:", "repo:", "project:", "codebase:"]
                            .iter()
                            .any(|prefix| tag.starts_with(prefix))
                    }) && node_settles(node, repo)
                })
            };
            // Every repo the path is owed in needs its own memory.
            let matched = if roots.is_empty() {
                settled_in(&cwd_repo)
            } else {
                roots.iter().all(|root| settled_in(&RepoScope::new(root)))
            };
            if matched {
                newly_saved.push(path);
            }
        }
        if !newly_saved.is_empty() {
            let s = g.session(session);
            for path in newly_saved {
                push_unique(&mut s.ledger.saved, &path);
            }
        }
    }
    let needs_research_settle = {
        let s = g.session(session);
        s.ledger.turn_started_ms > 0 && !s.ledger.researched.is_empty() && !s.ledger.research_saved
    };
    if needs_research_settle {
        let turn_ms = g.session(session).ledger.turn_started_ms;
        // Outside any repo, the repos this session edited or committed in stand for it.
        let recorded_repos: Vec<RepoScope> = if find_git_root_for(cwd).is_none() {
            let ledger = &g.session(session).ledger;
            ledger
                .edited_roots
                .values()
                .flatten()
                .chain(ledger.commit_roots.values())
                .collect::<HashSet<_>>()
                .into_iter()
                .map(|root| RepoScope::new(root))
                .collect()
        } else {
            Vec::new()
        };
        let saved_research = ["research", "finding", "web-research"]
            .iter()
            .any(|handle| {
                storage
                    .resolve_handle(handle)
                    .ids
                    .iter()
                    .rev()
                    .take(16)
                    .any(|id| {
                        let Ok(Some(node)) = storage.get_node(id) else {
                            return false;
                        };
                        let has_research_tag = node
                            .tags
                            .iter()
                            .any(|t| matches!(t.as_str(), "research" | "finding" | "web-research"));
                        node.created_at.timestamp_millis() >= turn_ms
                            && (node_settles(&node, &cwd_repo)
                                || recorded_repos.iter().any(|r| node_settles(&node, r)))
                            && has_research_tag
                    })
            });
        if saved_research {
            let s = g.session(session);
            s.ledger.researched.clear();
            s.ledger.research_saved = true;
        }
    }
}

pub(super) fn target_repo_cwd(raw_path: &str, fallback_cwd: &str) -> String {
    let clean = raw_path.replace('\\', "/");
    if (clean.starts_with('/') || has_win_drive_prefix(&clean))
        && let Some(root) = find_git_root_for(&canonicalize_deepest_path(&clean))
    {
        return root;
    }
    fallback_cwd.to_string()
}

pub(super) fn parse_command_program_and_args(cmd: &str) -> Vec<String> {
    cmd.split_whitespace()
        .skip_while(|t| {
            t.contains('=') && !t.starts_with('-') && !t.contains('/') && !t.contains('\\')
        })
        .map(|t| t.trim_matches(['"', '\'']).to_string())
        .collect()
}

pub(super) fn is_unfiltered_same_test_runner(failed_cmd: &str, passing_cmd: &str) -> bool {
    let f_toks = parse_command_program_and_args(failed_cmd);
    let p_toks = parse_command_program_and_args(passing_cmd);
    let (Some(f_head), Some(p_head)) = (f_toks.first(), p_toks.first()) else {
        return false;
    };
    let prog = |raw: &str| -> String {
        let leaf = raw.rsplit(['/', '\\']).next().unwrap_or(raw);
        leaf.strip_suffix(".exe")
            .unwrap_or(leaf)
            .to_ascii_lowercase()
    };
    let head = prog(p_head);
    if prog(f_head) != head {
        return false;
    }
    let p_rest: Vec<String> = p_toks
        .iter()
        .skip(1)
        .map(|s| s.to_ascii_lowercase())
        .collect();
    let is_narrowing_flag = |tok: &str| {
        let key = tok.split('=').next().unwrap_or(tok);
        matches!(
            key,
            "-k" | "--keyword"
                | "-m"
                | "-t"
                | "--testnamepattern"
                | "-g"
                | "--grep"
                | "-run"
                | "--run"
                | "--filter"
                | "-e"
                | "--exact"
                | "--skip"
                | "--lib"
                | "--bin"
                | "--bins"
                | "--test"
                | "--example"
                | "--examples"
                | "--doc"
                | "--bench"
                | "--benches"
                | "-p"
                | "--package"
                | "--ignored"
                | "--include-ignored"
        )
    };
    match head.as_str() {
        "cargo" => {
            let f_sub = f_toks
                .iter()
                .skip(1)
                .find(|t| !t.starts_with('+'))
                .map(|s| s.to_ascii_lowercase());
            let Some(ps) = p_rest.iter().find(|t| !t.starts_with('+')).cloned() else {
                return false;
            };
            if !matches!(ps.as_str(), "test" | "nextest") || f_sub.as_deref() != Some(ps.as_str()) {
                return false;
            }
            let after_sub: Vec<&str> = p_rest
                .iter()
                .skip_while(|t| *t != &ps)
                .skip(1)
                .map(String::as_str)
                .collect();
            let after_nextest_run = if ps == "nextest" && after_sub.first() == Some(&"run") {
                after_sub.get(1..).unwrap_or(&[])
            } else {
                &after_sub[..]
            };
            let before_dd = after_nextest_run
                .split(|t| *t == "--")
                .next()
                .unwrap_or(&[]);
            before_dd
                .iter()
                .all(|t| t.starts_with('-') && !is_narrowing_flag(t))
                && after_nextest_run
                    .iter()
                    .skip_while(|t| **t != "--")
                    .skip(1)
                    .all(|t| matches!(*t, "--nocapture" | "--quiet" | "-q"))
        }
        "pytest" | "vitest" | "jest" | "mocha" => p_rest
            .iter()
            .all(|t| t.starts_with('-') && !is_narrowing_flag(t)),
        "go" => {
            p_rest.first().map(String::as_str) == Some("test")
                && p_rest
                    .iter()
                    .skip(1)
                    .all(|t| t == "./..." || (t.starts_with('-') && !is_narrowing_flag(t)))
        }
        _ => false,
    }
}

pub(in crate::tools::reflex) fn command_clears_unpaired(
    failed_cmd: &str,
    passing_cmd: &str,
) -> bool {
    command_clears_unpaired_with_repo(failed_cmd, passing_cmd, "", "")
}

pub(super) fn command_clears_unpaired_with_repo(
    failed_cmd: &str,
    passing_cmd: &str,
    failed_repo: &str,
    passing_repo: &str,
) -> bool {
    if !failed_repo.is_empty() && !passing_repo.is_empty() && failed_repo != passing_repo {
        return false;
    }
    if !is_test_execution_command(passing_cmd) && !is_build_or_test_verification_cmd(passing_cmd) {
        return false;
    }
    if is_test_execution_command(failed_cmd) && !is_test_execution_command(passing_cmd) {
        return false;
    }
    let fn_cmd = normalize_command(&pairing::redact(failed_cmd));
    let pn_cmd = normalize_command(&pairing::redact(passing_cmd));
    if fn_cmd == pn_cmd {
        return true;
    }
    if is_test_execution_command(failed_cmd) && is_test_execution_command(passing_cmd) {
        return is_unfiltered_same_test_runner(failed_cmd, passing_cmd);
    }
    false
}

pub(super) fn is_ignored_or_ephemeral_shell_target(raw: &str, cwd: &str) -> bool {
    let norm_raw = raw.trim().replace('\\', "/");
    if norm_raw.is_empty()
        || matches!(
            norm_raw.to_ascii_lowercase().as_str(),
            "/dev/null" | "/dev/stdout" | "/dev/stderr" | "nul" | "-"
        )
    {
        return true;
    }
    let low_raw = norm_raw.to_ascii_lowercase();
    if low_raw.starts_with("/tmp/")
        || low_raw.starts_with("/var/tmp/")
        || low_raw.contains("/appdata/local/temp/")
        || low_raw.starts_with("c:/windows/temp/")
    {
        return true;
    }
    let rel = normalize_repo_path(raw, cwd);
    let low_rel = rel.to_ascii_lowercase();
    if low_rel.starts_with(".git/")
        || low_rel == ".git"
        || low_rel.starts_with(".vestige/")
        || low_rel.starts_with("target/")
        || low_rel.starts_with("dist/")
        || low_rel.starts_with("build/")
        || low_rel.starts_with("node_modules/")
        || low_rel.starts_with("__pycache__/")
        || low_rel.starts_with(".next/")
    {
        return true;
    }
    if !cwd.trim().is_empty()
        && let Some(root) = find_git_root_for(cwd)
    {
        let rel_for_git = strip_dir_prefix_rel(&lexical_collapse_slashes(raw), &root)
            .unwrap_or_else(|| rel.clone());
        if let Ok(status) = std::process::Command::new("git")
            .args(["-C", &root, "check-ignore", "-q", "--", &rel_for_git])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            && status.success()
        {
            return true;
        }
    }
    false
}

#[cfg(test)]
#[path = "settle_tests.rs"]
mod tests;
