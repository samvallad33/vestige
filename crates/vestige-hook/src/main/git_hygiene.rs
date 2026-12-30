use super::{
    ParsedSeg, is_dangerous_git_config_kv, is_env_assignment_tok, is_protected_git_branch,
};

/// AST-scoped Git hygiene (`Gate 5`, `FP-31`):
/// - Positional `git push <remote> <refspec>` so `git push prod feat/fix` is ALLOWED!
/// - Preserves exact flag case (`git branch -d` allowed, `git restore -W Cargo.lock` allowed,
///   path-scoped `git clean -fd target_tmp/` allowed, `git commit --amend`, feature-branch
///   `--force-with-lease`, and `git stash drop` allowed).
/// - Blocks `--no-verify` / `git commit -n`, `core.hooksPath` tamper on `git config` / `git -c`
///   / `HUSKY=0` env overrides, and force-push targeting `main`/`master`/`production`.
#[cfg(test)]
pub(super) fn check_git_hygiene(segs: &[ParsedSeg]) -> Option<String> {
    check_git_hygiene_with_profile(segs, true)
}

pub(super) fn check_git_hygiene_with_profile(segs: &[ParsedSeg], strict: bool) -> Option<String> {
    let maybe_block = |msg: String| -> Option<String> {
        if strict {
            Some(msg)
        } else {
            eprintln!("Vestige warning (OP-004; pass --strict to hard-block): {msg}");
            None
        }
    };
    for seg in segs {
        // Check leading env assignments (including after `env` / shell wrappers) on this segment
        // for hook-skip overrides (`HUSKY=0`, `HUSKY_SKIP_HOOKS=1`, `LEFTHOOK=0`).
        let wrapper_prefix_len = seg
            .raw_toks
            .len()
            .saturating_sub(seg.args.len().saturating_add(1));
        let has_hook_bypass_env = seg
            .raw_toks
            .get(..wrapper_prefix_len)
            .unwrap_or(&[])
            .iter()
            .filter(|t| is_env_assignment_tok(t))
            .any(|t| {
                let low = t.to_ascii_lowercase();
                let cleaned = low.strip_prefix("$env:").unwrap_or(&low);
                matches!(
                    cleaned,
                    "husky=0"
                        | "husky='0'"
                        | "husky=\"0\""
                        | "husky_skip_hooks=1"
                        | "husky_skip_hooks='1'"
                        | "husky_skip_hooks=\"1\""
                        | "lefthook=0"
                        | "lefthook='0'"
                        | "lefthook=\"0\""
                )
            });
        if has_hook_bypass_env
            && seg.exe == "git"
            && let Some(m) = maybe_block(
                "Git hook bypass blocked (OP-004): HUSKY=0, HUSKY_SKIP_HOOKS=1, and LEFTHOOK=0 overrides are forbidden.".into(),
            )
        {
            return Some(m);
        }
        if seg.exe != "git" {
            continue;
        }

        let mut g = 0usize;
        while let Some(flag_tok) = seg.args.get(g).filter(|t| t.starts_with('-')) {
            let cfg_kv_opt = if flag_tok == "-c" {
                seg.args.get(g + 1).map(String::as_str)
            } else if let Some(cfg_kv) = flag_tok.strip_prefix("-c").filter(|s| !s.is_empty()) {
                Some(cfg_kv)
            } else if flag_tok == "--config-env" {
                seg.args.get(g + 1).map(String::as_str)
            } else {
                flag_tok.strip_prefix("--config-env=")
            };
            if let Some(cfg_kv) = cfg_kv_opt {
                let (k, v) = cfg_kv.split_once('=').unwrap_or((cfg_kv, ""));
                if let Some(reason) = is_dangerous_git_config_kv(k, v) {
                    return Some(reason.into());
                }
            }
            let takes_two = flag_tok == "-C"
                || matches!(
                    flag_tok.to_ascii_lowercase().as_str(),
                    "-c" | "--git-dir"
                        | "--work-tree"
                        | "--namespace"
                        | "--exec-path"
                        | "--super-prefix"
                        | "--config-env"
                );
            g += if takes_two { 2 } else { 1 };
        }
        let Some(sub) = seg.args.get(g).map(|s| s.to_ascii_lowercase()) else {
            continue;
        };
        let raw_rest = seg.args.get(g + 1..).unwrap_or(&[]);

        // `git config` tamper check on `core.hooksPath` and arbitrary command-exec keys (allowing read-only lookups).
        if sub == "config" {
            let non_flags: Vec<&str> = raw_rest
                .iter()
                .map(String::as_str)
                .filter(|a| !a.starts_with('-'))
                .collect();
            let is_readonly_cfg = raw_rest.iter().any(|a| {
                matches!(
                    a.as_str(),
                    "--get" | "--get-all" | "--get-regexp" | "--list" | "-l"
                )
            }) || (raw_rest
                .iter()
                .any(|a| matches!(a.as_str(), "--show-origin" | "--show-scope"))
                && non_flags.len() <= 1);
            if !is_readonly_cfg
                && non_flags.len() >= 2
                && let (Some(k), Some(v)) = (non_flags.first(), non_flags.get(1))
                && let Some(reason) = is_dangerous_git_config_kv(k, v)
            {
                return Some(reason.into());
            }
            continue;
        }

        // Extract active option flags (skipping operand values after `-m`, `-F`, etc. so `-m "-n"` never misfires!).
        let mut active_flags: Vec<&str> = Vec::new();
        let mut positional: Vec<&str> = Vec::new();
        let mut after_double_dash = false;
        let mut idx = 0usize;
        while let Some(tok) = raw_rest.get(idx).map(String::as_str) {
            if after_double_dash {
                positional.push(tok);
                idx += 1;
                continue;
            }
            if tok == "--" {
                after_double_dash = true;
                idx += 1;
                continue;
            }
            if tok.starts_with('-') && tok != "-" {
                active_flags.push(tok);
                let takes_operand = match sub.as_str() {
                    "commit" => matches!(
                        tok,
                        "-m" | "--message"
                            | "-F"
                            | "--file"
                            | "-c"
                            | "-C"
                            | "--reuse-message"
                            | "--reedit-message"
                            | "--fixup"
                            | "--squash"
                            | "--author"
                            | "--date"
                            | "-t"
                            | "--template"
                            | "--cleanup"
                    ),
                    "push" => matches!(
                        tok,
                        "--repo" | "--receive-pack" | "--exec" | "-o" | "--push-option"
                    ),
                    "restore" => matches!(tok, "-s" | "--source"),
                    "checkout" => matches!(tok, "-b" | "-B" | "--orphan"),
                    _ => false,
                };
                idx += if takes_operand { 2 } else { 1 };
                continue;
            }
            positional.push(tok);
            idx += 1;
        }

        let has_exact_flag = |f: &str| active_flags.contains(&f);
        let has_cluster_char = |ch: char| {
            active_flags.iter().any(|r| {
                r.strip_prefix('-')
                    .filter(|s| !s.starts_with('-') && !s.is_empty())
                    .is_some_and(|s| s.chars().all(|c| c.is_ascii_alphabetic()) && s.contains(ch))
            })
        };
        let has_force =
            || has_exact_flag("--force") || has_exact_flag("-f") || has_cluster_char('f');

        if matches!(
            sub.as_str(),
            "commit" | "push" | "merge" | "cherry-pick" | "am" | "rebase"
        ) && (has_exact_flag("--no-verify")
            || (sub == "commit" && (has_exact_flag("-n") || has_cluster_char('n'))))
            && let Some(m) = maybe_block(format!(
                "Git verification bypass blocked (OP-004): `git {sub} --no-verify/-n` skips pre-commit/hook checks."
            ))
        {
            return Some(m);
        }

        if sub == "push" {
            if has_exact_flag("--dry-run") || has_exact_flag("-n") || has_cluster_char('n') {
                continue;
            }
            let refspecs = positional.get(1..).unwrap_or(&[]);
            let is_delete_flag =
                has_exact_flag("--delete") || has_exact_flag("-d") || has_cluster_char('d');
            let deletes_protected_branch = (is_delete_flag
                && refspecs.iter().any(|r| is_protected_git_branch(r)))
                || refspecs
                    .iter()
                    .any(|r| r.strip_prefix(':').is_some_and(is_protected_git_branch));
            if deletes_protected_branch {
                return Some(
                    "Destructive remote deletion of protected branch (`main`/`master`/`production`) blocked (OP-004).".into(),
                );
            }
            let is_force_push = has_force()
                || active_flags.iter().any(|f| {
                    f.starts_with("--force-with-lease") || f.starts_with("--force-if-includes")
                })
                || refspecs.iter().any(|r| r.starts_with('+') && r.len() > 1);

            if is_force_push {
                // `positional[0]` is `<remote>` (e.g. `origin`, `prod`); `positional[1..]` are `<refspec>...`.
                let targets_protected_or_unscoped = refspecs.is_empty()
                    || refspecs.iter().any(|refspec| {
                        let target = refspec.rsplit_once(':').map_or(*refspec, |(_, dst)| dst);
                        is_protected_git_branch(target)
                    });
                if targets_protected_or_unscoped
                    && (has_force() || refspecs.iter().any(|r| r.starts_with('+')))
                {
                    return Some(
                        "Destructive git force-push to protected or unscoped branch blocked (OP-004): force-pushing `main`/`master`/`production` requires owner approval.".into(),
                    );
                }
                if refspecs.iter().any(|refspec| {
                    let target = refspec.rsplit_once(':').map_or(*refspec, |(_, dst)| dst);
                    is_protected_git_branch(target)
                }) {
                    return Some(
                        "Force-push targeting protected branch (`main`/`master`/`production`) blocked (OP-004).".into(),
                    );
                }
            }
        }

        if sub == "reset"
            && has_exact_flag("--hard")
            && let Some(m) = maybe_block(
                "Destructive git reset blocked (OP-004): `git reset --hard` wipes uncommitted work.".into(),
            )
        {
            return Some(m);
        }

        if sub == "clean"
            && !has_exact_flag("-n")
            && !has_cluster_char('n')
            && !has_exact_flag("--dry-run")
            && (has_exact_flag("--force") || has_cluster_char('f'))
        {
            // Allow path-scoped `git clean -fd target_tmp/`, block unscoped whole-worktree `git clean -fdx` / `git clean -fd .`!
            let is_path_scoped = !positional.is_empty()
                && positional
                    .iter()
                    .all(|p| !matches!(*p, "." | "./" | "*" | ".." | "/"));
            if !is_path_scoped
                && let Some(m) = maybe_block(
                    "Unscoped destructive git clean blocked (OP-004): pass an explicit subdirectory (e.g. `git clean -fd target_tmp/`) or `-n` to preview.".into(),
                )
            {
                return Some(m);
            }
        }

        if sub == "checkout"
            && (has_force() || positional.iter().any(|p| matches!(*p, "." | "*" | "./")))
            && let Some(m) = maybe_block(
                "Uncommitted worktree wipe blocked (OP-004): `git checkout -- .` / `-f` discards all uncommitted changes.".into(),
            )
        {
            return Some(m);
        }

        if sub == "restore" {
            let has_staged =
                has_exact_flag("--staged") || has_exact_flag("-S") || has_cluster_char('S');
            let has_worktree =
                has_exact_flag("--worktree") || has_exact_flag("-W") || has_cluster_char('W');
            let touches_worktree = !has_staged || has_worktree;
            if touches_worktree
                && positional.iter().any(|p| matches!(*p, "." | "*" | "./"))
                && let Some(m) = maybe_block(
                    "Uncommitted worktree wipe blocked (OP-004): `git restore .` discards all uncommitted edits (single-file `git restore -W <file>` is allowed).".into(),
                )
            {
                return Some(m);
            }
        }

        if sub == "stash"
            && positional.first().copied() == Some("clear")
            && let Some(m) = maybe_block(
                "Stash wipe blocked (OP-004): `git stash clear` permanently destroys all stashed work (`git stash drop` for a single stash is allowed).".into(),
            )
        {
            return Some(m);
        }

        if sub == "worktree"
            && positional.first().copied() == Some("remove")
            && has_force()
            && let Some(m) = maybe_block(
                "Worktree wipe blocked (OP-004): `git worktree remove --force` permanently destroys worktree changes.".into(),
            )
        {
            return Some(m);
        }

        // Preserve flag case: lowercase `git branch -d` is safe merged-only delete; uppercase `-D` force-deletes protected branches!
        if sub == "branch"
            && (has_exact_flag("-D")
                || has_cluster_char('D')
                || (has_exact_flag("--delete") && has_force()))
            && positional.iter().any(|p| is_protected_git_branch(p))
        {
            return Some(
                "Protected branch force-delete blocked (OP-004): deleting `main`/`master`/`production` requires owner approval.".into(),
            );
        }

        if ((sub == "update-ref" && (has_exact_flag("-d") || has_cluster_char('d')))
            || (sub == "reflog"
                && positional
                    .first()
                    .is_some_and(|a| matches!(*a, "expire" | "delete")))
            || matches!(sub.as_str(), "filter-branch" | "filter-repo"))
            && let Some(m) = maybe_block(
                "Git history or ref deletion blocked (OP-004): `update-ref -d`, `reflog expire/delete`, and history rewrites erase audit trails.".into(),
            )
        {
            return Some(m);
        }
    }
    None
}

pub(super) fn is_dry_run_arg(arg: &str) -> bool {
    let low = arg.to_ascii_lowercase();
    if matches!(low.as_str(), "--dry-run" | "--dryrun" | "--dry_run") {
        return true;
    }
    if let Some(val) = low
        .strip_prefix("--dry-run=")
        .or_else(|| low.strip_prefix("--dryrun="))
        .or_else(|| low.strip_prefix("--dry_run="))
    {
        let clean = val.trim().trim_matches(['"', '\'']);
        return !clean.is_empty() && !matches!(clean, "false" | "0" | "no" | "off" | "none");
    }
    false
}

pub(super) fn is_local_docker_registry_target(image: &str) -> bool {
    let low = image.trim().to_ascii_lowercase();
    low.starts_with("localhost/")
        || low.starts_with("localhost:")
        || low.starts_with("127.0.0.1/")
        || low.starts_with("127.0.0.1:")
        || low.starts_with("[::1]:")
        || low.starts_with("0.0.0.0:")
        || low.starts_with("host.docker.internal:")
        || low.starts_with("registry.local:")
}

pub(super) fn unwrap_js_package_runner(seg: &ParsedSeg) -> (&str, &[String]) {
    if matches!(seg.exe.as_str(), "npx" | "pnpx" | "bunx") {
        let mut idx = 0usize;
        while let Some(arg) = seg.args.get(idx) {
            if arg == "--" {
                idx += 1;
                break;
            }
            if arg.starts_with('-') {
                idx += if matches!(arg.as_str(), "-p" | "--package") {
                    2
                } else {
                    1
                };
            } else {
                break;
            }
        }
        if let Some(pkg) = seg.args.get(idx) {
            let pkg_base = pkg.split('@').next().unwrap_or(pkg);
            let tail = seg.args.get(idx + 1..).unwrap_or(&[]);
            return (pkg_base, tail);
        }
    }
    (seg.exe.as_str(), seg.args.as_slice())
}
