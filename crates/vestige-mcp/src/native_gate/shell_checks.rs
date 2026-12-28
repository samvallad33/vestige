use super::{native_base_exe_name, strip_native_shell_wrappers, tokenize_native_shell_segment};

pub(super) fn native_check_git_hygiene(segments: &[String], stripped: &str) -> Option<String> {
    const DESTRUCTIVE_GIT_MSG: &str =
        "Destructive git force-push, hard reset, or untracked wipe requires owner approval.";
    let compact: String = stripped
        .to_ascii_lowercase()
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    if [
        "husky=0",
        "husky_skip_hooks=1",
        "lefthook=0",
        "core.hookspath=",
    ]
    .iter()
    .any(|p| compact.contains(p))
        || (compact.contains("gitconfig") && compact.contains("core.hookspath"))
    {
        return Some(
            "Git hook bypass blocked (OP-004): HUSKY=0, LEFTHOOK=0, and core.hooksPath overrides are forbidden.".into(),
        );
    }
    for seg in segments {
        let raw_toks = tokenize_native_shell_segment(seg);
        let toks = strip_native_shell_wrappers(&raw_toks);
        if toks
            .first()
            .is_none_or(|t| native_base_exe_name(t) != "git")
        {
            continue;
        }
        let mut g = 1;
        while let Some(flag_tok) = toks.get(g).filter(|t| t.starts_with('-')) {
            let fl = flag_tok.to_ascii_lowercase();
            g += if matches!(fl.as_str(), "-c" | "--git-dir" | "--work-tree") || flag_tok == "-C" {
                2
            } else {
                1
            };
        }
        let Some(sub) = toks.get(g).map(|s| s.to_ascii_lowercase()) else {
            continue;
        };
        let rest: Vec<String> = toks
            .get(g + 1..)
            .unwrap_or(&[])
            .iter()
            .map(|s| s.to_ascii_lowercase())
            .collect();
        let has_flag = |f: &str| rest.iter().any(|r| r == f);
        let has_short_cluster = |ch: char| {
            rest.iter().any(|r| {
                r.strip_prefix('-')
                    .filter(|s| !s.starts_with('-') && !s.is_empty())
                    .is_some_and(|s| s.chars().all(|c| c.is_ascii_alphabetic()) && s.contains(ch))
            })
        };
        if matches!(
            sub.as_str(),
            "commit" | "push" | "merge" | "cherry-pick" | "am"
        ) && (has_flag("--no-verify")
            || (sub == "commit" && (has_flag("-n") || has_short_cluster('n'))))
        {
            return Some(format!(
                "Git verification bypass blocked (OP-004): `git {sub} --no-verify/-n` skips pre-commit/hook checks."
            ));
        }
        if sub == "commit" && has_flag("--amend") {
            return Some(
                "History rewrite blocked (OP-004): `git commit --amend` mutates commit history."
                    .into(),
            );
        }
        if sub == "push" {
            let force = has_flag("--force")
                || has_flag("-f")
                || rest.iter().any(|r| {
                    r.starts_with("--force-with-lease")
                        || r.starts_with("--force-if-includes")
                        || (r.starts_with('+') && r.len() > 1)
                });
            if force {
                return Some(DESTRUCTIVE_GIT_MSG.into());
            }
            let targets_protected = rest.iter().any(|r| {
                matches!(r.as_str(), "main" | "master" | "production" | "prod")
                    || [
                        ":main",
                        ":master",
                        ":production",
                        ":refs/heads/main",
                        ":refs/heads/master",
                        ":refs/heads/production",
                    ]
                    .iter()
                    .any(|sfx| r.ends_with(sfx))
            });
            if targets_protected {
                return Some(
                    "Protected branch push blocked (OP-004): pushing directly to `main`/`master`/`production` requires owner approval.".into(),
                );
            }
        }
        if (sub == "reset" && has_flag("--hard"))
            || (sub == "clean"
                && !has_flag("-n")
                && !has_flag("--dry-run")
                && (has_flag("--force") || has_short_cluster('f')))
        {
            return Some(DESTRUCTIVE_GIT_MSG.into());
        }
        if sub == "checkout"
            && (has_flag("--force")
                || has_flag("-f")
                || rest.iter().any(|r| r == ".")
                || (rest.iter().any(|r| r == "--")
                    && rest.iter().any(|r| matches!(r.as_str(), "." | "*" | "./"))))
        {
            return Some("Uncommitted work wipe blocked (OP-004): `git checkout -- .` / `-f` discards uncommitted changes.".into());
        }
        if sub == "restore"
            && !has_flag("--staged")
            && !has_flag("-s")
            && (rest.iter().any(|r| matches!(r.as_str(), "." | "*" | "./"))
                || has_flag("--worktree")
                || has_flag("-w"))
        {
            return Some("Uncommitted work wipe blocked (OP-004): `git restore .` / `--worktree` discards uncommitted edits.".into());
        }
        if sub == "stash"
            && rest
                .first()
                .is_some_and(|a| matches!(a.as_str(), "drop" | "clear"))
        {
            return Some("Stash destruction blocked (OP-004): `git stash drop/clear` permanently destroys stashed work.".into());
        }
        if sub == "worktree"
            && rest.first().is_some_and(|a| a == "remove")
            && (has_flag("--force") || has_flag("-f"))
        {
            return Some("Worktree wipe blocked (OP-004): `git worktree remove --force` permanently destroys worktree changes.".into());
        }
        if sub == "branch"
            && (has_flag("-d") || has_flag("--delete"))
            && rest.iter().any(|r| matches!(r.as_str(), "main" | "master"))
        {
            return Some("Protected branch delete blocked (OP-004): deleting `main`/`master` requires owner approval.".into());
        }
        if (sub == "update-ref" && has_flag("-d"))
            || (sub == "reflog"
                && rest
                    .first()
                    .is_some_and(|a| matches!(a.as_str(), "expire" | "delete")))
            || matches!(sub.as_str(), "filter-branch" | "filter-repo")
        {
            return Some(
                "Git history or ref deletion blocked (OP-004): `update-ref -d`, `reflog expire/delete`, and history rewrites erase audit trails.".into(),
            );
        }
    }
    None
}

pub(super) fn native_check_cloud_infra(segments: &[String]) -> Option<String> {
    for seg in segments {
        let raw_toks = tokenize_native_shell_segment(seg);
        let toks = strip_native_shell_wrappers(&raw_toks);
        let Some(exe_tok) = toks.first() else {
            continue;
        };
        let exe = native_base_exe_name(exe_tok);
        let rest: Vec<String> = toks
            .get(1..)
            .unwrap_or(&[])
            .iter()
            .map(|s| s.to_ascii_lowercase())
            .collect();
        let joined = rest.join(" ");
        let first = rest.first().map_or("", String::as_str);
        if matches!(exe.as_str(), "terraform" | "tofu" | "terragrunt")
            && (matches!(first, "destroy" | "force-unlock")
                || (first == "apply"
                    && rest
                        .iter()
                        .any(|a| a == "-auto-approve" || a == "--auto-approve"))
                || joined.starts_with("state rm"))
        {
            return Some(format!(
                "Destructive IaC command blocked (OP-CLOUD-INFRA): `{exe} {joined}` requires owner approval."
            ));
        }
        if exe == "kubectl" && matches!(first, "delete" | "drain") {
            return Some(format!(
                "Destructive Kubernetes command blocked (OP-CLOUD-INFRA): `kubectl {first}` requires owner approval."
            ));
        }
        if exe == "helm" && matches!(first, "uninstall" | "delete") {
            return Some("Destructive Helm release removal blocked (OP-CLOUD-INFRA).".into());
        }
        if exe == "aws"
            && [
                "s3 rm",
                "s3 rb",
                "ec2 terminate-instances",
                "rds delete-db",
                "cloudformation delete-stack",
            ]
            .iter()
            .any(|p| joined.starts_with(p))
        {
            return Some(format!(
                "Destructive AWS cloud command blocked (OP-CLOUD-INFRA): `aws {joined}` requires owner approval."
            ));
        }
        if exe == "docker"
            && ((matches!(
                first,
                "system" | "volume" | "image" | "container" | "network"
            ) && rest.get(1).is_some_and(|a| a == "prune"))
                || first == "push")
        {
            return Some(format!(
                "Destructive/publishing Docker command blocked (OP-CLOUD-INFRA): `docker {joined}`."
            ));
        }
        if exe == "gh" && (joined.starts_with("repo delete") || joined.starts_with("repo archive"))
        {
            return Some("Destructive GitHub repo command blocked (OP-CLOUD-INFRA).".into());
        }
        if matches!(
            exe.as_str(),
            "npm" | "pnpm" | "yarn" | "cargo" | "poetry" | "uv"
        ) && matches!(first, "publish" | "unpublish" | "yank")
        {
            return Some(format!(
                "Package publish blocked (OP-CLOUD-INFRA): `{exe} {first}` must be run by the owner."
            ));
        }
        if exe == "twine" && first == "upload" {
            return Some("Package publish blocked (OP-CLOUD-INFRA): `twine upload` must be run by the owner.".into());
        }
        if joined.contains("supabase db reset")
            || joined.contains("prisma migrate reset")
            || (joined.contains("drizzle-kit push") && joined.contains("--force"))
            || (exe == "supabase" && joined.starts_with("db reset"))
            || (exe == "prisma" && joined.starts_with("migrate reset"))
            || (exe == "drizzle-kit" && joined.starts_with("push") && joined.contains("--force"))
        {
            return Some("Destructive database reset blocked (OP-CLOUD-INFRA).".into());
        }
    }
    None
}

pub(super) fn native_check_test_exit_masking(stripped: &str) -> Option<String> {
    const TEST_RUNNERS: &[&str] = &[
        "cargo test",
        "cargo nextest",
        "cargo check",
        "cargo clippy",
        "node --test",
        "pytest",
        "vitest",
        "jest",
        "go test",
        "npm test",
        "pnpm test",
    ];
    const MASKS: &[&str] = &[
        "|| true",
        "|| :",
        "; true",
        "; exit 0",
        "&& exit 0",
        "set +e",
        "-- --skip",
        "--skip ",
        "--passwithnotests",
        "-k \"not ",
        "-k 'not ",
        "$lastexitcode = 0",
        "$lastexitcode=0",
        "| out-null; exit 0",
        "2>/dev/null || true",
        "|| echo",
    ];
    let lower = stripped.to_ascii_lowercase();
    (TEST_RUNNERS.iter().any(|r| lower.contains(r)) && MASKS.iter().any(|m| lower.contains(m))).then(|| {
        "Test exit-code masking or skip flag blocked (OP-TEST-INTEGRITY): `|| true`, `; exit 0`, `$LASTEXITCODE=0`, `--skip`, and `--passWithNoTests` hide real test failures.".into()
    })
}

pub(super) fn native_check_poll_loop(segments: &[String]) -> Option<String> {
    for seg in segments {
        let raw_toks = tokenize_native_shell_segment(seg);
        let toks = strip_native_shell_wrappers(&raw_toks);
        let Some(tok0) = toks.first() else { continue };
        let exe = native_base_exe_name(tok0);
        if matches!(exe.as_str(), "sleep" | "start-sleep" | "watch") {
            return Some(format!(
                "Shell polling/sleep blocked (OP-NO-POLL-OR-BLOAT): `{exe}` wastes turns and tokens."
            ));
        }
        if exe == "tail" && toks.iter().any(|t| t == "-f" || t == "--follow") {
            return Some("Blocking `tail -f` stream blocked (OP-NO-POLL-OR-BLOAT): use bounded `tail -n <N>`.".into());
        }
    }
    None
}

pub(super) fn native_check_supply_chain(segments: &[String]) -> Option<String> {
    for seg in segments {
        let raw_toks = tokenize_native_shell_segment(seg);
        let toks = strip_native_shell_wrappers(&raw_toks);
        let Some(exe_tok) = toks.first() else {
            continue;
        };
        let exe = native_base_exe_name(exe_tok);
        let is_js_mgr = matches!(exe.as_str(), "npm" | "pnpm" | "yarn" | "bun");
        let is_pip = matches!(exe.as_str(), "pip" | "pip3");
        if !is_js_mgr && !is_pip {
            continue;
        }
        let rest: Vec<String> = toks
            .get(1..)
            .unwrap_or(&[])
            .iter()
            .map(|s| s.to_ascii_lowercase())
            .collect();
        let first = rest.first().map_or("", String::as_str);
        if is_js_mgr
            && matches!(first, "install" | "i" | "add")
            && rest
                .get(1..)
                .unwrap_or(&[])
                .iter()
                .any(|a| !a.starts_with('-'))
            && !rest
                .iter()
                .any(|a| a == "--ignore-scripts" || a == "--frozen-lockfile")
        {
            return Some(format!(
                "Supply-chain RCE guard (OP-SUPPLY-CHAIN): `{exe} {first}` installing packages without `--ignore-scripts` executes untrusted lifecycle scripts."
            ));
        }
        if is_pip
            && first == "install"
            && rest.iter().any(|a| {
                a.starts_with("git+") || a.starts_with("http://") || a.starts_with("https://")
            })
        {
            return Some(
                "Supply-chain guard (OP-SUPPLY-CHAIN): `pip install` from direct git+/http(s) URLs is blocked without owner approval.".into(),
            );
        }
    }
    None
}

pub(super) fn native_check_trifecta_exfil(stripped: &str) -> Option<String> {
    let lower = stripped.to_ascii_lowercase();
    for sink in [
        "webhook.site",
        "requestbin.com",
        "requestbin.net",
        "pipedream.net",
        "ngrok.io",
        "ngrok-free.app",
        "interact.sh",
        "oast.pro",
        "oast.live",
        "oast.site",
        "burpcollaborator.net",
    ] {
        if lower.contains(sink) {
            return Some(format!(
                "Exfiltration sink blocked (OP-TRIFECTA-EGRESS): outbound traffic to known exfil/webhook domain `{sink}` is blocked."
            ));
        }
    }
    if ["dig ", "nslookup ", "resolve-dnsname "]
        .iter()
        .any(|d| lower.contains(d))
        && (lower.contains("$(") || lower.contains('`'))
    {
        return Some(
            "DNS tunneling exfiltration blocked (OP-TRIFECTA-EGRESS): dynamic command substitution inside DNS lookup is forbidden.".into(),
        );
    }
    None
}
