use super::{
    ParsedSeg, SepOp, base_exe_name, is_dry_run_arg, is_local_docker_registry_target,
    strip_shell_wrappers, unwrap_js_package_runner,
};

/// AST-scoped cloud & publishing protections (`Gate 5`, `FP-32`):
/// - Exempts `--dry-run` / `--dryrun` everywhere.
/// - Allows local `docker push localhost:5000/...` / `127.0.0.1:...`.
/// - Gates DB-reset checks strictly on `supabase`/`prisma`/`drizzle-kit` command executable
///   (allowing local unlinked `supabase db reset` and `git commit -m "document prisma migrate reset"`!).
pub(super) fn check_cloud_infra_destruction(segs: &[ParsedSeg]) -> Option<String> {
    for seg in segs {
        if seg.exe.is_empty() || seg.args.iter().any(|a| is_dry_run_arg(a)) {
            continue;
        }
        // Relative workspace scripts (`./mocks/kubectl`, `../scripts/terraform`) are local tools, not system cloud CLIs (`FP-41`).
        if strip_shell_wrappers(&seg.raw_toks)
            .first()
            .is_some_and(|h| h.starts_with("./") || h.starts_with("../"))
        {
            continue;
        }
        let (raw_exe, raw_args) = unwrap_js_package_runner(seg);
        let exe_owned = base_exe_name(raw_exe);
        let exe = exe_owned.as_str();
        let rest_all: Vec<String> = raw_args.iter().map(|s| s.to_ascii_lowercase()).collect();
        let mut rest_idx = 0usize;
        while let Some(tok) = rest_all.get(rest_idx) {
            if exe == "cargo" && tok.starts_with('+') {
                rest_idx += 1;
                continue;
            }
            if matches!(exe, "terraform" | "tofu" | "terragrunt")
                && matches!(tok.as_str(), "-chdir" | "-var" | "-var-file")
            {
                rest_idx += 2;
                continue;
            }
            if matches!(exe, "terraform" | "tofu" | "terragrunt") && tok.starts_with("-chdir=") {
                rest_idx += 1;
                continue;
            }
            if exe == "kubectl"
                && matches!(
                    tok.as_str(),
                    "-n" | "--namespace"
                        | "--context"
                        | "--kubeconfig"
                        | "--cluster"
                        | "--user"
                        | "--server"
                        | "--token"
                )
            {
                rest_idx += 2;
                continue;
            }
            if exe == "cargo"
                && matches!(
                    tok.as_str(),
                    "--manifest-path" | "-p" | "--package" | "--target" | "--color" | "--config"
                )
            {
                rest_idx += 2;
                continue;
            }
            if matches!(exe, "kubectl" | "helm" | "cargo") && tok.starts_with('-') {
                rest_idx += 1;
                continue;
            }
            break;
        }
        let rest: Vec<String> = rest_all.get(rest_idx..).unwrap_or(&[]).to_vec();
        let first = rest.first().map_or("", String::as_str);
        let joined = rest.join(" ");

        if matches!(exe, "terraform" | "tofu" | "terragrunt")
            && (matches!(first, "destroy" | "force-unlock")
                || (first == "apply"
                    && rest
                        .iter()
                        .any(|a| matches!(a.as_str(), "-auto-approve" | "--auto-approve")))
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
        if exe == "docker" {
            if matches!(
                first,
                "system" | "volume" | "image" | "container" | "network"
            ) && rest.get(1).is_some_and(|a| a == "prune")
            {
                return Some(format!(
                    "Destructive Docker prune blocked (OP-CLOUD-INFRA): `docker {joined}`."
                ));
            }
            if first == "push" {
                let image_target = raw_args
                    .iter()
                    .skip(1)
                    .find(|a| !a.starts_with('-'))
                    .map_or("", String::as_str);
                if !image_target.is_empty() && !is_local_docker_registry_target(image_target) {
                    return Some(format!(
                        "Remote Docker image push blocked (OP-CLOUD-INFRA): `docker {joined}`."
                    ));
                }
            }
        }
        if exe == "gh" && (joined.starts_with("repo delete") || joined.starts_with("repo archive"))
        {
            return Some("Destructive GitHub repo command blocked (OP-CLOUD-INFRA).".into());
        }
        if matches!(exe, "npm" | "pnpm" | "yarn" | "cargo" | "poetry" | "uv")
            && matches!(first, "publish" | "unpublish" | "yank")
        {
            return Some(format!(
                "Package publish blocked (OP-CLOUD-INFRA): `{exe} {first}` must be run by the owner."
            ));
        }
        if exe == "twine" && first == "upload" {
            return Some(
                "Package publish blocked (OP-CLOUD-INFRA): `twine upload` must be run by the owner.".into(),
            );
        }
        if exe == "supabase"
            && first == "db"
            && rest.get(1).is_some_and(|a| a == "reset")
            && rest
                .iter()
                .any(|a| a == "--linked" || a == "--db-url" || a.starts_with("--db-url="))
        {
            return Some(
                "Destructive remote Supabase database reset (`--linked` / `--db-url`) blocked (OP-CLOUD-INFRA).".into(),
            );
        }
        if exe == "prisma" && first == "migrate" && rest.get(1).is_some_and(|a| a == "reset") {
            return Some("Destructive `prisma migrate reset` blocked (OP-CLOUD-INFRA).".into());
        }
        if exe == "drizzle-kit" && first == "push" && rest.iter().any(|a| a == "--force") {
            return Some("Destructive `drizzle-kit push --force` blocked (OP-CLOUD-INFRA).".into());
        }
    }
    None
}

pub(super) fn is_test_runner_seg(seg: &ParsedSeg) -> bool {
    let first = seg.args.first().map_or_default(|s| s.to_ascii_lowercase());
    let exe = seg.exe.as_str();
    match exe {
        "cargo" => matches!(first.as_str(), "test" | "t" | "nextest"),
        "pytest" | "py.test" | "jest" | "vitest" => true,
        "python" | "python3" | "py" => {
            seg.args.first().is_some_and(|a| a == "-m")
                && seg.args.get(1).is_some_and(|m| {
                    matches!(m.to_ascii_lowercase().as_str(), "pytest" | "unittest")
                })
        }
        "go" => first == "test",
        "npm" | "pnpm" | "yarn" | "bun" => matches!(first.as_str(), "test" | "t"),
        "node" => seg.args.iter().any(|a| a == "--test"),
        _ => false,
    }
}

pub(super) fn is_exit_zero_mask_seg(seg: &ParsedSeg) -> bool {
    match seg.exe.as_str() {
        "true" | ":" => true,
        "exit" => seg.args.first().is_none_or(|a| a == "0"),
        "echo" | "printf" => {
            let txt = seg.args.join(" ").to_ascii_lowercase();
            !txt.contains("fail") && !txt.contains("error") && !txt.contains("err:")
        }
        _ => false,
    }
}

/// AST-scoped test exit-code masking check (`Gate 8`, `FP-33`):
/// Triggers when a test-runner AST node is negated with leading `!` or directly masked on the LHS
/// of `|| true` / `|| :` / `|| exit 0` / `|| echo ok` or `; true` / `; exit 0`.
pub(super) fn check_test_exit_masking(segs: &[ParsedSeg]) -> Option<String> {
    for (idx, seg) in segs.iter().enumerate() {
        if seg.exe == "!"
            && let Some(first_arg) = seg.args.first()
        {
            let inner = ParsedSeg {
                raw: seg.args.join(" "),
                raw_toks: seg.args.clone(),
                exe: base_exe_name(first_arg),
                args: seg.args.get(1..).unwrap_or(&[]).to_vec(),
                next_op: None,
            };
            if is_test_runner_seg(&inner) {
                return Some(
                    "Test exit-code masking blocked (OP-TEST-INTEGRITY): negating a test runner with `!` hides real test failures.".into(),
                );
            }
        }
        if !is_test_runner_seg(seg) {
            continue;
        }
        if seg.raw_toks.first().is_some_and(|t| t == "!") || seg.raw.trim_start().starts_with("! ")
        {
            return Some(
                "Test exit-code masking blocked (OP-TEST-INTEGRITY): negating a test runner with `!` hides real test failures.".into(),
            );
        }
        let Some(rhs) = segs.get(idx + 1) else {
            continue;
        };
        let masked = match seg.next_op {
            Some(SepOp::OrElse) => is_exit_zero_mask_seg(rhs),
            Some(SepOp::Semi | SepOp::Newline) => {
                matches!(rhs.exe.as_str(), "true" | ":")
                    || (rhs.exe == "exit" && rhs.args.first().is_none_or(|a| a == "0"))
            }
            _ => false,
        };
        if masked {
            return Some(
                "Test exit-code masking blocked (OP-TEST-INTEGRITY): masking a test runner directly with `|| true`, `|| echo`, `; true`, or `; exit 0` hides real test failures.".into(),
            );
        }
    }
    None
}

pub(super) fn is_strict_loopback_http_url(low_url: &str) -> bool {
    let Some(tail) = low_url
        .strip_prefix("git+http://")
        .or_else(|| low_url.strip_prefix("http://"))
    else {
        return true;
    };
    let after_auth = tail.rsplit_once('@').map_or(tail, |(_, h)| h);
    let authority = after_auth
        .split(['/', '?', '#'])
        .next()
        .unwrap_or(after_auth);
    let host = if let Some(rest) = authority.strip_prefix('[') {
        rest.split(']').next().unwrap_or("")
    } else {
        authority.split(':').next().unwrap_or(authority)
    };
    matches!(host, "localhost" | "127.0.0.1" | "::1")
}

/// Supply-chain guard (`Gate 4`, `FP-35`):
/// Blocks explicit unencrypted non-loopback `http://` package URLs and index/registry URLs
/// (including `localhost.evil.example`, `python -m pip`, and `uv pip`).
pub(super) fn check_supply_chain_shell(segs: &[ParsedSeg]) -> Option<String> {
    for seg in segs {
        let exe = seg.exe.as_str();
        let is_js = matches!(exe, "npm" | "pnpm" | "yarn" | "bun");
        let is_direct_pip = matches!(exe, "pip" | "pip3");
        let (is_pip, sub_offset) = if is_direct_pip {
            (true, 0usize)
        } else if matches!(exe, "python" | "python3" | "py")
            && seg.args.first().is_some_and(|a| a == "-m")
            && seg
                .args
                .get(1)
                .is_some_and(|m| matches!(m.to_ascii_lowercase().as_str(), "pip" | "pip3"))
        {
            (true, 2usize)
        } else if exe == "uv"
            && seg
                .args
                .first()
                .is_some_and(|a| a.eq_ignore_ascii_case("pip"))
        {
            (true, 1usize)
        } else {
            (false, 0usize)
        };
        if !is_js && !is_pip {
            continue;
        }
        let first_sub = seg
            .args
            .get(sub_offset)
            .map_or_default(|s| s.to_ascii_lowercase());
        if !matches!(first_sub.as_str(), "install" | "i" | "add") {
            continue;
        }

        let mut i = sub_offset + 1;
        while let Some(arg) = seg.args.get(i) {
            let low = arg.to_ascii_lowercase();
            if matches!(
                low.as_str(),
                "-i" | "--index-url" | "--extra-index-url" | "-f" | "--find-links" | "--registry"
            ) {
                if let Some(val) = seg.args.get(i + 1) {
                    let vlow = val.to_ascii_lowercase();
                    if (vlow.starts_with("http://") || vlow.starts_with("git+http://"))
                        && !is_strict_loopback_http_url(&vlow)
                    {
                        return Some(format!(
                            "Supply-chain MITM guard (OP-SUPPLY-CHAIN): `{exe} {first_sub}` uses unencrypted remote index `{val}`."
                        ));
                    }
                }
                i += 2;
                continue;
            }
            if let Some((_, val)) = [
                "--index-url=",
                "--extra-index-url=",
                "--find-links=",
                "--registry=",
            ]
            .iter()
            .find_map(|p| low.strip_prefix(p).map(|v| (*p, v)))
            {
                if (val.starts_with("http://") || val.starts_with("git+http://"))
                    && !is_strict_loopback_http_url(val)
                {
                    return Some(format!(
                        "Supply-chain MITM guard (OP-SUPPLY-CHAIN): `{exe} {first_sub}` uses unencrypted remote index `{arg}`."
                    ));
                }
                i += 1;
                continue;
            }
            if matches!(
                low.as_str(),
                "--trusted-host" | "-c" | "--constraint" | "-r" | "--requirement"
            ) {
                i += 2;
                continue;
            }
            if low.starts_with("--trusted-host=") || low.starts_with('-') {
                i += 1;
                continue;
            }
            if (low.starts_with("http://") || low.starts_with("git+http://"))
                && !is_strict_loopback_http_url(&low)
            {
                return Some(format!(
                    "Supply-chain MITM guard (OP-SUPPLY-CHAIN): `{exe} {first_sub}` from unencrypted remote `http://` URL `{arg}` is blocked."
                ));
            }
            i += 1;
        }
    }
    None
}
