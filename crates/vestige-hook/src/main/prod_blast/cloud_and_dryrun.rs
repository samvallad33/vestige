use super::{
    ParsedSeg, Path, Value, base_exe_name, is_effective_dry_run, is_prod_env_value,
    is_relative_workspace_script, read_tail_window, sha256_hex, unwrap_js_package_runner,
};

pub(super) fn is_readonly_cloud_verb(tok: &str) -> bool {
    matches!(
        tok,
        "get"
            | "list"
            | "ls"
            | "describe"
            | "logs"
            | "status"
            | "ps"
            | "whoami"
            | "diff"
            | "plan"
            | "version"
            | "help"
            | "--help"
            | "-h"
            | "--version"
    ) || tok.starts_with("describe-")
        || tok.starts_with("list-")
        || tok.starts_with("get-")
}

pub(super) fn check_prod_context(segs: &[ParsedSeg]) -> Option<String> {
    for seg in segs {
        if is_relative_workspace_script(seg) || is_effective_dry_run(&seg.args) {
            continue;
        }
        let (raw_exe, raw_args) = unwrap_js_package_runner(seg);
        let exe_owned = base_exe_name(raw_exe);
        let exe = exe_owned.as_str();
        if !matches!(
            exe,
            "aws"
                | "gcloud"
                | "az"
                | "kubectl"
                | "helm"
                | "fly"
                | "flyctl"
                | "vercel"
                | "netlify"
                | "wrangler"
                | "railway"
                | "terraform"
                | "tofu"
                | "stripe"
        ) {
            continue;
        }
        let mut prod_flag_hit: Option<String> = None;
        let mut positionals: Vec<String> = Vec::new();
        let mut has_prod_switch = false;
        let mut idx = 0usize;
        while let Some(arg) = raw_args.get(idx) {
            let low = arg.to_ascii_lowercase();
            if matches!(low.as_str(), "--help" | "-h" | "--version") {
                positionals.clear();
                positionals.push(low);
                break;
            }
            if low == "--prod" {
                has_prod_switch = true;
                idx += 1;
                continue;
            }
            if matches!(
                low.as_str(),
                "--env" | "--profile" | "--context" | "--stage" | "--environment" | "-e"
            ) {
                if let Some(val) = raw_args.get(idx + 1)
                    && is_prod_env_value(val)
                {
                    prod_flag_hit = Some(format!("{arg} {val}"));
                }
                idx += 2;
                continue;
            }
            if let Some((_, val)) = [
                "--env=",
                "--profile=",
                "--context=",
                "--stage=",
                "--environment=",
                "-e=",
            ]
            .iter()
            .find_map(|p| low.strip_prefix(p).map(|v| (*p, v)))
            {
                if is_prod_env_value(val) {
                    prod_flag_hit = Some(arg.clone());
                }
                idx += 1;
                continue;
            }
            if matches!(
                low.as_str(),
                "-n" | "--namespace" | "--project" | "--region" | "-chdir" | "--kubeconfig"
            ) {
                idx += 2;
                continue;
            }
            if low.starts_with('-') {
                idx += 1;
                continue;
            }
            positionals.push(low);
            idx += 1;
        }
        let verb = positionals.first().map_or("", String::as_str);
        let sub_verb = positionals.get(1).map_or("", String::as_str);
        let readonly = is_readonly_cloud_verb(verb)
            || (matches!(exe, "aws" | "gcloud" | "az" | "stripe")
                && is_readonly_cloud_verb(sub_verb));
        if readonly {
            continue;
        }
        let direct_prod_deploy = (exe == "vercel" && has_prod_switch)
            || (exe == "netlify" && verb == "deploy" && has_prod_switch)
            || (matches!(exe, "fly" | "flyctl" | "wrangler") && verb == "deploy");
        if direct_prod_deploy {
            return Some(format!(
                "Direct production deploy without `--dry-run` blocked: `{exe} {}`.",
                raw_args.join(" ")
            ));
        }
        if let Some(flag_desc) = prod_flag_hit {
            return Some(format!(
                "Mutating command targeting production context (`{flag_desc}`) blocked: `{exe}`."
            ));
        }
    }
    None
}

pub(super) fn check_storage_nuke(segs: &[ParsedSeg]) -> Option<String> {
    for seg in segs {
        if is_relative_workspace_script(seg) {
            continue;
        }
        let (raw_exe, raw_args) = unwrap_js_package_runner(seg);
        let exe_owned = base_exe_name(raw_exe);
        let exe = exe_owned.as_str();
        let low: Vec<String> = raw_args.iter().map(|s| s.to_ascii_lowercase()).collect();
        let joined = low.join(" ");
        let has_rec = low.iter().any(|a| {
            a == "--recursive"
                || (a.starts_with('-')
                    && !a.starts_with("--")
                    && a.chars().skip(1).any(|c| c == 'r'))
        });
        let has_dry = is_effective_dry_run(raw_args) || low.iter().any(|a| a == "-n");
        let hit = match exe {
            "gsutil" => {
                (low.first().is_some_and(|a| a == "rm") && has_rec)
                    || low.first().is_some_and(|a| a == "rb")
            }
            "gcloud" => {
                (joined.starts_with("storage rm") && has_rec)
                    || joined.starts_with("storage buckets delete")
            }
            "az" => {
                joined.starts_with("storage blob delete-batch")
                    || joined.starts_with("storage container delete")
            }
            "rclone" => {
                !has_dry
                    && low
                        .first()
                        .is_some_and(|a| matches!(a.as_str(), "purge" | "delete"))
            }
            "redis-cli" | "valkey-cli" => low
                .iter()
                .any(|a| matches!(a.as_str(), "flushall" | "flushdb")),
            "mongosh" | "mongo" => {
                let compact: String = raw_args
                    .join("")
                    .chars()
                    .filter(|c| !c.is_ascii_whitespace())
                    .collect();
                let clow = compact.to_ascii_lowercase();
                clow.contains("dropdatabase(") || clow.contains("deletemany({})")
            }
            _ => false,
        };
        if hit {
            return Some(format!(
                "Destructive storage/datastore wipe blocked: `{exe} {joined}`."
            ));
        }
    }
    None
}

pub(super) fn check_orm_force_reset(segs: &[ParsedSeg]) -> Option<String> {
    for seg in segs {
        if is_relative_workspace_script(seg) {
            continue;
        }
        let (raw_exe, raw_args) = unwrap_js_package_runner(seg);
        let base_owned = base_exe_name(raw_exe);
        let (exe, args) = if base_owned == "bundle"
            && raw_args.first().is_some_and(|a| a == "exec")
            && let Some(inner) = raw_args.get(1)
        {
            (inner.as_str(), raw_args.get(2..).unwrap_or(&[]))
        } else {
            (base_owned.as_str(), raw_args)
        };
        let low: Vec<String> = args.iter().map(|s| s.to_ascii_lowercase()).collect();
        let joined = low.join(" ");
        let disables_db_env_check = seg
            .raw_toks
            .iter()
            .any(|t| t.eq_ignore_ascii_case("DISABLE_DATABASE_ENVIRONMENT_CHECK=1"));
        let rails_test_env = !disables_db_env_check
            && seg
                .raw_toks
                .iter()
                .any(|t| t.eq_ignore_ascii_case("RAILS_ENV=test"));
        let hit = disables_db_env_check
            || (exe == "prisma"
                && ((joined.starts_with("db push")
                    && low
                        .iter()
                        .any(|a| matches!(a.as_str(), "--force-reset" | "--accept-data-loss")))
                    || joined.starts_with("migrate reset")))
            || (exe == "drizzle-kit"
                && joined.starts_with("push")
                && low.iter().any(|a| a == "--force"))
            || (exe == "alembic" && joined.starts_with("downgrade base"))
            || (matches!(exe, "python" | "python3" | "py")
                && joined.contains("alembic downgrade base"))
            || (matches!(exe, "rails" | "rake")
                && !rails_test_env
                && low
                    .iter()
                    .any(|a| matches!(a.as_str(), "db:drop" | "db:reset" | "db:purge")))
            || (exe == "dotnet" && joined.starts_with("ef database drop"));
        if hit {
            return Some(format!(
                "Destructive ORM reset/drop blocked: `{exe} {joined}`."
            ));
        }
    }
    None
}

pub(super) fn normalize_cwd(cwd: Option<&str>) -> String {
    cwd.unwrap_or("")
        .trim()
        .replace('\\', "/")
        .trim_end_matches('/')
        .to_string()
}

pub(super) fn has_matching_dryrun_receipt(
    receipts_path: &Path,
    tool: &str,
    preview_tokens: &[&str],
    norm_cwd: &str,
) -> bool {
    let Some((buf, _)) = read_tail_window(receipts_path, 65_536, false) else {
        return false;
    };
    let scope_hash = sha256_hex(format!("{tool}|{norm_cwd}").as_bytes());
    for line in buf.lines().rev() {
        let Ok(v) = serde_json::from_str::<Value>(line.trim()) else {
            continue;
        };
        let decision = v.get("decision").and_then(Value::as_str).unwrap_or("PASS");
        if matches!(decision, "STOP" | "DENY") {
            continue;
        }
        if !norm_cwd.is_empty() {
            let Some(rcwd) = v.get("cwd").and_then(Value::as_str) else {
                continue;
            };
            if normalize_cwd(Some(rcwd)) != norm_cwd {
                continue;
            }
        }
        let r_cmd = v
            .get("command")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        let r_cmd_low = r_cmd.to_ascii_lowercase();
        let r_head = r_cmd_low
            .split_whitespace()
            .next()
            .map_or_default(base_exe_name);
        let hay = [
            r_cmd,
            v.get("action_preview")
                .and_then(Value::as_str)
                .unwrap_or(""),
            v.get("detail").and_then(Value::as_str).unwrap_or(""),
        ]
        .join(" ")
        .to_ascii_lowercase();
        if hay.contains(&scope_hash)
            || (r_head == tool
                && !matches!(
                    r_head.as_str(),
                    "echo" | "printf" | "cat" | "read" | "rg" | "grep"
                )
                && preview_tokens.iter().any(|tok| r_cmd_low.contains(tok)))
        {
            return true;
        }
    }
    false
}

pub(super) fn check_dryrun_receipt_at(
    receipts_path: &Path,
    segs: &[ParsedSeg],
    cwd: Option<&str>,
) -> Option<String> {
    let norm_cwd = normalize_cwd(cwd);
    for seg in segs {
        if is_relative_workspace_script(seg) || is_effective_dry_run(&seg.args) {
            continue;
        }
        let (raw_exe, raw_args) = unwrap_js_package_runner(seg);
        let exe_owned = base_exe_name(raw_exe);
        let exe = exe_owned.as_str();
        let low: Vec<String> = raw_args.iter().map(|s| s.to_ascii_lowercase()).collect();
        let mut skip_flag_val = false;
        let first_pos = low.iter().find_map(|a| {
            if skip_flag_val {
                skip_flag_val = false;
                return None;
            }
            if matches!(
                a.as_str(),
                "-n" | "--namespace"
                    | "--context"
                    | "--kubeconfig"
                    | "-chdir"
                    | "--app"
                    | "--config"
            ) {
                skip_flag_val = true;
                return None;
            }
            (!a.starts_with('-')).then_some(a.as_str())
        });
        if matches!(first_pos, Some("plan" | "diff")) {
            continue;
        }
        let req: Option<(&str, &[&str], &str)> = match exe {
            "terraform" if matches!(first_pos, Some("apply" | "destroy")) => {
                Some(("terraform", &["plan"], "terraform plan"))
            }
            "kubectl" if matches!(first_pos, Some("apply" | "delete")) => {
                Some(("kubectl", &["diff", "dry-run"], "kubectl diff / --dry-run"))
            }
            "helm" if matches!(first_pos, Some("upgrade" | "uninstall")) => {
                Some(("helm", &["diff", "dry-run"], "helm diff / --dry-run"))
            }
            "vercel" if low.iter().any(|a| a == "--prod") => {
                Some(("vercel", &["dry-run", "build"], "vercel --dry-run"))
            }
            "fly" | "flyctl" if first_pos == Some("deploy") => {
                Some((exe, &["dry-run", "plan"], "fly deploy --dry-run"))
            }
            _ => None,
        };
        if let Some((tool, tokens, hint)) = req
            && !has_matching_dryrun_receipt(receipts_path, tool, tokens, &norm_cwd)
        {
            return Some(format!(
                "No recent dry-run receipt found for `{exe}` in today's receipt log; run `{hint}` first."
            ));
        }
    }
    None
}
