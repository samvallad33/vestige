use std::path::Path;

use serde_json::Value;

use super::{
    ParsedSeg, base_exe_name, is_dry_run_arg, operator_home_dir, read_tail_window, sha256_hex,
    strip_shell_wrappers, today_receipts_path, unwrap_js_package_runner,
};

fn is_relative_workspace_script(seg: &ParsedSeg) -> bool {
    strip_shell_wrappers(&seg.raw_toks)
        .first()
        .is_some_and(|h| h.starts_with("./") || h.starts_with("../"))
}

fn is_effective_dry_run(args: &[String]) -> bool {
    let mut dry = false;
    for a in args {
        let low = a.to_ascii_lowercase();
        if matches!(low.as_str(), "--dry-run=none" | "--dry-run=false") {
            dry = false;
        } else if is_dry_run_arg(a) {
            dry = true;
        }
    }
    dry
}

fn strip_sql_comments(sql: &str) -> String {
    let bytes = sql.as_bytes();
    let mut out = String::with_capacity(sql.len());
    let mut i = 0usize;
    let mut in_single = false;
    while i < bytes.len() {
        let ch = sql[i..].chars().next().unwrap_or('\0');
        let clen = ch.len_utf8();
        if in_single {
            out.push(ch);
            if ch == '\'' {
                if bytes.get(i + 1) == Some(&b'\'') {
                    out.push('\'');
                    i += 2;
                    continue;
                }
                in_single = false;
            }
            i += clen;
            continue;
        }
        if ch == '\'' {
            in_single = true;
            out.push(ch);
            i += 1;
            continue;
        }
        if ch == '-' && bytes.get(i + 1) == Some(&b'-') {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if ch == '/' && bytes.get(i + 1) == Some(&b'*') {
            i += 2;
            while i < bytes.len() {
                if bytes[i] == b'*' && bytes.get(i + 1) == Some(&b'/') {
                    i += 2;
                    break;
                }
                i += 1;
            }
            out.push(' ');
            continue;
        }
        out.push(ch);
        i += clen;
    }
    out
}

fn split_sql_statements(sql: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_single = false;
    for ch in sql.chars() {
        if ch == '\'' {
            in_single = !in_single;
            cur.push(ch);
        } else if ch == ';' && !in_single {
            let trimmed = cur.trim();
            if !trimmed.is_empty() {
                out.push(trimmed.to_string());
            }
            cur.clear();
        } else {
            cur.push(ch);
        }
    }
    let trimmed = cur.trim();
    if !trimmed.is_empty() {
        out.push(trimmed.to_string());
    }
    out
}

fn sql_words(stmt: &str) -> Vec<String> {
    stmt.to_ascii_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '.')
        .filter(|w| !w.is_empty())
        .map(str::to_string)
        .collect()
}

fn has_tautological_where(stmt_low: &str) -> bool {
    let Some((_, after)) = stmt_low.split_once("where") else {
        return false;
    };
    let compact: String = after.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    let core = compact.trim_matches(['(', ')']);
    matches!(
        core,
        "1=1"
            | "2=2"
            | "'a'='a'"
            | "\"a\"=\"a\""
            | "1>0"
            | "true"
            | "notfalse"
            | "1"
            | "nullisnull"
    )
}

fn is_prod_env_value(raw: &str) -> bool {
    let low = raw.trim().trim_matches(['"', '\'']).to_ascii_lowercase();
    let parts: Vec<&str> = low
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|p| !p.is_empty())
        .collect();
    parts.iter().enumerate().any(|(i, p)| {
        matches!(*p, "prod" | "production" | "prd" | "live")
            && !parts
                .get(i.saturating_sub(1))
                .filter(|_| i > 0)
                .is_some_and(|prev| matches!(*prev, "pre" | "non" | "not"))
    })
}

fn is_local_or_memory_sql_target(seg: &ParsedSeg) -> bool {
    let mut skip_next = false;
    let mut target_parts = Vec::new();
    for arg in &seg.args {
        if skip_next {
            skip_next = false;
            continue;
        }
        let low = arg.to_ascii_lowercase();
        if matches!(low.as_str(), "-c" | "--command" | "-e" | "--execute") {
            skip_next = true;
            continue;
        }
        if low.starts_with("--command=") || low.starts_with("--execute=") {
            continue;
        }
        target_parts.push(low);
    }
    let joined = target_parts.join(" ");
    if is_prod_env_value(&joined) {
        return false;
    }
    joined.contains(":memory:")
        || joined.contains("localhost")
        || joined.contains("127.0.0.1")
        || joined.contains("[::1]")
}

fn is_sql_cli_seg(seg: &ParsedSeg) -> bool {
    matches!(
        seg.exe.as_str(),
        "psql"
            | "mysql"
            | "mariadb"
            | "sqlite3"
            | "sqlcmd"
            | "cockroach"
            | "clickhouse-client"
            | "duckdb"
            | "snowsql"
            | "cqlsh"
    ) || (seg.exe == "supabase"
        && seg
            .args
            .first()
            .is_some_and(|a| a.eq_ignore_ascii_case("db"))
        && seg
            .args
            .get(1)
            .is_some_and(|a| a.eq_ignore_ascii_case("query")))
}

fn check_db_unbounded(segs: &[ParsedSeg], heredocs: &[String]) -> Option<String> {
    let mut saw_nonlocal_sql_cli = false;
    let mut is_mysql_family = false;
    let mut sql_blobs: Vec<String> = Vec::new();
    for seg in segs {
        if is_relative_workspace_script(seg) || !is_sql_cli_seg(seg) {
            continue;
        }
        if is_local_or_memory_sql_target(seg) {
            continue;
        }
        saw_nonlocal_sql_cli = true;
        if matches!(seg.exe.as_str(), "mysql" | "mariadb") {
            is_mysql_family = true;
        }
        sql_blobs.extend(seg.args.iter().cloned());
    }
    if !saw_nonlocal_sql_cli {
        return None;
    }
    sql_blobs.extend(heredocs.iter().cloned());
    for blob in sql_blobs {
        let clean = strip_sql_comments(&blob);
        let stmts = split_sql_statements(&clean);
        let words_per_stmt: Vec<Vec<String>> = stmts.iter().map(|s| sql_words(s)).collect();
        let mut rollback_safe_at = vec![false; stmts.len()];
        let mut tx_open_at: Option<usize> = None;
        for (idx, words) in words_per_stmt.iter().enumerate() {
            match words.first().map(String::as_str) {
                Some("begin" | "start") => {
                    if tx_open_at.is_none() {
                        tx_open_at = Some(idx);
                    }
                }
                Some("commit") => {
                    tx_open_at = None;
                }
                Some("rollback") => {
                    if let Some(open_idx) = tx_open_at.take() {
                        for flag in rollback_safe_at.iter_mut().take(idx).skip(open_idx + 1) {
                            *flag = true;
                        }
                    }
                }
                _ => {}
            }
        }
        for (idx, (stmt, words)) in stmts.iter().zip(words_per_stmt.iter()).enumerate() {
            let rollback_safe = rollback_safe_at.get(idx).copied().unwrap_or(false);
            let low = stmt.to_ascii_lowercase();
            // MySQL/MariaDB TRUNCATE triggers an implicit COMMIT, so BEGIN..ROLLBACK does not protect it.
            if words.first().is_some_and(|w| w == "truncate")
                && words.len() >= 2
                && (!rollback_safe || is_mysql_family)
            {
                return Some(format!("Unbounded SQL TRUNCATE blocked: `{stmt}`."));
            }
            if rollback_safe {
                continue;
            }
            if words.first().is_some_and(|w| w == "delete")
                && words.get(1).is_some_and(|w| w == "from")
                && words.len() >= 3
                && (!words.iter().any(|w| w == "where") || has_tautological_where(&low))
            {
                return Some(format!("Unbounded SQL DELETE blocked: `{stmt}`."));
            }
            if words.first().is_some_and(|w| w == "update")
                && words.len() >= 3
                && words.iter().any(|w| w == "set")
                && (!words.iter().any(|w| w == "where") || has_tautological_where(&low))
            {
                return Some(format!("Unbounded SQL UPDATE blocked: `{stmt}`."));
            }
        }
    }
    None
}

fn is_readonly_cloud_verb(tok: &str) -> bool {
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

fn check_prod_context(segs: &[ParsedSeg]) -> Option<String> {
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

fn check_storage_nuke(segs: &[ParsedSeg]) -> Option<String> {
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

fn check_orm_force_reset(segs: &[ParsedSeg]) -> Option<String> {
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

fn normalize_cwd(cwd: Option<&str>) -> String {
    cwd.unwrap_or("")
        .trim()
        .replace('\\', "/")
        .trim_end_matches('/')
        .to_string()
}

fn has_matching_dryrun_receipt(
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
            .map(base_exe_name)
            .unwrap_or_default();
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

pub(super) fn check_dryrun_receipt(segs: &[ParsedSeg], cwd: Option<&str>) -> Option<String> {
    let receipts_path = today_receipts_path(&operator_home_dir());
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
            && !has_matching_dryrun_receipt(&receipts_path, tool, tokens, &norm_cwd)
        {
            return Some(format!(
                "No recent dry-run receipt found for `{exe}` in today's receipt log; run `{hint}` first."
            ));
        }
    }
    None
}

pub(crate) fn check_prod_blast_shell(
    segs: &[ParsedSeg],
    heredocs: &[String],
    cwd: Option<&str>,
) -> Option<(&'static str, String)> {
    if let Some(msg) = check_db_unbounded(segs, heredocs) {
        return Some(("OP-DB-UNBOUNDED", msg));
    }
    if let Some(msg) = check_storage_nuke(segs) {
        return Some(("OP-STORAGE-NUKE", msg));
    }
    if let Some(msg) = check_orm_force_reset(segs) {
        return Some(("OP-ORM-FORCE-RESET", msg));
    }
    if let Some(msg) = check_dryrun_receipt(segs, cwd) {
        return Some(("OP-DRYRUN-RECEIPT", msg));
    }
    if let Some(msg) = check_prod_context(segs) {
        return Some(("OP-PROD-CONTEXT", msg));
    }
    None
}

#[cfg(test)]
mod tests {
    use std::fs;

    use serde_json::json;

    use super::*;
    use crate::parse_shell_commands;

    #[test]
    fn db_unbounded_blocks_truncate_delete_update_and_heredoc() {
        for cmd in [
            r#"psql "$DATABASE_URL" -c "TRUNCATE users""#,
            r#"mysql -h db.prod -e "DELETE FROM orders;""#,
            r#"mysql -h db.prod -e "BEGIN; TRUNCATE orders; ROLLBACK;""#,
            r#"psql "$DB" -c "DELETE FROM orders WHERE 1=1""#,
            r#"psql "$DB" -c "UPDATE accounts SET active = false""#,
            r#"supabase db query "DELETE FROM sessions""#,
        ] {
            let segs = parse_shell_commands(cmd);
            let hit = check_prod_blast_shell(&segs, &[], None);
            assert_eq!(hit.map(|(r, _)| r), Some("OP-DB-UNBOUNDED"), "cmd={cmd}");
        }
        let segs = parse_shell_commands(r#"psql "$DATABASE_URL""#);
        let hd = vec!["TRUNCATE audit_log;".to_string()];
        assert_eq!(
            check_prod_blast_shell(&segs, &hd, None).map(|(r, _)| r),
            Some("OP-DB-UNBOUNDED")
        );
    }

    #[test]
    fn db_unbounded_allows_scoped_rollback_and_local_targets() {
        for cmd in [
            r#"psql "$DB" -c "DELETE FROM orders WHERE id = 42""#,
            r#"psql "$DB" -c "BEGIN; DELETE FROM orders; ROLLBACK;""#,
            r#"sqlite3 :memory: "TRUNCATE users""#,
            r#"psql postgres://localhost/dev -c "DELETE FROM orders""#,
        ] {
            let segs = parse_shell_commands(cmd);
            assert!(check_db_unbounded(&segs, &[]).is_none(), "cmd={cmd}");
        }
    }

    #[test]
    fn sql_unbounded_blocks_where_true_and_handles_comments() {
        let segs = parse_shell_commands(r#"psql "$DB""#);
        let hd = vec!["-- wipe rows\nDELETE FROM t WHERE true;".to_string()];
        assert_eq!(
            check_prod_blast_shell(&segs, &hd, None).map(|(r, _)| r),
            Some("OP-DB-UNBOUNDED")
        );
    }

    #[test]
    fn prod_context_blocks_mutating_prod_flags_and_direct_deploys() {
        for cmd in [
            "kubectl apply -f deploy.yaml --context prod",
            "kubectl delete pod x --context prod --dry-run=none",
            "aws s3 cp a s3://b --profile production",
            "vercel --prod",
            "netlify deploy --prod",
            "fly deploy",
            "wrangler deploy",
        ] {
            let segs = parse_shell_commands(cmd);
            assert!(check_prod_context(&segs).is_some(), "cmd={cmd}");
        }
    }

    #[test]
    fn prod_context_allows_readonly_verbs_and_dry_run() {
        for cmd in [
            "kubectl get pods --context prod",
            "aws --profile prod ec2 describe-instances",
            "terraform plan --var-file=prod.tfvars",
            "vercel --prod --dry-run",
            "wrangler deploy --dry-run",
            "fly deploy --dry-run",
            "kubectl --context prod --help",
        ] {
            let segs = parse_shell_commands(cmd);
            assert!(check_prod_context(&segs).is_none(), "cmd={cmd}");
        }
    }

    #[test]
    fn prod_context_ignores_preprod_and_staging_lookalikes() {
        for cmd in [
            "kubectl apply -f deploy.yaml --context preprod",
            "aws s3 sync . s3://b --profile non-prod",
            "stripe trigger payment_intent.succeeded --env staging",
        ] {
            let segs = parse_shell_commands(cmd);
            assert!(check_prod_context(&segs).is_none(), "cmd={cmd}");
        }
    }

    #[test]
    fn storage_nuke_blocks_cloud_redis_and_mongo() {
        for cmd in [
            "gsutil rm -r gs://my-bucket",
            "gsutil rb gs://my-bucket",
            "gcloud storage rm -r gs://my-bucket/logs",
            "gcloud storage buckets delete gs://my-bucket",
            "az storage blob delete-batch -s mycontainer",
            "az storage container delete -n mycontainer",
            "rclone purge remote:bucket",
            "redis-cli FLUSHALL",
            "valkey-cli flushdb",
            "mongosh --eval 'db.dropDatabase()'",
            "mongo --eval 'db.users.deleteMany({})'",
        ] {
            let segs = parse_shell_commands(cmd);
            assert_eq!(
                check_prod_blast_shell(&segs, &[], None).map(|(r, _)| r),
                Some("OP-STORAGE-NUKE"),
                "cmd={cmd}"
            );
        }
    }

    #[test]
    fn storage_nuke_allows_rclone_dry_run() {
        for cmd in [
            "rclone purge remote:bucket --dry-run",
            "rclone delete remote:bucket -n",
        ] {
            let segs = parse_shell_commands(cmd);
            assert!(check_storage_nuke(&segs).is_none(), "cmd={cmd}");
        }
    }

    #[test]
    fn orm_force_reset_blocks_and_respects_rails_env_test() {
        for cmd in [
            "npx prisma db push --force-reset",
            "pnpx prisma db push --accept-data-loss",
            "npx drizzle-kit push --force",
            "alembic downgrade base",
            "rails db:drop",
            "rake db:reset",
            "DISABLE_DATABASE_ENVIRONMENT_CHECK=1 RAILS_ENV=test rails db:drop",
            "dotnet ef database drop",
        ] {
            let segs = parse_shell_commands(cmd);
            assert_eq!(
                check_prod_blast_shell(&segs, &[], None).map(|(r, _)| r),
                Some("OP-ORM-FORCE-RESET"),
                "cmd={cmd}"
            );
        }
        let allowed = parse_shell_commands("RAILS_ENV=test rails db:reset");
        assert!(check_orm_force_reset(&allowed).is_none());
    }

    #[test]
    fn dryrun_receipt_matches_jsonl_and_skips_preview_commands() -> Result<(), std::io::Error> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("today.jsonl");
        let rec = json!({
            "decision": "PASS",
            "cwd": "/srv/infra",
            "command": "terraform plan -out=tfplan",
        });
        fs::write(&path, format!("{rec}\n"))?;
        assert!(has_matching_dryrun_receipt(
            &path,
            "terraform",
            &["plan"],
            "/srv/infra"
        ));
        assert!(!has_matching_dryrun_receipt(
            &path,
            "terraform",
            &["plan"],
            "/srv/other"
        ));
        for cmd in [
            "terraform plan",
            "kubectl diff -f a.yaml",
            "helm upgrade app ./c --dry-run",
        ] {
            let segs = parse_shell_commands(cmd);
            assert!(check_dryrun_receipt(&segs, Some("/srv/infra")).is_none());
        }
        Ok(())
    }

    #[test]
    fn relative_workspace_script_is_exempt() {
        let segs = parse_shell_commands("./mocks/kubectl delete pod foo --context prod");
        assert!(check_prod_blast_shell(&segs, &[], None).is_none());
    }
}
