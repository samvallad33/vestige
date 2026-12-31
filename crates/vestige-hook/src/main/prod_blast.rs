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
            while bytes.get(i).is_some_and(|&c| c != b'\n') {
                i += 1;
            }
            continue;
        }
        if ch == '/' && bytes.get(i + 1) == Some(&b'*') {
            i += 2;
            while i < bytes.len() {
                if bytes.get(i) == Some(&b'*') && bytes.get(i + 1) == Some(&b'/') {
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

fn looks_like_sql_statement(low: &str) -> bool {
    let trimmed = low.trim_start();
    [
        "select ",
        "delete ",
        "update ",
        "insert ",
        "drop ",
        "truncate ",
        "alter ",
        "create ",
        "replace ",
        "merge ",
        "begin",
        "commit",
        "pragma ",
    ]
    .iter()
    .any(|kw| trimmed.starts_with(kw))
        || trimmed.contains(" where ")
        || trimmed.contains(" from ")
        || trimmed.contains("--")
        || trimmed.contains("/*")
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
        if looks_like_sql_statement(&low) {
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

#[path = "prod_blast/cloud_and_dryrun.rs"]
mod cloud_and_dryrun;
#[cfg(test)]
use cloud_and_dryrun::has_matching_dryrun_receipt;
use cloud_and_dryrun::{
    check_dryrun_receipt_at, check_orm_force_reset, check_prod_context, check_storage_nuke,
};

pub(super) fn check_dryrun_receipt(segs: &[ParsedSeg], cwd: Option<&str>) -> Option<String> {
    let receipts_path = today_receipts_path(&operator_home_dir());
    check_dryrun_receipt_at(&receipts_path, segs, cwd)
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
