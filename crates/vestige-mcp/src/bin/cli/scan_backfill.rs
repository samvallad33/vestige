use super::{
    Context, Utc, Value, cli_data_dir, credential_findings, current_thread_rt, is_strata, jarr,
    json, jstr, open_storage, open_storage_readonly, print_json, take_cli_lock,
};

pub(super) fn run_scan_secrets(
    include_suspected: bool,
    json_output: bool,
    limit: Option<usize>,
) -> anyhow::Result<()> {
    let storage = open_storage_readonly()?;
    let mut scanned = 0_usize;
    let mut hits = Vec::new();

    let hit_json = |id: &str,
                    kind: &str,
                    retired: bool,
                    created_at: chrono::DateTime<Utc>,
                    findings: Vec<vestige_core::SecretFinding>| {
        json!({
            "nodeId": id,
            "recordKind": kind,
            "retired": retired,
            "createdAt": created_at.to_rfc3339(),
            "findings": findings.into_iter().map(|f| json!({
                "kind": f.kind.as_str(),
                "confidence": f.confidence.to_string(),
                "fingerprint": f.fingerprint,
            })).collect::<Vec<_>>(),
        })
    };

    if let Some(records) = vestige_mcp::strata_memory::secret_audit_records(storage.as_ref()) {
        for record in records {
            scanned += 1;
            let findings =
                credential_findings(record.texts.iter().map(String::as_str), include_suspected);
            if findings.is_empty() {
                continue;
            }
            let kind = match record.kind {
                vestige_mcp::strata_memory::AuditKind::Memory => "memory",
                vestige_mcp::strata_memory::AuditKind::Intention => "intention",
            };
            hits.push(hit_json(
                &record.id,
                kind,
                record.retired,
                record.created_at,
                findings,
            ));
            if limit.is_some_and(|max| hits.len() >= max) {
                break;
            }
        }
    } else {
        let mut offset = 0_i32;
        'pages: loop {
            let nodes = storage.get_all_nodes(100, offset)?;
            if nodes.is_empty() {
                break;
            }
            offset += i32::try_from(nodes.len()).unwrap_or(i32::MAX);
            for node in nodes {
                scanned += 1;
                let mut texts: Vec<&str> = vec![node.content.as_str()];
                texts.extend(node.source.as_deref());
                texts.extend(node.tags.iter().map(String::as_str));
                if let Some(env) = node.source_envelope.as_ref() {
                    texts.extend(
                        [
                            env.source_url.as_deref(),
                            env.source_project.as_deref(),
                            env.source_type.as_deref(),
                            env.source_author.as_deref(),
                        ]
                        .into_iter()
                        .flatten(),
                    );
                }
                let findings = credential_findings(texts, include_suspected);
                if !findings.is_empty() {
                    hits.push(hit_json(
                        &node.id,
                        "memory",
                        false,
                        node.created_at,
                        findings,
                    ));
                    if limit.is_some_and(|max| hits.len() >= max) {
                        break 'pages;
                    }
                }
            }
        }
    }

    if json_output {
        return print_json(&json!({
            "scanned": scanned,
            "hits": hits,
            "truncated": limit.is_some_and(|max| hits.len() >= max),
        }));
    }
    if hits.is_empty() {
        println!("No potential credentials found across {scanned} records.");
    } else {
        println!(
            "Potential credentials found in {} of {scanned} scanned records:",
            hits.len()
        );
        for hit in &hits {
            let node_id = jstr(hit, "nodeId", "unknown");
            let note = match (
                hit.get("recordKind").and_then(Value::as_str),
                hit.get("retired").and_then(Value::as_bool),
            ) {
                (Some("intention"), _) => " | intention",
                (_, Some(true)) => " | suppressed or retired",
                _ => "",
            };
            for finding in jarr(hit, "findings") {
                println!(
                    "{node_id} | {} | {} | {}{note}",
                    jstr(finding, "kind", "unknown"),
                    jstr(finding, "confidence", "unknown"),
                    jstr(finding, "fingerprint", "unknown"),
                );
            }
        }
        println!(
            "{}",
            if is_strata(&storage) {
                "Rotate live credentials. On a Strata log the memory's bytes stay in the append-only log (and in every backup of it): suppress hides it from reads, and erasure is withheld in 4.0, so treat these credentials as exposed."
            } else {
                "Rotate live credentials, then remove or replace affected memories manually."
            }
        );
    }
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    clippy::needless_pass_by_value,
    reason = "CLI backfill handler maps flat clap subcommand flags cleanly"
)]
pub(super) fn run_backfill(
    trigger: Option<String>,
    receipt: Option<String>,
    failure_id: Option<String>,
    manual: bool,
    lookback_days: i64,
    dry_run: bool,
    scope: String,
    json_out: bool,
) -> anyhow::Result<()> {
    let mut args = json!({"scope": scope, "manual": manual, "lookback_days": lookback_days, "dry_run": dry_run});
    match trigger.as_deref() {
        Some("undo") => {
            anyhow::ensure!(failure_id.is_none(), "undo cannot take --failure-id");
            let receipt_id = receipt.context("backfill undo requires a receipt id")?;
            if let Some(obj) = args.as_object_mut() {
                obj.insert("action".to_string(), "undo".into());
                obj.insert("receipt_id".to_string(), receipt_id.into());
            }
        }
        Some("receipts") => {
            anyhow::ensure!(
                receipt.is_none() && failure_id.is_none(),
                "receipts takes no memory or receipt id"
            );
            if let Some(obj) = args.as_object_mut() {
                obj.insert("action".to_string(), "receipts".into());
            }
        }
        _ => {
            anyhow::ensure!(
                receipt.is_none(),
                "unexpected second argument; use backfill undo <receipt_id>"
            );
            if let (Some(a), Some(b)) = (&trigger, &failure_id) {
                anyhow::ensure!(a == b, "trigger and --failure-id disagree");
            }
            let trig = trigger
                .or(failure_id)
                .context("backfill requires an explicit trigger memory id")?;
            if let Some(obj) = args.as_object_mut() {
                obj.insert("trigger_id".to_string(), trig.into());
            }
        }
    }
    let dir = cli_data_dir()?;
    let rt = current_thread_rt()?;
    let result = if take_cli_lock(&dir)? {
        rt.block_on(vestige_mcp::tools::backfill::execute(
            &open_storage()?,
            Some(args),
        ))
        .map_err(anyhow::Error::msg)?
    } else {
        rt.block_on(vestige_mcp::attach::call_tool(&dir, "backfill", args))?
    };
    if !json_out {
        println!(
            "Retroactive Salience Backfill — exact shared entities; salience, not causal proof"
        );
    }
    print_json(&result)
}
