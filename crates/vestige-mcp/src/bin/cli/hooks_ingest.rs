use super::{
    Arc, CLI_DATA_DIR, Command, Path, PathBuf, SecretConfidence, TtyColorize, Utc, Value,
    cli_data_dir, env, fs, is_strata, jarr, json, jstr, kv, open_storage, parse_csv_tags,
    print_json, scan_secrets, served_elsewhere, take_cli_lock_arc, truncate,
};

pub(super) fn hook_repo(repo: Option<PathBuf>) -> anyhow::Result<PathBuf> {
    let dir = match repo {
        Some(p) => p,
        None => env::current_dir()?,
    };
    let out = Command::new("git")
        .arg("-C")
        .arg(&dir)
        .args(["rev-parse", "--show-toplevel"])
        .output()?;
    anyhow::ensure!(
        out.status.success(),
        "{} is not inside a git repository",
        dir.display()
    );
    Ok(PathBuf::from(String::from_utf8_lossy(&out.stdout).trim()))
}

pub(super) fn receipt_store() -> anyhow::Result<vestige_mcp::commit_receipt::ReceiptStore> {
    receipt_store_with_retry(1, std::time::Duration::ZERO)
}

pub(super) fn receipt_store_with_retry(
    attempts: usize,
    delay: std::time::Duration,
) -> anyhow::Result<vestige_mcp::commit_receipt::ReceiptStore> {
    let dir = cli_data_dir()?;
    if vestige_mcp::attach::probe_owner_blocking(&dir).is_some() {
        return Ok(vestige_mcp::commit_receipt::ReceiptStore::Owner(dir));
    }
    if CLI_DATA_DIR.get().is_none()
        && let Some(default_dir) = vestige_core::data_dir::default_data_dir()
        && default_dir != dir
        && vestige_mcp::attach::probe_owner_blocking(&default_dir).is_some()
    {
        return Ok(vestige_mcp::commit_receipt::ReceiptStore::Owner(
            default_dir,
        ));
    }
    let mut attempt = 0usize;
    loop {
        match open_storage() {
            Ok(storage) => return Ok(vestige_mcp::commit_receipt::ReceiptStore::Local(storage)),
            Err(_) if attempt + 1 < attempts => {
                attempt += 1;
                std::thread::sleep(delay);
                if vestige_mcp::attach::probe_owner_blocking(&dir).is_some() {
                    return Ok(vestige_mcp::commit_receipt::ReceiptStore::Owner(dir));
                }
            }
            Err(err) => return Err(err),
        }
    }
}

#[allow(
    clippy::unnecessary_wraps,
    reason = "matches Result<()> CLI subcommand dispatch contract"
)]
pub(super) fn run_hook_post_commit(
    repo: Option<PathBuf>,
    gate_output: Option<PathBuf>,
) -> anyhow::Result<()> {
    let result = (|| -> anyhow::Result<(String, String)> {
        let repo = hook_repo(repo)?;
        let gate = gate_output
            .or_else(|| env::var_os("VESTIGE_GATE_OUTPUT_FILE").map(PathBuf::from))
            .and_then(|p| fs::read_to_string(p).ok());
        let (facts, id) =
            vestige_mcp::commit_receipt::post_commit(&receipt_store()?, &repo, gate.as_deref())
                .map_err(|e| anyhow::anyhow!(e))?;
        Ok((facts.sha, id))
    })();
    match result {
        Ok((sha, id)) => eprintln!("vestige: commit receipt {id} for commit:{sha}"),
        Err(err) => eprintln!("vestige post-commit: no receipt written: {err}"),
    }
    Ok(())
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
pub(super) fn run_hook_pre_commit(
    repo: Option<PathBuf>,
    stop_window: String,
) -> anyhow::Result<()> {
    let repo = hook_repo(repo)?;
    let store = receipt_store_with_retry(5, std::time::Duration::from_millis(50)).ok();
    let problems = vestige_mcp::commit_receipt::pre_commit(
        store.as_ref(),
        &cli_data_dir()?,
        &repo,
        &stop_window,
    );
    if problems.is_empty() {
        return Ok(());
    }
    eprintln!("vestige pre-commit: commit refused");
    for p in &problems {
        eprintln!("  - {p}");
    }
    std::process::exit(1);
}

pub(super) fn run_hook_commit_msg(file: &Path) {
    let problems = vestige_mcp::commit_receipt::commit_msg_problems(file);
    if !problems.is_empty() {
        eprintln!("vestige commit-msg: commit refused");
        for p in &problems {
            eprintln!("  - {p}");
        }
        std::process::exit(1);
    }
}

#[allow(
    clippy::too_many_arguments,
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives parsed clap options directly"
)]
pub(super) fn run_init(
    git_hooks: bool,
    repo: Option<PathBuf>,
    force: bool,
    runtime: Option<String>,
    guard: bool,
    dry_run: bool,
    wrap_mcp: bool,
    uninstall: bool,
    home: Option<PathBuf>,
    json_out: bool,
) -> anyhow::Result<()> {
    if git_hooks {
        let repo = hook_repo(repo)?;
        if uninstall {
            let report = vestige_mcp::tools::distribution::run_clean_uninstall(
                &cli_data_dir()?,
                Some(&repo),
                dry_run,
            )
            .map_err(|e| anyhow::anyhow!(e))?;
            for item in &report.removed_items {
                println!("removed: {item}");
            }
        } else {
            let install_dd = cli_data_dir()?;
            for line in vestige_mcp::commit_receipt::install_git_hooks_for_data_dir(
                &repo,
                &env::current_exe()?,
                Some(&install_dd),
                force,
            )
            .map_err(|e| anyhow::anyhow!(e))?
            {
                println!("{line}");
            }
            if let Ok(proto) = vestige_mcp::tools::distribution::install_git_protocol_wiring(&repo)
            {
                println!(
                    "git protocol wired: notes_fetch={} vblame={} bisect_prove={} merge_driver={} monorepo_scopes={}",
                    proto.notes_fetch_configured,
                    proto.vblame_alias_configured,
                    proto.bisect_prove_alias_configured,
                    proto.merge_driver_configured,
                    proto.monorepo_scopes.len()
                );
            }
        }
        if runtime.is_none() && !guard && !wrap_mcp {
            return Ok(());
        }
    }

    let explicit_home = home.is_some();
    let home_dir = home
        .or_else(|| directories::BaseDirs::new().map(|b| b.home_dir().to_path_buf()))
        .ok_or_else(|| {
            anyhow::anyhow!("could not determine user home directory; pass --home <DIR>")
        })?;
    let report = vestige_mcp::native_init_proxy::run_native_runtime_init(
        &vestige_mcp::native_init_proxy::NativeInitOptions {
            home_dir: home_dir.clone(),
            explicit_home,
            data_dir: cli_data_dir()?,
            requested_runtimes: parse_csv_tags(runtime.as_deref()),
            guard,
            dry_run,
            wrap_mcp,
            uninstall,
        },
    )
    .map_err(|e| anyhow::anyhow!(e))?;

    if json_out {
        return print_json(&report);
    }
    println!(
        "{}",
        format!(
            "=== Vestige {} Native Runtime Setup ===",
            env!("CARGO_PKG_VERSION")
        )
        .cyan()
        .bold()
    );
    kv("Store", &report.data_dir);
    if CLI_DATA_DIR.get().is_none() && env::var_os("VESTIGE_DATA_DIR").is_none_or(|v| v.is_empty())
    {
        let legacy_store = home_dir.join(".vestige").join("store");
        if legacy_store.exists() && legacy_store != Path::new(&report.data_dir) {
            println!(
                "  {} Default store `{}` differs from existing `{}`. Pass `--data-dir {}` to wire the existing store.",
                "WARNING".yellow().bold(),
                report.data_dir,
                legacy_store.display(),
                legacy_store.display()
            );
        }
    }
    kv("MCP Server", &report.mcp_binary);
    kv("Hook Engine", &report.hook_binary);
    if report.detected_runtimes.is_empty() {
        println!(
            "{}",
            "No target AI coding runtimes detected yet. Pass `--runtime claude-code,cursor,codex` to pre-create configs or `--git-hooks` inside a git repo.".yellow()
        );
    } else {
        kv("Runtimes", report.detected_runtimes.join(", ").green());
    }
    let prefix = if report.dry_run {
        "PREVIEW"
    } else if uninstall {
        "REMOVED"
    } else {
        "WIRED  "
    }
    .green()
    .bold();
    for change in &report.changes {
        println!(
            "  {prefix} [{}] {} ({})",
            change.runtime_id, change.file, change.action
        );
    }
    for skipped in &report.skipped_commented {
        println!(
            "  {} {skipped} (contains JSONC comments; left untouched per #515)",
            "SKIP   ".yellow().bold()
        );
    }
    if report.changes.is_empty() && !report.detected_runtimes.is_empty() {
        println!("  {}", "All detected runtimes are already wired.".green());
    }
    if guard && !uninstall && !dry_run {
        let (ok, lines) = vestige_mcp::native_init_proxy::run_guard_self_check(
            Path::new(&report.hook_binary),
            Path::new(&report.data_dir),
        );
        for line in lines {
            println!("{line}");
        }
        anyhow::ensure!(ok, "vestige init --guard self-check failed");
    }
    Ok(())
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
pub(super) fn run_ingest(
    content: String,
    tags: Option<String>,
    node_type: String,
    source: Option<String>,
    ago_days: Option<i64>,
    created_at: Option<String>,
    allow_secrets: bool,
) -> anyhow::Result<()> {
    anyhow::ensure!(!content.trim().is_empty(), "Content cannot be empty");
    let created_at_ts = created_at
        .map(|ts| {
            chrono::DateTime::parse_from_rfc3339(&ts)
                .map(|t| t.with_timezone(&Utc))
                .map_err(|e| anyhow::anyhow!("--created-at wants RFC 3339: {e}"))
        })
        .transpose()?;
    anyhow::ensure!(
        !(ago_days.is_some() && created_at_ts.is_some()),
        "--ago-days and --created-at are mutually exclusive"
    );

    let dir = cli_data_dir()?;
    vestige_mcp::v3_launch::upgrade_or_refuse(&dir.join("vestige.db"))?;
    let mut args = json!({
        "content": content,
        "node_type": node_type,
        "tags": parse_csv_tags(tags.as_deref()),
        "outputProfile": "standard",
    });
    if let Some(obj) = args.as_object_mut() {
        if let Some(source) = source {
            obj.insert("source".to_string(), json!(source));
        }
        if allow_secrets {
            obj.insert("allowSecrets".to_string(), json!(true));
        }
    }

    let value = if let Some(lock) = take_cli_lock_arc(&dir)? {
        let storage = vestige_mcp::strata_memory::open_with_serve_lock(&dir, lock)?;
        if is_strata(&storage) && (ago_days.is_some() || created_at_ts.is_some()) {
            anyhow::bail!(
                "unavailable_in_4_0: ingest --ago-days/--created-at is not available on Strata in Vestige 4.0: the Strata store does not expose a creation-time rewrite yet, so the memory would keep the time it was written. Nothing was written; drop the flag to ingest with the current time."
            );
        }
        let cognitive = Arc::new(tokio::sync::Mutex::new(
            vestige_mcp::cognitive::CognitiveEngine::new(),
        ));
        let v = tokio::runtime::Runtime::new()?
            .block_on(vestige_mcp::tools::fossilize::execute_with_authority(
                &storage,
                &cognitive,
                Some(args),
                true,
            ))
            .map_err(|err| anyhow::anyhow!(err))?;

        if !is_strata(&storage)
            && let Some(id) = v.get("nodeId").and_then(Value::as_str)
        {
            if let Some(days) = ago_days {
                let when = chrono::Duration::try_days(days)
                    .and_then(|delta| Utc::now().checked_sub_signed(delta))
                    .ok_or_else(|| {
                        anyhow::anyhow!("--ago-days value {days} is out of the supported range")
                    })?;
                storage.set_created_at(id, when)?;
            }
            if let Some(when) = created_at_ts {
                storage.set_created_at(id, when)?;
            }
        }
        v
    } else if vestige_mcp::attach::probe_owner_blocking(&dir).is_some() {
        if ago_days.is_some() || created_at_ts.is_some() {
            anyhow::bail!(
                "unavailable_in_4_0: ingest --ago-days/--created-at is not available on Strata in Vestige 4.0: the Strata store does not expose a creation-time rewrite yet, so the memory would keep the time it was written. Nothing was written; drop the flag to ingest with the current time."
            );
        }
        vestige_mcp::attach::call_owner_ingest_blocking(&dir, args).map_err(|err| {
            anyhow::anyhow!(
                "live server owner-ingest failed for {}: {err}",
                dir.display()
            )
        })?
    } else {
        return Err(served_elsewhere(&dir));
    };

    let decision = jstr(&value, "decision", "create");
    let node_id = value
        .get("nodeId")
        .or_else(|| value.get("echoNodeId"))
        .and_then(Value::as_str)
        .unwrap_or("");
    println!("{}\n", "=== Vestige Ingest ===".cyan().bold());
    kv("Decision", decision);
    kv("Node ID", node_id);
    println!();
    let confirmation = if decision == "reinforce" {
        format!(
            "Duplicate of {}; the original was left untouched ({node_id})",
            jstr(&value, "duplicateOf", "")
        )
    } else if allow_secrets {
        "Memory created with explicit credential override (content redacted)".to_string()
    } else {
        format!("Memory created ({})", truncate(&content, 60))
    };
    println!("{}", confirmation.green().bold());
    if let Some(enf) = value.get("enforcement").and_then(Value::as_str) {
        if let Some(lbl) = value.get("enforcement_label").and_then(Value::as_str) {
            kv("Enforcement", format!("{enf} {lbl}"));
        } else {
            kv("Enforcement", enf);
        }
    }
    if let Some(rules) = value.get("enforced_rules").and_then(Value::as_array) {
        for r in rules {
            let rid = r.get("rule_id").and_then(Value::as_str).unwrap_or("");
            let sum = r.get("summary").and_then(Value::as_str).unwrap_or("");
            let wh = r.get("where").and_then(Value::as_str).unwrap_or("");
            kv("Enforced Rule", format!("{rid} [{wh}]: {sum}"));
        }
    }
    if let Some(ctx_only) = value.get("context_only").and_then(Value::as_array) {
        for c in ctx_only {
            if let Some(line) = c.as_str() {
                kv(
                    "Context Only",
                    format!("Stored for recall only (not enforced): {line}"),
                );
            }
        }
    }
    print_auto_connect(&value);
    Ok(())
}

pub(super) fn print_auto_connect(value: &Value) {
    if let Some(err) = value.get("autoConnectError").and_then(Value::as_str) {
        eprintln!("{} auto-connect skipped: {err}", "WARN".yellow());
    }
    let Some(report) = value.get("autoConnect") else {
        return;
    };
    let edges = report.get("edges").and_then(Value::as_u64).unwrap_or(0);
    if edges > 0 {
        let join_strs = |v: &Value, key: &str| -> String {
            jarr(v, key)
                .iter()
                .filter_map(Value::as_str)
                .collect::<Vec<_>>()
                .join(", ")
        };
        println!(
            "{}",
            format!(
                "Auto-connected: {edges} edge(s) created on exact identities: {}",
                join_strs(report, "sharedIdentities")
            )
            .green()
            .bold()
        );
        if let Some(pairs) = report.get("pairs").and_then(Value::as_array) {
            for pair in pairs {
                println!(
                    "  {} -[touched]-> {}  joined on: {}",
                    jstr(pair, "source", ""),
                    jstr(pair, "target", ""),
                    join_strs(pair, "joinedOn")
                );
            }
            let total = report
                .get("pairsTotal")
                .and_then(Value::as_u64)
                .unwrap_or(pairs.len() as u64);
            if total > pairs.len() as u64 {
                println!(
                    "  ... and {} more pair(s); the receipt lists every edge",
                    total - pairs.len() as u64
                );
            }
        }
        if let Some(receipt_id) = report.get("receiptId").and_then(Value::as_str) {
            println!("Auto-connect receipt: {receipt_id} (one write for the {edges} edge(s))");
        }
    }
    for skip in jarr(report, "skipped") {
        println!(
            "Auto-connect skipped tag {}: carried by {} of {} ({})",
            jstr(skip, "tag", ""),
            skip.get("carriers").and_then(Value::as_u64).unwrap_or(0),
            skip.get("scopeSize").and_then(Value::as_u64).unwrap_or(0),
            jstr(skip, "reason", "")
        );
    }
    let not_linked = report.get("notLinked").and_then(Value::as_u64).unwrap_or(0);
    if not_linked > 0 {
        println!(
            "Auto-connect linked the {edges} strongest of {} candidate(s); {not_linked} not linked (the {}-edge budget of one write). `vestige connect` writes the rest.",
            edges + not_linked,
            vestige_mcp::auto_connect::MAX_AUTO_EDGES
        );
    }
}

pub(super) fn credential_findings<'a>(
    texts: impl IntoIterator<Item = &'a str>,
    include_suspected: bool,
) -> Vec<vestige_core::SecretFinding> {
    let mut findings = Vec::new();
    for text in texts {
        for finding in scan_secrets(text) {
            if (include_suspected || finding.confidence == SecretConfidence::Blocking)
                && !findings.contains(&finding)
            {
                findings.push(finding);
            }
        }
    }
    findings
}
