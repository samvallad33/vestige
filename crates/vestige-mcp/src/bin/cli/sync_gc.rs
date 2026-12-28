use super::{
    Arc, KnowledgeNode, MeshCommands, PathBuf, PortableImportMode, STRATA_EXACT_RESTORE_HINT,
    Storage, TtyColorize, Utc, Value, Write, cli_data_dir, current_thread_rt, ensure_parent_dir,
    fetch_all_nodes, format_size, fs, is_strata, json, kv, open_storage, print_json, store_holder,
    take_cli_lock, truncate,
};

#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
pub(super) fn run_portable_export(output: PathBuf) -> anyhow::Result<()> {
    println!("{}\n", "=== Vestige Portable Export ===".cyan().bold());
    let storage = open_storage()?;
    if is_strata(&storage) {
        anyhow::bail!(
            "unavailable_in_4_0: portable-export is not available on Strata in Vestige 4.0: a Strata log does not write portable archives yet. {STRATA_PORTABLE_ALTERNATIVES}"
        );
    }
    ensure_parent_dir(&output)?;
    let archive = storage.export_portable_archive_to_path(&output)?;
    let size_display = format_size(fs::metadata(&output)?.len());
    kv("Archive", output.display());
    kv("Format", &archive.archive_format);
    kv("Schema", archive.schema_version);
    kv("Tables", archive.tables.len());
    kv("Rows", archive.total_rows());
    println!(
        "\n{}",
        format!(
            "Portable export complete: {} ({size_display})",
            output.display()
        )
        .green()
        .bold()
    );
    Ok(())
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
pub(super) fn run_portable_import(input: PathBuf, merge: bool) -> anyhow::Result<()> {
    println!("{}\n", "=== Vestige Portable Import ===".cyan().bold());
    kv("Archive", input.display());
    let mode = if merge {
        PortableImportMode::Merge
    } else {
        PortableImportMode::EmptyOnly
    };
    println!(
        "{}\n",
        if merge {
            "Mode: merge into existing database"
        } else {
            "Mode: empty database only"
        }
        .yellow()
    );
    let storage = open_storage()?;
    if is_strata(&storage) {
        anyhow::bail!(
            "unavailable_in_4_0: portable-import is not available on Strata in Vestige 4.0: a Strata log does not read portable archives yet. {STRATA_EXACT_RESTORE_HINT} `vestige restore <file.json>` re-ingests a `vestige export` file as new memories."
        );
    }
    let report = storage.import_portable_archive_from_path(&input, mode)?;
    kv("Tables imported", report.tables_imported);
    kv("Rows imported", report.rows_imported);
    kv("Tables skipped", report.tables_skipped);
    kv("FTS rebuilt", report.fts_rebuilt);
    if merge {
        kv(
            "Merge",
            format!(
                "{} inserted, {} updated, {} deleted, {} skipped, {} kept local",
                report.rows_inserted,
                report.rows_updated,
                report.rows_deleted,
                report.rows_skipped,
                report.conflicts_kept_local
            ),
        );
    }
    println!("\n{}", "Portable import complete.".green().bold());
    Ok(())
}

pub(super) const STRATA_PORTABLE_ALTERNATIVES: &str = "Use `vestige export <file> --format json` (or jsonl) for the memories, or `vestige backup <dir>` for an exact copy of the log. For another device, use `vestige mesh sync`.";

pub(super) fn run_sync(
    archive: Option<PathBuf>,
    cloud: bool,
    endpoint: Option<String>,
) -> anyhow::Result<()> {
    if cloud {
        return run_sync_cloud(endpoint);
    }
    let archive = archive.ok_or_else(|| {
        anyhow::anyhow!(
            "no sync target: pass an archive path for file sync, or --cloud for Vestige Cloud"
        )
    })?;
    println!("{}\n", "=== Vestige File Sync ===".cyan().bold());
    kv("Archive", archive.display());
    let storage = open_storage()?;
    refuse_sync_on_strata(&storage)?;
    print_sync_report(&storage.sync_portable_archive_file(&archive)?);
    Ok(())
}

pub(super) fn refuse_sync_on_strata(storage: &Arc<Storage>) -> anyhow::Result<()> {
    if is_strata(storage) {
        let paired = cli_data_dir()
            .ok()
            .and_then(|d| fs::read(d.join("mesh/peers.json")).ok())
            .is_some_and(|b| serde_json::from_slice::<Vec<Value>>(&b).is_ok_and(|p| !p.is_empty()));
        if paired {
            anyhow::bail!(
                "this store is paired. Run `vestige mesh sync`. Portable archive sync stays unavailable_in_4_0 on Strata: a Strata log does not write or read a portable archive. Nothing was read or written."
            );
        }
        anyhow::bail!(
            "unavailable_in_4_0: sync is not available on Strata in Vestige 4.0: sync merges portable archives, which a Strata log does not write or read yet. Nothing was read or written. Run `vestige mesh sync` after `vestige mesh pair`. {STRATA_PORTABLE_ALTERNATIVES}"
        );
    }
    Ok(())
}

pub(super) fn run_mesh(command: MeshCommands) -> anyhow::Result<()> {
    let dir = cli_data_dir()?;
    let (action, args) = mesh_args(command);
    if matches!(action, "status" | "sync" | "pull")
        && vestige_mcp::attach::probe_owner_blocking(&dir).is_some()
    {
        let maintain_args = match action {
            "status" => json!({"action": "mesh_status"}),
            "pull" => json!({"action": "mesh_sync", "handle": args.get("handle")}),
            _ => json!({
                "action": "mesh_sync",
                "listen": args.get("listen").and_then(Value::as_bool).unwrap_or(false),
                "once": args.get("once").and_then(Value::as_bool).unwrap_or(false),
                "handle": args.get("handle"),
            }),
        };
        return print_json(&vestige_mcp::attach::call_tool_blocking(
            &dir,
            "maintain",
            maintain_args,
        )?);
    }
    if !take_cli_lock(&dir)? {
        anyhow::bail!(
            "{} holds this store. Pairing, unpair, fork, export and import write the log, so they run only while no server holds it. `vestige mesh status` and `vestige mesh sync` run through the server.",
            store_holder(&dir)
        );
    }
    let storage = open_storage()?;
    anyhow::ensure!(is_strata(&storage), "vestige mesh runs on a Strata log");
    let response = current_thread_rt()?
        .block_on(vestige_mcp::mesh::dispatch(&storage, &args))
        .map_err(|err| anyhow::anyhow!(err))?;
    print_json(&response)
}

pub(super) fn mesh_args(command: MeshCommands) -> (&'static str, Value) {
    match command {
        MeshCommands::Pair {
            code,
            bind,
            ticket_file,
            wait_file,
            confirm,
        } => (
            "pair",
            json!({"action": "pair", "code": code, "bind": bind, "ticket_file": ticket_file, "wait_file": wait_file, "confirm": confirm}),
        ),
        MeshCommands::Join {
            code,
            ticket,
            ticket_file,
            response_file,
            bind,
            confirm,
        } => (
            "join",
            json!({"action": "join", "code": code, "ticket": ticket, "ticket_file": ticket_file, "response_file": response_file, "bind": bind, "confirm": confirm}),
        ),
        MeshCommands::Status => ("status", json!({"action": "status"})),
        MeshCommands::Sync { listen, once } => (
            "sync",
            json!({"action": "sync", "listen": listen, "once": once}),
        ),
        MeshCommands::Pull { handle } => ("pull", json!({"action": "pull", "handle": handle})),
        MeshCommands::Unpair { did } => ("unpair", json!({"action": "unpair", "did": did})),
        MeshCommands::ForkIdentity => ("fork", json!({"action": "fork"})),
        MeshCommands::ExportChain { dir } => ("export", json!({"action": "export", "dir": dir})),
        MeshCommands::ImportChain { dir, confirm } => (
            "import",
            json!({"action": "import", "dir": dir, "confirm": confirm}),
        ),
    }
}

#[cfg(feature = "cloud-sync")]
pub(super) fn run_sync_cloud(endpoint: Option<String>) -> anyhow::Result<()> {
    let endpoint = endpoint
        .or_else(|| std::env::var("VESTIGE_CLOUD_ENDPOINT").ok())
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "Vestige Pro syncs your agent's memory across machines, end-to-end encrypted \
                 ($19/month).\n  Subscribe: https://github.com/samvallad33/vestige#vestige-pro\n  \
                 Already subscribed? Pass --endpoint or set VESTIGE_CLOUD_ENDPOINT from your \
                 welcome email."
            )
        })?;
    let sync_key = std::env::var("VESTIGE_CLOUD_SYNC_KEY")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "no sync key set. Your local memory is free forever; syncing it across machines \
                 is Vestige Pro ($19/month, zero-knowledge encrypted).\n  Subscribe: \
                 https://github.com/samvallad33/vestige#vestige-pro\n  Already subscribed? Set \
                 VESTIGE_CLOUD_SYNC_KEY from your welcome email."
            )
        })?;
    let encryption_key = std::env::var("VESTIGE_CLOUD_ENCRYPTION_KEY")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "no encryption key: set VESTIGE_CLOUD_ENCRYPTION_KEY to a strong passphrase. \
                 Vestige Pro refuses plaintext cloud sync. Use the same passphrase on every \
                 device; it cannot be recovered by Vestige."
            )
        })?;

    println!("{}\n", "=== Vestige Cloud Sync ===".cyan().bold());
    kv("Endpoint", &endpoint);
    kv(
        "Encryption",
        "zero-knowledge (XChaCha20-Poly1305) â€” your data is encrypted before upload".green(),
    );
    let storage = open_storage()?;
    refuse_sync_on_strata(&storage)?;
    print_sync_report(&storage.sync_portable_archive_cloud(
        &endpoint,
        &sync_key,
        Some(encryption_key),
    )?);
    Ok(())
}

#[cfg(not(feature = "cloud-sync"))]
pub(super) fn run_sync_cloud(_endpoint: Option<String>) -> anyhow::Result<()> {
    anyhow::bail!(
        "this build was compiled without the `cloud-sync` feature. 4.0 builds leave \
         it off. Building from source? Add --features cloud-sync."
    )
}

pub(super) fn print_sync_report(report: &vestige_core::PortableSyncReport) {
    if let Some(pull) = &report.pull {
        println!("{}", "Pull: merged remote archive".yellow());
        println!(
            "  {} inserted, {} updated, {} deleted, {} skipped, {} kept local",
            pull.rows_inserted,
            pull.rows_updated,
            pull.rows_deleted,
            pull.rows_skipped,
            pull.conflicts_kept_local
        );
    } else {
        println!(
            "{}",
            "Pull: archive does not exist yet; creating it".yellow()
        );
    }
    println!("{}", "Push: wrote merged local state".yellow());
    println!(
        "{}",
        format!(
            "Sync complete: {} tables, {} rows",
            report.pushed_tables, report.pushed_rows
        )
        .green()
        .bold()
    );
}

pub(super) fn run_gc(
    min_retention: f64,
    max_age_days: Option<u64>,
    dry_run: bool,
    yes: bool,
) -> anyhow::Result<()> {
    println!("{}\n", "=== Vestige Garbage Collection ===".cyan().bold());
    let storage = open_storage()?;
    let strata = is_strata(&storage);
    if strata && !dry_run {
        anyhow::bail!(vestige_mcp::strata_memory::withheld_message("gc deletion"));
    }
    let all_nodes = fetch_all_nodes(&storage)?;
    let now = Utc::now();
    let candidates: Vec<&KnowledgeNode> = all_nodes
        .iter()
        .filter(|node| {
            node.retention_strength < min_retention
                && max_age_days.is_none_or(|max_days| {
                    let age = (now - node.created_at).num_days();
                    age >= 0 && age.cast_unsigned() >= max_days
                })
        })
        .collect();

    kv("Min retention threshold", min_retention);
    if let Some(max_days) = max_age_days {
        kv("Max age", format!("{max_days} days"));
    }
    kv(
        if strata {
            "Below threshold"
        } else {
            "Candidates for deletion"
        },
        format!("{} / {} total", candidates.len(), all_nodes.len()),
    );

    if candidates.is_empty() {
        println!(
            "\n{}",
            "No memories match the garbage collection criteria.".green()
        );
        return Ok(());
    }

    println!(
        "\n{}",
        if strata {
            "Sample of memories below the threshold:"
        } else {
            "Sample of memories to be removed:"
        }
        .yellow()
        .bold()
    );
    let sample_count = candidates.len().min(10);
    for node in candidates.iter().take(sample_count) {
        println!(
            "  {} [ret={:.3}, age={}d] {}",
            node.id.get(..8).unwrap_or(&node.id).dimmed(),
            node.retention_strength,
            (now - node.created_at).num_days(),
            truncate(&node.content, 60).dimmed()
        );
    }
    if candidates.len() > sample_count {
        println!(
            "  {} ... and {} more",
            "".dimmed(),
            candidates.len() - sample_count
        );
    }

    if dry_run {
        let line = if strata {
            format!(
                "Dry run: {} memories are below the threshold. Deleting them is withheld on Strata in Vestige 4.0 (the log is append-only), so gc cannot remove them.",
                candidates.len()
            )
        } else {
            format!(
                "Dry run: {} memories would be deleted. Re-run without --dry-run to delete.",
                candidates.len()
            )
        };
        println!("\n{}", line.yellow().bold());
        return Ok(());
    }

    if !yes {
        print!(
            "\n{} Delete {} memories? This cannot be undone. [y/N] ",
            "WARNING:".red().bold(),
            candidates.len()
        );
        std::io::stdout().flush()?;
        let mut input = String::new();
        std::io::stdin().read_line(&mut input)?;
        if !matches!(input.trim().to_ascii_lowercase().as_str(), "y" | "yes") {
            println!("{}", "Aborted.".yellow());
            return Ok(());
        }
    }

    let (mut deleted, mut errors) = (0, 0);
    for node in &candidates {
        match storage.delete_node(&node.id) {
            Ok(true) => deleted += 1,
            Ok(false) => errors += 1,
            Err(e) => {
                eprintln!(
                    "  {} Failed to delete {}: {e}",
                    "ERR".red(),
                    node.id.get(..8).unwrap_or(&node.id)
                );
                errors += 1;
            }
        }
    }
    println!(
        "\n{}",
        format!(
            "Garbage collection complete: {deleted}/{} memories deleted{}",
            candidates.len(),
            if errors > 0 {
                format!(" ({errors} errors)")
            } else {
                String::new()
            }
        )
        .green()
        .bold()
    );
    Ok(())
}
