use super::*;

pub(super) fn run_upgrade(dry_run: bool) -> anyhow::Result<()> {
    let source = cli_db_path()?;
    anyhow::ensure!(
        vestige_mcp::v3_launch::db_present(&source),
        "no store at {} (nothing to upgrade)",
        source.display()
    );
    if vestige_mcp::v3_launch::strata_log_published(&source) {
        println!(
            "Already upgraded: the Strata log in {} is the live store. {} is kept byte-identical and is not read; nothing to import.",
            cli_data_dir()?.join("log").display(),
            source.display()
        );
        return Ok(());
    }
    if dry_run {
        println!(
            "Dry run: vestige-upgrade would import {} and leave that file byte-identical.",
            source.display()
        );
        return Ok(());
    }
    vestige_mcp::v3_launch::upgrade_or_refuse(&source)?;
    println!(
        "{} vestige.db was not modified.",
        "Upgraded.".green().bold()
    );
    Ok(())
}

pub(super) fn run_consolidate() -> anyhow::Result<()> {
    println!("{}\n", "=== Vestige Consolidation ===".cyan().bold());
    let storage = open_storage()?;
    if is_strata(&storage) {
        println!(
            "{}",
            "Strata log: consolidation is a no-op in Vestige 4.0. No decay, promotion, pruning, dedup or embedding pass runs on the log, so nothing was changed.".yellow()
        );
        return Ok(());
    }
    println!("Running memory consolidation cycle...\n");
    let r = storage.run_consolidation()?;
    kv("Nodes Processed", r.nodes_processed);
    kv("Nodes Promoted", r.nodes_promoted);
    kv("Nodes Pruned", r.nodes_pruned);
    kv("Duplicates Merged", r.duplicates_merged);
    kv("Decay Applied", r.decay_applied);
    kv("Embeddings Generated", r.embeddings_generated);
    kv("Duration", format!("{}ms", r.duration_ms));
    if r.embeddings_generated == 0 {
        println!(
            "  {}",
            "(this build has no embedding runtime, so there are no vectors to generate)".yellow()
        );
    }
    println!(
        "\n{}",
        format!(
            "Consolidation complete: {} nodes processed, {} embeddings generated in {}ms",
            r.nodes_processed, r.embeddings_generated, r.duration_ms
        )
        .green()
    );
    Ok(())
}

#[derive(serde::Deserialize)]
pub(super) struct RestoreBackupWrapper {
    pub(super) text: String,
}

#[derive(serde::Deserialize)]
pub(super) struct RestoreRecallResult {
    pub(super) results: Vec<RestoreMemoryBackup>,
}

#[derive(serde::Deserialize)]
pub(super) struct RestoreMemoryBackup {
    pub(super) content: String,
    #[serde(alias = "nodeType")]
    pub(super) node_type: Option<String>,
    pub(super) tags: Option<Vec<String>>,
    pub(super) source: Option<String>,
    pub(super) scope: Option<String>,
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
pub(super) fn run_restore(backup_path: PathBuf) -> anyhow::Result<()> {
    println!("{}\n", "=== Vestige Restore ===".cyan().bold());
    println!("Loading backup from: {}", backup_path.display());

    let meta = fs::metadata(&backup_path)
        .with_context(|| format!("cannot read {}", backup_path.display()))?;
    if meta.is_dir() {
        if backup_path.join("log").is_dir() {
            anyhow::bail!(
                "unavailable_in_4_0: restore does not load a Strata backup directory. {} is a copy of a Strata log: stop Vestige, then copy its log/ (and store.meta, when present) into the data directory in place of the existing log/.",
                backup_path.display()
            );
        }
        anyhow::bail!(
            "{} is a directory, not a JSON restore file",
            backup_path.display()
        );
    }

    let storage = open_storage()?;
    let strata = is_strata(&storage);
    let backup_bytes = fs::read(&backup_path)?;
    if backup_bytes.starts_with(b"SQLite format 3\0") {
        if strata {
            anyhow::bail!(
                "unavailable_in_4_0: {} is a v3 SQLite database, and restore does not write SQLite into a Strata log. To import it, save it as vestige.db in a data directory that has no log/ yet and run `vestige --data-dir <that dir> upgrade` (it runs vestige-upgrade and leaves the file unchanged).",
                backup_path.display()
            );
        }
        anyhow::bail!(
            "{} is a raw SQLite database backup, not a JSON restore file. Use portable-export/portable-import for cross-device transfer, or replace the database file manually while Vestige is stopped.",
            backup_path.display()
        );
    }
    let backup_content = String::from_utf8(backup_bytes)
        .with_context(|| format!("{} is not UTF-8 JSON", backup_path.display()))?;

    if let Ok(archive) = serde_json::from_str::<vestige_core::PortableArchive>(&backup_content)
        && archive.archive_format == vestige_core::PORTABLE_ARCHIVE_FORMAT
    {
        if strata {
            anyhow::bail!(
                "unavailable_in_4_0: restore of a portable archive is not available on Strata in Vestige 4.0: a Strata log does not read portable archives yet. {STRATA_EXACT_RESTORE_HINT}"
            );
        }
        println!("Detected portable archive.");
        kv("Format", &archive.archive_format);
        kv("Schema", archive.schema_version);
        kv("Tables", archive.tables.len());
        kv("Rows", archive.total_rows());
        println!();
        let report = storage.import_portable_archive(&archive, PortableImportMode::EmptyOnly)?;
        kv("Tables imported", report.tables_imported);
        kv("Rows imported", report.rows_imported);
        kv("Tables skipped", report.tables_skipped);
        kv("FTS rebuilt", report.fts_rebuilt);
        println!("\n{}", "Portable restore complete.".green().bold());
        return Ok(());
    }

    let memories = if let Ok(wrapper) =
        serde_json::from_str::<Vec<RestoreBackupWrapper>>(&backup_content)
    {
        let first = wrapper.first().context("backup wrapper is empty")?;
        serde_json::from_str::<RestoreRecallResult>(&first.text)?.results
    } else if let Ok(recall_result) = serde_json::from_str::<RestoreRecallResult>(&backup_content) {
        recall_result.results
    } else if let Ok(memories) = serde_json::from_str::<Vec<RestoreMemoryBackup>>(&backup_content) {
        memories
    } else {
        anyhow::bail!(
            "Unrecognized backup format. Expected portable archive, MCP wrapper, RecallResult, or array of memories."
        );
    };

    println!("Found {} memories to restore\n", memories.len());
    if strata {
        println!(
            "{}",
            "Strata log: each memory is ingested as a new record (new id, created now, fresh review state). Ids, timestamps, review history and edges in the file are not restored.".yellow()
        );
        println!(
            "{}",
            "Scope is kept: a memory goes back into the scope recorded in the file, and one with no scope goes into `user`.".yellow()
        );
        println!("{}\n", STRATA_EXACT_RESTORE_HINT.dimmed());
    }

    println!("Ingesting memories...\n");
    let total = memories.len();
    let mut success_count = 0;

    for (i, memory) in memories.into_iter().enumerate() {
        let restore_src = memory
            .source
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "vestige-restore".to_string());
        let mut restore_env = SourceEnvelope::default();
        restore_env.source_system = Some(restore_src.clone());
        restore_env.source_id = Some(strata::store::canonical::canonical_hash_hex(
            &memory.content,
        ));
        restore_env.source_project.clone_from(&memory.scope);
        restore_env.synced_at = Some(Utc::now());
        let input = IngestInput {
            content: memory.content.clone(),
            node_type: memory.node_type.unwrap_or_else(|| "fact".to_string()),
            source: Some(restore_src),
            tags: memory.tags.unwrap_or_default(),
            source_envelope: Some(restore_env),
            ..Default::default()
        };
        let ingested = match memory.scope.as_deref() {
            Some(scope) => storage.ingest_in_scope(input, scope),
            None => storage.ingest(input),
        };
        match ingested {
            Ok(_) => {
                success_count += 1;
                println!(
                    "[{}/{}] {} {}",
                    i + 1,
                    total,
                    "OK".green(),
                    truncate(&memory.content, 60)
                );
            }
            Err(e) if memory.scope.is_some() => {
                println!(
                    "[{}/{}] {} not restored into the scope recorded in the file: {e}",
                    i + 1,
                    total,
                    "FAIL".red()
                );
            }
            Err(e) => println!("[{}/{}] {} {e}", i + 1, total, "FAIL".red()),
        }
    }

    println!(
        "\nRestore complete: {}/{} memories {}",
        success_count.to_string().green().bold(),
        total,
        if strata {
            "ingested as new records (scope kept)"
        } else {
            "restored (scope kept)"
        }
    );
    let stats = storage.get_stats()?;
    println!("\n{}: {}", "Total Nodes".white(), stats.total_nodes);
    if !strata {
        println!(
            "{}: {}",
            "Active Embeddings".white(),
            stats.nodes_with_active_embeddings
        );
    }
    if success_count < total {
        anyhow::bail!(
            "{} of {} memories were not restored (see the FAIL lines above)",
            total - success_count,
            total
        );
    }
    Ok(())
}

pub(super) const STRATA_EXACT_RESTORE_HINT: &str = "For an exact restore, stop Vestige and copy the log/ of a `vestige backup` directory (and its store.meta, when present) into the data directory in place of the existing log/.";

pub(super) fn is_strata(storage: &Arc<Storage>) -> bool {
    vestige_mcp::strata_memory::is_strata_backend(storage.as_ref())
}

pub(super) fn resolve_existing_prefix(path: &Path) -> anyhow::Result<PathBuf> {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        env::current_dir()?.join(path)
    };
    let mut existing = absolute.as_path();
    let mut missing = Vec::new();
    while !existing.exists() {
        match (existing.file_name(), existing.parent()) {
            (Some(name), Some(parent)) => {
                missing.push(name.to_os_string());
                existing = parent;
            }
            _ => break,
        }
    }
    let mut resolved = fs::canonicalize(existing).unwrap_or_else(|_| existing.to_path_buf());
    for name in missing.into_iter().rev() {
        resolved.push(name);
    }
    Ok(resolved)
}

pub(super) fn path_size(path: &Path) -> u64 {
    let Ok(meta) = fs::metadata(path) else {
        return 0;
    };
    if !meta.is_dir() {
        return meta.len();
    }
    fs::read_dir(path).map_or(0, |entries| {
        entries.flatten().map(|e| path_size(&e.path())).sum()
    })
}

#[allow(
    clippy::cast_precision_loss,
    reason = "file byte size precision loss is acceptable for human-readable MB/KB display"
)]
pub(super) fn format_size(bytes: u64) -> String {
    if bytes >= 1024 * 1024 {
        format!("{:.2} MB", bytes as f64 / (1024.0 * 1024.0))
    } else if bytes >= 1024 {
        format!("{:.1} KB", bytes as f64 / 1024.0)
    } else {
        format!("{bytes} bytes")
    }
}

#[allow(
    clippy::needless_pass_by_value,
    clippy::unnecessary_wraps,
    reason = "CLI subcommand handler receives owned clap arguments and matches Result<()> dispatch"
)]
pub(super) fn run_strata_verify(dir: PathBuf, expect_key: Option<String>) -> anyhow::Result<()> {
    let report = strata::verify::verify_path(&dir);
    println!("{}", report.json);
    if !report.key_fingerprint.is_empty() {
        println!("key fingerprint: {}", report.key_fingerprint);
    }
    let mut failed = !report.ok;
    if let Some(expected) = expect_key.as_deref() {
        let actual = report.key_fingerprint.to_ascii_lowercase();
        let expected = expected.trim().to_ascii_lowercase();
        if actual != expected {
            eprintln!("signing key fingerprint {actual} does not match --expect-key {expected}");
            failed = true;
        }
    }
    if !failed {
        println!("OK");
        return Ok(());
    }
    println!("FAILED");
    for failure in &report.failures {
        eprintln!("  {failure}");
    }
    std::process::exit(1);
}

pub(super) fn run_migrate_to_strata(
    from: &Path,
    to: Option<PathBuf>,
    dry_run: bool,
    accept_wal_snapshot: bool,
) -> anyhow::Result<()> {
    #[cfg(not(feature = "migrate-to-strata"))]
    {
        let _ = (from, to, dry_run, accept_wal_snapshot);
        anyhow::bail!(
            "migrate-to-strata is not linked into this binary; rebuild with --features migrate-to-strata"
        );
    }
    #[cfg(feature = "migrate-to-strata")]
    {
        let destination = match to {
            Some(dir) => dir,
            None => cli_db_path()?.with_file_name("strata"),
        };
        let options = strata::migrate::MigrateOptions {
            dry_run,
            accept_wal_snapshot,
            ..Default::default()
        };
        let report = strata::migrate::migrate_with_options(from, &destination, options)?;
        println!("{}", "=== Vestige migrate-to-strata ===".cyan().bold());
        println!(
            "{} {} (keep this file; it is your pre-migration record)",
            "Source (never modified):".bold(),
            from.display()
        );
        if !report.source_blake3.is_empty() {
            println!("{} {}", "Source BLAKE3:".bold(), report.source_blake3);
        }
        println!("{} {}", "Destination:".bold(), destination.display());
        println!(
            "{} {} nodes, {} edges, {} fsrs events, {} fsrs cards",
            "Migrated:".green().bold(),
            report.nodes,
            report.edges,
            report.fsrs_events,
            report.fsrs_states
        );
        if report.dropped_vectors > 0 {
            println!(
                "{} {} (vector values were never read)",
                "Dropped vectors:".yellow().bold(),
                report.dropped_vectors
            );
        }
        if !report.skipped_tables.is_empty() {
            println!(
                "{} {}",
                "Skipped tables (counted, not mapped):".bold(),
                report.skipped_tables.join(", ")
            );
        }
        if dry_run {
            println!("Dry run: nothing was written.");
            return Ok(());
        }
        println!(
            "{} {} (signature verified: {})",
            "MIGRATION_RECEIPT:".green().bold(),
            report.receipt_digest.unwrap_or_default(),
            report.receipt_verified
        );
        println!("{} {}", "Replay verification:".bold(), report.verify_passed);
        anyhow::ensure!(
            report.verify_passed && report.receipt_verified,
            "migration log failed verification"
        );
        Ok(())
    }
}
