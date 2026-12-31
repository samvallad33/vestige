use super::{
    Arc, CLI_SERVE_LOCK, Context, HashMap, KnowledgeNode, OnceLock, Path, PathBuf,
    ProvenanceCommands, Storage, TtyColorize, Value, cli_data_dir, cli_db_path,
    create_private_file, ensure_parent_dir, format_size, fs, is_strata, json, path_size,
    resolve_existing_prefix, set_unix_mode,
};

pub(super) fn run_provenance(command: ProvenanceCommands) -> anyhow::Result<()> {
    let storage = if matches!(command, ProvenanceCommands::Status) {
        open_storage_readonly()?
    } else {
        open_storage()?
    };
    let value = match command {
        ProvenanceCommands::Quarantine { summary } => {
            vestige_mcp::provenance_log::quarantine(storage.as_ref(), &summary)
        }
        ProvenanceCommands::Release { receipt, anchor } => {
            vestige_mcp::provenance_log::release(storage.as_ref(), &receipt, &anchor)
        }
        ProvenanceCommands::Status => vestige_mcp::provenance_log::status(storage.as_ref()),
    }
    .map_err(|err| anyhow::anyhow!(err))?;
    println!("{value}");
    Ok(())
}

pub(super) fn open_storage() -> anyhow::Result<Arc<Storage>> {
    let dir = cli_data_dir()?;
    vestige_mcp::v3_launch::upgrade_or_refuse(&dir.join("vestige.db"))?;
    let Some(lock) = take_cli_lock_arc(&dir)? else {
        return Err(served_elsewhere(&dir));
    };
    Ok(vestige_mcp::strata_memory::open_with_serve_lock(
        &dir, lock,
    )?)
}

fn copy_file_with_windows_retry(src: &Path, dst: &Path) -> std::io::Result<u64> {
    let backoffs = [5u64, 10, 20, 40, 80, 160];
    let mut last_err = None;
    for attempt in 0..=backoffs.len() {
        match fs::copy(src, dst) {
            Ok(bytes) => return Ok(bytes),
            Err(err)
                if attempt < backoffs.len()
                    && (err.kind() == std::io::ErrorKind::PermissionDenied
                        || matches!(err.raw_os_error(), Some(5 | 32 | 33))) =>
            {
                last_err = Some(err);
                if let Some(&ms) = backoffs.get(attempt) {
                    std::thread::sleep(std::time::Duration::from_millis(ms));
                }
            }
            Err(err) => {
                last_err = Some(err);
                break;
            }
        }
    }
    Err(last_err.unwrap_or_else(|| std::io::Error::other("snapshot copy failed")))
}

pub(super) fn copy_dir_for_readonly_snapshot(src: &Path, dst: &Path) -> std::io::Result<()> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str == ".serve.lock"
            || name_str.ends_with(".lock")
            || name_str.ends_with(".sock")
            || name_str.ends_with(".tmp")
            || name_str == "backups"
        {
            continue;
        }
        let src_path = entry.path();
        let dst_path = dst.join(&name);
        let ft = entry.file_type()?;
        if ft.is_dir() {
            copy_dir_for_readonly_snapshot(&src_path, &dst_path)?;
        } else if ft.is_file() {
            copy_file_with_windows_retry(&src_path, &dst_path)?;
        }
    }
    Ok(())
}

/// Non-blocking read-only storage handle for CLI inspection commands (`stats`, `health`,
/// `pr-audit`, `fence`, `diff-mind`, `export`, `causal-walk`, `query`, `project`, `compose`,
/// `provenance status`, etc.) so a running `vestige-mcp` daemon never blocks CLI reads.
pub(super) fn open_storage_readonly() -> anyhow::Result<Arc<Storage>> {
    static SNAPSHOT_GUARDS: OnceLock<std::sync::Mutex<Vec<tempfile::TempDir>>> = OnceLock::new();
    let dir = cli_data_dir()?;
    vestige_mcp::v3_launch::upgrade_or_refuse(&dir.join("vestige.db"))?;
    if let Some(lock) = take_cli_lock_arc(&dir)?
        && let Ok(direct) = vestige_mcp::strata_memory::open_with_serve_lock(&dir, lock)
    {
        return Ok(direct);
    }
    let snap = tempfile::Builder::new()
        .prefix("vestige-cli-ro-")
        .tempdir()
        .context("failed to allocate temporary read-only snapshot directory")?;
    if dir.exists() {
        copy_dir_for_readonly_snapshot(&dir, snap.path())
            .with_context(|| format!("failed to snapshot Strata directory {}", dir.display()))?;
    }
    let storage = vestige_mcp::strata_memory::open(snap.path())?;
    let guards = SNAPSHOT_GUARDS.get_or_init(|| std::sync::Mutex::new(Vec::new()));
    if let Ok(mut list) = guards.lock() {
        list.push(snap);
    }
    Ok(storage)
}

pub(super) fn take_cli_lock_arc(dir: &Path) -> anyhow::Result<Option<Arc<fs::File>>> {
    fs::create_dir_all(dir)
        .with_context(|| format!("failed to create the data directory {}", dir.display()))?;
    let key = fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    let locks = CLI_SERVE_LOCK.get_or_init(|| std::sync::Mutex::new(HashMap::new()));
    {
        let guard = locks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(existing) = guard.get(&key) {
            return Ok(Some(Arc::clone(existing)));
        }
    }
    match vestige_mcp::attach::try_serve_lock(dir)? {
        Some(lock) => {
            let shared = Arc::new(lock);
            let mut guard = locks
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let entry = guard.entry(key).or_insert_with(|| Arc::clone(&shared));
            Ok(Some(Arc::clone(entry)))
        }
        None => Ok(None),
    }
}

pub(super) fn take_cli_lock(dir: &Path) -> anyhow::Result<bool> {
    Ok(take_cli_lock_arc(dir)?.is_some())
}

pub(super) fn store_holder(dir: &Path) -> String {
    match vestige_mcp::attach::probe_owner_blocking(dir) {
        Some(pid) => format!("vestige-mcp (pid {pid})"),
        None => "another Vestige process (a vestige command, vestige-upgrade, or a server that is not answering)".to_string(),
    }
}

pub(super) fn served_elsewhere(dir: &Path) -> anyhow::Error {
    anyhow::anyhow!(
        "{} is serving {}. This command opens the log directly, and the log has one \
         writer, so it runs only while no Vestige server holds the store. Use the matching \
         MCP tool through your agent, or stop the Vestige server and run it again. \
         `vestige backup` works while a server runs.",
        store_holder(dir),
        dir.display()
    )
}

pub(super) fn fetch_paginated<F>(mut page_fn: F) -> anyhow::Result<Vec<KnowledgeNode>>
where
    F: FnMut(i32, i32) -> vestige_core::Result<Vec<KnowledgeNode>>,
{
    let mut all_nodes = Vec::new();
    let page_size = 500_i32;
    let mut offset = 0_i32;
    loop {
        let batch = page_fn(page_size, offset)?;
        let batch_len = batch.len();
        all_nodes.extend(batch);
        if batch_len < 500 {
            break;
        }
        offset += page_size;
    }
    Ok(all_nodes)
}

pub(super) fn fetch_all_nodes(storage: &Arc<Storage>) -> anyhow::Result<Vec<KnowledgeNode>> {
    fetch_paginated(|limit, offset| storage.get_all_nodes(limit, offset))
}

pub(super) fn fetch_nodes_in_scope(
    storage: &Arc<Storage>,
    scope: &str,
) -> anyhow::Result<Vec<KnowledgeNode>> {
    fetch_paginated(|limit, offset| storage.get_all_nodes_in_scope(scope, limit, offset))
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
pub(super) fn run_backup(output: PathBuf) -> anyhow::Result<()> {
    println!("{}\n", "=== Vestige Backup ===".cyan().bold());
    let data_dir = cli_data_dir()?;
    let db_path = cli_db_path()?;
    if !data_dir.join("log").is_dir() && !vestige_mcp::v3_launch::db_present(&db_path) {
        anyhow::bail!(
            "no Vestige store in {}: no Strata log/ and no vestige.db (nothing to back up)",
            data_dir.display()
        );
    }
    vestige_mcp::v3_launch::upgrade_or_refuse(&db_path)?;
    if !take_cli_lock(&data_dir)? {
        return run_backup_through_server(&data_dir, &output);
    }

    let storage = open_storage()?;
    if is_strata(&storage) {
        check_strata_backup_destination(&data_dir, &output)?;
        println!("Sealing and copying the Strata log...");
        println!("  {} {}", "From:".dimmed(), data_dir.join("log").display());
        println!("  {}   {}", "To:".dimmed(), output.display());
        storage
            .backup_to(&output)
            .map_err(|err| anyhow::anyhow!("Strata backup failed: {err}"))?;
        print_strata_backup_summary(&data_dir, &output);
        return Ok(());
    }

    anyhow::ensure!(
        db_path.exists(),
        "Database not found at: {}",
        db_path.display()
    );
    ensure_parent_dir(&output)?;
    println!("Creating a consistent SQLite snapshot...");
    println!("  {} {}", "From:".dimmed(), db_path.display());
    println!("  {}   {}", "To:".dimmed(), output.display());
    storage.backup_to(&output)?;
    let size_display = format_size(fs::metadata(&output)?.len());
    println!(
        "\n{}",
        format!("Backup complete: {} ({size_display})", output.display())
            .green()
            .bold()
    );
    Ok(())
}

pub(super) fn run_backup_through_server(data_dir: &Path, output: &Path) -> anyhow::Result<()> {
    check_strata_backup_destination(data_dir, output)?;
    println!(
        "{} holds this store; backing up through it...",
        store_holder(data_dir)
    );
    let made = tokio::runtime::Runtime::new()?
        .block_on(vestige_mcp::attach::call_tool(data_dir, "maintain", json!({"action": "backup"})))
        .map_err(|err| {
            anyhow::anyhow!(
                "{err}. Stop the Vestige server and run `vestige backup` again, or ask your agent to run maintain backup."
            )
        })?;
    let made = made
        .get("path")
        .and_then(Value::as_str)
        .map(PathBuf::from)
        .ok_or_else(|| anyhow::anyhow!("the server's backup answer named no path: {made}"))?;
    println!("  {} {}", "Made:".dimmed(), made.display());
    println!("  {}   {}", "To:".dimmed(), output.display());
    if made != output {
        if output.is_dir() {
            fs::remove_dir(output)?;
        }
        if fs::rename(&made, output).is_err() {
            let staged = output.with_file_name(format!(
                ".{}.partial-{}",
                output.file_name().map_or_else(
                    || "backup".to_string(),
                    |n| n.to_string_lossy().into_owned()
                ),
                std::process::id()
            ));
            if let Err(err) =
                copy_dir_all(&made, &staged).and_then(|()| fs::rename(&staged, output))
            {
                let _ = fs::remove_dir_all(&staged);
                anyhow::bail!(
                    "failed to copy the backup to {}: {err}. The server's copy is still at {}",
                    output.display(),
                    made.display()
                );
            }
            fs::remove_dir_all(&made).with_context(|| {
                format!("copied the backup, but could not remove {}", made.display())
            })?;
        }
    }
    print_strata_backup_summary(data_dir, output);
    Ok(())
}

pub(super) fn copy_dir_all(from: &Path, to: &Path) -> std::io::Result<()> {
    fs::create_dir_all(to)?;
    set_unix_mode(to, 0o700)?;
    for entry in fs::read_dir(from)? {
        let entry = entry?;
        let target = to.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_dir_all(&entry.path(), &target)?;
        } else {
            let mut out = create_private_file(&target)?;
            set_unix_mode(&target, 0o600)?;
            std::io::copy(&mut fs::File::open(entry.path())?, &mut out)?;
            out.sync_all()?;
        }
    }
    Ok(())
}

pub(super) fn check_strata_backup_destination(
    data_dir: &Path,
    output: &Path,
) -> anyhow::Result<()> {
    let log_dir = data_dir.join("log");
    if let Ok(meta) = fs::metadata(output) {
        let empty_dir = meta.is_dir() && fs::read_dir(output)?.next().is_none();
        anyhow::ensure!(
            empty_dir,
            "{} already exists. A Strata backup is a new directory; pass a path that does not exist yet (or an empty directory) so no older files mix into the copy.",
            output.display()
        );
    }
    let canonical_log = fs::canonicalize(&log_dir).unwrap_or_else(|_| log_dir.clone());
    anyhow::ensure!(
        !resolve_existing_prefix(output)?.starts_with(&canonical_log),
        "{} is inside the live log {}; pick a destination outside log/",
        output.display(),
        log_dir.display()
    );
    ensure_parent_dir(output)?;
    Ok(())
}

pub(super) fn print_strata_backup_summary(data_dir: &Path, output: &Path) {
    let files = fs::read_dir(output.join("log")).map_or(0, |entries| entries.flatten().count());
    println!(
        "\n{}",
        format!(
            "Backup complete: {} ({}, {files} files in log/)",
            output.display(),
            format_size(path_size(output))
        )
        .green()
        .bold()
    );
    println!(
        "  {} log/{}",
        "Contains:".dimmed(),
        if output.join("store.meta").exists() {
            " and store.meta"
        } else {
            ""
        }
    );
    let db_path = data_dir.join("vestige.db");
    if vestige_mcp::v3_launch::db_present(&db_path) {
        println!(
            "  {} {} is the v3 file kept after the upgrade, not the live store; it was not copied.",
            "Not copied:".dimmed(),
            db_path.display()
        );
    }
    let keys: Vec<&str> = ["receipt-signing.key", "actor.key"]
        .into_iter()
        .filter(|name| data_dir.join(name).is_file())
        .collect();
    if !keys.is_empty() {
        println!(
            "  {} {} beside log/ in {} (keep them with the data directory).",
            "Not copied:".dimmed(),
            keys.join(", "),
            data_dir.display()
        );
    }
    println!(
        "  {} stop Vestige, then copy {} into the data directory in place of its log/.",
        "Restore:".dimmed(),
        output.join("log").display()
    );
}
