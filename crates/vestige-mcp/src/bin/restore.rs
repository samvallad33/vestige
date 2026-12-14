// Supplies the `__isoc23_*` and `__cxa_call_terminate` symbols that the
// statically linked ONNX Runtime archive imports from glibc >= 2.38 and
// libstdc++ >= GCC 13. Compiled into each binary root rather than into the
// library so the definitions are always part of the final link instead of
// being subject to archive member selection. See the module docs.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
#[path = "../glibc_compat.rs"]
mod glibc_compat;

use std::path::PathBuf;
use vestige_core::IngestInput;

#[derive(serde::Deserialize)]
struct BackupWrapper {
    #[serde(rename = "type")]
    _type: String,
    text: String,
}

#[derive(serde::Deserialize)]
struct RecallResult {
    results: Vec<MemoryBackup>,
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct MemoryBackup {
    content: String,
    #[serde(alias = "node_type")]
    node_type: Option<String>,
    tags: Option<Vec<String>>,
    source: Option<String>,
    scope: Option<String>,
}

#[allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "vestige-restore CLI reports restore progress to stdout and usage errors to stderr"
)]
fn main() -> anyhow::Result<()> {
    // Parse args
    let args: Vec<String> = std::env::args().collect();
    let Some(first_arg) = args.get(1) else {
        print_usage_stderr();
        std::process::exit(1);
    };
    if matches!(first_arg.as_str(), "-h" | "--help") {
        print_usage_stdout();
        return Ok(());
    }
    if matches!(first_arg.as_str(), "-V" | "--version") {
        println!("vestige-restore {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    if let Some(extra) = args.get(2) {
        eprintln!("Unexpected extra argument: {extra}");
        print_usage_stderr();
        std::process::exit(1);
    }

    let backup_path = PathBuf::from(first_arg);
    println!("Loading backup from: {}", backup_path.display());

    // Read and parse backup
    let backup_content = std::fs::read_to_string(&backup_path)?;
    let wrapper: Vec<BackupWrapper> = serde_json::from_str(&backup_content)?;
    // Guard the index: an empty backup array would panic on wrapper[0].
    let first = wrapper
        .first()
        .ok_or_else(|| anyhow::anyhow!("backup wrapper array is empty — nothing to restore"))?;
    let recall_result: RecallResult = serde_json::from_str(&first.text)?;
    let memories = recall_result.results;

    println!("Found {} memories to restore", memories.len());

    println!("Initializing storage...");
    // Same data directory as vestige-mcp and vestige: VESTIGE_DATA_DIR, then
    // the platform directory.
    let dir = match std::env::var_os("VESTIGE_DATA_DIR").filter(|value| !value.is_empty()) {
        Some(value) => PathBuf::from(value),
        None => vestige_core::data_dir::default_data_dir()
            .ok_or_else(|| anyhow::anyhow!("Could not determine project directories"))?,
    };
    // A v3 store is upgraded first. Opening a Strata log beside an
    // un-upgraded vestige.db would create an empty log, and every later
    // launch would then skip the import and strand the v3 memories.
    vestige_mcp::v3_launch::upgrade_or_refuse(&dir.join("vestige.db"))?;
    std::fs::create_dir_all(&dir)?;
    // The log has one writer. While a Vestige server holds the store, a
    // second writer here loses acknowledged writes.
    let Some(_serve_lock) = vestige_mcp::attach::try_serve_lock(&dir)? else {
        anyhow::bail!(
            "a Vestige server is serving {}. vestige-restore writes to the log directly and the log has one writer: quit the apps running Vestige (and stop the dashboard agent if you run one), then run vestige-restore again.",
            dir.display()
        );
    };
    let storage = vestige_mcp::strata_memory::open(&dir)?;

    println!("Ingesting memories...\n");

    let total = memories.len();
    let mut success_count = 0;

    for (i, memory) in memories.into_iter().enumerate() {
        let restore_src = memory
            .source
            .clone()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "vestige-restore".to_string());
        let mut restore_env = vestige_core::SourceEnvelope::default();
        restore_env.source_system = Some(restore_src.clone());
        restore_env.source_id = Some(strata::store::canonical::canonical_hash_hex(
            &memory.content,
        ));
        restore_env.source_project.clone_from(&memory.scope);
        restore_env.synced_at = Some(chrono::Utc::now());
        let input = IngestInput {
            content: memory.content.clone(),
            node_type: memory.node_type.unwrap_or_else(|| "fact".to_string()),
            source: Some(restore_src),
            sentiment_score: 0.0,
            sentiment_magnitude: 0.0,
            tags: memory.tags.unwrap_or_default(),
            valid_from: None,
            valid_until: None,
            validity_inferred: false,
            source_envelope: Some(restore_env),
        };

        let res = match memory
            .scope
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(sc) => storage.ingest_in_scope(input, sc),
            None => storage.ingest(input),
        };
        match res {
            Ok(_node) => {
                success_count += 1;
                println!(
                    "[{}/{}] OK: {}",
                    i + 1,
                    total,
                    truncate(&memory.content, 60)
                );
            }
            Err(e) => {
                println!("[{}/{}] FAIL: {}", i + 1, total, e);
            }
        }
    }

    println!("\nRestore complete: {success_count}/{total} memories restored");

    // Show stats
    let stats = storage.get_stats()?;
    println!("Total nodes: {}", stats.total_nodes);
    println!("With embeddings: {}", stats.nodes_with_embeddings);

    Ok(())
}

#[allow(
    clippy::print_stdout,
    reason = "vestige-restore --help writes usage to stdout"
)]
fn print_usage_stdout() {
    println!("{}", usage());
}

#[allow(
    clippy::print_stderr,
    reason = "vestige-restore invalid args writes usage to stderr"
)]
fn print_usage_stderr() {
    eprintln!("{}", usage());
}

fn usage() -> &'static str {
    "Vestige Restore\n\nUSAGE:\n    vestige-restore <backup.json>\n\nOPTIONS:\n    -h, --help       Print help information\n    -V, --version    Print version information"
}

/// Truncate a string for display (UTF-8 safe)
fn truncate(s: &str, max_chars: usize) -> String {
    let s = s.replace('\n', " ");
    if s.chars().count() <= max_chars {
        s
    } else {
        let truncated: String = s.chars().take(max_chars).collect();
        format!("{truncated}...")
    }
}
