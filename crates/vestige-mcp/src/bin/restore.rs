#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "vestige-restore CLI reports restore progress to stdout and usage errors to stderr"
)]

#[cfg(all(target_os = "linux", target_env = "gnu"))]
#[path = "../glibc_compat.rs"]
mod glibc_compat;

use std::path::PathBuf;
use vestige_core::{IngestInput, SourceEnvelope};

const USAGE: &str = "Vestige Restore\n\nUSAGE:\n    vestige-restore <backup.json>\n\nOPTIONS:\n    -h, --help       Print help information\n    -V, --version    Print version information";

#[derive(serde::Deserialize)]
struct BackupWrapper {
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

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let Some(first_arg) = args.get(1) else {
        eprintln!("{USAGE}");
        std::process::exit(1);
    };
    match first_arg.as_str() {
        "-h" | "--help" => {
            println!("{USAGE}");
            return Ok(());
        }
        "-V" | "--version" => {
            println!("vestige-restore {}", env!("CARGO_PKG_VERSION"));
            return Ok(());
        }
        _ => {}
    }
    if let Some(extra) = args.get(2) {
        eprintln!("Unexpected extra argument: {extra}\n{USAGE}");
        std::process::exit(1);
    }

    let backup_path = PathBuf::from(first_arg);
    println!("Loading backup from: {}", backup_path.display());

    let wrapper: Vec<BackupWrapper> =
        serde_json::from_str(&std::fs::read_to_string(&backup_path)?)?;
    let first = wrapper
        .first()
        .ok_or_else(|| anyhow::anyhow!("backup wrapper array is empty — nothing to restore"))?;
    let memories = serde_json::from_str::<RecallResult>(&first.text)?.results;

    println!("Found {} memories to restore", memories.len());
    println!("Initializing storage...");
    let dir = match std::env::var_os("VESTIGE_DATA_DIR").filter(|v| !v.is_empty()) {
        Some(v) => PathBuf::from(v),
        None => vestige_core::data_dir::default_data_dir()
            .ok_or_else(|| anyhow::anyhow!("Could not determine project directories"))?,
    };
    vestige_mcp::v3_launch::upgrade_or_refuse(&dir.join("vestige.db"))?;
    std::fs::create_dir_all(&dir)?;
    let Some(serve_lock) = vestige_mcp::attach::try_serve_lock(&dir)? else {
        anyhow::bail!(
            "a Vestige server is serving {}. vestige-restore writes to the log directly and the log has one writer: quit the apps running Vestige (and stop the dashboard agent if you run one), then run vestige-restore again.",
            dir.display()
        );
    };
    let serve_lock = std::sync::Arc::new(serve_lock);
    let _serve_lock = std::sync::Arc::clone(&serve_lock);
    let storage = vestige_mcp::strata_memory::open_with_serve_lock(&dir, serve_lock)?;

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
        restore_env.synced_at = Some(chrono::Utc::now());
        let input = IngestInput {
            content: memory.content.clone(),
            node_type: memory.node_type.unwrap_or_else(|| "fact".to_string()),
            source: Some(restore_src),
            tags: memory.tags.unwrap_or_default(),
            source_envelope: Some(restore_env),
            ..Default::default()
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
            Ok(_) => {
                success_count += 1;
                println!(
                    "[{}/{}] OK: {}",
                    i + 1,
                    total,
                    truncate(&memory.content, 60)
                );
            }
            Err(e) => println!("[{}/{}] FAIL: {e}", i + 1, total),
        }
    }

    println!("\nRestore complete: {success_count}/{total} memories restored");
    let stats = storage.get_stats()?;
    println!("Total nodes: {}", stats.total_nodes);
    println!("With embeddings: {}", stats.nodes_with_embeddings);
    Ok(())
}

fn truncate(s: &str, max_chars: usize) -> String {
    let s = s.replace('\n', " ");
    if s.chars().count() <= max_chars {
        s
    } else {
        format!("{}...", s.chars().take(max_chars).collect::<String>())
    }
}
