use super::{
    CLI_DATA_DIR, Context, IngestInput, PathBuf, SourceEnvelope, TtyColorize, Utc, Value, env,
    fetch_all_nodes, home_dir, is_strata, kv, open_storage, open_storage_readonly, print_json,
};

pub(super) fn run_stats(show_tagging: bool, show_states: bool) -> anyhow::Result<()> {
    let storage = open_storage()?;
    let stats = storage.get_stats()?;

    println!("{}\n", "=== Vestige Memory Statistics ===".cyan().bold());
    kv("Total Memories", stats.total_nodes);
    kv("Due for Review", stats.nodes_due_for_review);
    kv(
        "Average Retention",
        format!("{:.1}%", stats.average_retention * 100.0),
    );
    kv(
        "Average Storage Strength",
        format!("{:.2}", stats.average_storage_strength),
    );
    kv(
        "Average Retrieval Strength",
        format!("{:.2}", stats.average_retrieval_strength),
    );
    kv("With Embeddings", stats.nodes_with_embeddings);
    if let Some(model) = &stats.active_embedding_model {
        kv("Active Embedding Model", model);
    }
    if let Some(model) = &stats.embedding_model {
        kv("Stored Embedding Model", model);
    }
    if stats.nodes_with_mismatched_embeddings > 0 {
        kv(
            "Mismatched Embeddings",
            stats.nodes_with_mismatched_embeddings,
        );
    }
    if let Some(oldest) = stats.oldest_memory {
        kv("Oldest Memory", oldest.format("%Y-%m-%d %H:%M:%S"));
    }
    if let Some(newest) = stats.newest_memory {
        kv("Newest Memory", newest.format("%Y-%m-%d %H:%M:%S"));
    }
    #[allow(
        clippy::cast_precision_loss,
        reason = "node counts fit comfortably within f64 52-bit mantissa"
    )]
    let embedding_coverage = if stats.total_nodes > 0 {
        (stats.nodes_with_active_embeddings as f64 / stats.total_nodes as f64) * 100.0
    } else {
        0.0
    };
    kv(
        "Active Embedding Coverage",
        format!("{embedding_coverage:.1}%"),
    );

    if show_tagging {
        println!("\n{}", "=== Retention Distribution ===".yellow().bold());
        let memories = fetch_all_nodes(&storage)?;
        let total = memories.len();
        if total > 0 {
            let high = memories
                .iter()
                .filter(|m| m.retention_strength >= 0.7)
                .count();
            let medium = memories
                .iter()
                .filter(|m| (0.4..0.7).contains(&m.retention_strength))
                .count();
            let low = memories
                .iter()
                .filter(|m| m.retention_strength < 0.4)
                .count();
            print_distribution_bar("High (>=70%)", high, total, "green");
            print_distribution_bar("Medium (40-70%)", medium, total, "yellow");
            print_distribution_bar("Low (<40%)", low, total, "red");
        } else {
            println!("{}", "No memories found.".dimmed());
        }
    }

    if show_states {
        println!(
            "\n{}",
            "=== Cognitive State Distribution ===".magenta().bold()
        );
        let memories = fetch_all_nodes(&storage)?;
        let total = memories.len();
        if total > 0 {
            let (mut active, mut dormant, mut silent, mut unavailable) = (0, 0, 0, 0);
            for m in &memories {
                let acc = m.retention_strength * 0.5
                    + m.retrieval_strength * 0.3
                    + m.storage_strength * 0.2;
                if acc >= 0.7 {
                    active += 1;
                } else if acc >= 0.4 {
                    dormant += 1;
                } else if acc >= 0.1 {
                    silent += 1;
                } else {
                    unavailable += 1;
                }
            }
            print_distribution_bar("Active", active, total, "green");
            print_distribution_bar("Dormant", dormant, total, "yellow");
            print_distribution_bar("Silent", silent, total, "red");
            print_distribution_bar("Unavailable", unavailable, total, "magenta");
            println!("\n{}", "State Thresholds:".dimmed());
            println!("  {} >= 0.70 accessibility", "Active".green());
            println!("  {} >= 0.40 accessibility", "Dormant".yellow());
            println!("  {} >= 0.10 accessibility", "Silent".red());
            println!("  {} < 0.10 accessibility", "Unavailable".magenta());
        } else {
            println!("{}", "No memories found.".dimmed());
        }
    }
    Ok(())
}

pub(super) fn print_distribution_bar(label: &str, count: usize, total: usize, color: &str) {
    #[allow(
        clippy::cast_precision_loss,
        reason = "distribution counts fit within f64 52-bit mantissa"
    )]
    let percentage = if total > 0 {
        (count as f64 / total as f64) * 100.0
    } else {
        0.0
    };
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "percentage is clamped to [0, 100] and bar_width is 30"
    )]
    let filled = ((percentage.clamp(0.0, 100.0) / 100.0) * 30.0) as usize;
    let bar = format!(
        "{}{}",
        "#".repeat(filled),
        "-".repeat(30_usize.saturating_sub(filled))
    );
    let colored_bar = match color {
        "green" => bar.green(),
        "yellow" => bar.yellow(),
        "red" => bar.red(),
        "magenta" => bar.magenta(),
        _ => bar.white(),
    };
    println!("  {label:15} [{colored_bar:30}] {count:>4} ({percentage:>5.1}%)");
}

pub(super) fn run_health() -> anyhow::Result<()> {
    let storage = open_storage_readonly()?;
    let stats = storage.get_stats()?;
    let strata = is_strata(&storage);

    println!("{}\n", "=== Vestige Health Check ===".cyan().bold());
    let (status, colored_status) = if stats.total_nodes == 0 {
        ("EMPTY", "EMPTY".white().bold())
    } else if stats.average_retention < 0.3 {
        ("CRITICAL", "CRITICAL".red().bold())
    } else if stats.average_retention < 0.5 {
        ("DEGRADED", "DEGRADED".yellow().bold())
    } else {
        ("HEALTHY", "HEALTHY".green().bold())
    };
    kv("Status", colored_status);
    println!("{}: {}", "Total Memories".white(), stats.total_nodes);
    println!(
        "{}: {}",
        "Due for Review".white(),
        stats.nodes_due_for_review
    );
    println!(
        "{}: {:.1}%",
        "Average Retention".white(),
        stats.average_retention * 100.0
    );

    #[allow(
        clippy::cast_precision_loss,
        reason = "node counts fit comfortably within f64 52-bit mantissa"
    )]
    let embedding_coverage = if stats.total_nodes > 0 {
        (stats.nodes_with_active_embeddings as f64 / stats.total_nodes as f64) * 100.0
    } else {
        0.0
    };
    if strata {
        println!(
            "{}: {}",
            "Retrieval".white(),
            "exact handles only (Strata log: no embeddings, no keyword search)".yellow()
        );
    } else {
        println!(
            "{}: {embedding_coverage:.1}%",
            "Active Embedding Coverage".white()
        );
        println!(
            "{}: {}",
            "Embedding Service".white(),
            "removed from this build (keyword search only)".yellow()
        );
    }

    let mut warnings = Vec::new();
    if stats.average_retention < 0.5 && stats.total_nodes > 0 {
        warnings.push(if strata {
            "Low average retention - review the memories you still need"
        } else {
            "Low average retention - consider running consolidation or reviewing memories"
        });
    }
    if stats.nodes_due_for_review > 10 {
        warnings.push("Many memories are due for review");
    }
    if !strata {
        if stats.total_nodes > 0 && stats.nodes_with_active_embeddings == 0 {
            warnings.push(if vestige_mcp::embeddings_compiled_in() {
                "No active-model embeddings generated - semantic search unavailable"
            } else {
                "Built without embeddings - semantic search is unavailable in this build by construction"
            });
        }
        if embedding_coverage < 50.0 && stats.total_nodes > 10 {
            warnings.push("Low embedding coverage - run consolidation to improve semantic search");
        }
        if stats.nodes_with_mismatched_embeddings > 0 {
            warnings.push("Stored embeddings from another model are present - run consolidation after changing embedding models");
        }
    }
    if !warnings.is_empty() {
        println!("\n{}", "Warnings:".yellow().bold());
        for w in &warnings {
            println!("  {} {}", "!".yellow().bold(), w.yellow());
        }
    }

    let mut recommendations = Vec::new();
    if status == "CRITICAL" {
        recommendations
            .push("CRITICAL: Many memories have very low retention. Review important memories.");
    }
    if stats.nodes_due_for_review > 5 {
        recommendations.push("Review due memories to strengthen retention.");
    }
    if !strata && stats.nodes_with_active_embeddings < stats.total_nodes {
        recommendations.push("Run 'vestige consolidate' to generate active-model embeddings for better semantic search.");
    }
    if !strata && stats.total_nodes > 100 && stats.average_retention < 0.7 {
        recommendations.push("Consider running periodic consolidation to maintain memory health.");
    }
    if recommendations.is_empty() && status == "HEALTHY" {
        recommendations.push("Memory system is healthy!");
    }

    println!("\n{}", "Recommendations:".cyan().bold());
    for rec in &recommendations {
        let (icon, text) = if rec.starts_with("CRITICAL") {
            ("!".red().bold(), rec.red())
        } else {
            (">".cyan(), (*rec).to_string())
        };
        println!("  {icon} {text}");
    }
    Ok(())
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
pub(super) fn run_reflex(since: String, replay: Vec<PathBuf>) -> anyhow::Result<()> {
    let view = if replay.is_empty() {
        vestige_mcp::tools::reflex::report(&cli_data_dir()?, &since)
    } else {
        vestige_mcp::tools::reflex::replay(&replay)
    };
    print_json(&view)
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
pub(super) fn run_coach(replay: Vec<PathBuf>) -> anyhow::Result<()> {
    print_json(&vestige_mcp::tools::reflex::coach_replay_jsonl(&replay))
}

pub(super) fn cli_data_dir() -> anyhow::Result<PathBuf> {
    if let Some(path) = CLI_DATA_DIR.get() {
        return Ok(path.clone());
    }
    if let Some(value) = env::var_os("VESTIGE_DATA_DIR") {
        let s = value.to_string_lossy();
        let trimmed = s.trim();
        if !trimmed.is_empty() {
            return Ok(expand_tilde(PathBuf::from(trimmed)));
        }
    }
    vestige_core::data_dir::default_data_dir()
        .ok_or_else(|| anyhow::anyhow!("Could not determine project directories"))
}

pub(super) fn expand_tilde(path: PathBuf) -> PathBuf {
    let mut components = path.components();
    if matches!(components.next(), Some(std::path::Component::Normal(first)) if first == "~") {
        let rest = components.as_path().to_path_buf();
        return home_dir().map(|h| h.join(rest)).unwrap_or(path);
    }
    path
}

pub(super) fn cli_db_path() -> anyhow::Result<PathBuf> {
    Ok(cli_data_dir()?.join("vestige.db"))
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
pub(super) fn run_universal_import(
    store: Option<String>,
    list_sources: bool,
    collection: String,
    source_file: Option<PathBuf>,
    resume: Option<PathBuf>,
    dry_run: bool,
) -> anyhow::Result<()> {
    if list_sources {
        for entry in strata::import::STORE_CATALOG {
            println!(
                "{:<22} | {:<22} | {:<24} | {}",
                entry.slug,
                entry.family.code(),
                entry.driver,
                entry.display_name
            );
        }
        return Ok(());
    }
    let slug = store.ok_or_else(|| {
        anyhow::anyhow!(
            "store slug required (or pass `--list-sources` to inspect supported stores)"
        )
    })?;
    let cat = strata::import::lookup_catalog(&slug).ok_or_else(|| {
        anyhow::anyhow!("unknown store '{slug}'; run `vestige import --list-sources`")
    })?;
    let file_path = source_file.ok_or_else(|| {
        anyhow::anyhow!("`--source-file <path>` required to pull snapshot records for '{slug}'")
    })?;
    let resume_checkpoint = resume
        .map(|p| {
            strata::import::ImportCheckpoint::load_from_file(&p)
                .with_context(|| format!("failed to load checkpoint {}", p.display()))
        })
        .transpose()?;

    let connector = strata::import::JsonlSnapshotConnector::new(cat.slug, cat.family, &file_path);
    let out = strata::import::run_import(
        &connector,
        &collection,
        strata::import::ImportOptions {
            git_index: None,
            resume_checkpoint,
            stop_after_pages: None,
        },
    );

    if !dry_run {
        // Validate every RULE: line BEFORE writing any imported frame to Strata.
        let mut prepared_frames = Vec::with_capacity(out.frames.len());
        for frame in &out.frames {
            if frame.quarantined.is_some() {
                prepared_frames.push((frame, Vec::new(), true));
                continue;
            }
            let mut tags = vec![
                format!("import:{}", out.receipt.connector_slug),
                format!("source_id:{}", frame.source_id),
            ];
            if let Some(commit) = &frame.commit_anchor {
                tags.push(format!("commit:{commit}"));
            }
            if !frame.metadata_json.is_empty()
                && let Ok(raw_v) = serde_json::from_str::<Value>(&frame.metadata_json)
                && let Some(raw_tags) = raw_v.get("tags").and_then(Value::as_array)
            {
                for t in raw_tags.iter().filter_map(Value::as_str) {
                    let clean = t.trim().to_string();
                    if !clean.is_empty() && !tags.contains(&clean) {
                        tags.push(clean);
                    }
                }
            }
            vestige_hook::rules::validate_rule_lines_with_authority(&frame.text, &tags)
                .map_err(|e| anyhow::anyhow!("INVALID_RULE_SYNTAX: {e}"))?;
            prepared_frames.push((frame, tags, false));
        }

        let storage = open_storage()?;
        vestige_mcp::tools::reflex::ensure_compiled_rules_bootstrapped(storage.as_ref());
        let now_ms = Utc::now().timestamp_millis();
        for (frame, tags, is_q) in prepared_frames {
            if is_q {
                let _ = vestige_mcp::provenance_log::quarantine(storage.as_ref(), &frame.text);
                continue;
            }
            let mut env = SourceEnvelope::default();
            env.source_system = Some(out.receipt.connector_slug.clone());
            env.source_id = Some(frame.source_id.clone());
            env.source_project = Some(collection.clone());
            env.content_hash = Some(frame.frame_hash.clone());
            env.synced_at = Some(Utc::now());
            let ingested = storage.ingest(IngestInput {
                content: frame.text.clone(),
                node_type: "fact".to_string(),
                source: Some(frame.writer_id.clone()),
                tags,
                source_envelope: Some(env),
                ..Default::default()
            })?;
            let _ = vestige_hook::rules::upsert_memory_rules(
                storage.data_dir(),
                &ingested.id,
                &ingested.content,
                &ingested.node_type,
                &ingested.tags,
                "user",
                now_ms,
            )
            .map_err(|e| anyhow::anyhow!(e))?;
        }
        vestige_mcp::tools::reflex::sync_offline_lessons_snapshot(storage.as_ref());
    }
    print_json(&out.receipt)
}
