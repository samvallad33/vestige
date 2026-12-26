use super::{
    BufWriter, KnowledgeNode, NaiveDate, PathBuf, TtyColorize, Value, Write, create_private_file,
    ensure_parent_dir, fetch_all_nodes, format_size, fs, is_strata, jarr, json, jstr, jval, kv,
    open_storage, open_storage_readonly, parse_csv_tags, print_json,
};

pub(super) fn run_selftest() -> anyhow::Result<()> {
    println!("{}\n", "=== Planted-Cause Selftest ===".cyan().bold());
    let storage = open_storage()?;
    let result = tokio::runtime::Runtime::new()?
        .block_on(vestige_mcp::tools::selftest::execute(&storage, None))
        .map_err(|e| anyhow::anyhow!(e))?;

    let is_recorded = jstr(&result, "kind", "") == "recorded_edge_walk";
    let passed = if is_recorded {
        jval(&result, "all_passed") == &Value::Bool(true)
    } else {
        jval(&result, "hits") == jval(&result, "rounds")
            && jval(&result, "gap_calibration") == &Value::Bool(true)
    };
    if is_recorded {
        let line = format!(
            "recorded-edge walk: {}/{} checks passed",
            jval(&result, "checks_passed"),
            jval(&result, "checks_total")
        );
        println!(
            "{}",
            if passed {
                line.green().bold()
            } else {
                line.yellow()
            }
        );
        println!(
            "{}",
            format!(
                "(live store touched: {}; temp log deleted: {})",
                jval(&result, "live_store_touched"),
                jval(&result, "temp_store_deleted")
            )
            .dimmed()
        );
    } else {
        if passed {
            println!(
                "{}",
                format!(
                    "hit@1 {}/{} · hit@3 {}/{} · gap calibration OK",
                    jval(&result, "hits"),
                    jval(&result, "rounds"),
                    jval(&result, "hit_at_3"),
                    jval(&result, "rounds")
                )
                .green()
                .bold()
            );
        } else {
            println!(
                "{}",
                format!(
                    "hit@1 {}/{} · hit@3 {}/{} · gap calibration {}",
                    jval(&result, "hits"),
                    jval(&result, "rounds"),
                    jval(&result, "hit_at_3"),
                    jval(&result, "rounds"),
                    jval(&result, "gap_calibration")
                )
                .yellow()
            );
        }
        println!("{}", "(live store untouched; temp copy deleted)".dimmed());
    }
    println!();
    print_json(&result)?;
    anyhow::ensure!(
        passed,
        "selftest failed: not every check passed (see the result above)"
    );
    Ok(())
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
pub(super) fn run_forgotten_lesson(
    failure_id: String,
    scope: Option<String>,
    json_out: bool,
) -> anyhow::Result<()> {
    let storage = open_storage_readonly()?;
    let result = tokio::runtime::Runtime::new()?
        .block_on(vestige_mcp::tools::forgotten_lesson::execute(
            &storage,
            Some(json!({"failure_id": failure_id, "scope": scope})),
        ))
        .map_err(|e| anyhow::anyhow!(e))?;
    if json_out {
        return print_json(&result);
    }

    println!("{}\n", "=== Forgotten Lessons ===".cyan().bold());
    let strata = is_strata(&storage);
    let lessons = jarr(&result, "forgotten_lessons");
    if lessons.is_empty() {
        println!(
            "{}",
            if strata {
                "No decayed lesson is reached from this failure over recorded causal edges."
            } else {
                "No decayed lesson shares an anchor with this failure."
            }
            .dimmed()
        );
    } else {
        for lesson in lessons {
            let link = if strata {
                let hops: Vec<String> = jarr(lesson, "edge_path")
                    .iter()
                    .map(|hop| {
                        format!(
                            "{} -[{}]-> {}",
                            jstr(hop, "source_id", "?"),
                            jstr(hop, "link_type", "?"),
                            jstr(hop, "target_id", "?")
                        )
                    })
                    .collect();
                format!("edges {}", hops.join(", "))
            } else {
                format!("anchor {}", jstr(lesson, "shared_anchor", "?"))
            };
            println!(
                "  {} · retention {}% · {}",
                jstr(lesson, "lesson_id", "?").default_color(),
                jval(lesson, "retention_pct").to_string().yellow(),
                link.cyan(),
            );
            let preview = jstr(lesson, "content_preview", "");
            if !preview.is_empty() {
                println!("    {}", preview.dimmed());
            }
        }
        println!(
            "\n{}",
            "Recorded fixes the store can no longer retrieve — review before relearning.".dimmed()
        );
    }
    Ok(())
}

#[derive(serde::Serialize)]
pub(super) struct ExportedMemory<'a> {
    #[serde(flatten)]
    pub(super) node: &'a KnowledgeNode,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) scope: Option<&'a str>,
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
pub(super) fn run_export(
    output: PathBuf,
    format: String,
    tags: Option<String>,
    since: Option<String>,
) -> anyhow::Result<()> {
    println!("{}\n", "=== Vestige Export ===".cyan().bold());
    anyhow::ensure!(
        format == "json" || format == "jsonl",
        "Invalid format '{format}'. Must be 'json' or 'jsonl'."
    );
    let since_date = match &since {
        Some(date_str) => {
            let naive = NaiveDate::parse_from_str(date_str, "%Y-%m-%d").map_err(|e| {
                anyhow::anyhow!("Invalid date '{date_str}': {e}. Use YYYY-MM-DD format.")
            })?;
            naive.and_hms_opt(0, 0, 0).map(|dt| dt.and_utc())
        }
        None => None,
    };
    let tag_filter = parse_csv_tags(tags.as_deref());
    let storage = open_storage_readonly()?;
    let all_nodes = fetch_all_nodes(&storage)?;
    let filtered: Vec<&KnowledgeNode> = all_nodes
        .iter()
        .filter(|node| {
            since_date.as_ref().is_none_or(|dt| node.created_at >= *dt)
                && tag_filter
                    .iter()
                    .all(|tag| node.tags.iter().any(|t| t == tag))
        })
        .collect();

    kv("Format", &format);
    if !tag_filter.is_empty() {
        kv("Tag filter", tag_filter.join(", "));
    }
    if let Some(ref date_str) = since {
        kv("Since", date_str);
    }
    kv(
        "Matching",
        format!("{} / {} total", filtered.len(), all_nodes.len()),
    );
    println!();

    ensure_parent_dir(&output)?;
    let scopes = vestige_mcp::strata_memory::node_scopes(storage.as_ref());
    let scoped = scopes.is_some();
    let exported: Vec<ExportedMemory<'_>> = filtered
        .iter()
        .map(|node| ExportedMemory {
            node,
            scope: scopes
                .as_ref()
                .and_then(|s| s.get(&node.id))
                .map(String::as_str),
        })
        .collect();

    let mut writer = BufWriter::new(create_private_file(&output)?);
    if format == "json" {
        serde_json::to_writer_pretty(&mut writer, &exported)?;
        writer.write_all(b"\n")?;
    } else {
        for node in &exported {
            serde_json::to_writer(&mut writer, node)?;
            writer.write_all(b"\n")?;
        }
    }
    writer.flush()?;

    let size_display = format_size(fs::metadata(&output)?.len());
    println!(
        "{}",
        format!(
            "Exported {} memories to {} ({format}, {size_display}){}",
            filtered.len(),
            output.display(),
            if scoped { ", each with its scope" } else { "" }
        )
        .green()
        .bold()
    );
    Ok(())
}
