use super::*;

pub(super) fn run_recall(
    query: Option<String>,
    handle: Option<String>,
    depth: i64,
    json_out: bool,
) -> anyhow::Result<()> {
    use vestige_mcp::cognitive::CognitiveEngine;

    let storage = open_storage_readonly()?;
    let rt = tokio::runtime::Runtime::new()?;
    let recall_handle = |args: Value| -> anyhow::Result<Value> {
        let cognitive = Arc::new(tokio::sync::Mutex::new(CognitiveEngine::new()));
        rt.block_on(vestige_mcp::tools::recall::execute(
            &storage,
            &cognitive,
            &vestige_core::OutputConfig::default(),
            Some(args),
        ))
        .map_err(|e| anyhow::anyhow!("recall error: {e}"))
    };

    if let Some(handle) = handle {
        return print_handle_recall(
            &handle,
            &recall_handle(json!({ "handle": handle }))?,
            json_out,
        );
    }
    let query = query.context("pass a QUERY or --handle")?;
    if is_strata(&storage) {
        return print_handle_recall(&query, &recall_handle(json!({ "query": query }))?, json_out);
    }

    let value = rt
        .block_on(async {
            let cognitive = Arc::new(tokio::sync::Mutex::new(CognitiveEngine::new()));
            cognitive.lock().await.hydrate(&storage);
            vestige_mcp::tools::cross_reference::execute(
                &storage,
                &cognitive,
                Some(json!({ "query": query, "depth": depth })),
            )
            .await
        })
        .map_err(|e| anyhow::anyhow!("recall error: {e}"))?;

    if json_out {
        return print_json(&value);
    }
    println!(
        "{}  intent={}  confidence={:.0}%  memories_analyzed={}",
        "Recall".cyan().bold(),
        jstr(&value, "intent", "Synthesis"),
        value
            .get("confidence")
            .and_then(Value::as_f64)
            .unwrap_or(0.0)
            * 100.0,
        value
            .get("memoriesAnalyzed")
            .and_then(Value::as_i64)
            .unwrap_or(0)
    );
    if let Some(rec) = value.get("recommended") {
        let ans = rec
            .get("answer_preview")
            .or_else(|| rec.get("preview"))
            .and_then(Value::as_str)
            .unwrap_or("");
        if !ans.is_empty() {
            println!("\n{}", "Recommended:".white().bold());
            for line in ans.lines().take(6) {
                println!("  {line}");
            }
        }
    }
    if let Some(ev) = value.get("evidence").and_then(Value::as_array) {
        println!("\n{} ({})", "Evidence".white().bold(), ev.len());
        for (i, e) in ev.iter().take(5).enumerate() {
            let pv: String = jstr(e, "preview", "")
                .replace('\n', " ")
                .chars()
                .take(78)
                .collect();
            println!("  {}. {pv}", i + 1);
        }
    }
    Ok(())
}

pub(super) const HANDLE_PRINT_LIMIT: usize = 20;

pub(super) fn print_handle_recall(
    handle: &str,
    value: &Value,
    json_out: bool,
) -> anyhow::Result<()> {
    if json_out {
        print_json(value)?;
    }
    let candidates: Vec<&str> = jarr(value, "candidates")
        .iter()
        .filter_map(|c| c.get("id").and_then(Value::as_str))
        .collect();
    match value.get("error").and_then(Value::as_str) {
        Some("ambiguous") => anyhow::bail!(
            "ambiguous: handle '{handle}' is a prefix of {} memory ids; pass a longer prefix or the full id. Candidates: {}",
            candidates.len(),
            candidates.join(", ")
        ),
        Some(error) => anyhow::bail!(
            "{error}: nothing matches handle '{handle}'. A handle is a memory id, a unique id prefix of 8+ characters, or an exact tag (case-sensitive); legacy SQLite stores also resolve commit shas, files, symbols, tests and run ids."
        ),
        None => {}
    }
    if json_out {
        return Ok(());
    }

    let nodes = jarr(value, "nodes");
    println!(
        "{}  handle={handle}  kind={}  exact={}  {} memor{}",
        "Recall".cyan().bold(),
        jstr(value, "kind", "?"),
        jval(value, "exact"),
        nodes.len(),
        if nodes.len() == 1 { "y" } else { "ies" }
    );
    for node in nodes.iter().take(HANDLE_PRINT_LIMIT) {
        let tags: Vec<&str> = jarr(node, "tags")
            .iter()
            .filter_map(Value::as_str)
            .collect();
        println!(
            "\n{}  [{}]  {} {}",
            jstr(node, "id", "?").white().bold(),
            jstr(node, "type", "?"),
            "tags:".dimmed(),
            tags.join(", ")
        );
        println!("  {}", truncate(jstr(node, "content", ""), 300));
    }
    if nodes.len() > HANDLE_PRINT_LIMIT {
        println!(
            "\n  {} ... and {} more (pass --json for every memory)",
            "".dimmed(),
            nodes.len() - HANDLE_PRINT_LIMIT
        );
    }

    let neighbors = jarr(value, "neighbors");
    println!(
        "\n{} ({})",
        "Recorded edges, one hop".white().bold(),
        neighbors.len()
    );
    for edge in neighbors {
        println!(
            "  {} -[{}]-> {}  {}",
            jstr(edge, "from", "?"),
            jstr(edge, "link_type", "?"),
            jstr(edge, "to", "?"),
            truncate(edge.get("node").map_or("", |n| jstr(n, "content", "")), 70).dimmed()
        );
    }
    Ok(())
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
pub(super) fn run_project(
    out: PathBuf,
    format: String,
    scope: String,
    min_retention: f64,
    max_items: usize,
    write: bool,
    json_out: bool,
) -> anyhow::Result<()> {
    use vestige_core::projection::{self, ProjectionFormat, ProjectionOptions};

    let format = ProjectionFormat::parse(&format)
        .ok_or_else(|| anyhow::anyhow!("unknown format '{format}'; use claude-md or memory-md"))?;
    let storage = open_storage_readonly()?;
    let projection = projection::project(
        &storage,
        &ProjectionOptions {
            scope: scope.clone(),
            format,
            min_retention: min_retention.clamp(0.0, 1.0),
            max_items: max_items.clamp(1, 500),
        },
    )?;
    let existed = out.exists();
    let existing = if existed {
        fs::read_to_string(&out)?
    } else {
        String::new()
    };
    let new_text = projection::splice(&existing, &projection.region);
    let diff = projection::line_diff(&existing, &new_text);
    let (added, removed) = projection::diff_summary(&diff);

    if write && (added > 0 || removed > 0) {
        projection::write_projection(&out, existed.then_some(existing.as_str()), &new_text)?;
    }
    if json_out {
        return print_json(&json!({
            "path": out.display().to_string(),
            "format": format.label(),
            "scope": scope,
            "itemCount": projection.items.len(),
            "items": projection.items.iter().map(|i| json!({"id": i.id, "nodeType": i.node_type, "tags": i.tags})).collect::<Vec<_>>(),
            "added": added,
            "removed": removed,
            "written": write && (added > 0 || removed > 0),
        }));
    }
    if added == 0 && removed == 0 {
        println!(
            "{} already holds this projection ({} memories from scope {scope}); nothing to change.",
            out.display(),
            projection.items.len()
        );
    } else if write {
        println!(
            "Wrote {} memories from scope {scope} into the fenced region of {} (+{added} -{removed} lines). Everything outside the fence is untouched.",
            projection.items.len(),
            out.display()
        );
    } else {
        println!(
            "Projection of {} memories from scope {scope} for {} (+{added} -{removed} lines). Re-run with --write to apply; only the fenced region changes.\n",
            projection.items.len(),
            out.display()
        );
        print!("{}", projection::unified(&diff, 400));
    }
    Ok(())
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
pub(super) fn run_ghostlink_propose(
    storage: &Arc<Storage>,
    limit: i32,
    lens: Option<String>,
    tags: Option<String>,
    scope: Option<String>,
    json_out: bool,
) -> anyhow::Result<()> {
    use vestige_mcp::strata_memory::ghostlink::{Lens, ProposeRequest, propose};
    let lens = Lens::parse(lens.as_deref()).map_err(|e| anyhow::anyhow!(e))?;
    let scope = scope.map(|s| s.trim().to_string());
    anyhow::ensure!(
        !scope.as_deref().is_some_and(str::is_empty),
        "--scope must not be empty"
    );
    let request = ProposeRequest {
        lens,
        scope: Some(scope.unwrap_or_else(|| vestige_core::DEFAULT_MEMORY_SCOPE.to_string())),
        tags: parse_csv_tags(tags.as_deref()),
        limit: usize::try_from(limit.clamp(1, 100)).unwrap_or(5),
        cursor: None,
        per_memory: strata::store::DEFAULT_PER_MEMORY_CAP,
    };
    let answer =
        propose(storage.as_ref(), &request).map_err(|e| anyhow::anyhow!("compose error: {e}"))?;
    let candidates = jarr(&answer, "candidates");
    if json_out {
        let pairs: Vec<Value> = candidates
            .iter()
            .map(|c| {
                json!({
                    "a_id": jval(c, "firstId"),
                    "b_id": jval(c, "secondId"),
                    "score": jval(c, "score"),
                    "novelty": jval(c, "noveltyScore"),
                    "bridge": jval(c, "bridgeScore"),
                    "trust": jval(c, "trustScore"),
                    "a": jval(c, "firstPreview"),
                    "b": jval(c, "secondPreview"),
                    "shared_tags": [],
                    "question": jval(c, "compositionQuestion"),
                    "reason": jval(c, "reason"),
                    "lens": jval(c, "lens"),
                    "lane": jval(c, "lane"),
                    "hops": jval(c, "hops"),
                    "pathMin": jval(c, "pathMin"),
                    "proof": jval(c, "proof"),
                })
            })
            .collect();
        if pairs.is_empty()
            && let Some(why) = answer
                .get("admission")
                .and_then(|a| a.get("emptyBecause"))
                .and_then(Value::as_str)
        {
            eprintln!("compose: {why}");
        }
        return print_json(&pairs);
    }
    let scope_label = request.scope.as_deref().unwrap_or("user");
    if candidates.is_empty() {
        let why = answer
            .get("admission")
            .and_then(|a| a.get("emptyBecause"))
            .and_then(Value::as_str)
            .unwrap_or("nothing qualifies under this lens");
        println!(
            "{}  {} lens: no pairs in scope {scope_label}: {why}",
            "Compose".magenta().bold(),
            lens.as_str()
        );
        return Ok(());
    }
    println!(
        "{}  {} lens: {} pair{} in scope {scope_label} (log seq {}; leads, not findings):\n",
        "Compose".magenta().bold(),
        lens.as_str(),
        candidates.len(),
        if candidates.len() == 1 { "" } else { "s" },
        jval(&answer, "headSeq")
    );
    for (i, c) in candidates.iter().enumerate() {
        let score = jval(c, "score")
            .as_f64()
            .map_or_else(|| "unmeasured".to_string(), |v| format!("{v:.2}"));
        println!(
            "{} {} / {}  [{score}]",
            format!("{}.", i + 1).cyan().bold(),
            jstr(c, "firstId", "?"),
            jstr(c, "secondId", "?")
        );
        println!("   A: {}", truncate(jstr(c, "firstPreview", ""), 70));
        println!("   B: {}", truncate(jstr(c, "secondPreview", ""), 70));
        println!("   why: {}", jstr(c, "reason", ""));
        if let Some(path) = c
            .get("proof")
            .and_then(|p| p.get("path"))
            .and_then(Value::as_array)
            .filter(|p| !p.is_empty())
        {
            let mut line = path
                .first()
                .map_or("?", |s| jstr(s, "from", "?"))
                .to_string();
            for step in path {
                let kind = jstr(step, "kind", "?");
                if step
                    .get("reversed")
                    .and_then(Value::as_bool)
                    .unwrap_or(false)
                {
                    let _ = write!(line, " <-{kind}- ");
                } else {
                    let _ = write!(line, " -{kind}-> ");
                }
                line.push_str(jstr(step, "to", "?"));
            }
            println!("   path: {line}");
        }
        let q = jstr(c, "compositionQuestion", "");
        if !q.is_empty() {
            println!("   Q: {q}");
        }
        println!();
    }
    Ok(())
}

pub(super) fn run_compose(
    limit: i32,
    lens: Option<String>,
    tags: Option<String>,
    scope: Option<String>,
    json_out: bool,
) -> anyhow::Result<()> {
    let storage = open_storage_readonly()?;
    let strata = is_strata(&storage);
    if strata {
        return run_ghostlink_propose(&storage, limit, lens, tags, scope, json_out);
    }
    anyhow::ensure!(
        lens.is_none(),
        "--lens needs a Strata log (Vestige 4.0); a legacy SQLite store has one engine"
    );
    let tag_vec = tags.as_deref().map(|t| parse_csv_tags(Some(t)));
    let scope = scope.map(|s| s.trim().to_string());
    anyhow::ensure!(
        !scope.as_deref().is_some_and(str::is_empty),
        "--scope must not be empty"
    );

    let candidates = storage
        .get_never_composed_candidates_in_scope(limit, tag_vec.as_deref(), scope.as_deref())
        .map_err(|e| anyhow::anyhow!("compose error: {e}"))?;
    let scope_label = scope.unwrap_or_else(|| {
        if strata {
            vestige_core::DEFAULT_MEMORY_SCOPE.to_string()
        } else {
            "every scope".to_string()
        }
    });

    if json_out {
        let arr: Vec<_> = candidates
            .iter()
            .map(|c| {
                json!({
                    "a_id": c.first_id,
                    "b_id": c.second_id,
                    "score": c.score,
                    "novelty": c.novelty_score,
                    "bridge": c.bridge_score,
                    "trust": c.trust_score,
                    "a": c.first_preview,
                    "b": c.second_preview,
                    "shared_tags": c.shared_tags,
                    "question": c.composition_question,
                    "reason": c.reason,
                })
            })
            .collect();
        return print_json(&arr);
    }
    if candidates.is_empty() {
        println!(
            "{}  no never-composed pairs in {scope_label} (try a wider --limit, another --scope, or remove --tags)",
            "Compose".magenta().bold()
        );
        return Ok(());
    }
    println!(
        "{}  {} never-composed pair{} in {scope_label}, linked by recorded causal edges but never composed:\n",
        "Compose".magenta().bold(),
        candidates.len(),
        if candidates.len() == 1 { "" } else { "s" }
    );
    for (i, c) in candidates.iter().enumerate() {
        let a: String = c
            .first_preview
            .replace('\n', " ")
            .chars()
            .take(70)
            .collect();
        let b: String = c
            .second_preview
            .replace('\n', " ")
            .chars()
            .take(70)
            .collect();
        println!(
            "{} {} {:.2}  (novelty {:.2}, bridge {:.2})",
            format!("{}.", i + 1).cyan().bold(),
            "score".white(),
            c.score,
            c.novelty_score,
            c.bridge_score
        );
        println!("   A: {a}");
        println!("   B: {b}");
        let q: String = c
            .composition_question
            .replace('\n', " ")
            .chars()
            .take(120)
            .collect();
        if !q.is_empty() {
            println!("   {} {}", "?".yellow().bold(), q.yellow());
        }
        println!();
    }
    Ok(())
}
