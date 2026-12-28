use super::{
    Arc, Command, Path, PathBuf, Storage, TtyColorize, Value, is_strata, jarr, json, jstr, jval,
    open_storage_readonly, print_json, truncate,
};

#[allow(
    clippy::too_many_arguments,
    reason = "CLI causal_walk handler maps flat clap subcommand flags cleanly"
)]
pub(super) fn run_causal_walk(
    failing_test: Option<String>,
    stack_frame: Option<String>,
    ci_run: Option<String>,
    logged_write: Option<String>,
    node_id: Option<String>,
    git_repo: Option<PathBuf>,
    worked_in: Option<String>,
    broke_in: Option<String>,
    lookback_days: i64,
    promote: bool,
    scope: String,
    json_out: bool,
) -> anyhow::Result<()> {
    use vestige_core::advanced::causal_walk as cw;

    let storage = open_storage_readonly()?;
    let node_id = node_id
        .map(|id| id.trim().to_string())
        .filter(|id| !id.is_empty());
    if is_strata(&storage) {
        let version_flags = [git_repo.is_some(), worked_in.is_some(), broke_in.is_some()];
        anyhow::ensure!(
            !version_flags.iter().any(|g| *g) || version_flags.iter().all(|g| *g),
            "causal-walk: a version range needs --git-repo, --worked-in and --broke-in together"
        );
        let complete_range = version_flags.iter().all(|g| *g);
        let name_based: Vec<&str> = [
            ("--ci-run", ci_run.is_some()),
            ("--git-repo", git_repo.is_some() && !complete_range),
            ("--worked-in", worked_in.is_some() && !complete_range),
            ("--broke-in", broke_in.is_some() && !complete_range),
        ]
        .into_iter()
        .filter_map(|(flag, given)| given.then_some(flag))
        .collect();
        if !name_based.is_empty() && node_id.is_none() {
            anyhow::bail!(
                "unavailable_in_4_0: causal-walk {} resolves through shared names, which are not recorded edges, so a Strata log cannot walk it by itself. Add --node-id <memory-id> (the memory that records this symptom) to walk from that memory, or pass --logged-write <memory-id> to walk a memory directly.",
                name_based.join(", ")
            );
        }
        let mut start_points: Vec<Value> = Vec::new();
        if let Some(name) = &failing_test {
            start_points.push(json!({"kind": "failing_test", "name": name, "node_id": node_id}));
        }
        if let Some(frame) = &stack_frame {
            start_points.push(json!({"kind": "stack_frame", "frame": frame, "node_id": node_id}));
        }
        if let Some(run_id) = &ci_run {
            start_points.push(json!({"kind": "ci_run", "run_id": run_id, "node_id": node_id}));
        }
        if let (Some(worked), Some(broke), Some(repo)) = (&worked_in, &broke_in, &git_repo) {
            start_points.push(json!({
                "kind": "version_range",
                "worked_in": worked,
                "broke_in": broke,
                "repo": repo.display().to_string(),
                "node_id": node_id,
            }));
        }
        if start_points.is_empty()
            && let Some(id) = &node_id
        {
            start_points.push(json!({"kind": "logged_write", "node_id": id}));
        }
        if let Some(id) = &logged_write {
            start_points.push(json!({"kind": "logged_write", "node_id": id}));
        }
        return run_causal_walk_strata(&storage, start_points, scope, json_out);
    }

    let mut start_points: Vec<cw::StartPoint> = Vec::new();
    if let Some(name) = failing_test {
        start_points.push(cw::StartPoint::FailingTest {
            name,
            node_id: node_id.clone(),
        });
    }
    if let Some(frame) = stack_frame {
        start_points.push(cw::StartPoint::StackFrame {
            frame,
            node_id: node_id.clone(),
        });
    }
    if let Some(run_id) = ci_run {
        start_points.push(cw::StartPoint::CiRun {
            run_id,
            node_id: node_id.clone(),
        });
    }
    if let Some(node_id) = logged_write {
        start_points.push(cw::StartPoint::LoggedWrite { node_id });
    }
    if let (Some(worked), Some(broke), Some(repo)) = (worked_in, broke_in, git_repo) {
        start_points.push(cw::StartPoint::VersionRange {
            worked_in: worked,
            broke_in: broke,
            repo: repo.display().to_string(),
            node_id: node_id.clone(),
        });
    }
    if start_points.is_empty()
        && let Some(id) = node_id
    {
        start_points.push(cw::StartPoint::LoggedWrite { node_id: id });
    }

    let request = cw::CausalWalkRequest {
        scope,
        start_points,
        lookback_days,
        scan_limit: 500,
    };
    let result = cw::walk_storage(&*storage, &request).map_err(anyhow::Error::msg)?;

    if json_out {
        let mut payload = serde_json::to_value(&result)?;
        if promote
            && !result.causes.is_empty()
            && let Some(obj) = payload.as_object_mut()
        {
            obj.insert(
                "promoted_edges".to_string(),
                serde_json::to_value(
                    cw::persist_evidence_edges(&*storage, &result).unwrap_or_default(),
                )?,
            );
        }
        return print_json(&payload);
    }

    println!("{}", "=== Causal Walk ===".magenta().bold());
    println!(
        "  {} hypotheses, not proven causes — investigate before attributing cause\n",
        "note:".dimmed()
    );

    if let Some(report) = &result.needs_report {
        println!("{}", "NEEDS REPORT (the walk refused):".yellow().bold());
        for m in &report.missing {
            println!("  {} {m}", "!".red());
        }
        println!("{}", "Provide one of:".white());
        for r in &report.required_start_points {
            println!("  {} {r}", "->".cyan());
        }
        return Ok(());
    }

    for (rank, cause) in result.causes.iter().enumerate() {
        println!(
            "{} {} score {:.2}",
            format!("#{}", rank + 1).green().bold(),
            cause.sha.as_deref().unwrap_or(&cause.id),
            cause.score
        );
        for hop in &cause.path {
            println!("  {} via {} — {}", "->".cyan(), hop.via, hop.hop);
        }
        println!(
            "  {} {}\n",
            "anchors:".dimmed(),
            cause.shared_anchors.join(", ")
        );
    }

    if !result.rejected.is_empty() {
        println!("{}", "Rejected (why-not, top candidates):".white());
        for r in &result.rejected {
            println!("  {} {} — {}", "✗".red(), r.id, r.reason);
        }
        println!();
    }

    if promote && !result.causes.is_empty() {
        let written = cw::persist_evidence_edges(&*storage, &result).map_err(anyhow::Error::msg)?;
        println!(
            "{} {} evidence_of trail edge{} persisted",
            "→".magenta(),
            written.len(),
            if written.len() == 1 { "" } else { "s" }
        );
    } else {
        println!(
            "  {}",
            "(preview: nothing persisted; pass without --no-promote to record evidence_of edges)"
                .dimmed()
        );
    }
    Ok(())
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
pub(super) fn run_causal_walk_strata(
    storage: &Arc<Storage>,
    start_points: Vec<Value>,
    scope: String,
    json_out: bool,
) -> anyhow::Result<()> {
    let result = tokio::runtime::Runtime::new()?
        .block_on(vestige_mcp::tools::causal_walk::execute(
            storage,
            Some(json!({ "scope": scope, "start_points": start_points })),
        ))
        .map_err(anyhow::Error::msg)?;
    if json_out {
        return print_json(&result);
    }

    println!("{}", "=== Causal Walk ===".magenta().bold());
    println!(
        "  {} backward over recorded causal edges only (closed_by, corrects, derived_from, evidence_of, touched); hypotheses, not proven causes\n",
        "note:".dimmed()
    );

    if let Some(report) = result.get("needs_report").filter(|v| v.is_object()) {
        println!("{}", "NEEDS REPORT (the walk refused):".yellow().bold());
        for missing in jarr(report, "missing") {
            println!("  {} {}", "!".red(), missing.as_str().unwrap_or("?"));
        }
        if let Some(detail) = report.get("detail").and_then(Value::as_str) {
            println!("  {detail}");
        }
        println!(
            "{} {}",
            "Provide:".white(),
            "--node-id <memory-id> (or --logged-write <memory-id>)".cyan()
        );
        return Ok(());
    }

    let preview = |v: &Value| truncate(v.as_str().unwrap_or(""), 100);
    if let Some(start) = jarr(&result, "nodes").first() {
        println!(
            "{} {}  {}\n",
            "Start:".white().bold(),
            jstr(start, "id", "?"),
            preview(jval(start, "content")).dimmed()
        );
    }
    let causes = jarr(&result, "causes");
    let ranking = jval(&result, "ranking");
    if causes.is_empty() {
        println!(
            "{}",
            "No recorded causal edge leads upstream from this memory.".dimmed()
        );
    } else if let Some(order) = ranking.get("order").and_then(Value::as_str) {
        println!(
            "{} {order} (scope: {} memories)\n",
            "Order:".white().bold(),
            jval(ranking, "scope_size")
        );
    }

    let scope_size = jval(ranking, "scope_size");
    let with_carriers = |entries: &Value| -> Vec<String> {
        entries
            .as_array()
            .into_iter()
            .flatten()
            .map(|e| {
                format!(
                    "{} ({} of {scope_size})",
                    jstr(e, "identity", "?"),
                    jval(e, "carriers")
                )
            })
            .collect()
    };
    for (rank, cause) in causes.iter().enumerate() {
        println!(
            "{} {} depth {}",
            format!("#{}", rank + 1).green().bold(),
            jstr(cause, "id", "?"),
            jval(cause, "depth")
        );
        println!("  {}", preview(jval(cause, "content")));
        if let Some(s) = cause.get("structure").filter(|v| v.is_object()) {
            println!(
                "  structure: sha {} reverted_after_failure={} blame={} hunk={} edge={}",
                jstr(s, "sha", "—"),
                jval(s, "revertedAfterFailure"),
                jval(s, "blameOfLine"),
                jval(s, "touchedFailingHunk"),
                jstr(s, "edge", "—")
            );
        }
        if jval(cause, "joined_on").is_array() {
            let label = if jval(cause, "depth") == 1 {
                "joined on:"
            } else {
                "shares with the start:"
            };
            let shared = with_carriers(jval(cause, "joined_on"));
            if shared.is_empty() {
                println!("  {label} no exact identity (reached over the recorded edge(s) below)");
            } else {
                println!("  {label} {}", shared.join(", "));
            }
            let hubs = with_carriers(jval(cause, "not_counted_hub_tags"));
            if !hubs.is_empty() {
                println!(
                    "  not counted (hub tag, more than half the scope carries it): {}",
                    hubs.join(", ")
                );
            }
        }
        for hop in jarr(cause, "path") {
            println!(
                "  {} {} -[{}]-> {}",
                "->".cyan(),
                jstr(hop, "source_id", "?"),
                jstr(hop, "link_type", "?"),
                jstr(hop, "target_id", "?")
            );
        }
        println!();
    }

    if let Some(held) = result.get("not_followed").filter(|v| v.is_object()) {
        let mems = jval(held, "memories");
        println!(
            "  {} {} touched edge(s) lead on from the memories above to {mems} other memor{}. A path follows at most one touched edge: two memories naming the same thing is a lead, and it does not chain.",
            "not followed:".yellow(),
            jval(held, "touched_edges"),
            if mems == 1 { "y" } else { "ies" }
        );
        let shared: Vec<String> = jarr(held, "shared")
            .iter()
            .map(|e| {
                format!(
                    "{} ({} of {}) on {} edge(s)",
                    jstr(e, "identity", "?"),
                    jval(e, "carriers"),
                    jval(held, "scope_size"),
                    jval(e, "edges")
                )
            })
            .collect();
        if !shared.is_empty() {
            let more = jval(held, "shared_identities")
                .as_u64()
                .unwrap_or(0)
                .saturating_sub(shared.len() as u64);
            println!(
                "    the two ends of those edges share: {}{}",
                shared.join(", "),
                if more > 0 {
                    format!(", and {more} more identities")
                } else {
                    String::new()
                }
            );
        }
        let no_counted = jval(held, "no_counted_identity");
        if no_counted.as_u64().unwrap_or(0) > 0 {
            println!(
                "    {no_counted} of those edges join memories that share no exact identity, or only hub tags"
            );
        }
        let held_leads = jarr(held, "held");
        if !held_leads.is_empty() {
            println!(
                "    held, not followed: the {} memor{} behind those edges, one touched edge beyond a memory above; nothing is said about them until a test says it",
                held_leads.len(),
                if held_leads.len() == 1 { "y" } else { "ies" }
            );
            for (i, lead) in held_leads.iter().enumerate() {
                println!(
                    "{} {} depth {}",
                    format!("#{}", causes.len() + i + 1).yellow().bold(),
                    jstr(lead, "memory", "?"),
                    jval(lead, "depth")
                );
                println!("  {}", preview(jval(lead, "content")));
                let shared = with_carriers(jval(lead, "shared"));
                println!(
                    "  held behind {}: {}",
                    jstr(lead, "from", "?"),
                    if shared.is_empty() {
                        "no exact identity (a hub tag joins them)".to_string()
                    } else {
                        shared.join(", ")
                    }
                );
            }
        }
        println!();
    }
    if result.get("truncated").and_then(Value::as_bool) == Some(true) {
        let bounds = jval(&result, "bounds");
        println!(
            "  {} stopped at the walk bounds (depth {}, {} nodes); more recorded causes lie beyond",
            "truncated:".yellow(),
            jval(bounds, "max_depth"),
            jval(bounds, "max_nodes")
        );
    }
    println!(
        "  {}",
        "(read-only: a Strata walk persists nothing)".dimmed()
    );
    Ok(())
}

pub(super) fn git_repo_identity(path: &Path) -> Option<String> {
    let out = Command::new("git")
        .arg("-C")
        .arg(path)
        .args(["config", "--get", "remote.origin.url"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let url = String::from_utf8_lossy(&out.stdout).trim().to_string();
    (!url.is_empty()).then(|| {
        url.trim_start_matches("https://")
            .trim_start_matches("http://")
            .trim_start_matches("git@")
            .trim_start_matches("ssh://")
            .trim_end_matches(".git")
            .replace(':', "/")
    })
}
