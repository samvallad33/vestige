use super::*;

#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
pub(super) fn run_ingest_git(
    path: PathBuf,
    since: Option<String>,
    until: Option<String>,
    max_commits: usize,
    json_out: bool,
) -> anyhow::Result<()> {
    let storage = open_storage()?;
    if is_strata(&storage) {
        anyhow::bail!(
            "unavailable_in_4_0: ingest-git is not available on Strata in Vestige 4.0: it upserts each commit by source key and dates it to the commit time, and the Strata store exposes neither operation yet. Nothing was written."
        );
    }
    let repo_display = path
        .file_name()
        .map_or_else(|| "repo".to_string(), |n| n.to_string_lossy().to_string());
    let repo_name = git_repo_identity(&path).unwrap_or_else(|| {
        path.canonicalize()
            .map_or_else(|_| repo_display.clone(), |p| p.display().to_string())
    });
    let mut git_args = vec![
        "log".to_string(),
        "-p".to_string(),
        "--unified=0".to_string(),
        "--no-color".to_string(),
        "-n".to_string(),
        max_commits.to_string(),
        "--pretty=format:%x1e%H%x1f%aI%x1f%s".to_string(),
    ];
    if let Some(s) = &since {
        git_args.push(format!("--since={s}"));
    }
    if let Some(u) = &until {
        git_args.push(format!("--until={u}"));
    }
    let out = Command::new("git")
        .arg("-C")
        .arg(&path)
        .args(&git_args)
        .output()
        .context("running git log — is `git` installed and is this a git repo?")?;
    anyhow::ensure!(
        out.status.success(),
        "git log failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let commits =
        vestige_core::advanced::git_records::parse_git_log(&String::from_utf8_lossy(&out.stdout));

    let (mut created, mut updated, mut unchanged) = (0_usize, 0_usize, 0_usize);
    for c in &commits {
        let mut envelope = SourceEnvelope::default();
        envelope.source_system = Some(vestige_core::advanced::git_records::SOURCE_SYSTEM.into());
        envelope.source_id = Some(format!("{repo_name}#{}", c.sha));
        envelope.source_updated_at = Some(c.time);
        envelope.content_hash = Some(format!("git-{}", c.sha));
        envelope.synced_at = Some(Utc::now());
        envelope.source_project = Some(repo_name.clone());
        envelope.source_type = Some("commit".into());
        let result = storage.upsert_by_source(IngestInput {
            content: vestige_core::advanced::git_records::record_content(c),
            node_type: "event".to_string(),
            source: Some("git".to_string()),
            tags: vec![
                vestige_core::advanced::git_records::COMMIT_TAG.to_string(),
                repo_name.clone(),
            ],
            valid_from: Some(c.time),
            source_envelope: Some(envelope),
            ..Default::default()
        })?;
        match result.outcome {
            SourceUpsertOutcome::Created => {
                storage.set_created_at(&result.node_id, c.time)?;
                created += 1;
            }
            SourceUpsertOutcome::Updated => {
                storage.set_created_at(&result.node_id, c.time)?;
                updated += 1;
            }
            SourceUpsertOutcome::Unchanged => unchanged += 1,
        }
    }
    if json_out {
        println!(
            "{}",
            json!({
                "repo": repo_display,
                "repo_identity": repo_name,
                "commits_seen": commits.len(),
                "created": created,
                "updated": updated,
                "unchanged": unchanged,
            })
        );
    } else {
        println!("{}\n", "=== Vestige Ingest Git ===".cyan().bold());
        kv("Repo", &repo_display);
        kv("Identity", &repo_name);
        kv("Commits seen", commits.len());
        kv("Created", created);
        kv("Updated", updated);
        kv("Unchanged", unchanged);
    }
    Ok(())
}

pub(super) struct ConnectPair {
    pub(super) source: usize,
    pub(super) target: usize,
    pub(super) shared: Vec<String>,
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
pub(super) fn run_connect(
    dry_run: bool,
    min_shared: usize,
    max_edges: usize,
    scope: String,
) -> anyhow::Result<()> {
    use vestige_mcp::auto_connect::{self, Identity};
    println!("{}\n", "=== Vestige Connect ===".cyan().bold());
    let storage = open_storage()?;
    let mut nodes = fetch_nodes_in_scope(&storage, &scope)?;
    nodes.sort_by(|a, b| a.created_at.cmp(&b.created_at).then(a.id.cmp(&b.id)));

    kv("Scope", &scope);
    kv("Memories scanned", nodes.len());
    if nodes.len() < 2 {
        println!(
            "\n{}",
            "Nothing to connect: fewer than two memories in this scope.".green()
        );
        return Ok(());
    }

    let identity_sets: Vec<BTreeSet<Identity>> = nodes
        .iter()
        .map(|node| {
            auto_connect::extract_identities(&node.content, &node.tags)
                .into_iter()
                .collect()
        })
        .collect();
    let skipped_tags =
        auto_connect::scan_skipped_tags(nodes.iter().map(|n| n.tags.as_slice()), max_edges);
    let common_tags: BTreeMap<String, usize> = skipped_tags
        .iter()
        .map(|s| (s.tag.clone(), s.carriers))
        .collect();
    if !skipped_tags.is_empty() {
        kv(
            "Tags skipped",
            skipped_tags
                .iter()
                .map(|s| {
                    format!(
                        "{} ({} of {}: {})",
                        s.tag, s.carriers, s.scope_size, s.reason
                    )
                })
                .collect::<Vec<_>>()
                .join(", "),
        );
    }

    let joined: HashSet<(String, String)> = storage
        .get_all_connections()?
        .into_iter()
        .filter_map(|e| {
            (e.source_id != e.target_id).then(|| {
                if e.source_id < e.target_id {
                    (e.source_id, e.target_id)
                } else {
                    (e.target_id, e.source_id)
                }
            })
        })
        .collect();

    let mut recorded_by: BTreeMap<&Identity, Vec<usize>> = BTreeMap::new();
    for (pos, set) in identity_sets.iter().enumerate() {
        for id in set {
            if !(id.kind == auto_connect::IdentityKind::Tag && common_tags.contains_key(&id.value))
            {
                recorded_by.entry(id).or_default().push(pos);
            }
        }
    }

    let min_shared = min_shared.max(1);
    let mut candidate_pairs = 0_usize;
    let mut pairs: Vec<ConnectPair> = Vec::new();
    for (i, node) in nodes.iter().enumerate() {
        let Some(set_i) = identity_sets.get(i) else {
            continue;
        };
        let mut partners: BTreeSet<usize> = BTreeSet::new();
        for id in set_i {
            if let Some(positions) = recorded_by.get(id)
                && let Some(tail) = positions.get(positions.partition_point(|p| *p <= i)..)
            {
                partners.extend(tail.iter().copied());
            }
        }
        for j in partners {
            let (Some(later), Some(set_j)) = (nodes.get(j), identity_sets.get(j)) else {
                continue;
            };
            let joining = auto_connect::joining_identities(set_i, set_j, &common_tags);
            if auto_connect::distinct_values(&joining) < min_shared {
                continue;
            }
            let key = if node.id < later.id {
                (node.id.clone(), later.id.clone())
            } else {
                (later.id.clone(), node.id.clone())
            };
            if joined.contains(&key) {
                continue;
            }
            candidate_pairs += 1;
            if pairs.len() < max_edges {
                pairs.push(ConnectPair {
                    source: i,
                    target: j,
                    shared: joining.iter().map(Identity::to_string).collect(),
                });
            }
        }
    }

    kv("Candidate pairs", candidate_pairs);
    println!();
    if pairs.is_empty() {
        println!(
            "{}",
            "No new edges: no memory pair shares an exact identity that is not already joined by a recorded edge.".green()
        );
        return Ok(());
    }

    for pair in &pairs {
        let (Some(source), Some(target)) = (nodes.get(pair.source), nodes.get(pair.target)) else {
            continue;
        };
        println!(
            "  {} -[touched]-> {}  {}",
            source.id.dimmed(),
            target.id.dimmed(),
            format!("joined on: {}", pair.shared.join(", ")).dimmed()
        );
        println!("      {}", truncate(&source.content, 72).dimmed());
        println!("      {}", truncate(&target.content, 72).dimmed());
    }

    if dry_run {
        println!(
            "\n{}",
            format!("Dry run: {} touched edge(s) would be created. Re-run without --dry-run to write them.", pairs.len())
                .yellow()
                .bold()
        );
        return Ok(());
    }

    let now = Utc::now();
    let (mut created, mut errors) = (0_usize, 0_usize);
    for pair in &pairs {
        let (Some(source), Some(target)) = (nodes.get(pair.source), nodes.get(pair.target)) else {
            continue;
        };
        let edge = ConnectionRecord {
            source_id: source.id.clone(),
            target_id: target.id.clone(),
            strength: 0.5,
            link_type: "touched".to_string(),
            created_at: now,
            last_activated: now,
            activation_count: 0,
        };
        match storage.save_connection(&edge) {
            Ok(()) => created += 1,
            Err(err) => {
                eprintln!(
                    "  {} Failed to connect {} -> {}: {err}",
                    "ERR".red(),
                    source.id,
                    target.id
                );
                errors += 1;
            }
        }
    }

    println!();
    if candidate_pairs > max_edges {
        println!(
            "{} stopped at the --max-edges cap ({max_edges}); more candidate pairs remain.",
            "truncated:".yellow()
        );
    }
    println!(
        "{}",
        format!(
            "Connect complete: {created}/{} touched edge(s) created{}",
            pairs.len(),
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

pub(super) fn run_hook_session_start(
    max_items: usize,
    max_bytes: usize,
    timeout_ms: u64,
    repo_tag: bool,
) -> anyhow::Result<()> {
    let limits = vestige_mcp::rules_hook::Limits {
        max_items: max_items.max(1),
        max_bytes: max_bytes.clamp(512, 9_000),
    };
    let budget = std::time::Duration::from_millis(timeout_ms.clamp(100, 60_000));
    let deadline = std::time::Instant::now() + budget;
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(session_start_output(limits, deadline, repo_tag));
    });
    if let Ok(Some(line)) = rx.recv_timeout(budget) {
        let mut stdout = std::io::stdout().lock();
        let _ = writeln!(stdout, "{line}");
        let _ = stdout.flush();
    }
    std::process::exit(0)
}

pub(super) fn session_start_output(
    limits: vestige_mcp::rules_hook::Limits,
    deadline: std::time::Instant,
    repo_tag: bool,
) -> Option<String> {
    use std::io::Read;
    use vestige_mcp::rules_hook;

    let mut raw = String::new();
    std::io::stdin()
        .take(1 << 20)
        .read_to_string(&mut raw)
        .ok()?;
    let input = rules_hook::parse_input(&raw)?;
    let cwd = input.cwd.or_else(|| env::current_dir().ok())?;
    let data_dir = cli_data_dir().ok()?;
    if !data_dir.join("log").is_dir() {
        return None;
    }
    let mut tags = rules_hook::rule_tags(&cwd, repo_tag);
    let rule_tag_count = tags.len();
    for extra in rules_hook::EXTRA_AUTHORITY_TAGS {
        if !tags.iter().any(|t| t == extra) {
            tags.push((*extra).to_string());
        }
    }
    let extra_auth_end = tags.len();
    for extra in [
        vestige_mcp::rulebook::OWNER_TAG,
        vestige_mcp::rulebook::RUN_FAILED_TAG,
    ] {
        if !tags.iter().any(|t| t == extra) {
            tags.push(extra.to_string());
        }
    }
    let resolved = resolve_rule_tags(&data_dir, &tags, deadline)?;
    let owner: Vec<&str> = resolved
        .iter()
        .filter(|(tag, _)| tag == vestige_mcp::rulebook::OWNER_TAG)
        .flat_map(|(_, nodes)| nodes.iter().map(|n| n.content.as_str()))
        .collect();
    let failed: Vec<(String, String)> = resolved
        .iter()
        .filter(|(tag, _)| tag == vestige_mcp::rulebook::RUN_FAILED_TAG)
        .flat_map(|(_, nodes)| {
            nodes
                .iter()
                .map(|n| (n.content.trim().to_string(), n.id.clone()))
        })
        .collect();
    let mut rule_groups: Vec<(String, Vec<rules_hook::RuleNode>)> =
        resolved.get(..rule_tag_count).unwrap_or(&resolved).to_vec();
    for (tag, nodes) in resolved.get(rule_tag_count..extra_auth_end).unwrap_or(&[]) {
        if !nodes.is_empty() {
            rule_groups.push((tag.clone(), nodes.clone()));
        }
    }
    let rules = rules_hook::render_context_with_data_dir(
        &rule_groups,
        &input.source,
        limits,
        Some(&data_dir),
    );
    let flags = rules_hook::rules_file_flags(&cwd, &failed);
    let context = vestige_mcp::rulebook::inject(&owner, rules.as_deref(), &flags, limits.max_bytes);
    serde_json::to_string(&rules_hook::hook_output(&context)).ok()
}

pub(super) fn resolve_rule_tags(
    data_dir: &Path,
    tags: &[String],
    deadline: std::time::Instant,
) -> Option<Vec<(String, Vec<vestige_mcp::rules_hook::RuleNode>)>> {
    use vestige_mcp::rules_hook::nodes_from_recall;

    let rt = current_thread_rt().ok()?;
    let mut resolved = Vec::with_capacity(tags.len());
    if let Some(lock) = take_cli_lock_arc(data_dir).ok().flatten() {
        let storage = vestige_mcp::strata_memory::open_with_serve_lock(data_dir, lock).ok()?;
        let cognitive = Arc::new(tokio::sync::Mutex::new(
            vestige_mcp::cognitive::CognitiveEngine::new(),
        ));
        for tag in tags {
            let value = rt
                .block_on(vestige_mcp::tools::recall::execute(
                    &storage,
                    &cognitive,
                    &vestige_core::OutputConfig::default(),
                    Some(json!({ "handle": tag })),
                ))
                .unwrap_or_default();
            resolved.push((tag.clone(), nodes_from_recall(&value)));
        }
        return Some(resolved);
    }
    for tag in tags {
        let value = loop {
            let left = deadline.checked_duration_since(std::time::Instant::now())?;
            let answer = rt.block_on(async {
                tokio::time::timeout(
                    left,
                    vestige_mcp::attach::call_tool(data_dir, "recall", json!({ "handle": tag })),
                )
                .await
            });
            match answer {
                Ok(Ok(value)) => break value,
                Ok(Err(err)) if err.kind() == std::io::ErrorKind::NotConnected => {
                    std::thread::sleep(left.min(std::time::Duration::from_millis(200)));
                }
                Ok(Err(_)) => break Value::Null,
                Err(_) => return None,
            }
        };
        resolved.push((tag.clone(), nodes_from_recall(&value)));
    }
    Some(resolved)
}
