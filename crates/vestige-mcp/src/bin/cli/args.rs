use super::{
    Arc, Args, Commands, HashMap, OnceLock, Parser, Path, PathBuf, Subcommand, Value, Write,
    cli_data_dir, env, fs, json, jstr, open_storage_readonly, take_cli_lock_arc,
};

#[derive(Parser)]
#[command(name = "vestige")]
#[command(author = "samvallad33")]
#[command(version = concat!(env!("CARGO_PKG_VERSION"), " (", env!("VESTIGE_GIT_SHA"), ")"))]
#[command(about = "CLI for Vestige, the Causal Proof Engine and operating system for AI agents")]
#[command(
    long_about = "Vestige is the Causal Proof Engine and the operating system for AI agents.\n\nIts kernel, Strata, is an append-only, hash-chained, signed log in the data directory (log/): every write passes a gate and returns a receipt, and FSRS-6 schedules review. Zero vectors, zero RAG, no lookalike text: recall is by exact handle (a full memory id or an exact tag; a unique id prefix of 8+ characters also resolves) and every result carries its proof. Builds with the legacy-sqlite feature keep the v3 SQLite engine."
)]
pub(super) struct Cli {
    /// Use a specific Vestige data directory for this command.
    #[arg(long, global = true, value_name = "DIR")]
    pub(super) data_dir: Option<PathBuf>,
    #[command(subcommand)]
    pub(super) command: Commands,
}

pub(super) static CLI_DATA_DIR: OnceLock<PathBuf> = OnceLock::new();

pub(super) static CLI_SERVE_LOCK: OnceLock<std::sync::Mutex<HashMap<PathBuf, Arc<fs::File>>>> =
    OnceLock::new();

#[derive(Debug, Clone, Default, Args)]
pub(super) struct SandwichInstallOptions {
    /// Overwrite existing staged Vestige hook and agent files.
    #[arg(long)]
    pub(super) force: bool,
    /// Wire optional UserPromptSubmit preflight hooks.
    #[arg(long)]
    pub(super) enable_preflight: bool,
    /// Wire both optional preflight hooks and the optional Sanhedrin verifier.
    #[arg(long)]
    pub(super) enable_sandwich: bool,
    /// Wire optional Sanhedrin Stop hook.
    #[arg(long)]
    pub(super) enable_sanhedrin: bool,
    /// On Apple Silicon, auto-start the local MLX Sanhedrin backend.
    #[arg(long)]
    pub(super) with_launchd: bool,
    /// Also stage the large memory-loader hook file.
    #[arg(long)]
    pub(super) include_memory_loader: bool,
    /// Append the SessionStart capsule command hook.
    #[arg(long)]
    pub(super) enable_capsule: bool,
    /// OpenAI-compatible chat completions endpoint for optional Sanhedrin.
    #[arg(long, value_name = "URL")]
    pub(super) sanhedrin_endpoint: Option<String>,
    /// Model name passed to the optional Sanhedrin endpoint.
    #[arg(long, value_name = "MODEL")]
    pub(super) sanhedrin_model: Option<String>,
    /// Use a local checkout/release root containing hooks/ and agents/.
    #[arg(long, value_name = "DIR", hide = true)]
    pub(super) src: Option<PathBuf>,
}

#[derive(Subcommand)]
pub(super) enum SandwichCommands {
    /// Install/update Cognitive Sandwich companion files without enabling hooks by default.
    Install {
        /// Install files from a specific release tag instead of latest.
        #[arg(long)]
        version: Option<String>,
        #[command(flatten)]
        options: SandwichInstallOptions,
    },
}

#[derive(Subcommand)]
pub(super) enum HookCommands {
    /// Claude Code SessionStart hook: re-inject pinned rules by exact tag
    SessionStart {
        #[arg(long, default_value_t = vestige_mcp::rules_hook::DEFAULT_MAX_ITEMS)]
        max_items: usize,
        #[arg(long, default_value_t = vestige_mcp::rules_hook::DEFAULT_MAX_BYTES)]
        max_bytes: usize,
        #[arg(long, default_value_t = 5000)]
        timeout_ms: u64,
        #[arg(long)]
        repo_tag: bool,
    },
    /// git post-commit hook: write the commit receipt into Strata
    PostCommit {
        #[arg(long)]
        repo: Option<PathBuf>,
        #[arg(long)]
        gate_output: Option<PathBuf>,
    },
    /// git pre-commit hook: refuse the commit on a staged secret, open stop, or missing witness
    PreCommit {
        #[arg(long)]
        repo: Option<PathBuf>,
        #[arg(long, default_value = "1h")]
        stop_window: String,
    },
    /// git commit-msg hook: refuse unexplained, empty, or trivial commit messages
    CommitMsg {
        #[arg(long)]
        file: PathBuf,
        #[arg(long)]
        repo: Option<PathBuf>,
    },
    /// Native Rust universal hook dispatcher delegated to canonical `vestige-hook --with-reflex`
    Dispatch {
        runtime: String,
        event: String,
        #[arg(long)]
        data_dir: Option<PathBuf>,
        #[arg(long)]
        mode: Option<String>,
        #[arg(long)]
        no_enforce: bool,
        #[arg(long)]
        no_receipt: bool,
        #[arg(long)]
        with_reflex: bool,
    },
}

#[derive(Subcommand)]
pub(super) enum GateCommands {
    /// Pre-tool stdin hook compatible with the Operator protocol (ALLOW -> exit 0, STOP -> exit 2)
    Hook {
        #[arg(long, default_value = "claude")]
        source: String,
        #[arg(long)]
        no_receipt: bool,
    },
    /// Evaluate one tool call directly and print the structured JSON verdict
    Check {
        #[arg(long)]
        tool: String,
        #[arg(long)]
        command: Option<String>,
        #[arg(long)]
        file: Option<String>,
        #[arg(long)]
        cwd: Option<String>,
        #[arg(long, default_value = "cli")]
        runtime: String,
        #[arg(long, default_value = "agent")]
        authority: String,
    },
    /// Show native Rust gate engine status and O(1) tail receipt head
    Status,
    /// Verify the SHA-256 hash chain of every Operator receipt day file
    Verify {
        /// Optional store data directory to verify instead of global ~/.operator/receipts
        #[arg(long)]
        data_dir: Option<PathBuf>,
    },
    /// Run the offline built-in gate self-test corpus (executes zero commands)
    Test,
    /// Grant one single-use owner permit from an interactive terminal (owner-only)
    Approve { action_digest: String },
    /// Record a cryptographic [FULL-DRY-RUN PASS] witness for a training script (OP-GPU-DRYRUN)
    VerifyGpu {
        script: PathBuf,
        #[arg(long)]
        summary: Option<String>,
    },
}

#[derive(Subcommand)]
pub(super) enum MeshCommands {
    /// Show a ticket and wait for the other device
    Pair {
        #[arg(long)]
        code: String,
        #[arg(long)]
        bind: Option<String>,
        #[arg(long)]
        ticket_file: Option<PathBuf>,
        #[arg(long)]
        wait_file: Option<PathBuf>,
        #[arg(long)]
        confirm: bool,
    },
    /// Admit the pairing ticket and answer it
    Join {
        #[arg(long)]
        code: String,
        #[arg(long)]
        ticket: Option<String>,
        #[arg(long)]
        ticket_file: Option<PathBuf>,
        #[arg(long)]
        response_file: Option<PathBuf>,
        #[arg(long)]
        bind: Option<String>,
        #[arg(long)]
        confirm: bool,
    },
    /// Frontiers, merge receipts, digest, relay mode
    Status,
    /// Exchange chains with paired peers
    Sync {
        #[arg(long)]
        listen: bool,
        #[arg(long)]
        once: bool,
    },
    /// Sync, counting `handle` as demand
    Pull { handle: String },
    /// Drop a peer from the local list
    Unpair { did: String },
    /// Start a new writer chain that records the current fork point
    ForkIdentity,
    /// Copy this writer's segments and public manifest
    ExportChain { dir: PathBuf },
    /// Verify a chain directory and fold it
    ImportChain {
        dir: PathBuf,
        #[arg(long)]
        confirm: bool,
    },
}

#[derive(Subcommand)]
pub(super) enum ProvenanceCommands {
    /// Record an orphan memory under a MissingProvenanceReceipt
    Quarantine { summary: String },
    /// Append an anchor frame
    Release {
        #[arg(long)]
        receipt: String,
        #[arg(long)]
        anchor: String,
    },
    /// Quarantined receipts, release frames, and the mesh digest
    Status,
}

#[derive(Subcommand)]
pub(super) enum LeaseCommands {
    /// Arm or update the active Execution Lease
    Set {
        #[arg(long = "allow-path")]
        allow_paths: Vec<String>,
        #[arg(long = "deny-path")]
        deny_paths: Vec<String>,
        #[arg(long = "deny-cmd")]
        deny_cmds: Vec<String>,
        #[arg(long = "mutex-cmd")]
        mutex_cmds: Vec<String>,
        #[arg(long)]
        max_tools: Option<u32>,
        #[arg(long)]
        max_repeat_fail: Option<u32>,
        #[arg(long)]
        ttl_mins: Option<i64>,
        #[arg(long)]
        session: Option<String>,
    },
    /// Emergency brake: immediately deny the next tool call and halt the loop
    Halt {
        #[arg(long, default_value = "Owner triggered emergency halt")]
        reason: String,
        #[arg(long)]
        session: Option<String>,
    },
    /// Disarm the active Execution Lease and release any held command mutex
    Clear,
    /// Show the current Execution Lease, held command mutex, and pending owner steers
    Status,
}

pub(super) fn require_owner_terminal(command: &str) -> anyhow::Result<()> {
    use std::io::IsTerminal;

    anyhow::ensure!(
        std::io::stdin().is_terminal() && std::io::stdout().is_terminal(),
        "vestige {command} requires an interactive owner terminal (refused non-TTY invocation)."
    );
    for agent_env in [
        "CLAUDECODE",
        "CLAUDE_CODE_ENTRYPOINT",
        "VESTIGE_PASSPORT",
        "VESTIGE_AGENT_ID",
        "ANTIGRAVITY_AGENT",
        "CODEX_CI",
        "CURSOR_AGENT",
    ] {
        anyhow::ensure!(
            env::var_os(agent_env).is_none_or(|v| v.is_empty()),
            "vestige {command} is owner-only and cannot run inside an agent environment ({agent_env})."
        );
    }
    Ok(())
}

/// Saves the text of a proposed rule again with the owner's authority, linked to the proposal.
pub(super) fn run_approve_rule(id: &str) -> anyhow::Result<()> {
    use std::io::BufRead;

    let clean_id = id.trim();
    anyhow::ensure!(!clean_id.is_empty(), "rule id cannot be empty");
    require_owner_terminal("approve-rule")?;
    // The store must be closed again before the approved rule is saved.
    let proposal = {
        let storage = open_storage_readonly()?;
        storage
            .get_node(clean_id)?
            .ok_or_else(|| anyhow::anyhow!("no memory has the id `{clean_id}`"))?
    };
    anyhow::ensure!(
        vestige_hook::rules::is_unapproved_proposal(&proposal.tags),
        "`{clean_id}` is not a rule waiting for approval."
    );
    let expected = format!("APPROVE {clean_id}");
    println!("An agent proposed this rule:\n\n{}\n", proposal.content);
    println!("Type exact confirmation `{expected}` to enforce it for every agent:");
    let _ = std::io::stdout().flush();
    let mut reply = String::new();
    std::io::stdin().lock().read_line(&mut reply)?;
    anyhow::ensure!(
        reply.trim() == expected,
        "Confirmation mismatch: expected `{expected}`. Nothing was approved."
    );
    let mut tags: Vec<String> = proposal
        .tags
        .into_iter()
        .filter(|t| {
            !t.trim()
                .eq_ignore_ascii_case(vestige_hook::rules::PROPOSAL_TAG)
        })
        .collect();
    tags.push("owner-directive".to_string());
    let args = json!({
        "content": proposal.content,
        "node_type": "rule",
        "tags": tags,
        "links": [{"kind": "derived_from", "to": clean_id}],
        "forceCreate": true,
    });
    let dir = cli_data_dir()?;
    let saved = if let Some(lock) = take_cli_lock_arc(&dir)? {
        let storage = vestige_mcp::strata_memory::open_with_serve_lock(&dir, lock)?;
        let cognitive = Arc::new(tokio::sync::Mutex::new(
            vestige_mcp::cognitive::CognitiveEngine::new(),
        ));
        tokio::runtime::Runtime::new()?
            .block_on(
                vestige_mcp::tools::remember_unified::execute_with_authority(
                    &storage,
                    &cognitive,
                    Some(args),
                    true,
                ),
            )
            .map_err(|err| anyhow::anyhow!(err))?
    } else {
        vestige_mcp::attach::call_owner_ingest_blocking(&dir, args)?
    };
    let enforced = saved
        .get("compiled_rules_count")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    anyhow::ensure!(
        enforced > 0,
        "Saved as an owner rule, but no line in it can be enforced: {saved}"
    );
    println!(
        "Approved. {enforced} rule(s) now enforced from `{}`.",
        jstr(&saved, "nodeId", "")
    );
    Ok(())
}

pub(super) fn run_waive(id: &str, reason: &str) -> anyhow::Result<()> {
    use std::io::BufRead;

    let clean_id = id.trim();
    anyhow::ensure!(!clean_id.is_empty(), "waiver id cannot be empty");
    require_owner_terminal("waive")?;
    let expected = format!("WAIVE {clean_id}");
    println!("Type exact confirmation `{expected}` to waive Vestige debt `{clean_id}`:");
    let _ = std::io::stdout().flush();
    let mut reply = String::new();
    std::io::stdin().lock().read_line(&mut reply)?;
    anyhow::ensure!(
        reply.trim() == expected,
        "Confirmation mismatch: expected `{expected}`."
    );
    let data_dir = cli_data_dir()?;
    let mut key = [0u8; 32];
    getrandom::fill(&mut key)
        .map_err(|e| anyhow::anyhow!("failed generating offline waiver key: {e}"))?;
    let entry =
        vestige_hook::rules::waivers::add_owner_waiver_with_key(&data_dir, &key, clean_id, reason)
            .map_err(|e| anyhow::anyhow!(e))?;
    println!(
        "Owner waiver recorded for `{}` at {}.",
        entry.id,
        vestige_hook::rules::waivers::waivers_path(&data_dir).display()
    );
    Ok(())
}

pub(super) fn route_cli_command(
    dir: &Path,
    tool: &str,
    args: Value,
) -> anyhow::Result<Option<Value>> {
    if vestige_mcp::attach::probe_owner_blocking(dir).is_some() {
        return vestige_mcp::attach::call_tool_blocking(dir, tool, args)
            .map(Some)
            .map_err(|e| anyhow::anyhow!("IPC daemon call failed: {e}"));
    }
    Ok(None)
}
