//! Vestige CLI — command-line interface for Vestige, the Causal Proof Engine.

#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "CLI binary entrypoint intentionally writes user-facing output to stdout/stderr"
)]

use std::fmt::Write as _;
#[cfg(all(target_os = "linux", target_env = "gnu"))]
#[path = "../glibc_compat.rs"]
mod glibc_compat;

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::env;
use std::fs;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, OnceLock};

use anyhow::Context;
use chrono::{NaiveDate, Utc};
use clap::{Args, Parser, Subcommand};
use serde_json::{Value, json};
use vestige_core::{
    ConnectionRecord, IngestInput, KnowledgeNode, PortableImportMode, SecretConfidence,
    SourceEnvelope, SourceUpsertOutcome, Storage, scan_secrets,
};

fn stdout_supports_color() -> bool {
    use std::io::IsTerminal;
    env::var_os("NO_COLOR").is_none() && std::io::stdout().is_terminal()
}

macro_rules! tty_color_methods {
    ($($name:ident),+ $(,)?) => {
        $(fn $name(&self) -> String {
            if stdout_supports_color() {
                owo_colors::OwoColorize::$name(&self).to_string()
            } else {
                self.to_string()
            }
        })+
    };
}

trait TtyColorize: std::fmt::Display {
    tty_color_methods!(
        red,
        green,
        yellow,
        cyan,
        magenta,
        white,
        bold,
        dimmed,
        default_color
    );
}
impl<T: std::fmt::Display + ?Sized> TtyColorize for T {}

fn kv(label: &str, val: impl std::fmt::Display) {
    println!("{}: {val}", label.white().bold());
}

fn print_json<T: serde::Serialize + ?Sized>(val: &T) -> anyhow::Result<()> {
    println!("{}", serde_json::to_string_pretty(val)?);
    Ok(())
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "Ergonomic sink for owned Option<PathBuf> clap arguments"
)]
fn emit_output(rendered: &str, out: Option<PathBuf>) -> anyhow::Result<()> {
    if let Some(path) = out {
        fs::write(path, rendered)?;
    }
    println!("{rendered}");
    Ok(())
}

fn canon_or_keep(path: PathBuf) -> PathBuf {
    fs::canonicalize(&path).unwrap_or(path)
}

fn parse_csv_tags(raw: Option<&str>) -> Vec<String> {
    raw.map_or_default(|t| {
        t.split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect()
    })
}

fn current_thread_rt() -> anyhow::Result<tokio::runtime::Runtime> {
    Ok(tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?)
}

fn jval<'a>(v: &'a Value, key: &str) -> &'a Value {
    v.get(key).unwrap_or(&Value::Null)
}

fn jstr<'a>(v: &'a Value, key: &str, fallback: &'a str) -> &'a str {
    v.get(key).and_then(Value::as_str).unwrap_or(fallback)
}

fn jarr<'a>(v: &'a Value, key: &str) -> &'a [Value] {
    v.get(key)
        .and_then(Value::as_array)
        .map_or(&[], Vec::as_slice)
}

fn ensure_parent_dir(path: &Path) -> std::io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
        && !parent.exists()
    {
        fs::create_dir_all(parent)?;
    }
    Ok(())
}

#[cfg_attr(
    not(unix),
    allow(
        clippy::unnecessary_wraps,
        reason = "Unix chmod propagates io::Error on POSIX targets"
    )
)]
fn set_unix_mode(path: &Path, mode: u32) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = fs::metadata(path)?.permissions();
        perms.set_mode(mode);
        fs::set_permissions(path, perms)?;
    }
    #[cfg(not(unix))]
    let _ = (path, mode);
    Ok(())
}

#[derive(Parser)]
#[command(name = "vestige")]
#[command(author = "samvallad33")]
#[command(version = concat!(env!("CARGO_PKG_VERSION"), " (", env!("VESTIGE_GIT_SHA"), ")"))]
#[command(about = "CLI for Vestige, the Causal Proof Engine and operating system for AI agents")]
#[command(
    long_about = "Vestige is the Causal Proof Engine and the operating system for AI agents.\n\nIts kernel, Strata, is an append-only, hash-chained, signed log in the data directory (log/): every write passes a gate and returns a receipt, and FSRS-6 schedules review. Zero vectors, zero RAG, no lookalike text: recall is by exact handle (a full memory id or an exact tag; a unique id prefix of 8+ characters also resolves) and every result carries its proof. Builds with the legacy-sqlite feature keep the v3 SQLite engine."
)]
struct Cli {
    /// Use a specific Vestige data directory for this command.
    #[arg(long, global = true, value_name = "DIR")]
    data_dir: Option<PathBuf>,
    #[command(subcommand)]
    command: Commands,
}

static CLI_DATA_DIR: OnceLock<PathBuf> = OnceLock::new();
static CLI_SERVE_LOCK: OnceLock<std::sync::Mutex<HashMap<PathBuf, Arc<fs::File>>>> =
    OnceLock::new();

#[derive(Debug, Clone, Default, Args)]
struct SandwichInstallOptions {
    /// Overwrite existing staged Vestige hook and agent files.
    #[arg(long)]
    force: bool,
    /// Wire optional UserPromptSubmit preflight hooks.
    #[arg(long)]
    enable_preflight: bool,
    /// Wire both optional preflight hooks and the optional Sanhedrin verifier.
    #[arg(long)]
    enable_sandwich: bool,
    /// Wire optional Sanhedrin Stop hook.
    #[arg(long)]
    enable_sanhedrin: bool,
    /// On Apple Silicon, auto-start the local MLX Sanhedrin backend.
    #[arg(long)]
    with_launchd: bool,
    /// Also stage the large memory-loader hook file.
    #[arg(long)]
    include_memory_loader: bool,
    /// Append the SessionStart capsule command hook.
    #[arg(long)]
    enable_capsule: bool,
    /// OpenAI-compatible chat completions endpoint for optional Sanhedrin.
    #[arg(long, value_name = "URL")]
    sanhedrin_endpoint: Option<String>,
    /// Model name passed to the optional Sanhedrin endpoint.
    #[arg(long, value_name = "MODEL")]
    sanhedrin_model: Option<String>,
    /// Use a local checkout/release root containing hooks/ and agents/.
    #[arg(long, value_name = "DIR", hide = true)]
    src: Option<PathBuf>,
}

#[derive(Subcommand)]
enum SandwichCommands {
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
enum HookCommands {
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
enum GateCommands {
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
enum Commands {
    /// Wire Vestige across detected AI agent runtimes or into a git repository
    Init {
        #[arg(long)]
        git_hooks: bool,
        #[arg(long)]
        repo: Option<PathBuf>,
        #[arg(long)]
        force: bool,
        #[arg(long)]
        runtime: Option<String>,
        #[arg(long)]
        guard: bool,
        #[arg(long)]
        dry_run: bool,
        #[arg(long)]
        wrap_mcp: bool,
        #[arg(long)]
        uninstall: bool,
        #[arg(long, hide = true)]
        home: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Native Rust MCP stdio firewall wrapping any downstream MCP server
    Proxy {
        #[arg(long, default_value = "mcp-proxy")]
        runtime: String,
        #[arg(trailing_var_arg = true, allow_hyphen_values = true, required = true)]
        child_argv: Vec<String>,
    },
    /// Show store statistics
    Stats {
        #[arg(long)]
        tagging: bool,
        #[arg(long)]
        states: bool,
    },
    /// Run health check with warnings and recommendations
    Health,
    /// Import a v3 vestige.db into a Strata log by running vestige-upgrade
    Upgrade {
        #[arg(long)]
        dry_run: bool,
    },
    /// Wave 14N Universal Importer: convert external vector stores, DBs, and memory layers into Strata
    Import {
        store: Option<String>,
        #[arg(long)]
        list_sources: bool,
        #[arg(long, default_value = "default")]
        collection: String,
        #[arg(long)]
        source_file: Option<PathBuf>,
        #[arg(long)]
        resume: Option<PathBuf>,
        #[arg(long)]
        dry_run: bool,
    },
    /// Update Vestige binaries from the latest GitHub release
    Update {
        #[arg(long)]
        version: Option<String>,
        #[arg(long)]
        install_dir: Option<PathBuf>,
        #[arg(long)]
        dry_run: bool,
        #[arg(long)]
        no_sandwich: bool,
        #[arg(long)]
        sandwich_companion: bool,
        #[command(flatten)]
        sandwich: SandwichInstallOptions,
    },
    /// Re-ingest memories from a JSON file (for example a `vestige export`)
    Restore { file: PathBuf },
    /// Session capsule: log head, pinned decisions, due obligations, and default rulebook
    Capsule {
        #[arg(long)]
        harness: String,
        #[arg(long, default_value = "session-start")]
        event: String,
        #[arg(long)]
        mode: Option<String>,
    },
    /// Back up the live store
    Backup { output: PathBuf },
    /// Migrate a v3 SQLite store into a STRATA log (read-only over the source)
    MigrateToStrata {
        #[arg(long)]
        from: PathBuf,
        #[arg(long)]
        to: Option<PathBuf>,
        #[arg(long)]
        dry_run: bool,
        #[arg(long)]
        accept_wal_snapshot: bool,
    },
    /// Verify a STRATA directory (read-only)
    StrataVerify {
        dir: PathBuf,
        #[arg(long)]
        expect_key: Option<String>,
    },
    /// Verify a proof-carrying PR bundle offline, never opening the store
    #[command(disable_help_flag = true)]
    VerifyProof {
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Inspect Hook Ledger and gate receipts under `<data dir>/reflex/`
    Reflex {
        #[arg(long, default_value = "24h")]
        since: String,
        #[arg(long, num_args = 1..)]
        replay: Vec<PathBuf>,
    },
    /// Call Coach (#520): offline replay of recorded tool calls against rules CC-001..CC-012
    Coach {
        #[arg(long, num_args = 1.., required = true)]
        replay: Vec<PathBuf>,
    },
    /// Export memories in JSON or JSONL format
    Export {
        output: PathBuf,
        #[arg(long, default_value = "json")]
        format: String,
        #[arg(long)]
        tags: Option<String>,
        #[arg(long)]
        since: Option<String>,
    },
    /// Launch the web dashboard
    Dashboard {
        #[arg(long, default_value = "3927")]
        port: u16,
        #[arg(long)]
        no_open: bool,
    },
    /// Ingest a memory as a new record
    Ingest {
        content: String,
        #[arg(long)]
        tags: Option<String>,
        #[arg(long, default_value = "fact")]
        node_type: String,
        #[arg(long)]
        source: Option<String>,
        #[arg(long)]
        ago_days: Option<i64>,
        #[arg(long)]
        created_at: Option<String>,
        #[arg(long)]
        allow_secrets: bool,
    },
    /// Create typed edges between memories that record the same exact identity
    Connect {
        #[arg(long)]
        dry_run: bool,
        #[arg(long, default_value = "1")]
        min_shared: usize,
        #[arg(long, default_value = "100")]
        max_edges: usize,
        #[arg(long, default_value = "user")]
        scope: String,
    },
    /// Read-only audit for credential-shaped values already in the local store
    ScanSecrets {
        #[arg(long)]
        include_suspected: bool,
        #[arg(long)]
        json: bool,
        #[arg(long)]
        limit: Option<usize>,
    },
    /// Re-score older memories through exact shared entities, or undo a receipt
    #[command(hide = true)]
    Backfill {
        trigger: Option<String>,
        receipt: Option<String>,
        #[arg(long)]
        failure_id: Option<String>,
        #[arg(long)]
        manual: bool,
        #[arg(long, default_value = "30")]
        lookback_days: i64,
        #[arg(long, alias = "no-promote")]
        dry_run: bool,
        #[arg(long, default_value = "user")]
        scope: String,
        #[arg(long)]
        json: bool,
    },
    /// Causal walk: investigate a failure from an explicit start point
    CausalWalk {
        #[arg(long)]
        failing_test: Option<String>,
        #[arg(long)]
        stack_frame: Option<String>,
        #[arg(long)]
        ci_run: Option<String>,
        #[arg(long)]
        logged_write: Option<String>,
        #[arg(long)]
        node_id: Option<String>,
        #[arg(long)]
        git_repo: Option<PathBuf>,
        #[arg(long)]
        worked_in: Option<String>,
        #[arg(long)]
        broke_in: Option<String>,
        #[arg(long, default_value = "30")]
        lookback_days: i64,
        #[arg(long)]
        no_promote: bool,
        #[arg(long, default_value = "user")]
        scope: String,
        #[arg(long)]
        json: bool,
    },
    /// Recall memories by exact handle (--handle), or by free text on a legacy SQLite store
    Recall {
        #[arg(required_unless_present = "handle", conflicts_with = "handle")]
        query: Option<String>,
        #[arg(long)]
        handle: Option<String>,
        #[arg(long, default_value = "20")]
        depth: i64,
        #[arg(long)]
        json: bool,
    },
    /// Command hooks for agent harnesses
    Hook {
        #[command(subcommand)]
        command: HookCommands,
    },
    /// Native Rust pre-tool reference monitor (<1ms, O(1) BLAKE3 receipts)
    Gate {
        #[command(subcommand)]
        command: GateCommands,
    },
    /// Compose: list NEVER-COMPOSED memory pairs as leads, not findings
    Compose {
        #[arg(long, default_value = "5")]
        limit: i32,
        #[arg(long)]
        lens: Option<String>,
        #[arg(long)]
        tags: Option<String>,
        #[arg(long)]
        scope: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// Project the durable subset of a scope into a fenced client rule file
    Project {
        #[arg(long, value_name = "FILE", default_value = "CLAUDE.md")]
        out: PathBuf,
        #[arg(long, default_value = "claude-md")]
        format: String,
        #[arg(long, default_value = "user")]
        scope: String,
        #[arg(long, default_value = "0.3")]
        min_retention: f64,
        #[arg(long, default_value = "60")]
        max_items: usize,
        #[arg(long)]
        write: bool,
        #[arg(long)]
        json: bool,
    },
    /// Start standalone HTTP MCP server (no stdio, for remote access)
    Serve {
        #[arg(long, default_value = "3928")]
        port: u16,
        #[arg(long)]
        dashboard: bool,
        #[arg(long, default_value = "3927")]
        dashboard_port: u16,
    },
    /// Run the planted-cause selftest in a throwaway store
    Selftest,
    /// Find decayed fix/lesson memories linked to a failure
    ForgottenLesson {
        failure_id: String,
        #[arg(long)]
        scope: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// Prove which commit broke a test: the causal walk proposes, the test decides
    Prove(vestige_mcp::walk_verify::ProveArgs),
    /// Helper called by `git bisect run` during `prove`
    #[command(name = vestige_mcp::walk_verify::CHILD_COMMAND, hide = true)]
    ProveChild { mode: String, cfg: PathBuf },
    /// Deterministic Pull Request Causal Audit
    #[command(name = "pr-audit")]
    PrAudit {
        #[arg(long, default_value = ".")]
        repo: PathBuf,
        #[arg(long)]
        base: String,
        #[arg(long, default_value = "HEAD")]
        head: String,
        #[arg(long)]
        oracle: Option<String>,
        #[arg(long, default_value_t = 16)]
        max_hunks: usize,
        #[arg(long)]
        markdown: bool,
        #[arg(long)]
        sarif: bool,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        sarif_out: Option<PathBuf>,
        #[arg(long)]
        fail_on_zombie: bool,
    },
    /// Forward Chesterton's Fence pre-edit blame + Strata guard + Zombie Patch-ID check
    Fence {
        #[arg(long, default_value = ".")]
        repo: PathBuf,
        #[arg(long = "target", required = true)]
        targets: Vec<String>,
        #[arg(long)]
        diff_file: Option<PathBuf>,
        #[arg(long, default_value = "user")]
        scope: String,
    },
    /// Halpern-Pearl counterfactual hunk ablation + tautological test check
    Ablate {
        #[arg(long, default_value = ".")]
        repo: PathBuf,
        #[arg(long, default_value = "HEAD")]
        commit: String,
        #[arg(long)]
        oracle: String,
        #[arg(long, default_value_t = 16)]
        max_hunks: usize,
    },
    /// Concealment, secret-pattern, and Biba high-integrity PR audit
    Shield {
        #[arg(long, default_value = ".")]
        repo: PathBuf,
        #[arg(long)]
        base: String,
        #[arg(long, default_value = "HEAD")]
        head: String,
        #[arg(long)]
        markdown: bool,
        #[arg(long)]
        sarif: bool,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        sarif_out: Option<PathBuf>,
        #[arg(long)]
        fail_on_finding: bool,
    },
    /// BISCEPTER Q16.16 weighted-median bisect planner across good..bad
    #[command(name = "bisect-plan")]
    BisectPlan {
        #[arg(long, default_value = ".")]
        repo: PathBuf,
        #[arg(long)]
        good: String,
        #[arg(long, default_value = "HEAD")]
        bad: String,
        #[arg(long = "file")]
        files: Vec<String>,
        #[arg(long)]
        markdown: bool,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Weekly deterministic Memory Hygiene & RETRACE oscillation hotspot auditor
    Hygiene {
        #[arg(long, default_value = ".")]
        repo: PathBuf,
        #[arg(long, default_value_t = 500)]
        commits: usize,
        #[arg(long)]
        markdown: bool,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Mid-session Execution Lease
    Lease {
        #[command(subcommand)]
        command: LeaseCommands,
    },
    /// Inject an instant one-shot owner steering directive into active agent hooks
    Steer {
        message: String,
        #[arg(long)]
        halt: bool,
        #[arg(long)]
        session: Option<String>,
    },
    /// Render a screenshot-ready ASCII or Markdown Causal Proof Scorecard
    Card {
        #[arg(long, default_value = "7d")]
        since: String,
        #[arg(long)]
        repo: Option<PathBuf>,
        #[arg(long)]
        markdown: bool,
        #[arg(long)]
        json: bool,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Custom Git merge driver (`merge=vestige-guard`) blocking concealed Unicode & secrets
    #[command(name = "merge-driver")]
    MergeDriver {
        base: PathBuf,
        current: PathBuf,
        other: PathBuf,
    },
    /// Generate a BLAKE3-signed `.undo.patch` reverse diff
    #[command(name = "undo-patch")]
    UndoPatch {
        #[arg(long, default_value = ".")]
        repo: PathBuf,
        #[arg(long, default_value = "HEAD")]
        commit: String,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Generate a GitHub-style RETRACE Code Churn Heatmap SVG
    #[command(name = "churn-map")]
    ChurnMap {
        #[arg(long, default_value = ".")]
        repo: PathBuf,
        #[arg(long, default_value_t = 500)]
        commits: usize,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Append a `Vestige-Ablation: before->after (-pct%)` trailer to a commit message file
    Trailer {
        #[arg(long)]
        msg_file: PathBuf,
        #[arg(long)]
        before: usize,
        #[arg(long)]
        after: usize,
    },
    /// Compute the Zero-Slop Streak of consecutive clean commits and Shields.io badge JSON
    Streak {
        #[arg(long, default_value = ".")]
        repo: PathBuf,
        #[arg(long, default_value_t = 200)]
        max_commits: usize,
        #[arg(long)]
        badge: bool,
    },
    /// Generate a reviewer-friendly PR description separating Necessary Core Changes from boilerplate
    #[command(name = "pr-body")]
    PrBody {
        #[arg(long, default_value = ".")]
        repo: PathBuf,
        #[arg(long)]
        base: String,
        #[arg(long, default_value = "HEAD")]
        head: String,
        #[arg(long)]
        ablation_json: Option<PathBuf>,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Scan instruction files (`AGENTS.md`, `CLAUDE.md`, `.cursorrules`) for dead paths and Unicode rot
    Doctor {
        #[arg(long, default_value = ".")]
        repo: PathBuf,
        #[arg(long)]
        context_rot: bool,
    },
    /// Run the 50-payload deterministic Unicode Smuggling Canary benchmark suite
    Redteam,
    /// Export a deterministic EU AI Act, SOC 2, FINRA, or OTel audit annex
    Compliance {
        #[arg(long, default_value = "eu-ai-act")]
        standard: String,
        #[arg(long)]
        repo: Option<PathBuf>,
        #[arg(long)]
        markdown: bool,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Scan a workspace for Shadow AI agent configs, Unicode smuggling, and secrets
    #[command(name = "audit-shadow")]
    AuditShadow {
        #[arg(long, default_value = ".")]
        root: PathBuf,
    },
    /// Cleanly remove Vestige git hooks, aliases, merge-driver entries, and active lease state
    Uninstall {
        #[arg(long)]
        clean: bool,
        #[arg(long)]
        repo: Option<PathBuf>,
        #[arg(long)]
        dry_run: bool,
    },
    /// Run a live deterministic zero-vector retrieval + FSRS-7 proof suite
    #[command(name = "bench-proof")]
    BenchProof {
        #[arg(long)]
        markdown: bool,
        #[arg(long)]
        json: bool,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Run an instant ephemeral live demo of bi-temporal supersession, FSRS-7 decay, and Strata sealing
    Demo {
        #[arg(long)]
        json: bool,
    },
    /// Render a git-diff-style cognitive diff of your local Strata memory store
    #[command(name = "diff-mind")]
    DiffMind {
        #[arg(long, default_value_t = 7)]
        since: i64,
        #[arg(long)]
        markdown: bool,
        #[arg(long)]
        json: bool,
    },
    /// Scan git history for recurring bug/revert hotspots and synthesize regression-guard antibodies
    Vaccine {
        #[arg(long, default_value = ".")]
        repo: PathBuf,
        #[arg(long, default_value_t = 200)]
        commits: usize,
        #[arg(long)]
        inject: bool,
        #[arg(long)]
        markdown: bool,
        #[arg(long)]
        json: bool,
    },
    /// Time-travel deterministic Strata replay across ALGO_V1..ALGO_V4
    Replay {
        #[arg(long, default_value_t = 4)]
        algo: u32,
        #[arg(long)]
        compare: bool,
        #[arg(long)]
        json: bool,
    },
    /// Install Cognitive Sandwich companion files
    Sandwich {
        #[command(subcommand)]
        command: SandwichCommands,
    },
    /// Portable archive export (legacy SQLite stores only)
    #[command(name = "portable-export")]
    PortableExport { output: PathBuf },
    /// Portable archive import (legacy SQLite stores only)
    #[command(name = "portable-import")]
    PortableImport {
        input: PathBuf,
        #[arg(long)]
        merge: bool,
    },
    /// Two-way portable archive sync (legacy SQLite stores only)
    Sync {
        archive: Option<PathBuf>,
        #[arg(long)]
        cloud: bool,
        #[arg(long)]
        endpoint: Option<String>,
    },
    /// Ingest git commits (legacy SQLite stores only)
    #[command(name = "ingest-git")]
    IngestGit {
        path: PathBuf,
        #[arg(long)]
        since: Option<String>,
        #[arg(long)]
        until: Option<String>,
        #[arg(long, default_value_t = 500)]
        max_commits: usize,
        #[arg(long)]
        json: bool,
    },
    /// Garbage collection (live delete withheld on a Strata log)
    Gc {
        #[arg(long)]
        yes: bool,
        #[arg(long, default_value_t = 0.3)]
        min_retention: f64,
        #[arg(long)]
        dry_run: bool,
        #[arg(long)]
        max_age_days: Option<u64>,
    },
    /// Consolidation (no-op on a Strata log)
    Consolidate,
    /// Waive an active Reflex Stop debt interactively (owner terminal only)
    Waive {
        /// Debt ID, normalized file path, memory ID, or `"all"`
        id: String,
        #[arg(long, default_value = "owner terminal waiver")]
        reason: String,
    },
    /// Enforce a rule an agent proposed (owner terminal only)
    #[command(name = "approve-rule")]
    ApproveRule {
        /// Memory ID of the proposed rule
        id: String,
    },
    /// Replicate per-writer chains between this store and a paired device
    Mesh {
        #[command(subcommand)]
        command: MeshCommands,
    },
    /// Quarantine an orphan memory, or append the anchor frame that frees it
    Provenance {
        #[command(subcommand)]
        command: ProvenanceCommands,
    },
}

#[derive(Subcommand)]
enum MeshCommands {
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
enum ProvenanceCommands {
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
enum LeaseCommands {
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

fn require_owner_terminal(command: &str) -> anyhow::Result<()> {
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
fn run_approve_rule(id: &str) -> anyhow::Result<()> {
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

fn run_waive(id: &str, reason: &str) -> anyhow::Result<()> {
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

fn route_cli_command(dir: &Path, tool: &str, args: Value) -> anyhow::Result<Option<Value>> {
    if vestige_mcp::attach::probe_owner_blocking(dir).is_some() {
        return vestige_mcp::attach::call_tool_blocking(dir, tool, args)
            .map(Some)
            .map_err(|e| anyhow::anyhow!("IPC daemon call failed: {e}"));
    }
    Ok(None)
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    if let Some(data_dir) = cli.data_dir {
        CLI_DATA_DIR
            .set(expand_tilde(data_dir))
            .map_err(|_| anyhow::anyhow!("data directory was initialized more than once"))?;
        if let Some(dir) = CLI_DATA_DIR.get() {
            vestige_mcp::protocol::auth::set_data_dir(dir.clone());
        }
    }

    match cli.command {
        Commands::Stats { tagging, states } => run_stats(tagging, states),
        Commands::Health => run_health(),
        Commands::Upgrade { dry_run } => run_upgrade(dry_run),
        Commands::Import {
            store,
            list_sources,
            collection,
            source_file,
            resume,
            dry_run,
        } => run_universal_import(
            store,
            list_sources,
            collection,
            source_file,
            resume,
            dry_run,
        ),
        Commands::Update {
            version,
            install_dir,
            dry_run,
            no_sandwich,
            sandwich_companion,
            sandwich,
        } => run_update(
            version,
            install_dir,
            dry_run,
            no_sandwich,
            sandwich_companion,
            sandwich,
        ),
        Commands::Sandwich {
            command: SandwichCommands::Install { version, options },
        } => run_sandwich_install(version.as_deref(), &options),
        Commands::PortableExport { output } => run_portable_export(output),
        Commands::PortableImport { input, merge } => run_portable_import(input, merge),
        Commands::Sync {
            archive,
            cloud,
            endpoint,
        } => run_sync(archive, cloud, endpoint),
        Commands::IngestGit {
            path,
            since,
            until,
            max_commits,
            json,
        } => run_ingest_git(path, since, until, max_commits, json),
        Commands::Gc {
            min_retention,
            max_age_days,
            dry_run,
            yes,
        } => run_gc(min_retention, max_age_days, dry_run, yes),
        Commands::Consolidate => run_consolidate(),
        Commands::Mesh { command } => run_mesh(command),
        Commands::Provenance { command } => run_provenance(command),
        Commands::Restore { file } => run_restore(file),
        Commands::Capsule {
            harness,
            event,
            mode,
        } => match cli_data_dir() {
            Ok(dir) => vestige_mcp::capsule::run_cli(&dir, &harness, &event, mode.as_deref()),
            Err(err) => {
                eprintln!("capsule: {err}");
                std::process::exit(0);
            }
        },
        Commands::Backup { output } => run_backup(output),
        Commands::MigrateToStrata {
            from,
            to,
            dry_run,
            accept_wal_snapshot,
        } => run_migrate_to_strata(&from, to, dry_run, accept_wal_snapshot),
        Commands::StrataVerify { dir, expect_key } => run_strata_verify(dir, expect_key),
        Commands::Reflex { since, replay } => run_reflex(since, replay),
        Commands::Coach { replay } => run_coach(replay),
        Commands::VerifyProof { args } => std::process::exit(strata::proof::cli::run(&args)),
        Commands::Export {
            output,
            format,
            tags,
            since,
        } => run_export(output, format, tags, since),
        Commands::Dashboard { port, no_open } => run_dashboard(port, !no_open),
        Commands::Ingest {
            content,
            tags,
            node_type,
            source,
            ago_days,
            created_at,
            allow_secrets,
        } => run_ingest(
            content,
            tags,
            node_type,
            source,
            ago_days,
            created_at,
            allow_secrets,
        ),
        Commands::Connect {
            dry_run,
            min_shared,
            max_edges,
            scope,
        } => run_connect(dry_run, min_shared, max_edges, scope),
        Commands::ScanSecrets {
            include_suspected,
            json,
            limit,
        } => {
            let args = json!({"action": "scan_secrets", "include_suspected": include_suspected, "limit": limit});
            if let Some(resp) = route_cli_command(&cli_data_dir()?, "precedent", args)? {
                return print_json(&resp);
            }
            run_scan_secrets(include_suspected, json, limit)
        }
        Commands::Backfill {
            trigger,
            receipt,
            failure_id,
            manual,
            lookback_days,
            dry_run,
            scope,
            json,
        } => run_backfill(
            trigger,
            receipt,
            failure_id,
            manual,
            lookback_days,
            dry_run,
            scope,
            json,
        ),
        Commands::CausalWalk {
            failing_test,
            stack_frame,
            ci_run,
            logged_write,
            node_id,
            git_repo,
            worked_in,
            broke_in,
            lookback_days,
            no_promote,
            scope,
            json,
        } => run_causal_walk(
            failing_test,
            stack_frame,
            ci_run,
            logged_write,
            node_id,
            git_repo,
            worked_in,
            broke_in,
            lookback_days,
            !no_promote,
            scope,
            json,
        ),
        Commands::Recall {
            query,
            handle,
            depth,
            json,
        } => run_recall(query, handle, depth, json),
        Commands::Hook { command } => match command {
            HookCommands::SessionStart {
                max_items,
                max_bytes,
                timeout_ms,
                repo_tag,
            } => run_hook_session_start(max_items, max_bytes, timeout_ms, repo_tag),
            HookCommands::PostCommit { repo, gate_output } => {
                run_hook_post_commit(repo, gate_output)
            }
            HookCommands::PreCommit { repo, stop_window } => run_hook_pre_commit(repo, stop_window),
            HookCommands::CommitMsg { file, repo: _ } => {
                run_hook_commit_msg(&file);
                Ok(())
            }
            HookCommands::Dispatch {
                runtime,
                event,
                data_dir,
                mode,
                no_enforce,
                no_receipt,
                with_reflex: _,
            } => run_hook_dispatch(runtime, event, data_dir, mode, no_enforce, !no_receipt),
        },
        Commands::Gate { command } => match command {
            GateCommands::Hook { source, no_receipt } => run_gate_hook(source, !no_receipt),
            GateCommands::Check {
                tool,
                command,
                file,
                cwd,
                runtime,
                authority,
            } => run_gate_check(tool, command, file, cwd, runtime, authority),
            GateCommands::Status => print_json(&vestige_mcp::native_gate::gate_status(None)),
            GateCommands::Verify { data_dir } => run_gate_verify(data_dir),
            GateCommands::Test => run_gate_test(),
            GateCommands::Approve { action_digest } => run_gate_approve(action_digest),
            GateCommands::VerifyGpu { script, summary } => run_gate_verify_gpu(script, summary),
        },
        Commands::Init {
            git_hooks,
            repo,
            force,
            runtime,
            guard,
            dry_run,
            wrap_mcp,
            uninstall,
            home,
            json,
        } => run_init(
            git_hooks, repo, force, runtime, guard, dry_run, wrap_mcp, uninstall, home, json,
        ),
        Commands::Proxy {
            runtime,
            child_argv,
        } => {
            let code = vestige_mcp::native_init_proxy::run_mcp_stdio_proxy(
                &cli_data_dir()?,
                &runtime,
                &child_argv,
            )
            .map_err(|e| anyhow::anyhow!(e))?;
            if code != 0 {
                std::process::exit(code);
            }
            Ok(())
        }
        Commands::Compose {
            limit,
            lens,
            tags,
            scope,
            json,
        } => run_compose(limit, lens, tags, scope, json),
        Commands::Project {
            out,
            format,
            scope,
            min_retention,
            max_items,
            write,
            json,
        } => run_project(out, format, scope, min_retention, max_items, write, json),
        Commands::Serve {
            port,
            dashboard,
            dashboard_port,
        } => run_serve(port, dashboard, dashboard_port),
        Commands::Selftest => run_selftest(),
        Commands::ForgottenLesson {
            failure_id,
            scope,
            json,
        } => run_forgotten_lesson(failure_id, scope, json),
        Commands::Prove(args) => {
            let code =
                vestige_mcp::walk_verify::run(&args, || Ok((open_storage()?, cli_data_dir()?)))?;
            if code != 0 {
                std::process::exit(code);
            }
            Ok(())
        }
        Commands::ProveChild { mode, cfg } => {
            std::process::exit(vestige_mcp::walk_verify::child(&mode, &cfg))
        }
        Commands::PrAudit {
            repo,
            base,
            head,
            oracle,
            max_hunks,
            markdown,
            sarif,
            out,
            sarif_out,
            fail_on_zombie,
        } => {
            let report = vestige_mcp::tools::causal_frontier::run_pr_audit(
                open_storage_readonly().ok().as_deref(),
                &vestige_mcp::tools::causal_frontier::PrAuditConfig {
                    repo: canon_or_keep(repo),
                    base,
                    head,
                    oracle_cmd: oracle,
                    max_hunks,
                },
            )
            .map_err(|e| anyhow::anyhow!(e))?;
            if let Some(ref sp) = sarif_out {
                fs::write(
                    sp,
                    serde_json::to_string_pretty(
                        &vestige_mcp::tools::causal_frontier::render_pr_audit_sarif(&report),
                    )?,
                )?;
            }
            let rendered = if sarif {
                serde_json::to_string_pretty(
                    &vestige_mcp::tools::causal_frontier::render_pr_audit_sarif(&report),
                )?
            } else if markdown {
                vestige_mcp::tools::causal_frontier::render_pr_audit_markdown(&report)
            } else {
                serde_json::to_string_pretty(&report)?
            };
            emit_output(&rendered, out)?;
            if fail_on_zombie && report.blocked_by_zombie {
                std::process::exit(2);
            }
            Ok(())
        }
        Commands::Fence {
            repo,
            targets,
            diff_file,
            scope,
        } => {
            let proposed_diff = diff_file.map(fs::read_to_string).transpose()?;
            let storage = open_storage_readonly()?;
            let mut payload = json!({
                "repoPath": canon_or_keep(repo).display().to_string(),
                "targets": targets,
                "scope": scope,
            });
            if let (Some(d), Some(obj)) = (proposed_diff, payload.as_object_mut()) {
                obj.insert("proposed_diff".to_string(), json!(d));
            }
            let out = current_thread_rt()?
                .block_on(vestige_mcp::tools::causal_frontier::execute_fence(
                    &storage,
                    Some(payload),
                ))
                .map_err(|e| anyhow::anyhow!(e))?;
            print_json(&out)?;
            if out.get("blocked_by_zombie") == Some(&json!(true)) {
                std::process::exit(2);
            }
            Ok(())
        }
        Commands::Ablate {
            repo,
            commit,
            oracle,
            max_hunks,
        } => {
            let out = current_thread_rt()?
                .block_on(vestige_mcp::tools::causal_frontier::execute_ablate(Some(
                    json!({
                        "repoPath": canon_or_keep(repo).display().to_string(),
                        "commit": commit,
                        "oracle_cmd": oracle,
                        "max_hunks": max_hunks,
                    }),
                )))
                .map_err(|e| anyhow::anyhow!(e))?;
            print_json(&out)?;
            if out.get("status") != Some(&json!("completed")) {
                std::process::exit(2);
            }
            Ok(())
        }
        Commands::Shield {
            repo,
            base,
            head,
            markdown,
            sarif,
            out,
            sarif_out,
            fail_on_finding,
        } => {
            let report =
                vestige_mcp::tools::bot_fleet::run_shield_audit(&canon_or_keep(repo), &base, &head)
                    .map_err(|e| anyhow::anyhow!(e))?;
            if let Some(ref sp) = sarif_out {
                fs::write(
                    sp,
                    serde_json::to_string_pretty(
                        &vestige_mcp::tools::bot_fleet::render_shield_sarif(&report),
                    )?,
                )?;
            }
            let rendered = if sarif {
                serde_json::to_string_pretty(&vestige_mcp::tools::bot_fleet::render_shield_sarif(
                    &report,
                ))?
            } else if markdown {
                vestige_mcp::tools::bot_fleet::render_shield_markdown(&report)
            } else {
                serde_json::to_string_pretty(&report)?
            };
            emit_output(&rendered, out)?;
            if fail_on_finding && report.blocked {
                std::process::exit(2);
            }
            Ok(())
        }
        Commands::BisectPlan {
            repo,
            good,
            bad,
            files,
            markdown,
            out,
        } => {
            let report = vestige_mcp::tools::bot_fleet::run_bisect_plan(
                &canon_or_keep(repo),
                &good,
                &bad,
                &files,
            )
            .map_err(|e| anyhow::anyhow!(e))?;
            let rendered = if markdown {
                vestige_mcp::tools::bot_fleet::render_bisect_plan_markdown(&report)
            } else {
                serde_json::to_string_pretty(&report)?
            };
            emit_output(&rendered, out)
        }
        Commands::Hygiene {
            repo,
            commits,
            markdown,
            out,
        } => {
            let report =
                vestige_mcp::tools::bot_fleet::run_hygiene_audit(&canon_or_keep(repo), commits)
                    .map_err(|e| anyhow::anyhow!(e))?;
            let rendered = if markdown {
                vestige_mcp::tools::bot_fleet::render_hygiene_markdown(&report)
            } else {
                serde_json::to_string_pretty(&report)?
            };
            emit_output(&rendered, out)
        }
        Commands::Lease { command } => {
            let data_dir = cli_data_dir()?;
            match command {
                LeaseCommands::Set {
                    allow_paths,
                    deny_paths,
                    deny_cmds,
                    mutex_cmds,
                    max_tools,
                    max_repeat_fail,
                    ttl_mins,
                    session,
                } => {
                    let now = Utc::now().timestamp();
                    let lease = vestige_mcp::tools::reflex::lease::ExecutionLease {
                        id: format!("lease-{now}"),
                        active: true,
                        halted: false,
                        halt_reason: None,
                        session_filter: session,
                        allowed_paths: allow_paths,
                        denied_paths: deny_paths,
                        denied_command_patterns: deny_cmds,
                        mutex_command_patterns: mutex_cmds,
                        mutex_ttl_secs: None,
                        max_tool_calls_per_turn: max_tools,
                        max_identical_failures: max_repeat_fail,
                        expires_at: ttl_mins.filter(|&m| m > 0).map(|m| now + m * 60),
                        updated_at: now,
                    };
                    vestige_mcp::tools::reflex::lease::save_lease(&data_dir, &lease)
                        .map_err(|e| anyhow::anyhow!(e))?;
                    print_json(&lease)
                }
                LeaseCommands::Halt { reason, session } => {
                    let lease = vestige_mcp::tools::reflex::lease::set_emergency_halt(
                        &data_dir, &reason, session,
                    )
                    .map_err(|e| anyhow::anyhow!(e))?;
                    print_json(&lease)
                }
                LeaseCommands::Clear => {
                    vestige_mcp::tools::reflex::lease::clear_lease(&data_dir)
                        .map_err(|e| anyhow::anyhow!(e))?;
                    println!("{}", json!({ "status": "cleared", "data_dir": data_dir }));
                    Ok(())
                }
                LeaseCommands::Status => print_json(&json!({
                    "lease": vestige_mcp::tools::reflex::lease::load_lease(&data_dir),
                    "mutex": vestige_mcp::tools::reflex::lease::load_mutex(&data_dir),
                    "steers": vestige_mcp::tools::reflex::lease::load_steer_queue(&data_dir),
                })),
            }
        }
        Commands::Steer {
            message,
            halt,
            session,
        } => {
            let item = vestige_mcp::tools::reflex::lease::push_steer(
                &cli_data_dir()?,
                &message,
                halt,
                session,
            )
            .map_err(|e| anyhow::anyhow!(e))?;
            print_json(&item)
        }
        Commands::Card {
            since,
            repo,
            markdown,
            json,
            out,
        } => {
            let repo_abs = repo.map(canon_or_keep);
            let metrics = vestige_mcp::tools::proof_card::collect_proof_card(
                &cli_data_dir()?,
                repo_abs.as_deref(),
                &since,
            );
            let rendered = if json {
                serde_json::to_string_pretty(&metrics)?
            } else if markdown {
                vestige_mcp::tools::proof_card::render_proof_card_markdown(&metrics)
            } else {
                vestige_mcp::tools::proof_card::render_proof_card_ascii(&metrics)
            };
            emit_output(&rendered, out)
        }
        Commands::MergeDriver {
            base,
            current,
            other,
        } => {
            let verdict =
                vestige_mcp::tools::distribution::run_vestige_merge_driver(&base, &current, &other)
                    .map_err(|e| anyhow::anyhow!(e))?;
            eprintln!("{}", verdict.message);
            if !verdict.allowed {
                std::process::exit(1);
            }
            Ok(())
        }
        Commands::UndoPatch { repo, commit, out } => {
            let (patch, _) = vestige_mcp::tools::distribution::generate_undo_patch(
                &canon_or_keep(repo),
                &commit,
            )
            .map_err(|e| anyhow::anyhow!(e))?;
            emit_output(&patch, out)
        }
        Commands::ChurnMap { repo, commits, out } => {
            let report =
                vestige_mcp::tools::bot_fleet::run_hygiene_audit(&canon_or_keep(repo), commits)
                    .map_err(|e| anyhow::anyhow!(e))?;
            emit_output(
                &vestige_mcp::tools::distribution::render_churn_heatmap_svg(&report),
                out,
            )
        }
        Commands::Trailer {
            msg_file,
            before,
            after,
        } => {
            let trailer = vestige_mcp::tools::distribution::format_ablation_trailer(before, after);
            let appended =
                vestige_mcp::tools::distribution::append_commit_trailer(&msg_file, &trailer)
                    .map_err(|e| anyhow::anyhow!(e))?;
            println!("{}", json!({ "trailer": trailer, "appended": appended }));
            Ok(())
        }
        Commands::Streak {
            repo,
            max_commits,
            badge,
        } => {
            let report = vestige_mcp::tools::distribution::compute_zero_slop_streak(
                &canon_or_keep(repo),
                max_commits,
            )
            .map_err(|e| anyhow::anyhow!(e))?;
            if badge {
                print_json(&report.shields_badge)
            } else {
                print_json(&report)
            }
        }
        Commands::PrBody {
            repo,
            base,
            head,
            ablation_json,
            out,
        } => {
            let body = vestige_mcp::tools::distribution::render_pr_body(
                &canon_or_keep(repo),
                &base,
                &head,
                ablation_json.as_deref(),
            )
            .map_err(|e| anyhow::anyhow!(e))?;
            emit_output(&body, out)
        }
        Commands::Doctor {
            repo,
            context_rot: _,
        } => {
            let report =
                vestige_mcp::tools::distribution::run_context_rot_doctor(&canon_or_keep(repo));
            print_json(&report)?;
            if report.total_concealed_unicode > 0 {
                std::process::exit(2);
            }
            Ok(())
        }
        Commands::Redteam => {
            let report = vestige_mcp::tools::distribution::run_unicode_redteam_suite();
            print_json(&report)?;
            if report.missed > 0 {
                std::process::exit(2);
            }
            Ok(())
        }
        Commands::Compliance {
            standard,
            repo,
            markdown,
            out,
        } => {
            let data_dir = cli_data_dir()?;
            let repo_abs = repo.map(canon_or_keep);
            let rendered = if standard.eq_ignore_ascii_case("otel-genai") && !markdown {
                serde_json::to_string_pretty(
                    &vestige_mcp::tools::distribution::export_otel_genai_spans_json(
                        &data_dir,
                        "vestige-control-plane",
                    ),
                )?
            } else {
                use vestige_mcp::tools::distribution::ComplianceStandard;
                let std_kind = if standard.eq_ignore_ascii_case("soc2") {
                    ComplianceStandard::Soc2
                } else if standard.eq_ignore_ascii_case("finra-4511")
                    || standard.eq_ignore_ascii_case("finra")
                {
                    ComplianceStandard::Finra4511
                } else if standard.eq_ignore_ascii_case("otel-genai") {
                    ComplianceStandard::OtelGenAi
                } else {
                    ComplianceStandard::EuAiAct
                };
                let annex = vestige_mcp::tools::distribution::generate_compliance_annex(
                    &data_dir,
                    repo_abs.as_deref(),
                    std_kind,
                );
                if markdown {
                    vestige_mcp::tools::distribution::render_compliance_markdown(&annex)
                } else {
                    serde_json::to_string_pretty(&annex)?
                }
            };
            emit_output(&rendered, out)
        }
        Commands::AuditShadow { root } => {
            let report =
                vestige_mcp::tools::distribution::run_shadow_ai_audit(&canon_or_keep(root));
            print_json(&report)?;
            if report.high_risk_files > 0 {
                std::process::exit(2);
            }
            Ok(())
        }
        Commands::Uninstall {
            clean,
            repo,
            dry_run,
        } => {
            if !clean {
                println!(
                    "vestige uninstall: pass --clean to remove hooks, aliases, merge-driver rules, and active leases (add --dry-run to preview)."
                );
                return Ok(());
            }
            let repo_abs = repo.map(canon_or_keep);
            let report = vestige_mcp::tools::distribution::run_clean_uninstall(
                &cli_data_dir()?,
                repo_abs.as_deref(),
                dry_run,
            )
            .map_err(|e| anyhow::anyhow!(e))?;
            print_json(&report)
        }
        Commands::Waive { id, reason } => run_waive(&id, &reason),
        Commands::ApproveRule { id } => run_approve_rule(&id),
        Commands::BenchProof {
            markdown,
            json,
            out,
        } => {
            let report = vestige_mcp::tools::viral_cli::run_bench_proof();
            let rendered = if json {
                serde_json::to_string_pretty(&report)?
            } else if markdown {
                vestige_mcp::tools::viral_cli::render_bench_proof_markdown(&report)
            } else {
                vestige_mcp::tools::viral_cli::render_bench_proof_ascii(&report)
            };
            emit_output(&rendered, out)?;
            if report.passed < report.total {
                std::process::exit(1);
            }
            Ok(())
        }
        Commands::Demo { json } => {
            let report = vestige_mcp::tools::viral_cli::run_demo();
            if json {
                print_json(&report)
            } else {
                println!(
                    "{}",
                    vestige_mcp::tools::viral_cli::render_demo_ascii(&report)
                );
                Ok(())
            }
        }
        Commands::DiffMind {
            since,
            markdown,
            json,
        } => {
            let storage = open_storage_readonly()?;
            let report = vestige_mcp::tools::viral_cli::run_diff_mind(storage.as_ref(), since)
                .map_err(|e| anyhow::anyhow!(e))?;
            if json {
                print_json(&report)
            } else {
                println!(
                    "{}",
                    vestige_mcp::tools::viral_cli::render_diff_mind_text(&report, markdown)
                );
                Ok(())
            }
        }
        Commands::Vaccine {
            repo,
            commits,
            inject,
            markdown,
            json,
        } => {
            let maybe_storage = if inject { Some(open_storage()?) } else { None };
            let report = vestige_mcp::tools::viral_cli::run_vaccine(
                &canon_or_keep(repo),
                commits,
                inject,
                maybe_storage.as_deref(),
            )
            .map_err(|e| anyhow::anyhow!(e))?;
            if json {
                print_json(&report)
            } else {
                println!(
                    "{}",
                    vestige_mcp::tools::viral_cli::render_vaccine_text(&report, markdown)
                );
                Ok(())
            }
        }
        Commands::Replay {
            algo,
            compare,
            json,
        } => {
            let report = vestige_mcp::tools::viral_cli::run_replay(algo, compare)
                .map_err(|e| anyhow::anyhow!(e))?;
            if json {
                print_json(&report)
            } else {
                println!(
                    "{}",
                    vestige_mcp::tools::viral_cli::render_replay_text(&report)
                );
                Ok(())
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct ReleaseAsset {
    target: &'static str,
    archive_ext: &'static str,
    binary_suffix: &'static str,
}

struct UpdateTempDir {
    path: PathBuf,
}

impl UpdateTempDir {
    fn create() -> anyhow::Result<Self> {
        let path = env::temp_dir().join(format!(
            "vestige-update-{}-{}",
            std::process::id(),
            Utc::now().timestamp_millis()
        ));
        fs::create_dir_all(&path)
            .with_context(|| format!("failed to create temp directory {}", path.display()))?;
        Ok(Self { path })
    }
}

impl Drop for UpdateTempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn release_asset_for(os: &str, arch: &str) -> anyhow::Result<ReleaseAsset> {
    let (target, archive_ext, binary_suffix) = match (os, arch) {
        ("macos", "aarch64") => ("aarch64-apple-darwin", "tar.gz", ""),
        ("macos", "x86_64") => ("x86_64-apple-darwin", "tar.gz", ""),
        ("linux", "x86_64") => ("x86_64-unknown-linux-gnu", "tar.gz", ""),
        ("linux", "aarch64") => ("aarch64-unknown-linux-gnu", "tar.gz", ""),
        ("windows", "x86_64") => ("x86_64-pc-windows-msvc", "zip", ".exe"),
        _ => anyhow::bail!(
            "unsupported platform for vestige update: {os}-{arch}. Download manually from https://github.com/samvallad33/vestige/releases"
        ),
    };
    Ok(ReleaseAsset {
        target,
        archive_ext,
        binary_suffix,
    })
}

fn normalize_release_tag(version: &str) -> String {
    if version.starts_with('v') {
        version.to_string()
    } else {
        format!("v{version}")
    }
}

fn release_download_url(asset: ReleaseAsset, version: Option<&str>) -> String {
    let archive_name = format!("vestige-mcp-{}.{}", asset.target, asset.archive_ext);
    match version {
        Some(v) => format!(
            "https://github.com/samvallad33/vestige/releases/download/{}/{archive_name}",
            normalize_release_tag(v)
        ),
        None => format!(
            "https://github.com/samvallad33/vestige/releases/latest/download/{archive_name}"
        ),
    }
}

fn download_file(url: &str, output: &Path, action: &str) -> anyhow::Result<()> {
    run_command(
        Command::new("curl")
            .args(["-fsSL", "-A", "vestige-cli", url, "-o"])
            .arg(output),
        action,
    )
}

fn verify_release_checksum(archive_path: &Path, checksum_path: &Path) -> anyhow::Result<()> {
    let raw = fs::read_to_string(checksum_path).with_context(|| {
        format!(
            "failed to read release checksum file {}",
            checksum_path.display()
        )
    })?;
    let expected = raw
        .split_whitespace()
        .next()
        .ok_or_else(|| anyhow::anyhow!("checksum file is empty"))?
        .to_ascii_lowercase();
    if expected.len() != 64 || !expected.chars().all(|ch| ch.is_ascii_hexdigit()) {
        anyhow::bail!("checksum file does not contain a valid SHA-256 hash");
    }
    let bytes = fs::read(archive_path)
        .with_context(|| format!("failed to read {}", archive_path.display()))?;
    if vestige_mcp::walk_verify::json::sha256_hex(&bytes) != expected {
        anyhow::bail!(
            "release archive checksum mismatch for {}",
            archive_path.display()
        );
    }
    Ok(())
}

fn latest_release_tag() -> anyhow::Result<String> {
    let temp_dir = UpdateTempDir::create()?;
    let metadata_path = temp_dir.path.join("latest-release.json");
    download_file(
        "https://api.github.com/repos/samvallad33/vestige/releases/latest",
        &metadata_path,
        "checking latest Vestige release",
    )?;
    let metadata: Value = serde_json::from_reader(fs::File::open(&metadata_path)?)
        .context("failed to parse latest Vestige release metadata")?;
    metadata
        .get("tag_name")
        .and_then(Value::as_str)
        .map(ToString::to_string)
        .ok_or_else(|| anyhow::anyhow!("latest Vestige release metadata did not include tag_name"))
}

fn find_sandwich_source_root(root: &Path) -> Option<PathBuf> {
    if root.join("hooks").is_dir() && root.join("agents").is_dir() {
        return Some(root.to_path_buf());
    }
    fs::read_dir(root).ok()?.flatten().find_map(|entry| {
        let p = entry.path();
        (p.is_dir() && p.join("hooks").is_dir() && p.join("agents").is_dir()).then_some(p)
    })
}

fn download_sandwich_source(version: Option<&str>, output_dir: &Path) -> anyhow::Result<PathBuf> {
    let tag = match version {
        Some(v) => normalize_release_tag(v),
        None => latest_release_tag()?,
    };
    let archive_path = output_dir.join(format!("vestige-source-{tag}.tar.gz"));
    let url = format!("https://github.com/samvallad33/vestige/archive/refs/tags/{tag}.tar.gz");
    kv("Sandwich source", &tag);
    download_file(&url, &archive_path, "downloading Vestige source archive")?;
    for entry in archive_listing(&archive_path, "tar.gz")?
        .lines()
        .filter(|l| !l.trim().is_empty())
    {
        normalize_archive_entry(entry)?;
    }
    run_command(
        Command::new("tar")
            .arg("-xzf")
            .arg(&archive_path)
            .arg("-C")
            .arg(output_dir),
        "extracting Vestige source archive with tar",
    )?;
    find_sandwich_source_root(output_dir).ok_or_else(|| {
        anyhow::anyhow!("Vestige source archive did not contain hooks/ and agents/ directories")
    })
}

fn home_dir() -> anyhow::Result<PathBuf> {
    if let Some(home) = env::var_os("HOME").filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(home));
    }
    directories::BaseDirs::new()
        .map(|dirs| dirs.home_dir().to_path_buf())
        .ok_or_else(|| anyhow::anyhow!("failed to locate home directory"))
}

fn is_scrubbed_hook_command(command: &str) -> bool {
    const NEEDLES: &[&str] = &[
        "synthesis-preflight.sh",
        "cwd-state-injector.sh",
        "vestige-pulse-daemon.sh",
        "preflight-swarm.sh",
        "load-all-memory.sh",
        "veto-detector.sh",
        "sanhedrin.sh",
        "synthesis-stop-validator.sh",
        "synthesis-gate.sh",
    ];
    NEEDLES.iter().any(|needle| command.contains(needle))
        || vestige_mcp::capsule::is_capsule_command(command)
}

fn scrub_vestige_hooks(settings: &mut Value) {
    let Some(hooks) = settings.get_mut("hooks").and_then(Value::as_object_mut) else {
        return;
    };
    for event_name in [
        "UserPromptSubmit",
        "Stop",
        "SessionStart",
        "PreCompact",
        "PostCompact",
    ] {
        let Some(groups) = hooks.get_mut(event_name).and_then(Value::as_array_mut) else {
            continue;
        };
        for group in groups.iter_mut() {
            if let Some(commands) = group.get_mut("hooks").and_then(Value::as_array_mut) {
                commands.retain(|hook| {
                    !hook
                        .get("command")
                        .and_then(Value::as_str)
                        .is_some_and(is_scrubbed_hook_command)
                });
            }
        }
        groups.retain(|g| {
            g.get("hooks")
                .and_then(Value::as_array)
                .is_some_and(|h| !h.is_empty())
        });
    }
    hooks.retain(|_, v| match v {
        Value::Array(items) => !items.is_empty(),
        Value::Object(items) => !items.is_empty(),
        Value::Null => false,
        _ => true,
    });
    if hooks.is_empty()
        && let Some(root) = settings.as_object_mut()
    {
        root.remove("hooks");
    }
}

fn merge_json(base: &mut Value, overlay: Value) {
    match (base, overlay) {
        (Value::Object(base_map), Value::Object(overlay_map)) => {
            for (key, value) in overlay_map {
                match base_map.get_mut(&key) {
                    Some(existing) => merge_json(existing, value),
                    None => {
                        base_map.insert(key, value);
                    }
                }
            }
        }
        (base, overlay) => *base = overlay,
    }
}

fn append_hook_fragment(settings: &mut Value, fragment_path: &Path) -> anyhow::Result<()> {
    let file = fs::File::open(fragment_path)
        .with_context(|| format!("failed to open {}", fragment_path.display()))?;
    let mut fragment: Value = serde_json::from_reader(file)
        .with_context(|| format!("failed to parse {}", fragment_path.display()))?;
    if let Some(Value::Object(frag_hooks)) =
        fragment.as_object_mut().and_then(|r| r.remove("hooks"))
    {
        if !settings.is_object() {
            *settings = json!({});
        }
        let Some(settings_root) = settings.as_object_mut() else {
            anyhow::bail!("settings root must be a JSON object");
        };
        let hooks_val = settings_root.entry("hooks").or_insert_with(|| json!({}));
        if !hooks_val.is_object() {
            *hooks_val = json!({});
        }
        let Some(hooks_obj) = hooks_val.as_object_mut() else {
            anyhow::bail!("hooks must be a JSON object");
        };
        for (event_name, incoming) in frag_hooks {
            if let Value::Array(groups) = incoming {
                let target = hooks_obj.entry(event_name).or_insert_with(|| json!([]));
                if !target.is_array() {
                    *target = json!([]);
                }
                if let Some(arr) = target.as_array_mut() {
                    for group in groups {
                        if !arr.contains(&group) {
                            arr.push(group);
                        }
                    }
                }
            }
        }
    }
    merge_json(settings, fragment);
    Ok(())
}

fn copy_companion_files(
    source_dir: &Path,
    destination_dir: &Path,
    allowed_extensions: &[&str],
    mode: u32,
    options: &SandwichInstallOptions,
) -> anyhow::Result<(usize, usize)> {
    fs::create_dir_all(destination_dir)?;
    let (mut copied, mut skipped) = (0, 0);
    for entry in fs::read_dir(source_dir)
        .with_context(|| format!("failed to read {}", source_dir.display()))?
    {
        let source = entry?.path();
        if !source.is_file() {
            continue;
        }
        let ext = source.extension().and_then(|e| e.to_str()).unwrap_or("");
        let Some(file_name) = source.file_name() else {
            continue;
        };
        if !allowed_extensions.contains(&ext)
            || (file_name.to_string_lossy() == "load-all-memory.sh"
                && !options.include_memory_loader)
        {
            continue;
        }
        let destination = destination_dir.join(file_name);
        if destination.exists() && !options.force {
            skipped += 1;
            continue;
        }
        fs::copy(&source, &destination).with_context(|| {
            format!(
                "failed to copy {} to {}",
                source.display(),
                destination.display()
            )
        })?;
        set_unix_mode(&destination, mode)?;
        copied += 1;
    }
    Ok((copied, skipped))
}

fn write_sanhedrin_env(
    hooks_dir: &Path,
    endpoint: &str,
    model: &str,
    dashboard_port: &str,
) -> anyhow::Result<()> {
    let q = |v: &str| format!("'{}'", v.replace('\'', "'\\''"));
    let env_path = hooks_dir.join("vestige-sanhedrin.env");
    fs::write(
        &env_path,
        format!(
            "VESTIGE_SANHEDRIN_ENABLED=1\nVESTIGE_SANHEDRIN_ENDPOINT={}\nVESTIGE_SANHEDRIN_MODEL={}\nVESTIGE_DASHBOARD_PORT={}\nVESTIGE_SANHEDRIN_CLAIM_MODE=1\nVESTIGE_SANHEDRIN_OUTPUT=json\n",
            q(endpoint),
            q(model),
            q(dashboard_port)
        ),
    )?;
    set_unix_mode(&env_path, 0o600)?;
    kv("Sanhedrin env", env_path.display());
    Ok(())
}

fn install_launchd_job(source_root: &Path, home: &Path, model: &str) -> anyhow::Result<()> {
    let launchd_dir = home.join("Library").join("LaunchAgents");
    fs::create_dir_all(&launchd_dir)?;
    let template_path = source_root
        .join("launchd")
        .join("com.vestige.mlx-server.plist.template");
    let template = fs::read_to_string(&template_path)
        .with_context(|| format!("failed to read {}", template_path.display()))?;
    let xml_escape = |s: &str| {
        s.replace('&', "&amp;")
            .replace('<', "&lt;")
            .replace('>', "&gt;")
            .replace('"', "&quot;")
            .replace('\'', "&apos;")
    };
    let rendered = template
        .replace("__HOME__", &xml_escape(&home.display().to_string()))
        .replace("__MODEL__", &xml_escape(model));
    let plist = launchd_dir.join("com.vestige.mlx-server.plist");
    fs::write(&plist, rendered)?;
    let _ = Command::new("launchctl").arg("unload").arg(&plist).status();
    run_command(
        Command::new("launchctl").arg("load").arg(&plist),
        "loading Vestige MLX launchd job",
    )?;
    kv("launchd", plist.display());
    Ok(())
}

fn remove_legacy_launchd_job(home: &Path) {
    if env::consts::OS != "macos" {
        return;
    }
    let plist = home.join("Library/LaunchAgents/com.vestige.mlx-server.plist");
    if plist.exists() {
        let _ = Command::new("launchctl").arg("unload").arg(&plist).status();
        if fs::remove_file(&plist).is_ok() {
            kv("launchd", "removed old Sanhedrin launchd job");
        }
    }
}

fn read_settings_for_update(settings_path: &Path) -> anyhow::Result<Value> {
    let raw = match fs::read_to_string(settings_path) {
        Ok(raw) => raw,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(json!({})),
        Err(err) => {
            return Err(err).with_context(|| format!("failed to read {}", settings_path.display()));
        }
    };
    if raw.trim().is_empty() {
        return Ok(json!({}));
    }
    let settings: Value = serde_json::from_str(&raw).with_context(|| {
        format!(
            "{} is not valid JSON; fix or move it and re-run (it was left unchanged)",
            settings_path.display()
        )
    })?;
    anyhow::ensure!(
        settings.is_object(),
        "{} does not hold a JSON object; fix or move it and re-run (it was left unchanged)",
        settings_path.display()
    );
    Ok(settings)
}

fn backup_settings_before_rewrite(claude_dir: &Path, settings_path: &Path) -> anyhow::Result<()> {
    if !settings_path.exists() {
        return Ok(());
    }
    let first = claude_dir.join("settings.json.bak.pre-sandwich");
    let mut targets = vec![claude_dir.join("settings.json.bak.last-sandwich")];
    if !first.exists() {
        targets.push(first);
    }
    for target in targets {
        fs::copy(settings_path, &target)
            .with_context(|| format!("failed to back up to {}", target.display()))?;
        set_unix_mode(&target, 0o600)?;
    }
    Ok(())
}

fn install_sandwich_from_source(
    source_root: &Path,
    options: &SandwichInstallOptions,
) -> anyhow::Result<()> {
    let home = home_dir()?;
    let claude_dir = home.join(".claude");
    let hooks_dir = claude_dir.join("hooks");
    let agents_dir = claude_dir.join("agents");
    let settings_path = claude_dir.join("settings.json");
    let source_root =
        find_sandwich_source_root(source_root).unwrap_or_else(|| source_root.to_path_buf());
    anyhow::ensure!(
        source_root.join("hooks").is_dir() && source_root.join("agents").is_dir(),
        "Cognitive Sandwich source missing hooks/ or agents/: {}",
        source_root.display()
    );

    let enable_preflight = options.enable_preflight || options.enable_sandwich;
    let mut enable_sanhedrin =
        options.enable_sanhedrin || options.enable_sandwich || options.with_launchd;
    let mut with_launchd = options.with_launchd;
    if with_launchd && (env::consts::OS != "macos" || env::consts::ARCH != "aarch64") {
        println!(
            "{}",
            "--with-launchd is Apple Silicon only; using endpoint-backed Sanhedrin instead."
                .yellow()
        );
        with_launchd = false;
        enable_sanhedrin = true;
    }

    let mut settings = read_settings_for_update(&settings_path)?;
    fs::create_dir_all(&claude_dir)?;
    let (hc, hs) = copy_companion_files(
        &source_root.join("hooks"),
        &hooks_dir,
        &["sh", "py"],
        0o755,
        options,
    )?;
    let (jc, js) = copy_companion_files(
        &source_root.join("hooks"),
        &hooks_dir,
        &["json"],
        0o644,
        options,
    )?;
    let (ac, a_s) = copy_companion_files(
        &source_root.join("agents"),
        &agents_dir,
        &["md"],
        0o644,
        options,
    )?;
    kv(
        "Hooks",
        format!("{} installed, {} skipped", hc + jc, hs + js),
    );
    kv("Agents", format!("{ac} installed, {a_s} skipped"));

    if !with_launchd {
        remove_legacy_launchd_job(&home);
    }

    let dashboard_port = env::var("VESTIGE_DASHBOARD_PORT").unwrap_or_else(|_| "3927".to_string());
    let mut endpoint = options
        .sanhedrin_endpoint
        .clone()
        .or_else(|| env::var("VESTIGE_SANHEDRIN_ENDPOINT").ok())
        .or_else(|| env::var("MLX_ENDPOINT").ok())
        .unwrap_or_default()
        .trim_end_matches('/')
        .to_string();
    let mut model = options
        .sanhedrin_model
        .clone()
        .or_else(|| env::var("VESTIGE_SANHEDRIN_MODEL").ok())
        .or_else(|| env::var("VESTIGE_SANDWICH_MODEL").ok())
        .unwrap_or_default();
    if with_launchd {
        if endpoint.is_empty() {
            endpoint = "http://127.0.0.1:8080/v1/chat/completions".to_string();
        }
        if model.is_empty() {
            model = "mlx-community/Qwen3.6-35B-A3B-4bit".to_string();
        }
    }
    if enable_sanhedrin {
        if endpoint.is_empty() || model.is_empty() {
            println!(
                "{}",
                "Sanhedrin enabled without a verifier model; it will fail open until VESTIGE_SANHEDRIN_ENDPOINT and VESTIGE_SANHEDRIN_MODEL are set.".yellow()
            );
        }
        write_sanhedrin_env(&hooks_dir, &endpoint, &model, &dashboard_port)?;
    }
    if with_launchd {
        install_launchd_job(&source_root, &home, &model)?;
    }

    backup_settings_before_rewrite(&claude_dir, &settings_path)?;
    scrub_vestige_hooks(&mut settings);
    if enable_preflight {
        append_hook_fragment(
            &mut settings,
            &source_root.join("hooks/settings.preflight.fragment.json"),
        )?;
    }
    if enable_sanhedrin {
        append_hook_fragment(
            &mut settings,
            &source_root.join("hooks/settings.sanhedrin.fragment.json"),
        )?;
    }
    if options.enable_capsule {
        let fragment = vestige_mcp::capsule::load_fragment(
            &source_root.join("hooks/settings.capsule.fragment.json"),
        )
        .map_err(|err| anyhow::anyhow!(err))?;
        vestige_mcp::capsule::append_fragment(&mut settings, &fragment);
    }

    let mut rendered = serde_json::to_vec_pretty(&settings)?;
    rendered.push(b'\n');
    fs::write(&settings_path, rendered)
        .with_context(|| format!("failed to write {}", settings_path.display()))?;

    if enable_preflight || enable_sanhedrin {
        let mut layers = Vec::new();
        if enable_preflight {
            layers.push("preflight");
        }
        if enable_sanhedrin {
            layers.push("sanhedrin");
        }
        kv(
            "Settings",
            format!("enabled optional layer(s): {}", layers.join(", ")),
        );
    } else {
        kv(
            "Settings",
            "no Vestige Claude Code hooks enabled by default",
        );
    }
    Ok(())
}

fn run_sandwich_install(
    version: Option<&str>,
    options: &SandwichInstallOptions,
) -> anyhow::Result<()> {
    println!(
        "{}\n",
        "=== Vestige Cognitive Sandwich Install ===".cyan().bold()
    );
    if let Some(source_root) = &options.src {
        install_sandwich_from_source(source_root, options)?;
    } else {
        let temp_dir = UpdateTempDir::create()?;
        let source_root = download_sandwich_source(version, &temp_dir.path)?;
        install_sandwich_from_source(&source_root, options)?;
    }
    println!();
    let any_enabled = options.enable_preflight
        || options.enable_sandwich
        || options.enable_sanhedrin
        || options.with_launchd
        || options.enable_capsule;
    let msg = if any_enabled {
        "Cognitive Sandwich files updated. Restart Claude Code to use enabled optional hooks."
    } else {
        "Cognitive Sandwich files updated. No hooks enabled; no automatic model calls."
    };
    println!("{}", msg.green().bold());
    Ok(())
}

fn run_command(command: &mut Command, action: &str) -> anyhow::Result<()> {
    let status = command
        .status()
        .with_context(|| format!("failed to start {action}"))?;
    anyhow::ensure!(status.success(), "{action} failed with status {status}");
    Ok(())
}

fn create_private_file(path: &Path) -> std::io::Result<fs::File> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(path)
    }
    #[cfg(not(unix))]
    {
        fs::File::create(path)
    }
}

fn command_output(command: &mut Command, action: &str) -> anyhow::Result<String> {
    let output = command
        .output()
        .with_context(|| format!("failed to start {action}"))?;
    anyhow::ensure!(
        output.status.success(),
        "{action} failed with status {}",
        output.status
    );
    Ok(String::from_utf8_lossy(&output.stdout).to_string())
}

fn powershell_quote(value: &Path) -> String {
    format!("'{}'", value.display().to_string().replace('\'', "''"))
}

fn normalize_archive_entry(entry: &str) -> anyhow::Result<String> {
    let normalized = entry.trim().replace('\\', "/");
    let normalized = normalized.strip_prefix("./").unwrap_or(&normalized);
    if normalized.is_empty()
        || normalized.starts_with('/')
        || normalized.get(1..2) == Some(":")
        || normalized
            .split('/')
            .any(|part| part.is_empty() || part == "..")
    {
        anyhow::bail!("archive contains unsafe entry: {entry}");
    }
    Ok(normalized.to_string())
}

fn archive_listing(archive_path: &Path, archive_ext: &str) -> anyhow::Result<String> {
    match archive_ext {
        "tar.gz" => command_output(
            Command::new("tar").arg("-tzf").arg(archive_path),
            "listing Vestige archive with tar",
        ),
        "zip" => command_output(
            Command::new("powershell").args(["-NoProfile", "-Command"]).arg(format!(
                "Add-Type -AssemblyName System.IO.Compression.FileSystem; \
                 $zip = [System.IO.Compression.ZipFile]::OpenRead({}); \
                 try {{ $zip.Entries | ForEach-Object {{ $_.FullName }} }} finally {{ $zip.Dispose() }}",
                powershell_quote(archive_path)
            )),
            "listing Vestige archive with PowerShell",
        ),
        other => anyhow::bail!("unsupported release archive extension: {other}"),
    }
}

fn extract_archive(
    archive_path: &Path,
    output_dir: &Path,
    archive_ext: &str,
    expected_members: &[String],
) -> anyhow::Result<()> {
    let listing = archive_listing(archive_path, archive_ext)?;
    let expected: HashSet<&str> = expected_members.iter().map(String::as_str).collect();
    for entry in listing.lines().filter(|line| !line.trim().is_empty()) {
        let normalized = normalize_archive_entry(entry)?;
        anyhow::ensure!(
            expected.contains(normalized.as_str()),
            "release archive contains unexpected entry: {entry}"
        );
    }
    match archive_ext {
        "tar.gz" => run_command(
            Command::new("tar")
                .arg("-xzf")
                .arg(archive_path)
                .arg("-C")
                .arg(output_dir),
            "extracting Vestige release archive with tar",
        ),
        "zip" => run_command(
            Command::new("powershell")
                .args(["-NoProfile", "-Command"])
                .arg(format!(
                    "Expand-Archive -LiteralPath {} -DestinationPath {} -Force",
                    powershell_quote(archive_path),
                    powershell_quote(output_dir)
                )),
            "extracting Vestige release archive with PowerShell",
        ),
        other => anyhow::bail!("unsupported release archive extension: {other}"),
    }
}

fn replace_binary(source: &Path, destination: &Path) -> anyhow::Result<()> {
    let file_name = destination
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| anyhow::anyhow!("invalid destination path {}", destination.display()))?;
    let temp_destination = destination.with_file_name(format!(
        ".{file_name}.vestige-update-{}",
        std::process::id()
    ));
    fs::copy(source, &temp_destination).with_context(|| {
        format!(
            "failed to stage {} for install at {}",
            source.display(),
            temp_destination.display()
        )
    })?;
    set_unix_mode(&temp_destination, 0o755)?;

    #[cfg(windows)]
    if destination.exists() {
        let backup = destination.with_extension("exe.old");
        let _ = fs::remove_file(&backup);
        if fs::rename(destination, &backup).is_err() {
            fs::remove_file(destination).with_context(|| {
                format!(
                    "failed to replace {}. Close running Vestige processes and retry",
                    destination.display()
                )
            })?;
        }
    }

    fs::rename(&temp_destination, destination).with_context(|| {
        let _ = fs::remove_file(&temp_destination);
        format!(
            "failed to install {}. If this is a system directory, retry with: sudo vestige update",
            destination.display()
        )
    })
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
fn run_update(
    version: Option<String>,
    install_dir: Option<PathBuf>,
    dry_run: bool,
    no_sandwich: bool,
    sandwich_companion: bool,
    sandwich: SandwichInstallOptions,
) -> anyhow::Result<()> {
    println!("{}\n", "=== Vestige Update ===".cyan().bold());
    let asset = release_asset_for(env::consts::OS, env::consts::ARCH)?;
    let current_exe = env::current_exe().context("failed to locate current vestige executable")?;
    let install_dir = match install_dir {
        Some(path) => path,
        None => current_exe
            .parent()
            .ok_or_else(|| anyhow::anyhow!("current executable has no parent directory"))?
            .to_path_buf(),
    };
    let url = release_download_url(asset, version.as_deref());
    let archive_name = format!("vestige-mcp-{}.{}", asset.target, asset.archive_ext);

    kv("Current version", env!("CARGO_PKG_VERSION"));
    kv("Release", version.as_deref().unwrap_or("latest"));
    kv("Target", asset.target);
    kv("Install dir", install_dir.display());
    kv("Download", &url);
    if dry_run {
        println!("\n{}", "Dry run: no files changed.".yellow().bold());
        return Ok(());
    }

    fs::create_dir_all(&install_dir).with_context(|| {
        format!(
            "failed to create install directory {}",
            install_dir.display()
        )
    })?;
    let temp_dir = UpdateTempDir::create()?;
    let archive_path = temp_dir.path.join(&archive_name);
    let checksum_path = temp_dir.path.join(format!("{archive_name}.sha256"));

    println!("\n{}", "Downloading release archive...".cyan());
    download_file(&url, &archive_path, "downloading Vestige release archive")?;
    download_file(
        &format!("{url}.sha256"),
        &checksum_path,
        "downloading Vestige release checksum",
    )?;
    verify_release_checksum(&archive_path, &checksum_path)?;

    let binaries = [
        "vestige",
        "vestige-mcp",
        "vestige-hook",
        "vestige-restore",
        "vestige-upgrade",
    ];
    let expected_members: Vec<String> = binaries
        .iter()
        .map(|b| format!("{b}{}", asset.binary_suffix))
        .collect();

    println!("{}", "Extracting release archive...".cyan());
    extract_archive(
        &archive_path,
        &temp_dir.path,
        asset.archive_ext,
        &expected_members,
    )?;
    for filename in &expected_members {
        let source = temp_dir.path.join(filename);
        anyhow::ensure!(
            source.exists(),
            "release archive is missing expected binary: {filename}"
        );
        let destination = install_dir.join(filename);
        println!("  {} {}", "install".dimmed(), destination.display());
        replace_binary(&source, &destination)?;
    }

    println!();
    let installed_mcp = install_dir.join(format!("vestige-mcp{}", asset.binary_suffix));
    if let Ok(output) = Command::new(&installed_mcp).arg("--version").output()
        && output.status.success()
    {
        let ver = String::from_utf8_lossy(&output.stdout).trim().to_string();
        if !ver.is_empty() {
            kv("Installed", ver.green());
        }
    }
    println!(
        "{}",
        "Binary update complete. Restart your MCP client to pick up the new binary."
            .green()
            .bold()
    );

    if sandwich_companion && !no_sandwich {
        println!(
            "\n{}",
            "Updating Cognitive Sandwich companion files...".cyan()
        );
        run_sandwich_install(version.as_deref(), &sandwich)?;
    } else if no_sandwich {
        println!(
            "{}",
            "Skipped Cognitive Sandwich companion update (--no-sandwich).".yellow()
        );
    } else {
        println!(
            "{}",
            "Skipped Cognitive Sandwich companion update (default). Pass --sandwich-companion to refresh Claude Code companion files.".yellow()
        );
    }
    Ok(())
}

fn run_stats(show_tagging: bool, show_states: bool) -> anyhow::Result<()> {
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

fn print_distribution_bar(label: &str, count: usize, total: usize, color: &str) {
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

fn run_health() -> anyhow::Result<()> {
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
fn run_reflex(since: String, replay: Vec<PathBuf>) -> anyhow::Result<()> {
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
fn run_coach(replay: Vec<PathBuf>) -> anyhow::Result<()> {
    print_json(&vestige_mcp::tools::reflex::coach_replay_jsonl(&replay))
}

fn cli_data_dir() -> anyhow::Result<PathBuf> {
    if let Some(path) = CLI_DATA_DIR.get() {
        return Ok(path.clone());
    }
    if let Some(value) = env::var_os("VESTIGE_DATA_DIR").filter(|v| !v.is_empty()) {
        return Ok(expand_tilde(PathBuf::from(value)));
    }
    vestige_core::data_dir::default_data_dir()
        .ok_or_else(|| anyhow::anyhow!("Could not determine project directories"))
}

fn expand_tilde(path: PathBuf) -> PathBuf {
    let mut components = path.components();
    if matches!(components.next(), Some(std::path::Component::Normal(first)) if first == "~") {
        let rest = components.as_path().to_path_buf();
        return home_dir().map(|h| h.join(rest)).unwrap_or(path);
    }
    path
}

fn cli_db_path() -> anyhow::Result<PathBuf> {
    Ok(cli_data_dir()?.join("vestige.db"))
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
fn run_universal_import(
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

fn run_upgrade(dry_run: bool) -> anyhow::Result<()> {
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

fn run_consolidate() -> anyhow::Result<()> {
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
struct RestoreBackupWrapper {
    text: String,
}

#[derive(serde::Deserialize)]
struct RestoreRecallResult {
    results: Vec<RestoreMemoryBackup>,
}

#[derive(serde::Deserialize)]
struct RestoreMemoryBackup {
    content: String,
    #[serde(alias = "nodeType")]
    node_type: Option<String>,
    tags: Option<Vec<String>>,
    source: Option<String>,
    scope: Option<String>,
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
fn run_restore(backup_path: PathBuf) -> anyhow::Result<()> {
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

const STRATA_EXACT_RESTORE_HINT: &str = "For an exact restore, stop Vestige and copy the log/ of a `vestige backup` directory (and its store.meta, when present) into the data directory in place of the existing log/.";

fn is_strata(storage: &Arc<Storage>) -> bool {
    vestige_mcp::strata_memory::is_strata_backend(storage.as_ref())
}

fn resolve_existing_prefix(path: &Path) -> anyhow::Result<PathBuf> {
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

fn path_size(path: &Path) -> u64 {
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
fn format_size(bytes: u64) -> String {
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
fn run_strata_verify(dir: PathBuf, expect_key: Option<String>) -> anyhow::Result<()> {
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

fn run_migrate_to_strata(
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

fn run_provenance(command: ProvenanceCommands) -> anyhow::Result<()> {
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

fn open_storage() -> anyhow::Result<Arc<Storage>> {
    let dir = cli_data_dir()?;
    vestige_mcp::v3_launch::upgrade_or_refuse(&dir.join("vestige.db"))?;
    let Some(lock) = take_cli_lock_arc(&dir)? else {
        return Err(served_elsewhere(&dir));
    };
    Ok(vestige_mcp::strata_memory::open_with_serve_lock(
        &dir, lock,
    )?)
}

fn copy_dir_for_readonly_snapshot(src: &Path, dst: &Path) -> std::io::Result<()> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str == ".serve.lock"
            || name_str.ends_with(".lock")
            || name_str.ends_with(".sock")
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
            let _ = fs::copy(&src_path, &dst_path);
        }
    }
    Ok(())
}

/// Non-blocking read-only storage handle for CLI inspection commands (`stats`, `health`,
/// `pr-audit`, `fence`, `diff-mind`, `export`, `causal-walk`, `query`, `project`, `compose`,
/// `provenance status`, etc.) so a running `vestige-mcp` daemon never blocks CLI reads.
fn open_storage_readonly() -> anyhow::Result<Arc<Storage>> {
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

fn take_cli_lock_arc(dir: &Path) -> anyhow::Result<Option<Arc<fs::File>>> {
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

fn take_cli_lock(dir: &Path) -> anyhow::Result<bool> {
    Ok(take_cli_lock_arc(dir)?.is_some())
}

fn store_holder(dir: &Path) -> String {
    match vestige_mcp::attach::probe_owner_blocking(dir) {
        Some(pid) => format!("vestige-mcp (pid {pid})"),
        None => "another Vestige process (a vestige command, vestige-upgrade, or a server that is not answering)".to_string(),
    }
}

fn served_elsewhere(dir: &Path) -> anyhow::Error {
    anyhow::anyhow!(
        "{} is serving {}. This command opens the log directly, and the log has one \
         writer, so it runs only while no Vestige server holds the store. Use the matching \
         MCP tool through your agent, or stop the Vestige server and run it again. \
         `vestige backup` works while a server runs.",
        store_holder(dir),
        dir.display()
    )
}

fn fetch_paginated<F>(mut page_fn: F) -> anyhow::Result<Vec<KnowledgeNode>>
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

fn fetch_all_nodes(storage: &Arc<Storage>) -> anyhow::Result<Vec<KnowledgeNode>> {
    fetch_paginated(|limit, offset| storage.get_all_nodes(limit, offset))
}

fn fetch_nodes_in_scope(storage: &Arc<Storage>, scope: &str) -> anyhow::Result<Vec<KnowledgeNode>> {
    fetch_paginated(|limit, offset| storage.get_all_nodes_in_scope(scope, limit, offset))
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
fn run_backup(output: PathBuf) -> anyhow::Result<()> {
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

fn run_backup_through_server(data_dir: &Path, output: &Path) -> anyhow::Result<()> {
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

fn copy_dir_all(from: &Path, to: &Path) -> std::io::Result<()> {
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

fn check_strata_backup_destination(data_dir: &Path, output: &Path) -> anyhow::Result<()> {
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

fn print_strata_backup_summary(data_dir: &Path, output: &Path) {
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

fn run_selftest() -> anyhow::Result<()> {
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
fn run_forgotten_lesson(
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
struct ExportedMemory<'a> {
    #[serde(flatten)]
    node: &'a KnowledgeNode,
    #[serde(skip_serializing_if = "Option::is_none")]
    scope: Option<&'a str>,
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
fn run_export(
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

#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
fn run_portable_export(output: PathBuf) -> anyhow::Result<()> {
    println!("{}\n", "=== Vestige Portable Export ===".cyan().bold());
    let storage = open_storage()?;
    if is_strata(&storage) {
        anyhow::bail!(
            "unavailable_in_4_0: portable-export is not available on Strata in Vestige 4.0: a Strata log does not write portable archives yet. {STRATA_PORTABLE_ALTERNATIVES}"
        );
    }
    ensure_parent_dir(&output)?;
    let archive = storage.export_portable_archive_to_path(&output)?;
    let size_display = format_size(fs::metadata(&output)?.len());
    kv("Archive", output.display());
    kv("Format", &archive.archive_format);
    kv("Schema", archive.schema_version);
    kv("Tables", archive.tables.len());
    kv("Rows", archive.total_rows());
    println!(
        "\n{}",
        format!(
            "Portable export complete: {} ({size_display})",
            output.display()
        )
        .green()
        .bold()
    );
    Ok(())
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
fn run_portable_import(input: PathBuf, merge: bool) -> anyhow::Result<()> {
    println!("{}\n", "=== Vestige Portable Import ===".cyan().bold());
    kv("Archive", input.display());
    let mode = if merge {
        PortableImportMode::Merge
    } else {
        PortableImportMode::EmptyOnly
    };
    println!(
        "{}\n",
        if merge {
            "Mode: merge into existing database"
        } else {
            "Mode: empty database only"
        }
        .yellow()
    );
    let storage = open_storage()?;
    if is_strata(&storage) {
        anyhow::bail!(
            "unavailable_in_4_0: portable-import is not available on Strata in Vestige 4.0: a Strata log does not read portable archives yet. {STRATA_EXACT_RESTORE_HINT} `vestige restore <file.json>` re-ingests a `vestige export` file as new memories."
        );
    }
    let report = storage.import_portable_archive_from_path(&input, mode)?;
    kv("Tables imported", report.tables_imported);
    kv("Rows imported", report.rows_imported);
    kv("Tables skipped", report.tables_skipped);
    kv("FTS rebuilt", report.fts_rebuilt);
    if merge {
        kv(
            "Merge",
            format!(
                "{} inserted, {} updated, {} deleted, {} skipped, {} kept local",
                report.rows_inserted,
                report.rows_updated,
                report.rows_deleted,
                report.rows_skipped,
                report.conflicts_kept_local
            ),
        );
    }
    println!("\n{}", "Portable import complete.".green().bold());
    Ok(())
}

const STRATA_PORTABLE_ALTERNATIVES: &str = "Use `vestige export <file> --format json` (or jsonl) for the memories, or `vestige backup <dir>` for an exact copy of the log. For another device, use `vestige mesh sync`.";

fn run_sync(archive: Option<PathBuf>, cloud: bool, endpoint: Option<String>) -> anyhow::Result<()> {
    if cloud {
        return run_sync_cloud(endpoint);
    }
    let archive = archive.ok_or_else(|| {
        anyhow::anyhow!(
            "no sync target: pass an archive path for file sync, or --cloud for Vestige Cloud"
        )
    })?;
    println!("{}\n", "=== Vestige File Sync ===".cyan().bold());
    kv("Archive", archive.display());
    let storage = open_storage()?;
    refuse_sync_on_strata(&storage)?;
    print_sync_report(&storage.sync_portable_archive_file(&archive)?);
    Ok(())
}

fn refuse_sync_on_strata(storage: &Arc<Storage>) -> anyhow::Result<()> {
    if is_strata(storage) {
        let paired = cli_data_dir()
            .ok()
            .and_then(|d| fs::read(d.join("mesh/peers.json")).ok())
            .is_some_and(|b| serde_json::from_slice::<Vec<Value>>(&b).is_ok_and(|p| !p.is_empty()));
        if paired {
            anyhow::bail!(
                "this store is paired. Run `vestige mesh sync`. Portable archive sync stays unavailable_in_4_0 on Strata: a Strata log does not write or read a portable archive. Nothing was read or written."
            );
        }
        anyhow::bail!(
            "unavailable_in_4_0: sync is not available on Strata in Vestige 4.0: sync merges portable archives, which a Strata log does not write or read yet. Nothing was read or written. Run `vestige mesh sync` after `vestige mesh pair`. {STRATA_PORTABLE_ALTERNATIVES}"
        );
    }
    Ok(())
}

fn run_mesh(command: MeshCommands) -> anyhow::Result<()> {
    let dir = cli_data_dir()?;
    let (action, args) = mesh_args(command);
    if matches!(action, "status" | "sync" | "pull")
        && vestige_mcp::attach::probe_owner_blocking(&dir).is_some()
    {
        let maintain_args = match action {
            "status" => json!({"action": "mesh_status"}),
            "pull" => json!({"action": "mesh_sync", "handle": args.get("handle")}),
            _ => json!({
                "action": "mesh_sync",
                "listen": args.get("listen").and_then(Value::as_bool).unwrap_or(false),
                "once": args.get("once").and_then(Value::as_bool).unwrap_or(false),
                "handle": args.get("handle"),
            }),
        };
        return print_json(&vestige_mcp::attach::call_tool_blocking(
            &dir,
            "maintain",
            maintain_args,
        )?);
    }
    if !take_cli_lock(&dir)? {
        anyhow::bail!(
            "{} holds this store. Pairing, unpair, fork, export and import write the log, so they run only while no server holds it. `vestige mesh status` and `vestige mesh sync` run through the server.",
            store_holder(&dir)
        );
    }
    let storage = open_storage()?;
    anyhow::ensure!(is_strata(&storage), "vestige mesh runs on a Strata log");
    let response = current_thread_rt()?
        .block_on(vestige_mcp::mesh::dispatch(&storage, &args))
        .map_err(|err| anyhow::anyhow!(err))?;
    print_json(&response)
}

fn mesh_args(command: MeshCommands) -> (&'static str, Value) {
    match command {
        MeshCommands::Pair {
            code,
            bind,
            ticket_file,
            wait_file,
            confirm,
        } => (
            "pair",
            json!({"action": "pair", "code": code, "bind": bind, "ticket_file": ticket_file, "wait_file": wait_file, "confirm": confirm}),
        ),
        MeshCommands::Join {
            code,
            ticket,
            ticket_file,
            response_file,
            bind,
            confirm,
        } => (
            "join",
            json!({"action": "join", "code": code, "ticket": ticket, "ticket_file": ticket_file, "response_file": response_file, "bind": bind, "confirm": confirm}),
        ),
        MeshCommands::Status => ("status", json!({"action": "status"})),
        MeshCommands::Sync { listen, once } => (
            "sync",
            json!({"action": "sync", "listen": listen, "once": once}),
        ),
        MeshCommands::Pull { handle } => ("pull", json!({"action": "pull", "handle": handle})),
        MeshCommands::Unpair { did } => ("unpair", json!({"action": "unpair", "did": did})),
        MeshCommands::ForkIdentity => ("fork", json!({"action": "fork"})),
        MeshCommands::ExportChain { dir } => ("export", json!({"action": "export", "dir": dir})),
        MeshCommands::ImportChain { dir, confirm } => (
            "import",
            json!({"action": "import", "dir": dir, "confirm": confirm}),
        ),
    }
}

#[cfg(feature = "cloud-sync")]
fn run_sync_cloud(endpoint: Option<String>) -> anyhow::Result<()> {
    let endpoint = endpoint
        .or_else(|| env::var("VESTIGE_CLOUD_ENDPOINT").ok())
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "Vestige Pro syncs your agent's memory across machines, end-to-end encrypted \
                 ($19/month).\n  Subscribe: https://github.com/samvallad33/vestige#vestige-pro\n  \
                 Already subscribed? Pass --endpoint or set VESTIGE_CLOUD_ENDPOINT from your \
                 welcome email."
            )
        })?;
    let sync_key = env::var("VESTIGE_CLOUD_SYNC_KEY")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "no sync key set. Your local memory is free forever; syncing it across machines \
                 is Vestige Pro ($19/month, zero-knowledge encrypted).\n  Subscribe: \
                 https://github.com/samvallad33/vestige#vestige-pro\n  Already subscribed? Set \
                 VESTIGE_CLOUD_SYNC_KEY from your welcome email."
            )
        })?;
    let encryption_key = env::var("VESTIGE_CLOUD_ENCRYPTION_KEY")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "no encryption key: set VESTIGE_CLOUD_ENCRYPTION_KEY to a strong passphrase. \
                 Vestige Pro refuses plaintext cloud sync. Use the same passphrase on every \
                 device; it cannot be recovered by Vestige."
            )
        })?;

    println!("{}\n", "=== Vestige Cloud Sync ===".cyan().bold());
    kv("Endpoint", &endpoint);
    kv(
        "Encryption",
        "zero-knowledge (XChaCha20-Poly1305) — your data is encrypted before upload".green(),
    );
    let storage = open_storage()?;
    refuse_sync_on_strata(&storage)?;
    print_sync_report(&storage.sync_portable_archive_cloud(
        &endpoint,
        &sync_key,
        Some(encryption_key),
    )?);
    Ok(())
}

#[cfg(not(feature = "cloud-sync"))]
fn run_sync_cloud(_endpoint: Option<String>) -> anyhow::Result<()> {
    anyhow::bail!(
        "this build was compiled without the `cloud-sync` feature. 4.0 builds leave \
         it off. Building from source? Add --features cloud-sync."
    )
}

fn print_sync_report(report: &vestige_core::PortableSyncReport) {
    if let Some(pull) = &report.pull {
        println!("{}", "Pull: merged remote archive".yellow());
        println!(
            "  {} inserted, {} updated, {} deleted, {} skipped, {} kept local",
            pull.rows_inserted,
            pull.rows_updated,
            pull.rows_deleted,
            pull.rows_skipped,
            pull.conflicts_kept_local
        );
    } else {
        println!(
            "{}",
            "Pull: archive does not exist yet; creating it".yellow()
        );
    }
    println!("{}", "Push: wrote merged local state".yellow());
    println!(
        "{}",
        format!(
            "Sync complete: {} tables, {} rows",
            report.pushed_tables, report.pushed_rows
        )
        .green()
        .bold()
    );
}

fn run_gc(
    min_retention: f64,
    max_age_days: Option<u64>,
    dry_run: bool,
    yes: bool,
) -> anyhow::Result<()> {
    println!("{}\n", "=== Vestige Garbage Collection ===".cyan().bold());
    let storage = open_storage()?;
    let strata = is_strata(&storage);
    if strata && !dry_run {
        anyhow::bail!(vestige_mcp::strata_memory::withheld_message("gc deletion"));
    }
    let all_nodes = fetch_all_nodes(&storage)?;
    let now = Utc::now();
    let candidates: Vec<&KnowledgeNode> = all_nodes
        .iter()
        .filter(|node| {
            node.retention_strength < min_retention
                && max_age_days.is_none_or(|max_days| {
                    let age = (now - node.created_at).num_days();
                    age >= 0 && age.cast_unsigned() >= max_days
                })
        })
        .collect();

    kv("Min retention threshold", min_retention);
    if let Some(max_days) = max_age_days {
        kv("Max age", format!("{max_days} days"));
    }
    kv(
        if strata {
            "Below threshold"
        } else {
            "Candidates for deletion"
        },
        format!("{} / {} total", candidates.len(), all_nodes.len()),
    );

    if candidates.is_empty() {
        println!(
            "\n{}",
            "No memories match the garbage collection criteria.".green()
        );
        return Ok(());
    }

    println!(
        "\n{}",
        if strata {
            "Sample of memories below the threshold:"
        } else {
            "Sample of memories to be removed:"
        }
        .yellow()
        .bold()
    );
    let sample_count = candidates.len().min(10);
    for node in candidates.iter().take(sample_count) {
        println!(
            "  {} [ret={:.3}, age={}d] {}",
            node.id.get(..8).unwrap_or(&node.id).dimmed(),
            node.retention_strength,
            (now - node.created_at).num_days(),
            truncate(&node.content, 60).dimmed()
        );
    }
    if candidates.len() > sample_count {
        println!(
            "  {} ... and {} more",
            "".dimmed(),
            candidates.len() - sample_count
        );
    }

    if dry_run {
        let line = if strata {
            format!(
                "Dry run: {} memories are below the threshold. Deleting them is withheld on Strata in Vestige 4.0 (the log is append-only), so gc cannot remove them.",
                candidates.len()
            )
        } else {
            format!(
                "Dry run: {} memories would be deleted. Re-run without --dry-run to delete.",
                candidates.len()
            )
        };
        println!("\n{}", line.yellow().bold());
        return Ok(());
    }

    if !yes {
        print!(
            "\n{} Delete {} memories? This cannot be undone. [y/N] ",
            "WARNING:".red().bold(),
            candidates.len()
        );
        std::io::stdout().flush()?;
        let mut input = String::new();
        std::io::stdin().read_line(&mut input)?;
        if !matches!(input.trim().to_ascii_lowercase().as_str(), "y" | "yes") {
            println!("{}", "Aborted.".yellow());
            return Ok(());
        }
    }

    let (mut deleted, mut errors) = (0, 0);
    for node in &candidates {
        match storage.delete_node(&node.id) {
            Ok(true) => deleted += 1,
            Ok(false) => errors += 1,
            Err(e) => {
                eprintln!(
                    "  {} Failed to delete {}: {e}",
                    "ERR".red(),
                    node.id.get(..8).unwrap_or(&node.id)
                );
                errors += 1;
            }
        }
    }
    println!(
        "\n{}",
        format!(
            "Garbage collection complete: {deleted}/{} memories deleted{}",
            candidates.len(),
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

fn hook_repo(repo: Option<PathBuf>) -> anyhow::Result<PathBuf> {
    let dir = match repo {
        Some(p) => p,
        None => env::current_dir()?,
    };
    let out = Command::new("git")
        .arg("-C")
        .arg(&dir)
        .args(["rev-parse", "--show-toplevel"])
        .output()?;
    anyhow::ensure!(
        out.status.success(),
        "{} is not inside a git repository",
        dir.display()
    );
    Ok(PathBuf::from(String::from_utf8_lossy(&out.stdout).trim()))
}

fn receipt_store() -> anyhow::Result<vestige_mcp::commit_receipt::ReceiptStore> {
    let dir = cli_data_dir()?;
    if vestige_mcp::attach::probe_owner_blocking(&dir).is_some() {
        return Ok(vestige_mcp::commit_receipt::ReceiptStore::Owner(dir));
    }
    Ok(vestige_mcp::commit_receipt::ReceiptStore::Local(
        open_storage()?,
    ))
}

#[allow(
    clippy::unnecessary_wraps,
    reason = "matches Result<()> CLI subcommand dispatch contract"
)]
fn run_hook_post_commit(repo: Option<PathBuf>, gate_output: Option<PathBuf>) -> anyhow::Result<()> {
    let result = (|| -> anyhow::Result<(String, String)> {
        let repo = hook_repo(repo)?;
        let gate = gate_output
            .or_else(|| env::var_os("VESTIGE_GATE_OUTPUT_FILE").map(PathBuf::from))
            .and_then(|p| fs::read_to_string(p).ok());
        let (facts, id) =
            vestige_mcp::commit_receipt::post_commit(&receipt_store()?, &repo, gate.as_deref())
                .map_err(|e| anyhow::anyhow!(e))?;
        Ok((facts.sha, id))
    })();
    match result {
        Ok((sha, id)) => eprintln!("vestige: commit receipt {id} for commit:{sha}"),
        Err(err) => eprintln!("vestige post-commit: no receipt written: {err}"),
    }
    Ok(())
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
fn run_hook_pre_commit(repo: Option<PathBuf>, stop_window: String) -> anyhow::Result<()> {
    let repo = hook_repo(repo)?;
    let problems = vestige_mcp::commit_receipt::pre_commit(
        receipt_store().ok().as_ref(),
        &cli_data_dir()?,
        &repo,
        &stop_window,
    );
    if problems.is_empty() {
        return Ok(());
    }
    eprintln!("vestige pre-commit: commit refused");
    for p in &problems {
        eprintln!("  - {p}");
    }
    std::process::exit(1);
}

fn run_hook_commit_msg(file: &Path) {
    let problems = vestige_mcp::commit_receipt::commit_msg_problems(file);
    if !problems.is_empty() {
        eprintln!("vestige commit-msg: commit refused");
        for p in &problems {
            eprintln!("  - {p}");
        }
        std::process::exit(1);
    }
}

#[allow(
    clippy::too_many_arguments,
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives parsed clap options directly"
)]
fn run_init(
    git_hooks: bool,
    repo: Option<PathBuf>,
    force: bool,
    runtime: Option<String>,
    guard: bool,
    dry_run: bool,
    wrap_mcp: bool,
    uninstall: bool,
    home: Option<PathBuf>,
    json_out: bool,
) -> anyhow::Result<()> {
    if git_hooks {
        let repo = hook_repo(repo)?;
        if uninstall {
            let report = vestige_mcp::tools::distribution::run_clean_uninstall(
                &cli_data_dir()?,
                Some(&repo),
                dry_run,
            )
            .map_err(|e| anyhow::anyhow!(e))?;
            for item in &report.removed_items {
                println!("removed: {item}");
            }
        } else {
            let install_dd = cli_data_dir()?;
            for line in vestige_mcp::commit_receipt::install_git_hooks_for_data_dir(
                &repo,
                &env::current_exe()?,
                Some(&install_dd),
                force,
            )
            .map_err(|e| anyhow::anyhow!(e))?
            {
                println!("{line}");
            }
            if let Ok(proto) = vestige_mcp::tools::distribution::install_git_protocol_wiring(&repo)
            {
                println!(
                    "git protocol wired: notes_fetch={} vblame={} bisect_prove={} merge_driver={} monorepo_scopes={}",
                    proto.notes_fetch_configured,
                    proto.vblame_alias_configured,
                    proto.bisect_prove_alias_configured,
                    proto.merge_driver_configured,
                    proto.monorepo_scopes.len()
                );
            }
        }
        if runtime.is_none() && !guard && !wrap_mcp {
            return Ok(());
        }
    }

    let explicit_home = home.is_some();
    let home_dir = home
        .or_else(|| directories::BaseDirs::new().map(|b| b.home_dir().to_path_buf()))
        .ok_or_else(|| {
            anyhow::anyhow!("could not determine user home directory; pass --home <DIR>")
        })?;
    let report = vestige_mcp::native_init_proxy::run_native_runtime_init(
        &vestige_mcp::native_init_proxy::NativeInitOptions {
            home_dir: home_dir.clone(),
            explicit_home,
            data_dir: cli_data_dir()?,
            requested_runtimes: parse_csv_tags(runtime.as_deref()),
            guard,
            dry_run,
            wrap_mcp,
            uninstall,
        },
    )
    .map_err(|e| anyhow::anyhow!(e))?;

    if json_out {
        return print_json(&report);
    }
    println!(
        "{}",
        format!(
            "=== Vestige {} Native Runtime Setup ===",
            env!("CARGO_PKG_VERSION")
        )
        .cyan()
        .bold()
    );
    kv("Store", &report.data_dir);
    if CLI_DATA_DIR.get().is_none()
        && env::var_os("VESTIGE_DATA_DIR").is_none_or(|v| v.is_empty())
    {
        let legacy_store = home_dir.join(".vestige").join("store");
        if legacy_store.exists() && legacy_store != Path::new(&report.data_dir) {
            println!(
                "  {} Default store `{}` differs from existing `{}`. Pass `--data-dir {}` to wire the existing store.",
                "WARNING".yellow().bold(),
                report.data_dir,
                legacy_store.display(),
                legacy_store.display()
            );
        }
    }
    kv("MCP Server", &report.mcp_binary);
    kv("Hook Engine", &report.hook_binary);
    if report.detected_runtimes.is_empty() {
        println!(
            "{}",
            "No target AI coding runtimes detected yet. Pass `--runtime claude-code,cursor,codex` to pre-create configs or `--git-hooks` inside a git repo.".yellow()
        );
    } else {
        kv("Runtimes", report.detected_runtimes.join(", ").green());
    }
    let prefix = if report.dry_run {
        "PREVIEW"
    } else if uninstall {
        "REMOVED"
    } else {
        "WIRED  "
    }
    .green()
    .bold();
    for change in &report.changes {
        println!(
            "  {prefix} [{}] {} ({})",
            change.runtime_id, change.file, change.action
        );
    }
    for skipped in &report.skipped_commented {
        println!(
            "  {} {skipped} (contains JSONC comments; left untouched per #515)",
            "SKIP   ".yellow().bold()
        );
    }
    if report.changes.is_empty() && !report.detected_runtimes.is_empty() {
        println!("  {}", "All detected runtimes are already wired.".green());
    }
    Ok(())
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
fn run_ingest(
    content: String,
    tags: Option<String>,
    node_type: String,
    source: Option<String>,
    ago_days: Option<i64>,
    created_at: Option<String>,
    allow_secrets: bool,
) -> anyhow::Result<()> {
    anyhow::ensure!(!content.trim().is_empty(), "Content cannot be empty");
    let created_at_ts = created_at
        .map(|ts| {
            chrono::DateTime::parse_from_rfc3339(&ts)
                .map(|t| t.with_timezone(&Utc))
                .map_err(|e| anyhow::anyhow!("--created-at wants RFC 3339: {e}"))
        })
        .transpose()?;
    anyhow::ensure!(
        !(ago_days.is_some() && created_at_ts.is_some()),
        "--ago-days and --created-at are mutually exclusive"
    );

    let dir = cli_data_dir()?;
    vestige_mcp::v3_launch::upgrade_or_refuse(&dir.join("vestige.db"))?;
    let mut args = json!({
        "content": content,
        "node_type": node_type,
        "tags": parse_csv_tags(tags.as_deref()),
        "outputProfile": "standard",
    });
    if let Some(obj) = args.as_object_mut() {
        if let Some(source) = source {
            obj.insert("source".to_string(), json!(source));
        }
        if allow_secrets {
            obj.insert("allowSecrets".to_string(), json!(true));
        }
    }

    let value = if let Some(lock) = take_cli_lock_arc(&dir)? {
        let storage = vestige_mcp::strata_memory::open_with_serve_lock(&dir, lock)?;
        if is_strata(&storage) && (ago_days.is_some() || created_at_ts.is_some()) {
            anyhow::bail!(
                "unavailable_in_4_0: ingest --ago-days/--created-at is not available on Strata in Vestige 4.0: the Strata store does not expose a creation-time rewrite yet, so the memory would keep the time it was written. Nothing was written; drop the flag to ingest with the current time."
            );
        }
        let cognitive = Arc::new(tokio::sync::Mutex::new(
            vestige_mcp::cognitive::CognitiveEngine::new(),
        ));
        let v = tokio::runtime::Runtime::new()?
            .block_on(
                vestige_mcp::tools::remember_unified::execute_with_authority(
                    &storage,
                    &cognitive,
                    Some(args),
                    true,
                ),
            )
            .map_err(|err| anyhow::anyhow!(err))?;

        if !is_strata(&storage)
            && let Some(id) = v.get("nodeId").and_then(Value::as_str)
        {
            if let Some(days) = ago_days {
                let when = chrono::Duration::try_days(days)
                    .and_then(|delta| Utc::now().checked_sub_signed(delta))
                    .ok_or_else(|| {
                        anyhow::anyhow!("--ago-days value {days} is out of the supported range")
                    })?;
                storage.set_created_at(id, when)?;
            }
            if let Some(when) = created_at_ts {
                storage.set_created_at(id, when)?;
            }
        }
        v
    } else if vestige_mcp::attach::probe_owner_blocking(&dir).is_some() {
        if ago_days.is_some() || created_at_ts.is_some() {
            anyhow::bail!(
                "unavailable_in_4_0: ingest --ago-days/--created-at is not available on Strata in Vestige 4.0: the Strata store does not expose a creation-time rewrite yet, so the memory would keep the time it was written. Nothing was written; drop the flag to ingest with the current time."
            );
        }
        vestige_mcp::attach::call_owner_ingest_blocking(&dir, args).map_err(|err| {
            anyhow::anyhow!(
                "live server owner-ingest failed for {}: {err}",
                dir.display()
            )
        })?
    } else {
        return Err(served_elsewhere(&dir));
    };

    let decision = jstr(&value, "decision", "create");
    let node_id = value
        .get("nodeId")
        .or_else(|| value.get("echoNodeId"))
        .and_then(Value::as_str)
        .unwrap_or("");
    println!("{}\n", "=== Vestige Ingest ===".cyan().bold());
    kv("Decision", decision);
    kv("Node ID", node_id);
    println!();
    let confirmation = if decision == "reinforce" {
        format!(
            "Duplicate of {}; the original was left untouched ({node_id})",
            jstr(&value, "duplicateOf", "")
        )
    } else if allow_secrets {
        "Memory created with explicit credential override (content redacted)".to_string()
    } else {
        format!("Memory created ({})", truncate(&content, 60))
    };
    println!("{}", confirmation.green().bold());
    if let Some(enf) = value.get("enforcement").and_then(Value::as_str) {
        if let Some(lbl) = value.get("enforcement_label").and_then(Value::as_str) {
            kv("Enforcement", format!("{enf} {lbl}"));
        } else {
            kv("Enforcement", enf);
        }
    }
    if let Some(rules) = value.get("enforced_rules").and_then(Value::as_array) {
        for r in rules {
            let rid = r.get("rule_id").and_then(Value::as_str).unwrap_or("");
            let sum = r.get("summary").and_then(Value::as_str).unwrap_or("");
            let wh = r.get("where").and_then(Value::as_str).unwrap_or("");
            kv("Enforced Rule", format!("{rid} [{wh}]: {sum}"));
        }
    }
    if let Some(ctx_only) = value.get("context_only").and_then(Value::as_array) {
        for c in ctx_only {
            if let Some(line) = c.as_str() {
                kv(
                    "Context Only",
                    format!("Stored for recall only (not enforced): {line}"),
                );
            }
        }
    }
    print_auto_connect(&value);
    Ok(())
}

fn print_auto_connect(value: &Value) {
    if let Some(err) = value.get("autoConnectError").and_then(Value::as_str) {
        eprintln!("{} auto-connect skipped: {err}", "WARN".yellow());
    }
    let Some(report) = value.get("autoConnect") else {
        return;
    };
    let edges = report.get("edges").and_then(Value::as_u64).unwrap_or(0);
    if edges > 0 {
        let join_strs = |v: &Value, key: &str| -> String {
            jarr(v, key)
                .iter()
                .filter_map(Value::as_str)
                .collect::<Vec<_>>()
                .join(", ")
        };
        println!(
            "{}",
            format!(
                "Auto-connected: {edges} edge(s) created on exact identities: {}",
                join_strs(report, "sharedIdentities")
            )
            .green()
            .bold()
        );
        if let Some(pairs) = report.get("pairs").and_then(Value::as_array) {
            for pair in pairs {
                println!(
                    "  {} -[touched]-> {}  joined on: {}",
                    jstr(pair, "source", ""),
                    jstr(pair, "target", ""),
                    join_strs(pair, "joinedOn")
                );
            }
            let total = report
                .get("pairsTotal")
                .and_then(Value::as_u64)
                .unwrap_or(pairs.len() as u64);
            if total > pairs.len() as u64 {
                println!(
                    "  ... and {} more pair(s); the receipt lists every edge",
                    total - pairs.len() as u64
                );
            }
        }
        if let Some(receipt_id) = report.get("receiptId").and_then(Value::as_str) {
            println!("Auto-connect receipt: {receipt_id} (one write for the {edges} edge(s))");
        }
    }
    for skip in jarr(report, "skipped") {
        println!(
            "Auto-connect skipped tag {}: carried by {} of {} ({})",
            jstr(skip, "tag", ""),
            skip.get("carriers").and_then(Value::as_u64).unwrap_or(0),
            skip.get("scopeSize").and_then(Value::as_u64).unwrap_or(0),
            jstr(skip, "reason", "")
        );
    }
    let not_linked = report.get("notLinked").and_then(Value::as_u64).unwrap_or(0);
    if not_linked > 0 {
        println!(
            "Auto-connect linked the {edges} strongest of {} candidate(s); {not_linked} not linked (the {}-edge budget of one write). `vestige connect` writes the rest.",
            edges + not_linked,
            vestige_mcp::auto_connect::MAX_AUTO_EDGES
        );
    }
}

fn credential_findings<'a>(
    texts: impl IntoIterator<Item = &'a str>,
    include_suspected: bool,
) -> Vec<vestige_core::SecretFinding> {
    let mut findings = Vec::new();
    for text in texts {
        for finding in scan_secrets(text) {
            if (include_suspected || finding.confidence == SecretConfidence::Blocking)
                && !findings.contains(&finding)
            {
                findings.push(finding);
            }
        }
    }
    findings
}

fn run_scan_secrets(
    include_suspected: bool,
    json_output: bool,
    limit: Option<usize>,
) -> anyhow::Result<()> {
    let storage = open_storage_readonly()?;
    let mut scanned = 0_usize;
    let mut hits = Vec::new();

    let hit_json = |id: &str,
                    kind: &str,
                    retired: bool,
                    created_at: chrono::DateTime<Utc>,
                    findings: Vec<vestige_core::SecretFinding>| {
        json!({
            "nodeId": id,
            "recordKind": kind,
            "retired": retired,
            "createdAt": created_at.to_rfc3339(),
            "findings": findings.into_iter().map(|f| json!({
                "kind": f.kind.as_str(),
                "confidence": f.confidence.to_string(),
                "fingerprint": f.fingerprint,
            })).collect::<Vec<_>>(),
        })
    };

    if let Some(records) = vestige_mcp::strata_memory::secret_audit_records(storage.as_ref()) {
        for record in records {
            scanned += 1;
            let findings =
                credential_findings(record.texts.iter().map(String::as_str), include_suspected);
            if findings.is_empty() {
                continue;
            }
            let kind = match record.kind {
                vestige_mcp::strata_memory::AuditKind::Memory => "memory",
                vestige_mcp::strata_memory::AuditKind::Intention => "intention",
            };
            hits.push(hit_json(
                &record.id,
                kind,
                record.retired,
                record.created_at,
                findings,
            ));
            if limit.is_some_and(|max| hits.len() >= max) {
                break;
            }
        }
    } else {
        let mut offset = 0_i32;
        'pages: loop {
            let nodes = storage.get_all_nodes(100, offset)?;
            if nodes.is_empty() {
                break;
            }
            offset += i32::try_from(nodes.len()).unwrap_or(i32::MAX);
            for node in nodes {
                scanned += 1;
                let mut texts: Vec<&str> = vec![node.content.as_str()];
                texts.extend(node.source.as_deref());
                texts.extend(node.tags.iter().map(String::as_str));
                if let Some(env) = node.source_envelope.as_ref() {
                    texts.extend(
                        [
                            env.source_url.as_deref(),
                            env.source_project.as_deref(),
                            env.source_type.as_deref(),
                            env.source_author.as_deref(),
                        ]
                        .into_iter()
                        .flatten(),
                    );
                }
                let findings = credential_findings(texts, include_suspected);
                if !findings.is_empty() {
                    hits.push(hit_json(
                        &node.id,
                        "memory",
                        false,
                        node.created_at,
                        findings,
                    ));
                    if limit.is_some_and(|max| hits.len() >= max) {
                        break 'pages;
                    }
                }
            }
        }
    }

    if json_output {
        return print_json(&json!({
            "scanned": scanned,
            "hits": hits,
            "truncated": limit.is_some_and(|max| hits.len() >= max),
        }));
    }
    if hits.is_empty() {
        println!("No potential credentials found across {scanned} records.");
    } else {
        println!(
            "Potential credentials found in {} of {scanned} scanned records:",
            hits.len()
        );
        for hit in &hits {
            let node_id = jstr(hit, "nodeId", "unknown");
            let note = match (
                hit.get("recordKind").and_then(Value::as_str),
                hit.get("retired").and_then(Value::as_bool),
            ) {
                (Some("intention"), _) => " | intention",
                (_, Some(true)) => " | suppressed or retired",
                _ => "",
            };
            for finding in jarr(hit, "findings") {
                println!(
                    "{node_id} | {} | {} | {}{note}",
                    jstr(finding, "kind", "unknown"),
                    jstr(finding, "confidence", "unknown"),
                    jstr(finding, "fingerprint", "unknown"),
                );
            }
        }
        println!(
            "{}",
            if is_strata(&storage) {
                "Rotate live credentials. On a Strata log the memory's bytes stay in the append-only log (and in every backup of it): suppress hides it from reads, and erasure is withheld in 4.0, so treat these credentials as exposed."
            } else {
                "Rotate live credentials, then remove or replace affected memories manually."
            }
        );
    }
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    clippy::needless_pass_by_value,
    reason = "CLI backfill handler maps flat clap subcommand flags cleanly"
)]
fn run_backfill(
    trigger: Option<String>,
    receipt: Option<String>,
    failure_id: Option<String>,
    manual: bool,
    lookback_days: i64,
    dry_run: bool,
    scope: String,
    json_out: bool,
) -> anyhow::Result<()> {
    let mut args = json!({"scope": scope, "manual": manual, "lookback_days": lookback_days, "dry_run": dry_run});
    match trigger.as_deref() {
        Some("undo") => {
            anyhow::ensure!(failure_id.is_none(), "undo cannot take --failure-id");
            let receipt_id = receipt.context("backfill undo requires a receipt id")?;
            if let Some(obj) = args.as_object_mut() {
                obj.insert("action".to_string(), "undo".into());
                obj.insert("receipt_id".to_string(), receipt_id.into());
            }
        }
        Some("receipts") => {
            anyhow::ensure!(
                receipt.is_none() && failure_id.is_none(),
                "receipts takes no memory or receipt id"
            );
            if let Some(obj) = args.as_object_mut() {
                obj.insert("action".to_string(), "receipts".into());
            }
        }
        _ => {
            anyhow::ensure!(
                receipt.is_none(),
                "unexpected second argument; use backfill undo <receipt_id>"
            );
            if let (Some(a), Some(b)) = (&trigger, &failure_id) {
                anyhow::ensure!(a == b, "trigger and --failure-id disagree");
            }
            let trig = trigger
                .or(failure_id)
                .context("backfill requires an explicit trigger memory id")?;
            if let Some(obj) = args.as_object_mut() {
                obj.insert("trigger_id".to_string(), trig.into());
            }
        }
    }
    let dir = cli_data_dir()?;
    let rt = current_thread_rt()?;
    let result = if take_cli_lock(&dir)? {
        rt.block_on(vestige_mcp::tools::backfill::execute(
            &open_storage()?,
            Some(args),
        ))
        .map_err(anyhow::Error::msg)?
    } else {
        rt.block_on(vestige_mcp::attach::call_tool(&dir, "backfill", args))?
    };
    if !json_out {
        println!(
            "Retroactive Salience Backfill — exact shared entities; salience, not causal proof"
        );
    }
    print_json(&result)
}

#[allow(
    clippy::too_many_arguments,
    reason = "CLI causal_walk handler maps flat clap subcommand flags cleanly"
)]
fn run_causal_walk(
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
fn run_causal_walk_strata(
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

fn git_repo_identity(path: &Path) -> Option<String> {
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

#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
fn run_ingest_git(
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

struct ConnectPair {
    source: usize,
    target: usize,
    shared: Vec<String>,
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
fn run_connect(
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

fn run_hook_session_start(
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

fn session_start_output(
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

fn resolve_rule_tags(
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

fn run_recall(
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

const HANDLE_PRINT_LIMIT: usize = 20;

fn print_handle_recall(handle: &str, value: &Value, json_out: bool) -> anyhow::Result<()> {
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
fn run_project(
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
fn run_ghostlink_propose(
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

fn run_compose(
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

fn run_dashboard(port: u16, mut open_browser: bool) -> anyhow::Result<()> {
    use vestige_mcp::cognitive::CognitiveEngine;

    println!("{}\n", "=== Vestige Dashboard ===".cyan().bold());
    let dir = cli_data_dir()?;
    vestige_mcp::v3_launch::upgrade_or_refuse(&dir.join("vestige.db"))?;
    let rt = tokio::runtime::Runtime::new()?;
    let wait = vestige_mcp::attach::election_wait();
    let mut deadline = std::time::Instant::now() + wait;
    while !take_cli_lock(&dir)? {
        match rt.block_on(vestige_mcp::attach::request_dashboard(&dir, port)) {
            Ok(lease) => {
                println!("Dashboard: {}", lease.url.cyan());
                println!(
                    "  {} served by vestige-mcp (pid {}), the Vestige server your agents use",
                    ">".cyan(),
                    lease.owner_pid
                );
                if let Some(serving) = lease
                    .url
                    .rsplit_once(':')
                    .and_then(|(_, p)| p.trim_end_matches('/').parse::<u16>().ok())
                    && serving != port
                {
                    println!(
                        "  {} --port {port} was not used: that server already serves the dashboard on port {serving}",
                        "!".yellow()
                    );
                }
                if open_browser {
                    let _ = open::that(&lease.url);
                    open_browser = false;
                }
                println!("{}", "Press Ctrl+C to stop.".dimmed());
                rt.block_on(lease.closed());
                println!("That Vestige server exited; moving the dashboard here...");
                deadline = std::time::Instant::now() + wait;
            }
            Err(err) => {
                if err.kind() == std::io::ErrorKind::ConnectionRefused {
                    anyhow::bail!(
                        "the Vestige server holding {} could not start the dashboard: {err}",
                        dir.display()
                    );
                }
                if std::time::Instant::now() >= deadline {
                    anyhow::bail!(
                        "{} holds {} and did not start the dashboard: {err}",
                        store_holder(&dir),
                        dir.display()
                    );
                }
                std::thread::sleep(std::time::Duration::from_millis(200));
            }
        }
    }

    println!(
        "Starting dashboard at {}...",
        format!("http://127.0.0.1:{port}").cyan()
    );
    let storage = open_storage()?;
    rt.block_on(async move {
        let cognitive = Arc::new(tokio::sync::Mutex::new(CognitiveEngine::new()));
        cognitive.lock().await.hydrate(&storage);
        let (event_tx, _) = tokio::sync::broadcast::channel::<
            vestige_mcp::dashboard::events::VestigeEvent,
        >(vestige_mcp::dashboard::state::EVENT_CHANNEL_CAPACITY);
        let dashboard = vestige_mcp::dashboard::DashboardOnDemand::new(
            Arc::clone(&storage),
            Arc::clone(&cognitive),
            event_tx.clone(),
        );
        let running = dashboard
            .ensure(port)
            .await
            .map_err(|e| anyhow::anyhow!("Dashboard error: {e}"))?;
        let _attach_point =
            open_cli_attach_point(&storage, &cognitive, &event_tx, Some(dashboard.starter())).await;
        let url = format!("http://127.0.0.1:{running}");
        println!("Dashboard: {}", url.cyan());
        if open_browser {
            let _ = open::that(&url);
        }
        println!("{}", "Press Ctrl+C to stop.".dimmed());
        tokio::signal::ctrl_c().await.ok();
        Ok(())
    })
}

fn run_serve(port: u16, with_dashboard: bool, dashboard_port: u16) -> anyhow::Result<()> {
    use vestige_mcp::cognitive::CognitiveEngine;

    println!("{}\n", "=== Vestige HTTP Server ===".cyan().bold());
    let storage = open_storage()?;
    tokio::runtime::Runtime::new()?.block_on(async move {
        let cognitive = Arc::new(tokio::sync::Mutex::new(CognitiveEngine::new()));
        cognitive.lock().await.hydrate(&storage);
        let (event_tx, _) = tokio::sync::broadcast::channel::<
            vestige_mcp::dashboard::events::VestigeEvent,
        >(vestige_mcp::dashboard::state::EVENT_CHANNEL_CAPACITY);
        let dashboard = vestige_mcp::dashboard::DashboardOnDemand::new(
            Arc::clone(&storage),
            Arc::clone(&cognitive),
            event_tx.clone(),
        );
        if with_dashboard {
            let dashboard = dashboard.clone();
            tokio::spawn(async move {
                match dashboard.ensure(dashboard_port).await {
                    Ok(p) => println!("  {} Dashboard: http://127.0.0.1:{p}", ">".cyan()),
                    Err(e) => eprintln!("  {} Dashboard failed: {e}", "!".yellow()),
                }
            });
        }
        let _attach_point =
            open_cli_attach_point(&storage, &cognitive, &event_tx, Some(dashboard.starter())).await;
        let token = vestige_mcp::protocol::auth::get_or_create_auth_token()
            .map_err(|e| anyhow::anyhow!("Failed to create auth token: {e}"))?;
        let bind = env::var("VESTIGE_HTTP_BIND").unwrap_or_else(|_| "127.0.0.1".to_string());
        println!("  {} HTTP transport: http://{bind}:{port}/mcp", ">".cyan());
        if let Ok(path) = vestige_mcp::protocol::auth::token_path() {
            println!("  {} Auth token file: {}", ">".cyan(), path.display());
        }
        println!("\n{}", "Press Ctrl+C to stop.".dimmed());

        vestige_mcp::protocol::http::start_http_transport(
            Arc::clone(&storage),
            Arc::clone(&cognitive),
            event_tx,
            token,
            port,
        )
        .await
        .map_err(|e| anyhow::anyhow!("HTTP transport failed: {e}"))?;

        tokio::signal::ctrl_c().await.ok();
        println!("\n{}", "Shutting down...".dimmed());
        Ok(())
    })
}

async fn open_cli_attach_point(
    storage: &Arc<Storage>,
    cognitive: &Arc<tokio::sync::Mutex<vestige_mcp::cognitive::CognitiveEngine>>,
    event_tx: &tokio::sync::broadcast::Sender<vestige_mcp::dashboard::events::VestigeEvent>,
    dashboard: Option<vestige_mcp::attach::DashboardStarter>,
) -> Option<vestige_mcp::attach::AttachPoint> {
    let dir = cli_data_dir().ok()?;
    let (storage, cognitive, event_tx) =
        (Arc::clone(storage), Arc::clone(cognitive), event_tx.clone());
    match vestige_mcp::attach::AttachPoint::open(
        &dir,
        move || {
            vestige_mcp::server::McpServer::new_with_events(
                Arc::clone(&storage),
                Arc::clone(&cognitive),
                event_tx.clone(),
            )
        },
        dashboard,
    )
    .await
    {
        Ok(point) => Some(point),
        Err(err) => {
            eprintln!(
                "  {} MCP clients cannot attach while this runs: {err}",
                "!".yellow()
            );
            None
        }
    }
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments and matches Result<()> dispatch"
)]
fn run_gate_hook(source: String, write_receipt: bool) -> anyhow::Result<()> {
    use std::io::Read;
    const MAX_STDIN_BYTES: u64 = 16 * 1024 * 1024;
    let mut raw = String::new();
    let n = std::io::stdin()
        .take(MAX_STDIN_BYTES + 1)
        .read_to_string(&mut raw)?;
    if n as u64 > MAX_STDIN_BYTES {
        anyhow::bail!("stdin payload exceeds {MAX_STDIN_BYTES} byte cap");
    }
    let mut req = vestige_mcp::native_gate::request_from_hook_stdin(&source, &raw);
    if req.runtime == "self-test" {
        req.runtime = "external".to_string();
    }
    let mut verdict = vestige_mcp::native_gate::evaluate_gate_request(req.clone());
    let mut decision_override = None;
    if verdict.decision == vestige_core::GuardDecision::Deny {
        let op_home = vestige_mcp::native_gate::operator_home_dir();
        let ad = vestige_mcp::native_gate::compute_action_digest(&req);
        if vestige_mcp::native_gate::try_consume_single_use_permit(&op_home, &ad) {
            verdict.decision = vestige_core::GuardDecision::Allow;
            verdict.reason = "Authorized by single-use owner permit.".into();
            decision_override = Some("ALLOW");
        }
    }
    let receipt = if write_receipt {
        match vestige_mcp::native_gate::append_receipt_with_decision(
            &vestige_mcp::native_gate::default_receipts_path(),
            &req,
            &verdict,
            decision_override,
        ) {
            Ok(r) => Some(r),
            Err(err) => {
                eprintln!(
                    "OPERATOR: STOPPED (OP-RECEIPT-WRITE-FAILED): failed to persist audit receipt: {err}"
                );
                std::process::exit(2);
            }
        }
    } else {
        None
    };
    if verdict.decision == vestige_core::GuardDecision::Deny {
        eprintln!(
            "{}",
            vestige_mcp::native_gate::format_stop_stderr(&verdict, receipt.as_ref(), &req)
        );
        std::process::exit(2);
    }
    Ok(())
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
fn run_gate_check(
    tool: String,
    command: Option<String>,
    file: Option<String>,
    cwd: Option<String>,
    runtime: String,
    authority: String,
) -> anyhow::Result<()> {
    let req = vestige_core::GuardEvalRequest {
        event: "PreToolUse".into(),
        runtime: if runtime == "self-test" {
            "external".into()
        } else {
            runtime
        },
        tool_name: tool,
        command,
        file_path: file,
        cwd,
        authority: vestige_mcp::native_gate::parse_authority(&authority),
        ..Default::default()
    };
    let verdict = vestige_mcp::native_gate::evaluate_gate_request(req);
    print_json(&verdict)?;
    if verdict.decision == vestige_core::GuardDecision::Deny {
        std::process::exit(2);
    }
    Ok(())
}

#[allow(
    clippy::unnecessary_wraps,
    reason = "matches Result<()> CLI subcommand dispatch contract"
)]
fn run_gate_verify(data_dir: Option<PathBuf>) -> anyhow::Result<()> {
    let verify_root = data_dir
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(vestige_mcp::native_gate::operator_home_dir);
    let (count, breaks) = vestige_mcp::native_gate::verify_receipts_chain(&verify_root);
    if breaks.is_empty() {
        println!("root={} receipts={count} chain=OK", verify_root.display());
        Ok(())
    } else {
        eprintln!(
            "root={} receipts={count} chain=BROKEN breaks={}",
            verify_root.display(),
            breaks.len()
        );
        for b in breaks.iter().take(10) {
            eprintln!("  {b}");
        }
        std::process::exit(1);
    }
}

#[allow(
    clippy::unnecessary_wraps,
    reason = "matches Result<()> CLI subcommand dispatch contract"
)]
fn run_gate_test() -> anyhow::Result<()> {
    let (cases, passed) = vestige_mcp::native_gate::run_self_test();
    let failed = cases.saturating_sub(passed);
    println!("corpus=native-rust cases={cases} passed={passed} failed={failed}");
    if failed > 0 {
        std::process::exit(1);
    }
    Ok(())
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
fn run_gate_approve(action_digest: String) -> anyhow::Result<()> {
    use std::io::{BufRead, IsTerminal};
    if !std::io::stdin().is_terminal() {
        eprintln!("Owner terminal required to grant ALLOW ONCE permit.");
        std::process::exit(3);
    }
    print!("Type ALLOW ONCE to grant a single-use permit for {action_digest}: ");
    let _ = std::io::stdout().flush();
    let mut line = String::new();
    let _ = std::io::stdin().lock().read_line(&mut line);
    if line.trim() != "ALLOW ONCE" {
        eprintln!("Permit not granted (expected exact 'ALLOW ONCE' confirmation).");
        std::process::exit(3);
    }
    vestige_mcp::native_gate::grant_single_use_permit(
        &vestige_mcp::native_gate::operator_home_dir(),
        action_digest.trim(),
        "owner-tty",
    )?;
    println!("Permit granted for one use.");
    Ok(())
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
fn run_gate_verify_gpu(script: PathBuf, summary: Option<String>) -> anyhow::Result<()> {
    let summary_text = summary.unwrap_or_else(|| "verified local dry-run".to_string());
    let (sha, out_path) =
        vestige_mcp::native_gate::record_gpu_dryrun_receipt(&script, &summary_text)?;
    print_json(&json!({
        "status": "FULL-DRY-RUN PASS",
        "script": script.display().to_string(),
        "sha256": sha,
        "receipt": out_path.display().to_string(),
        "summary": summary_text,
    }))
}

fn resolve_vestige_hook_binary() -> PathBuf {
    let bin_name = if cfg!(windows) {
        "vestige-hook.exe"
    } else {
        "vestige-hook"
    };
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let sibling = dir.join(bin_name);
        if sibling.is_file() {
            return sibling;
        }
    }
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            if dir.as_os_str().is_empty() || dir == Path::new(".") {
                continue;
            }
            let cand = dir.join(bin_name);
            if cand.is_file() {
                return cand;
            }
        }
    }
    PathBuf::from(bin_name)
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
fn run_hook_dispatch(
    runtime: String,
    event: String,
    data_dir: Option<PathBuf>,
    mode: Option<String>,
    no_enforce: bool,
    write_receipt: bool,
) -> anyhow::Result<()> {
    use std::io::{Read, Write};
    use std::process::Stdio;
    const MAX_STDIN_BYTES: u64 = 16 * 1024 * 1024;
    let mut raw = Vec::new();
    let n = std::io::stdin()
        .take(MAX_STDIN_BYTES + 1)
        .read_to_end(&mut raw)?;
    if n as u64 > MAX_STDIN_BYTES {
        anyhow::bail!("stdin payload exceeds {MAX_STDIN_BYTES} byte cap");
    }

    let hook_bin = resolve_vestige_hook_binary();
    let mut cmd = Command::new(&hook_bin);
    cmd.arg("dispatch")
        .arg(&runtime)
        .arg(&event)
        .arg("--with-reflex");
    if let Some(dir) = data_dir
        .filter(|p| !p.as_os_str().is_empty())
        .or_else(|| CLI_DATA_DIR.get().cloned())
    {
        cmd.arg("--data-dir").arg(dir);
    }
    if let Some(m) = mode.filter(|s| !s.trim().is_empty()) {
        cmd.arg("--mode").arg(m);
    }
    if no_enforce {
        cmd.arg("--no-enforce");
    }
    if !write_receipt {
        cmd.arg("--no-receipt");
    }
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(err) => {
            eprintln!(
                "OP-HOOK-BIN-MISSING: failed to spawn canonical `{}` ({err}); refusing split-brain fallback",
                hook_bin.display()
            );
            std::process::exit(2);
        }
    };
    let mut stdin_pipe = child
        .stdin
        .take()
        .ok_or_else(|| anyhow::anyhow!("failed to open stdin pipe to vestige-hook"))?;
    let write_res = std::thread::scope(|s| {
        let writer = s.spawn(move || stdin_pipe.write_all(&raw));
        let output = child.wait_with_output();
        let wrote = writer
            .join()
            .map_err(|_| anyhow::anyhow!("vestige-hook stdin writer thread panicked"))?;
        Ok::<_, anyhow::Error>((output, wrote))
    })?;
    let (output_res, wrote_res) = write_res;
    if let Err(err) = wrote_res
        && err.kind() != std::io::ErrorKind::BrokenPipe
    {
        return Err(err.into());
    }
    let output = output_res?;
    if !output.stderr.is_empty() {
        std::io::stderr().write_all(&output.stderr)?;
    }
    if !output.stdout.is_empty() {
        std::io::stdout().write_all(&output.stdout)?;
    }
    let code = output.status.code().unwrap_or(2);
    if code != 0 {
        std::process::exit(code);
    }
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
