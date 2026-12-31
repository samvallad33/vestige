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

#[path = "cli/args.rs"]
mod args;
#[path = "cli/git_connect.rs"]
mod git_connect;
#[path = "cli/hooks_ingest.rs"]
mod hooks_ingest;
#[path = "cli/maintenance.rs"]
mod maintenance;
#[path = "cli/recall_project.rs"]
mod recall_project;
#[path = "cli/reflex_watch.rs"]
mod reflex_watch;
#[path = "cli/scan_backfill.rs"]
mod scan_backfill;
#[path = "cli/selftest_export.rs"]
mod selftest_export;
#[path = "cli/serve_gate.rs"]
mod serve_gate;
#[path = "cli/stats_health.rs"]
mod stats_health;
#[path = "cli/storage.rs"]
mod storage;
#[path = "cli/sync_gc.rs"]
mod sync_gc;
#[path = "cli/update_fetch.rs"]
mod update_fetch;
#[path = "cli/update_install.rs"]
mod update_install;
#[path = "cli/walk.rs"]
mod walk;
use args::{
    CLI_DATA_DIR, CLI_SERVE_LOCK, Cli, GateCommands, HookCommands, LeaseCommands, MeshCommands,
    ProvenanceCommands, SandwichCommands, SandwichInstallOptions, route_cli_command,
    run_approve_rule, run_waive,
};
use git_connect::{run_connect, run_hook_session_start, run_ingest_git};
use hooks_ingest::{
    credential_findings, run_hook_commit_msg, run_hook_post_commit, run_hook_pre_commit,
    run_ingest, run_init,
};
use maintenance::{
    STRATA_EXACT_RESTORE_HINT, format_size, is_strata, path_size, resolve_existing_prefix,
    run_consolidate, run_migrate_to_strata, run_restore, run_strata_verify, run_upgrade,
};
use recall_project::{run_compose, run_project, run_recall};
use scan_backfill::{run_backfill, run_scan_secrets};
use selftest_export::{run_export, run_forgotten_lesson, run_selftest};
use serve_gate::{
    run_dashboard, run_gate_approve, run_gate_check, run_gate_hook, run_gate_test, run_gate_verify,
    run_gate_verify_gpu, run_hook_dispatch, run_serve, truncate,
};
use stats_health::{
    cli_data_dir, cli_db_path, expand_tilde, run_coach, run_health, run_reflex, run_stats,
    run_universal_import,
};
use storage::{
    fetch_all_nodes, fetch_nodes_in_scope, open_storage, open_storage_readonly, run_backup,
    run_provenance, served_elsewhere, store_holder, take_cli_lock, take_cli_lock_arc,
};
use sync_gc::{run_gc, run_mesh, run_portable_export, run_portable_import, run_sync};
use update_fetch::{
    UpdateTempDir, append_hook_fragment, backup_settings_before_rewrite, copy_companion_files,
    download_file, download_sandwich_source, find_sandwich_source_root, home_dir,
    install_launchd_job, read_settings_for_update, release_asset_for, release_download_url,
    remove_legacy_launchd_job, scrub_vestige_hooks, verify_release_checksum, write_sanhedrin_env,
};
use update_install::{
    archive_listing, create_private_file, normalize_archive_entry, run_command,
    run_sandwich_install, run_update,
};
use walk::{git_repo_identity, run_causal_walk};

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
    dunce::canonicalize(&path).unwrap_or(path)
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
        /// Stream proactive Reflex injections and reactive Operator stops live
        #[arg(long)]
        watch: bool,
        /// Number of recent events to display on startup with --watch
        #[arg(long, default_value_t = 10)]
        last: usize,
        /// Include Operator PASS events in --watch output
        #[arg(long)]
        all: bool,
        /// Emit raw JSON lines in --watch mode
        #[arg(long)]
        json: bool,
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
    /// Post-edit slop ablation (propose/apply/undo/stop-hook) or Halpern-Pearl commit ablation
    Ablate {
        #[arg(long, default_value = ".")]
        repo: PathBuf,
        #[arg(long, default_value = "HEAD")]
        commit: String,
        #[arg(long)]
        oracle: Option<String>,
        #[arg(long, default_value_t = 16)]
        max_hunks: usize,
        #[arg(long)]
        diff: Option<String>,
        #[arg(long)]
        apply: Option<String>,
        #[arg(long)]
        undo: Option<String>,
        #[arg(long)]
        force: bool,
        #[arg(long, default_value = "propose")]
        mode: String,
        #[arg(long)]
        stop_hook: bool,
        #[arg(long, default_value = "default")]
        session: String,
        #[arg(long, default_value = "claude")]
        harness: String,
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
        Commands::Reflex {
            since,
            replay,
            watch,
            last,
            all,
            json,
        } => {
            if watch {
                reflex_watch::run_reflex_watch(&cli_data_dir()?, last, all, json)
            } else {
                run_reflex(since, replay)
            }
        }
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
            } => {
                run_hook_dispatch(&runtime, &event, data_dir, mode, no_enforce, !no_receipt);
                Ok(())
            }
        },
        Commands::Gate { command } => match command {
            GateCommands::Hook { source, no_receipt } => {
                run_gate_hook(&source, !no_receipt);
                Ok(())
            }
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
            diff,
            apply,
            undo,
            force,
            mode,
            stop_hook,
            session,
            harness,
        } => {
            let repo_root = canon_or_keep(repo);
            if let Some(id) = undo {
                let verified = vestige_ablate::undo_receipt(&repo_root, &id, force)
                    .map_err(|e| anyhow::anyhow!(e))?;
                print_json(&json!({ "ok": true, "undo": id, "preAblationTreeDigest": verified }))?;
                return Ok(());
            }
            if let Some(id) = apply {
                let msg = vestige_ablate::apply_proposal(&repo_root, &id)
                    .map_err(|e| anyhow::anyhow!(e))?;
                print_json(&json!({ "ok": true, "applied": id, "message": msg }))?;
                return Ok(());
            }
            if let Some(id) = diff {
                vestige_ablate::ledger::validate_snapshot_id(&id)
                    .map_err(|e| anyhow::anyhow!(e))?;
                let patch_path = vestige_ablate::ledger::ablate_root(&repo_root)
                    .join("proposals")
                    .join(format!("{id}.patch"));
                let text = std::fs::read_to_string(&patch_path).map_err(|e| {
                    anyhow::anyhow!("proposal `{}` not found: {e}", patch_path.display())
                })?;
                print!("{text}");
                return Ok(());
            }
            if let Some(oracle_cmd) = oracle {
                let out = current_thread_rt()?
                    .block_on(vestige_mcp::tools::causal_frontier::execute_ablate(Some(
                        json!({
                            "repoPath": repo_root.display().to_string(),
                            "commit": commit,
                            "oracle_cmd": oracle_cmd,
                            "max_hunks": max_hunks,
                        }),
                    )))
                    .map_err(|e| anyhow::anyhow!(e))?;
                print_json(&out)?;
                if out.get("status") != Some(&json!("completed")) {
                    std::process::exit(2);
                }
                return Ok(());
            }
            let ablate_mode = if mode.eq_ignore_ascii_case("auto") {
                vestige_ablate::AblateMode::Auto
            } else {
                vestige_ablate::AblateMode::Propose
            };
            let is_lib_crate = repo_root.join("src/lib.rs").is_file()
                || fs::read_to_string(repo_root.join("Cargo.toml"))
                    .is_ok_and(|t| t.contains("[lib]"));
            let mut strata_guarded_paths = BTreeSet::new();
            if let Some(home) = vestige_mcp::store_registry::vestige_home_dir() {
                let lessons_path = home.join(".vestige/store/rules/offline_lessons.json");
                if let Ok(raw) = fs::read_to_string(&lessons_path)
                    && let Ok(val) = serde_json::from_str::<Value>(&raw)
                    && let Some(arr) = val.get("lessons").and_then(Value::as_array)
                {
                    for item in arr {
                        if let Some(fp) = item.get("file").and_then(Value::as_str) {
                            let norm = fp.trim().trim_start_matches("./").replace('\\', "/");
                            if !norm.is_empty() {
                                strata_guarded_paths.insert(norm);
                            }
                        }
                    }
                }
            }
            let cfg = vestige_ablate::AblateConfig {
                mode: ablate_mode,
                session_id: session,
                strata_guarded_paths,
                is_lib_crate,
            };
            let res =
                vestige_ablate::run_ablate(&repo_root, &cfg).map_err(|e| anyhow::anyhow!(e))?;
            if stop_hook {
                let h = vestige_ablate::Harness::from_runtime(&harness);
                if let Some(feedback) = vestige_ablate::format_stop_feedback(h, &res) {
                    print_json(&feedback)?;
                } else {
                    println!("{{}}");
                }
                return Ok(());
            }
            print_json(&serde_json::to_value(&res)?)?;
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
            let data_dir = cli_data_dir()?;
            if halt {
                let _ = vestige_mcp::tools::reflex::lease::set_emergency_halt(
                    &data_dir,
                    &message,
                    session.clone(),
                )
                .map_err(|e| anyhow::anyhow!(e))?;
            }
            let item = vestige_mcp::tools::reflex::lease::push_steer(
                &data_dir,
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
