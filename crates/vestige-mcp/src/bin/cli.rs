//! Vestige CLI
//!
//! Command-line interface for Vestige, the Causal Proof Engine.

#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "CLI binary entrypoint intentionally writes user-facing output to stdout/stderr"
)]

// Supplies the `__isoc23_*` and `__cxa_call_terminate` symbols that the
// statically linked ONNX Runtime archive imports from glibc >= 2.38 and
// libstdc++ >= GCC 13. Compiled into each binary root rather than into the
// library so the definitions are always part of the final link instead of
// being subject to archive member selection. See the module docs.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
#[path = "../glibc_compat.rs"]
mod glibc_compat;

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use std::collections::HashSet;
use std::env;
use std::fs;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::path::PathBuf;
use std::process::Command;
use std::sync::{Arc, OnceLock};

use anyhow::Context;
use chrono::{NaiveDate, Utc};
use clap::{Args, Parser, Subcommand};
fn stdout_supports_color() -> bool {
    use std::io::IsTerminal;
    std::env::var_os("NO_COLOR").is_none() && std::io::stdout().is_terminal()
}

/// TTY-aware drop-in wrapper over `owo_colors::OwoColorize` so piped/test stdout
/// never leaks raw ANSI escape codes (honoring `NO_COLOR` and `IsTerminal`).
trait TtyColorize: std::fmt::Display {
    fn red(&self) -> String {
        if stdout_supports_color() {
            owo_colors::OwoColorize::red(&self).to_string()
        } else {
            self.to_string()
        }
    }
    fn green(&self) -> String {
        if stdout_supports_color() {
            owo_colors::OwoColorize::green(&self).to_string()
        } else {
            self.to_string()
        }
    }
    fn yellow(&self) -> String {
        if stdout_supports_color() {
            owo_colors::OwoColorize::yellow(&self).to_string()
        } else {
            self.to_string()
        }
    }
    fn cyan(&self) -> String {
        if stdout_supports_color() {
            owo_colors::OwoColorize::cyan(&self).to_string()
        } else {
            self.to_string()
        }
    }
    fn magenta(&self) -> String {
        if stdout_supports_color() {
            owo_colors::OwoColorize::magenta(&self).to_string()
        } else {
            self.to_string()
        }
    }
    fn white(&self) -> String {
        if stdout_supports_color() {
            owo_colors::OwoColorize::white(&self).to_string()
        } else {
            self.to_string()
        }
    }
    fn bold(&self) -> String {
        if stdout_supports_color() {
            owo_colors::OwoColorize::bold(&self).to_string()
        } else {
            self.to_string()
        }
    }
    fn dimmed(&self) -> String {
        if stdout_supports_color() {
            owo_colors::OwoColorize::dimmed(&self).to_string()
        } else {
            self.to_string()
        }
    }
    fn default_color(&self) -> String {
        if stdout_supports_color() {
            owo_colors::OwoColorize::default_color(&self).to_string()
        } else {
            self.to_string()
        }
    }
}
impl<T: std::fmt::Display + ?Sized> TtyColorize for T {}
use vestige_core::{
    ConnectionRecord, IngestInput, PortableImportMode, SecretConfidence, SourceEnvelope,
    SourceUpsertOutcome, Storage, scan_secrets,
};

/// Vestige - Causal Proof Engine CLI
#[derive(Parser)]
#[command(name = "vestige")]
#[command(author = "samvallad33")]
#[command(version = env!("CARGO_PKG_VERSION"))]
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

/// `.serve.lock`, held from the first `open_storage` to exit. The Strata log
/// has one writer; a CLI command that opens it is that writer while it runs.
static CLI_SERVE_LOCK: OnceLock<fs::File> = OnceLock::new();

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

    /// Append the SessionStart capsule command hook. A reinstall without this
    /// flag removes only that command.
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
    ///
    /// Reads the hook payload (`session_id`, `cwd`, `source`) on stdin and
    /// prints `{"hookSpecificOutput": {"hookEventName": "SessionStart",
    /// "additionalContext": ...}}` listing the decision and correction
    /// memories under the exact tag `pinned` and each line of
    /// `<cwd>/.vestige-rules` (and, with `--repo-tag`, the git repository
    /// name of `cwd`). Each line carries its memory id. Register it for
    /// `startup|resume|clear|compact` so the rules come back after every
    /// compaction.
    ///
    /// It reads through the Vestige server that holds the store, or the log
    /// directly when none does, and writes nothing. It fails open: no store,
    /// no matching rule, an error or the time limit prints nothing and exits
    /// 0, so it never blocks a session.
    SessionStart {
        /// Most memories listed
        #[arg(long, default_value_t = vestige_mcp::rules_hook::DEFAULT_MAX_ITEMS)]
        max_items: usize,
        /// Most bytes of context (Claude Code caps a hook's context at 10,000 characters)
        #[arg(long, default_value_t = vestige_mcp::rules_hook::DEFAULT_MAX_BYTES)]
        max_bytes: usize,
        /// Give up after this many milliseconds: print nothing and exit 0
        #[arg(long, default_value_t = 5000)]
        timeout_ms: u64,
        /// Also read the git repository name of `cwd` (and its lowercase
        /// spelling) as an exact tag. Off by default: a store that tags every
        /// memory with its project holds far more than rules under that tag
        #[arg(long)]
        repo_tag: bool,
    },
    /// git post-commit hook: write the commit receipt (SHA, parents, branch,
    /// author, files with `git diff -U0` ranges) into Strata, tagged
    /// `commit:<sha>`. Never fails the commit.
    PostCommit {
        /// Repository (default: the current directory)
        #[arg(long)]
        repo: Option<PathBuf>,
        /// File whose text is recorded as the receipt's gate output
        /// (default: `$VESTIGE_GATE_OUTPUT_FILE`)
        #[arg(long)]
        gate_output: Option<PathBuf>,
    },
    /// git pre-commit hook: refuse the commit on a staged secret, an open
    /// Operator stop, or (when a witness allowlist is configured) no prove
    /// witness for the staged tree. Exit 1 refuses.
    PreCommit {
        /// Repository (default: the current directory)
        #[arg(long)]
        repo: Option<PathBuf>,
        /// How far back an unanswered Operator stop counts as open
        #[arg(long, default_value = "1h")]
        stop_window: String,
    },
    /// git commit-msg hook: refuse unexplained, empty, or trivial commit messages.
    CommitMsg {
        /// Path to the commit message file passed by git (`$1`)
        #[arg(long)]
        file: PathBuf,
        /// Repository (default: the current directory)
        #[arg(long)]
        repo: Option<PathBuf>,
    },
    /// Native Rust universal hook dispatcher for all 24 runtimes (zero Python)
    Dispatch {
        /// Runtime dialect (e.g., claude, antigravity, cursor, codex, copilot, windsurf, cline)
        runtime: String,
        /// Lifecycle event name (e.g., PreToolUse, UserPromptSubmit, SessionStart, Stop)
        event: String,
        /// Skip writing an O(1) gate receipt
        #[arg(long)]
        no_receipt: bool,
    },
}

#[derive(Subcommand)]
enum GateCommands {
    /// Pre-tool stdin hook compatible with the Operator protocol (ALLOW -> exit 0, STOP -> exit 2)
    Hook {
        /// Host runtime source identifier (e.g., claude, antigravity, cursor, codex)
        #[arg(long, default_value = "claude")]
        source: String,
        /// Skip appending an O(1) BLAKE3 receipt to ~/.operator/receipts.jsonl
        #[arg(long)]
        no_receipt: bool,
    },
    /// Evaluate one tool call directly and print the structured JSON verdict
    Check {
        /// Tool name (e.g., Bash, run_command, Write, Edit)
        #[arg(long)]
        tool: String,
        /// Shell command string, if applicable
        #[arg(long)]
        command: Option<String>,
        /// Target file path, if applicable
        #[arg(long)]
        file: Option<String>,
        /// Working directory
        #[arg(long)]
        cwd: Option<String>,
        /// Runtime dialect
        #[arg(long, default_value = "cli")]
        runtime: String,
        /// Caller authority tier (owner, operator, workspace, agent, subagent, untrusted_external)
        #[arg(long, default_value = "agent")]
        authority: String,
    },
    /// Show native Rust gate engine status and O(1) tail receipt head
    Status,
    /// Verify the SHA-256 hash chain of every Operator receipt day file
    Verify,
    /// Run the offline built-in gate self-test corpus (executes zero commands)
    Test,
    /// Grant one single-use owner permit from an interactive terminal (owner-only)
    Approve {
        /// 24-hex action digest from a STOP receipt
        action_digest: String,
    },
    /// Record a cryptographic [FULL-DRY-RUN PASS] witness for a training script (OP-GPU-DRYRUN)
    VerifyGpu {
        /// Path to the Python training script that passed a local/CPU full dry-run
        script: PathBuf,
        /// Optional summary of the dry-run verification (e.g. shape/loss/smoke metrics)
        #[arg(long)]
        summary: Option<String>,
    },
}

#[derive(Subcommand)]
enum Commands {
    /// Wire Vestige across every detected AI agent runtime (MCP + native Rust
    /// `vestige-hook` lifecycle hooks, zero Node/npm required) or into a git
    /// repository (`--git-hooks` installs `.git/hooks/pre-commit` and `post-commit`).
    Init {
        /// Install the pre-commit and post-commit git hooks in a repository
        #[arg(long)]
        git_hooks: bool,
        /// Repository (default: the current directory)
        #[arg(long)]
        repo: Option<PathBuf>,
        /// Move a foreign hook aside to `<name>.pre-vestige` instead of refusing
        #[arg(long)]
        force: bool,
        /// Comma-separated runtime IDs to configure (default: all detected runtimes)
        #[arg(long)]
        runtime: Option<String>,
        /// Enable fail-closed Operator Gate mode (`~/.operator/mode = enforce`)
        #[arg(long)]
        guard: bool,
        /// Preview runtime config changes without writing files
        #[arg(long)]
        dry_run: bool,
        /// Wrap non-Vestige stdio MCP servers with `vestige proxy` pre-execution firewall
        #[arg(long)]
        wrap_mcp: bool,
        /// Override target user home directory for runtime discovery
        #[arg(long, hide = true)]
        home: Option<PathBuf>,
        /// Emit structured JSON summary
        #[arg(long)]
        json: bool,
    },
    /// Native Rust MCP stdio firewall wrapping any downstream MCP server through
    /// Vestige pre-execution Operator Gate, compiled laws, and SubagentPassport checks.
    Proxy {
        /// Host runtime identifier for gate evaluation and receipt attribution
        #[arg(long, default_value = "mcp-proxy")]
        runtime: String,
        /// Downstream MCP server executable and arguments (pass after `--`)
        #[arg(trailing_var_arg = true, allow_hyphen_values = true, required = true)]
        child_argv: Vec<String>,
    },
    /// Show store statistics
    Stats {
        /// Show tagging/retention distribution
        #[arg(long)]
        tagging: bool,

        /// Show memory state distribution (active, dormant, silent, unavailable)
        #[arg(long)]
        states: bool,
    },

    /// Run health check with warnings and recommendations
    Health,

    /// Import a v3 vestige.db into a Strata log by running vestige-upgrade
    ///
    /// vestige.db is read and left byte-identical. Once a Strata log exists in
    /// the data directory it is the live store and there is nothing to import.
    Upgrade {
        /// Report what would be imported without running vestige-upgrade.
        #[arg(long)]
        dry_run: bool,
    },

    /// Wave 14N Universal Importer: convert external vector stores, DBs, and memory layers into Strata
    Import {
        /// Store slug (e.g. qdrant, pinecone, pgvector, mem0, jsonl)
        store: Option<String>,

        /// List all supported stores and their protocol families
        #[arg(long)]
        list_sources: bool,

        /// Collection or namespace to import
        #[arg(long, default_value = "default")]
        collection: String,

        /// Path to exported snapshot or JSONL/NDJSON source file
        #[arg(long)]
        source_file: Option<PathBuf>,

        /// Optional checkpoint file to resume from
        #[arg(long)]
        resume: Option<PathBuf>,

        /// Print the deterministic ImportReceipt without writing frames
        #[arg(long)]
        dry_run: bool,
    },

    /// Update Vestige binaries from the latest GitHub release
    Update {
        /// Install a specific release tag instead of latest (example: v2.1.27)
        #[arg(long)]
        version: Option<String>,

        /// Override install directory (defaults to the current vestige binary's directory)
        #[arg(long)]
        install_dir: Option<PathBuf>,

        /// Print what would be updated without changing files
        #[arg(long)]
        dry_run: bool,

        /// Deprecated: companion updates are skipped by default.
        #[arg(long)]
        no_sandwich: bool,

        /// Also refresh optional Claude Code Cognitive Sandwich companion files.
        #[arg(long)]
        sandwich_companion: bool,

        #[command(flatten)]
        sandwich: SandwichInstallOptions,
    },

    /// Re-ingest memories from a JSON file (for example a `vestige export`)
    ///
    /// Each memory in a `vestige export --format json` file (or an MCP recall
    /// result) is ingested as a new record: new id, created now, fresh review
    /// state. Ids, timestamps, review history and edges in the file are not
    /// restored. Portable archives import only into a legacy SQLite store.
    ///
    /// Scope is kept: a memory with a `scope` field goes back into that
    /// scope, and one without it (a file from 4.1.1 or earlier) goes into
    /// `user`. The command exits non-zero when any memory fails.
    ///
    /// A Strata backup made by `vestige backup` is a directory. Restore it by
    /// stopping Vestige and copying the backup's log/ (and store.meta, when
    /// present) into the data directory in place of its log/. This command
    /// does not do that.
    Restore {
        /// Path to the JSON file
        file: PathBuf,
    },

    /// Session capsule: the log head, pinned decisions, due obligations and the
    /// default rulebook, by exact handle.
    ///
    /// Reads the harness payload on stdin. With an owner running, the read goes
    /// through that server and this process does not open the log. It fails
    /// open: empty stdout and exit 0.
    Capsule {
        /// claude-code, codex, or plain
        #[arg(long)]
        harness: String,
        /// session-start
        #[arg(long, default_value = "session-start")]
        event: String,
        /// normal, merge, rebase, or bisect. Default: git's own state files.
        #[arg(long)]
        mode: Option<String>,
    },

    /// Back up the live store
    ///
    /// On a Strata log (the 4.0 store) this seals the log and copies log/
    /// (plus store.meta, when present) into a new directory. vestige.db is
    /// never copied: after an upgrade it is the old v3 file, not the live
    /// store. Restore by stopping Vestige and copying the backup's log/ into
    /// the data directory. A legacy SQLite store is written as one consistent
    /// snapshot file (VACUUM INTO).
    Backup {
        /// Destination: a new (or empty) directory for a Strata log, a file
        /// for a legacy SQLite store
        output: PathBuf,
    },

    /// Migrate a v3 SQLite store into a STRATA log (read-only over the source)
    MigrateToStrata {
        /// Path to the v3 SQLite database (or its data directory)
        #[arg(long)]
        from: PathBuf,

        /// Destination STRATA directory (defaults to <data-dir>/strata)
        #[arg(long)]
        to: Option<PathBuf>,

        /// Verify the source and report counts without writing anything
        #[arg(long)]
        dry_run: bool,

        /// Migrate a source with a non-empty WAL from a consistent snapshot
        /// copy (the original is still never modified)
        #[arg(long)]
        accept_wal_snapshot: bool,
    },

    /// Verify a STRATA directory. Read-only: creates no files.
    ///
    /// Accepts a migrated log (no `kernel.log`), a live store (`log/` plus
    /// `store.meta`), or the kernel/gate layout.
    ///
    /// The key fingerprint is the lowercase blake3 hex of the 32-byte
    /// ed25519 verifying key. A migration receipt is trusted only when that
    /// key matches `receipt-signing.key` beside the log. With no receipt,
    /// the fingerprint is `strata.key` and the report says so.
    StrataVerify {
        /// Directory to verify
        dir: PathBuf,
        /// Require this key fingerprint (blake3 hex of the ed25519 verifying key)
        #[arg(long)]
        expect_key: Option<String>,
    },

    /// Verify a proof-carrying PR bundle offline, never opening the store
    ///
    /// The same verifier as the standalone `vestige-verify-proof` binary: it
    /// checks the DSSE signature against the keys you pin, re-opens every
    /// witness, recomputes the claims, and exits 0 only when the tree has a
    /// green witness and nothing red. `vestige verify-proof --help` lists the
    /// options.
    #[command(disable_help_flag = true)]
    VerifyProof {
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },

    /// What the reflex hooks recorded: the Hook Ledger and the gate receipts read
    ///
    /// Reads only `<data dir>/reflex/`, never the log, so it works while a
    /// server owns the store. Every ledger line is checked against the digest
    /// of the line before it. With `--replay`, runs recorded Claude Code
    /// transcripts through the context fold offline instead and reports the
    /// characters it would have saved per tool.
    Reflex {
        /// Ledger window, e.g. 30m, 24h, 7d
        #[arg(long, default_value = "24h")]
        since: String,
        /// Claude Code transcript files (.jsonl) to replay through the fold
        #[arg(long, num_args = 1..)]
        replay: Vec<PathBuf>,
    },

    /// Call Coach (#520): offline replay of recorded tool calls against rules CC-001..CC-012
    Coach {
        /// Recorded tool call JSONL files to replay through the Call Coach rule table
        #[arg(long, num_args = 1.., required = true)]
        replay: Vec<PathBuf>,
    },

    /// Export memories in JSON or JSONL format
    ///
    /// Memories from every scope are written. On a Strata log each one
    /// carries a `scope` field beside its other fields, and `vestige restore`
    /// puts it back into that scope.
    Export {
        /// Output file path
        output: PathBuf,
        /// Export format: json or jsonl
        #[arg(long, default_value = "json")]
        format: String,
        /// Filter by tags (comma-separated)
        #[arg(long)]
        tags: Option<String>,
        /// Only export memories created after this date (YYYY-MM-DD)
        #[arg(long)]
        since: Option<String>,
    },

    /// Launch the web dashboard
    Dashboard {
        /// Port to bind the dashboard server to
        #[arg(long, default_value = "3927")]
        port: u16,
        /// Don't automatically open the browser
        #[arg(long)]
        no_open: bool,
    },

    /// Ingest a memory as a new record
    ///
    /// Nothing is merged by similarity. On a Strata log the write passes the
    /// same canonical duplicate gate as `smart_ingest`: identical text
    /// reinforces and the original stays untouched. A new memory then
    /// auto-connects to earlier memories that record the same exact identity:
    /// an exact tag, or an exact file path, commit sha, `owner/repo#123`
    /// reference or URL. Shared words never join (the ingest-time share of
    /// `vestige connect`).
    Ingest {
        /// Content to remember
        content: String,
        /// Tags (comma-separated)
        #[arg(long)]
        tags: Option<String>,
        /// Node type (fact, concept, event, person, place, note, pattern, decision)
        #[arg(long, default_value = "fact")]
        node_type: String,
        /// Source reference
        #[arg(long)]
        source: Option<String>,
        /// Backdate this memory N days in the past (legacy SQLite stores; a
        /// Strata log refuses before writing)
        #[arg(long)]
        ago_days: Option<i64>,
        /// Exact creation time (RFC 3339) of an external record such as an
        /// issue or a commit (legacy SQLite stores; a Strata log refuses
        /// before writing)
        #[arg(long)]
        created_at: Option<String>,
        /// Deliberately allow a detected credential to be stored. Prefer a
        /// secret-manager reference; this disables the default safety guard.
        #[arg(long)]
        allow_secrets: bool,
    },

    /// Create typed edges between memories that record the same exact identity
    ///
    /// Scans all memories of a scope and creates a `touched` edge between
    /// each pair that records the same exact identity: an exact tag
    /// (case-sensitive), an exact file path token, a whole-token commit sha
    /// (40 hex, or 7+ hex), an `owner/repo#123` reference, or a URL. Shared
    /// words never join two memories. A tag joins whole or not at all: a
    /// hub tag (more than 14 carriers and more than half the scope) is
    /// skipped, and so is a tag on more than 14 memories whose pairs alone
    /// exceed --max-edges; each skipped tag is printed with its carrier
    /// count and the reason. File paths always join. Every pair is printed
    /// with the identities that joined it. An edge records that two memories
    /// name the same thing, not that one caused the other: a causal walk
    /// over these edges returns hypotheses. Ingest auto-connects pairs as
    /// they land; this full scan catches what an ingest left unlinked.
    Connect {
        /// Show what edges would be created without writing them
        #[arg(long)]
        dry_run: bool,
        /// Minimum distinct shared identities required (default 1)
        #[arg(long, default_value = "1")]
        min_shared: usize,
        /// Maximum edges to create (safety cap; also the pair budget a tag
        /// on more than 14 memories must fit to join)
        #[arg(long, default_value = "100")]
        max_edges: usize,
        /// Project namespace to connect (default: user)
        #[arg(long, default_value = "user")]
        scope: String,
    },

    /// Read-only audit for credential-shaped values already in the local store.
    ScanSecrets {
        /// Include high-entropy review candidates as well as blocking matches.
        #[arg(long)]
        include_suspected: bool,
        /// Emit a machine-readable JSON report. No memory content is printed.
        #[arg(long)]
        json: bool,
        /// Stop after this many findings (default: scan the entire store).
        #[arg(long)]
        limit: Option<usize>,
    },

    /// Re-score older memories through exact shared entities, or undo a receipt.
    #[command(hide = true)]
    Backfill {
        /// Trigger memory id, or the action `undo` / `receipts`
        trigger: Option<String>,
        /// Receipt id when the action is `undo`
        receipt: Option<String>,
        /// Legacy alias for the trigger memory id
        #[arg(long)]
        failure_id: Option<String>,
        #[arg(long)]
        manual: bool,
        #[arg(long, default_value = "30")]
        lookback_days: i64,
        /// Preview without appending any store data
        #[arg(long, alias = "no-promote")]
        dry_run: bool,
        #[arg(long, default_value = "user")]
        scope: String,
        #[arg(long)]
        json: bool,
    },

    /// Causal walk: investigate a failure from an explicit start point
    ///
    /// Successor to `backfill`. It refuses with a needs_report instead of
    /// guessing when no start point is given.
    ///
    /// On a Strata log (4.0) the walk follows recorded causal edges
    /// (closed_by, corrects, derived_from, evidence_of, touched) and writes
    /// nothing. A path follows at most one touched edge: two memories naming
    /// the same thing is a lead, and it does not chain; the touched edges
    /// not followed are counted. --stack-frame and --failing-test resolve to
    /// file anchors ingest_repo recorded, by exact path, a `/`-bounded
    /// suffix, and blame. When a frame resolves, candidates are ordered by
    /// recorded structure (revert, blame, hunk, hop, edge kind). Otherwise
    /// they are ordered by depth, then by the exact identities each shares
    /// with the start, which are printed. --ci-run needs --node-id. A
    /// complete version range is `git rev-list --first-parent` and does not
    /// need --node-id. --logged-write walks one memory directly.
    ///
    /// A legacy SQLite store walks every start point through shared exact
    /// anchors to change records and, unless --no-promote, records
    /// evidence_of edges. Results are hypotheses, not proven causes.
    CausalWalk {
        /// Failing test name, walked to its file's co-touch commits (legacy
        /// SQLite stores)
        #[arg(long)]
        failing_test: Option<String>,
        /// Stack frame "file:line" or "file"; the last pre-failure toucher is
        /// the prime suspect, SZZ-lite (legacy SQLite stores)
        #[arg(long)]
        stack_frame: Option<String>,
        /// Agent-trace run id whose failure channel seeds the anchors (legacy
        /// SQLite stores)
        #[arg(long)]
        ci_run: Option<String>,
        /// Memory / tool-call record id whose recorded edges are walked
        #[arg(long)]
        logged_write: Option<String>,
        /// The memory that records this symptom. Attached to every start
        /// point given, which lets a Strata log walk it; alone it walks that
        /// memory, like --logged-write
        #[arg(long)]
        node_id: Option<String>,
        /// Git repository for --worked-in/--broke-in, single repo per call
        /// (legacy SQLite stores, or a Strata log with --node-id)
        #[arg(long)]
        git_repo: Option<PathBuf>,
        /// Last-known-good tag (with --git-repo)
        #[arg(long)]
        worked_in: Option<String>,
        /// First-bad tag (with --git-repo)
        #[arg(long)]
        broke_in: Option<String>,
        /// How many days back from the failure anchor suspects may lie (legacy
        /// SQLite stores; a Strata walk is bounded by depth and node count)
        #[arg(long, default_value = "30")]
        lookback_days: i64,
        /// Dry run: don't persist evidence_of trail edges (a Strata walk never
        /// writes)
        #[arg(long)]
        no_promote: bool,
        /// Project namespace to walk (default: user)
        #[arg(long, default_value = "user")]
        scope: String,
        /// Machine-readable: print the raw causal walk result as JSON
        #[arg(long)]
        json: bool,
    },

    /// Recall memories by exact handle (--handle), or by free text on a legacy
    /// SQLite store
    ///
    /// On a Strata log (4.0) recall is by exact handle only: a memory id, a
    /// unique id prefix of 8 or more characters, or an exact tag. It prints
    /// the matching memories and their one-hop recorded edges, like the MCP
    /// recall tool's `handle` argument. A free-text QUERY is refused there,
    /// with any handles found in the text.
    ///
    /// On a legacy SQLite store a QUERY runs the v3 deep_reference engine
    /// (trust scoring, supersession and contradiction analysis) and prints its
    /// answer, evidence and confidence.
    Recall {
        /// Free-text query or claim to reason about (legacy SQLite stores)
        #[arg(required_unless_present = "handle", conflicts_with = "handle")]
        query: Option<String>,
        /// Exact handle: memory id, unique id prefix (8+ chars), or exact tag
        #[arg(long)]
        handle: Option<String>,
        /// How many memories to analyze for a QUERY (candidate depth)
        #[arg(long, default_value = "20")]
        depth: i64,
        /// Output raw JSON instead of the human-readable summary
        #[arg(long)]
        json: bool,
    },

    /// Command hooks for agent harnesses: plain commands, no shell or Python wrapper
    Hook {
        #[command(subcommand)]
        command: HookCommands,
    },

    /// Native Rust pre-tool reference monitor (<1ms, O(1) BLAKE3 receipts, SeedGuardProvider boundary)
    Gate {
        #[command(subcommand)]
        command: GateCommands,
    },

    /// Compose: list NEVER-COMPOSED memory pairs as leads, not findings
    ///
    /// On a Strata log (4.0) this is GhostLink `propose`. The bridge lens
    /// (default) lists pairs within three recorded typed-edge hops (touched,
    /// derived_from, closed_by) that were never woven, ranked by hop distance,
    /// composition novelty and retention. The divergent lens lists pairs no
    /// recorded edge joins. Every pair carries its proof; nothing is ranked by
    /// text or vector similarity. When nothing qualifies, it says why.
    ///
    /// On a legacy SQLite store a pair is linked within three recorded
    /// causal-edge hops but never joined by a composition event.
    Compose {
        /// How many pairs to list
        #[arg(long, default_value = "5")]
        limit: i32,
        /// Strata log only: `bridge` (default) or `divergent`
        #[arg(long)]
        lens: Option<String>,
        /// Optional tag filter (comma-separated) to focus a domain
        #[arg(long)]
        tags: Option<String>,
        /// Exact project namespace. Default: `user` on a Strata log, every
        /// scope on a legacy SQLite store.
        #[arg(long)]
        scope: Option<String>,
        /// Output raw JSON instead of the human-readable summary
        #[arg(long)]
        json: bool,
    },

    /// Project the durable subset of a scope (decisions, patterns, rule-tagged facts)
    /// into a fenced region of a client rule file such as CLAUDE.md or MEMORY.md, one
    /// memory id per line. Prints the diff; writes only with --write, and only the fence.
    Project {
        /// Target file (created if missing; only the fenced region is ever replaced)
        #[arg(long, value_name = "FILE", default_value = "CLAUDE.md")]
        out: PathBuf,
        /// 'claude-md' (grouped section) or 'memory-md' (one line per memory)
        #[arg(long, default_value = "claude-md")]
        format: String,
        /// Project namespace to project
        #[arg(long, default_value = "user")]
        scope: String,
        /// Leave out memories below this retention
        #[arg(long, default_value = "0.3")]
        min_retention: f64,
        /// At most this many memories
        #[arg(long, default_value = "60")]
        max_items: usize,
        /// Apply the change instead of printing the diff
        #[arg(long)]
        write: bool,
        /// Output raw JSON instead of the diff
        #[arg(long)]
        json: bool,
    },

    /// Start standalone HTTP MCP server (no stdio, for remote access)
    Serve {
        /// HTTP transport port
        #[arg(long, default_value = "3928")]
        port: u16,
        /// Also start the dashboard
        #[arg(long)]
        dashboard: bool,
        /// Dashboard port
        #[arg(long, default_value = "3927")]
        dashboard_port: u16,
    },

    /// Run the planted-cause selftest in a throwaway store (the live store is
    /// only read)
    ///
    /// On a Strata log it plants a cause, an intermediate and a symptom with
    /// recorded derived_from edges plus distractors in a temp log, walks back
    /// over recorded causal edges, and deletes the temp log. A legacy SQLite
    /// store runs the v3 backfill selftest on a temp copy.
    Selftest,

    /// Find decayed fix/lesson memories linked to a failure
    ///
    /// On a Strata log (4.0) the link is a recorded causal edge (corrects,
    /// derived_from, evidence_of, closed_by), walked back from the failure. A
    /// legacy SQLite store matches a shared exact anchor instead.
    ForgottenLesson {
        /// Failure memory id to inspect
        failure_id: String,
        /// Exact project namespace of the failure (default: user)
        #[arg(long)]
        scope: Option<String>,
        /// Output raw JSON (same payload as the MCP tool)
        #[arg(long)]
        json: bool,
    },

    /// Prove which commit broke a test: the causal walk proposes, the test decides
    ///
    /// Walks back from the failure memory (--logged-write) to the commits it
    /// reaches over recorded edges, drops any committed after --reported-at
    /// or outside good..bad, and freezes the protocol (the test's sha256,
    /// the two ends, the leads) before any test runs. Then it runs your test
    /// on those leads only, closest links first, and on the parent of the
    /// earliest failing one.
    /// Stock `git bisect run` over the whole range confirms it, reusing the
    /// verdicts already recorded. Then it finds the smallest set of the
    /// commit's changes that still fails, tests the commit without them, and
    /// undoes them on the bad ref. The result is a verdict card: LEAD,
    /// BOUNDARY, CONFIRMED, ISOLATED, REVERSED, each with whether it holds
    /// and the runs behind it.
    ///
    /// With --flaky, for a bug that only shows some of the time, each commit
    /// is tested repeatedly until the evidence is decisive, and the card
    /// gains REPEATED.
    ///
    /// Output lines are labelled `[recorded link]` (a lead from the walk) or
    /// `[tested]` (a test run). Every run is saved as an `event` memory and
    /// written to the report, where each entry carries the sha256 of the one
    /// before it. The test runs in a temporary git worktree, never in your
    /// checkout. Its exit code is read as git bisect reads it: 0 good, 125
    /// cannot test, any other code bad.
    ///
    /// `vestige prove --check <report.json>` re-verifies a report offline.
    Prove(vestige_mcp::walk_verify::ProveArgs),

    /// What `git bisect run` calls during `prove`
    #[command(name = vestige_mcp::walk_verify::CHILD_COMMAND, hide = true)]
    ProveChild {
        /// `probe` or `sim`
        mode: String,
        /// The run configuration `prove` wrote
        cfg: PathBuf,
    },

    /// Deterministic Pull Request Causal Audit (Chesterton's Fence + Zombie Patch-ID + optional Halpern-Pearl Ablation).
    /// Powers the Vestige Causal Gate GitHub Action bot — works 100% locally with zero LLMs and zero cloud.
    #[command(name = "pr-audit")]
    PrAudit {
        /// Path to the local git repository
        #[arg(long, default_value = ".")]
        repo: PathBuf,
        /// Base revision (e.g. pull_request.base.sha)
        #[arg(long)]
        base: String,
        /// Head revision (e.g. pull_request.head.sha)
        #[arg(long, default_value = "HEAD")]
        head: String,
        /// Optional deterministic test command for Halpern-Pearl hunk ablation + tautology check
        #[arg(long)]
        oracle: Option<String>,
        /// Max hunks to ablate when --oracle is set
        #[arg(long, default_value_t = 16)]
        max_hunks: usize,
        /// Emit GitHub-flavored Markdown Proof Card instead of JSON
        #[arg(long)]
        markdown: bool,
        /// Emit SARIF 2.1.0 JSON for GitHub Code Scanning instead of raw report JSON
        #[arg(long)]
        sarif: bool,
        /// Write output to file in addition to stdout
        #[arg(long)]
        out: Option<PathBuf>,
        /// Also write a SARIF 2.1.0 file alongside stdout/--out (single-pass CI mode)
        #[arg(long)]
        sarif_out: Option<PathBuf>,
        /// Exit with code 2 when any commit matches a previously reverted patch-id
        #[arg(long)]
        fail_on_zombie: bool,
    },

    /// Forward Chesterton's Fence pre-edit blame + Strata guard + Zombie Patch-ID check.
    Fence {
        /// Path to the local git repository
        #[arg(long, default_value = ".")]
        repo: PathBuf,
        /// Target file or file:start-end range (repeatable)
        #[arg(long = "target", required = true)]
        targets: Vec<String>,
        /// Optional file containing a proposed unified diff to check for zombie patch-id matches
        #[arg(long)]
        diff_file: Option<PathBuf>,
        /// Scope to query in Strata
        #[arg(long, default_value = "user")]
        scope: String,
    },

    /// Halpern-Pearl counterfactual hunk ablation + tautological test check in an isolated git worktree.
    Ablate {
        /// Path to the local git repository
        #[arg(long, default_value = ".")]
        repo: PathBuf,
        /// Commit to ablate against its parent
        #[arg(long, default_value = "HEAD")]
        commit: String,
        /// Deterministic test command (must fail on commit^ and pass on commit)
        #[arg(long)]
        oracle: String,
        /// Max hunks to ablate
        #[arg(long, default_value_t = 16)]
        max_hunks: usize,
    },

    /// Concealment, secret-pattern, and Biba high-integrity PR audit (powers Vestige Shield GitHub Bot).
    Shield {
        /// Path to the local git repository
        #[arg(long, default_value = ".")]
        repo: PathBuf,
        /// Base revision
        #[arg(long)]
        base: String,
        /// Head revision
        #[arg(long, default_value = "HEAD")]
        head: String,
        /// Emit GitHub-flavored Markdown Proof Card instead of JSON
        #[arg(long)]
        markdown: bool,
        /// Emit SARIF 2.1.0 JSON for GitHub Code Scanning instead of raw report JSON
        #[arg(long)]
        sarif: bool,
        /// Write output to file in addition to stdout
        #[arg(long)]
        out: Option<PathBuf>,
        /// Also write a SARIF 2.1.0 file alongside stdout/--out (single-pass CI mode)
        #[arg(long)]
        sarif_out: Option<PathBuf>,
        /// Exit with code 2 if any concealed Unicode or secret finding is detected
        #[arg(long)]
        fail_on_finding: bool,
    },

    /// BISCEPTER Q16.16 weighted-median bisect planner across good..bad (powers Vestige Bisector Bot).
    #[command(name = "bisect-plan")]
    BisectPlan {
        /// Path to the local git repository
        #[arg(long, default_value = ".")]
        repo: PathBuf,
        /// Last-known-good revision
        #[arg(long)]
        good: String,
        /// Failing revision
        #[arg(long, default_value = "HEAD")]
        bad: String,
        /// Optional failing file path(s) for BISCEPTER anchor boost (repeatable)
        #[arg(long = "file")]
        files: Vec<String>,
        /// Emit GitHub-flavored Markdown Triage Card instead of JSON
        #[arg(long)]
        markdown: bool,
        /// Write output to file in addition to stdout
        #[arg(long)]
        out: Option<PathBuf>,
    },

    /// Weekly deterministic Memory Hygiene & RETRACE oscillation hotspot auditor (powers Vestige Hygiene Bot).
    Hygiene {
        /// Path to the local git repository
        #[arg(long, default_value = ".")]
        repo: PathBuf,
        /// Number of recent commits to scan for RETRACE oscillation hotspots
        #[arg(long, default_value_t = 500)]
        commits: usize,
        /// Emit GitHub-flavored Markdown Hygiene Report instead of JSON
        #[arg(long)]
        markdown: bool,
        /// Write output to file in addition to stdout
        #[arg(long)]
        out: Option<PathBuf>,
    },

    /// Mid-session Execution Lease: lock agent file scope, forbid unauthorized benchmarks,
    /// enforce heavy-command mutexes, spin-loop circuit breakers, and instant emergency halt.
    Lease {
        #[command(subcommand)]
        command: LeaseCommands,
    },

    /// Inject an instant one-shot owner steering directive (or `--halt` interrupt) into active agent hooks.
    Steer {
        /// Message delivered on the agent's very next mid-turn hook firing
        message: String,
        /// Immediately halt the agentic loop (`continue: false` + deny/block)
        #[arg(long)]
        halt: bool,
        /// Optional target session id (default: all active sessions)
        #[arg(long)]
        session: Option<String>,
    },

    /// Render a screenshot-ready ASCII or Markdown Causal Proof Scorecard from local Strata + Reflex state.
    Card {
        /// Reflex ledger window (e.g. 24h, 7d, 30d)
        #[arg(long, default_value = "7d")]
        since: String,
        /// Optional git repo path for counting signed `refs/notes/vestige-proof` commits
        #[arg(long)]
        repo: Option<PathBuf>,
        /// Emit copy-pasteable GitHub/HN/X Markdown instead of ASCII box card
        #[arg(long)]
        markdown: bool,
        /// Emit raw JSON metrics
        #[arg(long)]
        json: bool,
        /// Write rendered card to file in addition to stdout
        #[arg(long)]
        out: Option<PathBuf>,
    },

    /// Custom Git merge driver (`merge=vestige-guard`) blocking concealed Unicode & secrets mid-merge.
    #[command(name = "merge-driver")]
    MergeDriver {
        /// Common ancestor file (%O)
        base: PathBuf,
        /// Current branch file (%A)
        current: PathBuf,
        /// Incoming branch file (%B)
        other: PathBuf,
    },

    /// Generate a BLAKE3-signed `.undo.patch` reverse diff for 3-second `git apply` incident recovery.
    #[command(name = "undo-patch")]
    UndoPatch {
        /// Path to the local git repository
        #[arg(long, default_value = ".")]
        repo: PathBuf,
        /// Broken commit to invert
        #[arg(long, default_value = "HEAD")]
        commit: String,
        /// Write patch to file in addition to stdout
        #[arg(long)]
        out: Option<PathBuf>,
    },

    /// Generate a GitHub-style RETRACE Code Churn Heatmap SVG for `CONTRIBUTING.md`.
    #[command(name = "churn-map")]
    ChurnMap {
        /// Path to the local git repository
        #[arg(long, default_value = ".")]
        repo: PathBuf,
        /// Number of recent commits to scan
        #[arg(long, default_value_t = 500)]
        commits: usize,
        /// Write SVG to file in addition to stdout
        #[arg(long)]
        out: Option<PathBuf>,
    },

    /// Append a `Vestige-Ablation: before->after (-pct%)` trailer to a commit message file.
    Trailer {
        /// Path to `.git/COMMIT_EDITMSG`
        #[arg(long)]
        msg_file: PathBuf,
        /// Diff lines before ablation
        #[arg(long)]
        before: usize,
        /// Necessary lines after ablation
        #[arg(long)]
        after: usize,
    },

    /// Compute the Zero-Slop Streak of consecutive clean commits and Shields.io badge JSON.
    Streak {
        /// Path to the local git repository
        #[arg(long, default_value = ".")]
        repo: PathBuf,
        /// Max commits to walk from HEAD
        #[arg(long, default_value_t = 200)]
        max_commits: usize,
        /// Emit Shields.io endpoint JSON only
        #[arg(long)]
        badge: bool,
    },

    /// Generate a reviewer-friendly PR description separating Necessary Core Changes from boilerplate.
    #[command(name = "pr-body")]
    PrBody {
        /// Path to the local git repository
        #[arg(long, default_value = ".")]
        repo: PathBuf,
        /// Base revision
        #[arg(long)]
        base: String,
        /// Head revision
        #[arg(long, default_value = "HEAD")]
        head: String,
        /// Optional JSON output from `vestige ablate`
        #[arg(long)]
        ablation_json: Option<PathBuf>,
        /// Write Markdown to file in addition to stdout
        #[arg(long)]
        out: Option<PathBuf>,
    },

    /// Scan `AGENTS.md`, `CLAUDE.md`, `.cursorrules`, and `.cursor/rules/` for dead paths and Unicode rot.
    Doctor {
        /// Path to the local git repository
        #[arg(long, default_value = ".")]
        repo: PathBuf,
        /// Scan instruction files for context rot and dead file references
        #[arg(long)]
        context_rot: bool,
    },

    /// Run the 50-payload deterministic Unicode Smuggling Canary benchmark suite (50/50 target).
    Redteam,

    /// Export a deterministic EU AI Act (Art. 12/14) or SOC 2 (CC8.1) audit annex from local Strata state.
    Compliance {
        /// Compliance standard (`eu-ai-act`, `soc2`, `finra-4511`, or `otel-genai`)
        #[arg(long, default_value = "eu-ai-act")]
        standard: String,
        /// Optional git repo path for signed proof-note counts
        #[arg(long)]
        repo: Option<PathBuf>,
        /// Render as Markdown instead of JSON
        #[arg(long)]
        markdown: bool,
        /// Write annex to file in addition to stdout
        #[arg(long)]
        out: Option<PathBuf>,
    },

    /// Scan a workspace or directory of repos for Shadow AI agent configs, Unicode smuggling, and secrets.
    #[command(name = "audit-shadow")]
    AuditShadow {
        /// Workspace or organization repo directory to scan
        #[arg(long, default_value = ".")]
        root: PathBuf,
    },

    /// Cleanly remove Vestige git hooks, git aliases, merge-driver entries, and active lease state in <10ms.
    Uninstall {
        /// Remove all Vestige hooks, git aliases, `.gitattributes` entries, and lease files
        #[arg(long)]
        clean: bool,
        /// Optional git repository path to clean
        #[arg(long)]
        repo: Option<PathBuf>,
        /// Preview what would be removed without modifying files
        #[arg(long)]
        dry_run: bool,
    },

    /// Run a live deterministic zero-vector retrieval + FSRS-7 proof suite and emit a BLAKE3-signed scorecard.
    #[command(name = "bench-proof")]
    BenchProof {
        /// Emit Markdown scorecard instead of ASCII box
        #[arg(long)]
        markdown: bool,
        /// Emit raw JSON report
        #[arg(long)]
        json: bool,
        /// Optional file path to write rendered output
        #[arg(long)]
        out: Option<PathBuf>,
    },

    /// Run an instant ephemeral live demo of bi-temporal supersession, FSRS-7 decay, and Strata BLAKE3 sealing.
    Demo {
        /// Emit raw JSON output
        #[arg(long)]
        json: bool,
    },

    /// Render a git-diff-style cognitive diff of your local Strata memory store (newly anchored, strong, and fading).
    #[command(name = "diff-mind")]
    DiffMind {
        /// Lookback window in days for newly anchored memories
        #[arg(long, default_value_t = 7)]
        since: i64,
        /// Emit Markdown output
        #[arg(long)]
        markdown: bool,
        /// Emit raw JSON output
        #[arg(long)]
        json: bool,
    },

    /// Scan git history for recurring bug/revert hotspots and synthesize deterministic regression-guard antibodies.
    Vaccine {
        /// Path to the local git repository
        #[arg(long, default_value = ".")]
        repo: PathBuf,
        /// Number of recent commits to scan
        #[arg(long, default_value_t = 200)]
        commits: usize,
        /// Anchor synthesized antibodies into local Strata under tag `vaccine`
        #[arg(long)]
        inject: bool,
        /// Emit Markdown output
        #[arg(long)]
        markdown: bool,
        /// Emit raw JSON output
        #[arg(long)]
        json: bool,
    },

    /// Time-travel deterministic Strata replay across ALGO_V1..ALGO_V4 (FSRS-6 & FSRS-7) with BLAKE3 checkpoint proofs.
    Replay {
        /// Algorithm version to replay (1=v1, 2=v2, 3=FSRS-6, 4=FSRS-7)
        #[arg(long, default_value_t = 4)]
        algo: u32,
        /// Compare FSRS-6 (ALGO_V3) vs FSRS-7 (ALGO_V4) retention curves side-by-side
        #[arg(long)]
        compare: bool,
        /// Emit raw JSON output
        #[arg(long)]
        json: bool,
    },

    /// Install Cognitive Sandwich companion files.
    Sandwich {
        #[command(subcommand)]
        command: SandwichCommands,
    },

    /// Portable archive export. legacy SQLite stores only; a Strata log refuses before writing.
    #[command(name = "portable-export")]
    PortableExport {
        /// Destination archive path
        output: PathBuf,
    },

    /// Portable archive import. legacy SQLite stores only; a Strata log refuses before writing.
    #[command(name = "portable-import")]
    PortableImport {
        /// Source archive path
        input: PathBuf,
        /// Merge into an existing legacy database instead of requiring an empty one
        #[arg(long)]
        merge: bool,
    },

    /// Two-way portable archive sync. legacy SQLite stores only; a Strata log refuses before writing.
    Sync {
        /// Archive path (for file sync)
        archive: Option<PathBuf>,
        /// Sync via encrypted cloud endpoint
        #[arg(long)]
        cloud: bool,
        /// Custom sync endpoint URL
        #[arg(long)]
        endpoint: Option<String>,
    },

    /// Ingest git commits. legacy SQLite stores only; a Strata log refuses before writing.
    #[command(name = "ingest-git")]
    IngestGit {
        /// Repository path
        path: PathBuf,
        /// Git --since filter
        #[arg(long)]
        since: Option<String>,
        /// Git --until filter
        #[arg(long)]
        until: Option<String>,
        /// Maximum commits to scan
        #[arg(long, default_value_t = 500)]
        max_commits: usize,
        /// Emit JSON summary
        #[arg(long)]
        json: bool,
    },

    /// Garbage collection. A live delete is withheld on a Strata log.
    Gc {
        /// Confirm a live deletion
        #[arg(long)]
        yes: bool,
        /// Retention floor
        #[arg(long, default_value_t = 0.3)]
        min_retention: f64,
        /// List candidates without deleting
        #[arg(long)]
        dry_run: bool,
        /// Maximum age in days
        #[arg(long)]
        max_age_days: Option<u64>,
    },

    /// Consolidation. On a Strata log this is a no-op and changes nothing.
    Consolidate,

    /// Replicate per-writer chains between this store and a paired device.
    ///
    /// Pairing, unpairing and fork-identity write a grant or a new writer and
    /// run only in the process that holds the log. `status` and `sync` also
    /// run through a server that already holds it. An unpaired store opens no
    /// socket.
    Mesh {
        #[command(subcommand)]
        command: MeshCommands,
    },

    /// Quarantine an orphan memory, or append the anchor frame that frees it.
    ///
    /// The quarantine body stays in the log. `status` reads that projection
    /// and the mesh digest. It opens no socket.
    Provenance {
        #[command(subcommand)]
        command: ProvenanceCommands,
    },
}

#[derive(Subcommand)]
enum MeshCommands {
    /// Show a ticket and wait for the other device.
    Pair {
        /// Low-entropy code typed on both devices.
        #[arg(long)]
        code: String,
        /// Bind address. Default is `127.0.0.1:0`, then the saved port.
        #[arg(long)]
        bind: Option<String>,
        /// Write the ticket here before waiting.
        #[arg(long)]
        ticket_file: Option<PathBuf>,
        /// Read the other device's response ticket from this file.
        #[arg(long)]
        wait_file: Option<PathBuf>,
        /// The human compared the authentication strings.
        #[arg(long)]
        confirm: bool,
    },
    /// Admit the pairing ticket and answer it.
    Join {
        /// The same code typed on the pairing device.
        #[arg(long)]
        code: String,
        /// Ticket text. Otherwise `--ticket-file`.
        #[arg(long)]
        ticket: Option<String>,
        /// Read the ticket from this file, waiting until it appears.
        #[arg(long)]
        ticket_file: Option<PathBuf>,
        /// Write this device's response ticket here.
        #[arg(long)]
        response_file: Option<PathBuf>,
        /// Bind address. Default is `127.0.0.1:0`, then the saved port.
        #[arg(long)]
        bind: Option<String>,
        /// The human compared the authentication strings.
        #[arg(long)]
        confirm: bool,
    },
    /// Frontiers, merge receipts, digest, relay mode. Opens no socket.
    Status,
    /// Exchange chains with paired peers.
    Sync {
        /// Accept a peer instead of dialing.
        #[arg(long)]
        listen: bool,
        /// Accept one connection.
        #[arg(long)]
        once: bool,
    },
    /// Sync, counting `handle` as demand. Admission is unchanged.
    Pull {
        /// Qualified handle.
        handle: String,
    },
    /// Drop a peer from the local list. The grant stays in the log.
    Unpair {
        /// Peer did:key.
        did: String,
    },
    /// Start a new writer chain that records the current fork point.
    ForkIdentity,
    /// Copy this writer's segments and public manifest. Does not copy strata.key.
    ExportChain {
        /// Destination directory.
        dir: PathBuf,
    },
    /// Verify a chain directory and fold it.
    ImportChain {
        /// Source directory.
        dir: PathBuf,
        /// The human is confirming a new writer grant.
        #[arg(long)]
        confirm: bool,
    },
}

#[derive(Subcommand)]
enum ProvenanceCommands {
    /// Record an orphan memory under a MissingProvenanceReceipt.
    Quarantine {
        /// Single-line memory text, with no session, file, or link anchor.
        summary: String,
    },
    /// Append an anchor frame. The quarantine record is not removed.
    Release {
        /// Hex digest of the MissingProvenanceReceipt.
        #[arg(long)]
        receipt: String,
        /// Hex digest of the anchor that frees the memory.
        #[arg(long)]
        anchor: String,
    },
    /// Quarantined receipts, release frames, and the mesh digest.
    Status,
}

#[derive(Subcommand)]
enum LeaseCommands {
    /// Arm or update the active Execution Lease governing Reflex PreToolUse / PostToolBatch hooks.
    Set {
        /// Restrict edits to files matching these path prefixes (repeatable)
        #[arg(long = "allow-path")]
        allow_paths: Vec<String>,
        /// Forbid edits to protected/disjoint paths (repeatable)
        #[arg(long = "deny-path")]
        deny_paths: Vec<String>,
        /// Forbid shell commands containing these substrings (e.g. `retrieval_bench`, repeatable)
        #[arg(long = "deny-cmd")]
        deny_cmds: Vec<String>,
        /// Enforce exclusive cross-session mutex on heavy shell commands (repeatable)
        #[arg(long = "mutex-cmd")]
        mutex_cmds: Vec<String>,
        /// Maximum tool calls allowed per turn before halting loop
        #[arg(long)]
        max_tools: Option<u32>,
        /// Maximum consecutive identical failures allowed without an intervening edit
        #[arg(long)]
        max_repeat_fail: Option<u32>,
        /// Optional lease TTL in minutes
        #[arg(long)]
        ttl_mins: Option<i64>,
        /// Optional session id filter (default: all active sessions)
        #[arg(long)]
        session: Option<String>,
    },
    /// Emergency brake: immediately deny the next tool call and halt the loop (`continue: false`).
    Halt {
        /// Reason shown to the halted agent and owner
        #[arg(long, default_value = "Owner triggered emergency halt")]
        reason: String,
        /// Optional session id filter (default: all active sessions)
        #[arg(long)]
        session: Option<String>,
    },
    /// Disarm the active Execution Lease and release any held command mutex.
    Clear,
    /// Show the current Execution Lease, held command mutex, and pending owner steers.
    Status,
}

/// Zero-lock command router: dispatches over reflex.sock / attach IPC if a server
/// daemon is live, eliminating .serve.lock file collisions.
fn route_cli_command(
    dir: &Path,
    tool: &str,
    args: serde_json::Value,
) -> anyhow::Result<Option<serde_json::Value>> {
    if vestige_mcp::attach::probe_owner_blocking(dir).is_some() {
        let response = vestige_mcp::attach::call_tool_blocking(dir, tool, args)
            .map_err(|e| anyhow::anyhow!("IPC daemon call failed: {e}"))?;
        return Ok(Some(response));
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
        Commands::Sandwich { command } => match command {
            SandwichCommands::Install { version, options } => {
                run_sandwich_install(version.as_deref(), &options)
            }
        },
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
        } => {
            let dir = match cli_data_dir() {
                Ok(dir) => dir,
                Err(err) => {
                    eprintln!("capsule: {err}");
                    std::process::exit(0);
                }
            };
            vestige_mcp::capsule::run_cli(&dir, &harness, &event, mode.as_deref())
        }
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
            let data_dir = cli_data_dir()?;
            let args = serde_json::json!({
                "action": "scan_secrets",
                "include_suspected": include_suspected,
                "limit": limit
            });
            if let Some(resp) = route_cli_command(&data_dir, "precedent", args)? {
                println!("{}", serde_json::to_string_pretty(&resp)?);
                return Ok(());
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
                no_receipt,
            } => run_hook_dispatch(runtime, event, !no_receipt),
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
            GateCommands::Status => run_gate_status(),
            GateCommands::Verify => run_gate_verify(),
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
            home,
            json,
        } => run_init(
            git_hooks, repo, force, runtime, guard, dry_run, wrap_mcp, home, json,
        ),
        Commands::Proxy {
            runtime,
            child_argv,
        } => {
            let data_dir = cli_data_dir()?;
            let code = vestige_mcp::native_init_proxy::run_mcp_stdio_proxy(
                &data_dir,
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
            let repo_abs = std::fs::canonicalize(&repo).unwrap_or(repo);
            let maybe_storage = open_storage().ok();
            let report = vestige_mcp::tools::causal_frontier::run_pr_audit(
                maybe_storage.as_deref(),
                &vestige_mcp::tools::causal_frontier::PrAuditConfig {
                    repo: repo_abs,
                    base,
                    head,
                    oracle_cmd: oracle,
                    max_hunks,
                },
            )
            .map_err(|e| anyhow::anyhow!(e))?;
            if let Some(ref sp) = sarif_out {
                let sarif_doc = vestige_mcp::tools::causal_frontier::render_pr_audit_sarif(&report);
                std::fs::write(sp, serde_json::to_string_pretty(&sarif_doc)?)?;
            }
            let rendered = if sarif {
                let sarif_doc = vestige_mcp::tools::causal_frontier::render_pr_audit_sarif(&report);
                serde_json::to_string_pretty(&sarif_doc)?
            } else if markdown {
                vestige_mcp::tools::causal_frontier::render_pr_audit_markdown(&report)
            } else {
                serde_json::to_string_pretty(&report)?
            };
            if let Some(path) = out {
                std::fs::write(&path, &rendered)?;
            }
            println!("{rendered}");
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
            let repo_abs = std::fs::canonicalize(&repo).unwrap_or(repo);
            let proposed_diff = match diff_file {
                Some(p) => Some(std::fs::read_to_string(p)?),
                None => None,
            };
            let storage = open_storage()?;
            let mut payload = serde_json::json!({
                "repoPath": repo_abs.display().to_string(),
                "targets": targets,
                "scope": scope,
            });
            if let Some(d) = proposed_diff
                && let Some(obj) = payload.as_object_mut()
            {
                obj.insert("proposed_diff".to_string(), serde_json::json!(d));
            }
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()?;
            let out = rt
                .block_on(vestige_mcp::tools::causal_frontier::execute_fence(
                    &storage,
                    Some(payload),
                ))
                .map_err(|e| anyhow::anyhow!(e))?;
            println!("{}", serde_json::to_string_pretty(&out)?);
            if out.get("blocked_by_zombie") == Some(&serde_json::json!(true)) {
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
            let repo_abs = std::fs::canonicalize(&repo).unwrap_or(repo);
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()?;
            let out = rt
                .block_on(vestige_mcp::tools::causal_frontier::execute_ablate(Some(
                    serde_json::json!({
                        "repoPath": repo_abs.display().to_string(),
                        "commit": commit,
                        "oracle_cmd": oracle,
                        "max_hunks": max_hunks,
                    }),
                )))
                .map_err(|e| anyhow::anyhow!(e))?;
            println!("{}", serde_json::to_string_pretty(&out)?);
            if out.get("status") != Some(&serde_json::json!("completed")) {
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
            let repo_abs = std::fs::canonicalize(&repo).unwrap_or(repo);
            let report = vestige_mcp::tools::bot_fleet::run_shield_audit(&repo_abs, &base, &head)
                .map_err(|e| anyhow::anyhow!(e))?;
            if let Some(ref sp) = sarif_out {
                let sarif_doc = vestige_mcp::tools::bot_fleet::render_shield_sarif(&report);
                std::fs::write(sp, serde_json::to_string_pretty(&sarif_doc)?)?;
            }
            let rendered = if sarif {
                let sarif_doc = vestige_mcp::tools::bot_fleet::render_shield_sarif(&report);
                serde_json::to_string_pretty(&sarif_doc)?
            } else if markdown {
                vestige_mcp::tools::bot_fleet::render_shield_markdown(&report)
            } else {
                serde_json::to_string_pretty(&report)?
            };
            if let Some(path) = out {
                std::fs::write(&path, &rendered)?;
            }
            println!("{rendered}");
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
            let repo_abs = std::fs::canonicalize(&repo).unwrap_or(repo);
            let report =
                vestige_mcp::tools::bot_fleet::run_bisect_plan(&repo_abs, &good, &bad, &files)
                    .map_err(|e| anyhow::anyhow!(e))?;
            let rendered = if markdown {
                vestige_mcp::tools::bot_fleet::render_bisect_plan_markdown(&report)
            } else {
                serde_json::to_string_pretty(&report)?
            };
            if let Some(path) = out {
                std::fs::write(&path, &rendered)?;
            }
            println!("{rendered}");
            Ok(())
        }
        Commands::Hygiene {
            repo,
            commits,
            markdown,
            out,
        } => {
            let repo_abs = std::fs::canonicalize(&repo).unwrap_or(repo);
            let report = vestige_mcp::tools::bot_fleet::run_hygiene_audit(&repo_abs, commits)
                .map_err(|e| anyhow::anyhow!(e))?;
            let rendered = if markdown {
                vestige_mcp::tools::bot_fleet::render_hygiene_markdown(&report)
            } else {
                serde_json::to_string_pretty(&report)?
            };
            if let Some(path) = out {
                std::fs::write(&path, &rendered)?;
            }
            println!("{rendered}");
            Ok(())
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
                    println!("{}", serde_json::to_string_pretty(&lease)?);
                    Ok(())
                }
                LeaseCommands::Halt { reason, session } => {
                    let lease = vestige_mcp::tools::reflex::lease::set_emergency_halt(
                        &data_dir, &reason, session,
                    )
                    .map_err(|e| anyhow::anyhow!(e))?;
                    println!("{}", serde_json::to_string_pretty(&lease)?);
                    Ok(())
                }
                LeaseCommands::Clear => {
                    vestige_mcp::tools::reflex::lease::clear_lease(&data_dir)
                        .map_err(|e| anyhow::anyhow!(e))?;
                    println!(
                        "{}",
                        serde_json::json!({ "status": "cleared", "data_dir": data_dir })
                    );
                    Ok(())
                }
                LeaseCommands::Status => {
                    let status = serde_json::json!({
                        "lease": vestige_mcp::tools::reflex::lease::load_lease(&data_dir),
                        "mutex": vestige_mcp::tools::reflex::lease::load_mutex(&data_dir),
                        "steers": vestige_mcp::tools::reflex::lease::load_steer_queue(&data_dir),
                    });
                    println!("{}", serde_json::to_string_pretty(&status)?);
                    Ok(())
                }
            }
        }
        Commands::Steer {
            message,
            halt,
            session,
        } => {
            let data_dir = cli_data_dir()?;
            let item =
                vestige_mcp::tools::reflex::lease::push_steer(&data_dir, &message, halt, session)
                    .map_err(|e| anyhow::anyhow!(e))?;
            println!("{}", serde_json::to_string_pretty(&item)?);
            Ok(())
        }
        Commands::Card {
            since,
            repo,
            markdown,
            json,
            out,
        } => {
            let data_dir = cli_data_dir()?;
            let repo_abs = repo.map(|r| std::fs::canonicalize(&r).unwrap_or(r));
            let metrics = vestige_mcp::tools::proof_card::collect_proof_card(
                &data_dir,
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
            if let Some(path) = out {
                std::fs::write(&path, &rendered)?;
            }
            println!("{rendered}");
            Ok(())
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
            let repo_abs = std::fs::canonicalize(&repo).unwrap_or(repo);
            let (patch, _digest) =
                vestige_mcp::tools::distribution::generate_undo_patch(&repo_abs, &commit)
                    .map_err(|e| anyhow::anyhow!(e))?;
            if let Some(path) = out {
                std::fs::write(&path, &patch)?;
            }
            println!("{patch}");
            Ok(())
        }
        Commands::ChurnMap { repo, commits, out } => {
            let repo_abs = std::fs::canonicalize(&repo).unwrap_or(repo);
            let report = vestige_mcp::tools::bot_fleet::run_hygiene_audit(&repo_abs, commits)
                .map_err(|e| anyhow::anyhow!(e))?;
            let svg = vestige_mcp::tools::distribution::render_churn_heatmap_svg(&report);
            if let Some(path) = out {
                std::fs::write(&path, &svg)?;
            }
            println!("{svg}");
            Ok(())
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
            println!(
                "{}",
                serde_json::json!({ "trailer": trailer, "appended": appended })
            );
            Ok(())
        }
        Commands::Streak {
            repo,
            max_commits,
            badge,
        } => {
            let repo_abs = std::fs::canonicalize(&repo).unwrap_or(repo);
            let report =
                vestige_mcp::tools::distribution::compute_zero_slop_streak(&repo_abs, max_commits)
                    .map_err(|e| anyhow::anyhow!(e))?;
            if badge {
                println!("{}", serde_json::to_string_pretty(&report.shields_badge)?);
            } else {
                println!("{}", serde_json::to_string_pretty(&report)?);
            }
            Ok(())
        }
        Commands::PrBody {
            repo,
            base,
            head,
            ablation_json,
            out,
        } => {
            let repo_abs = std::fs::canonicalize(&repo).unwrap_or(repo);
            let body = vestige_mcp::tools::distribution::render_pr_body(
                &repo_abs,
                &base,
                &head,
                ablation_json.as_deref(),
            )
            .map_err(|e| anyhow::anyhow!(e))?;
            if let Some(path) = out {
                std::fs::write(&path, &body)?;
            }
            println!("{body}");
            Ok(())
        }
        Commands::Doctor { repo, context_rot } => {
            let repo_abs = std::fs::canonicalize(&repo).unwrap_or(repo);
            let _ = context_rot;
            let report = vestige_mcp::tools::distribution::run_context_rot_doctor(&repo_abs);
            println!("{}", serde_json::to_string_pretty(&report)?);
            if report.total_concealed_unicode > 0 {
                std::process::exit(2);
            }
            Ok(())
        }
        Commands::Redteam => {
            let report = vestige_mcp::tools::distribution::run_unicode_redteam_suite();
            println!("{}", serde_json::to_string_pretty(&report)?);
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
            let repo_abs = repo.map(|r| std::fs::canonicalize(&r).unwrap_or(r));
            let rendered = if standard.eq_ignore_ascii_case("otel-genai") && !markdown {
                let spans = vestige_mcp::tools::distribution::export_otel_genai_spans_json(
                    &data_dir,
                    "vestige-control-plane",
                );
                serde_json::to_string_pretty(&spans)?
            } else {
                let std_kind = if standard.eq_ignore_ascii_case("soc2") {
                    vestige_mcp::tools::distribution::ComplianceStandard::Soc2
                } else if standard.eq_ignore_ascii_case("finra-4511")
                    || standard.eq_ignore_ascii_case("finra")
                {
                    vestige_mcp::tools::distribution::ComplianceStandard::Finra4511
                } else if standard.eq_ignore_ascii_case("otel-genai") {
                    vestige_mcp::tools::distribution::ComplianceStandard::OtelGenAi
                } else {
                    vestige_mcp::tools::distribution::ComplianceStandard::EuAiAct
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
            if let Some(path) = out {
                std::fs::write(&path, &rendered)?;
            }
            println!("{rendered}");
            Ok(())
        }
        Commands::AuditShadow { root } => {
            let root_abs = std::fs::canonicalize(&root).unwrap_or(root);
            let report = vestige_mcp::tools::distribution::run_shadow_ai_audit(&root_abs);
            println!("{}", serde_json::to_string_pretty(&report)?);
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
            let data_dir = cli_data_dir()?;
            let repo_abs = repo.map(|r| std::fs::canonicalize(&r).unwrap_or(r));
            let report = vestige_mcp::tools::distribution::run_clean_uninstall(
                &data_dir,
                repo_abs.as_deref(),
                dry_run,
            )
            .map_err(|e| anyhow::anyhow!(e))?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())
        }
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
            if let Some(path) = out {
                std::fs::write(&path, &rendered)?;
            }
            println!("{rendered}");
            if report.passed < report.total {
                std::process::exit(1);
            }
            Ok(())
        }
        Commands::Demo { json } => {
            let report = vestige_mcp::tools::viral_cli::run_demo();
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "{}",
                    vestige_mcp::tools::viral_cli::render_demo_ascii(&report)
                );
            }
            Ok(())
        }
        Commands::DiffMind {
            since,
            markdown,
            json,
        } => {
            let storage = open_storage()?;
            let report = vestige_mcp::tools::viral_cli::run_diff_mind(storage.as_ref(), since)
                .map_err(|e| anyhow::anyhow!(e))?;
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "{}",
                    vestige_mcp::tools::viral_cli::render_diff_mind_text(&report, markdown)
                );
            }
            Ok(())
        }
        Commands::Vaccine {
            repo,
            commits,
            inject,
            markdown,
            json,
        } => {
            let repo_abs = std::fs::canonicalize(&repo).unwrap_or(repo);
            let maybe_storage = if inject { Some(open_storage()?) } else { None };
            let report = vestige_mcp::tools::viral_cli::run_vaccine(
                &repo_abs,
                commits,
                inject,
                maybe_storage.as_deref(),
            )
            .map_err(|e| anyhow::anyhow!(e))?;
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "{}",
                    vestige_mcp::tools::viral_cli::render_vaccine_text(&report, markdown)
                );
            }
            Ok(())
        }
        Commands::Replay {
            algo,
            compare,
            json,
        } => {
            let report = vestige_mcp::tools::viral_cli::run_replay(algo, compare)
                .map_err(|e| anyhow::anyhow!(e))?;
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "{}",
                    vestige_mcp::tools::viral_cli::render_replay_text(&report)
                );
            }
            Ok(())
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
    match (os, arch) {
        ("macos", "aarch64") => Ok(ReleaseAsset {
            target: "aarch64-apple-darwin",
            archive_ext: "tar.gz",
            binary_suffix: "",
        }),
        ("macos", "x86_64") => Ok(ReleaseAsset {
            target: "x86_64-apple-darwin",
            archive_ext: "tar.gz",
            binary_suffix: "",
        }),
        ("linux", "x86_64") => Ok(ReleaseAsset {
            target: "x86_64-unknown-linux-gnu",
            archive_ext: "tar.gz",
            binary_suffix: "",
        }),
        ("linux", "aarch64") => Ok(ReleaseAsset {
            target: "aarch64-unknown-linux-gnu",
            archive_ext: "tar.gz",
            binary_suffix: "",
        }),
        ("windows", "x86_64") => Ok(ReleaseAsset {
            target: "x86_64-pc-windows-msvc",
            archive_ext: "zip",
            binary_suffix: ".exe",
        }),
        _ => anyhow::bail!(
            "unsupported platform for vestige update: {os}-{arch}. Download manually from https://github.com/samvallad33/vestige/releases"
        ),
    }
}

fn current_release_asset() -> anyhow::Result<ReleaseAsset> {
    release_asset_for(env::consts::OS, env::consts::ARCH)
}

fn release_download_url(asset: ReleaseAsset, version: Option<&str>) -> String {
    let archive_name = format!("vestige-mcp-{}.{}", asset.target, asset.archive_ext);
    match version {
        Some(version) => {
            let tag = normalize_release_tag(version);
            format!("https://github.com/samvallad33/vestige/releases/download/{tag}/{archive_name}")
        }
        None => format!(
            "https://github.com/samvallad33/vestige/releases/latest/download/{archive_name}"
        ),
    }
}

fn normalize_release_tag(version: &str) -> String {
    if version.starts_with('v') {
        version.to_string()
    } else {
        format!("v{version}")
    }
}

fn source_archive_url(tag: &str) -> String {
    format!("https://github.com/samvallad33/vestige/archive/refs/tags/{tag}.tar.gz")
}

fn download_file(url: &str, output: &Path, action: &str) -> anyhow::Result<()> {
    run_command(
        Command::new("curl")
            .arg("-fsSL")
            .arg("-A")
            .arg("vestige-cli")
            .arg(url)
            .arg("-o")
            .arg(output),
        action,
    )
}

fn parse_sha256(text: &str) -> anyhow::Result<String> {
    let hash = text
        .split_whitespace()
        .next()
        .ok_or_else(|| anyhow::anyhow!("checksum file is empty"))?
        .to_ascii_lowercase();
    if hash.len() != 64 || !hash.chars().all(|ch| ch.is_ascii_hexdigit()) {
        anyhow::bail!("checksum file does not contain a valid SHA-256 hash");
    }
    Ok(hash)
}

/// The SHA-256 of a file, computed in process (the same digest `vestige prove`
/// freezes into its protocol).
fn compute_sha256(path: &Path) -> anyhow::Result<String> {
    let bytes = fs::read(path).with_context(|| format!("failed to read {}", path.display()))?;
    Ok(vestige_mcp::walk_verify::json::sha256_hex(&bytes))
}

fn verify_release_checksum(archive_path: &Path, checksum_path: &Path) -> anyhow::Result<()> {
    let expected = parse_sha256(&fs::read_to_string(checksum_path).with_context(|| {
        format!(
            "failed to read release checksum file {}",
            checksum_path.display()
        )
    })?)?;
    let actual = compute_sha256(archive_path)?;
    if actual != expected {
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
    let file = fs::File::open(&metadata_path)?;
    let metadata: serde_json::Value =
        serde_json::from_reader(file).context("failed to parse latest Vestige release metadata")?;
    metadata
        .get("tag_name")
        .and_then(|tag| tag.as_str())
        .map(std::string::ToString::to_string)
        .ok_or_else(|| anyhow::anyhow!("latest Vestige release metadata did not include tag_name"))
}

fn release_tag_for_source(version: Option<&str>) -> anyhow::Result<String> {
    match version {
        Some(version) => Ok(normalize_release_tag(version)),
        None => latest_release_tag(),
    }
}

fn find_sandwich_source_root(root: &Path) -> Option<PathBuf> {
    if root.join("hooks").is_dir() && root.join("agents").is_dir() {
        return Some(root.to_path_buf());
    }

    let entries = fs::read_dir(root).ok()?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() && path.join("hooks").is_dir() && path.join("agents").is_dir() {
            return Some(path);
        }
    }

    None
}

fn download_sandwich_source(version: Option<&str>, output_dir: &Path) -> anyhow::Result<PathBuf> {
    let tag = release_tag_for_source(version)?;
    let archive_path = output_dir.join(format!("vestige-source-{tag}.tar.gz"));
    let url = source_archive_url(&tag);

    println!("{}: {}", "Sandwich source".white().bold(), tag);
    download_file(&url, &archive_path, "downloading Vestige source archive")?;
    extract_source_archive(&archive_path, output_dir)?;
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
    is_vestige_hook_command(command) || vestige_mcp::capsule::is_capsule_command(command)
}

fn is_vestige_hook_command(command: &str) -> bool {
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
}

fn scrub_vestige_hooks(settings: &mut serde_json::Value) {
    let Some(hooks) = settings
        .get_mut("hooks")
        .and_then(|hooks| hooks.as_object_mut())
    else {
        return;
    };

    for event_name in [
        "UserPromptSubmit",
        "Stop",
        "SessionStart",
        "PreCompact",
        "PostCompact",
    ] {
        let Some(groups) = hooks
            .get_mut(event_name)
            .and_then(|groups| groups.as_array_mut())
        else {
            continue;
        };

        for group in groups.iter_mut() {
            if let Some(commands) = group
                .get_mut("hooks")
                .and_then(|hooks| hooks.as_array_mut())
            {
                commands.retain(|hook| {
                    !hook
                        .get("command")
                        .and_then(|command| command.as_str())
                        .is_some_and(is_scrubbed_hook_command)
                });
            }
        }

        groups.retain(|group| {
            group
                .get("hooks")
                .and_then(|hooks| hooks.as_array())
                .is_some_and(|hooks| !hooks.is_empty())
        });
    }

    hooks.retain(|_, value| match value {
        serde_json::Value::Array(items) => !items.is_empty(),
        serde_json::Value::Object(items) => !items.is_empty(),
        serde_json::Value::Null => false,
        _ => true,
    });

    if hooks.is_empty()
        && let Some(root) = settings.as_object_mut()
    {
        root.remove("hooks");
    }
}

fn merge_json(base: &mut serde_json::Value, overlay: serde_json::Value) {
    match (base, overlay) {
        (serde_json::Value::Object(base), serde_json::Value::Object(overlay)) => {
            for (key, value) in overlay {
                match base.get_mut(&key) {
                    Some(existing) => merge_json(existing, value),
                    None => {
                        base.insert(key, value);
                    }
                }
            }
        }
        (base, overlay) => *base = overlay,
    }
}

fn append_hook_fragment(
    settings: &mut serde_json::Value,
    fragment_path: &Path,
) -> anyhow::Result<()> {
    let file = fs::File::open(fragment_path)
        .with_context(|| format!("failed to open {}", fragment_path.display()))?;
    let mut fragment: serde_json::Value = serde_json::from_reader(file)
        .with_context(|| format!("failed to parse {}", fragment_path.display()))?;
    if let Some(frag_hooks) = fragment
        .as_object_mut()
        .and_then(|root| root.remove("hooks"))
        .and_then(|v| match v {
            serde_json::Value::Object(map) => Some(map),
            _ => None,
        })
    {
        if !settings.is_object() {
            *settings = serde_json::json!({});
        }
        let Some(settings_root) = settings.as_object_mut() else {
            anyhow::bail!("settings root must be a JSON object");
        };
        let hooks_val = settings_root
            .entry("hooks")
            .or_insert_with(|| serde_json::json!({}));
        if !hooks_val.is_object() {
            *hooks_val = serde_json::json!({});
        }
        let Some(hooks_obj) = hooks_val.as_object_mut() else {
            anyhow::bail!("hooks must be a JSON object");
        };
        for (event_name, incoming) in frag_hooks {
            if let serde_json::Value::Array(groups) = incoming {
                let target = hooks_obj
                    .entry(event_name)
                    .or_insert_with(|| serde_json::json!([]));
                if !target.is_array() {
                    *target = serde_json::json!([]);
                }
                let Some(arr) = target.as_array_mut() else {
                    continue;
                };
                for group in groups {
                    if !arr.contains(&group) {
                        arr.push(group);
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
    #[cfg(not(unix))]
    let _ = mode;
    fs::create_dir_all(destination_dir)?;
    let mut copied = 0;
    let mut skipped = 0;

    for entry in fs::read_dir(source_dir)
        .with_context(|| format!("failed to read {}", source_dir.display()))?
    {
        let entry = entry?;
        let source = entry.path();
        if !source.is_file() {
            continue;
        }

        let extension = source
            .extension()
            .and_then(|ext| ext.to_str())
            .unwrap_or("");
        if !allowed_extensions.contains(&extension) {
            continue;
        }

        let Some(file_name) = source.file_name() else {
            continue;
        };
        if file_name.to_string_lossy() == "load-all-memory.sh" && !options.include_memory_loader {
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

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = fs::metadata(&destination)?.permissions();
            perms.set_mode(mode);
            fs::set_permissions(&destination, perms)?;
        }

        copied += 1;
    }

    Ok((copied, skipped))
}

fn quote_shell_env(value: &str) -> String {
    format!("'{}'", value.replace('\'', "'\\''"))
}

fn write_sanhedrin_env(
    hooks_dir: &Path,
    endpoint: &str,
    model: &str,
    dashboard_port: &str,
) -> anyhow::Result<()> {
    let env_path = hooks_dir.join("vestige-sanhedrin.env");
    let contents = format!(
        "VESTIGE_SANHEDRIN_ENABLED=1\nVESTIGE_SANHEDRIN_ENDPOINT={}\nVESTIGE_SANHEDRIN_MODEL={}\nVESTIGE_DASHBOARD_PORT={}\nVESTIGE_SANHEDRIN_CLAIM_MODE=1\nVESTIGE_SANHEDRIN_OUTPUT=json\n",
        quote_shell_env(endpoint),
        quote_shell_env(model),
        quote_shell_env(dashboard_port)
    );
    fs::write(&env_path, contents)?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = fs::metadata(&env_path)?.permissions();
        perms.set_mode(0o600);
        fs::set_permissions(&env_path, perms)?;
    }

    println!("{}: {}", "Sanhedrin env".white().bold(), env_path.display());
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
    // XML-escape interpolated values: this plist is XML, and an unescaped model
    // string containing &, <, >, " or ' would corrupt the plist (or inject
    // elements). Escape before substitution.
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
    println!("{}: {}", "launchd".white().bold(), plist.display());
    Ok(())
}

fn remove_legacy_launchd_job(home: &Path) {
    if env::consts::OS != "macos" {
        return;
    }

    let plist = home
        .join("Library")
        .join("LaunchAgents")
        .join("com.vestige.mlx-server.plist");
    if plist.exists() {
        let _ = Command::new("launchctl").arg("unload").arg(&plist).status();
        if fs::remove_file(&plist).is_ok() {
            println!(
                "{}: removed old Sanhedrin launchd job",
                "launchd".white().bold()
            );
        }
    }
}

/// Load the Claude Code settings file for a merge. A missing or blank file is an
/// empty object; a file that is not a JSON object is an error and is never
/// replaced.
fn read_settings_for_update(settings_path: &Path) -> anyhow::Result<serde_json::Value> {
    let raw = match fs::read_to_string(settings_path) {
        Ok(raw) => raw,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Ok(serde_json::json!({}));
        }
        Err(err) => {
            return Err(err).with_context(|| format!("failed to read {}", settings_path.display()));
        }
    };
    if raw.trim().is_empty() {
        return Ok(serde_json::json!({}));
    }
    let settings: serde_json::Value = serde_json::from_str(&raw).with_context(|| {
        format!(
            "{} is not valid JSON; fix or move it and re-run (it was left unchanged)",
            settings_path.display()
        )
    })?;
    if !settings.is_object() {
        anyhow::bail!(
            "{} does not hold a JSON object; fix or move it and re-run (it was left unchanged)",
            settings_path.display()
        );
    }
    Ok(settings)
}

/// Copy the current settings file aside before it is rewritten. The first
/// backup ever taken is kept as-is; a second backup is refreshed on every run.
fn backup_settings_before_rewrite(claude_dir: &Path, settings_path: &Path) -> anyhow::Result<()> {
    if !settings_path.exists() {
        return Ok(());
    }
    let first = claude_dir.join("settings.json.bak.pre-sandwich");
    let latest = claude_dir.join("settings.json.bak.last-sandwich");
    let mut targets = vec![latest];
    if !first.exists() {
        targets.push(first);
    }
    for target in targets {
        fs::copy(settings_path, &target)
            .with_context(|| format!("failed to back up to {}", target.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = fs::metadata(&target)?.permissions();
            perms.set_mode(0o600);
            fs::set_permissions(&target, perms)?;
        }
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

    if !source_root.join("hooks").is_dir() || !source_root.join("agents").is_dir() {
        anyhow::bail!(
            "Cognitive Sandwich source missing hooks/ or agents/: {}",
            source_root.display()
        );
    }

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

    // Read the settings first: an unreadable or unparseable file stops the
    // install before anything on disk has changed.
    let mut settings = read_settings_for_update(&settings_path)?;

    fs::create_dir_all(&claude_dir)?;
    let (hooks_copied, hooks_skipped) = copy_companion_files(
        &source_root.join("hooks"),
        &hooks_dir,
        &["sh", "py"],
        0o755,
        options,
    )?;
    let (json_copied, json_skipped) = copy_companion_files(
        &source_root.join("hooks"),
        &hooks_dir,
        &["json"],
        0o644,
        options,
    )?;
    let (agents_copied, agents_skipped) = copy_companion_files(
        &source_root.join("agents"),
        &agents_dir,
        &["md"],
        0o644,
        options,
    )?;

    println!(
        "{}: {} installed, {} skipped",
        "Hooks".white().bold(),
        hooks_copied + json_copied,
        hooks_skipped + json_skipped
    );
    println!(
        "{}: {} installed, {} skipped",
        "Agents".white().bold(),
        agents_copied,
        agents_skipped
    );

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
                "Sanhedrin enabled without a verifier model; it will fail open until VESTIGE_SANHEDRIN_ENDPOINT and VESTIGE_SANHEDRIN_MODEL are set."
                    .yellow()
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
            &source_root
                .join("hooks")
                .join("settings.preflight.fragment.json"),
        )?;
    }
    if enable_sanhedrin {
        append_hook_fragment(
            &mut settings,
            &source_root
                .join("hooks")
                .join("settings.sanhedrin.fragment.json"),
        )?;
    }
    if options.enable_capsule {
        let fragment = vestige_mcp::capsule::load_fragment(
            &source_root
                .join("hooks")
                .join("settings.capsule.fragment.json"),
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
        println!(
            "{}: enabled optional layer(s): {}",
            "Settings".white().bold(),
            layers.join(", ")
        );
    } else {
        println!(
            "{}: no Vestige Claude Code hooks enabled by default",
            "Settings".white().bold()
        );
    }

    Ok(())
}

fn run_sandwich_install(
    version: Option<&str>,
    options: &SandwichInstallOptions,
) -> anyhow::Result<()> {
    println!(
        "{}",
        "=== Vestige Cognitive Sandwich Install ===".cyan().bold()
    );
    println!();

    if let Some(source_root) = &options.src {
        install_sandwich_from_source(source_root, options)?;
    } else {
        let temp_dir = UpdateTempDir::create()?;
        let source_root = download_sandwich_source(version, &temp_dir.path)?;
        install_sandwich_from_source(&source_root, options)?;
    }

    println!();
    let optional_layers_enabled = options.enable_preflight
        || options.enable_sandwich
        || options.enable_sanhedrin
        || options.with_launchd
        || options.enable_capsule;
    let message = if optional_layers_enabled {
        "Cognitive Sandwich files updated. Restart Claude Code to use enabled optional hooks."
    } else {
        "Cognitive Sandwich files updated. No hooks enabled; no automatic model calls."
    };
    println!("{}", message.green().bold());
    Ok(())
}

fn run_command(command: &mut Command, action: &str) -> anyhow::Result<()> {
    let status = command
        .status()
        .with_context(|| format!("failed to start {action}"))?;
    if !status.success() {
        anyhow::bail!("{action} failed with status {status}");
    }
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
    if !output.status.success() {
        anyhow::bail!("{} failed with status {}", action, output.status);
    }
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
    let listing = match archive_ext {
        "tar.gz" => command_output(
            Command::new("tar").arg("-tzf").arg(archive_path),
            "listing Vestige archive with tar",
        )?,
        "zip" => {
            let script = format!(
                "Add-Type -AssemblyName System.IO.Compression.FileSystem; \
                 $zip = [System.IO.Compression.ZipFile]::OpenRead({}); \
                 try {{ $zip.Entries | ForEach-Object {{ $_.FullName }} }} finally {{ $zip.Dispose() }}",
                powershell_quote(archive_path)
            );
            command_output(
                Command::new("powershell")
                    .arg("-NoProfile")
                    .arg("-Command")
                    .arg(script),
                "listing Vestige archive with PowerShell",
            )?
        }
        other => anyhow::bail!("unsupported release archive extension: {other}"),
    };
    Ok(listing)
}

fn validate_archive_safety(archive_path: &Path, archive_ext: &str) -> anyhow::Result<()> {
    let listing = archive_listing(archive_path, archive_ext)?;
    for entry in listing.lines().filter(|line| !line.trim().is_empty()) {
        normalize_archive_entry(entry)?;
    }
    Ok(())
}

fn validate_archive_entries(
    archive_path: &Path,
    archive_ext: &str,
    expected_members: &[String],
) -> anyhow::Result<()> {
    let listing = archive_listing(archive_path, archive_ext)?;

    let expected: HashSet<&str> = expected_members.iter().map(String::as_str).collect();
    for entry in listing.lines().filter(|line| !line.trim().is_empty()) {
        let normalized = normalize_archive_entry(entry)?;
        if !expected.contains(normalized.as_str()) {
            anyhow::bail!("release archive contains unexpected entry: {entry}");
        }
    }
    Ok(())
}

fn extract_source_archive(archive_path: &Path, output_dir: &Path) -> anyhow::Result<()> {
    validate_archive_safety(archive_path, "tar.gz")?;
    run_command(
        Command::new("tar")
            .arg("-xzf")
            .arg(archive_path)
            .arg("-C")
            .arg(output_dir),
        "extracting Vestige source archive with tar",
    )
}

fn extract_archive(
    archive_path: &Path,
    output_dir: &Path,
    archive_ext: &str,
    expected_members: &[String],
) -> anyhow::Result<()> {
    validate_archive_entries(archive_path, archive_ext, expected_members)?;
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
                .arg("-NoProfile")
                .arg("-Command")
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
        ".{}.vestige-update-{}",
        file_name,
        std::process::id()
    ));

    fs::copy(source, &temp_destination).with_context(|| {
        format!(
            "failed to stage {} for install at {}",
            source.display(),
            temp_destination.display()
        )
    })?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = fs::metadata(&temp_destination)?.permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&temp_destination, perms)?;
    }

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
    })?;

    Ok(())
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
    println!("{}", "=== Vestige Update ===".cyan().bold());
    println!();

    let asset = current_release_asset()?;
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

    println!(
        "{}: {}",
        "Current version".white().bold(),
        env!("CARGO_PKG_VERSION")
    );
    println!(
        "{}: {}",
        "Release".white().bold(),
        version.as_deref().unwrap_or("latest")
    );
    println!("{}: {}", "Target".white().bold(), asset.target);
    println!(
        "{}: {}",
        "Install dir".white().bold(),
        install_dir.display()
    );
    println!("{}: {}", "Download".white().bold(), url);

    if dry_run {
        println!();
        println!("{}", "Dry run: no files changed.".yellow().bold());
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

    println!();
    println!("{}", "Downloading release archive...".cyan());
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
    let expected_members = binaries
        .iter()
        .map(|binary| format!("{}{}", binary, asset.binary_suffix))
        .collect::<Vec<_>>();

    println!("{}", "Extracting release archive...".cyan());
    extract_archive(
        &archive_path,
        &temp_dir.path,
        asset.archive_ext,
        &expected_members,
    )?;

    for binary in binaries {
        let filename = format!("{}{}", binary, asset.binary_suffix);
        let source = temp_dir.path.join(&filename);
        if !source.exists() {
            anyhow::bail!("release archive is missing expected binary: {filename}");
        }

        let destination = install_dir.join(&filename);
        println!("  {} {}", "install".dimmed(), destination.display());
        replace_binary(&source, &destination)?;
    }

    println!();
    let installed_mcp = install_dir.join(format!("vestige-mcp{}", asset.binary_suffix));
    if let Ok(output) = Command::new(&installed_mcp).arg("--version").output()
        && output.status.success()
    {
        let version = String::from_utf8_lossy(&output.stdout).trim().to_string();
        if !version.is_empty() {
            println!("{}: {}", "Installed".white().bold(), version.green());
        }
    }

    println!(
        "{}",
        "Binary update complete. Restart your MCP client to pick up the new binary."
            .green()
            .bold()
    );

    if sandwich_companion && !no_sandwich {
        println!();
        println!(
            "{}",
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
            "Skipped Cognitive Sandwich companion update (default). Pass --sandwich-companion to refresh Claude Code companion files."
                .yellow()
        );
    }

    Ok(())
}

/// Run stats command
fn run_stats(show_tagging: bool, show_states: bool) -> anyhow::Result<()> {
    let storage = open_storage()?;
    let stats = storage.get_stats()?;

    println!("{}", "=== Vestige Memory Statistics ===".cyan().bold());
    println!();

    // Basic stats
    println!("{}: {}", "Total Memories".white().bold(), stats.total_nodes);
    println!(
        "{}: {}",
        "Due for Review".white().bold(),
        stats.nodes_due_for_review
    );
    println!(
        "{}: {:.1}%",
        "Average Retention".white().bold(),
        stats.average_retention * 100.0
    );
    println!(
        "{}: {:.2}",
        "Average Storage Strength".white().bold(),
        stats.average_storage_strength
    );
    println!(
        "{}: {:.2}",
        "Average Retrieval Strength".white().bold(),
        stats.average_retrieval_strength
    );
    println!(
        "{}: {}",
        "With Embeddings".white().bold(),
        stats.nodes_with_embeddings
    );

    if let Some(model) = &stats.active_embedding_model {
        println!("{}: {}", "Active Embedding Model".white().bold(), model);
    }

    if let Some(model) = &stats.embedding_model {
        println!("{}: {}", "Stored Embedding Model".white().bold(), model);
    }

    if stats.nodes_with_mismatched_embeddings > 0 {
        println!(
            "{}: {}",
            "Mismatched Embeddings".white().bold(),
            stats.nodes_with_mismatched_embeddings
        );
    }

    if let Some(oldest) = stats.oldest_memory {
        println!(
            "{}: {}",
            "Oldest Memory".white().bold(),
            oldest.format("%Y-%m-%d %H:%M:%S")
        );
    }
    if let Some(newest) = stats.newest_memory {
        println!(
            "{}: {}",
            "Newest Memory".white().bold(),
            newest.format("%Y-%m-%d %H:%M:%S")
        );
    }

    // Embedding coverage
    #[allow(
        clippy::cast_precision_loss,
        reason = "node counts fit comfortably within f64 52-bit mantissa"
    )]
    let embedding_coverage = if stats.total_nodes > 0 {
        (stats.nodes_with_active_embeddings as f64 / stats.total_nodes as f64) * 100.0
    } else {
        0.0
    };
    println!(
        "{}: {:.1}%",
        "Active Embedding Coverage".white().bold(),
        embedding_coverage
    );

    // Tagging distribution (retention levels)
    if show_tagging {
        println!();
        println!("{}", "=== Retention Distribution ===".yellow().bold());

        // Every memory, not the first page: a sample would misstate the
        // distribution on a store of thousands.
        let memories = fetch_all_nodes(&storage)?;
        let total = memories.len();

        if total > 0 {
            let high = memories
                .iter()
                .filter(|m| m.retention_strength >= 0.7)
                .count();
            let medium = memories
                .iter()
                .filter(|m| m.retention_strength >= 0.4 && m.retention_strength < 0.7)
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

    // State distribution
    if show_states {
        println!();
        println!(
            "{}",
            "=== Cognitive State Distribution ===".magenta().bold()
        );

        // Every memory, not the first page: a sample would misstate the
        // distribution on a store of thousands.
        let memories = fetch_all_nodes(&storage)?;
        let total = memories.len();

        if total > 0 {
            let (active, dormant, silent, unavailable) = compute_state_distribution(&memories);

            print_distribution_bar("Active", active, total, "green");
            print_distribution_bar("Dormant", dormant, total, "yellow");
            print_distribution_bar("Silent", silent, total, "red");
            print_distribution_bar("Unavailable", unavailable, total, "magenta");

            println!();
            println!("{}", "State Thresholds:".dimmed());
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

/// Compute cognitive state distribution for memories
fn compute_state_distribution(
    memories: &[vestige_core::KnowledgeNode],
) -> (usize, usize, usize, usize) {
    let mut active = 0;
    let mut dormant = 0;
    let mut silent = 0;
    let mut unavailable = 0;

    for memory in memories {
        // Accessibility = 0.5*retention + 0.3*retrieval + 0.2*storage
        let accessibility = memory.retention_strength * 0.5
            + memory.retrieval_strength * 0.3
            + memory.storage_strength * 0.2;

        if accessibility >= 0.7 {
            active += 1;
        } else if accessibility >= 0.4 {
            dormant += 1;
        } else if accessibility >= 0.1 {
            silent += 1;
        } else {
            unavailable += 1;
        }
    }

    (active, dormant, silent, unavailable)
}

/// Print a distribution bar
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

    let bar_width: usize = 30;
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "percentage is clamped to [0, 100] and bar_width is 30"
    )]
    let filled = ((percentage.clamp(0.0, 100.0) / 100.0) * bar_width as f64) as usize;
    let empty = bar_width.saturating_sub(filled);

    let bar = format!("{}{}", "#".repeat(filled), "-".repeat(empty));
    let colored_bar = match color {
        "green" => bar.green(),
        "yellow" => bar.yellow(),
        "red" => bar.red(),
        "magenta" => bar.magenta(),
        _ => bar.white(),
    };

    println!("  {label:15} [{colored_bar:30}] {count:>4} ({percentage:>5.1}%)");
}

/// Run health check
fn run_health() -> anyhow::Result<()> {
    let storage = open_storage()?;
    let stats = storage.get_stats()?;
    // A Strata log has no embeddings, no keyword search and a no-op
    // consolidation in 4.0, so none of the v3 embedding or consolidation
    // advice applies to it.
    let strata = is_strata(&storage);

    println!("{}", "=== Vestige Health Check ===".cyan().bold());
    println!();

    // Determine health status
    let (status, status_color) = if stats.total_nodes == 0 {
        ("EMPTY", "white")
    } else if stats.average_retention < 0.3 {
        ("CRITICAL", "red")
    } else if stats.average_retention < 0.5 {
        ("DEGRADED", "yellow")
    } else {
        ("HEALTHY", "green")
    };

    let colored_status = match status_color {
        "green" => status.green().bold(),
        "yellow" => status.yellow().bold(),
        "red" => status.red().bold(),
        _ => status.white().bold(),
    };

    println!("{}: {}", "Status".white().bold(), colored_status);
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

    // Embedding coverage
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
            "{}: {:.1}%",
            "Active Embedding Coverage".white(),
            embedding_coverage
        );
        // w1b: the embedding runtime was removed; keyword search is the only
        // engine. Saying anything else here would read as a store-health
        // verdict (issue #191) when it is a statement about the build.
        println!(
            "{}: {}",
            "Embedding Service".white(),
            "removed from this build (keyword search only)".yellow()
        );
    }

    // Warnings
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

    // Embedding warnings describe a SQLite store; a Strata log never has
    // vectors to cover.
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
        println!();
        println!("{}", "Warnings:".yellow().bold());
        for warning in &warnings {
            println!("  {} {}", "!".yellow().bold(), warning.yellow());
        }
    }

    // Recommendations
    let mut recommendations = Vec::new();

    if status == "CRITICAL" {
        recommendations
            .push("CRITICAL: Many memories have very low retention. Review important memories.");
    }

    if stats.nodes_due_for_review > 5 {
        recommendations.push("Review due memories to strengthen retention.");
    }

    // Consolidation is a no-op on a Strata log in 4.0, so recommending it
    // there would promise work that does not happen.
    if !strata && stats.nodes_with_active_embeddings < stats.total_nodes {
        recommendations
            .push("Run 'vestige consolidate' to generate active-model embeddings for better semantic search.");
    }

    if !strata && stats.total_nodes > 100 && stats.average_retention < 0.7 {
        recommendations.push("Consider running periodic consolidation to maintain memory health.");
    }

    if recommendations.is_empty() && status == "HEALTHY" {
        recommendations.push("Memory system is healthy!");
    }

    println!();
    println!("{}", "Recommendations:".cyan().bold());
    for rec in &recommendations {
        let icon = if rec.starts_with("CRITICAL") {
            "!".red().bold()
        } else {
            ">".cyan()
        };
        let text = if rec.starts_with("CRITICAL") {
            rec.red()
        } else {
            rec.to_string()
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
    println!("{}", serde_json::to_string_pretty(&view)?);
    Ok(())
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
fn run_coach(replay: Vec<PathBuf>) -> anyhow::Result<()> {
    let view = vestige_mcp::tools::reflex::coach_replay_jsonl(&replay);
    println!("{}", serde_json::to_string_pretty(&view)?);
    Ok(())
}

/// Data directory for this invocation (`--data-dir`, then `VESTIGE_DATA_DIR`,
/// then the platform directory). The Strata log lives here. `vestige.db` is
/// only the v3 file we refuse to open.
fn cli_data_dir() -> anyhow::Result<PathBuf> {
    if let Some(path) = CLI_DATA_DIR.get() {
        return Ok(path.clone());
    }
    if let Some(value) = std::env::var_os("VESTIGE_DATA_DIR")
        && !value.is_empty()
    {
        return Ok(expand_tilde(PathBuf::from(value)));
    }
    vestige_core::data_dir::default_data_dir()
        .ok_or_else(|| anyhow::anyhow!("Could not determine project directories"))
}

fn expand_tilde(path: PathBuf) -> PathBuf {
    let rest = {
        let mut components = path.components();
        match components.next() {
            Some(std::path::Component::Normal(first)) if first == "~" => {
                Some(components.as_path().to_path_buf())
            }
            _ => None,
        }
    };
    match rest {
        Some(rest) => home_dir().map(|h| h.join(rest)).unwrap_or(path),
        None => path,
    }
}

/// The v3 SQLite file that would have lived in the data directory.
fn cli_db_path() -> anyhow::Result<PathBuf> {
    Ok(cli_data_dir()?.join("vestige.db"))
}

/// Import a v3 `vestige.db` by running `vestige-upgrade`. The file is not opened.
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

    let resume_checkpoint = match resume {
        Some(p) => Some(
            strata::import::ImportCheckpoint::load_from_file(&p)
                .with_context(|| format!("failed to load checkpoint {}", p.display()))?,
        ),
        None => None,
    };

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
        let storage = open_storage()?;
        for frame in &out.frames {
            if frame.quarantined.is_some() {
                let _ = vestige_mcp::provenance_log::quarantine(storage.as_ref(), &frame.text);
                continue;
            }
            let mut tags = vec![
                format!("import:{}", out.receipt.connector_slug),
                format!("source_id:{}", frame.source_id),
            ];
            if let Some(commit) = &frame.commit_anchor {
                tags.push(format!("commit:{commit}"));
            }
            let mut env = SourceEnvelope::default();
            env.source_system = Some(out.receipt.connector_slug.clone());
            env.source_id = Some(frame.source_id.clone());
            env.source_project = Some(collection.clone());
            env.content_hash = Some(frame.frame_hash.clone());
            env.synced_at = Some(Utc::now());
            storage.ingest(IngestInput {
                content: frame.text.clone(),
                node_type: "fact".to_string(),
                source: Some(frame.writer_id.clone()),
                tags,
                source_envelope: Some(env),
                ..Default::default()
            })?;
        }
    }

    println!("{}", serde_json::to_string_pretty(&out.receipt)?);
    Ok(())
}

fn run_upgrade(dry_run: bool) -> anyhow::Result<()> {
    let source = cli_db_path()?;
    if !vestige_mcp::v3_launch::db_present(&source) {
        anyhow::bail!("no store at {} (nothing to upgrade)", source.display());
    }
    // The v3 file stays after a successful upgrade. Once the Strata log is
    // published it is the live store and vestige-upgrade is not run again,
    // so neither mode may report an import.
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

/// Run consolidation cycle
fn run_consolidate() -> anyhow::Result<()> {
    println!("{}", "=== Vestige Consolidation ===".cyan().bold());
    println!();

    let storage = open_storage()?;
    if is_strata(&storage) {
        println!(
            "{}",
            "Strata log: consolidation is a no-op in Vestige 4.0. No decay, promotion, pruning, dedup or embedding pass runs on the log, so nothing was changed."
                .yellow()
        );
        return Ok(());
    }

    println!("Running memory consolidation cycle...");
    println!();
    let result = storage.run_consolidation()?;

    println!(
        "{}: {}",
        "Nodes Processed".white().bold(),
        result.nodes_processed
    );
    println!(
        "{}: {}",
        "Nodes Promoted".white().bold(),
        result.nodes_promoted
    );
    println!("{}: {}", "Nodes Pruned".white().bold(), result.nodes_pruned);
    println!(
        "{}: {}",
        "Duplicates Merged".white().bold(),
        result.duplicates_merged
    );
    println!(
        "{}: {}",
        "Decay Applied".white().bold(),
        result.decay_applied
    );
    println!(
        "{}: {}",
        "Embeddings Generated".white().bold(),
        result.embeddings_generated
    );
    println!("{}: {}ms", "Duration".white().bold(), result.duration_ms);
    if result.embeddings_generated == 0 {
        // w1b: the embedding runtime was removed; there are no vectors to generate.
        println!(
            "  {}",
            "(this build has no embedding runtime, so there are no vectors to generate)".yellow()
        );
    }

    println!();
    println!(
        "{}",
        format!(
            "Consolidation complete: {} nodes processed, {} embeddings generated in {}ms",
            result.nodes_processed, result.embeddings_generated, result.duration_ms
        )
        .green()
    );

    Ok(())
}

/// Run restore from backup
#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
fn run_restore(backup_path: PathBuf) -> anyhow::Result<()> {
    println!("{}", "=== Vestige Restore ===".cyan().bold());
    println!();
    println!("Loading backup from: {}", backup_path.display());

    // A Strata backup (`vestige backup`) is a directory. Restoring one means
    // replacing the live log while Vestige is stopped, which this command
    // must not do behind a running server.
    let meta = std::fs::metadata(&backup_path)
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

    // Read and parse backup
    let backup_bytes = std::fs::read(&backup_path)?;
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
        println!("{}: {}", "Format".white().bold(), archive.archive_format);
        println!("{}: {}", "Schema".white().bold(), archive.schema_version);
        println!("{}: {}", "Tables".white().bold(), archive.tables.len());
        println!("{}: {}", "Rows".white().bold(), archive.total_rows());
        println!();

        let report = storage.import_portable_archive(&archive, PortableImportMode::EmptyOnly)?;

        println!(
            "{}: {}",
            "Tables imported".white().bold(),
            report.tables_imported
        );
        println!(
            "{}: {}",
            "Rows imported".white().bold(),
            report.rows_imported
        );
        println!(
            "{}: {}",
            "Tables skipped".white().bold(),
            report.tables_skipped
        );
        println!("{}: {}", "FTS rebuilt".white().bold(), report.fts_rebuilt);
        println!();
        println!("{}", "Portable restore complete.".green().bold());
        return Ok(());
    }

    #[allow(
        clippy::items_after_statements,
        reason = "local deserialization helper scoped to restore"
    )]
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
        node_type: Option<String>,
        tags: Option<Vec<String>>,
        source: Option<String>,
        /// The scope `vestige export` recorded. Absent in files written
        /// before 4.1.2, which restore into the default scope.
        scope: Option<String>,
    }

    let memories = if let Ok(wrapper) = serde_json::from_str::<Vec<BackupWrapper>>(&backup_content)
    {
        let first = wrapper.first().context("backup wrapper is empty")?;
        let recall_result: RecallResult = serde_json::from_str(&first.text)?;
        recall_result.results
    } else if let Ok(recall_result) = serde_json::from_str::<RecallResult>(&backup_content) {
        recall_result.results
    } else if let Ok(memories) = serde_json::from_str::<Vec<MemoryBackup>>(&backup_content) {
        memories
    } else {
        anyhow::bail!(
            "Unrecognized backup format. Expected portable archive, MCP wrapper, RecallResult, or array of memories."
        );
    };

    println!("Found {} memories to restore", memories.len());
    println!();
    if strata {
        println!(
            "{}",
            "Strata log: each memory is ingested as a new record (new id, created now, fresh review state). Ids, timestamps, review history and edges in the file are not restored."
                .yellow()
        );
        println!(
            "{}",
            "Scope is kept: a memory goes back into the scope recorded in the file, and one with no scope goes into `user`."
                .yellow()
        );
        println!("{}", STRATA_EXACT_RESTORE_HINT.dimmed());
        println!();
    }

    // 4.0 builds have no embedding runtime: restore only ingests.
    println!("Ingesting memories...");
    println!();

    let total = memories.len();
    let mut success_count = 0;

    for (i, memory) in memories.into_iter().enumerate() {
        let restore_src = memory
            .source
            .clone()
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
            sentiment_score: 0.0,
            sentiment_magnitude: 0.0,
            tags: memory.tags.unwrap_or_default(),
            valid_from: None,
            valid_until: None,
            validity_inferred: false,
            source_envelope: Some(restore_env),
        };

        // A file from 4.1.1 or earlier has no scope and restores into the
        // default scope, as it always did. The store validates a named scope
        // and refuses a bad one; that fails this memory only.
        let ingested = match memory.scope.as_deref() {
            Some(scope) => storage.ingest_in_scope(input, scope),
            None => storage.ingest(input),
        };
        match ingested {
            Ok(_node) => {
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
                // The scope itself is not printed: it is the one field the
                // store may have refused as a credential.
                println!(
                    "[{}/{}] {} not restored into the scope recorded in the file: {}",
                    i + 1,
                    total,
                    "FAIL".red(),
                    e
                );
            }
            Err(e) => {
                println!("[{}/{}] {} {}", i + 1, total, "FAIL".red(), e);
            }
        }
    }

    println!();
    println!(
        "Restore complete: {}/{} memories {}",
        success_count.to_string().green().bold(),
        total,
        if strata {
            "ingested as new records (scope kept)"
        } else {
            "restored (scope kept)"
        }
    );

    // Show stats
    let stats = storage.get_stats()?;
    println!();
    println!("{}: {}", "Total Nodes".white(), stats.total_nodes);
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

/// How an exact Strata restore works: the backup is a directory copy of the
/// log, put back while no Vestige process holds the store.
const STRATA_EXACT_RESTORE_HINT: &str = "For an exact restore, stop Vestige and copy the log/ of a `vestige backup` directory (and its store.meta, when present) into the data directory in place of the existing log/.";

/// The durable store this invocation opened is a Strata log.
fn is_strata(storage: &Arc<Storage>) -> bool {
    vestige_mcp::strata_memory::is_strata_backend(storage.as_ref())
}

/// `path` made absolute with its deepest existing ancestor canonicalized, so
/// a destination that does not exist yet still compares against real paths.
fn resolve_existing_prefix(path: &Path) -> anyhow::Result<PathBuf> {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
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
    let mut resolved = std::fs::canonicalize(existing).unwrap_or_else(|_| existing.to_path_buf());
    for name in missing.into_iter().rev() {
        resolved.push(name);
    }
    Ok(resolved)
}

/// Total bytes under `path` (a file, or a directory walked recursively).
fn path_size(path: &Path) -> u64 {
    let Ok(meta) = std::fs::metadata(path) else {
        return 0;
    };
    if !meta.is_dir() {
        return meta.len();
    }
    std::fs::read_dir(path).map_or(0, |entries| {
        entries
            .flatten()
            .map(|entry| path_size(&entry.path()))
            .sum()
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

/// Get the default database path
fn get_default_db_path() -> anyhow::Result<PathBuf> {
    cli_db_path()
}

/// Verify a STRATA directory. Same report as the `strata-verify` binary.
/// Creates nothing in `dir`. Log and receipt checks only. The v3 SQLite
/// comparison is `sqlite-reader`, which this path does not enable.
#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
#[allow(
    clippy::unnecessary_wraps,
    reason = "matches Result<()> CLI subcommand dispatch contract"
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

/// Open storage using the CLI-selected data directory, if one was provided.
/// Read-only migration of a v3 SQLite store into a STRATA log. The source
/// is never opened read-write, migrated in place, or modified in any way;
/// its path and BLAKE3 are printed and keeping the file is recommended.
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
    run_migrate_to_strata_linked(from, to, dry_run, accept_wal_snapshot)
}

#[cfg(feature = "migrate-to-strata")]
fn run_migrate_to_strata_linked(
    from: &Path,
    to: Option<PathBuf>,
    dry_run: bool,
    accept_wal_snapshot: bool,
) -> anyhow::Result<()> {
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
        report.receipt_digest.clone().unwrap_or_default(),
        report.receipt_verified
    );
    println!("{} {}", "Replay verification:".bold(), report.verify_passed);
    if !report.verify_passed || !report.receipt_verified {
        anyhow::bail!("migration log failed verification");
    }
    Ok(())
}

fn run_provenance(command: ProvenanceCommands) -> anyhow::Result<()> {
    let storage = open_storage()?;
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

fn open_storage() -> anyhow::Result<std::sync::Arc<Storage>> {
    let dir = cli_data_dir()?;
    // Same check `vestige-mcp` runs before stdio. `vestige.db` is not opened.
    // It runs before the lock: the upgrade helper takes that lock itself.
    vestige_mcp::v3_launch::upgrade_or_refuse(&dir.join("vestige.db"))?;
    if !take_cli_lock(&dir)? {
        return Err(served_elsewhere(&dir));
    }
    Ok(vestige_mcp::strata_memory::open(&dir)?)
}

/// Take the store's serve lock for the rest of this process. `false` when a
/// Vestige server (or another command) holds it.
fn take_cli_lock(dir: &Path) -> anyhow::Result<bool> {
    if CLI_SERVE_LOCK.get().is_some() {
        return Ok(true);
    }
    fs::create_dir_all(dir)
        .with_context(|| format!("failed to create the data directory {}", dir.display()))?;
    match vestige_mcp::attach::try_serve_lock(dir)? {
        Some(lock) => {
            let _ = CLI_SERVE_LOCK.set(lock);
            Ok(true)
        }
        None => Ok(false),
    }
}

/// Who holds the store, for messages. A pid is named only when that process
/// answers the attach handshake; the endpoint file can outlive it.
fn store_holder(dir: &Path) -> String {
    match vestige_mcp::attach::probe_owner_blocking(dir) {
        Some(pid) => format!("vestige-mcp (pid {pid})"),
        None => "another Vestige process (a vestige command, vestige-upgrade, or a server that is not answering)".to_string(),
    }
}

/// Why a command that opens the log cannot run while the store is served.
fn served_elsewhere(dir: &Path) -> anyhow::Error {
    let holder = store_holder(dir);
    anyhow::anyhow!(
        "{holder} is serving {}. This command opens the log directly, and the log has one \
         writer, so it runs only while no Vestige server holds the store. Use the matching \
         MCP tool through your agent, or stop the Vestige server and run it again. \
         `vestige backup` works while a server runs.",
        dir.display()
    )
}

/// Fetch all nodes from storage using pagination
fn fetch_all_nodes(storage: &Arc<Storage>) -> anyhow::Result<Vec<vestige_core::KnowledgeNode>> {
    let mut all_nodes = Vec::new();
    let page_size = 500;
    let mut offset = 0;

    loop {
        let batch = storage.get_all_nodes(page_size, offset)?;
        let batch_len = batch.len();
        all_nodes.extend(batch);
        if batch_len < usize::try_from(page_size).unwrap_or(0) {
            break;
        }
        offset += page_size;
    }

    Ok(all_nodes)
}

/// Back up the live store. A Strata log is copied as a directory through
/// `Storage::backup_to`, the same path as the MCP `maintain backup`; a
/// legacy SQLite store is written as one consistent snapshot file.
#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
fn run_backup(output: PathBuf) -> anyhow::Result<()> {
    println!("{}", "=== Vestige Backup ===".cyan().bold());
    println!();

    let data_dir = cli_data_dir()?;
    let db_path = get_default_db_path()?;
    // Opening creates an empty store, and a backup of that would hide a
    // wrong --data-dir behind a success line.
    if !data_dir.join("log").is_dir() && !vestige_mcp::v3_launch::db_present(&db_path) {
        anyhow::bail!(
            "no Vestige store in {}: no Strata log/ and no vestige.db (nothing to back up)",
            data_dir.display()
        );
    }

    // A running server holds the store: back up through it.
    vestige_mcp::v3_launch::upgrade_or_refuse(&db_path)?;
    if !take_cli_lock(&data_dir)? {
        return run_backup_through_server(&data_dir, &output);
    }

    let storage = open_storage()?;
    if is_strata(&storage) {
        return run_strata_backup(&storage, &data_dir, &output);
    }

    if !db_path.exists() {
        anyhow::bail!("Database not found at: {}", db_path.display());
    }

    // Create parent directories if needed
    if let Some(parent) = output.parent()
        && !parent.exists()
    {
        std::fs::create_dir_all(parent)?;
    }

    // `VACUUM INTO` produces a transactionally consistent snapshot, including
    // committed frames that still live in the source WAL. Do not copy the main
    // database file directly: a busy checkpoint can otherwise omit those frames
    // while still making the backup command look successful.
    println!("Creating a consistent SQLite snapshot...");
    println!("  {} {}", "From:".dimmed(), db_path.display());
    println!("  {}   {}", "To:".dimmed(), output.display());
    storage.backup_to(&output)?;

    let size_display = format_size(std::fs::metadata(&output)?.len());

    println!();
    println!(
        "{}",
        format!("Backup complete: {} ({})", output.display(), size_display)
            .green()
            .bold()
    );

    Ok(())
}

/// Copy a Strata log into a new directory: the log is sealed, then every
/// log file except its lock (plus `store.meta`) is copied. `vestige.db` is
/// never part of it, even when the v3 file is still beside the log.
fn run_strata_backup(storage: &Arc<Storage>, data_dir: &Path, output: &Path) -> anyhow::Result<()> {
    check_strata_backup_destination(data_dir, output)?;
    let log_dir = data_dir.join("log");
    println!("Sealing and copying the Strata log...");
    println!("  {} {}", "From:".dimmed(), log_dir.display());
    println!("  {}   {}", "To:".dimmed(), output.display());
    storage
        .backup_to(output)
        .map_err(|err| anyhow::anyhow!("Strata backup failed: {err}"))?;
    print_strata_backup_summary(data_dir, output);
    Ok(())
}

/// The same backup, made by the `vestige-mcp` that serves the store (its
/// `maintain backup`, into `<data-dir>/backups`) and then moved to `output`.
fn run_backup_through_server(data_dir: &Path, output: &Path) -> anyhow::Result<()> {
    check_strata_backup_destination(data_dir, output)?;
    let holder = store_holder(data_dir);
    println!("{holder} holds this store; backing up through it...");
    let rt = tokio::runtime::Runtime::new()?;
    let made = rt
        .block_on(vestige_mcp::attach::call_tool(
            data_dir,
            "maintain",
            serde_json::json!({"action": "backup"}),
        ))
        .map_err(|err| {
            anyhow::anyhow!(
                "{err}. Stop the Vestige server and run `vestige backup` again, or ask your agent to run maintain backup."
            )
        })?;
    let made = made
        .get("path")
        .and_then(serde_json::Value::as_str)
        .map(PathBuf::from)
        .ok_or_else(|| anyhow::anyhow!("the server's backup answer named no path: {made}"))?;
    println!("  {} {}", "Made:".dimmed(), made.display());
    println!("  {}   {}", "To:".dimmed(), output.display());
    if made != output {
        // The destination check allows an empty directory; `rename` onto one
        // is not portable, so it goes first.
        if output.is_dir() {
            fs::remove_dir(output)?;
        }
        if fs::rename(&made, output).is_err() {
            // Another filesystem: copy into a sibling, sync it, then rename
            // it into place, so a failed copy never leaves a partial backup
            // at the requested path.
            let staged = output.with_file_name(format!(
                ".{}.partial-{}",
                output.file_name().map_or_else(
                    || "backup".to_string(),
                    |name| name.to_string_lossy().into_owned()
                ),
                std::process::id()
            ));
            let copied = copy_dir_all(&made, &staged).and_then(|()| fs::rename(&staged, output));
            if let Err(err) = copied {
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

/// Copy a directory tree (a Strata backup: plain files in plain directories).
///
/// The copy is owner-only on unix (directories 0700, files 0600), like the
/// backup it is copied from.
fn copy_dir_all(from: &Path, to: &Path) -> std::io::Result<()> {
    fs::create_dir_all(to)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(to, fs::Permissions::from_mode(0o700))?;
    }
    for entry in fs::read_dir(from)? {
        let entry = entry?;
        let target = to.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_dir_all(&entry.path(), &target)?;
        } else {
            let mut options = fs::OpenOptions::new();
            options.write(true).create(true).truncate(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                options.mode(0o600);
            }
            let mut out = options.open(&target)?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                out.set_permissions(fs::Permissions::from_mode(0o600))?;
            }
            std::io::copy(&mut fs::File::open(entry.path())?, &mut out)?;
            out.sync_all()?;
        }
    }
    Ok(())
}

/// A Strata backup goes to a new (or empty) directory outside the live log.
fn check_strata_backup_destination(data_dir: &Path, output: &Path) -> anyhow::Result<()> {
    let log_dir = data_dir.join("log");
    if let Ok(meta) = std::fs::metadata(output) {
        let empty_dir = meta.is_dir() && std::fs::read_dir(output)?.next().is_none();
        if !empty_dir {
            anyhow::bail!(
                "{} already exists. A Strata backup is a new directory; pass a path that does not exist yet (or an empty directory) so no older files mix into the copy.",
                output.display()
            );
        }
    }
    // A destination inside the live log would be read back as log files
    // while they are being copied.
    let canonical_log = std::fs::canonicalize(&log_dir).unwrap_or_else(|_| log_dir.clone());
    if resolve_existing_prefix(output)?.starts_with(&canonical_log) {
        anyhow::bail!(
            "{} is inside the live log {}; pick a destination outside log/",
            output.display(),
            log_dir.display()
        );
    }
    if let Some(parent) = output.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    Ok(())
}

fn print_strata_backup_summary(data_dir: &Path, output: &Path) {
    let files =
        std::fs::read_dir(output.join("log")).map_or(0, |entries| entries.flatten().count());
    let size_display = format_size(path_size(output));

    println!();
    println!(
        "{}",
        format!(
            "Backup complete: {} ({}, {} files in log/)",
            output.display(),
            size_display,
            files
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

/// Run the planted-cause selftest (the MCP `selftest` tool) from the CLI.
/// Snapshots the store to a tempdir copy, plants causes/failures there, runs
/// the real backfill against the copy, and prints the same payload the MCP
/// tool returns. The live store is only read.
fn run_selftest() -> anyhow::Result<()> {
    println!("{}", "=== Planted-Cause Selftest ===".cyan().bold());
    println!();

    let storage = open_storage()?;
    let rt = tokio::runtime::Runtime::new()?;
    let result = rt
        .block_on(vestige_mcp::tools::selftest::execute(&storage, None))
        .map_err(|e| anyhow::anyhow!(e))?;

    let is_recorded =
        result.get("kind").and_then(serde_json::Value::as_str) == Some("recorded_edge_walk");
    let empty_val = serde_json::Value::Null;
    let res_get = |k: &str| result.get(k).unwrap_or(&empty_val);
    if is_recorded {
        // Strata payload: named checks over a planted recorded-edge chain,
        // not the backfill hit@k rounds a legacy SQLite store reports.
        let line = format!(
            "recorded-edge walk: {}/{} checks passed",
            res_get("checks_passed"),
            res_get("checks_total")
        );
        if res_get("all_passed") == &serde_json::Value::Bool(true) {
            println!("{}", line.green().bold());
        } else {
            println!("{}", line.yellow());
        }
    } else if res_get("hits") == res_get("rounds")
        && res_get("gap_calibration") == &serde_json::Value::Bool(true)
    {
        println!(
            "{}",
            format!(
                "hit@1 {}/{} · hit@3 {}/{} · gap calibration OK",
                res_get("hits"),
                res_get("rounds"),
                res_get("hit_at_3"),
                res_get("rounds")
            )
            .green()
            .bold()
        );
    } else {
        println!(
            "{}",
            format!(
                "hit@1 {}/{} · hit@3 {}/{} · gap calibration {}",
                res_get("hits"),
                res_get("rounds"),
                res_get("hit_at_3"),
                res_get("rounds"),
                res_get("gap_calibration")
            )
            .yellow()
        );
    }
    let is_recorded =
        result.get("kind").and_then(serde_json::Value::as_str) == Some("recorded_edge_walk");
    let empty_val = serde_json::Value::Null;
    let res_get = |k: &str| result.get(k).unwrap_or(&empty_val);
    if is_recorded {
        println!(
            "{}",
            format!(
                "(live store touched: {}; temp log deleted: {})",
                res_get("live_store_touched"),
                res_get("temp_store_deleted")
            )
            .dimmed()
        );
    } else {
        println!("{}", "(live store untouched; temp copy deleted)".dimmed());
    }
    println!();
    println!("{}", serde_json::to_string_pretty(&result)?);
    let passed = if is_recorded {
        res_get("all_passed") == &serde_json::Value::Bool(true)
    } else {
        res_get("hits") == res_get("rounds")
            && res_get("gap_calibration") == &serde_json::Value::Bool(true)
    };
    if !passed {
        anyhow::bail!("selftest failed: not every check passed (see the result above)");
    }
    Ok(())
}

/// Run the forgotten-lesson scan (the MCP `forgotten_lesson` tool) from the
/// CLI: decayed fix/lesson memories sharing an exact anchor with a failure.
#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
fn run_forgotten_lesson(
    failure_id: String,
    scope: Option<String>,
    json: bool,
) -> anyhow::Result<()> {
    let storage = open_storage()?;
    let args = serde_json::json!({"failure_id": failure_id, "scope": scope});
    let rt = tokio::runtime::Runtime::new()?;
    let result = rt
        .block_on(vestige_mcp::tools::forgotten_lesson::execute(
            &storage,
            Some(args),
        ))
        .map_err(|e| anyhow::anyhow!(e))?;

    // Machine-readable path: the raw tool payload, byte-for-byte the MCP shape.
    if json {
        println!("{}", serde_json::to_string_pretty(&result)?);
        return Ok(());
    }

    println!("{}", "=== Forgotten Lessons ===".cyan().bold());
    println!();
    // A Strata log links lessons by recorded causal edges (`edge_path`); a
    // legacy SQLite store by a shared exact anchor (`shared_anchor`).
    let strata = is_strata(&storage);
    let lessons = result
        .get("forgotten_lessons")
        .unwrap_or(&serde_json::Value::Null)
        .as_array()
        .cloned()
        .unwrap_or_default();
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
        for lesson in &lessons {
            let link = if strata {
                let hops: Vec<String> = lesson["edge_path"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(|hop| {
                        format!(
                            "{} -[{}]-> {}",
                            hop["source_id"].as_str().unwrap_or("?"),
                            hop["link_type"].as_str().unwrap_or("?"),
                            hop["target_id"].as_str().unwrap_or("?")
                        )
                    })
                    .collect();
                format!("edges {}", hops.join(", "))
            } else {
                format!("anchor {}", lesson["shared_anchor"].as_str().unwrap_or("?"))
            };
            println!(
                "  {} · retention {}% · {}",
                lesson["lesson_id"].as_str().unwrap_or("?").default_color(),
                lesson["retention_pct"].to_string().yellow(),
                link.cyan(),
            );
            let preview = lesson["content_preview"].as_str().unwrap_or("");
            if !preview.is_empty() {
                println!("    {}", preview.dimmed());
            }
        }
        println!();
        println!(
            "{}",
            "Recorded fixes the store can no longer retrieve — review before relearning.".dimmed()
        );
    }
    Ok(())
}

/// Run export command - exports memories in JSON or JSONL format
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
    println!("{}", "=== Vestige Export ===".cyan().bold());
    println!();

    // Validate format
    if format != "json" && format != "jsonl" {
        anyhow::bail!("Invalid format '{format}'. Must be 'json' or 'jsonl'.");
    }

    // Parse since date if provided
    let since_date = match &since {
        Some(date_str) => {
            let naive = NaiveDate::parse_from_str(date_str, "%Y-%m-%d").map_err(|e| {
                anyhow::anyhow!("Invalid date '{date_str}': {e}. Use YYYY-MM-DD format.")
            })?;
            naive.and_hms_opt(0, 0, 0).map(|dt| dt.and_utc())
        }
        None => None,
    };

    // Parse tags filter
    let tag_filter: Vec<String> = tags.as_deref().map_or_default(|t| {
        t.split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect()
    });

    let storage = open_storage()?;
    let all_nodes = fetch_all_nodes(&storage)?;

    // Apply filters
    let filtered: Vec<&vestige_core::KnowledgeNode> = all_nodes
        .iter()
        .filter(|node| {
            // Date filter
            if let Some(ref since_dt) = since_date
                && node.created_at < *since_dt
            {
                return false;
            }
            // Tag filter: node must contain ALL specified tags
            if !tag_filter.is_empty() {
                for tag in &tag_filter {
                    if !node.tags.iter().any(|t| t == tag) {
                        return false;
                    }
                }
            }
            true
        })
        .collect();

    println!("{}: {}", "Format".white().bold(), format);
    if !tag_filter.is_empty() {
        println!("{}: {}", "Tag filter".white().bold(), tag_filter.join(", "));
    }
    if let Some(ref date_str) = since {
        println!("{}: {}", "Since".white().bold(), date_str);
    }
    println!(
        "{}: {} / {} total",
        "Matching".white().bold(),
        filtered.len(),
        all_nodes.len()
    );
    println!();

    // Create parent directories if needed
    if let Some(parent) = output.parent()
        && !parent.exists()
    {
        std::fs::create_dir_all(parent)?;
    }

    // A memory's scope is not part of `KnowledgeNode`, so it is read from the
    // log and written beside the node's own fields. A legacy SQLite store has
    // no such map and writes the old shape.
    let scopes = vestige_mcp::strata_memory::node_scopes(storage.as_ref());
    let scoped = scopes.is_some();
    let exported: Vec<ExportedMemory<'_>> = filtered
        .iter()
        .map(|node| ExportedMemory {
            node,
            scope: scopes
                .as_ref()
                .and_then(|scopes| scopes.get(&node.id))
                .map(String::as_str),
        })
        .collect();

    let file = create_private_file(&output)?;
    let mut writer = BufWriter::new(file);

    match format.as_str() {
        "json" => {
            serde_json::to_writer_pretty(&mut writer, &exported)?;
            writer.write_all(b"\n")?;
        }
        "jsonl" => {
            for node in &exported {
                serde_json::to_writer(&mut writer, node)?;
                writer.write_all(b"\n")?;
            }
        }
        _ => unreachable!("clap limits the format to json or jsonl"),
    }

    writer.flush()?;

    let file_size = std::fs::metadata(&output)?.len();
    let size_display = format_size(file_size);

    println!(
        "{}",
        format!(
            "Exported {} memories to {} ({}, {}){}",
            filtered.len(),
            output.display(),
            format,
            size_display,
            if scoped { ", each with its scope" } else { "" }
        )
        .green()
        .bold()
    );

    Ok(())
}

/// One exported memory: every `KnowledgeNode` field as before, plus the
/// scope the memory lives in. `scope` is left out when the store has none to
/// report, so the file is then the pre-4.1.2 shape.
#[derive(serde::Serialize)]
struct ExportedMemory<'a> {
    #[serde(flatten)]
    node: &'a vestige_core::KnowledgeNode,
    #[serde(skip_serializing_if = "Option::is_none")]
    scope: Option<&'a str>,
}

/// Run exact portable archive export.
#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
fn run_portable_export(output: PathBuf) -> anyhow::Result<()> {
    println!("{}", "=== Vestige Portable Export ===".cyan().bold());
    println!();

    let storage = open_storage()?;
    // Refuse before creating anything at the destination.
    if is_strata(&storage) {
        anyhow::bail!(
            "unavailable_in_4_0: portable-export is not available on Strata in Vestige 4.0: a Strata log does not write portable archives yet. {STRATA_PORTABLE_ALTERNATIVES}"
        );
    }

    if let Some(parent) = output.parent()
        && !parent.exists()
    {
        std::fs::create_dir_all(parent)?;
    }

    let archive = storage.export_portable_archive_to_path(&output)?;

    let size_display = format_size(std::fs::metadata(&output)?.len());

    println!("{}: {}", "Archive".white().bold(), output.display());
    println!("{}: {}", "Format".white().bold(), archive.archive_format);
    println!("{}: {}", "Schema".white().bold(), archive.schema_version);
    println!("{}: {}", "Tables".white().bold(), archive.tables.len());
    println!("{}: {}", "Rows".white().bold(), archive.total_rows());
    println!();
    println!(
        "{}",
        format!(
            "Portable export complete: {} ({})",
            output.display(),
            size_display
        )
        .green()
        .bold()
    );

    Ok(())
}

/// Run exact portable archive import.
#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
fn run_portable_import(input: PathBuf, merge: bool) -> anyhow::Result<()> {
    println!("{}", "=== Vestige Portable Import ===".cyan().bold());
    println!();
    println!("{}: {}", "Archive".white().bold(), input.display());
    let mode = if merge {
        PortableImportMode::Merge
    } else {
        PortableImportMode::EmptyOnly
    };
    println!(
        "{}",
        if merge {
            "Mode: merge into existing database".yellow()
        } else {
            "Mode: empty database only".yellow()
        }
    );
    println!();

    let storage = open_storage()?;
    if is_strata(&storage) {
        anyhow::bail!(
            "unavailable_in_4_0: portable-import is not available on Strata in Vestige 4.0: a Strata log does not read portable archives yet. {STRATA_EXACT_RESTORE_HINT} `vestige restore <file.json>` re-ingests a `vestige export` file as new memories."
        );
    }
    let report = storage.import_portable_archive_from_path(&input, mode)?;

    println!(
        "{}: {}",
        "Tables imported".white().bold(),
        report.tables_imported
    );
    println!(
        "{}: {}",
        "Rows imported".white().bold(),
        report.rows_imported
    );
    println!(
        "{}: {}",
        "Tables skipped".white().bold(),
        report.tables_skipped
    );
    println!("{}: {}", "FTS rebuilt".white().bold(), report.fts_rebuilt);
    if merge {
        println!(
            "{}: {} inserted, {} updated, {} deleted, {} skipped, {} kept local",
            "Merge".white().bold(),
            report.rows_inserted,
            report.rows_updated,
            report.rows_deleted,
            report.rows_skipped,
            report.conflicts_kept_local
        );
    }
    println!();
    println!("{}", "Portable import complete.".green().bold());

    Ok(())
}

/// Run file-backed two-way sync.
fn run_sync(archive: Option<PathBuf>, cloud: bool, endpoint: Option<String>) -> anyhow::Result<()> {
    if cloud {
        run_sync_cloud(endpoint)
    } else {
        let archive = archive.ok_or_else(|| {
            anyhow::anyhow!(
                "no sync target: pass an archive path for file sync, or --cloud for Vestige Cloud"
            )
        })?;
        run_sync_file(archive)
    }
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
fn run_sync_file(archive: PathBuf) -> anyhow::Result<()> {
    println!("{}", "=== Vestige File Sync ===".cyan().bold());
    println!();
    println!("{}: {}", "Archive".white().bold(), archive.display());

    let storage = open_storage()?;
    refuse_sync_on_strata(&storage)?;
    let report = storage.sync_portable_archive_file(&archive)?;
    print_sync_report(&report);
    Ok(())
}

/// Sync (file or cloud) merges portable archives, which a Strata log does not
/// write or read in 4.0.
fn refuse_sync_on_strata(storage: &Arc<Storage>) -> anyhow::Result<()> {
    if is_strata(storage) {
        let paired = mesh_peers_present();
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

/// What works on a Strata log in place of a portable archive.
const STRATA_PORTABLE_ALTERNATIVES: &str = "Use `vestige export <file> --format json` (or jsonl) for the memories, or `vestige backup <dir>` for an exact copy of the log. For another device, use `vestige mesh sync`.";

fn mesh_peers_present() -> bool {
    let Ok(dir) = cli_data_dir() else {
        return false;
    };
    let Ok(bytes) = std::fs::read(dir.join("mesh/peers.json")) else {
        return false;
    };
    serde_json::from_slice::<Vec<serde_json::Value>>(&bytes).is_ok_and(|peers| !peers.is_empty())
}

fn run_mesh(command: MeshCommands) -> anyhow::Result<()> {
    let dir = cli_data_dir()?;
    let (action, args) = mesh_args(command);
    if matches!(action, "status" | "sync" | "pull")
        && vestige_mcp::attach::probe_owner_blocking(&dir).is_some()
    {
        let response = vestige_mcp::attach::call_tool_blocking(
            &dir,
            "maintain",
            mesh_maintain_args(action, &args),
        )?;
        println!("{}", serde_json::to_string_pretty(&response)?);
        return Ok(());
    }
    if !take_cli_lock(&dir)? {
        anyhow::bail!(
            "{} holds this store. Pairing, unpair, fork, export and import write the log, so they run only while no server holds it. `vestige mesh status` and `vestige mesh sync` run through the server.",
            store_holder(&dir)
        );
    }
    let storage = open_storage()?;
    if !is_strata(&storage) {
        anyhow::bail!("vestige mesh runs on a Strata log");
    }
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    let response = rt
        .block_on(vestige_mcp::mesh::dispatch(&storage, &args))
        .map_err(|err| anyhow::anyhow!(err))?;
    println!("{}", serde_json::to_string_pretty(&response)?);
    Ok(())
}

fn mesh_maintain_args(action: &str, args: &serde_json::Value) -> serde_json::Value {
    match action {
        "status" => serde_json::json!({"action": "mesh_status"}),
        "pull" => serde_json::json!({
            "action": "mesh_sync",
            "handle": args.get("handle"),
        }),
        _ => serde_json::json!({
            "action": "mesh_sync",
            "listen": args.get("listen").and_then(serde_json::Value::as_bool).unwrap_or(false),
            "once": args.get("once").and_then(serde_json::Value::as_bool).unwrap_or(false),
            "handle": args.get("handle"),
        }),
    }
}

fn mesh_args(command: MeshCommands) -> (&'static str, serde_json::Value) {
    match command {
        MeshCommands::Pair {
            code,
            bind,
            ticket_file,
            wait_file,
            confirm,
        } => (
            "pair",
            serde_json::json!({
                "action": "pair",
                "code": code,
                "bind": bind,
                "ticket_file": ticket_file,
                "wait_file": wait_file,
                "confirm": confirm,
            }),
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
            serde_json::json!({
                "action": "join",
                "code": code,
                "ticket": ticket,
                "ticket_file": ticket_file,
                "response_file": response_file,
                "bind": bind,
                "confirm": confirm,
            }),
        ),
        MeshCommands::Status => ("status", serde_json::json!({"action": "status"})),
        MeshCommands::Sync { listen, once } => (
            "sync",
            serde_json::json!({"action": "sync", "listen": listen, "once": once}),
        ),
        MeshCommands::Pull { handle } => (
            "pull",
            serde_json::json!({"action": "pull", "handle": handle}),
        ),
        MeshCommands::Unpair { did } => (
            "unpair",
            serde_json::json!({"action": "unpair", "did": did}),
        ),
        MeshCommands::ForkIdentity => ("fork", serde_json::json!({"action": "fork"})),
        MeshCommands::ExportChain { dir } => (
            "export",
            serde_json::json!({"action": "export", "dir": dir}),
        ),
        MeshCommands::ImportChain { dir, confirm } => (
            "import",
            serde_json::json!({"action": "import", "dir": dir, "confirm": confirm}),
        ),
    }
}

#[cfg(feature = "cloud-sync")]
fn run_sync_cloud(endpoint: Option<String>) -> anyhow::Result<()> {
    let endpoint = endpoint
        .or_else(|| std::env::var("VESTIGE_CLOUD_ENDPOINT").ok())
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "Vestige Pro syncs your agent's memory across machines, end-to-end encrypted \
                 ($19/month).\n  Subscribe: https://github.com/samvallad33/vestige#vestige-pro\n  \
                 Already subscribed? Pass --endpoint or set VESTIGE_CLOUD_ENDPOINT from your \
                 welcome email."
            )
        })?;
    let sync_key = std::env::var("VESTIGE_CLOUD_SYNC_KEY")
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

    // Required zero-knowledge encryption passphrase. Never sent to the server.
    let encryption_key = std::env::var("VESTIGE_CLOUD_ENCRYPTION_KEY")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "no encryption key: set VESTIGE_CLOUD_ENCRYPTION_KEY to a strong passphrase. \
                 Vestige Pro refuses plaintext cloud sync. Use the same passphrase on every \
                 device; it cannot be recovered by Vestige."
            )
        })?;

    println!("{}", "=== Vestige Cloud Sync ===".cyan().bold());
    println!();
    println!("{}: {}", "Endpoint".white().bold(), endpoint);
    println!(
        "{}: {}",
        "Encryption".white().bold(),
        "zero-knowledge (XChaCha20-Poly1305) — your data is encrypted before upload".green()
    );

    let storage = open_storage()?;
    refuse_sync_on_strata(&storage)?;
    let report = storage.sync_portable_archive_cloud(&endpoint, &sync_key, Some(encryption_key))?;
    print_sync_report(&report);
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

/// Run garbage collection command
fn run_gc(
    min_retention: f64,
    max_age_days: Option<u64>,
    dry_run: bool,
    yes: bool,
) -> anyhow::Result<()> {
    println!("{}", "=== Vestige Garbage Collection ===".cyan().bold());
    println!();

    let storage = open_storage()?;
    // Deletion is erasure-class and withheld on an append-only Strata log.
    // Refuse before the confirmation prompt, which would promise a delete
    // that cannot happen. A dry run is read-only and still lists candidates.
    let strata = is_strata(&storage);
    if strata && !dry_run {
        anyhow::bail!(vestige_mcp::strata_memory::withheld_message("gc deletion"));
    }
    let all_nodes = fetch_all_nodes(&storage)?;
    let now = Utc::now();

    // Find candidates for deletion
    let candidates: Vec<&vestige_core::KnowledgeNode> = all_nodes
        .iter()
        .filter(|node| {
            // Must be below retention threshold
            if node.retention_strength >= min_retention {
                return false;
            }
            // If max_age_days specified, must also be older than that
            if let Some(max_days) = max_age_days {
                let age_days = (now - node.created_at).num_days();
                if age_days < 0 || age_days.cast_unsigned() < max_days {
                    return false;
                }
            }
            true
        })
        .collect();

    println!(
        "{}: {}",
        "Min retention threshold".white().bold(),
        min_retention
    );
    if let Some(max_days) = max_age_days {
        println!("{}: {} days", "Max age".white().bold(), max_days);
    }
    println!(
        "{}: {} / {} total",
        if strata {
            "Below threshold"
        } else {
            "Candidates for deletion"
        }
        .white()
        .bold(),
        candidates.len(),
        all_nodes.len()
    );

    if candidates.is_empty() {
        println!();
        println!(
            "{}",
            "No memories match the garbage collection criteria.".green()
        );
        return Ok(());
    }

    // Show sample of what would be deleted
    println!();
    println!(
        "{}",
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
        let age_days = (now - node.created_at).num_days();
        println!(
            "  {} [ret={:.3}, age={}d] {}",
            node.id.get(..8).unwrap_or(&node.id).dimmed(),
            node.retention_strength,
            age_days,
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
        println!();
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
        println!("{}", line.yellow().bold());
        return Ok(());
    }

    // Confirmation prompt (unless --yes)
    if !yes {
        println!();
        print!(
            "{} Delete {} memories? This cannot be undone. [y/N] ",
            "WARNING:".red().bold(),
            candidates.len()
        );
        std::io::stdout().flush()?;

        let mut input = String::new();
        std::io::stdin().read_line(&mut input)?;
        let input = input.trim().to_lowercase();

        if input != "y" && input != "yes" {
            println!("{}", "Aborted.".yellow());
            return Ok(());
        }
    }

    // Perform deletion
    let mut deleted = 0;
    let mut errors = 0;
    let total_candidates = candidates.len();

    for node in &candidates {
        match storage.delete_node(&node.id) {
            Ok(true) => deleted += 1,
            Ok(false) => errors += 1, // node was already gone
            Err(e) => {
                eprintln!(
                    "  {} Failed to delete {}: {}",
                    "ERR".red(),
                    node.id.get(..8).unwrap_or(&node.id),
                    e
                );
                errors += 1;
            }
        }
    }

    println!();
    println!(
        "{}",
        format!(
            "Garbage collection complete: {}/{} memories deleted{}",
            deleted,
            total_candidates,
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

/// Ingest a memory via CLI through `smart_ingest` (the duplicate gate, then
/// auto-connect on a create).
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
    if !out.status.success() {
        anyhow::bail!("{} is not inside a git repository", dir.display());
    }
    Ok(PathBuf::from(String::from_utf8_lossy(&out.stdout).trim()))
}

/// The server that owns the store, else the log opened here.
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
    // A post-commit hook cannot undo the commit: report and exit 0.
    let result = (|| -> anyhow::Result<(String, String)> {
        let repo = hook_repo(repo)?;
        let gate_file =
            gate_output.or_else(|| env::var_os("VESTIGE_GATE_OUTPUT_FILE").map(PathBuf::from));
        let gate = gate_file.and_then(|p| fs::read_to_string(p).ok());
        let store = receipt_store()?;
        let (facts, id) = vestige_mcp::commit_receipt::post_commit(&store, &repo, gate.as_deref())
            .map_err(|e| anyhow::anyhow!(e))?;
        Ok((facts.sha, id))
    })();
    match result {
        Ok((sha, id)) => {
            eprintln!("vestige: commit receipt {id} for commit:{sha}");
        }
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
    let dir = cli_data_dir()?;
    let store = receipt_store().ok();
    let problems =
        vestige_mcp::commit_receipt::pre_commit(store.as_ref(), &dir, &repo, &stop_window);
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
    if problems.is_empty() {
        return;
    }
    eprintln!("vestige commit-msg: commit refused");
    for p in &problems {
        eprintln!("  - {p}");
    }
    std::process::exit(1);
}

#[allow(
    clippy::too_many_arguments,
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
    home: Option<PathBuf>,
    json_out: bool,
) -> anyhow::Result<()> {
    if git_hooks {
        let repo = hook_repo(repo)?;
        let exe = env::current_exe()?;
        let lines = vestige_mcp::commit_receipt::install_git_hooks(&repo, &exe, force)
            .map_err(|e| anyhow::anyhow!(e))?;
        for line in lines {
            println!("{line}");
        }
        if let Ok(proto) = vestige_mcp::tools::distribution::install_git_protocol_wiring(&repo) {
            println!(
                "git protocol wired: notes_fetch={} vblame={} bisect_prove={} merge_driver={} monorepo_scopes={}",
                proto.notes_fetch_configured,
                proto.vblame_alias_configured,
                proto.bisect_prove_alias_configured,
                proto.merge_driver_configured,
                proto.monorepo_scopes.len()
            );
        }
        if runtime.is_none() && !guard && !wrap_mcp {
            return Ok(());
        }
    }

    let data_dir = cli_data_dir()?;
    let home_dir = home
        .or_else(|| directories::BaseDirs::new().map(|b| b.home_dir().to_path_buf()))
        .ok_or_else(|| {
            anyhow::anyhow!("could not determine user home directory; pass --home <DIR>")
        })?;
    let requested_runtimes = runtime.map_or_default(|csv| {
        csv.split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
    });

    let report = vestige_mcp::native_init_proxy::run_native_runtime_init(
        &vestige_mcp::native_init_proxy::NativeInitOptions {
            home_dir,
            data_dir,
            requested_runtimes,
            guard,
            dry_run,
            wrap_mcp,
        },
    )
    .map_err(|e| anyhow::anyhow!(e))?;

    if json_out {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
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
    println!("{}: {}", "Store".white().bold(), report.data_dir);
    println!("{}: {}", "MCP Server".white().bold(), report.mcp_binary);
    println!("{}: {}", "Hook Engine".white().bold(), report.hook_binary);
    if report.detected_runtimes.is_empty() {
        println!(
            "{}",
            "No target AI coding runtimes detected yet. Pass `--runtime claude-code,cursor,codex` to pre-create configs or `--git-hooks` inside a git repo.".yellow()
        );
    } else {
        println!(
            "{}: {}",
            "Runtimes".white().bold(),
            report.detected_runtimes.join(", ").green()
        );
    }
    for change in &report.changes {
        let prefix = if report.dry_run { "PREVIEW" } else { "WIRED  " };
        println!(
            "  {} [{}] {} ({})",
            prefix.green().bold(),
            change.runtime_id,
            change.file,
            change.action
        );
    }
    for skipped in &report.skipped_commented {
        println!(
            "  {} {} (contains JSONC comments; left untouched per #515)",
            "SKIP   ".yellow().bold(),
            skipped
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
    if content.trim().is_empty() {
        anyhow::bail!("Content cannot be empty");
    }
    // Parse/validate BEFORE any storage write: a bad timestamp must not leave a
    // node behind with the wrong created_at and no key to retry with.
    let created_at_ts = created_at
        .map(|ts| {
            chrono::DateTime::parse_from_rfc3339(&ts)
                .map(|t| t.with_timezone(&chrono::Utc))
                .map_err(|e| anyhow::anyhow!("--created-at wants RFC 3339: {e}"))
        })
        .transpose()?;
    if ago_days.is_some() && created_at_ts.is_some() {
        anyhow::bail!("--ago-days and --created-at are mutually exclusive");
    }

    let tag_list: Vec<String> = tags.as_deref().map_or_default(|t| {
        t.split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect()
    });

    let storage = open_storage()?;
    // The Strata adapter does not expose a creation-time rewrite in 4.0.
    // Refuse before ingesting, or the memory would land with the current
    // time and the command would still fail.
    if is_strata(&storage) && (ago_days.is_some() || created_at_ts.is_some()) {
        anyhow::bail!(
            "unavailable_in_4_0: ingest --ago-days/--created-at is not available on Strata in Vestige 4.0: the Strata store does not expose a creation-time rewrite yet, so the memory would keep the time it was written. Nothing was written; drop the flag to ingest with the current time."
        );
    }
    // The CLI prints what auto-connect joined, which the standard profile carries.
    let mut args = serde_json::json!({
        "content": content,
        "node_type": node_type,
        "tags": tag_list,
        "outputProfile": "standard",
    });
    if let Some(obj) = args.as_object_mut() {
        if let Some(source) = source {
            obj.insert("source".to_string(), serde_json::json!(source));
        }
        if allow_secrets {
            obj.insert("allowSecrets".to_string(), serde_json::json!(true));
        }
    }

    let rt = tokio::runtime::Runtime::new()?;
    let cognitive = std::sync::Arc::new(tokio::sync::Mutex::new(
        vestige_mcp::cognitive::CognitiveEngine::new(),
    ));
    let value = rt
        .block_on(
            vestige_mcp::tools::remember_unified::execute_with_authority(
                &storage,
                &cognitive,
                Some(args),
                true,
            ),
        )
        .map_err(|err| anyhow::anyhow!(err))?;

    // Legacy stores still accept a creation-time rewrite after the write.
    // Strata refused above, before `execute`, so nothing was written there.
    if !is_strata(&storage)
        && let Some(id) = value.get("nodeId").and_then(|id| id.as_str())
    {
        if let Some(days) = ago_days {
            // Duration::days panics on overflow for extreme inputs; try_days
            // returns None instead. The subtraction itself can ALSO overflow the
            // DateTime range, so use checked_sub_signed rather than `-` (which
            // panics). Both the construction and the subtraction are guarded.
            let delta = chrono::Duration::try_days(days).ok_or_else(|| {
                anyhow::anyhow!("--ago-days value {days} is out of the supported range")
            })?;
            let when = chrono::Utc::now()
                .checked_sub_signed(delta)
                .ok_or_else(|| {
                    anyhow::anyhow!("--ago-days value {days} is out of the supported range")
                })?;
            storage.set_created_at(id, when)?;
        }
        if let Some(when) = created_at_ts {
            storage.set_created_at(id, when)?;
        }
    }

    print_ingest_outcome(&value, &content, allow_secrets);
    Ok(())
}

/// CLI lines the ingest command has always printed, taken from the
/// `smart_ingest` response so a reinforce and a create share one gate.
fn print_ingest_outcome(value: &serde_json::Value, content: &str, allow_secrets: bool) {
    let decision = value
        .get("decision")
        .and_then(|decision| decision.as_str())
        .unwrap_or("create");
    let node_id = value
        .get("nodeId")
        .or_else(|| value.get("echoNodeId"))
        .and_then(|id| id.as_str())
        .unwrap_or("");
    println!("{}", "=== Vestige Ingest ===".cyan().bold());
    println!();
    println!("{}: {decision}", "Decision".white().bold());
    println!("{}: {node_id}", "Node ID".white().bold());
    println!();
    let confirmation = if decision == "reinforce" {
        let original = value
            .get("duplicateOf")
            .and_then(|id| id.as_str())
            .unwrap_or("");
        format!("Duplicate of {original}; the original was left untouched ({node_id})")
    } else if allow_secrets {
        "Memory created with explicit credential override (content redacted)".to_string()
    } else {
        format!("Memory created ({})", truncate(content, 60))
    };
    println!("{}", confirmation.green().bold());
    print_auto_connect(value);
}

fn print_auto_connect(value: &serde_json::Value) {
    if let Some(err) = value.get("autoConnectError").and_then(|err| err.as_str()) {
        eprintln!("{} auto-connect skipped: {err}", "WARN".yellow());
    }
    let Some(report) = value.get("autoConnect") else {
        return;
    };
    let edges = report
        .get("edges")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);
    if edges > 0 {
        let identities = report
            .get("sharedIdentities")
            .and_then(|ids| ids.as_array())
            .map_or_default(|ids| {
                ids.iter()
                    .filter_map(|id| id.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            });
        println!(
            "{}",
            format!("Auto-connected: {edges} edge(s) created on exact identities: {identities}")
                .green()
                .bold()
        );
        if let Some(pairs) = report.get("pairs").and_then(|pairs| pairs.as_array()) {
            for pair in pairs {
                let source = pair.get("source").and_then(|id| id.as_str()).unwrap_or("");
                let target = pair.get("target").and_then(|id| id.as_str()).unwrap_or("");
                let joined = pair
                    .get("joinedOn")
                    .and_then(|ids| ids.as_array())
                    .map_or_default(|ids| {
                        ids.iter()
                            .filter_map(|id| id.as_str())
                            .collect::<Vec<_>>()
                            .join(", ")
                    });
                println!("  {source} -[touched]-> {target}  joined on: {joined}");
            }
            let total = report
                .get("pairsTotal")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(pairs.len() as u64);
            if total > pairs.len() as u64 {
                println!(
                    "  ... and {} more pair(s); the receipt lists every edge",
                    total - pairs.len() as u64
                );
            }
        }
        if let Some(receipt_id) = report.get("receiptId").and_then(|id| id.as_str()) {
            println!("Auto-connect receipt: {receipt_id} (one write for the {edges} edge(s))");
        }
    }
    if let Some(skipped) = report.get("skipped").and_then(|skipped| skipped.as_array()) {
        for skip in skipped {
            let tag = skip.get("tag").and_then(|tag| tag.as_str()).unwrap_or("");
            let carriers = skip
                .get("carriers")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0);
            let scope_size = skip
                .get("scopeSize")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0);
            let reason = skip
                .get("reason")
                .and_then(|reason| reason.as_str())
                .unwrap_or("");
            println!(
                "Auto-connect skipped tag {tag}: carried by {carriers} of {scope_size} ({reason})"
            );
        }
    }
    let not_linked = report
        .get("notLinked")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);
    if not_linked > 0 {
        let candidates = edges + not_linked;
        println!(
            "Auto-connect linked the {edges} strongest of {candidates} candidate(s); {not_linked} not linked (the {}-edge budget of one write). `vestige connect` writes the rest.",
            vestige_mcp::auto_connect::MAX_AUTO_EDGES
        );
    }
}

/// Findings across `texts`, each (kind, fingerprint) once.
fn credential_findings<'a>(
    texts: impl IntoIterator<Item = &'a str>,
    include_suspected: bool,
) -> Vec<vestige_core::SecretFinding> {
    let mut findings: Vec<vestige_core::SecretFinding> = Vec::new();
    for text in texts {
        for finding in scan_secrets(text) {
            if !findings.contains(&finding) {
                findings.push(finding);
            }
        }
    }
    findings
        .retain(|finding| include_suspected || finding.confidence == SecretConfidence::Blocking);
    findings
}

/// Read-only audit of already-persisted text for credential shapes.
///
/// On a Strata log it covers every record the log holds: live, suppressed and
/// retired memories (their bytes stay in the append-only log), scopes,
/// provenance, tags, and intentions. Deliberately emits IDs, detector
/// classes, and short fingerprints only. It never prints the matching
/// content, source, or surrounding context.
fn run_scan_secrets(
    include_suspected: bool,
    json_output: bool,
    limit: Option<usize>,
) -> anyhow::Result<()> {
    let storage = open_storage()?;
    let mut scanned = 0_usize;
    let mut hits = Vec::new();

    let hit_json = |id: &str,
                    record_kind: &str,
                    retired: bool,
                    created_at: chrono::DateTime<chrono::Utc>,
                    findings: Vec<vestige_core::SecretFinding>| {
        serde_json::json!({
            "nodeId": id,
            "recordKind": record_kind,
            "retired": retired,
            "createdAt": created_at.to_rfc3339(),
            "findings": findings.into_iter().map(|finding| serde_json::json!({
                "kind": finding.kind.as_str(),
                "confidence": finding.confidence.to_string(),
                "fingerprint": finding.fingerprint,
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
            let record_kind = match record.kind {
                vestige_mcp::strata_memory::AuditKind::Memory => "memory",
                vestige_mcp::strata_memory::AuditKind::Intention => "intention",
            };
            hits.push(hit_json(
                &record.id,
                record_kind,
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
        loop {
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
                if let Some(envelope) = node.source_envelope.as_ref() {
                    texts.extend(
                        [
                            envelope.source_url.as_deref(),
                            envelope.source_project.as_deref(),
                            envelope.source_type.as_deref(),
                            envelope.source_author.as_deref(),
                        ]
                        .into_iter()
                        .flatten(),
                    );
                }
                let findings = credential_findings(texts, include_suspected);
                if findings.is_empty() {
                    continue;
                }
                hits.push(hit_json(
                    &node.id,
                    "memory",
                    false,
                    node.created_at,
                    findings,
                ));
                if limit.is_some_and(|max| hits.len() >= max) {
                    break;
                }
            }

            if limit.is_some_and(|max| hits.len() >= max) {
                break;
            }
        }
    }

    if json_output {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "scanned": scanned,
                "hits": hits,
                "truncated": limit.is_some_and(|max| hits.len() >= max),
            }))?
        );
    } else if hits.is_empty() {
        println!("No potential credentials found across {scanned} records.");
    } else {
        println!(
            "Potential credentials found in {} of {scanned} scanned records:",
            hits.len()
        );
        for hit in &hits {
            let node_id = hit["nodeId"].as_str().unwrap_or("unknown");
            let note = match (hit["recordKind"].as_str(), hit["retired"].as_bool()) {
                (Some("intention"), _) => " | intention",
                (_, Some(true)) => " | suppressed or retired",
                _ => "",
            };
            for finding in hit["findings"].as_array().into_iter().flatten() {
                println!(
                    "{node_id} | {} | {} | {}{note}",
                    finding["kind"].as_str().unwrap_or("unknown"),
                    finding["confidence"].as_str().unwrap_or("unknown"),
                    finding["fingerprint"].as_str().unwrap_or("unknown"),
                );
            }
        }
        if is_strata(&storage) {
            // Erasure is withheld on the append-only log: suppress hides a
            // memory from reads, but its bytes stay in log/ and in backups.
            println!(
                "Rotate live credentials. On a Strata log the memory's bytes stay in the append-only log (and in every backup of it): suppress hides it from reads, and erasure is withheld in 4.0, so treat these credentials as exposed."
            );
        } else {
            println!("Rotate live credentials, then remove or replace affected memories manually.");
        }
    }

    Ok(())
}

/// The CLI and MCP share one planner and receipt/undo path. A running MCP
/// owner executes the request so a connected agent never causes a lock error.
#[allow(
    clippy::too_many_arguments,
    reason = "CLI backfill handler maps flat clap subcommand flags cleanly"
)]
#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
fn run_backfill(
    trigger: Option<String>,
    receipt: Option<String>,
    failure_id: Option<String>,
    manual: bool,
    lookback_days: i64,
    dry_run: bool,
    scope: String,
    json: bool,
) -> anyhow::Result<()> {
    let mut args = serde_json::json!({"scope":scope,"manual":manual,
        "lookback_days":lookback_days,"dry_run":dry_run});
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
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    let result = if take_cli_lock(&dir)? {
        let storage = open_storage()?;
        rt.block_on(vestige_mcp::tools::backfill::execute(&storage, Some(args)))
            .map_err(anyhow::Error::msg)?
    } else {
        rt.block_on(vestige_mcp::attach::call_tool(&dir, "backfill", args))?
    };
    if !json {
        println!(
            "Retroactive Salience Backfill — exact shared entities; salience, not causal proof"
        );
    }
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}

/// Run a causal walk from the CLI: explicit start points -> exact mechanism
/// edges -> ranked suspect change records. Mirrors the MCP `causal_walk`
/// tool (same core engine); `--json` prints the raw result for tooling.
/// `--git-repo` with `--worked-in` and `--broke-in` limits commit candidates
/// to `git rev-list --first-parent worked_in..broke_in`.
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
    json: bool,
) -> anyhow::Result<()> {
    use vestige_core::advanced::causal_walk as cw;

    let storage = open_storage()?;
    let node_id = node_id
        .map(|id| id.trim().to_string())
        .filter(|id| !id.is_empty());
    if is_strata(&storage) {
        // ci_run is not a recorded edge. stack_frame and failing_test resolve
        // by exact path once ingest_repo has recorded the file. A complete
        // version range is a local `git rev-list --first-parent`, not a name
        // search, so it is not refused for lack of --node-id.
        let version_flags = [git_repo.is_some(), worked_in.is_some(), broke_in.is_some()];
        if version_flags.iter().any(|given| *given) && !version_flags.iter().all(|given| *given) {
            anyhow::bail!(
                "causal-walk: a version range needs --git-repo, --worked-in and --broke-in together"
            );
        }
        let complete_range = version_flags.iter().all(|given| *given);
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
        let mut start_points: Vec<serde_json::Value> = Vec::new();
        if let Some(name) = &failing_test {
            start_points.push(
                serde_json::json!({"kind": "failing_test", "name": name, "node_id": node_id}),
            );
        }
        if let Some(frame) = &stack_frame {
            start_points.push(
                serde_json::json!({"kind": "stack_frame", "frame": frame, "node_id": node_id}),
            );
        }
        if let Some(run_id) = &ci_run {
            start_points
                .push(serde_json::json!({"kind": "ci_run", "run_id": run_id, "node_id": node_id}));
        }
        if let (Some(worked), Some(broke), Some(repo)) = (&worked_in, &broke_in, &git_repo) {
            start_points.push(serde_json::json!({
                "kind": "version_range",
                "worked_in": worked,
                "broke_in": broke,
                "repo": repo.display().to_string(),
                "node_id": node_id,
            }));
        }
        // --node-id with no descriptive start point, or an explicit
        // --logged-write, is a plain walk from that memory.
        if start_points.is_empty()
            && let Some(id) = &node_id
        {
            start_points.push(serde_json::json!({"kind": "logged_write", "node_id": id}));
        }
        if let Some(id) = &logged_write {
            start_points.push(serde_json::json!({"kind": "logged_write", "node_id": id}));
        }
        return run_causal_walk_strata(&storage, start_points, scope, json);
    }

    // Assemble start points; the walk refuses (needs_report) rather than
    // guessing when none resolve. A --node-id rides on every start point given
    // and stands alone as a logged_write when there is none.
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

    if json {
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
        println!("{}", serde_json::to_string_pretty(&payload)?);
        return Ok(());
    }

    println!("{}", "=== Causal Walk ===".magenta().bold());
    println!(
        "  {} hypotheses, not proven causes — investigate before attributing cause",
        "note:".dimmed()
    );
    println!();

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
            "  {} {}",
            "anchors:".dimmed(),
            cause.shared_anchors.join(", ")
        );
        println!();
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

/// Causal walk on a Strata log: the MCP `causal_walk` tool's recorded-edge
/// path, a bounded backward BFS from one memory over recorded causal edges.
/// Read-only: nothing is persisted, whatever --no-promote says.
#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
fn run_causal_walk_strata(
    storage: &Arc<Storage>,
    start_points: Vec<serde_json::Value>,
    scope: String,
    json: bool,
) -> anyhow::Result<()> {
    let args = serde_json::json!({ "scope": scope, "start_points": start_points });
    let rt = tokio::runtime::Runtime::new()?;
    let result = rt
        .block_on(vestige_mcp::tools::causal_walk::execute(
            storage,
            Some(args),
        ))
        .map_err(anyhow::Error::msg)?;

    if json {
        println!("{}", serde_json::to_string_pretty(&result)?);
        return Ok(());
    }

    println!("{}", "=== Causal Walk ===".magenta().bold());
    println!(
        "  {} backward over recorded causal edges only (closed_by, corrects, derived_from, evidence_of, touched); hypotheses, not proven causes",
        "note:".dimmed()
    );
    println!();

    if let Some(report) = result
        .get("needs_report")
        .and_then(serde_json::Value::as_object)
    {
        println!("{}", "NEEDS REPORT (the walk refused):".yellow().bold());
        for missing in report
            .get("missing")
            .and_then(|m| m.as_array())
            .into_iter()
            .flatten()
        {
            println!("  {} {}", "!".red(), missing.as_str().unwrap_or("?"));
        }
        if let Some(detail) = report.get("detail").and_then(|d| d.as_str()) {
            println!("  {detail}");
        }
        println!(
            "{} {}",
            "Provide:".white(),
            "--node-id <memory-id> (or --logged-write <memory-id>)".cyan()
        );
        return Ok(());
    }

    let preview = |value: &serde_json::Value| truncate(value.as_str().unwrap_or(""), 100);
    if let Some(start) = result
        .get("nodes")
        .and_then(serde_json::Value::as_array)
        .and_then(|nodes| nodes.first())
    {
        println!(
            "{} {}  {}",
            "Start:".white().bold(),
            start
                .get("id")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("?"),
            preview(start.get("content").unwrap_or(&serde_json::Value::Null)).dimmed()
        );
        println!();
    }
    let causes = result
        .get("causes")
        .and_then(serde_json::Value::as_array)
        .cloned()
        .unwrap_or_default();
    let ranking = result.get("ranking").unwrap_or(&serde_json::Value::Null);
    if causes.is_empty() {
        println!(
            "{}",
            "No recorded causal edge leads upstream from this memory.".dimmed()
        );
    } else if let Some(order) = ranking.get("order").and_then(serde_json::Value::as_str) {
        println!(
            "{} {} (scope: {} memories)",
            "Order:".white().bold(),
            order,
            ranking
                .get("scope_size")
                .unwrap_or(&serde_json::Value::Null)
        );
        println!();
    }
    // `kind:value (N of M)`: an identity and how many memories of the scope
    // record it.
    let scope_size = ranking
        .get("scope_size")
        .unwrap_or(&serde_json::Value::Null);
    let with_carriers = |entries: &serde_json::Value| -> Vec<String> {
        entries
            .as_array()
            .into_iter()
            .flatten()
            .map(|entry| {
                format!(
                    "{} ({} of {})",
                    entry["identity"].as_str().unwrap_or("?"),
                    entry["carriers"],
                    scope_size
                )
            })
            .collect()
    };
    for (rank, cause) in causes.iter().enumerate() {
        // These two lines are parsed by other tools (`#<n> <id> depth <d>`,
        // then the content preview). Anything new goes below them.
        println!(
            "{} {} depth {}",
            format!("#{}", rank + 1).green().bold(),
            cause["id"].as_str().unwrap_or("?"),
            cause["depth"]
        );
        println!("  {}", preview(&cause["content"]));
        if let Some(structure) = cause.get("structure").filter(|value| value.is_object()) {
            println!(
                "  structure: sha {} reverted_after_failure={} blame={} hunk={} edge={}",
                structure["sha"].as_str().unwrap_or("—"),
                structure["revertedAfterFailure"],
                structure["blameOfLine"],
                structure["touchedFailingHunk"],
                structure["edge"].as_str().unwrap_or("—")
            );
        }
        if cause["joined_on"].is_array() {
            // Depth 1 is linked to the start itself; a deeper memory is only
            // compared with it.
            let label = if cause["depth"] == 1 {
                "joined on:"
            } else {
                "shares with the start:"
            };
            let shared = with_carriers(&cause["joined_on"]);
            if shared.is_empty() {
                println!("  {label} no exact identity (reached over the recorded edge(s) below)");
            } else {
                println!("  {label} {}", shared.join(", "));
            }
            let hubs = with_carriers(&cause["not_counted_hub_tags"]);
            if !hubs.is_empty() {
                println!(
                    "  not counted (hub tag, more than half the scope carries it): {}",
                    hubs.join(", ")
                );
            }
        }
        for hop in cause["path"].as_array().into_iter().flatten() {
            println!(
                "  {} {} -[{}]-> {}",
                "->".cyan(),
                hop["source_id"].as_str().unwrap_or("?"),
                hop["link_type"].as_str().unwrap_or("?"),
                hop["target_id"].as_str().unwrap_or("?")
            );
        }
        println!();
    }
    // The touched edges the walk saw and did not follow, and why.
    if let Some(held) = result.get("not_followed").filter(|v| v.is_object()) {
        println!(
            "  {} {} touched edge(s) lead on from the memories above to {} other memor{}. A path follows at most one touched edge: two memories naming the same thing is a lead, and it does not chain.",
            "not followed:".yellow(),
            held.get("touched_edges")
                .unwrap_or(&serde_json::Value::Null),
            held["memories"],
            if held["memories"] == 1 { "y" } else { "ies" }
        );
        let shared: Vec<String> = held["shared"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|entry| {
                format!(
                    "{} ({} of {}) on {} edge(s)",
                    entry["identity"].as_str().unwrap_or("?"),
                    entry["carriers"],
                    held["scope_size"],
                    entry["edges"]
                )
            })
            .collect();
        if !shared.is_empty() {
            let more = held["shared_identities"]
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
        if held["no_counted_identity"].as_u64().unwrap_or(0) > 0 {
            println!(
                "    {} of those edges join memories that share no exact identity, or only hub tags",
                held["no_counted_identity"]
            );
        }
        // The memories behind those edges, numbered after the causes so a
        // tool that tests hypotheses (`vestige prove`) can take them as its
        // farther leads. Same two parsed lines as a cause.
        let held_leads = held["held"].as_array().cloned().unwrap_or_default();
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
                    lead["memory"].as_str().unwrap_or("?"),
                    lead["depth"]
                );
                println!("  {}", preview(&lead["content"]));
                let shared = with_carriers(&lead["shared"]);
                println!(
                    "  held behind {}: {}",
                    lead["from"].as_str().unwrap_or("?"),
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
    if result.get("truncated").and_then(serde_json::Value::as_bool) == Some(true) {
        let bounds = result.get("bounds").unwrap_or(&serde_json::Value::Null);
        println!(
            "  {} stopped at the walk bounds (depth {}, {} nodes); more recorded causes lie beyond",
            "truncated:".yellow(),
            bounds.get("max_depth").unwrap_or(&serde_json::Value::Null),
            bounds.get("max_nodes").unwrap_or(&serde_json::Value::Null)
        );
    }
    println!(
        "  {}",
        "(read-only: a Strata walk persists nothing)".dimmed()
    );
    Ok(())
}

/// Normalized remote identity for a repo: `git config remote.origin.url`
/// stripped of protocol and `.git` (`https://github.com/a/b.git`,
/// `git@github.com:a/b` -> `github.com/a/b`). None when no remote is set.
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
    if url.is_empty() {
        return None;
    }
    let stripped = url
        .trim_start_matches("https://")
        .trim_start_matches("http://")
        .trim_start_matches("git@")
        .trim_start_matches("ssh://")
        .trim_end_matches(".git")
        .replace(':', "/");
    Some(stripped)
}

/// Ingest git commits as memory records. Each commit becomes one event whose
/// content carries the files, module dirs and hunk-header symbols — the
/// query-time entity extractor turns those into the causal join keys. Records
/// upsert on `(git, "<repo>#<sha>")`, so re-running is free, and created_at is
/// the commit time so the backward reach is exact.
#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
fn run_ingest_git(
    path: PathBuf,
    since: Option<String>,
    until: Option<String>,
    max_commits: usize,
    json: bool,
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
    // Identity = remote URL (normalized), not the directory basename: two
    // clones named "vestige" in different paths would otherwise share one
    // source-key namespace and project tag.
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
    if !out.status.success() {
        anyhow::bail!("git log failed: {}", String::from_utf8_lossy(&out.stderr));
    }
    let commits =
        vestige_core::advanced::git_records::parse_git_log(&String::from_utf8_lossy(&out.stdout));

    let mut created = 0usize;
    let mut updated = 0usize;
    let mut unchanged = 0usize;
    for c in &commits {
        // non_exhaustive: default-then-mutate is the only cross-crate construction
        let mut envelope = SourceEnvelope::default();
        envelope.source_system = Some(vestige_core::advanced::git_records::SOURCE_SYSTEM.into());
        envelope.source_id = Some(format!("{repo_name}#{}", c.sha));
        envelope.source_updated_at = Some(c.time);
        envelope.content_hash = Some(format!("git-{}", c.sha));
        envelope.synced_at = Some(Utc::now());
        envelope.source_project = Some(repo_name.clone());
        envelope.source_type = Some("commit".into());
        let input = IngestInput {
            content: vestige_core::advanced::git_records::record_content(c),
            node_type: "event".to_string(),
            source: Some("git".to_string()),
            sentiment_score: 0.0,
            sentiment_magnitude: 0.0,
            tags: vec![
                vestige_core::advanced::git_records::COMMIT_TAG.to_string(),
                repo_name.clone(),
            ],
            valid_from: Some(c.time),
            valid_until: None,
            validity_inferred: false,
            source_envelope: Some(envelope),
        };
        let result = storage.upsert_by_source(input)?;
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
    if json {
        println!(
            "{}",
            serde_json::json!({
                "repo": repo_display,
                "repo_identity": repo_name,
                "commits_seen": commits.len(),
                "created": created,
                "updated": updated,
                "unchanged": unchanged,
            })
        );
    } else {
        println!("{}", "=== Vestige Ingest Git ===".cyan().bold());
        println!();
        println!("{}: {}", "Repo".white().bold(), repo_display);
        println!("{}: {}", "Identity".white().bold(), repo_name);
        println!("{}: {}", "Commits seen".white().bold(), commits.len());
        println!("{}: {}", "Created".white().bold(), created);
        println!("{}: {}", "Updated".white().bold(), updated);
        println!("{}: {}", "Unchanged".white().bold(), unchanged);
    }
    Ok(())
}

/// One candidate `touched` edge: the earlier memory as the source, the
/// later one as the target (positions in the scanned, oldest-first list),
/// with the exact identities both record (`kind:value`).
struct ConnectPair {
    source: usize,
    target: usize,
    shared: Vec<String>,
}

/// Create typed edges between memories that record the same exact identity.
///
/// Memories ingested one by one used to land as isolated nodes: tags, no
/// edges, so `causal-walk --logged-write` said no recorded causal edge leads
/// upstream even when two memories recorded the same `src/path.py`. The
/// ingest path now runs its share of this automatically
/// (`vestige_mcp::auto_connect`, on the memories a save just wrote); this
/// command remains the full-scan catch-up, joining the pairs an ingest left
/// unlinked: the ones past a write's edge budget, the ones written before
/// auto-connect existed, and the ones between memories neither of which was
/// the one being saved. It extracts the exact identities of every memory in
/// the scope (`auto_connect::extract_identities`: tags, file paths, commit
/// shas, issue references, URLs; no words, no ML, no similarity) and writes
/// a `touched` edge for each pair sharing at least `--min-shared` of them,
/// through `Storage::save_connection`, which on a Strata log is
/// `StrataStore::save_connection` behind the gate. A tag joins whole or not
/// at all (`auto_connect::scan_skipped_tags`): a hub tag, carried by more
/// than half the scope, is skipped, and so is a tag whose pairs alone exceed
/// `--max-edges`; each is named with its carrier count and the reason. Every
/// pair is printed with the identities that joined it.
///
/// Direction follows the walk's rule for `touched` (causal_walk.rs: the
/// source is the earlier record, so from the target the walk goes to the
/// source): the older memory of a pair is the source. Pairs already joined
/// by a recorded edge — either direction — are skipped, so re-running is
/// free.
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
    println!("{}", "=== Vestige Connect ===".cyan().bold());
    println!();

    let storage = open_storage()?;
    let mut nodes = fetch_nodes_in_scope(&storage, &scope)?;
    // Oldest first, so a pair's source is its earlier memory.
    nodes.sort_by(|a, b| a.created_at.cmp(&b.created_at).then(a.id.cmp(&b.id)));

    println!("{}: {}", "Scope".white().bold(), scope);
    println!("{}: {}", "Memories scanned".white().bold(), nodes.len());

    if nodes.len() < 2 {
        println!();
        println!(
            "{}",
            "Nothing to connect: fewer than two memories in this scope.".green()
        );
        return Ok(());
    }

    let identity_sets: Vec<std::collections::BTreeSet<Identity>> = nodes
        .iter()
        .map(|node| {
            auto_connect::extract_identities(&node.content, &node.tags)
                .into_iter()
                .collect()
        })
        .collect();

    // The guard against a quadratic blow-up: a tag on N memories joins
    // N * (N - 1) / 2 pairs. A hub tag (more than half the scope carries it)
    // and a tag whose pairs alone exceed this pass's --max-edges budget are
    // skipped whole, and each is named with its carrier count and the reason.
    let skipped_tags =
        auto_connect::scan_skipped_tags(nodes.iter().map(|node| node.tags.as_slice()), max_edges);
    let common_tags: std::collections::BTreeMap<String, usize> = skipped_tags
        .iter()
        .map(|skipped| (skipped.tag.clone(), skipped.carriers))
        .collect();
    if !skipped_tags.is_empty() {
        println!(
            "{}: {}",
            "Tags skipped".white().bold(),
            skipped_tags
                .iter()
                .map(|skipped| {
                    format!(
                        "{} ({} of {}: {})",
                        skipped.tag, skipped.carriers, skipped.scope_size, skipped.reason
                    )
                })
                .collect::<Vec<_>>()
                .join(", ")
        );
    }

    // Pairs already joined by any recorded edge (either direction) are left
    // alone: re-running connect must not stack parallel edges.
    let joined: HashSet<(String, String)> = storage
        .get_all_connections()?
        .into_iter()
        .filter_map(|edge| {
            (edge.source_id != edge.target_id).then(|| {
                if edge.source_id < edge.target_id {
                    (edge.source_id, edge.target_id)
                } else {
                    (edge.target_id, edge.source_id)
                }
            })
        })
        .collect();

    // Which memories record each identity that may join (skipped tags left
    // out), as positions in `nodes`, ascending. Only memories that share one
    // are compared, so the scan costs the pairs that share something, not
    // every pair of the scope.
    let mut recorded_by: std::collections::BTreeMap<&Identity, Vec<usize>> =
        std::collections::BTreeMap::new();
    for (position, set) in identity_sets.iter().enumerate() {
        for identity in set {
            if identity.kind == auto_connect::IdentityKind::Tag
                && common_tags.contains_key(&identity.value)
            {
                continue;
            }
            recorded_by.entry(identity).or_default().push(position);
        }
    }

    // An edge needs at least one shared identity; --min-shared 0 is read as 1.
    let min_shared = min_shared.max(1);
    // Every candidate pair is counted; only the first --max-edges are kept,
    // oldest source first, then oldest target.
    let mut candidate_pairs = 0usize;
    let mut pairs: Vec<ConnectPair> = Vec::new();
    for (i, node) in nodes.iter().enumerate() {
        let Some(set_i) = identity_sets.get(i) else {
            continue;
        };
        let mut partners: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
        for identity in set_i {
            if let Some(positions) = recorded_by.get(identity) {
                let later = positions.partition_point(|position| *position <= i);
                if let Some(tail) = positions.get(later..) {
                    partners.extend(tail);
                }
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

    println!("{}: {}", "Candidate pairs".white().bold(), candidate_pairs);
    println!();

    let capped = candidate_pairs > max_edges;

    if pairs.is_empty() {
        println!(
            "{}",
            "No new edges: no memory pair shares an exact identity that is not already joined by a recorded edge."
                .green()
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
        println!();
        println!(
            "{}",
            format!(
                "Dry run: {} touched edge(s) would be created. Re-run without --dry-run to write them.",
                pairs.len()
            )
            .yellow()
            .bold()
        );
        return Ok(());
    }

    let now = Utc::now();
    let mut created = 0usize;
    let mut errors = 0usize;
    for pair in &pairs {
        let (Some(source), Some(target)) = (nodes.get(pair.source), nodes.get(pair.target)) else {
            continue;
        };
        // strength 0.5 -> strength_milli 500: a co-touch is a moderate link.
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
                    "  {} Failed to connect {} -> {}: {}",
                    "ERR".red(),
                    source.id,
                    target.id,
                    err
                );
                errors += 1;
            }
        }
    }

    println!();
    if capped {
        println!(
            "{} stopped at the --max-edges cap ({max_edges}); more candidate pairs remain.",
            "truncated:".yellow()
        );
    }
    println!(
        "{}",
        format!(
            "Connect complete: {}/{} touched edge(s) created{}",
            created,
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

/// Fetch every node in one scope using pagination (the scoped sibling of
/// [`fetch_all_nodes`]; connect keeps its edges within one scope, the same
/// invariant `check_links` enforces for declared links).
fn fetch_nodes_in_scope(
    storage: &Arc<Storage>,
    scope: &str,
) -> anyhow::Result<Vec<vestige_core::KnowledgeNode>> {
    let mut all_nodes = Vec::new();
    let page_size = 500;
    let mut offset = 0;

    loop {
        let batch = storage.get_all_nodes_in_scope(scope, page_size, offset)?;
        let batch_len = batch.len();
        all_nodes.extend(batch);
        if batch_len < usize::try_from(page_size).unwrap_or(0) {
            break;
        }
        offset += page_size;
    }

    Ok(all_nodes)
}

/// `vestige hook session-start`. Fail open by construction: the work runs on
/// its own thread and only a finished answer within `timeout_ms` is printed;
/// anything else prints nothing. The process always exits 0, so a harness
/// never sees this hook fail.
fn run_hook_session_start(
    max_items: usize,
    max_bytes: usize,
    timeout_ms: u64,
    repo_tag: bool,
) -> anyhow::Result<()> {
    let limits = vestige_mcp::rules_hook::Limits {
        max_items: max_items.max(1),
        // Under the harness's 10,000-character context cap.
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

/// The hook's stdout line, or `None` for nothing to say (or nothing that
/// could be read).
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
    let cwd = input.cwd.clone().or_else(|| env::current_dir().ok())?;
    let data_dir = cli_data_dir().ok()?;
    // Never create a store: no log, no rules.
    if !data_dir.join("log").is_dir() {
        return None;
    }
    let mut tags = rules_hook::rule_tags(&cwd, repo_tag);
    // The rule block lists only the session's rule tags. The two below feed
    // the rulebook's owner sections and the rules-file flags; they are read
    // in the same pass but are not rules to restate.
    let rule_tag_count = tags.len();
    for extra in [
        vestige_mcp::rulebook::OWNER_TAG,
        vestige_mcp::rulebook::RUN_FAILED_TAG,
    ] {
        if !tags.iter().any(|tag| tag == extra) {
            tags.push(extra.to_string());
        }
    }
    let resolved = resolve_rule_tags(&data_dir, &tags, deadline)?;
    let owner: Vec<&str> = resolved
        .iter()
        .filter(|(tag, _)| tag == vestige_mcp::rulebook::OWNER_TAG)
        .flat_map(|(_, nodes)| nodes.iter().map(|node| node.content.as_str()))
        .collect();
    let failed: Vec<(String, String)> = resolved
        .iter()
        .filter(|(tag, _)| tag == vestige_mcp::rulebook::RUN_FAILED_TAG)
        .flat_map(|(_, nodes)| {
            nodes
                .iter()
                .map(|node| (node.content.trim().to_string(), node.id.clone()))
        })
        .collect();
    let rules = rules_hook::render_context(
        resolved.get(..rule_tag_count).unwrap_or(&resolved),
        &input.source,
        limits,
    );
    let flags = rules_hook::rules_file_flags(&cwd, &failed);
    let context = vestige_mcp::rulebook::inject(&owner, rules.as_deref(), &flags, limits.max_bytes);
    serde_json::to_string(&rules_hook::hook_output(&context)).ok()
}

/// Each tag through `recall` `handle`, exactly as the MCP tool resolves it:
/// through the server that holds the store, or the log directly when no
/// process does. A tag that does not resolve as a tag contributes nothing.
fn resolve_rule_tags(
    data_dir: &Path,
    tags: &[String],
    deadline: std::time::Instant,
) -> Option<Vec<(String, Vec<vestige_mcp::rules_hook::RuleNode>)>> {
    use vestige_mcp::rules_hook::nodes_from_recall;

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .ok()?;
    let mut resolved = Vec::with_capacity(tags.len());
    if take_cli_lock(data_dir).ok()? {
        // No server holds the store: this process is its reader. Opened
        // directly, never through `open_storage`, so no v3 upgrade runs.
        let storage = vestige_mcp::strata_memory::open(data_dir).ok()?;
        let cognitive = Arc::new(tokio::sync::Mutex::new(
            vestige_mcp::cognitive::CognitiveEngine::new(),
        ));
        for tag in tags {
            let value = rt
                .block_on(vestige_mcp::tools::recall::execute(
                    &storage,
                    &cognitive,
                    &vestige_core::OutputConfig::default(),
                    Some(serde_json::json!({ "handle": tag })),
                ))
                .unwrap_or_default();
            resolved.push((tag.clone(), nodes_from_recall(&value)));
        }
        return Some(resolved);
    }
    // A server holds the store. One that has just started may not take
    // attaches yet, so a refused attach is retried until the deadline.
    for tag in tags {
        let value = loop {
            let left = deadline.checked_duration_since(std::time::Instant::now())?;
            // The timer is made inside the runtime: it needs its reactor.
            let answer = rt.block_on(async {
                tokio::time::timeout(
                    left,
                    vestige_mcp::attach::call_tool(
                        data_dir,
                        "recall",
                        serde_json::json!({ "handle": tag }),
                    ),
                )
                .await
            });
            match answer {
                Ok(Ok(value)) => break value,
                Ok(Err(err)) if err.kind() == std::io::ErrorKind::NotConnected => {
                    std::thread::sleep(left.min(std::time::Duration::from_millis(200)));
                }
                Ok(Err(_)) => break serde_json::Value::Null,
                Err(_) => return None,
            }
        };
        resolved.push((tag.clone(), nodes_from_recall(&value)));
    }
    Some(resolved)
}

/// Recall by exact handle (both stores), or by free text through the real
/// deep_reference engine (legacy SQLite stores only).
fn run_recall(
    query: Option<String>,
    handle: Option<String>,
    depth: i64,
    json: bool,
) -> anyhow::Result<()> {
    use vestige_mcp::cognitive::CognitiveEngine;

    let storage = open_storage()?;
    let rt = tokio::runtime::Runtime::new()?;

    // Handle mode goes through the MCP recall tool's `handle` argument, so
    // the CLI resolves exactly what the tool resolves.
    let recall_handle = |args: serde_json::Value| -> anyhow::Result<serde_json::Value> {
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
        let value = recall_handle(serde_json::json!({ "handle": handle }))?;
        return print_handle_recall(&handle, &value, json);
    }
    let query = query.context("pass a QUERY or --handle")?;

    if is_strata(&storage) {
        // Exact-token ranking over stored text. An exact id or tag passed as
        // the query still resolves as a handle inside the same call.
        let value = recall_handle(serde_json::json!({ "query": query }))?;
        return print_handle_recall(&query, &value, json);
    }

    let result = rt.block_on(async {
        let cognitive = Arc::new(tokio::sync::Mutex::new(CognitiveEngine::new()));
        {
            let mut cog = cognitive.lock().await;
            cog.hydrate(&storage);
        }
        let args = serde_json::json!({ "query": query, "depth": depth });
        vestige_mcp::tools::cross_reference::execute(&storage, &cognitive, Some(args)).await
    });

    let value = result.map_err(|e| anyhow::anyhow!("recall error: {e}"))?;

    if json {
        println!("{}", serde_json::to_string_pretty(&value)?);
        return Ok(());
    }

    // Human-readable summary of the real engine output.
    let conf = value
        .get("confidence")
        .and_then(serde_json::Value::as_f64)
        .unwrap_or(0.0);
    let intent = value
        .get("intent")
        .and_then(|v| v.as_str())
        .unwrap_or("Synthesis");
    let analyzed = value
        .get("memoriesAnalyzed")
        .and_then(serde_json::Value::as_i64)
        .unwrap_or(0);

    println!(
        "{}  intent={}  confidence={:.0}%  memories_analyzed={}",
        "Recall".cyan().bold(),
        intent,
        conf * 100.0,
        analyzed
    );

    if let Some(rec) = value.get("recommended") {
        let ans = rec
            .get("answer_preview")
            .or_else(|| rec.get("preview"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if !ans.is_empty() {
            println!("\n{}", "Recommended:".white().bold());
            for line in ans.lines().take(6) {
                println!("  {line}");
            }
        }
    }

    if let Some(ev) = value.get("evidence").and_then(|v| v.as_array()) {
        println!("\n{} ({})", "Evidence".white().bold(), ev.len());
        for (i, e) in ev.iter().take(5).enumerate() {
            let pv = e
                .get("preview")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .replace('\n', " ");
            let pv: String = pv.chars().take(78).collect();
            println!("  {}. {}", i + 1, pv);
        }
    }

    Ok(())
}

/// Most resolved memories printed for one handle; --json prints every one.
const HANDLE_PRINT_LIMIT: usize = 20;

/// Render the MCP recall tool's handle payload. An ambiguous or unmatched
/// handle is an error (non-zero exit), after the JSON when --json is set.
fn print_handle_recall(handle: &str, value: &serde_json::Value, json: bool) -> anyhow::Result<()> {
    if json {
        println!("{}", serde_json::to_string_pretty(value)?);
    }
    let candidates: Vec<&str> = value["candidates"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|c| c["id"].as_str())
        .collect();
    match value["error"].as_str() {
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
    if json {
        return Ok(());
    }

    let nodes = value["nodes"].as_array().cloned().unwrap_or_default();
    println!(
        "{}  handle={}  kind={}  exact={}  {} memor{}",
        "Recall".cyan().bold(),
        handle,
        value["kind"].as_str().unwrap_or("?"),
        value["exact"],
        nodes.len(),
        if nodes.len() == 1 { "y" } else { "ies" }
    );
    for node in nodes.iter().take(HANDLE_PRINT_LIMIT) {
        let tags: Vec<&str> = node["tags"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|t| t.as_str())
            .collect();
        println!();
        println!(
            "{}  [{}]  {} {}",
            node["id"].as_str().unwrap_or("?").white().bold(),
            node["type"].as_str().unwrap_or("?"),
            "tags:".dimmed(),
            tags.join(", ")
        );
        println!(
            "  {}",
            truncate(node["content"].as_str().unwrap_or(""), 300)
        );
    }
    if nodes.len() > HANDLE_PRINT_LIMIT {
        println!();
        println!(
            "  {} ... and {} more (pass --json for every memory)",
            "".dimmed(),
            nodes.len() - HANDLE_PRINT_LIMIT
        );
    }

    let neighbors = value["neighbors"].as_array().cloned().unwrap_or_default();
    println!();
    println!(
        "{} ({})",
        "Recorded edges, one hop".white().bold(),
        neighbors.len()
    );
    for edge in &neighbors {
        println!(
            "  {} -[{}]-> {}  {}",
            edge["from"].as_str().unwrap_or("?"),
            edge["link_type"].as_str().unwrap_or("?"),
            edge["to"].as_str().unwrap_or("?"),
            truncate(
                edge.get("node")
                    .and_then(|n| n.get("content"))
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or(""),
                70
            )
            .dimmed()
        );
    }
    Ok(())
}

/// Project the durable subset of a scope into a fenced rule-file region.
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
    json: bool,
) -> anyhow::Result<()> {
    use vestige_core::projection::{self, ProjectionFormat, ProjectionOptions};

    let format = ProjectionFormat::parse(&format)
        .ok_or_else(|| anyhow::anyhow!("unknown format '{format}'; use claude-md or memory-md"))?;
    let storage = open_storage()?;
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
        std::fs::read_to_string(&out)?
    } else {
        String::new()
    };
    let new_text = projection::splice(&existing, &projection.region);
    let diff = projection::line_diff(&existing, &new_text);
    let (added, removed) = projection::diff_summary(&diff);

    if write && (added > 0 || removed > 0) {
        projection::write_projection(&out, existed.then_some(existing.as_str()), &new_text)?;
    }

    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "path": out.display().to_string(),
                "format": format.label(),
                "scope": scope,
                "itemCount": projection.items.len(),
                "items": projection.items.iter().map(|i| serde_json::json!({
                    "id": i.id, "nodeType": i.node_type, "tags": i.tags,
                })).collect::<Vec<_>>(),
                "added": added,
                "removed": removed,
                "written": write && (added > 0 || removed > 0),
            }))?
        );
        return Ok(());
    }

    if added == 0 && removed == 0 {
        println!(
            "{} already holds this projection ({} memories from scope {}); nothing to change.",
            out.display(),
            projection.items.len(),
            scope
        );
        return Ok(());
    }
    if write {
        println!(
            "Wrote {} memories from scope {} into the fenced region of {} (+{} -{} lines). Everything outside the fence is untouched.",
            projection.items.len(),
            scope,
            out.display(),
            added,
            removed
        );
    } else {
        println!(
            "Projection of {} memories from scope {} for {} (+{} -{} lines). Re-run with --write to apply; only the fenced region changes.\n",
            projection.items.len(),
            scope,
            out.display(),
            added,
            removed
        );
        print!("{}", projection::unified(&diff, 400));
    }
    Ok(())
}

/// `vestige compose` on a Strata log: GhostLink `propose`, proofs included.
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
    json: bool,
) -> anyhow::Result<()> {
    use vestige_mcp::strata_memory::ghostlink::{Lens, ProposeRequest, propose};
    let lens = Lens::parse(lens.as_deref()).map_err(|e| anyhow::anyhow!(e))?;
    let scope = scope.map(|s| s.trim().to_string());
    if scope.as_deref().is_some_and(str::is_empty) {
        anyhow::bail!("--scope must not be empty");
    }
    let tags: Vec<String> = tags.map_or_default(|t| {
        t.split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect()
    });
    let request = ProposeRequest {
        lens,
        scope: Some(scope.unwrap_or_else(|| vestige_core::DEFAULT_MEMORY_SCOPE.to_string())),
        tags,
        limit: usize::try_from(limit.clamp(1, 100)).unwrap_or(5),
        cursor: None,
        per_memory: strata::store::DEFAULT_PER_MEMORY_CAP,
    };
    let answer =
        propose(storage.as_ref(), &request).map_err(|e| anyhow::anyhow!("compose error: {e}"))?;
    let candidates = answer
        .get("candidates")
        .and_then(serde_json::Value::as_array)
        .cloned()
        .unwrap_or_default();
    if json {
        // The 4.0.0 `--json` contract: an array of pairs with a_id / b_id and
        // the legacy keys. Each pair also carries its lens, lane and proof.
        let pairs: Vec<serde_json::Value> = candidates
            .iter()
            .map(|c| {
                serde_json::json!({
                    "a_id": c["firstId"],
                    "b_id": c["secondId"],
                    "score": c["score"],
                    "novelty": c.get("noveltyScore").cloned().unwrap_or(serde_json::Value::Null),
                    "bridge": c.get("bridgeScore").cloned().unwrap_or(serde_json::Value::Null),
                    "trust": c.get("trustScore").cloned().unwrap_or(serde_json::Value::Null),
                    "a": c["firstPreview"],
                    "b": c["secondPreview"],
                    "shared_tags": [],
                    "question": c["compositionQuestion"],
                    "reason": c["reason"],
                    "lens": c["lens"],
                    "lane": c.get("lane").cloned().unwrap_or(serde_json::Value::Null),
                    "hops": c.get("hops").cloned().unwrap_or(serde_json::Value::Null),
                    "pathMin": c.get("pathMin").cloned().unwrap_or(serde_json::Value::Null),
                    "proof": c["proof"],
                })
            })
            .collect();
        if pairs.is_empty()
            && let Some(why) = answer
                .get("admission")
                .and_then(|a| a.get("emptyBecause"))
                .and_then(serde_json::Value::as_str)
        {
            eprintln!("compose: {why}");
        }
        println!("{}", serde_json::to_string_pretty(&pairs)?);
        return Ok(());
    }
    let scope_label = request.scope.as_deref().unwrap_or("user");
    if candidates.is_empty() {
        let why = answer
            .get("admission")
            .and_then(|a| a.get("emptyBecause"))
            .and_then(serde_json::Value::as_str)
            .unwrap_or("nothing qualifies under this lens");
        println!(
            "{}  {} lens: no pairs in scope {}: {}",
            "Compose".magenta().bold(),
            lens.as_str(),
            scope_label,
            why
        );
        return Ok(());
    }
    println!(
        "{}  {} lens: {} pair{} in scope {} (log seq {}; leads, not findings):\n",
        "Compose".magenta().bold(),
        lens.as_str(),
        candidates.len(),
        if candidates.len() == 1 { "" } else { "s" },
        scope_label,
        answer.get("headSeq").unwrap_or(&serde_json::Value::Null)
    );
    for (i, c) in candidates.iter().enumerate() {
        let score = c["score"]
            .as_f64()
            .map_or_else(|| "unmeasured".to_string(), |v| format!("{v:.2}"));
        println!(
            "{} {} / {}  [{}]",
            format!("{}.", i + 1).cyan().bold(),
            c["firstId"].as_str().unwrap_or("?"),
            c["secondId"].as_str().unwrap_or("?"),
            score
        );
        println!(
            "   A: {}",
            truncate(c["firstPreview"].as_str().unwrap_or(""), 70)
        );
        println!(
            "   B: {}",
            truncate(c["secondPreview"].as_str().unwrap_or(""), 70)
        );
        println!("   why: {}", c["reason"].as_str().unwrap_or(""));
        if let Some(path) = c
            .get("proof")
            .and_then(|p| p.get("path"))
            .and_then(serde_json::Value::as_array)
            .filter(|path| !path.is_empty())
        {
            // The proof itself: each recorded edge, in walk order.
            let mut line = path
                .first()
                .and_then(|s| s.get("from"))
                .and_then(serde_json::Value::as_str)
                .unwrap_or("?")
                .to_string();
            for step in path {
                let kind = step["kind"].as_str().unwrap_or("?");
                let arrow = if step["reversed"].as_bool().unwrap_or(false) {
                    format!(" <-{kind}- ")
                } else {
                    format!(" -{kind}-> ")
                };
                line.push_str(&arrow);
                line.push_str(step["to"].as_str().unwrap_or("?"));
            }
            println!("   path: {line}");
        }
        if let Some(q) = c["compositionQuestion"].as_str().filter(|q| !q.is_empty()) {
            println!("   Q: {q}");
        }
        println!();
    }
    Ok(())
}

/// Compose: list never-composed memory pairs.
fn run_compose(
    limit: i32,
    lens: Option<String>,
    tags: Option<String>,
    scope: Option<String>,
    json: bool,
) -> anyhow::Result<()> {
    let storage = open_storage()?;
    let strata = is_strata(&storage);
    if strata {
        return run_ghostlink_propose(&storage, limit, lens, tags, scope, json);
    }
    if lens.is_some() {
        anyhow::bail!(
            "--lens needs a Strata log (Vestige 4.0); a legacy SQLite store has one engine"
        );
    }

    let tag_vec: Option<Vec<String>> = tags.map(|t| {
        t.split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect()
    });
    let scope = scope.map(|s| s.trim().to_string());
    if scope.as_deref().is_some_and(str::is_empty) {
        anyhow::bail!("--scope must not be empty");
    }

    // The scoped call is the one the MCP `graph never_composed` action makes.
    // With no scope a Strata log lists `user` (its unscoped call lists
    // nothing), and a legacy SQLite store considers every scope, as before.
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

    if json {
        let arr: Vec<_> = candidates
            .iter()
            .map(|c| {
                serde_json::json!({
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
        println!("{}", serde_json::to_string_pretty(&arr)?);
        return Ok(());
    }

    if candidates.is_empty() {
        println!(
            "{}  no never-composed pairs in {} (try a wider --limit, another --scope, or remove --tags)",
            "Compose".magenta().bold(),
            scope_label
        );
        return Ok(());
    }

    println!(
        "{}  {} never-composed pair{} in {}, linked by recorded causal edges but never composed:\n",
        "Compose".magenta().bold(),
        candidates.len(),
        if candidates.len() == 1 { "" } else { "s" },
        scope_label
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
        let idx = format!("{}.", i + 1).cyan().bold();
        let metrics = format!(
            "{:.2}  (novelty {:.2}, bridge {:.2})",
            c.score, c.novelty_score, c.bridge_score
        );
        println!("{} {} {}", idx, "score".white(), metrics);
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

/// Run the dashboard web server
fn run_dashboard(port: u16, open_browser: bool) -> anyhow::Result<()> {
    use vestige_mcp::cognitive::CognitiveEngine;

    println!("{}", "=== Vestige Dashboard ===".cyan().bold());
    println!();

    let dir = cli_data_dir()?;
    // Same check `vestige-mcp` runs before stdio. It runs before the lock:
    // the upgrade helper takes that lock itself.
    vestige_mcp::v3_launch::upgrade_or_refuse(&dir.join("vestige.db"))?;
    let rt = tokio::runtime::Runtime::new()?;
    let mut open_browser = open_browser;

    // Usually an agent's vestige-mcp holds the store. That process serves the
    // dashboard on request, for as long as this command runs (it stops the
    // dashboard when the last `vestige dashboard` using it exits); if it
    // exits, this process takes the store and serves the dashboard itself.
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
                // That server runs one dashboard. When it already serves one
                // on another port, say so rather than drop --port silently.
                if let Some(serving) = url_port(&lease.url)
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
                // A definite refusal (the port is taken, say) is not retried.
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
        // Initialize cognitive engine for dream and other cognitive features
        let cognitive = Arc::new(tokio::sync::Mutex::new(CognitiveEngine::new()));
        {
            let mut cog = cognitive.lock().await;
            cog.hydrate(&storage); // Load persisted connections
        }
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
        // This process holds the store, so MCP clients started meanwhile
        // attach here instead of waiting for it to exit.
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

/// The port in a `http://host:port` URL.
fn url_port(url: &str) -> Option<u16> {
    url.rsplit_once(':')?.1.trim_end_matches('/').parse().ok()
}

/// Start standalone HTTP MCP server (no stdio transport)
fn run_serve(port: u16, with_dashboard: bool, dashboard_port: u16) -> anyhow::Result<()> {
    use vestige_mcp::cognitive::CognitiveEngine;

    println!("{}", "=== Vestige HTTP Server ===".cyan().bold());
    println!();

    let storage = open_storage()?;

    let rt = tokio::runtime::Runtime::new()?;
    rt.block_on(async move {
        let cognitive = Arc::new(tokio::sync::Mutex::new(CognitiveEngine::new()));
        {
            let mut cog = cognitive.lock().await;
            cog.hydrate(&storage);
        }

        let (event_tx, _) = tokio::sync::broadcast::channel::<
            vestige_mcp::dashboard::events::VestigeEvent,
        >(vestige_mcp::dashboard::state::EVENT_CHANNEL_CAPACITY);

        let dashboard = vestige_mcp::dashboard::DashboardOnDemand::new(
            Arc::clone(&storage),
            Arc::clone(&cognitive),
            event_tx.clone(),
        );
        // Optionally start dashboard
        if with_dashboard {
            let dashboard = dashboard.clone();
            tokio::spawn(async move {
                match dashboard.ensure(dashboard_port).await {
                    Ok(port) => println!("  {} Dashboard: http://127.0.0.1:{}", ">".cyan(), port),
                    Err(e) => eprintln!("  {} Dashboard failed: {}", "!".yellow(), e),
                }
            });
        }

        // This process holds the store, so MCP stdio clients started
        // meanwhile attach here instead of waiting for it to exit.
        let _attach_point =
            open_cli_attach_point(&storage, &cognitive, &event_tx, Some(dashboard.starter())).await;

        // Get auth token
        let token = vestige_mcp::protocol::auth::get_or_create_auth_token()
            .map_err(|e| anyhow::anyhow!("Failed to create auth token: {e}"))?;

        let bind = std::env::var("VESTIGE_HTTP_BIND").unwrap_or_else(|_| "127.0.0.1".to_string());
        println!(
            "  {} HTTP transport: http://{}:{}/mcp",
            ">".cyan(),
            bind,
            port
        );
        if let Ok(path) = vestige_mcp::protocol::auth::token_path() {
            println!("  {} Auth token file: {}", ">".cyan(), path.display());
        }
        println!();
        println!("{}", "Press Ctrl+C to stop.".dimmed());

        // Start HTTP transport (blocks on the server, no stdio)
        vestige_mcp::protocol::http::start_http_transport(
            Arc::clone(&storage),
            Arc::clone(&cognitive),
            event_tx,
            token,
            port,
        )
        .await
        .map_err(|e| anyhow::anyhow!("HTTP transport failed: {e}"))?;

        // Keep the process alive (the HTTP server runs in a spawned task)
        tokio::signal::ctrl_c().await.ok();
        println!();
        println!("{}", "Shutting down...".dimmed());

        Ok(())
    })
}

/// Accept attached MCP sessions for as long as this long-running command
/// holds the store. A failure only means clients wait for this to exit.
async fn open_cli_attach_point(
    storage: &Arc<Storage>,
    cognitive: &Arc<tokio::sync::Mutex<vestige_mcp::cognitive::CognitiveEngine>>,
    event_tx: &tokio::sync::broadcast::Sender<vestige_mcp::dashboard::events::VestigeEvent>,
    dashboard: Option<vestige_mcp::attach::DashboardStarter>,
) -> Option<vestige_mcp::attach::AttachPoint> {
    let dir = cli_data_dir().ok()?;
    let storage = Arc::clone(storage);
    let cognitive = Arc::clone(cognitive);
    let event_tx = event_tx.clone();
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
                "  {} MCP clients cannot attach while this runs: {}",
                "!".yellow(),
                err
            );
            None
        }
    }
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
#[allow(
    clippy::unnecessary_wraps,
    reason = "matches Result<()> CLI subcommand dispatch contract"
)]
fn run_gate_hook(source: String, write_receipt: bool) -> anyhow::Result<()> {
    use std::io::Read;
    let mut raw = String::new();
    let _ = std::io::stdin().read_to_string(&mut raw);
    let req = vestige_mcp::native_gate::request_from_hook_stdin(&source, &raw);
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
        vestige_mcp::native_gate::append_receipt_with_decision(
            &vestige_mcp::native_gate::default_receipts_path(),
            &req,
            &verdict,
            decision_override,
        )
        .ok()
    } else {
        None
    };
    if verdict.decision == vestige_core::GuardDecision::Deny {
        let msg = vestige_mcp::native_gate::format_stop_stderr(&verdict, receipt.as_ref(), &req);
        eprintln!("{msg}");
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
        runtime,
        tool_name: tool,
        command,
        file_path: file,
        payload_json: String::new(),
        cwd,
        authority: vestige_mcp::native_gate::parse_authority(&authority),
        session_id: String::new(),
        deterministic_rule_hit: None,
        ..Default::default()
    };
    let verdict = vestige_mcp::native_gate::evaluate_gate_request(req);
    println!("{}", serde_json::to_string_pretty(&verdict)?);
    if verdict.decision == vestige_core::GuardDecision::Deny {
        std::process::exit(2);
    }
    Ok(())
}

fn run_gate_status() -> anyhow::Result<()> {
    let report = vestige_mcp::native_gate::gate_status(None);
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

#[allow(
    clippy::unnecessary_wraps,
    reason = "matches Result<()> CLI subcommand dispatch contract"
)]
fn run_gate_verify() -> anyhow::Result<()> {
    let home = vestige_mcp::native_gate::operator_home_dir();
    let (count, breaks) = vestige_mcp::native_gate::verify_receipts_chain(&home);
    if breaks.is_empty() {
        println!("receipts={count} chain=OK");
        Ok(())
    } else {
        eprintln!("receipts={count} chain=BROKEN breaks={}", breaks.len());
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
    use std::io::{BufRead, IsTerminal, Write};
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
    let home = vestige_mcp::native_gate::operator_home_dir();
    vestige_mcp::native_gate::grant_single_use_permit(&home, action_digest.trim(), "owner-tty")?;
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
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "status": "FULL-DRY-RUN PASS",
            "script": script.display().to_string(),
            "sha256": sha,
            "receipt": out_path.display().to_string(),
            "summary": summary_text,
        }))?
    );
    Ok(())
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
fn run_hook_dispatch(runtime: String, event: String, write_receipt: bool) -> anyhow::Result<()> {
    use std::io::Read;
    let mut raw = String::new();
    let _ = std::io::stdin().read_to_string(&mut raw);
    let res = vestige_mcp::native_hook::dispatch_native_hook(&runtime, &event, &raw, write_receipt);
    if let Some(err) = res.stderr_message {
        eprintln!("{err}");
    }
    if !res
        .stdout_json
        .as_object()
        .is_some_and(serde_json::Map::is_empty)
    {
        println!("{}", serde_json::to_string(&res.stdout_json)?);
    }
    if res.exit_code != 0 {
        std::process::exit(res.exit_code);
    }
    Ok(())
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

// Help text and argument shape for the 4.0 (Strata) build. Runs without
// `legacy-sqlite`; the behavior itself is covered by `tests/cli_strata.rs`.
