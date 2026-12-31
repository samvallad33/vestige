//! `reflex`: hidden MCP dispatch arm called directly by agent hooks (`mcp_tool`
//! on Claude Code or `@vestige/init` command shims on other hosts).
//!
//! 1. **Stop-to-Strata reflex**: tails `$OPERATOR_HOME/receipts` (default `~/.operator`),
//!    verifies the gate digest chain, persists `operator-stop` / `operator-rule` /
//!    `operator-resolution` memories, captures held context manifests on `PreToolUse`,
//!    and notifies the stopped session within per-event and per-turn budgets.
//! 2. **Context manifest & folding**: tracks exact memories held per session and agent
//!    from JSON keys, folds duplicate bodies to compact stubs, deduplicates MemoryHook
//!    injections within a shared turn budget, and clears state on compaction or `/clear`.
//! 3. **Hook Ledger**: appends hash-chained records to `<data_dir>/reflex/ledger.jsonl`.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fmt::Write as _;
use std::io::{Read as _, Seek as _, SeekFrom, Write as _};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use chrono::{DateTime, Days, NaiveDate, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::Digest as _;
use tokio::sync::Mutex;
use vestige_core::{OutputConfig, Storage};

use crate::cognitive::CognitiveEngine;

mod compaction;
mod enforce;
pub mod lease;
pub mod pairing;
mod receipt_hash;
pub mod shell_ast;
mod spiral;
mod stale;
mod witness;

pub(crate) use enforce::{RepoScope, canonical_git_remote_for_root, extract_contract_tags};
pub use enforce::{
    coach_replay_jsonl, ensure_compiled_rules_bootstrapped, sync_offline_lessons_snapshot,
};
pub use stale::record as record_retirement;
pub(crate) use witness::{actor_for, config_for, session_tag};

#[path = "reflex/compose.rs"]
mod compose;
#[path = "reflex/exec.rs"]
mod exec;
#[path = "reflex/inject.rs"]
mod inject;
#[path = "reflex/input_impl.rs"]
mod input_impl;
#[path = "reflex/input_types.rs"]
mod input_types;
#[path = "reflex/jobs.rs"]
mod jobs;
#[path = "reflex/receipts_jobs.rs"]
mod receipts_jobs;
#[path = "reflex/replay.rs"]
mod replay;
#[path = "reflex/report.rs"]
mod report;
#[path = "reflex/session.rs"]
mod session;
#[path = "reflex/state_io.rs"]
mod state_io;
pub(in crate::tools) use compose::*;
pub use exec::*;
pub use inject::*;
pub(in crate::tools) use input_types::*;
use jobs::{job_row, run_job, spawn_background};
pub(in crate::tools) use receipts_jobs::*;
pub use replay::*;
pub use report::*;
pub(in crate::tools) use session::*;
pub use state_io::*;

pub const NAME: &str = "reflex";

const VERSION: &str = env!("CARGO_PKG_VERSION");
const MAX_WRITES: usize = 8;
const WRITE_BUDGET_MS: u128 = 250;
const FIRST_RUN_DAYS: u64 = 7;
const MAX_PENDING: usize = 500;
const MAX_DONE: usize = 2000;
const MAX_OPEN: usize = 500;
const MAX_COMMANDS: usize = 2000;
const RECENT_KEEP: usize = 20;
const RECENT_SHOWN: usize = 5;
const RECENT_DAYS: i64 = 7;
const TURN_BUDGET: usize = 24_000;
const NOTICE_RESERVE: usize = 1500;
const MANIFEST_KEEP: usize = 400;
const MANIFEST_IN_STOP: usize = 40;
const SNAPSHOT_KEEP: usize = 128;
const SESSIONS_KEEP: usize = 64;
const CONTEXTS_KEEP: usize = 16;
const HASHES_KEEP: usize = 4;
const FOLD_MIN: usize = 400;
const FOLD_OPENING: usize = 120;
const SEEN_KEEP: usize = 256;
const SAME_FIRING_SECS: i64 = 5;
const PERSIST_EVERY_SECS: i64 = 30;
const HEARTBEAT_EVERY_SECS: i64 = 30;
const LEDGER_ROTATE_BYTES: u64 = 8 * 1024 * 1024;
const RESOLUTION_MAX_TRIES: u32 = 50;
const NOTE_MARK: &str = "note\u{0}";
const STALE_MARK: &str = "stale\u{0}";

fn event_budget(event: &str) -> usize {
    match event {
        "UserPromptSubmit" | "PreInvocation" | "SessionStart" | "SubagentStart" => 9_000,
        "PostToolUseFailure" => 1400,
        "Stop" | "SubagentStop" | "PreToolUse" | "PostToolUse" | "PostToolBatch"
        | "PostInvocation" => 600,
        _ => 0,
    }
}

pub fn schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "action": {"type": "string", "description": "hook (default), ledger or status."},
            "event": {"type": "string", "description": "The hook event name, e.g. PostToolUse."},
            "session": {"type": "string", "description": "The host's session id."},
            "host": {"type": "string", "description": "claude, codex, cursor, gemini, opencode."},
            "tool": {"type": "string", "description": "The tool the event is about."},
            "call": {"type": "string", "description": "The tool_use_id."},
            "agent": {"type": "string", "description": "The subagent's agent_id; empty for the main agent."},
            "command": {"type": "string", "description": "The shell command, on PreToolUse of a shell tool."},
            "source": {"type": "string", "description": "SessionStart source: startup, resume, clear or compact."},
            "format": {"type": "string", "description": "claude (default) for hook JSON, plain for {context}."},
            "since": {"type": "string", "description": "Ledger window, e.g. 30m, 24h, 7d."}
        }
    })
}

#[derive(Default)]
pub struct Connection {
    session: Option<String>,
}

pub type ConnectionState = Arc<std::sync::Mutex<Connection>>;

pub fn new_connection() -> ConnectionState {
    Arc::new(std::sync::Mutex::new(Connection::default()))
}

fn find_call_snapshot(g: &Global, conn: &ConnectionState, call: &str) -> Option<(String, String)> {
    let conn_session = conn.lock().ok().and_then(|c| c.session.clone());
    let resolved = conn_session
        .as_deref()
        .and_then(|sess| {
            g.sessions
                .get(sess)
                .and_then(|s| s.snapshots.iter().rev().find(|x| x.call == call))
                .map(|x| (sess.to_string(), x.agent.clone()))
        })
        .or_else(|| {
            g.sessions.iter().find_map(|(sid, s)| {
                s.snapshots
                    .iter()
                    .rev()
                    .find(|x| x.call == call)
                    .map(|x| (sid.clone(), x.agent.clone()))
            })
        })?;
    if let Ok(mut c) = conn.lock()
        && c.session.as_deref() != Some(resolved.0.as_str())
    {
        c.session = Some(resolved.0.clone());
    }
    Some(resolved)
}

use subtle::ConstantTimeEq as _;
