//! Native zero-Node multi-runtime installer (`vestige init`) and fail-closed MCP stdio firewall (`vestige proxy`).

use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;
use serde_json::{Map, Value, json};
use vestige_core::providers::{GuardAuthority, GuardDecision, GuardEvalRequest, GuardEvalVerdict};

use crate::native_gate::{
    append_receipt_o1, compute_action_digest, evaluate_gate_request, extra_rule_dirs_for,
    format_stop_stderr, operator_home_dir, registered_rule_dirs, today_receipts_path,
    try_consume_single_use_permit,
};
use crate::store_registry::register_store;

#[path = "native_init_proxy/catalog.rs"]
mod catalog;
#[path = "native_init_proxy/files.rs"]
mod files;
#[path = "native_init_proxy/hooks_json.rs"]
mod hooks_json;
#[path = "native_init_proxy/init.rs"]
mod init;
#[path = "native_init_proxy/merge_uninstall.rs"]
mod merge_uninstall;
#[path = "native_init_proxy/plugins.rs"]
mod plugins;
#[path = "native_init_proxy/proxy.rs"]
mod proxy;
use catalog::build_catalog;
pub use files::*;
use hooks_json::{
    build_antigravity_hooks_doc, remove_legacy_hooks, remove_vestige_hooks_from_json,
    strip_vestige_codex_toml_section, unwrap_and_remove_vestige_mcp_servers,
    wrap_other_mcp_servers,
};
pub use init::*;
#[cfg(test)]
use merge_uninstall::quote_hook_path;
use merge_uninstall::{merge_hooks_into_json, run_native_runtime_uninstall};
use plugins::{
    install_antigravity_plugin_bundle, install_cline_hook_scripts, install_opencode_plugin,
    uninstall_antigravity_plugin_bundle, uninstall_cline_hook_scripts, uninstall_opencode_plugin,
};
pub use proxy::*;
#[cfg(test)]
#[path = "native_init_proxy/tests.rs"]
mod tests;

#[derive(Debug, Clone, Default)]
pub struct NativeInitOptions {
    pub home_dir: PathBuf,
    pub explicit_home: bool,
    pub data_dir: PathBuf,
    pub requested_runtimes: Vec<String>,
    pub guard: bool,
    pub dry_run: bool,
    pub wrap_mcp: bool,
    pub uninstall: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct NativeInitFileChange {
    pub runtime_id: String,
    pub file: String,
    pub action: String,
    pub backup: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct NativeInitReport {
    pub data_dir: String,
    pub mcp_binary: String,
    pub hook_binary: String,
    pub vestige_binary: String,
    pub detected_runtimes: Vec<String>,
    pub skipped_commented: Vec<String>,
    pub changes: Vec<NativeInitFileChange>,
    pub dry_run: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum McpShape {
    McpServers,
    VsCodeServers,
    OpenCodeMcp,
    CrushMcp,
    ZedContextServers,
    XcodeProjects,
    CodexToml,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HookShape {
    None,
    Claude,
    GeminiMs,
    Cursor,
    Copilot,
    Windsurf,
    Kiro,
    Crush,
    AmazonQ,
    AntigravityPlugin,
    ClineScripts,
    OpenCodePlugin,
}

struct RuntimeSpec {
    id: &'static str,
    marker_rel: Option<&'static str>,
    alt_marker_path: Option<PathBuf>,
    mcp_file: PathBuf,
    mcp_shape: McpShape,
    hook_file: Option<PathBuf>,
    hook_shape: HookShape,
    events: &'static [&'static str],
}

/// Timeout written into host hook entries: 3 s above the hook's own watchdog,
/// so the hook blocks by itself before the host gives up and proceeds.
const HOOK_HOST_TIMEOUT_SECS: u64 = vestige_hook::HOOK_WATCHDOG_MS / 1000 + 3;
const HOOK_HOST_TIMEOUT_MS: u64 = HOOK_HOST_TIMEOUT_SECS * 1000;

const CLINE_EVENTS: &[&str] = &[
    "TaskStart",
    "TaskResume",
    "UserPromptSubmit",
    "PreToolUse",
    "PostToolUse",
    "PreCompact",
    "TaskCancel",
    "TaskComplete",
];

const ANTIGRAVITY_EVENTS: &[&str] = &[
    "SessionStart",
    "PreInvocation",
    "PreToolUse",
    "PostToolUse",
    "PostInvocation",
    "Stop",
    "SubagentStart",
    "SubagentStop",
];

fn find_sibling_or_installed_binary(name: &str, home: &Path) -> PathBuf {
    let filename = format!("{name}{}", if cfg!(windows) { ".exe" } else { "" });
    let cur_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    let home_dirs = [".vestige/bin", ".local/bin", ".cargo/bin"].map(|rel| home.join(rel));
    let path_dirs = std::env::var_os("PATH")
        .into_iter()
        .flat_map(|p| std::env::split_paths(&p).collect::<Vec<_>>());
    cur_dir
        .into_iter()
        .chain(home_dirs)
        .chain(path_dirs)
        .map(|dir| dir.join(&filename))
        .find(|cand| cand.is_file())
        .unwrap_or_else(|| PathBuf::from(filename))
}

fn shell_quote(arg: &str) -> String {
    if cfg!(windows) {
        if arg
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | ':' | '\\' | '/'))
        {
            arg.to_string()
        } else {
            format!("\"{}\"", arg.replace('"', ""))
        }
    } else if arg
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | ':' | '/'))
    {
        arg.to_string()
    } else {
        format!("'{}'", arg.replace('\'', "'\"'\"'"))
    }
}

fn powershell_quote(arg: &str) -> String {
    format!("'{}'", arg.replace('\'', "''"))
}

/// Detect whether a non-empty text file has JSONC `//` or `/*` comments outside string literals (`#515`).
pub fn has_jsonc_comments(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() || serde_json::from_str::<Value>(trimmed).is_ok() {
        return false;
    }
    let bytes = trimmed.as_bytes();
    let (mut in_str, mut esc, mut idx) = (false, false, 0usize);
    while idx < bytes.len() {
        let b = bytes.get(idx).copied().unwrap_or(0);
        let next = bytes.get(idx + 1).copied().unwrap_or(0);
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
        } else if b == b'"' {
            in_str = true;
        } else if b == b'/' && (next == b'/' || next == b'*') {
            return true;
        }
        idx += 1;
    }
    false
}
