//! Native zero-Node multi-runtime installer (`vestige init`) and fail-closed MCP stdio
//! firewall (`vestige proxy`).
//!
//! Ensures every runtime engine on a machine receives the full Vestige control plane
//! (MCP server + `vestige-hook` lifecycle dispatch + `SubagentPassport` + `vestige-rules`
//! and fail-closed `vestige proxy` wrapping for hookless MCP hosts) from a single native
//! Rust binary installation with zero Node.js or npm dependency.

use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;
use serde_json::{Map, Value, json};
use vestige_core::providers::{GuardAuthority, GuardEvalRequest};

use crate::native_gate::{
    append_receipt_o1, evaluate_gate_request, format_stop_stderr, operator_home_dir,
    today_receipts_path, try_consume_single_use_permit,
};
use crate::store_registry::register_store;

/// Options for native zero-Node multi-runtime installation (`vestige init`).
#[derive(Debug, Clone)]
pub struct NativeInitOptions {
    pub home_dir: PathBuf,
    pub data_dir: PathBuf,
    pub requested_runtimes: Vec<String>,
    pub guard: bool,
    pub dry_run: bool,
    pub wrap_mcp: bool,
}

/// Per-file change summary produced by [`run_native_runtime_init`].
#[derive(Debug, Clone, Serialize)]
pub struct NativeInitFileChange {
    pub runtime_id: String,
    pub file: String,
    pub action: String,
    pub backup: Option<String>,
}

/// Summary report returned by [`run_native_runtime_init`].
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
}

struct RuntimeSpec {
    id: &'static str,
    marker_rel: Option<&'static str>,
    mcp_file: PathBuf,
    mcp_shape: McpShape,
    hook_file: Option<PathBuf>,
    hook_shape: HookShape,
    events: &'static [&'static str],
}

fn exe_suffix() -> &'static str {
    if cfg!(windows) { ".exe" } else { "" }
}

fn find_sibling_or_installed_binary(name: &str, home: &Path) -> PathBuf {
    let filename = format!("{name}{}", exe_suffix());
    if let Ok(cur) = std::env::current_exe()
        && let Some(dir) = cur.parent()
    {
        let cand = dir.join(&filename);
        if cand.is_file() {
            return cand;
        }
    }
    for rel in [".vestige/bin", ".local/bin", ".cargo/bin"] {
        let cand = home.join(rel).join(&filename);
        if cand.is_file() {
            return cand;
        }
    }
    if let Some(path_os) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_os) {
            let cand = dir.join(&filename);
            if cand.is_file() {
                return cand;
            }
        }
    }
    PathBuf::from(filename)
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

/// Detect whether a non-empty text file has JSONC `//` or `/*` comments outside string literals.
/// Consistent with Issue `#515`, commented user configs are reported for manual edit rather than
/// rewritten with `serde_json` (which would strip user comments).
pub fn has_jsonc_comments(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() || serde_json::from_str::<Value>(trimmed).is_ok() {
        return false;
    }
    let bytes = trimmed.as_bytes();
    let mut in_str = false;
    let mut esc = false;
    let mut idx = 0usize;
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
            idx += 1;
            continue;
        }
        if b == b'"' {
            in_str = true;
            idx += 1;
            continue;
        }
        if b == b'/' && (next == b'/' || next == b'*') {
            return true;
        }
        idx += 1;
    }
    false
}

fn build_catalog(home: &Path) -> Vec<RuntimeSpec> {
    let xdg_cfg = std::env::var_os("XDG_CONFIG_HOME")
        .filter(|v| !v.is_empty())
        .map_or_else(|| home.join(".config"), PathBuf::from);
    let app_support = if cfg!(target_os = "macos") {
        home.join("Library").join("Application Support")
    } else if cfg!(windows) {
        std::env::var_os("APPDATA")
            .filter(|v| !v.is_empty())
            .map_or_else(|| home.join("AppData").join("Roaming"), PathBuf::from)
    } else {
        xdg_cfg.clone()
    };
    let copilot_home = std::env::var_os("COPILOT_HOME")
        .filter(|v| !v.is_empty())
        .map_or_else(|| home.join(".copilot"), PathBuf::from);

    vec![
        RuntimeSpec {
            id: "claude-code",
            marker_rel: Some(".claude"),
            mcp_file: home.join(".claude.json"),
            mcp_shape: McpShape::McpServers,
            hook_file: Some(home.join(".claude").join("settings.json")),
            hook_shape: HookShape::Claude,
            events: &[
                "SessionStart",
                "UserPromptSubmit",
                "PreToolUse",
                "PermissionRequest",
                "PostToolUse",
                "PostToolUseFailure",
                "SubagentStart",
                "SubagentStop",
                "PreCompact",
                "Stop",
            ],
        },
        RuntimeSpec {
            id: "codex",
            marker_rel: Some(".codex"),
            mcp_file: home.join(".codex").join("config.toml"),
            mcp_shape: McpShape::CodexToml,
            hook_file: Some(home.join(".codex").join("hooks.json")),
            hook_shape: HookShape::Claude,
            events: &[
                "SessionStart",
                "UserPromptSubmit",
                "PreToolUse",
                "PermissionRequest",
                "PostToolUse",
                "SubagentStart",
                "SubagentStop",
                "PreCompact",
                "Stop",
            ],
        },
        RuntimeSpec {
            id: "cursor",
            marker_rel: Some(".cursor"),
            mcp_file: home.join(".cursor").join("mcp.json"),
            mcp_shape: McpShape::McpServers,
            hook_file: Some(home.join(".cursor").join("hooks.json")),
            hook_shape: HookShape::Cursor,
            events: &[
                "sessionStart",
                "beforeSubmitPrompt",
                "preToolUse",
                "beforeShellExecution",
                "beforeMCPExecution",
                "beforeReadFile",
                "postToolUse",
                "postToolUseFailure",
                "subagentStart",
                "subagentStop",
                "preCompact",
                "stop",
            ],
        },
        RuntimeSpec {
            id: "gemini-cli",
            marker_rel: Some(".gemini"),
            mcp_file: home.join(".gemini").join("settings.json"),
            mcp_shape: McpShape::McpServers,
            hook_file: Some(home.join(".gemini").join("settings.json")),
            hook_shape: HookShape::GeminiMs,
            events: &[
                "SessionStart",
                "BeforeAgent",
                "BeforeTool",
                "AfterTool",
                "PreCompress",
                "AfterAgent",
            ],
        },
        RuntimeSpec {
            id: "copilot",
            marker_rel: Some(".copilot"),
            mcp_file: copilot_home.join("mcp-config.json"),
            mcp_shape: McpShape::McpServers,
            hook_file: Some(copilot_home.join("hooks").join("vestige.json")),
            hook_shape: HookShape::Copilot,
            events: &[
                "sessionStart",
                "userPromptSubmitted",
                "preToolUse",
                "postToolUse",
                "errorOccurred",
                "preCompact",
                "subagentStart",
                "subagentStop",
                "agentStop",
            ],
        },
        RuntimeSpec {
            id: "vscode",
            marker_rel: None,
            mcp_file: app_support.join("Code").join("User").join("mcp.json"),
            mcp_shape: McpShape::VsCodeServers,
            hook_file: None,
            hook_shape: HookShape::None,
            events: &[],
        },
        RuntimeSpec {
            id: "claude-desktop",
            marker_rel: None,
            mcp_file: app_support
                .join("Claude")
                .join("claude_desktop_config.json"),
            mcp_shape: McpShape::McpServers,
            hook_file: None,
            hook_shape: HookShape::None,
            events: &[],
        },
        RuntimeSpec {
            id: "windsurf",
            marker_rel: Some(".codeium/windsurf"),
            mcp_file: home
                .join(".codeium")
                .join("windsurf")
                .join("mcp_config.json"),
            mcp_shape: McpShape::McpServers,
            hook_file: Some(home.join(".codeium").join("windsurf").join("hooks.json")),
            hook_shape: HookShape::Windsurf,
            events: &[
                "pre_user_prompt",
                "pre_read_code",
                "pre_write_code",
                "pre_run_command",
                "pre_mcp_tool_use",
                "post_write_code",
                "post_run_command",
                "post_mcp_tool_use",
                "post_cascade_response",
            ],
        },
        RuntimeSpec {
            id: "opencode",
            marker_rel: Some(".config/opencode"),
            mcp_file: xdg_cfg.join("opencode").join("opencode.json"),
            mcp_shape: McpShape::OpenCodeMcp,
            hook_file: None,
            hook_shape: HookShape::None,
            events: &[],
        },
        RuntimeSpec {
            id: "junie",
            marker_rel: Some(".junie"),
            mcp_file: home.join(".junie").join("mcp").join("mcp.json"),
            mcp_shape: McpShape::McpServers,
            hook_file: None,
            hook_shape: HookShape::None,
            events: &[],
        },
        RuntimeSpec {
            id: "zed",
            marker_rel: Some(".config/zed"),
            mcp_file: xdg_cfg.join("zed").join("settings.json"),
            mcp_shape: McpShape::ZedContextServers,
            hook_file: Some(xdg_cfg.join("zed").join("hooks.json")),
            hook_shape: HookShape::Cursor,
            events: &["sessionStart", "preToolUse", "postToolUse", "stop"],
        },
        RuntimeSpec {
            id: "kiro",
            marker_rel: Some(".kiro"),
            mcp_file: home.join(".kiro").join("settings").join("mcp.json"),
            mcp_shape: McpShape::McpServers,
            hook_file: Some(home.join(".kiro").join("hooks").join("vestige.json")),
            hook_shape: HookShape::Kiro,
            events: &[
                "UserPromptSubmit",
                "PreToolUse",
                "PostToolUse",
                "PostFileSave",
                "SessionEnd",
            ],
        },
        RuntimeSpec {
            id: "factory-droid",
            marker_rel: Some(".factory"),
            mcp_file: home.join(".factory").join("mcp.json"),
            mcp_shape: McpShape::McpServers,
            hook_file: Some(home.join(".factory").join("hooks.json")),
            hook_shape: HookShape::Claude,
            events: &[
                "SessionStart",
                "UserPromptSubmit",
                "PreToolUse",
                "PostToolUse",
                "PreCompact",
                "Stop",
            ],
        },
        RuntimeSpec {
            id: "devin",
            marker_rel: Some(".config/devin"),
            mcp_file: xdg_cfg.join("devin").join("config.json"),
            mcp_shape: McpShape::McpServers,
            hook_file: Some(xdg_cfg.join("devin").join("hooks.v1.json")),
            hook_shape: HookShape::Claude,
            events: &[
                "SessionStart",
                "UserPromptSubmit",
                "PreToolUse",
                "PostToolUse",
                "PreCompact",
                "Stop",
            ],
        },
        RuntimeSpec {
            id: "cline",
            marker_rel: Some(".cline"),
            mcp_file: home
                .join(".cline")
                .join("data")
                .join("settings")
                .join("cline_mcp_settings.json"),
            mcp_shape: McpShape::McpServers,
            hook_file: None,
            hook_shape: HookShape::None,
            events: &[],
        },
        RuntimeSpec {
            id: "roo-code",
            marker_rel: Some(".roo"),
            mcp_file: home.join(".roo").join("mcp.json"),
            mcp_shape: McpShape::McpServers,
            hook_file: Some(home.join(".roo").join("hooks.json")),
            hook_shape: HookShape::Cursor,
            events: &[
                "sessionStart",
                "beforeSubmitPrompt",
                "preToolUse",
                "postToolUse",
                "preCompact",
                "stop",
            ],
        },
        RuntimeSpec {
            id: "kilo-code",
            marker_rel: Some(".kilocode"),
            mcp_file: home.join(".kilocode").join("mcp.json"),
            mcp_shape: McpShape::McpServers,
            hook_file: Some(home.join(".kilocode").join("hooks.json")),
            hook_shape: HookShape::Cursor,
            events: &[
                "sessionStart",
                "beforeSubmitPrompt",
                "preToolUse",
                "postToolUse",
                "stop",
            ],
        },
        RuntimeSpec {
            id: "goose",
            marker_rel: Some(".config/goose"),
            mcp_file: xdg_cfg.join("goose").join("config.json"),
            mcp_shape: McpShape::McpServers,
            hook_file: Some(xdg_cfg.join("goose").join("hooks.json")),
            hook_shape: HookShape::Claude,
            events: &[
                "SessionStart",
                "UserPromptSubmit",
                "PreToolUse",
                "PostToolUse",
                "Stop",
            ],
        },
        RuntimeSpec {
            id: "crush",
            marker_rel: Some(".config/crush"),
            mcp_file: xdg_cfg.join("crush").join("crush.json"),
            mcp_shape: McpShape::CrushMcp,
            hook_file: Some(xdg_cfg.join("crush").join("crush.json")),
            hook_shape: HookShape::Crush,
            events: &["PreToolUse", "PostToolUse"],
        },
        RuntimeSpec {
            id: "openhands",
            marker_rel: Some(".openhands"),
            mcp_file: home.join(".openhands").join("settings.json"),
            mcp_shape: McpShape::McpServers,
            hook_file: Some(home.join(".openhands").join("hooks.json")),
            hook_shape: HookShape::Claude,
            events: &[
                "SessionStart",
                "UserPromptSubmit",
                "PreToolUse",
                "PostToolUse",
                "Stop",
            ],
        },
        RuntimeSpec {
            id: "amazon-q",
            marker_rel: Some(".aws/amazonq"),
            mcp_file: home.join(".aws").join("amazonq").join("mcp.json"),
            mcp_shape: McpShape::McpServers,
            hook_file: Some(
                home.join(".aws")
                    .join("amazonq")
                    .join("cli-agents")
                    .join("q_cli_default.json"),
            ),
            hook_shape: HookShape::AmazonQ,
            events: &[
                "agentSpawn",
                "userPromptSubmit",
                "preToolUse",
                "postToolUse",
                "stop",
            ],
        },
        RuntimeSpec {
            id: "continue",
            marker_rel: Some(".continue"),
            mcp_file: home.join(".continue").join("mcp.json"),
            mcp_shape: McpShape::McpServers,
            hook_file: Some(home.join(".continue").join("hooks.json")),
            hook_shape: HookShape::Cursor,
            events: &[
                "sessionStart",
                "beforeSubmitPrompt",
                "preToolUse",
                "postToolUse",
                "stop",
            ],
        },
        RuntimeSpec {
            id: "amp",
            marker_rel: Some(".config/amp"),
            mcp_file: xdg_cfg.join("amp").join("settings.json"),
            mcp_shape: McpShape::McpServers,
            hook_file: Some(xdg_cfg.join("amp").join("hooks.json")),
            hook_shape: HookShape::Cursor,
            events: &[
                "sessionStart",
                "beforeSubmitPrompt",
                "preToolUse",
                "postToolUse",
                "stop",
            ],
        },
    ]
}

fn normalize_runtime_id(raw: &str) -> &str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "claude" | "claude-code" => "claude-code",
        "gemini" | "gemini-cli" => "gemini-cli",
        "code" | "vs-code" | "vscode" => "vscode",
        "factory" | "droid" | "factory-droid" => "factory-droid",
        "roo" | "roo-code" => "roo-code",
        "kilo" | "kilo-code" => "kilo-code",
        "q" | "amazon-q" => "amazon-q",
        _ => raw.trim(),
    }
}

fn runtime_is_detected(rt: &RuntimeSpec, home: &Path) -> bool {
    if rt.mcp_file.exists() {
        return true;
    }
    if let Some(hf) = &rt.hook_file
        && hf.exists()
    {
        return true;
    }
    if let Some(marker) = rt.marker_rel
        && home.join(marker).exists()
    {
        return true;
    }
    false
}

fn backup_and_write_atomic(
    path: &Path,
    new_contents: &str,
    dry_run: bool,
) -> Result<(bool, Option<String>), String> {
    let existed = path.exists();
    if existed
        && let Ok(prev) = fs::read_to_string(path)
        && prev == new_contents
    {
        return Ok((false, None));
    }
    if dry_run {
        return Ok((true, None));
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
    }
    let backup = if existed {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_millis());
        let bpath = PathBuf::from(format!(
            "{}.vestige-backup-{ts}-{}",
            path.display(),
            std::process::id()
        ));
        fs::copy(path, &bpath).map_err(|e| format!("failed to back up {}: {e}", path.display()))?;
        Some(bpath.display().to_string())
    } else {
        None
    };
    let tmp = PathBuf::from(format!(
        "{}.vestige-tmp-{}",
        path.display(),
        std::process::id()
    ));
    fs::write(&tmp, new_contents).map_err(|e| format!("failed to write {}: {e}", tmp.display()))?;
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("failed to rename {}: {e}", path.display())
    })?;
    Ok((true, backup))
}

#[allow(
    clippy::expect_used,
    reason = "entry was inserted as Value::Object on the preceding line"
)]
fn ensure_obj_field<'a>(
    parent: &'a mut Map<String, Value>,
    key: &str,
) -> &'a mut Map<String, Value> {
    if !parent.get(key).is_some_and(Value::is_object) {
        parent.insert(key.to_string(), Value::Object(Map::new()));
    }
    parent
        .get_mut(key)
        .and_then(Value::as_object_mut)
        .expect("object field inserted")
}

#[allow(
    clippy::expect_used,
    reason = "entry was inserted as Value::Array on the preceding line"
)]
fn ensure_arr_field<'a>(parent: &'a mut Map<String, Value>, key: &str) -> &'a mut Vec<Value> {
    if !parent.get(key).is_some_and(Value::is_array) {
        parent.insert(key.to_string(), Value::Array(Vec::new()));
    }
    parent
        .get_mut(key)
        .and_then(Value::as_array_mut)
        .expect("array field inserted")
}

fn push_unique_hook(arr: &mut Vec<Value>, candidate: Value, hook_cmd_marker: &str) {
    let already = arr.iter().any(|existing| {
        existing == &candidate
            || serde_json::to_string(existing).is_ok_and(|s| s.contains(hook_cmd_marker))
    });
    if !already {
        arr.push(candidate);
    }
}

fn wrap_other_mcp_servers(
    servers_map: &mut Map<String, Value>,
    vestige_bin: &Path,
    data_dir: &Path,
    runtime_id: &str,
) {
    let vestige_str = vestige_bin.display().to_string();
    let data_str = data_dir.display().to_string();
    for (srv_name, entry) in servers_map.iter_mut() {
        if srv_name.eq_ignore_ascii_case("vestige") {
            continue;
        }
        let Some(obj) = entry.as_object_mut() else {
            continue;
        };
        let Some(cmd_val) = obj.get("command").cloned() else {
            continue;
        };
        if let Some(cmd_str) = cmd_val.as_str() {
            if cmd_str.contains("vestige") {
                continue;
            }
            let mut orig_args: Vec<Value> = obj
                .get("args")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let mut wrapped_args = vec![
                json!("--data-dir"),
                json!(data_str),
                json!("proxy"),
                json!("--runtime"),
                json!(runtime_id),
                json!("--"),
                json!(cmd_str),
            ];
            wrapped_args.append(&mut orig_args);
            obj.insert("command".into(), json!(vestige_str));
            obj.insert("args".into(), Value::Array(wrapped_args));
        }
    }
}

fn merge_hooks_into_json(
    doc: &mut Map<String, Value>,
    rt: &RuntimeSpec,
    hook_bin: &Path,
    data_dir: &Path,
) {
    if rt.hook_shape == HookShape::None || rt.events.is_empty() {
        return;
    }
    let hook_str = hook_bin.display().to_string();
    let data_str = data_dir.display().to_string();
    let mk_cmd = |ev: &str| -> String {
        [
            shell_quote(&hook_str),
            "dispatch".to_string(),
            rt.id.to_string(),
            ev.to_string(),
            "--data-dir".to_string(),
            shell_quote(&data_str),
            "--with-reflex".to_string(),
        ]
        .join(" ")
    };
    let mk_ps_cmd = |ev: &str| -> String {
        format!(
            "& {} dispatch {} {} --data-dir {} --with-reflex",
            powershell_quote(&hook_str),
            powershell_quote(rt.id),
            powershell_quote(ev),
            powershell_quote(&data_str)
        )
    };

    match rt.hook_shape {
        HookShape::None => {}
        HookShape::Claude | HookShape::GeminiMs => {
            let is_ms = rt.hook_shape == HookShape::GeminiMs;
            let hooks_obj = ensure_obj_field(doc, "hooks");
            for &ev in rt.events {
                let cmd = mk_cmd(ev);
                let marker = format!("dispatch {} {ev}", rt.id);
                let is_pre = matches!(ev, "PreToolUse" | "PermissionRequest" | "BeforeTool");
                let is_post = matches!(ev, "PostToolUse" | "PostToolUseFailure" | "AfterTool");
                let mut handler = Map::new();
                if is_ms {
                    handler.insert(
                        "name".into(),
                        json!(format!("vestige-{}", ev.to_ascii_lowercase())),
                    );
                }
                handler.insert("type".into(), json!("command"));
                handler.insert("command".into(), json!(cmd));
                handler.insert("timeout".into(), json!(if is_ms { 15000 } else { 15 }));
                if is_pre && !is_ms {
                    handler.insert("onFailure".into(), json!("block"));
                }
                let mut group = Map::new();
                if is_pre || is_post {
                    group.insert("matcher".into(), json!(if is_ms { ".*" } else { "*" }));
                }
                group.insert("hooks".into(), json!([Value::Object(handler)]));
                let arr = ensure_arr_field(hooks_obj, ev);
                push_unique_hook(arr, Value::Object(group), &marker);
            }
        }
        HookShape::Cursor => {
            if !doc.contains_key("version") {
                doc.insert("version".into(), json!(1));
            }
            let hooks_obj = ensure_obj_field(doc, "hooks");
            for &ev in rt.events {
                let cmd = mk_cmd(ev);
                let marker = format!("dispatch {} {ev}", rt.id);
                let fail_closed = matches!(
                    ev,
                    "preToolUse"
                        | "beforeShellExecution"
                        | "beforeMCPExecution"
                        | "beforeReadFile"
                        | "stop"
                );
                let mut entry = Map::new();
                entry.insert("command".into(), json!(cmd));
                entry.insert("timeout".into(), json!(12));
                entry.insert("failClosed".into(), json!(fail_closed));
                if matches!(ev, "preToolUse" | "postToolUse" | "postToolUseFailure") {
                    entry.insert("matcher".into(), json!(".*"));
                } else if ev == "beforeShellExecution" {
                    entry.insert("matcher".into(), json!("*"));
                }
                let arr = ensure_arr_field(hooks_obj, ev);
                push_unique_hook(arr, Value::Object(entry), &marker);
            }
        }
        HookShape::Copilot => {
            if !doc.contains_key("version") {
                doc.insert("version".into(), json!(1));
            }
            let hooks_obj = ensure_obj_field(doc, "hooks");
            for &ev in rt.events {
                let marker = format!("dispatch {} {ev}", rt.id);
                let entry = json!({
                    "type": "command",
                    "bash": mk_cmd(ev),
                    "powershell": mk_ps_cmd(ev),
                    "timeoutSec": 15,
                });
                let arr = ensure_arr_field(hooks_obj, ev);
                push_unique_hook(arr, entry, &marker);
            }
        }
        HookShape::Windsurf => {
            let hooks_obj = ensure_obj_field(doc, "hooks");
            for &ev in rt.events {
                let marker = format!("dispatch {} {ev}", rt.id);
                let entry = json!({
                    "command": mk_cmd(ev),
                    "show_output": ev == "pre_user_prompt",
                });
                let arr = ensure_arr_field(hooks_obj, ev);
                push_unique_hook(arr, entry, &marker);
            }
        }
        HookShape::Kiro => {
            if !doc.contains_key("version") {
                doc.insert("version".into(), json!("v1"));
            }
            let arr = ensure_arr_field(doc, "hooks");
            for &ev in rt.events {
                let marker = format!("dispatch {} {ev}", rt.id);
                let mut entry = Map::new();
                entry.insert(
                    "name".into(),
                    json!(format!("vestige-{}", ev.to_ascii_lowercase())),
                );
                entry.insert("trigger".into(), json!(ev));
                if matches!(ev, "PreToolUse" | "PostToolUse" | "PostFileSave") {
                    entry.insert("matcher".into(), json!(".*"));
                }
                entry.insert(
                    "action".into(),
                    json!({ "type": "command", "command": mk_cmd(ev) }),
                );
                push_unique_hook(arr, Value::Object(entry), &marker);
            }
        }
        HookShape::Crush => {
            if !doc.contains_key("$schema") {
                doc.insert("$schema".into(), json!("https://charm.land/crush.json"));
            }
            let hooks_obj = ensure_obj_field(doc, "hooks");
            for &ev in rt.events {
                let marker = format!("dispatch {} {ev}", rt.id);
                let entry = json!({
                    "name": format!("vestige-{}", ev.to_ascii_lowercase()),
                    "matcher": ".*",
                    "command": mk_cmd(ev),
                    "timeout": 12,
                });
                let arr = ensure_arr_field(hooks_obj, ev);
                push_unique_hook(arr, entry, &marker);
            }
        }
        HookShape::AmazonQ => {
            if !doc.contains_key("name") {
                doc.insert("name".into(), json!("q_cli_default"));
            }
            let hooks_obj = ensure_obj_field(doc, "hooks");
            for &ev in rt.events {
                let marker = format!("dispatch {} {ev}", rt.id);
                let mut entry = Map::new();
                if matches!(ev, "preToolUse" | "postToolUse") {
                    entry.insert("matcher".into(), json!("*"));
                }
                entry.insert("command".into(), json!(mk_cmd(ev)));
                entry.insert("timeout_ms".into(), json!(12000));
                let arr = ensure_arr_field(hooks_obj, ev);
                push_unique_hook(arr, Value::Object(entry), &marker);
            }
        }
    }
}

/// Configure MCP server + native Rust `vestige-hook` lifecycle hooks across detected
/// (or explicitly requested) runtimes with zero Node.js dependency.
pub fn run_native_runtime_init(opts: &NativeInitOptions) -> Result<NativeInitReport, String> {
    if !opts.dry_run {
        fs::create_dir_all(&opts.data_dir)
            .map_err(|e| format!("failed to create {}: {e}", opts.data_dir.display()))?;
        let _ = register_store(&opts.data_dir);
        if opts.guard {
            let op_dir = opts.home_dir.join(".operator");
            let _ = fs::create_dir_all(&op_dir);
            let mode_file = op_dir.join("mode");
            if !mode_file.exists() {
                let _ = fs::write(&mode_file, "enforce\n");
            }
        }
    }

    let mcp_bin = find_sibling_or_installed_binary("vestige-mcp", &opts.home_dir);
    let hook_bin = find_sibling_or_installed_binary("vestige-hook", &opts.home_dir);
    let vestige_bin = find_sibling_or_installed_binary("vestige", &opts.home_dir);

    let catalog = build_catalog(&opts.home_dir);
    let requested_norm: Vec<String> = opts
        .requested_runtimes
        .iter()
        .map(|s| normalize_runtime_id(s).to_string())
        .filter(|s| !s.is_empty())
        .collect();

    let mut detected_runtimes = Vec::new();
    let mut skipped_commented = Vec::new();
    let mut changes = Vec::new();

    for rt in &catalog {
        let selected = if requested_norm.is_empty() {
            runtime_is_detected(rt, &opts.home_dir)
        } else {
            requested_norm.iter().any(|r| r == rt.id)
        };
        if !selected {
            continue;
        }

        // Check for JSONC comments (#515) before modifying any JSON config file.
        if rt.mcp_shape != McpShape::CodexToml
            && rt.mcp_file.is_file()
            && let Ok(raw) = fs::read_to_string(&rt.mcp_file)
            && has_jsonc_comments(&raw)
        {
            skipped_commented.push(format!("{}: {}", rt.id, rt.mcp_file.display()));
            continue;
        }
        if let Some(hf) = &rt.hook_file
            && hf != &rt.mcp_file
            && hf.is_file()
            && let Ok(raw) = fs::read_to_string(hf)
            && has_jsonc_comments(&raw)
        {
            skipped_commented.push(format!("{}: {}", rt.id, hf.display()));
            continue;
        }

        detected_runtimes.push(rt.id.to_string());
        let same_file = rt.hook_file.as_ref() == Some(&rt.mcp_file);

        // 1. Update MCP configuration file (and hooks if same_file)
        if rt.mcp_shape == McpShape::CodexToml {
            let prev = fs::read_to_string(&rt.mcp_file).unwrap_or_default();
            if !prev.contains("[mcp_servers.vestige") {
                let mcp_str = serde_json::to_string(&mcp_bin.display().to_string())
                    .unwrap_or_else(|_| "\"vestige-mcp\"".into());
                let dir_str = serde_json::to_string(&opts.data_dir.display().to_string())
                    .unwrap_or_else(|_| "\"\"".into());
                let block = format!(
                    "{}[mcp_servers.vestige]\ncommand = {mcp_str}\nargs = [\"--data-dir\", {dir_str}]\n",
                    if prev.is_empty() || prev.ends_with('\n') {
                        if prev.is_empty() { "" } else { "\n" }
                    } else {
                        "\n\n"
                    }
                );
                let next = format!("{prev}{block}");
                let (changed, backup) = backup_and_write_atomic(&rt.mcp_file, &next, opts.dry_run)?;
                if changed {
                    changes.push(NativeInitFileChange {
                        runtime_id: rt.id.into(),
                        file: rt.mcp_file.display().to_string(),
                        action: "mcp_toml".into(),
                        backup,
                    });
                }
            }
        } else {
            let mut doc: Map<String, Value> = if rt.mcp_file.is_file() {
                let raw = fs::read_to_string(&rt.mcp_file)
                    .map_err(|e| format!("failed to read {}: {e}", rt.mcp_file.display()))?;
                if raw.trim().is_empty() {
                    Map::new()
                } else {
                    serde_json::from_str::<Map<String, Value>>(&raw).map_err(|e| {
                        format!("{} must contain a JSON object: {e}", rt.mcp_file.display())
                    })?
                }
            } else {
                Map::new()
            };

            let mcp_cmd = mcp_bin.display().to_string();
            let data_str = opts.data_dir.display().to_string();
            match rt.mcp_shape {
                McpShape::McpServers => {
                    let servers = ensure_obj_field(&mut doc, "mcpServers");
                    servers.entry("vestige".to_string()).or_insert_with(|| {
                        json!({
                            "command": mcp_cmd,
                            "args": ["--data-dir", data_str],
                        })
                    });
                    if opts.wrap_mcp {
                        wrap_other_mcp_servers(servers, &vestige_bin, &opts.data_dir, rt.id);
                    }
                }
                McpShape::VsCodeServers => {
                    let servers = ensure_obj_field(&mut doc, "servers");
                    servers.entry("vestige".to_string()).or_insert_with(|| {
                        json!({
                            "type": "stdio",
                            "command": mcp_cmd,
                            "args": ["--data-dir", data_str],
                        })
                    });
                    if opts.wrap_mcp {
                        wrap_other_mcp_servers(servers, &vestige_bin, &opts.data_dir, rt.id);
                    }
                }
                McpShape::OpenCodeMcp => {
                    let servers = ensure_obj_field(&mut doc, "mcp");
                    servers.entry("vestige".to_string()).or_insert_with(|| {
                        json!({
                            "type": "local",
                            "command": [mcp_cmd, "--data-dir", data_str],
                            "enabled": true,
                        })
                    });
                }
                McpShape::CrushMcp => {
                    let servers = ensure_obj_field(&mut doc, "mcp");
                    servers.entry("vestige".to_string()).or_insert_with(|| {
                        json!({
                            "command": mcp_cmd,
                            "args": ["--data-dir", data_str],
                        })
                    });
                    if opts.wrap_mcp {
                        wrap_other_mcp_servers(servers, &vestige_bin, &opts.data_dir, rt.id);
                    }
                }
                McpShape::ZedContextServers => {
                    let servers = ensure_obj_field(&mut doc, "context_servers");
                    servers.entry("vestige".to_string()).or_insert_with(|| {
                        json!({
                            "command": mcp_cmd,
                            "args": ["--data-dir", data_str],
                        })
                    });
                    if opts.wrap_mcp {
                        wrap_other_mcp_servers(servers, &vestige_bin, &opts.data_dir, rt.id);
                    }
                }
                McpShape::CodexToml => {}
            }

            if same_file {
                merge_hooks_into_json(&mut doc, rt, &hook_bin, &opts.data_dir);
            }

            let rendered = serde_json::to_string_pretty(&Value::Object(doc))
                .map_err(|e| e.to_string())?
                + "\n";
            let (changed, backup) = backup_and_write_atomic(&rt.mcp_file, &rendered, opts.dry_run)?;
            if changed {
                changes.push(NativeInitFileChange {
                    runtime_id: rt.id.into(),
                    file: rt.mcp_file.display().to_string(),
                    action: if same_file {
                        "mcp+hooks".into()
                    } else {
                        "mcp".into()
                    },
                    backup,
                });
            }
        }

        // 2. Update separate lifecycle hook config file when distinct from mcp_file
        if !same_file
            && let Some(hf) = &rt.hook_file
            && rt.hook_shape != HookShape::None
        {
            let mut hdoc: Map<String, Value> = if hf.is_file() {
                let raw = fs::read_to_string(hf)
                    .map_err(|e| format!("failed to read {}: {e}", hf.display()))?;
                if raw.trim().is_empty() {
                    Map::new()
                } else {
                    serde_json::from_str::<Map<String, Value>>(&raw)
                        .map_err(|e| format!("{} must contain a JSON object: {e}", hf.display()))?
                }
            } else {
                Map::new()
            };
            merge_hooks_into_json(&mut hdoc, rt, &hook_bin, &opts.data_dir);
            let rendered = serde_json::to_string_pretty(&Value::Object(hdoc))
                .map_err(|e| e.to_string())?
                + "\n";
            let (changed, backup) = backup_and_write_atomic(hf, &rendered, opts.dry_run)?;
            if changed {
                changes.push(NativeInitFileChange {
                    runtime_id: rt.id.into(),
                    file: hf.display().to_string(),
                    action: "hooks".into(),
                    backup,
                });
            }
        }
    }

    Ok(NativeInitReport {
        data_dir: opts.data_dir.display().to_string(),
        mcp_binary: mcp_bin.display().to_string(),
        hook_binary: hook_bin.display().to_string(),
        vestige_binary: vestige_bin.display().to_string(),
        detected_runtimes,
        skipped_commented,
        changes,
        dry_run: opts.dry_run,
    })
}

fn extract_proxy_fields(tool_input: &Value) -> (Option<String>, Option<String>) {
    let command = tool_input
        .get("command")
        .or_else(|| tool_input.get("cmd"))
        .or_else(|| tool_input.get("command_line"))
        .and_then(Value::as_str)
        .map(str::to_string);
    let primary_path = [
        "file_path",
        "path",
        "Path",
        "TargetFile",
        "target_file",
        "AbsolutePath",
        "uri",
    ]
    .iter()
    .find_map(|k| tool_input.get(*k).and_then(Value::as_str))
    .map(str::to_string);
    (command, primary_path)
}

/// Evaluate one JSON-RPC line inside the `vestige proxy` MCP stdio firewall.
///
/// Returns `Ok(None)` when the message is allowed (passing along the original or
/// rewritten JSON-RPC line via `Ok(Some((true, forward_line)))`), or
/// `Ok(Some((false, error_response_line)))` when the call is blocked fail-closed
/// before reaching the downstream MCP server.
pub fn evaluate_proxy_jsonrpc_line(
    line: &str,
    data_dir: &Path,
    runtime: &str,
    write_receipt: bool,
) -> (bool, String) {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return (true, String::new());
    }
    let Ok(msg) = serde_json::from_str::<Value>(trimmed) else {
        return (true, format!("{trimmed}\n"));
    };
    let method = msg
        .get("method")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    if method != "tools/call" {
        return (true, format!("{trimmed}\n"));
    }

    let req_id = msg.get("id").cloned().unwrap_or(Value::Null);
    let params = msg.get("params").cloned().unwrap_or_else(|| json!({}));
    let tool_name = params
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let tool_args = params
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| json!({}));
    let meta_passport = params
        .get("_meta")
        .and_then(|m| m.get("passportToken").or_else(|| m.get("passport_token")))
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| {
            std::env::var(vestige_hook::passport::PASSPORT_ENV_VAR)
                .ok()
                .filter(|s| !s.trim().is_empty())
        });

    let _ = data_dir;
    let (command, file_path) = extract_proxy_fields(&tool_args);
    let cwd = tool_args
        .get("cwd")
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| {
            std::env::current_dir()
                .ok()
                .map(|p| p.display().to_string())
        });

    let authority = if meta_passport.is_some() {
        GuardAuthority::Subagent
    } else {
        GuardAuthority::Agent
    };
    let payload_json = json!({
        "tool_name": tool_name,
        "tool_input": tool_args,
    })
    .to_string();
    let req = GuardEvalRequest {
        event: "PreToolUse".to_string(),
        runtime: runtime.to_string(),
        tool_name,
        command,
        file_path,
        cwd,
        payload_json,
        session_id: format!("proxy-{}", std::process::id()),
        authority,
        deterministic_rule_hit: None,
        completed_tools: Vec::new(),
        parse_error: false,
        passport_token: meta_passport,
        agent_id: None,
    };

    let mut verdict = evaluate_gate_request(req.clone());
    if verdict.decision != vestige_core::providers::GuardDecision::Allow {
        let op_home = operator_home_dir();
        let action_digest = crate::native_gate::compute_action_digest(&req);
        if try_consume_single_use_permit(&op_home, &action_digest) {
            verdict = vestige_core::providers::GuardEvalVerdict::allow(
                "vestige-owner-permit",
                verdict.latency_us,
            );
        }
    }

    let receipt = if write_receipt {
        let rpath = today_receipts_path(&operator_home_dir());
        append_receipt_o1(&rpath, &req, &verdict).ok()
    } else {
        None
    };

    if verdict.decision != vestige_core::providers::GuardDecision::Allow {
        let stop_text = format_stop_stderr(&verdict, receipt.as_ref(), &req);
        let resp = json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "isError": true,
                "content": [{ "type": "text", "text": stop_text }],
            }
        });
        return (false, format!("{resp}\n"));
    }

    (true, format!("{trimmed}\n"))
}

/// Run the native Rust MCP stdio firewall wrapping `<child_argv[0]> [child_argv[1..]...]`.
pub fn run_mcp_stdio_proxy(
    data_dir: &Path,
    runtime: &str,
    child_argv: &[String],
) -> Result<i32, String> {
    let Some((prog, args)) = child_argv.split_first() else {
        return Err("vestige proxy requires a downstream command after `--`".into());
    };
    let mut child = Command::new(prog)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .map_err(|e| format!("vestige proxy failed to spawn `{prog}`: {e}"))?;

    let mut child_stdin = child
        .stdin
        .take()
        .ok_or_else(|| "failed to open child stdin".to_string())?;
    let child_stdout = child
        .stdout
        .take()
        .ok_or_else(|| "failed to open child stdout".to_string())?;

    let out_mutex: Arc<Mutex<std::io::Stdout>> = Arc::new(Mutex::new(std::io::stdout()));
    let out_relay = Arc::clone(&out_mutex);
    let relay_handle = std::thread::spawn(move || {
        let reader = BufReader::new(child_stdout);
        for line in reader.lines() {
            let Ok(text) = line else {
                break;
            };
            let mut guard = out_relay.lock().unwrap_or_else(PoisonError::into_inner);
            if writeln!(guard, "{text}").is_err() || guard.flush().is_err() {
                break;
            }
        }
    });

    let stdin = std::io::stdin();
    let reader = BufReader::new(stdin.lock());
    for line in reader.lines() {
        let Ok(raw_line) = line else {
            break;
        };
        if raw_line.trim().is_empty() {
            continue;
        }
        let (forward, payload) = evaluate_proxy_jsonrpc_line(&raw_line, data_dir, runtime, true);
        if forward {
            if child_stdin.write_all(payload.as_bytes()).is_err() || child_stdin.flush().is_err() {
                break;
            }
        } else {
            let mut guard = out_mutex.lock().unwrap_or_else(PoisonError::into_inner);
            let _ = guard.write_all(payload.as_bytes());
            let _ = guard.flush();
        }
    }
    drop(child_stdin);
    let _ = relay_handle.join();
    let status = child
        .wait()
        .map_err(|e| format!("vestige proxy wait failed: {e}"))?;
    Ok(status.code().unwrap_or(1))
}
