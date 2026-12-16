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
    append_receipt_o1, compute_action_digest, evaluate_gate_request, format_stop_stderr,
    operator_home_dir, today_receipts_path, try_consume_single_use_permit,
};
use crate::store_registry::register_store;

#[derive(Debug, Clone)]
pub struct NativeInitOptions {
    pub home_dir: PathBuf,
    pub explicit_home: bool,
    pub data_dir: PathBuf,
    pub requested_runtimes: Vec<String>,
    pub guard: bool,
    pub dry_run: bool,
    pub wrap_mcp: bool,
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

fn build_catalog(home: &Path, explicit_home: bool) -> Vec<RuntimeSpec> {
    const CLAUDE_FULL: &[&str] = &[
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
    ];
    const CODEX_FULL: &[&str] = &[
        "SessionStart",
        "UserPromptSubmit",
        "PreToolUse",
        "PermissionRequest",
        "PostToolUse",
        "SubagentStart",
        "SubagentStop",
        "PreCompact",
        "Stop",
    ];
    const CURSOR_FULL: &[&str] = &[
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
    ];
    const GEMINI_EVENTS: &[&str] = &[
        "SessionStart",
        "BeforeAgent",
        "BeforeTool",
        "AfterTool",
        "PreCompress",
        "AfterAgent",
    ];
    const COPILOT_EVENTS: &[&str] = &[
        "sessionStart",
        "userPromptSubmitted",
        "preToolUse",
        "postToolUse",
        "errorOccurred",
        "preCompact",
        "subagentStart",
        "subagentStop",
        "agentStop",
    ];
    const WINDSURF_EVENTS: &[&str] = &[
        "pre_user_prompt",
        "pre_read_code",
        "pre_write_code",
        "pre_run_command",
        "pre_mcp_tool_use",
        "post_write_code",
        "post_run_command",
        "post_mcp_tool_use",
        "post_cascade_response",
    ];
    const KIRO_EVENTS: &[&str] = &[
        "UserPromptSubmit",
        "PreToolUse",
        "PostToolUse",
        "PostFileSave",
        "SessionEnd",
    ];
    const ROO_EVENTS: &[&str] = &[
        "sessionStart",
        "beforeSubmitPrompt",
        "preToolUse",
        "postToolUse",
        "preCompact",
        "stop",
    ];
    const AMZQ_EVENTS: &[&str] = &[
        "agentSpawn",
        "userPromptSubmit",
        "preToolUse",
        "postToolUse",
        "stop",
    ];
    const CLAUDE_STD: &[&str] = &[
        "SessionStart",
        "UserPromptSubmit",
        "PreToolUse",
        "PostToolUse",
        "PreCompact",
        "Stop",
    ];
    const CLAUDE_5: &[&str] = &[
        "SessionStart",
        "UserPromptSubmit",
        "PreToolUse",
        "PostToolUse",
        "Stop",
    ];
    const CURSOR_5: &[&str] = &[
        "sessionStart",
        "beforeSubmitPrompt",
        "preToolUse",
        "postToolUse",
        "stop",
    ];

    let scoped_env_dir = |var: &str, default_rel: &str| -> PathBuf {
        std::env::var_os(var)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .filter(|p| !explicit_home || p.starts_with(home))
            .unwrap_or_else(|| home.join(default_rel))
    };
    let xdg = scoped_env_dir("XDG_CONFIG_HOME", ".config");
    let app_support = if cfg!(target_os = "macos") {
        home.join("Library/Application Support")
    } else if cfg!(windows) {
        scoped_env_dir("APPDATA", "AppData/Roaming")
    } else {
        xdg.clone()
    };
    let copilot = scoped_env_dir("COPILOT_HOME", ".copilot");

    let rt = |id: &'static str,
              marker_rel: Option<&'static str>,
              mcp_file: PathBuf,
              mcp_shape: McpShape,
              hook_file: Option<PathBuf>,
              hook_shape: HookShape,
              events: &'static [&'static str]| RuntimeSpec {
        id,
        marker_rel,
        mcp_file,
        mcp_shape,
        hook_file,
        hook_shape,
        events,
    };

    vec![
        rt(
            "claude-code",
            Some(".claude"),
            home.join(".claude.json"),
            McpShape::McpServers,
            Some(home.join(".claude/settings.json")),
            HookShape::Claude,
            CLAUDE_FULL,
        ),
        rt(
            "codex",
            Some(".codex"),
            home.join(".codex/config.toml"),
            McpShape::CodexToml,
            Some(home.join(".codex/hooks.json")),
            HookShape::Claude,
            CODEX_FULL,
        ),
        rt(
            "cursor",
            Some(".cursor"),
            home.join(".cursor/mcp.json"),
            McpShape::McpServers,
            Some(home.join(".cursor/hooks.json")),
            HookShape::Cursor,
            CURSOR_FULL,
        ),
        rt(
            "gemini-cli",
            Some(".gemini"),
            home.join(".gemini/settings.json"),
            McpShape::McpServers,
            Some(home.join(".gemini/settings.json")),
            HookShape::GeminiMs,
            GEMINI_EVENTS,
        ),
        rt(
            "copilot",
            Some(".copilot"),
            copilot.join("mcp-config.json"),
            McpShape::McpServers,
            Some(copilot.join("hooks/vestige.json")),
            HookShape::Copilot,
            COPILOT_EVENTS,
        ),
        rt(
            "vscode",
            None,
            app_support.join("Code/User/mcp.json"),
            McpShape::VsCodeServers,
            None,
            HookShape::None,
            &[],
        ),
        rt(
            "claude-desktop",
            None,
            app_support.join("Claude/claude_desktop_config.json"),
            McpShape::McpServers,
            None,
            HookShape::None,
            &[],
        ),
        rt(
            "windsurf",
            Some(".codeium/windsurf"),
            home.join(".codeium/windsurf/mcp_config.json"),
            McpShape::McpServers,
            Some(home.join(".codeium/windsurf/hooks.json")),
            HookShape::Windsurf,
            WINDSURF_EVENTS,
        ),
        rt(
            "opencode",
            Some(".config/opencode"),
            xdg.join("opencode/opencode.json"),
            McpShape::OpenCodeMcp,
            None,
            HookShape::None,
            &[],
        ),
        rt(
            "junie",
            Some(".junie"),
            home.join(".junie/mcp/mcp.json"),
            McpShape::McpServers,
            None,
            HookShape::None,
            &[],
        ),
        rt(
            "zed",
            Some(".config/zed"),
            xdg.join("zed/settings.json"),
            McpShape::ZedContextServers,
            Some(xdg.join("zed/hooks.json")),
            HookShape::Cursor,
            &["sessionStart", "preToolUse", "postToolUse", "stop"],
        ),
        rt(
            "kiro",
            Some(".kiro"),
            home.join(".kiro/settings/mcp.json"),
            McpShape::McpServers,
            Some(home.join(".kiro/hooks/vestige.json")),
            HookShape::Kiro,
            KIRO_EVENTS,
        ),
        rt(
            "factory-droid",
            Some(".factory"),
            home.join(".factory/mcp.json"),
            McpShape::McpServers,
            Some(home.join(".factory/hooks.json")),
            HookShape::Claude,
            CLAUDE_STD,
        ),
        rt(
            "devin",
            Some(".config/devin"),
            xdg.join("devin/config.json"),
            McpShape::McpServers,
            Some(xdg.join("devin/hooks.v1.json")),
            HookShape::Claude,
            CLAUDE_STD,
        ),
        rt(
            "cline",
            Some(".cline"),
            home.join(".cline/data/settings/cline_mcp_settings.json"),
            McpShape::McpServers,
            None,
            HookShape::None,
            &[],
        ),
        rt(
            "roo-code",
            Some(".roo"),
            home.join(".roo/mcp.json"),
            McpShape::McpServers,
            Some(home.join(".roo/hooks.json")),
            HookShape::Cursor,
            ROO_EVENTS,
        ),
        rt(
            "kilo-code",
            Some(".kilocode"),
            home.join(".kilocode/mcp.json"),
            McpShape::McpServers,
            Some(home.join(".kilocode/hooks.json")),
            HookShape::Cursor,
            CURSOR_5,
        ),
        rt(
            "goose",
            Some(".config/goose"),
            xdg.join("goose/config.json"),
            McpShape::McpServers,
            Some(xdg.join("goose/hooks.json")),
            HookShape::Claude,
            CLAUDE_5,
        ),
        rt(
            "crush",
            Some(".config/crush"),
            xdg.join("crush/crush.json"),
            McpShape::CrushMcp,
            Some(xdg.join("crush/crush.json")),
            HookShape::Crush,
            &["PreToolUse", "PostToolUse"],
        ),
        rt(
            "openhands",
            Some(".openhands"),
            home.join(".openhands/settings.json"),
            McpShape::McpServers,
            Some(home.join(".openhands/hooks.json")),
            HookShape::Claude,
            CLAUDE_5,
        ),
        rt(
            "amazon-q",
            Some(".aws/amazonq"),
            home.join(".aws/amazonq/mcp.json"),
            McpShape::McpServers,
            Some(home.join(".aws/amazonq/cli-agents/q_cli_default.json")),
            HookShape::AmazonQ,
            AMZQ_EVENTS,
        ),
        rt(
            "continue",
            Some(".continue"),
            home.join(".continue/mcp.json"),
            McpShape::McpServers,
            Some(home.join(".continue/hooks.json")),
            HookShape::Cursor,
            CURSOR_5,
        ),
        rt(
            "amp",
            Some(".config/amp"),
            xdg.join("amp/settings.json"),
            McpShape::McpServers,
            Some(xdg.join("amp/hooks.json")),
            HookShape::Cursor,
            CURSOR_5,
        ),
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
    rt.mcp_file.exists()
        || rt.hook_file.as_ref().is_some_and(|hf| hf.exists())
        || rt.marker_rel.is_some_and(|m| home.join(m).exists())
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

fn read_json_object_or_empty(path: &Path) -> Result<Map<String, Value>, String> {
    if !path.is_file() {
        return Ok(Map::new());
    }
    let raw =
        fs::read_to_string(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    if raw.trim().is_empty() {
        Ok(Map::new())
    } else {
        serde_json::from_str::<Map<String, Value>>(&raw)
            .map_err(|e| format!("{} must contain a JSON object: {e}", path.display()))
    }
}

fn write_json_doc(
    path: &Path,
    doc: Map<String, Value>,
    runtime_id: &str,
    action: &str,
    dry_run: bool,
    changes: &mut Vec<NativeInitFileChange>,
) -> Result<(), String> {
    let rendered =
        serde_json::to_string_pretty(&Value::Object(doc)).map_err(|e| e.to_string())? + "\n";
    let (changed, backup) = backup_and_write_atomic(path, &rendered, dry_run)?;
    if changed {
        changes.push(NativeInitFileChange {
            runtime_id: runtime_id.into(),
            file: path.display().to_string(),
            action: action.into(),
            backup,
        });
    }
    Ok(())
}

fn ensure_obj_field<'a>(
    parent: &'a mut Map<String, Value>,
    key: &str,
) -> Option<&'a mut Map<String, Value>> {
    if !parent.get(key).is_some_and(Value::is_object) {
        parent.insert(key.to_string(), Value::Object(Map::new()));
    }
    parent.get_mut(key).and_then(Value::as_object_mut)
}

fn ensure_arr_field<'a>(
    parent: &'a mut Map<String, Value>,
    key: &str,
) -> Option<&'a mut Vec<Value>> {
    if !parent.get(key).is_some_and(Value::is_array) {
        parent.insert(key.to_string(), Value::Array(Vec::new()));
    }
    parent.get_mut(key).and_then(Value::as_array_mut)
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

fn push_event_hook(hooks_obj: &mut Map<String, Value>, ev: &str, candidate: Value, marker: &str) {
    if let Some(arr) = ensure_arr_field(hooks_obj, ev) {
        push_unique_hook(arr, candidate, marker);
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
        let Some(cmd_str) = obj
            .get("command")
            .and_then(Value::as_str)
            .filter(|s| !s.contains("vestige"))
            .map(str::to_string)
        else {
            continue;
        };
        let mut orig_args = obj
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
    let mk_cmd = |ev: &str| {
        format!(
            "{} dispatch {} {ev} --data-dir {} --with-reflex",
            shell_quote(&hook_str),
            rt.id,
            shell_quote(&data_str)
        )
    };
    let mk_ps_cmd = |ev: &str| {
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
            let Some(hooks_obj) = ensure_obj_field(doc, "hooks") else {
                return;
            };
            for &ev in rt.events {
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
                handler.insert("command".into(), json!(mk_cmd(ev)));
                handler.insert("timeout".into(), json!(if is_ms { 15000 } else { 15 }));
                if is_pre && !is_ms {
                    handler.insert("onFailure".into(), json!("block"));
                }
                let mut group = Map::new();
                if is_pre || is_post {
                    group.insert("matcher".into(), json!(if is_ms { ".*" } else { "*" }));
                }
                group.insert("hooks".into(), json!([Value::Object(handler)]));
                push_event_hook(hooks_obj, ev, Value::Object(group), &marker);
            }
        }
        HookShape::Cursor => {
            doc.entry("version".to_string()).or_insert_with(|| json!(1));
            let Some(hooks_obj) = ensure_obj_field(doc, "hooks") else {
                return;
            };
            for &ev in rt.events {
                let marker = format!("dispatch {} {ev}", rt.id);
                let fail_closed = matches!(
                    ev,
                    "preToolUse"
                        | "beforeShellExecution"
                        | "beforeMCPExecution"
                        | "beforeReadFile"
                        | "stop"
                );
                let mut entry = Map::from_iter([
                    ("command".into(), json!(mk_cmd(ev))),
                    ("timeout".into(), json!(12)),
                    ("failClosed".into(), json!(fail_closed)),
                ]);
                if matches!(ev, "preToolUse" | "postToolUse" | "postToolUseFailure") {
                    entry.insert("matcher".into(), json!(".*"));
                } else if ev == "beforeShellExecution" {
                    entry.insert("matcher".into(), json!("*"));
                }
                push_event_hook(hooks_obj, ev, Value::Object(entry), &marker);
            }
        }
        HookShape::Copilot => {
            doc.entry("version".to_string()).or_insert_with(|| json!(1));
            let Some(hooks_obj) = ensure_obj_field(doc, "hooks") else {
                return;
            };
            for &ev in rt.events {
                let marker = format!("dispatch {} {ev}", rt.id);
                let entry = json!({
                    "type": "command",
                    "bash": mk_cmd(ev),
                    "powershell": mk_ps_cmd(ev),
                    "timeoutSec": 15,
                });
                push_event_hook(hooks_obj, ev, entry, &marker);
            }
        }
        HookShape::Windsurf => {
            let Some(hooks_obj) = ensure_obj_field(doc, "hooks") else {
                return;
            };
            for &ev in rt.events {
                let marker = format!("dispatch {} {ev}", rt.id);
                let entry = json!({
                    "command": mk_cmd(ev),
                    "show_output": ev == "pre_user_prompt",
                });
                push_event_hook(hooks_obj, ev, entry, &marker);
            }
        }
        HookShape::Kiro => {
            doc.entry("version".to_string())
                .or_insert_with(|| json!("v1"));
            let Some(arr) = ensure_arr_field(doc, "hooks") else {
                return;
            };
            for &ev in rt.events {
                let marker = format!("dispatch {} {ev}", rt.id);
                let mut entry = Map::from_iter([
                    (
                        "name".into(),
                        json!(format!("vestige-{}", ev.to_ascii_lowercase())),
                    ),
                    ("trigger".into(), json!(ev)),
                ]);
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
            doc.entry("$schema".to_string())
                .or_insert_with(|| json!("https://charm.land/crush.json"));
            let Some(hooks_obj) = ensure_obj_field(doc, "hooks") else {
                return;
            };
            for &ev in rt.events {
                let marker = format!("dispatch {} {ev}", rt.id);
                let entry = json!({
                    "name": format!("vestige-{}", ev.to_ascii_lowercase()),
                    "matcher": ".*",
                    "command": mk_cmd(ev),
                    "timeout": 12,
                });
                push_event_hook(hooks_obj, ev, entry, &marker);
            }
        }
        HookShape::AmazonQ => {
            doc.entry("name".to_string())
                .or_insert_with(|| json!("q_cli_default"));
            let Some(hooks_obj) = ensure_obj_field(doc, "hooks") else {
                return;
            };
            for &ev in rt.events {
                let marker = format!("dispatch {} {ev}", rt.id);
                let mut entry = Map::new();
                if matches!(ev, "preToolUse" | "postToolUse") {
                    entry.insert("matcher".into(), json!("*"));
                }
                entry.insert("command".into(), json!(mk_cmd(ev)));
                entry.insert("timeout_ms".into(), json!(12000));
                push_event_hook(hooks_obj, ev, Value::Object(entry), &marker);
            }
        }
    }
}

/// Configure MCP server + native Rust `vestige-hook` lifecycle hooks across detected/requested runtimes.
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

    let catalog = build_catalog(&opts.home_dir, opts.explicit_home);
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

        if rt.mcp_shape != McpShape::CodexToml
            && rt.mcp_file.is_file()
            && fs::read_to_string(&rt.mcp_file).is_ok_and(|raw| has_jsonc_comments(&raw))
        {
            skipped_commented.push(format!("{}: {}", rt.id, rt.mcp_file.display()));
            continue;
        }
        if let Some(hf) = &rt.hook_file
            && hf != &rt.mcp_file
            && hf.is_file()
            && fs::read_to_string(hf).is_ok_and(|raw| has_jsonc_comments(&raw))
        {
            skipped_commented.push(format!("{}: {}", rt.id, hf.display()));
            continue;
        }

        detected_runtimes.push(rt.id.to_string());
        let same_file = rt.hook_file.as_ref() == Some(&rt.mcp_file);

        if rt.mcp_shape == McpShape::CodexToml {
            let prev = fs::read_to_string(&rt.mcp_file).unwrap_or_default();
            if !prev.contains("[mcp_servers.vestige") {
                let mcp_str = serde_json::to_string(&mcp_bin.display().to_string())
                    .unwrap_or_else(|_| "\"vestige-mcp\"".into());
                let dir_str = serde_json::to_string(&opts.data_dir.display().to_string())
                    .unwrap_or_else(|_| "\"\"".into());
                let lead = if prev.is_empty() {
                    ""
                } else if prev.ends_with('\n') {
                    "\n"
                } else {
                    "\n\n"
                };
                let next = format!(
                    "{prev}{lead}[mcp_servers.vestige]\ncommand = {mcp_str}\nargs = [\"--data-dir\", {dir_str}]\n"
                );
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
            let mut doc = read_json_object_or_empty(&rt.mcp_file)?;
            let mcp_cmd = mcp_bin.display().to_string();
            let data_str = opts.data_dir.display().to_string();

            if rt.mcp_shape == McpShape::OpenCodeMcp {
                if let Some(servers) = ensure_obj_field(&mut doc, "mcp") {
                    servers.entry("vestige".to_string()).or_insert_with(|| {
                        json!({
                            "type": "local",
                            "command": [mcp_cmd, "--data-dir", data_str],
                            "enabled": true,
                        })
                    });
                }
            } else {
                let key = match rt.mcp_shape {
                    McpShape::VsCodeServers => "servers",
                    McpShape::CrushMcp => "mcp",
                    McpShape::ZedContextServers => "context_servers",
                    McpShape::McpServers | McpShape::OpenCodeMcp | McpShape::CodexToml => {
                        "mcpServers"
                    }
                };
                if let Some(servers) = ensure_obj_field(&mut doc, key) {
                    servers.entry("vestige".to_string()).or_insert_with(|| {
                        if rt.mcp_shape == McpShape::VsCodeServers {
                            json!({
                                "type": "stdio",
                                "command": mcp_cmd,
                                "args": ["--data-dir", data_str],
                            })
                        } else {
                            json!({
                                "command": mcp_cmd,
                                "args": ["--data-dir", data_str],
                            })
                        }
                    });
                    if opts.wrap_mcp {
                        wrap_other_mcp_servers(servers, &vestige_bin, &opts.data_dir, rt.id);
                    }
                }
            }

            if same_file {
                merge_hooks_into_json(&mut doc, rt, &hook_bin, &opts.data_dir);
            }
            write_json_doc(
                &rt.mcp_file,
                doc,
                rt.id,
                if same_file { "mcp+hooks" } else { "mcp" },
                opts.dry_run,
                &mut changes,
            )?;
        }

        if !same_file
            && let Some(hf) = &rt.hook_file
            && rt.hook_shape != HookShape::None
        {
            let mut hdoc = read_json_object_or_empty(hf)?;
            merge_hooks_into_json(&mut hdoc, rt, &hook_bin, &opts.data_dir);
            write_json_doc(hf, hdoc, rt.id, "hooks", opts.dry_run, &mut changes)?;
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
    let command = ["command", "cmd", "command_line"]
        .into_iter()
        .find_map(|k| tool_input.get(k).and_then(Value::as_str))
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
    .into_iter()
    .find_map(|k| tool_input.get(k).and_then(Value::as_str))
    .map(str::to_string);
    (command, primary_path)
}

/// Evaluate one JSON-RPC line inside the `vestige proxy` MCP stdio firewall.
pub fn evaluate_proxy_jsonrpc_line(
    line: &str,
    data_dir: &Path,
    runtime: &str,
    write_receipt: bool,
) -> (bool, String) {
    let _ = data_dir;
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return (true, String::new());
    }
    let Ok(msg) = serde_json::from_str::<Value>(trimmed) else {
        return (true, format!("{trimmed}\n"));
    };
    if msg.get("method").and_then(Value::as_str) != Some("tools/call") {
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
    let req = GuardEvalRequest {
        event: "PreToolUse".to_string(),
        runtime: runtime.to_string(),
        payload_json: json!({ "tool_name": tool_name, "tool_input": tool_args }).to_string(),
        tool_name,
        command,
        file_path,
        cwd,
        session_id: format!("proxy-{}", std::process::id()),
        authority,
        deterministic_rule_hit: None,
        completed_tools: Vec::new(),
        parse_error: false,
        passport_token: meta_passport,
        agent_id: None,
    };

    let mut verdict = evaluate_gate_request(req.clone());
    if verdict.decision != GuardDecision::Allow
        && try_consume_single_use_permit(&operator_home_dir(), &compute_action_digest(&req))
    {
        verdict = GuardEvalVerdict::allow("vestige-owner-permit", verdict.latency_us);
    }

    let receipt = write_receipt
        .then(|| append_receipt_o1(&today_receipts_path(&operator_home_dir()), &req, &verdict).ok())
        .flatten();

    if verdict.decision != GuardDecision::Allow {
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
        for line in BufReader::new(child_stdout).lines() {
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
    for line in BufReader::new(stdin.lock()).lines() {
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
