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

const CLINE_EVENTS: &[&str] = &[
    "TaskStart",
    "UserPromptSubmit",
    "PreToolUse",
    "PostToolUse",
    "PreCompact",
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

/// Strip JSONC `//` line comments, `/* ... */` block comments, and trailing commas
/// before `}` or `]` while preserving all string literal contents verbatim.
pub fn strip_jsonc(raw: &str) -> String {
    let mut no_comments = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    let mut in_str = false;
    let mut esc = false;

    while let Some(c) = chars.next() {
        if in_str {
            no_comments.push(c);
            if esc {
                esc = false;
            } else if c == '\\' {
                esc = true;
            } else if c == '"' {
                in_str = false;
            }
            continue;
        }
        if c == '"' {
            in_str = true;
            no_comments.push(c);
            continue;
        }
        if c == '/' {
            if chars.peek() == Some(&'/') {
                let _ = chars.next();
                for nc in chars.by_ref() {
                    if nc == '\n' {
                        no_comments.push('\n');
                        break;
                    }
                }
                continue;
            }
            if chars.peek() == Some(&'*') {
                let _ = chars.next();
                let mut closed = false;
                while let Some(nc) = chars.next() {
                    if nc == '\n' {
                        no_comments.push('\n');
                    } else if nc == '*' && chars.peek() == Some(&'/') {
                        let _ = chars.next();
                        closed = true;
                        break;
                    }
                }
                if !closed {
                    // Preserve unclosed token so malformed syntax fails JSON parse cleanly.
                    no_comments.push_str("/*");
                }
                continue;
            }
        }
        no_comments.push(c);
    }

    // Second pass: drop trailing commas followed only by whitespace before `}` or `]`.
    let mut out = String::with_capacity(no_comments.len());
    let mut p2 = no_comments.chars().peekable();
    let mut in_str2 = false;
    let mut esc2 = false;
    while let Some(c) = p2.next() {
        if in_str2 {
            out.push(c);
            if esc2 {
                esc2 = false;
            } else if c == '\\' {
                esc2 = true;
            } else if c == '"' {
                in_str2 = false;
            }
            continue;
        }
        if c == '"' {
            in_str2 = true;
            out.push(c);
            continue;
        }
        if c == ',' {
            let mut ws_buf = String::new();
            while let Some(&nc) = p2.peek() {
                if nc.is_whitespace() {
                    ws_buf.push(nc);
                    let _ = p2.next();
                } else {
                    break;
                }
            }
            if matches!(p2.peek(), Some('}' | ']')) {
                out.push_str(&ws_buf);
                continue;
            }
            out.push(',');
            out.push_str(&ws_buf);
            continue;
        }
        out.push(c);
    }
    out
}

fn build_catalog(home: &Path, explicit_home: bool) -> Vec<RuntimeSpec> {
    const CLAUDE_FULL: &[&str] = &[
        "SessionStart",
        "UserPromptSubmit",
        "PreToolUse",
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

    let cline_vscode_storage = app_support.join("Code/User/globalStorage/saoudrizwan.claude-dev");
    let cline_vscode_mcp = cline_vscode_storage.join("settings/cline_mcp_settings.json");
    let cline_home_mcp = home.join(".cline/data/settings/cline_mcp_settings.json");
    let cline_mcp_path = if cline_vscode_mcp.exists()
        || (cline_vscode_storage.exists() && !cline_home_mcp.exists())
    {
        cline_vscode_mcp
    } else {
        cline_home_mcp
    };

    let agy_direct_dir = home.join(".gemini/antigravity");
    let agy_direct_mcp = agy_direct_dir.join("mcp_config.json");
    let agy_plugin_root = home.join(".gemini/config/plugins/vestige");
    let agy_mcp_path = if agy_direct_mcp.exists() || agy_direct_dir.exists() {
        agy_direct_mcp
    } else {
        agy_plugin_root.join("mcp_config.json")
    };

    let rt = |id: &'static str,
              marker_rel: Option<&'static str>,
              alt_marker_path: Option<PathBuf>,
              mcp_file: PathBuf,
              mcp_shape: McpShape,
              hook_file: Option<PathBuf>,
              hook_shape: HookShape,
              events: &'static [&'static str]| RuntimeSpec {
        id,
        marker_rel,
        alt_marker_path,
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
            None,
            home.join(".claude.json"),
            McpShape::McpServers,
            Some(home.join(".claude/settings.json")),
            HookShape::Claude,
            CLAUDE_FULL,
        ),
        rt(
            "codex",
            Some(".codex"),
            None,
            home.join(".codex/config.toml"),
            McpShape::CodexToml,
            Some(home.join(".codex/hooks.json")),
            HookShape::Claude,
            CODEX_FULL,
        ),
        rt(
            "cursor",
            Some(".cursor"),
            None,
            home.join(".cursor/mcp.json"),
            McpShape::McpServers,
            Some(home.join(".cursor/hooks.json")),
            HookShape::Cursor,
            CURSOR_FULL,
        ),
        rt(
            "gemini-cli",
            Some(".gemini"),
            None,
            home.join(".gemini/settings.json"),
            McpShape::McpServers,
            Some(home.join(".gemini/settings.json")),
            HookShape::GeminiMs,
            GEMINI_EVENTS,
        ),
        rt(
            "antigravity",
            Some(".gemini/antigravity"),
            Some(home.join(".gemini/config")),
            agy_mcp_path,
            McpShape::McpServers,
            Some(agy_plugin_root.join("hooks.json")),
            HookShape::AntigravityPlugin,
            ANTIGRAVITY_EVENTS,
        ),
        rt(
            "copilot",
            Some(".copilot"),
            None,
            copilot.join("mcp-config.json"),
            McpShape::McpServers,
            Some(copilot.join("hooks/vestige.json")),
            HookShape::Copilot,
            COPILOT_EVENTS,
        ),
        rt(
            "vscode",
            None,
            Some(app_support.join("Code/User")),
            app_support.join("Code/User/mcp.json"),
            McpShape::VsCodeServers,
            None,
            HookShape::None,
            &[],
        ),
        rt(
            "claude-desktop",
            None,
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
            None,
            home.join(".codeium/windsurf/mcp_config.json"),
            McpShape::McpServers,
            Some(home.join(".codeium/windsurf/hooks.json")),
            HookShape::Windsurf,
            WINDSURF_EVENTS,
        ),
        rt(
            "opencode",
            Some(".config/opencode"),
            Some(xdg.join("opencode")),
            xdg.join("opencode/opencode.json"),
            McpShape::OpenCodeMcp,
            Some(xdg.join("opencode/plugins/vestige/index.js")),
            HookShape::OpenCodePlugin,
            CLAUDE_STD,
        ),
        rt(
            "junie",
            Some(".junie"),
            None,
            home.join(".junie/mcp/mcp.json"),
            McpShape::McpServers,
            None,
            HookShape::None,
            &[],
        ),
        rt(
            "zed",
            Some(".config/zed"),
            Some(xdg.join("zed")),
            xdg.join("zed/settings.json"),
            McpShape::ZedContextServers,
            Some(xdg.join("zed/hooks.json")),
            HookShape::Cursor,
            &["sessionStart", "preToolUse", "postToolUse", "stop"],
        ),
        rt(
            "kiro",
            Some(".kiro"),
            None,
            home.join(".kiro/settings/mcp.json"),
            McpShape::McpServers,
            Some(home.join(".kiro/hooks/vestige.json")),
            HookShape::Kiro,
            KIRO_EVENTS,
        ),
        rt(
            "factory-droid",
            Some(".factory"),
            None,
            home.join(".factory/mcp.json"),
            McpShape::McpServers,
            Some(home.join(".factory/hooks.json")),
            HookShape::Claude,
            CLAUDE_STD,
        ),
        rt(
            "devin",
            Some(".config/devin"),
            Some(xdg.join("devin")),
            xdg.join("devin/config.json"),
            McpShape::McpServers,
            Some(xdg.join("devin/hooks.v1.json")),
            HookShape::Claude,
            CLAUDE_STD,
        ),
        rt(
            "cline",
            Some(".cline"),
            Some(cline_vscode_storage),
            cline_mcp_path,
            McpShape::McpServers,
            Some(home.join(".cline/hooks")),
            HookShape::ClineScripts,
            CLINE_EVENTS,
        ),
        rt(
            "roo-code",
            Some(".roo"),
            None,
            home.join(".roo/mcp.json"),
            McpShape::McpServers,
            Some(home.join(".roo/hooks.json")),
            HookShape::Cursor,
            ROO_EVENTS,
        ),
        rt(
            "kilo-code",
            Some(".kilocode"),
            None,
            home.join(".kilocode/mcp.json"),
            McpShape::McpServers,
            Some(home.join(".kilocode/hooks.json")),
            HookShape::Cursor,
            CURSOR_5,
        ),
        rt(
            "goose",
            Some(".config/goose"),
            Some(xdg.join("goose")),
            xdg.join("goose/config.json"),
            McpShape::McpServers,
            Some(xdg.join("goose/hooks.json")),
            HookShape::Claude,
            CLAUDE_5,
        ),
        rt(
            "crush",
            Some(".config/crush"),
            Some(xdg.join("crush")),
            xdg.join("crush/crush.json"),
            McpShape::CrushMcp,
            Some(xdg.join("crush/crush.json")),
            HookShape::Crush,
            &["PreToolUse", "PostToolUse"],
        ),
        rt(
            "openhands",
            Some(".openhands"),
            None,
            home.join(".openhands/settings.json"),
            McpShape::McpServers,
            Some(home.join(".openhands/hooks.json")),
            HookShape::Claude,
            CLAUDE_5,
        ),
        rt(
            "amazon-q",
            Some(".aws/amazonq"),
            None,
            home.join(".aws/amazonq/mcp.json"),
            McpShape::McpServers,
            Some(home.join(".aws/amazonq/cli-agents/q_cli_default.json")),
            HookShape::AmazonQ,
            AMZQ_EVENTS,
        ),
        rt(
            "continue",
            Some(".continue"),
            None,
            home.join(".continue/mcp.json"),
            McpShape::McpServers,
            Some(home.join(".continue/hooks.json")),
            HookShape::Cursor,
            CURSOR_5,
        ),
        rt(
            "amp",
            Some(".config/amp"),
            Some(xdg.join("amp")),
            xdg.join("amp/settings.json"),
            McpShape::McpServers,
            Some(xdg.join("amp/hooks.json")),
            HookShape::Cursor,
            CURSOR_5,
        ),
        rt(
            "xcode",
            Some("Library/Developer/Xcode"),
            None,
            home.join("Library/Developer/Xcode/CodingAssistant/ClaudeAgentConfig/.claude"),
            McpShape::XcodeProjects,
            Some(
                home.join(
                    "Library/Developer/Xcode/CodingAssistant/ClaudeAgentConfig/settings.json",
                ),
            ),
            HookShape::Claude,
            CLAUDE_STD,
        ),
    ]
}

fn normalize_runtime_id(raw: &str) -> &str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "claude" | "claude-code" => "claude-code",
        "gemini" | "gemini-cli" => "gemini-cli",
        "agy" | "antigravity" => "antigravity",
        "code" | "vs-code" | "vscode" => "vscode",
        "factory" | "droid" | "factory-droid" => "factory-droid",
        "roo" | "roo-code" => "roo-code",
        "kilo" | "kilo-code" => "kilo-code",
        "q" | "amazon-q" => "amazon-q",
        "xcode" | "xcode-26" => "xcode",
        _ => raw.trim(),
    }
}

fn runtime_is_detected(rt: &RuntimeSpec, home: &Path) -> bool {
    rt.mcp_file.exists()
        || rt.hook_file.as_ref().is_some_and(|hf| hf.exists())
        || rt.marker_rel.is_some_and(|m| home.join(m).exists())
        || rt.alt_marker_path.as_ref().is_some_and(|p| p.exists())
}

fn set_executable_if_unix(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(meta) = fs::metadata(path) {
            let mut perms = meta.permissions();
            perms.set_mode(0o755);
            let _ = fs::set_permissions(path, perms);
        }
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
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

fn remove_file_if_present(
    path: &Path,
    runtime_id: &str,
    action: &str,
    dry_run: bool,
    changes: &mut Vec<NativeInitFileChange>,
) -> Result<(), String> {
    if !path.is_file() {
        return Ok(());
    }
    if !dry_run {
        fs::remove_file(path).map_err(|e| format!("failed to remove {}: {e}", path.display()))?;
    }
    changes.push(NativeInitFileChange {
        runtime_id: runtime_id.into(),
        file: path.display().to_string(),
        action: action.into(),
        backup: None,
    });
    Ok(())
}

fn read_json_object_or_empty(path: &Path) -> Result<Map<String, Value>, String> {
    if !path.is_file() {
        return Ok(Map::new());
    }
    let raw =
        fs::read_to_string(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let cleaned = strip_jsonc(&raw);
    if cleaned.trim().is_empty() {
        Ok(Map::new())
    } else {
        serde_json::from_str::<Map<String, Value>>(&cleaned)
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
    if dry_run {
        preview_hooks(path, &doc)?;
    }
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

/// Show on stderr the hooks a dry run would leave in `path`. Only the `hooks`
/// block is printed, never `env` or server settings, which can hold tokens.
fn preview_hooks(path: &Path, doc: &Map<String, Value>) -> Result<(), String> {
    let Some(hooks) = doc.get("hooks") else {
        return Ok(());
    };
    let rendered = serde_json::to_string_pretty(hooks).map_err(|e| e.to_string())?;
    writeln!(
        std::io::stderr(),
        "hooks after install, {}:\n{rendered}",
        path.display()
    )
    .map_err(|e| e.to_string())
}

fn write_text_file(
    path: &Path,
    contents: &str,
    executable: bool,
    runtime_id: &str,
    action: &str,
    dry_run: bool,
    changes: &mut Vec<NativeInitFileChange>,
) -> Result<(), String> {
    let (changed, backup) = backup_and_write_atomic(path, contents, dry_run)?;
    if !dry_run && executable && path.is_file() {
        set_executable_if_unix(path);
    }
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
    let mut replaced = false;
    let mut next = Vec::with_capacity(arr.len() + 1);
    for existing in std::mem::take(arr) {
        let matches = existing == candidate
            || serde_json::to_string(&existing).is_ok_and(|s| s.contains(hook_cmd_marker));
        if matches {
            if !replaced {
                next.push(candidate.clone());
                replaced = true;
            }
        } else {
            next.push(existing);
        }
    }
    if !replaced {
        next.push(candidate);
    }
    *arr = next;
}

fn push_event_hook(hooks_obj: &mut Map<String, Value>, ev: &str, candidate: Value, marker: &str) {
    if let Some(arr) = ensure_arr_field(hooks_obj, ev) {
        push_unique_hook(arr, candidate, marker);
    }
}

fn is_vestige_hook_command_text(cmd: &str) -> bool {
    let lower = cmd.to_ascii_lowercase();
    lower.contains("vestige-hook")
        || lower.contains("vestige-bridge")
        || lower.contains("agy-bridge")
        || lower.contains("operator-stop-memory")
        || lower.contains("vestige capsule")
        || (lower.contains("vestige") && lower.contains("capsule --data-dir"))
        || lower.contains("vestige hook ")
        || lower.contains("vestige gate ")
}

/// Vestige hook shapes written by older installers that a 7.2 server refuses
/// or that read the wrong store: `mcp_tool` calls, the `.cjs` shims and a
/// session capsule without `--data-dir`.
fn is_legacy_vestige_hook(val: &Value) -> bool {
    let Some(obj) = val.as_object() else {
        return false;
    };
    if obj.get("type").and_then(Value::as_str) == Some("mcp_tool") {
        return obj.get("server").and_then(Value::as_str) == Some("vestige");
    }
    obj.get("command")
        .and_then(Value::as_str)
        .is_some_and(|command| {
            let text = command
                .to_ascii_lowercase()
                .replace('\\', "/")
                .replace(['"', '\''], "")
                .replace(".exe", "");
            text.contains("/.vestige/memory/hooks/")
                || (text.contains("vestige")
                    && (text.contains("guard.cjs")
                        || text.contains("memory.cjs")
                        || text.contains("synthesis-")))
                || (text.contains("vestige capsule") && !text.contains("--data-dir"))
        })
}

/// Drop legacy Vestige hooks and deprecated Vestige `PermissionRequest` entries,
/// keeping every other hook and group as it was.
fn remove_legacy_hooks(doc: &mut Map<String, Value>) {
    let Some(events) = doc.get_mut("hooks").and_then(Value::as_object_mut) else {
        return;
    };
    let mut emptied = Vec::new();
    for (event, value) in events.iter_mut() {
        let Some(groups) = value.as_array_mut() else {
            continue;
        };
        let is_perm_req = event == "PermissionRequest";
        let had = groups.len();
        groups.retain_mut(|group| {
            if is_legacy_vestige_hook(group) || (is_perm_req && value_is_vestige_hook_leaf(group)) {
                return false;
            }
            let Some(inner) = group.get_mut("hooks").and_then(Value::as_array_mut) else {
                return true;
            };
            let before = inner.len();
            inner.retain(|leaf| {
                !is_legacy_vestige_hook(leaf) && !(is_perm_req && value_is_vestige_hook_leaf(leaf))
            });
            !inner.is_empty() || before == 0
        });
        if had > 0 && groups.is_empty() {
            emptied.push(event.clone());
        }
    }
    for event in emptied {
        events.remove(&event);
    }
}

fn value_is_vestige_hook_leaf(val: &Value) -> bool {
    let Some(obj) = val.as_object() else {
        return false;
    };
    for key in ["command", "bash", "powershell"] {
        if obj
            .get(key)
            .and_then(Value::as_str)
            .is_some_and(is_vestige_hook_command_text)
        {
            return true;
        }
    }
    if let Some(action_cmd) = obj
        .get("action")
        .and_then(Value::as_object)
        .and_then(|a| a.get("command"))
        .and_then(Value::as_str)
        && is_vestige_hook_command_text(action_cmd)
    {
        return true;
    }
    false
}

fn remove_vestige_hooks_from_json(doc: &mut Map<String, Value>) -> bool {
    let mut changed = false;
    // Antigravity top-level `"vestige": { ... }` hook map
    if doc.get("vestige").is_some_and(Value::is_object) {
        doc.remove("vestige");
        changed = true;
    }

    if let Some(hooks_val) = doc.get_mut("hooks") {
        if let Some(arr) = hooks_val.as_array_mut() {
            // Kiro flat `"hooks": [ { "name": ..., "action": { "command": ... } } ]`
            let before = arr.len();
            arr.retain(|item| !value_is_vestige_hook_leaf(item));
            if arr.len() != before {
                changed = true;
            }
        } else if let Some(hooks_obj) = hooks_val.as_object_mut() {
            let mut empty_events = Vec::new();
            for (ev_key, ev_val) in hooks_obj.iter_mut() {
                let Some(groups) = ev_val.as_array_mut() else {
                    continue;
                };
                let mut ev_changed = false;
                let mut next_groups = Vec::with_capacity(groups.len());
                for mut item in std::mem::take(groups) {
                    if value_is_vestige_hook_leaf(&item) {
                        ev_changed = true;
                        continue;
                    }
                    if let Some(item_obj) = item.as_object_mut()
                        && let Some(inner_arr) =
                            item_obj.get_mut("hooks").and_then(Value::as_array_mut)
                    {
                        let inner_before = inner_arr.len();
                        inner_arr.retain(|leaf| !value_is_vestige_hook_leaf(leaf));
                        if inner_arr.len() != inner_before {
                            ev_changed = true;
                        }
                        if inner_arr.is_empty() {
                            continue;
                        }
                    }
                    next_groups.push(item);
                }
                *groups = next_groups;
                if ev_changed {
                    changed = true;
                    if groups.is_empty() {
                        empty_events.push(ev_key.clone());
                    }
                }
            }
            for k in empty_events {
                hooks_obj.remove(&k);
            }
            if changed && hooks_obj.is_empty() {
                doc.remove("hooks");
            }
        }
    }
    changed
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

        // Case 1: OpenCode `"command": ["prog", "arg1", ...]`
        if let Some(cmd_arr) = obj.get("command").and_then(Value::as_array).cloned() {
            let Some(first_cmd) = cmd_arr.first().and_then(Value::as_str) else {
                continue;
            };
            if first_cmd.contains("vestige") || cmd_arr.iter().any(|v| v.as_str() == Some("proxy"))
            {
                continue;
            }
            let mut wrapped = vec![
                json!(vestige_str),
                json!("--data-dir"),
                json!(data_str),
                json!("proxy"),
                json!("--runtime"),
                json!(runtime_id),
                json!("--"),
            ];
            wrapped.extend(cmd_arr);
            obj.insert("command".into(), Value::Array(wrapped));
            continue;
        }

        // Case 2: Zed `"command": { "path": "prog", "args": [...] }`
        if let Some(cmd_obj) = obj.get_mut("command").and_then(Value::as_object_mut) {
            let Some(orig_path) = cmd_obj
                .get("path")
                .and_then(Value::as_str)
                .filter(|s| !s.contains("vestige"))
                .map(str::to_string)
            else {
                continue;
            };
            let mut orig_args = cmd_obj
                .get("args")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            if orig_args.iter().any(|v| v.as_str() == Some("proxy")) {
                continue;
            }
            let mut wrapped_args = vec![
                json!("--data-dir"),
                json!(data_str),
                json!("proxy"),
                json!("--runtime"),
                json!(runtime_id),
                json!("--"),
                json!(orig_path),
            ];
            wrapped_args.append(&mut orig_args);
            cmd_obj.insert("path".into(), json!(vestige_str));
            cmd_obj.insert("args".into(), Value::Array(wrapped_args));
            continue;
        }

        // Case 3: Standard `"command": "prog", "args": [...]`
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
        if orig_args.iter().any(|v| v.as_str() == Some("proxy")) {
            continue;
        }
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

fn unwrap_proxy_argv(argv: &[Value]) -> Option<(String, Vec<Value>)> {
    let has_proxy = argv.iter().any(|v| v.as_str() == Some("proxy"));
    if !has_proxy {
        return None;
    }
    let sep_pos = argv.iter().position(|v| v.as_str() == Some("--"))?;
    let tail = argv.get(sep_pos + 1..)?;
    let orig_cmd = tail.first()?.as_str()?.to_string();
    let orig_args = tail.get(1..).unwrap_or(&[]).to_vec();
    Some((orig_cmd, orig_args))
}

fn unwrap_and_remove_vestige_mcp_servers(servers_map: &mut Map<String, Value>) -> bool {
    let mut changed = servers_map.remove("vestige").is_some();
    for entry in servers_map.values_mut() {
        let Some(obj) = entry.as_object_mut() else {
            continue;
        };
        if let Some(cmd_arr) = obj.get("command").and_then(Value::as_array).cloned() {
            if cmd_arr
                .first()
                .and_then(Value::as_str)
                .is_some_and(|c| c.contains("vestige"))
                && let Some((orig_cmd, orig_args)) = unwrap_proxy_argv(&cmd_arr)
            {
                let mut restored = Vec::with_capacity(1 + orig_args.len());
                restored.push(json!(orig_cmd));
                restored.extend(orig_args);
                obj.insert("command".into(), Value::Array(restored));
                changed = true;
            }
            continue;
        }
        if let Some(cmd_obj) = obj.get_mut("command").and_then(Value::as_object_mut) {
            let is_vestige = cmd_obj
                .get("path")
                .and_then(Value::as_str)
                .is_some_and(|s| s.contains("vestige"));
            if is_vestige
                && let Some(args_arr) = cmd_obj.get("args").and_then(Value::as_array).cloned()
                && let Some((orig_cmd, orig_args)) = unwrap_proxy_argv(&args_arr)
            {
                cmd_obj.insert("path".into(), json!(orig_cmd));
                cmd_obj.insert("args".into(), Value::Array(orig_args));
                changed = true;
            }
            continue;
        }
        let is_vestige = obj
            .get("command")
            .and_then(Value::as_str)
            .is_some_and(|s| s.contains("vestige"));
        if is_vestige
            && let Some(args_arr) = obj.get("args").and_then(Value::as_array).cloned()
            && let Some((orig_cmd, orig_args)) = unwrap_proxy_argv(&args_arr)
        {
            obj.insert("command".into(), json!(orig_cmd));
            obj.insert("args".into(), Value::Array(orig_args));
            changed = true;
        }
    }
    changed
}

fn strip_vestige_codex_toml_section(prev: &str) -> Option<String> {
    if !prev.contains("[mcp_servers.vestige") {
        return None;
    }
    let mut out_lines = Vec::new();
    let mut skipping = false;
    for line in prev.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            if trimmed == "[mcp_servers.vestige]" || trimmed.starts_with("[mcp_servers.vestige.") {
                skipping = true;
                continue;
            }
            skipping = false;
        }
        if !skipping {
            out_lines.push(line);
        }
    }
    let mut joined = out_lines.join("\n");
    while joined.ends_with("\n\n") {
        joined.pop();
    }
    if !joined.is_empty() && !joined.ends_with('\n') {
        joined.push('\n');
    }
    (joined != prev).then_some(joined)
}

fn build_antigravity_hooks_doc(hook_bin: &Path, data_dir: &Path) -> Map<String, Value> {
    let hook_str = hook_bin.display().to_string();
    let data_str = data_dir.display().to_string();
    let mk_cmd = |ev: &str| {
        format!(
            "{} dispatch antigravity {ev} --data-dir {} --with-reflex",
            shell_quote(&hook_str),
            shell_quote(&data_str)
        )
    };
    let mut vestige_map = Map::new();
    for &ev in ANTIGRAVITY_EVENTS {
        let timeout = if ev == "PreToolUse" {
            30
        } else if matches!(ev, "PostInvocation" | "SubagentStart") {
            15
        } else {
            20
        };
        let entry = if matches!(ev, "PreToolUse" | "PostToolUse") {
            json!({
                "matcher": ".*",
                "hooks": [{
                    "type": "command",
                    "command": mk_cmd(ev),
                    "timeout": timeout,
                }]
            })
        } else {
            json!({
                "type": "command",
                "command": mk_cmd(ev),
                "timeout": timeout,
            })
        };
        vestige_map.insert(ev.to_string(), json!([entry]));
    }
    let mut root = Map::new();
    root.insert("vestige".to_string(), Value::Object(vestige_map));
    root
}

fn install_antigravity_plugin_bundle(
    home: &Path,
    mcp_bin: &Path,
    hook_bin: &Path,
    data_dir: &Path,
    dry_run: bool,
    changes: &mut Vec<NativeInitFileChange>,
) -> Result<(), String> {
    let plugin_root = home.join(".gemini/config/plugins/vestige");
    let mut manifest = Map::new();
    manifest.insert("name".into(), json!("vestige"));
    manifest.insert("version".into(), json!(env!("CARGO_PKG_VERSION")));
    manifest.insert(
        "description".into(),
        json!("Deterministic local memory, causal proof, and fail-closed safety nervous system for Antigravity."),
    );
    manifest.insert("author".into(), json!("Vestige"));
    manifest.insert(
        "homepage".into(),
        json!("https://github.com/samvallad33/vestige"),
    );
    manifest.insert(
        "repository".into(),
        json!("https://github.com/samvallad33/vestige"),
    );
    manifest.insert("logo".into(), json!("assets/logo.svg"));
    write_json_doc(
        &plugin_root.join("plugin.json"),
        manifest,
        "antigravity",
        "plugin_manifest",
        dry_run,
        changes,
    )?;

    let hooks_doc = build_antigravity_hooks_doc(hook_bin, data_dir);
    write_json_doc(
        &plugin_root.join("hooks.json"),
        hooks_doc,
        "antigravity",
        "hooks",
        dry_run,
        changes,
    )?;

    let plugin_mcp_path = plugin_root.join("mcp_config.json");
    let mut plugin_mcp_doc = read_json_object_or_empty(&plugin_mcp_path)?;
    if let Some(servers) = ensure_obj_field(&mut plugin_mcp_doc, "mcpServers") {
        servers.insert(
            "vestige".into(),
            json!({
                "command": mcp_bin.display().to_string(),
                "args": ["--data-dir", data_dir.display().to_string()],
            }),
        );
    }
    write_json_doc(
        &plugin_mcp_path,
        plugin_mcp_doc,
        "antigravity",
        "plugin_mcp",
        dry_run,
        changes,
    )?;

    write_text_file(
        &plugin_root.join("rules/AGENTS.md"),
        "# Vestige Protocol\n\nRecall active constraints before editing and record verified decisions in Strata.\n",
        false,
        "antigravity",
        "plugin_asset",
        dry_run,
        changes,
    )?;
    write_text_file(
        &plugin_root.join("skills/vestige-protocol/SKILL.md"),
        "---\nname: vestige-protocol\ndescription: Deterministic Strata memory, causal proof, and active rule verification.\n---\n# Vestige Protocol\n\nUse `recall`, `remember`, and `causal_walk` to ground edits in verified causal history.\n",
        false,
        "antigravity",
        "plugin_asset",
        dry_run,
        changes,
    )?;
    write_text_file(
        &plugin_root.join("assets/logo.svg"),
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 64 64\"><circle cx=\"32\" cy=\"32\" r=\"28\" fill=\"none\" stroke=\"#5eead4\" stroke-width=\"4\"/><circle cx=\"32\" cy=\"32\" r=\"10\" fill=\"#5eead4\"/></svg>\n",
        false,
        "antigravity",
        "plugin_asset",
        dry_run,
        changes,
    )?;
    Ok(())
}

fn uninstall_antigravity_plugin_bundle(
    home: &Path,
    dry_run: bool,
    changes: &mut Vec<NativeInitFileChange>,
) -> Result<(), String> {
    let plugin_root = home.join(".gemini/config/plugins/vestige");
    for rel in [
        "plugin.json",
        "hooks.json",
        "mcp_config.json",
        "rules/AGENTS.md",
        "skills/vestige-protocol/SKILL.md",
        "assets/logo.svg",
    ] {
        remove_file_if_present(
            &plugin_root.join(rel),
            "antigravity",
            "uninstall_plugin",
            dry_run,
            changes,
        )?;
    }
    Ok(())
}

fn install_cline_hook_scripts(
    hooks_dir: &Path,
    hook_bin: &Path,
    data_dir: &Path,
    dry_run: bool,
    changes: &mut Vec<NativeInitFileChange>,
) -> Result<(), String> {
    let hook_q = shell_quote(&hook_bin.display().to_string());
    let data_q = shell_quote(&data_dir.display().to_string());
    for &ev in CLINE_EVENTS {
        let script_path = hooks_dir.join(ev);
        let script = if ev == "PreToolUse" {
            format!(
                "#!/bin/sh\n# vestige-managed-cline-hook\n{hook_q} dispatch cline {ev} --data-dir {data_q} --with-reflex || printf '{{\"cancel\":true,\"errorMessage\":\"Vestige PreToolUse hook failed (fail-closed).\"}}\\n'\n"
            )
        } else {
            format!(
                "#!/bin/sh\n# vestige-managed-cline-hook\n{hook_q} dispatch cline {ev} --data-dir {data_q} --with-reflex || printf '{{}}\\n'\n"
            )
        };
        write_text_file(
            &script_path,
            &script,
            true,
            "cline",
            "hook_script",
            dry_run,
            changes,
        )?;
    }
    Ok(())
}

fn uninstall_cline_hook_scripts(
    hooks_dir: &Path,
    dry_run: bool,
    changes: &mut Vec<NativeInitFileChange>,
) -> Result<(), String> {
    for &ev in CLINE_EVENTS {
        let script_path = hooks_dir.join(ev);
        if script_path.is_file()
            && let Ok(raw) = fs::read_to_string(&script_path)
            && (raw.contains("vestige-managed-cline-hook")
                || raw.contains("vestige-hook")
                || raw.contains("vestige-bridge"))
        {
            remove_file_if_present(&script_path, "cline", "uninstall_hook", dry_run, changes)?;
        }
    }
    Ok(())
}

fn install_opencode_plugin(
    plugin_index_path: &Path,
    hook_bin: &Path,
    data_dir: &Path,
    dry_run: bool,
    changes: &mut Vec<NativeInitFileChange>,
) -> Result<(), String> {
    let Some(plugin_dir) = plugin_index_path.parent() else {
        return Ok(());
    };
    let hook_lit = serde_json::to_string(&hook_bin.display().to_string())
        .unwrap_or_else(|_| "\"vestige-hook\"".into());
    let data_lit =
        serde_json::to_string(&data_dir.display().to_string()).unwrap_or_else(|_| "\"\"".into());
    let index_js = format!(
        r#"// vestige-managed-opencode-plugin
import {{ spawnSync }} from "node:child_process";

const HOOK_BIN = {hook_lit};
const DATA_DIR = {data_lit};

function callVestigeHook(event, payload, cwd) {{
  const isPre = event === "PreToolUse";
  const res = spawnSync(
    HOOK_BIN,
    ["dispatch", "opencode", event, "--data-dir", DATA_DIR, "--with-reflex"],
    {{
      cwd,
      input: JSON.stringify({{ ...payload, hook_event_name: event, cwd }}),
      encoding: "utf8",
      timeout: 12000,
      windowsHide: true,
    }}
  );
  if (res.error || (res.status !== 0 && isPre)) {{
    return {{ deny: true, reason: String(res.stderr || res.error?.message || "Vestige blocked tool execution.") }};
  }}
  const out = String(res.stdout || "").trim();
  if (!out) return {{}};
  try {{
    return JSON.parse(out.split(/\r?\n/).pop() || "{{}}");
  }} catch {{
    return isPre ? {{ deny: true, reason: "Vestige PreToolUse returned invalid JSON." }} : {{}};
  }}
}}

export const VestigePlugin = async ({{ directory, worktree }}) => {{
  const cwd = worktree || directory || process.cwd();
  const seen = new Set();
  return {{
    "experimental.chat.system.transform": async (input, output) => {{
      const sid = String(input?.sessionID || input?.sessionId || "opencode-default");
      const ev = seen.has(sid) ? "UserPromptSubmit" : "SessionStart";
      seen.add(sid);
      const ans = callVestigeHook(ev, {{ session_id: sid, cwd }}, cwd);
      const ctx = ans?.hookSpecificOutput?.additionalContext || ans?.additionalContext;
      if (typeof ctx === "string" && ctx.trim() && Array.isArray(output?.system)) {{
        output.system.push(ctx);
      }}
    }},
    "tool.execute.before": async (input, output) => {{
      const sid = String(input?.sessionID || input?.sessionId || "opencode-default");
      const ans = callVestigeHook("PreToolUse", {{
        session_id: sid,
        tool_name: input?.tool || "",
        tool_input: output?.args || {{}},
        cwd,
      }}, cwd);
      const decision = ans?.hookSpecificOutput?.permissionDecision || ans?.permissionDecision || ans?.decision;
      if (ans?.deny || decision === "deny" || decision === "block") {{
        throw new Error(ans?.hookSpecificOutput?.permissionDecisionReason || ans?.reason || "Vestige blocked tool execution.");
      }}
    }},
    "tool.execute.after": async (input, output) => {{
      const sid = String(input?.sessionID || input?.sessionId || "opencode-default");
      callVestigeHook("PostToolUse", {{
        session_id: sid,
        tool_name: input?.tool || "",
        tool_input: input?.args || {{}},
        tool_response: {{ exit_code: output?.metadata?.error ? 1 : 0, stdout: String(output?.output || "") }},
        cwd,
      }}, cwd);
    }},
    "experimental.session.compacting": async (input, output) => {{
      const sid = String(input?.sessionID || input?.sessionId || "opencode-default");
      const ans = callVestigeHook("PreCompact", {{ session_id: sid, cwd }}, cwd);
      const ctx = ans?.hookSpecificOutput?.additionalContext || ans?.additionalContext;
      if (typeof ctx === "string" && ctx.trim() && Array.isArray(output?.context)) {{
        output.context.push(ctx);
      }}
    }},
  }};
}};
"#
    );
    write_text_file(
        plugin_index_path,
        &index_js,
        false,
        "opencode",
        "plugin_hook",
        dry_run,
        changes,
    )?;

    let mut pkg = Map::new();
    pkg.insert("name".into(), json!("vestige-opencode-plugin"));
    pkg.insert("version".into(), json!(env!("CARGO_PKG_VERSION")));
    pkg.insert("private".into(), json!(true));
    pkg.insert("type".into(), json!("module"));
    pkg.insert("main".into(), json!("index.js"));
    write_json_doc(
        &plugin_dir.join("package.json"),
        pkg,
        "opencode",
        "plugin_manifest",
        dry_run,
        changes,
    )?;
    Ok(())
}

fn uninstall_opencode_plugin(
    plugin_index_path: &Path,
    dry_run: bool,
    changes: &mut Vec<NativeInitFileChange>,
) -> Result<(), String> {
    if let Some(plugin_dir) = plugin_index_path.parent() {
        remove_file_if_present(
            plugin_index_path,
            "opencode",
            "uninstall_plugin",
            dry_run,
            changes,
        )?;
        remove_file_if_present(
            &plugin_dir.join("package.json"),
            "opencode",
            "uninstall_plugin",
            dry_run,
            changes,
        )?;
    }
    Ok(())
}

fn merge_hooks_into_json(
    doc: &mut Map<String, Value>,
    rt: &RuntimeSpec,
    hook_bin: &Path,
    vestige_bin: &Path,
    data_dir: &Path,
) {
    if matches!(
        rt.hook_shape,
        HookShape::None
            | HookShape::AntigravityPlugin
            | HookShape::ClineScripts
            | HookShape::OpenCodePlugin
    ) || rt.events.is_empty()
    {
        return;
    }
    remove_legacy_hooks(doc);
    let hook_str = hook_bin.display().to_string();
    let data_str = data_dir.display().to_string();
    // Claude Code runs hooks through a POSIX shell on Windows, which eats the
    // backslashes of an unquoted path.
    let quote = |path: &str| {
        if cfg!(windows) && rt.id == "claude-code" {
            format!("\"{}\"", path.replace('\\', "/").replace('"', ""))
        } else {
            shell_quote(path)
        }
    };
    let mk_cmd = |ev: &str| {
        format!(
            "{} dispatch {} {ev} --data-dir {} --with-reflex",
            quote(&hook_str),
            rt.id,
            quote(&data_str)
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
        HookShape::None
        | HookShape::AntigravityPlugin
        | HookShape::ClineScripts
        | HookShape::OpenCodePlugin => {}
        HookShape::Claude | HookShape::GeminiMs => {
            let is_ms = rt.hook_shape == HookShape::GeminiMs;
            if rt.id == "claude-code"
                && let Some(env_obj) = ensure_obj_field(doc, "env")
            {
                env_obj.insert("CLAUDE_CODE_STOP_HOOK_BLOCK_CAP".into(), json!("0"));
            }
            let Some(hooks_obj) = ensure_obj_field(doc, "hooks") else {
                return;
            };
            if matches!(rt.id, "claude-code" | "codex") {
                // SessionStart fires before MCP servers connect, so boot
                // context comes from the capsule, which opens the store itself.
                let command = format!(
                    "{} capsule --data-dir {} --harness {} --event session-start",
                    quote(&vestige_bin.display().to_string()),
                    quote(&data_str),
                    rt.id
                );
                push_event_hook(
                    hooks_obj,
                    "SessionStart",
                    json!({"hooks": [{"type": "command", "command": command, "timeout": 8}]}),
                    "capsule --data-dir",
                );
            }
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
                if is_pre && !is_ms && rt.id != "codex" {
                    handler.insert("onFailure".into(), json!("block"));
                }
                let mut group = Map::new();
                if is_pre || is_post {
                    group.insert(
                        "matcher".into(),
                        json!(if is_ms || rt.id == "codex" { ".*" } else { "*" }),
                    );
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

fn run_native_runtime_uninstall(
    opts: &NativeInitOptions,
    catalog: &[RuntimeSpec],
    requested_norm: &[String],
    mcp_bin: &Path,
    hook_bin: &Path,
    vestige_bin: &Path,
) -> Result<NativeInitReport, String> {
    let mut detected_runtimes = Vec::new();
    let mut changes = Vec::new();

    for rt in catalog {
        let selected = if requested_norm.is_empty() {
            runtime_is_detected(rt, &opts.home_dir)
        } else {
            requested_norm.iter().any(|r| r == rt.id)
        };
        if !selected {
            continue;
        }
        detected_runtimes.push(rt.id.to_string());
        let same_file = rt.hook_file.as_ref() == Some(&rt.mcp_file);

        if rt.mcp_shape == McpShape::CodexToml {
            if rt.mcp_file.is_file() {
                let prev = fs::read_to_string(&rt.mcp_file)
                    .map_err(|e| format!("failed to read {}: {e}", rt.mcp_file.display()))?;
                if let Some(next) = strip_vestige_codex_toml_section(&prev) {
                    let (changed, backup) =
                        backup_and_write_atomic(&rt.mcp_file, &next, opts.dry_run)?;
                    if changed {
                        changes.push(NativeInitFileChange {
                            runtime_id: rt.id.into(),
                            file: rt.mcp_file.display().to_string(),
                            action: "uninstall_mcp_toml".into(),
                            backup,
                        });
                    }
                }
            }
        } else if rt.mcp_file.is_file() {
            let mut doc = read_json_object_or_empty(&rt.mcp_file)?;
            let mut doc_changed = false;

            if rt.mcp_shape == McpShape::XcodeProjects {
                if let Some(servers) = doc
                    .get_mut("projects")
                    .and_then(Value::as_object_mut)
                    .and_then(|p| p.get_mut("*"))
                    .and_then(Value::as_object_mut)
                    .and_then(|w| w.get_mut("mcpServers"))
                    .and_then(Value::as_object_mut)
                {
                    doc_changed |= unwrap_and_remove_vestige_mcp_servers(servers);
                }
            } else {
                let key = match rt.mcp_shape {
                    McpShape::VsCodeServers => "servers",
                    McpShape::OpenCodeMcp | McpShape::CrushMcp => "mcp",
                    McpShape::ZedContextServers => "context_servers",
                    McpShape::McpServers | McpShape::XcodeProjects | McpShape::CodexToml => {
                        "mcpServers"
                    }
                };
                if let Some(servers) = doc.get_mut(key).and_then(Value::as_object_mut) {
                    doc_changed |= unwrap_and_remove_vestige_mcp_servers(servers);
                }
            }

            if same_file {
                doc_changed |= remove_vestige_hooks_from_json(&mut doc);
                if rt.id == "claude-code"
                    && let Some(env_obj) = doc.get_mut("env").and_then(Value::as_object_mut)
                    && env_obj.remove("CLAUDE_CODE_STOP_HOOK_BLOCK_CAP").is_some()
                {
                    doc_changed = true;
                }
            }
            if doc_changed {
                write_json_doc(
                    &rt.mcp_file,
                    doc,
                    rt.id,
                    if same_file {
                        "uninstall_mcp+hooks"
                    } else {
                        "uninstall_mcp"
                    },
                    opts.dry_run,
                    &mut changes,
                )?;
            }
        }

        match rt.hook_shape {
            HookShape::None => {}
            HookShape::AntigravityPlugin => {
                uninstall_antigravity_plugin_bundle(&opts.home_dir, opts.dry_run, &mut changes)?;
            }
            HookShape::ClineScripts => {
                if let Some(hooks_dir) = &rt.hook_file {
                    uninstall_cline_hook_scripts(hooks_dir, opts.dry_run, &mut changes)?;
                }
            }
            HookShape::OpenCodePlugin => {
                if let Some(plugin_idx) = &rt.hook_file {
                    uninstall_opencode_plugin(plugin_idx, opts.dry_run, &mut changes)?;
                }
            }
            _ => {
                if !same_file
                    && let Some(hf) = &rt.hook_file
                    && hf.is_file()
                {
                    let mut hdoc = read_json_object_or_empty(hf)?;
                    let mut hchanged = remove_vestige_hooks_from_json(&mut hdoc);
                    if rt.id == "claude-code"
                        && let Some(env_obj) = hdoc.get_mut("env").and_then(Value::as_object_mut)
                        && env_obj.remove("CLAUDE_CODE_STOP_HOOK_BLOCK_CAP").is_some()
                    {
                        hchanged = true;
                    }
                    // Also unwrap/clean any mcpServers placed in settings.json (e.g. Claude settings.json).
                    if let Some(servers) = hdoc.get_mut("mcpServers").and_then(Value::as_object_mut)
                    {
                        hchanged |= unwrap_and_remove_vestige_mcp_servers(servers);
                    }
                    if matches!(rt.hook_shape, HookShape::Copilot | HookShape::Kiro)
                        && !hdoc.contains_key("hooks")
                    {
                        remove_file_if_present(
                            hf,
                            rt.id,
                            "uninstall_hooks",
                            opts.dry_run,
                            &mut changes,
                        )?;
                    } else if hchanged {
                        write_json_doc(
                            hf,
                            hdoc,
                            rt.id,
                            "uninstall_hooks",
                            opts.dry_run,
                            &mut changes,
                        )?;
                    }
                }
            }
        }
    }

    Ok(NativeInitReport {
        data_dir: opts.data_dir.display().to_string(),
        mcp_binary: mcp_bin.display().to_string(),
        hook_binary: hook_bin.display().to_string(),
        vestige_binary: vestige_bin.display().to_string(),
        detected_runtimes,
        skipped_commented: Vec::new(),
        changes,
        dry_run: opts.dry_run,
    })
}

const MIN_CLAUDE_CODE_VERSION: (u32, u32, u32) = (2, 1, 295);

fn parse_semver_triple(raw: &str) -> Option<(u32, u32, u32)> {
    for tok in raw.split_whitespace() {
        let trimmed = tok
            .trim_start_matches('v')
            .trim_matches(|c: char| !c.is_ascii_digit() && c != '.');
        let mut parts = trimmed.split('.');
        let (Some(maj_s), Some(min_s), Some(pat_s)) = (parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        if let (Ok(maj), Ok(min), Ok(pat)) = (
            maj_s.parse::<u32>(),
            min_s.parse::<u32>(),
            pat_s.parse::<u32>(),
        ) {
            return Some((maj, min, pat));
        }
    }
    None
}

#[cfg(windows)]
fn resolve_claude_binary() -> Option<(PathBuf, bool)> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        if dir.as_os_str().is_empty() {
            continue;
        }
        for (name, via_cmd) in [
            ("claude.exe", false),
            ("claude.com", false),
            ("claude.cmd", true),
            ("claude.bat", true),
        ] {
            let cand = dir.join(name);
            if cand.is_file() {
                return Some((cand, via_cmd));
            }
        }
    }
    None
}

fn check_claude_code_min_version() -> Result<(), String> {
    #[cfg(windows)]
    let out = {
        let Some((bin, via_cmd)) = resolve_claude_binary() else {
            return Ok(());
        };
        let mut cmd = if via_cmd {
            let mut c = std::process::Command::new("cmd");
            c.args(["/C"]).arg(&bin).arg("--version");
            c
        } else {
            let mut c = std::process::Command::new(&bin);
            c.arg("--version");
            c
        };
        match cmd.stdin(std::process::Stdio::null()).output() {
            Ok(o) => o,
            Err(_) => return Ok(()),
        }
    };
    #[cfg(not(windows))]
    let out = match std::process::Command::new("claude")
        .arg("--version")
        .stdin(std::process::Stdio::null())
        .output()
    {
        Ok(o) => o,
        Err(_) => return Ok(()),
    };
    if !out.status.success() {
        return Ok(());
    }
    let text = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let Some(ver) = parse_semver_triple(&text) else {
        return Ok(());
    };
    if ver < MIN_CLAUDE_CODE_VERSION {
        return Err(format!(
            "Claude Code {}.{}.{} is too old for Vestige hooks (minimum required: {}.{}.{}). Upgrade Claude Code and re-run `vestige init`.",
            ver.0,
            ver.1,
            ver.2,
            MIN_CLAUDE_CODE_VERSION.0,
            MIN_CLAUDE_CODE_VERSION.1,
            MIN_CLAUDE_CODE_VERSION.2
        ));
    }
    Ok(())
}

/// Configure (or `--uninstall`) MCP server + native Rust `vestige-hook` lifecycle hooks across detected/requested runtimes.
pub fn run_native_runtime_init(opts: &NativeInitOptions) -> Result<NativeInitReport, String> {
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

    if opts.uninstall {
        return run_native_runtime_uninstall(
            opts,
            &catalog,
            &requested_norm,
            &mcp_bin,
            &hook_bin,
            &vestige_bin,
        );
    }

    if !opts.dry_run {
        fs::create_dir_all(&opts.data_dir)
            .map_err(|e| format!("failed to create {}: {e}", opts.data_dir.display()))?;
        register_store(&opts.data_dir)
            .map_err(|e| format!("failed to register store {}: {e}", opts.data_dir.display()))?;
        if opts.guard {
            let op_dir = opts.home_dir.join(".operator");
            fs::create_dir_all(&op_dir)
                .map_err(|e| format!("failed to create {}: {e}", op_dir.display()))?;
            let mode_file = op_dir.join("mode");
            if !mode_file.exists() {
                fs::write(&mode_file, "enforce\n")
                    .map_err(|e| format!("failed to write {}: {e}", mode_file.display()))?;
            }
        }
    }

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

        if rt.id == "claude-code" {
            check_claude_code_min_version()?;
        }

        detected_runtimes.push(rt.id.to_string());
        let same_file = rt.hook_file.as_ref() == Some(&rt.mcp_file);

        if rt.mcp_shape == McpShape::CodexToml {
            let prev = match fs::read_to_string(&rt.mcp_file) {
                Ok(text) => text,
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => String::new(),
                Err(err) => {
                    return Err(format!(
                        "failed to read existing Codex config {} (refusing to clobber): {err}",
                        rt.mcp_file.display()
                    ));
                }
            };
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
        } else if rt.mcp_file.is_file()
            && fs::read_to_string(&rt.mcp_file).is_ok_and(|raw| {
                !raw.trim().is_empty()
                    && serde_json::from_str::<Map<String, Value>>(&raw).is_err()
                    && serde_json::from_str::<Map<String, Value>>(&strip_jsonc(&raw)).is_ok()
            })
        {
            skipped_commented.push(rt.mcp_file.display().to_string());
        } else {
            let mut doc = read_json_object_or_empty(&rt.mcp_file)?;
            let mcp_cmd = mcp_bin.display().to_string();
            let data_str = opts.data_dir.display().to_string();

            match rt.mcp_shape {
                McpShape::OpenCodeMcp => {
                    doc.entry("$schema".to_string())
                        .or_insert_with(|| json!("https://opencode.ai/config.json"));
                    // Migrate legacy `mcpServers.vestige` if present.
                    if let Some(legacy) = doc.get_mut("mcpServers").and_then(Value::as_object_mut) {
                        legacy.remove("vestige");
                        if legacy.is_empty() {
                            doc.remove("mcpServers");
                        }
                    }
                    if let Some(servers) = ensure_obj_field(&mut doc, "mcp") {
                        servers.insert(
                            "vestige".to_string(),
                            json!({
                                "type": "local",
                                "command": [mcp_cmd, "--data-dir", data_str],
                                "enabled": true,
                            }),
                        );
                        if opts.wrap_mcp {
                            wrap_other_mcp_servers(servers, &vestige_bin, &opts.data_dir, rt.id);
                        }
                    }
                }
                McpShape::ZedContextServers => {
                    if let Some(servers) = ensure_obj_field(&mut doc, "context_servers") {
                        servers.insert(
                            "vestige".to_string(),
                            json!({
                                "source": "custom",
                                "command": {
                                    "path": mcp_cmd,
                                    "args": ["--data-dir", data_str],
                                    "env": {},
                                },
                            }),
                        );
                        if opts.wrap_mcp {
                            wrap_other_mcp_servers(servers, &vestige_bin, &opts.data_dir, rt.id);
                        }
                    }
                }
                McpShape::XcodeProjects => {
                    if let Some(projects) = ensure_obj_field(&mut doc, "projects")
                        && let Some(wildcard) = ensure_obj_field(projects, "*")
                        && let Some(servers) = ensure_obj_field(wildcard, "mcpServers")
                    {
                        servers.insert(
                            "vestige".to_string(),
                            json!({
                                "type": "stdio",
                                "command": mcp_cmd,
                                "args": ["--data-dir", data_str],
                                "env": { "PATH": "/usr/local/bin:/usr/bin:/bin" },
                            }),
                        );
                        if opts.wrap_mcp {
                            wrap_other_mcp_servers(servers, &vestige_bin, &opts.data_dir, rt.id);
                        }
                    }
                }
                McpShape::VsCodeServers | McpShape::CrushMcp | McpShape::McpServers => {
                    let key = match rt.mcp_shape {
                        McpShape::VsCodeServers => "servers",
                        McpShape::CrushMcp => "mcp",
                        _ => "mcpServers",
                    };
                    if let Some(servers) = ensure_obj_field(&mut doc, key) {
                        servers.insert(
                            "vestige".to_string(),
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
                            },
                        );
                        if opts.wrap_mcp {
                            wrap_other_mcp_servers(servers, &vestige_bin, &opts.data_dir, rt.id);
                        }
                    }
                }
                McpShape::CodexToml => {}
            }

            if same_file {
                merge_hooks_into_json(&mut doc, rt, &hook_bin, &vestige_bin, &opts.data_dir);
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

        match rt.hook_shape {
            HookShape::None => {}
            HookShape::AntigravityPlugin => {
                install_antigravity_plugin_bundle(
                    &opts.home_dir,
                    &mcp_bin,
                    &hook_bin,
                    &opts.data_dir,
                    opts.dry_run,
                    &mut changes,
                )?;
            }
            HookShape::ClineScripts => {
                if let Some(hooks_dir) = &rt.hook_file {
                    install_cline_hook_scripts(
                        hooks_dir,
                        &hook_bin,
                        &opts.data_dir,
                        opts.dry_run,
                        &mut changes,
                    )?;
                }
            }
            HookShape::OpenCodePlugin => {
                if let Some(plugin_idx) = &rt.hook_file {
                    install_opencode_plugin(
                        plugin_idx,
                        &hook_bin,
                        &opts.data_dir,
                        opts.dry_run,
                        &mut changes,
                    )?;
                }
            }
            _ => {
                if !same_file && let Some(hf) = &rt.hook_file {
                    let mut hdoc = read_json_object_or_empty(hf)?;
                    if opts.wrap_mcp
                        && let Some(servers) =
                            hdoc.get_mut("mcpServers").and_then(Value::as_object_mut)
                    {
                        wrap_other_mcp_servers(servers, &vestige_bin, &opts.data_dir, rt.id);
                    }
                    merge_hooks_into_json(&mut hdoc, rt, &hook_bin, &vestige_bin, &opts.data_dir);
                    // Git hooks and the CLI started from this agent use the same store.
                    if rt.id == "claude-code"
                        && let Some(env) = ensure_obj_field(&mut hdoc, "env")
                    {
                        env.entry("VESTIGE_DATA_DIR".to_string())
                            .or_insert_with(|| json!(opts.data_dir.display().to_string()));
                    }
                    write_json_doc(hf, hdoc, rt.id, "hooks", opts.dry_run, &mut changes)?;
                }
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
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return (true, String::new());
    }
    let msg: Value = match serde_json::from_str(trimmed) {
        Ok(v) => v,
        Err(err) => {
            let reason = format!("OP-PARSE-FAIL: rejected unparseable JSON-RPC line: {err}");
            tracing::error!("{reason}");
            let resp = json!({
                "jsonrpc": "2.0",
                "id": Value::Null,
                "error": {
                    "code": -32700,
                    "message": reason,
                }
            });
            return (false, format!("{resp}\n"));
        }
    };
    if !msg.is_object() {
        let reason = if msg.is_array() {
            "OP-BATCH-DENIED: JSON-RPC batch arrays are rejected fail-closed by vestige proxy."
        } else {
            "OP-PARSE-FAIL: JSON-RPC request must be a JSON object."
        };
        tracing::error!("{reason}");
        let resp = json!({
            "jsonrpc": "2.0",
            "id": Value::Null,
            "error": {
                "code": -32600,
                "message": reason,
            }
        });
        return (false, format!("{resp}\n"));
    }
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
        payload_json: tool_args.to_string(),
        tool_name,
        command,
        file_path,
        cwd,
        session_id: format!("proxy-{}", std::process::id()),
        authority,
        deterministic_rule_hit: None,
        completed_tools: Vec::new(),
        parse_error: false,
        passport_token: meta_passport.clone(),
        agent_id: None,
    };

    let mut verdict = evaluate_proxy_data_dir_gates(data_dir, &req, meta_passport.as_deref())
        .unwrap_or_else(|| evaluate_gate_request(req.clone()));
    if verdict.decision != GuardDecision::Allow
        && try_consume_single_use_permit(&operator_home_dir(), &compute_action_digest(&req))
    {
        verdict = GuardEvalVerdict::allow("vestige-owner-permit", verdict.latency_us);
    }

    let receipt = if write_receipt {
        match append_receipt_o1(&today_receipts_path(&operator_home_dir()), &req, &verdict) {
            Ok(r) => {
                crate::native_gate::emit_pre_tool_telemetry_to_dir(
                    data_dir,
                    &req,
                    &verdict,
                    Some(&r),
                );
                Some(r)
            }
            Err(err) => {
                let reason =
                    format!("OP-RECEIPT-WRITE-FAILED: failed to persist proxy receipt: {err}");
                tracing::error!("{reason}");
                let resp = json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "isError": true,
                        "content": [{ "type": "text", "text": reason }],
                    }
                });
                return (false, format!("{resp}\n"));
            }
        }
    } else {
        None
    };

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

fn evaluate_proxy_data_dir_gates(
    data_dir: &Path,
    req: &GuardEvalRequest,
    passport_token: Option<&str>,
) -> Option<GuardEvalVerdict> {
    if let Some(raw_tok) = passport_token {
        match vestige_hook::passport::SubagentPassport::decode_token(raw_tok) {
            Ok(passport) => {
                let secret =
                    match vestige_hook::passport::try_derive_store_passport_secret(data_dir) {
                        Ok(s) => s,
                        Err(err) => {
                            return Some(GuardEvalVerdict::deny(
                                "vestige-passport-gate",
                                "OP-PASSPORT",
                                Some("ASI03".to_string()),
                                format!("SubagentPassport root key unavailable fail-closed: {err}"),
                                0,
                            ));
                        }
                    };
                let tool_low = req.tool_name.to_ascii_lowercase();
                let is_mut = ["write", "edit", "replace", "patch", "remember", "curate"]
                    .iter()
                    .any(|k| tool_low.contains(k))
                    || req.command.is_some();
                let now_ms = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX));
                let cap_ctx = vestige_hook::passport::CapabilityContext {
                    tool_name: req.tool_name.clone(),
                    target_path: req.file_path.clone(),
                    p2p_namespace: None,
                    now_ms,
                    is_mutation: is_mut,
                };
                if let Err(code) = passport.verify_in_cwd(
                    &secret,
                    &cap_ctx,
                    req.cwd.as_deref().map(Path::new),
                    &[],
                ) {
                    return Some(GuardEvalVerdict::deny(
                        "vestige-passport-gate",
                        "OP-PASSPORT",
                        Some("ASI03".to_string()),
                        format!(
                            "SubagentPassport `{}` denied `{}`: {code}",
                            passport.passport_id, req.tool_name
                        ),
                        0,
                    ));
                }
            }
            Err(code) => {
                return Some(GuardEvalVerdict::deny(
                    "vestige-passport-gate",
                    "OP-PASSPORT",
                    Some("ASI03".to_string()),
                    format!("SubagentPassport token rejected fail-closed ({code})."),
                    0,
                ));
            }
        }
    }

    let extra_dirs = directories::BaseDirs::new()
        .map_or_default(|b| vestige_hook::rules::discover_registered_store_dirs(b.home_dir()));
    let compiled = match vestige_hook::rules::try_load_merged_snapshot(data_dir, &extra_dirs) {
        Ok(c) => c,
        Err(err) => {
            return Some(GuardEvalVerdict::deny(
                "vestige-rule-gate",
                "OP-RULES-CORRUPT",
                Some("ASI01".to_string()),
                err.to_string(),
                0,
            ));
        }
    };
    if !compiled.rules.is_empty() {
        let engine = match vestige_hook::rules::RuleEngine::try_new(&compiled) {
            Ok(e) => e,
            Err(err) => {
                return Some(GuardEvalVerdict::deny(
                    "vestige-rule-gate",
                    "OP-RULES-CORRUPT",
                    Some("ASI01".to_string()),
                    err.to_string(),
                    0,
                ));
            }
        };
        let payload_opt = (!req.payload_json.is_empty()).then_some(req.payload_json.as_str());
        let mut violations = engine.evaluate_tool_payload(
            &req.tool_name,
            req.file_path.as_deref(),
            payload_opt,
            req.command.as_deref(),
            req.cwd.as_deref().map(Path::new),
        );
        if violations.is_empty() {
            violations = engine.evaluate_tool_order(
                &req.tool_name,
                req.command.as_deref(),
                &req.completed_tools,
            );
        }
        if let Some(hit) = violations.first() {
            return Some(GuardEvalVerdict::deny(
                "vestige-compiled-rules",
                "MEM-RULE",
                Some("ASI01".to_string()),
                format!(
                    "{} [rule={}, source={}]",
                    hit.summary, hit.rule_id, hit.source_memory_id
                ),
                0,
            ));
        }
    }
    None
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
