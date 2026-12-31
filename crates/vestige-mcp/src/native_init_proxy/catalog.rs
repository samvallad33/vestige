use super::{ANTIGRAVITY_EVENTS, CLINE_EVENTS, HookShape, McpShape, Path, PathBuf, RuntimeSpec};

pub(super) fn build_catalog(home: &Path, explicit_home: bool) -> Vec<RuntimeSpec> {
    const CLAUDE_FULL: &[&str] = &[
        "SessionStart",
        "UserPromptSubmit",
        "PreToolUse",
        "PostToolUse",
        "PostToolUseFailure",
        "SubagentStart",
        "SubagentStop",
        "PreCompact",
        "PostCompact",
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
        "PostCompact",
        "Stop",
        "SessionEnd",
    ];
    const CURSOR_FULL: &[&str] = &[
        "sessionStart",
        "beforeSubmitPrompt",
        "preToolUse",
        "postToolUse",
        "postToolUseFailure",
        "afterFileEdit",
        "afterShellExecution",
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
        "postToolUseFailure",
        "errorOccurred",
        "preCompact",
        "subagentStart",
        "subagentStop",
        "agentStop",
        "sessionEnd",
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
            xdg.join("devin/mcp_config.json"),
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
