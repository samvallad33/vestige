use super::*;
use std::error::Error;

/// How far a host timeout must sit above the hook's own watchdog.
const MARGIN_MS: u64 = 3_000;

/// Check every hook entry under `value`. A hook entry is an object that names a
/// command; `timeout_unit_ms` is the unit of its host's plain `timeout` key.
/// Returns how many entries were seen.
fn check_timeouts(value: &Value, timeout_unit_ms: u64, what: &str) -> usize {
    match value {
        Value::Array(items) => items
            .iter()
            .map(|item| check_timeouts(item, timeout_unit_ms, what))
            .sum(),
        Value::Object(obj) => {
            if obj.get("command").is_some_and(Value::is_string)
                || obj.get("bash").is_some_and(Value::is_string)
            {
                let ms = [
                    ("timeout", timeout_unit_ms),
                    ("timeoutSec", 1_000),
                    ("timeout_ms", 1),
                ]
                .into_iter()
                .find_map(|(key, unit)| obj.get(key).and_then(Value::as_u64).map(|t| t * unit));
                assert!(
                    ms.is_some_and(|ms| ms >= vestige_hook::HOOK_WATCHDOG_MS + MARGIN_MS),
                    "{what}: timeout {ms:?} ms does not clear the watchdog in {value}"
                );
                return 1;
            }
            obj.values()
                .map(|item| check_timeouts(item, timeout_unit_ms, what))
                .sum()
        }
        _ => 0,
    }
}

fn generated(rt: &RuntimeSpec) -> Value {
    let mut doc = Map::new();
    merge_hooks_into_json(
        &mut doc,
        rt,
        Path::new("vestige-hook"),
        Path::new("vestige"),
        Path::new("data"),
    );
    doc.remove("hooks").unwrap_or(Value::Null)
}

fn shipped_plugin_hooks() -> Result<Value, Box<dyn Error>> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../plugins/vestige/hooks/hooks.json");
    let mut doc: Value = serde_json::from_str(&fs::read_to_string(path)?)?;
    Ok(doc.get_mut("hooks").ok_or("no hooks key")?.take())
}

/// Events whose hook entry asks the host to block when the hook fails.
fn blocking_events(hooks: &Value) -> Vec<&str> {
    let mut events: Vec<&str> = hooks
        .as_object()
        .into_iter()
        .flatten()
        .filter(|(_, groups)| groups.to_string().contains(r#""onFailure":"block""#))
        .map(|(event, _)| event.as_str())
        .collect();
    events.sort_unstable();
    events
}

#[test]
fn every_hook_timeout_clears_the_watchdog() -> Result<(), Box<dyn Error>> {
    for rt in build_catalog(Path::new("home"), true) {
        let unit = match rt.hook_shape {
            // Windsurf and Kiro entries carry no timeout, so the host applies
            // its own. The rest have their own builders, checked below.
            HookShape::Windsurf
            | HookShape::Kiro
            | HookShape::None
            | HookShape::AntigravityPlugin
            | HookShape::ClineScripts
            | HookShape::OpenCodePlugin => continue,
            HookShape::GeminiMs => 1,
            HookShape::Claude
            | HookShape::Cursor
            | HookShape::Copilot
            | HookShape::Crush
            | HookShape::AmazonQ => 1_000,
        };
        assert!(
            check_timeouts(&generated(&rt), unit, rt.id) > 0,
            "{}",
            rt.id
        );
    }

    let antigravity = Value::Object(build_antigravity_hooks_doc(
        Path::new("vestige-hook"),
        Path::new("data"),
    ));
    assert!(check_timeouts(&antigravity, 1_000, "antigravity") > 0);
    assert!(check_timeouts(&shipped_plugin_hooks()?, 1_000, "plugin") > 0);

    let dir = tempfile::tempdir()?;
    let plugin = dir.path().join("vestige.js");
    install_opencode_plugin(
        &plugin,
        Path::new("vestige-hook"),
        Path::new("data"),
        false,
        &mut Vec::new(),
    )?;
    let script = fs::read_to_string(&plugin)?;
    let ms: u64 = script
        .split_once("timeout: ")
        .and_then(|(_, rest)| rest.split_once(','))
        .ok_or("no timeout in the OpenCode plugin")?
        .0
        .parse()?;
    assert!(ms >= vestige_hook::HOOK_WATCHDOG_MS + MARGIN_MS, "{ms}");
    Ok(())
}

#[test]
fn events_that_can_block_do_so_when_the_hook_fails() -> Result<(), Box<dyn Error>> {
    let expected = ["PreCompact", "PreToolUse", "UserPromptSubmit"];
    let catalog = build_catalog(Path::new("home"), true);
    let claude = catalog
        .iter()
        .find(|rt| rt.id == "claude-code")
        .ok_or("no claude-code runtime")?;
    assert_eq!(blocking_events(&generated(claude)), expected);
    assert_eq!(blocking_events(&shipped_plugin_hooks()?), expected);
    Ok(())
}

#[test]
fn claude_settings_hooks_include_required_lifecycle_events() -> Result<(), Box<dyn Error>> {
    let catalog = build_catalog(Path::new("home"), true);
    let claude = catalog
        .iter()
        .find(|rt| rt.id == "claude-code")
        .ok_or("no claude-code runtime")?;
    assert_eq!(
        claude.hook_file.as_deref(),
        Some(Path::new("home/.claude/settings.json"))
    );
    let hooks = generated(claude);
    for ev in [
        "PreToolUse",
        "PostToolUse",
        "UserPromptSubmit",
        "PreCompact",
        "PostCompact",
        "Stop",
    ] {
        assert!(
            hooks.get(ev).is_some(),
            "missing {ev} in settings.json hooks"
        );
    }
    Ok(())
}

#[test]
fn windows_hook_path_quoting_is_safe_for_core_runtimes() {
    let raw = r"C:\Users\dev name\.vestige\bin\vestige-hook.exe";
    let expected = "\"C:/Users/dev name/.vestige/bin/vestige-hook.exe\"";
    for rt_id in ["claude-code", "cursor", "codex", "gemini-cli"] {
        assert_eq!(quote_hook_path(raw, rt_id, true), expected, "{rt_id}");
    }
}

#[test]
fn all_eight_flagship_engines_wire_cleanly_with_no_stale_tool_names() -> Result<(), Box<dyn Error>> {
    let catalog = build_catalog(Path::new("home"), true);
    let flagship = [
        "claude-code",
        "codex",
        "cursor",
        "gemini-cli",
        "antigravity",
        "copilot",
        "opencode",
        "cline",
    ];
    let dir = tempfile::tempdir()?;
    let hook_bin = Path::new("vestige-hook");
    let data_dir = Path::new("data");

    for rt_id in flagship {
        let rt = catalog
            .iter()
            .find(|r| r.id == rt_id)
            .ok_or_else(|| format!("missing flagship runtime {rt_id}"))?;
        let rendered = match rt.hook_shape {
            HookShape::AntigravityPlugin => {
                Value::Object(build_antigravity_hooks_doc(hook_bin, data_dir)).to_string()
            }
            HookShape::OpenCodePlugin => {
                let plugin = dir.path().join("vestige-opencode.js");
                install_opencode_plugin(&plugin, hook_bin, data_dir, false, &mut Vec::new())?;
                fs::read_to_string(&plugin)?
            }
            HookShape::ClineScripts => {
                let hooks_dir = dir.path().join("cline-hooks");
                install_cline_hook_scripts(&hooks_dir, hook_bin, data_dir, false, &mut Vec::new())?;
                fs::read_to_string(hooks_dir.join("PreToolUse"))?
            }
            _ => generated(rt).to_string(),
        };
        assert!(
            rendered.contains("vestige-hook"),
            "{rt_id}: generated hooks missing vestige-hook command"
        );
        for stale in ["mcp__vestige__remember", "mcp__vestige__recall", "mcp__vestige__archaeology"] {
            assert!(
                !rendered.contains(stale),
                "{rt_id}: generated hooks still reference stale tool name {stale}"
            );
        }
    }

    let raw_win = r"C:\Users\dev name\.vestige\bin\vestige-hook.exe";
    for rt_id in ["claude-code", "codex", "cursor", "gemini-cli", "antigravity", "cline"] {
        assert_eq!(
            quote_hook_path(raw_win, rt_id, true),
            "\"C:/Users/dev name/.vestige/bin/vestige-hook.exe\"",
            "{rt_id}"
        );
    }
    for rt_id in ["copilot", "opencode"] {
        assert_eq!(
            quote_hook_path(raw_win, rt_id, true),
            "'C:/Users/dev name/.vestige/bin/vestige-hook.exe'",
            "{rt_id}"
        );
    }
    Ok(())
}
