use super::{
    CLINE_EVENTS, HOOK_HOST_TIMEOUT_MS, Map, NativeInitFileChange, Path,
    build_antigravity_hooks_doc, ensure_obj_field, fs, json, read_json_object_or_empty,
    remove_file_if_present, shell_quote, write_json_doc, write_text_file,
};

pub(super) fn install_antigravity_plugin_bundle(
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
        "---\nname: vestige-protocol\ndescription: Deterministic Strata memory, causal proof, and active rule verification.\n---\n# Vestige Protocol\n\nUse `exhume`, `fossilize`, and `retrotrace` to ground edits in verified causal history.\n",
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

pub(super) fn uninstall_antigravity_plugin_bundle(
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

pub(super) fn install_cline_hook_scripts(
    hooks_dir: &Path,
    hook_bin: &Path,
    data_dir: &Path,
    dry_run: bool,
    changes: &mut Vec<NativeInitFileChange>,
) -> Result<(), String> {
    let hook_q = shell_quote(&hook_bin.display().to_string().replace('\\', "/"));
    let data_q = shell_quote(&data_dir.display().to_string().replace('\\', "/"));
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
        if cfg!(windows) {
            let ps_path = hooks_dir.join(format!("{ev}.ps1"));
            let hook_ps = hook_bin
                .display()
                .to_string()
                .replace('\\', "/")
                .replace('\'', "''");
            let data_ps = data_dir
                .display()
                .to_string()
                .replace('\\', "/")
                .replace('\'', "''");
            let (ps_fallback, ps_fail_code) = if ev == "PreToolUse" {
                (
                    r#"Write-Output '{"cancel":true,"errorMessage":"Vestige PreToolUse hook failed (fail-closed)."}'"#,
                    2,
                )
            } else {
                ("Write-Output '{}'", 0)
            };
            let ps_script = format!(
                r#"# vestige-managed-cline-hook
[Console]::InputEncoding = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$hookBin = '{hook_ps}'
if (-not (Test-Path -LiteralPath $hookBin -PathType Leaf)) {{ {ps_fallback}; exit {ps_fail_code} }}
$inputText = [Console]::In.ReadToEnd()
$out = $inputText | & $hookBin dispatch cline {ev} --data-dir '{data_ps}' --with-reflex
$code = $LASTEXITCODE
if ($null -ne $out -and ($out -join "`n").Trim().Length -gt 0) {{
  $out -join "`n"
  exit $code
}}
if ($code -ne 0) {{ {ps_fallback}; exit {ps_fail_code} }}
exit 0
"#
            );
            write_text_file(
                &ps_path,
                &ps_script,
                false,
                "cline",
                "hook_script_ps1",
                dry_run,
                changes,
            )?;
        }
    }
    Ok(())
}

pub(super) fn uninstall_cline_hook_scripts(
    hooks_dir: &Path,
    dry_run: bool,
    changes: &mut Vec<NativeInitFileChange>,
) -> Result<(), String> {
    for &ev in CLINE_EVENTS {
        for candidate in [hooks_dir.join(ev), hooks_dir.join(format!("{ev}.ps1"))] {
            if candidate.is_file()
                && let Ok(raw) = fs::read_to_string(&candidate)
                && (raw.contains("vestige-managed-cline-hook")
                    || raw.contains("vestige-hook")
                    || raw.contains("vestige-bridge"))
            {
                remove_file_if_present(&candidate, "cline", "uninstall_hook", dry_run, changes)?;
            }
        }
    }
    Ok(())
}

pub(super) fn install_opencode_plugin(
    plugin_index_path: &Path,
    hook_bin: &Path,
    data_dir: &Path,
    dry_run: bool,
    changes: &mut Vec<NativeInitFileChange>,
) -> Result<(), String> {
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
      timeout: {HOOK_HOST_TIMEOUT_MS},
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
  const lastPrompt = new Map();
  const pendingCtx = new Map();
  const pushPending = (sid, text) => {{
    if (typeof text === "string" && text.trim()) {{
      const prev = pendingCtx.get(sid) || [];
      prev.push(text.trim());
      pendingCtx.set(sid, prev);
    }}
  }};
  return {{
    "chat.message": async (input) => {{
      const sid = String(input?.sessionID || input?.sessionId || "opencode-default");
      const text = String(input?.message?.text || input?.text || input?.prompt || "").trim();
      if (text) lastPrompt.set(sid, text);
    }},
    "experimental.chat.system.transform": async (input, output) => {{
      const sid = String(input?.sessionID || input?.sessionId || "opencode-default");
      const ev = seen.has(sid) ? "UserPromptSubmit" : "SessionStart";
      seen.add(sid);
      const ans = callVestigeHook(ev, {{ session_id: sid, prompt: lastPrompt.get(sid) || "", cwd }}, cwd);
      const ctx = ans?.hookSpecificOutput?.additionalContext || ans?.additionalContext;
      const queued = pendingCtx.get(sid) || [];
      pendingCtx.delete(sid);
      if (Array.isArray(output?.system)) {{
        for (const q of queued) output.system.push(q);
        if (typeof ctx === "string" && ctx.trim()) output.system.push(ctx);
      }}
    }},
    "tool.execute.before": async (input, output) => {{
      const sid = String(input?.sessionID || input?.sessionId || "opencode-default");
      const ans = callVestigeHook("PreToolUse", {{
        session_id: sid,
        tool_use_id: input?.callID,
        tool_name: input?.tool || "",
        tool_input: output?.args || {{}},
        cwd,
      }}, cwd);
      const decision = ans?.hookSpecificOutput?.permissionDecision || ans?.permissionDecision || ans?.decision;
      if (ans?.deny || decision === "deny" || decision === "block") {{
        throw new Error(ans?.hookSpecificOutput?.permissionDecisionReason || ans?.reason || "Vestige blocked tool execution.");
      }}
      const preCtx = ans?.hookSpecificOutput?.additionalContext || ans?.additionalContext;
      pushPending(sid, preCtx);
    }},
    "tool.execute.after": async (input, output) => {{
      const sid = String(input?.sessionID || input?.sessionId || "opencode-default");
      const exitCode = output?.metadata?.exit ?? (output?.metadata?.error ? 1 : 0);
      const isErr = Boolean(output?.metadata?.error) || exitCode !== 0;
      callVestigeHook(isErr ? "PostToolUseFailure" : "PostToolUse", {{
        session_id: sid,
        tool_use_id: input?.callID,
        tool_name: input?.tool || "",
        tool_input: input?.args || {{}},
        error: isErr ? String(output?.metadata?.error || output?.output || "tool failed") : undefined,
        tool_response: {{ exit_code: exitCode, stdout: String(output?.output || "") }},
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

export default {{
  id: "vestige",
  async setup(ctx) {{
    const cwd = ctx?.location?.directory || process.cwd();
    const seen = new Set();
    const lastPrompt = new Map();
    const pendingCtx = new Map();
    const pushPending = (sid, text) => {{
      if (typeof text === "string" && text.trim()) {{
        const prev = pendingCtx.get(sid) || [];
        prev.push(text.trim());
        pendingCtx.set(sid, prev);
      }}
    }};
    if (typeof ctx?.session?.hook === "function") {{
      await ctx.session.hook("prompt", async (event) => {{
        const sid = String(event?.sessionID || event?.sessionId || "opencode-default");
        const text = String(event?.prompt?.text || "").trim();
        if (text) lastPrompt.set(sid, text);
      }});
      await ctx.session.hook("context", async (event) => {{
        const sid = String(event?.sessionID || event?.sessionId || "opencode-default");
        const ev = seen.has(sid) ? "UserPromptSubmit" : "SessionStart";
        seen.add(sid);
        const ans = callVestigeHook(ev, {{ session_id: sid, prompt: lastPrompt.get(sid) || "", cwd }}, cwd);
        const text = ans?.hookSpecificOutput?.additionalContext || ans?.additionalContext;
        const queued = pendingCtx.get(sid) || [];
        pendingCtx.delete(sid);
        if (Array.isArray(event?.system)) {{
          for (const q of queued) event.system.push({{ type: "text", text: q }});
          if (typeof text === "string" && text.trim()) {{
            event.system.push({{ type: "text", text }});
          }}
        }}
      }});
      await ctx.session.hook("compaction", async (event) => {{
        const sid = String(event?.sessionID || event?.sessionId || "opencode-default");
        const ans = callVestigeHook("PreCompact", {{ session_id: sid, cwd }}, cwd);
        const text = ans?.hookSpecificOutput?.additionalContext || ans?.additionalContext;
        if (typeof text === "string" && text.trim() && Array.isArray(event?.system)) {{
          event.system.push({{ type: "text", text }});
        }}
      }});
    }}
    if (typeof ctx?.tool?.hook === "function") {{
      await ctx.tool.hook("execute.before", async (event) => {{
        const sid = String(event?.sessionID || event?.sessionId || "opencode-default");
        const ans = callVestigeHook("PreToolUse", {{
          session_id: sid,
          tool_use_id: event?.id || event?.callID,
          tool_name: event?.tool || "",
          tool_input: event?.input || event?.args || {{}},
          cwd,
        }}, cwd);
        const decision = ans?.hookSpecificOutput?.permissionDecision || ans?.permissionDecision || ans?.decision;
        if (ans?.deny || decision === "deny" || decision === "block") {{
          throw new Error(ans?.hookSpecificOutput?.permissionDecisionReason || ans?.reason || "Vestige blocked tool execution.");
        }}
        const preCtx = ans?.hookSpecificOutput?.additionalContext || ans?.additionalContext;
        if (typeof preCtx === "string" && preCtx.trim()) {{
          if (typeof ctx?.session?.instructions?.entry?.put === "function") {{
            await ctx.session.instructions.entry.put({{ sessionID: sid, key: "vestige-reflex-pretool", value: preCtx }});
          }} else {{
            pushPending(sid, preCtx);
          }}
        }}
      }});
      await ctx.tool.hook("execute.after", async (event) => {{
        const sid = String(event?.sessionID || event?.sessionId || "opencode-default");
        const isErr = event?.status === "error" || Boolean(event?.error) || Boolean(event?.metadata?.error);
        const exitCode = isErr ? 1 : (event?.metadata?.exit ?? 0);
        callVestigeHook(isErr ? "PostToolUseFailure" : "PostToolUse", {{
          session_id: sid,
          tool_use_id: event?.id || event?.callID,
          tool_name: event?.tool || "",
          tool_input: event?.input || event?.args || {{}},
          error: isErr ? String(event?.error || event?.metadata?.error || "tool failed") : undefined,
          tool_response: {{ exit_code: exitCode, stdout: String(event?.result?.output || (Array.isArray(event?.result?.content) ? event.result.content.map((c) => (typeof c === "string" ? c : (c?.text ?? JSON.stringify(c)))).join("\n") : (event?.result?.content || event?.output || ""))) }},
          cwd,
        }}, cwd);
      }});
    }}
  }},
  server: VestigePlugin,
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
    Ok(())
}

pub(super) fn uninstall_opencode_plugin(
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
            &plugin_dir.join("vestige/index.js"),
            "opencode",
            "uninstall_plugin",
            dry_run,
            changes,
        )?;
        remove_file_if_present(
            &plugin_dir.join("vestige/package.json"),
            "opencode",
            "uninstall_plugin",
            dry_run,
            changes,
        )?;
    }
    Ok(())
}
