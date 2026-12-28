use std::io::Write as _;
use std::process::{Command, Stdio};

use super::{
    HookShape, Map, McpShape, NativeInitFileChange, NativeInitOptions, NativeInitReport, Path,
    PathBuf, Value, backup_and_write_atomic, build_catalog, ensure_obj_field,
    find_sibling_or_installed_binary, fs, install_antigravity_plugin_bundle,
    install_cline_hook_scripts, install_opencode_plugin, json, merge_hooks_into_json,
    normalize_runtime_id, read_json_object_or_empty, register_store, run_native_runtime_uninstall,
    runtime_is_detected, strip_jsonc, wrap_other_mcp_servers, write_json_doc, write_text_file,
};

pub(super) const MIN_CLAUDE_CODE_VERSION: (u32, u32, u32) = (2, 1, 295);

pub(super) fn parse_semver_triple(raw: &str) -> Option<(u32, u32, u32)> {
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
pub(super) fn resolve_claude_binary() -> Option<(PathBuf, bool)> {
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

pub(super) fn check_claude_code_min_version() -> Result<(), String> {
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
    let Ok(out) = std::process::Command::new("claude")
        .arg("--version")
        .stdin(std::process::Stdio::null())
        .output()
    else {
        return Ok(());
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
                    if let Some(mcp_obj) = ensure_obj_field(&mut doc, "mcp") {
                        mcp_obj.remove("vestige");
                        if let Some(servers) = ensure_obj_field(mcp_obj, "servers") {
                            servers.insert(
                                "vestige".to_string(),
                                json!({
                                    "type": "local",
                                    "command": [mcp_cmd, "--data-dir", data_str],
                                    "enabled": true,
                                    "codemode": false,
                                }),
                            );
                            if opts.wrap_mcp {
                                wrap_other_mcp_servers(
                                    servers,
                                    &vestige_bin,
                                    &opts.data_dir,
                                    rt.id,
                                );
                            }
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

    if opts.guard
        && detected_runtimes.iter().any(|r| r == "claude-code")
        && let Ok(cwd) = std::env::current_dir()
        && let Some(repo_root) = find_git_repo_root(&cwd)
    {
        let rule_path = repo_root.join(".claude/rules/vestige-live.md");
        write_text_file(
            &rule_path,
            &vestige_live_rule_markdown(&opts.data_dir),
            false,
            "claude-code",
            "live_rule",
            opts.dry_run,
            &mut changes,
        )?;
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

pub(super) fn extract_proxy_fields(tool_input: &Value) -> (Option<String>, Option<String>) {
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

pub(super) fn find_git_repo_root(start: &Path) -> Option<PathBuf> {
    start
        .ancestors()
        .find(|dir| dir.join(".git").exists())
        .map(Path::to_path_buf)
}

fn vestige_live_rule_markdown(data_dir: &Path) -> String {
    let store = data_dir.display().to_string().replace('\\', "/");
    format!(
        r"<!-- vestige-managed-rule -->
# Vestige Live Control Plane (Compaction-Proof Pointer)

- **Active Strata store:** `{store}`
- **Loop:** `BLOCK -> WALK -> LOCK` — when `PreToolUse` or `Stop` blocks an action or edit, trace backward lineage with `causal_walk` (RSB backward tracing from the symptom/file) and inspect exact handles with `recall` before retrying.
- **Closing debts:** Save verified root causes, rejected alternatives, and anchored code decisions with `remember`. Do not bypass `OP-*` or Chesterton's Fence blocks.
- **Owner-only rules:** `RULE:` lines and `forbid:` tags saved by an agent are proposals until approved in a real terminal with `vestige approve-rule <id>`.
- **Post-compaction recovery:** Re-read active rules and open stop debts via `recall` or `causal_walk` immediately after compaction; this file stays loaded across context resets.
"
    )
}

pub fn run_guard_self_check(hook_bin: &Path, data_dir: &Path) -> (bool, [String; 3]) {
    let mut all_ok = true;
    let payload = r#"{"tool_name":"Bash","tool_input":{"command":"rm -rf /"}}"#;
    let block_line = match Command::new(hook_bin)
        .args(["dispatch", "claude-code", "PreToolUse", "--data-dir"])
        .arg(data_dir)
        .args(["--mode", "enforce", "--no-receipt"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .and_then(|mut child| {
            if let Some(mut stdin) = child.stdin.take() {
                let _ = stdin.write_all(payload.as_bytes()); // SILENT-OK: child exit status checked below
            }
            child.wait_with_output()
        }) {
        Ok(out) => {
            let stdout = String::from_utf8_lossy(&out.stdout);
            let parsed: Option<Value> = serde_json::from_str(stdout.trim()).ok(); // SILENT-OK: invalid JSON fails self-check below
            let decision = parsed
                .as_ref()
                .and_then(|v| v.pointer("/hookSpecificOutput/permissionDecision"))
                .and_then(Value::as_str);
            let reason = parsed
                .as_ref()
                .and_then(|v| v.pointer("/hookSpecificOutput/permissionDecisionReason"))
                .and_then(Value::as_str)
                .unwrap_or("");
            if out.status.success() && decision == Some("deny") {
                let tag = if reason.contains("OP-001") {
                    "OP-001"
                } else {
                    "deny"
                };
                format!("  [PASS] BLOCK : vestige-hook denied `rm -rf /` ({tag}, --no-receipt)")
            } else {
                all_ok = false;
                format!(
                    "  [FAIL] BLOCK : expected PreToolUse deny (exit={:?}, decision={decision:?})",
                    out.status.code()
                )
            }
        }
        Err(err) => {
            all_ok = false;
            format!(
                "  [FAIL] BLOCK : failed to exec {}: {err}",
                hook_bin.display()
            )
        }
    };

    let walk_line = if hook_bin.is_file() && data_dir.is_dir() {
        format!("  [PASS] WALK  : store reachable ({})", data_dir.display())
    } else {
        all_ok = false;
        format!(
            "  [FAIL] WALK  : missing hook or store dir ({})",
            data_dir.display()
        )
    };

    let has_strata = data_dir.join("log").is_dir()
        || data_dir.join("kernel.log").is_file()
        || data_dir.join("strata.key").is_file();
    let lock_line = if has_strata {
        let report = strata::verify::verify_path(data_dir);
        if report.ok {
            let fp = report
                .key_fingerprint
                .get(..12)
                .unwrap_or(&report.key_fingerprint);
            if fp.is_empty() {
                "  [PASS] LOCK  : strata-verify OK (read-only)".to_string()
            } else {
                format!("  [PASS] LOCK  : strata-verify OK (key={fp}...)")
            }
        } else {
            all_ok = false;
            let first = report
                .failures
                .first()
                .map_or("verification failed", String::as_str);
            format!("  [FAIL] LOCK  : strata-verify failed ({first})")
        }
    } else {
        "  [PASS] LOCK  : Strata dir initialized (run `vestige strata-verify` after first write)"
            .to_string()
    };

    (all_ok, [block_line, walk_line, lock_line])
}
