use super::*;

#[test]
fn parser_bypass_gauntlet_blocks_mcp_case_git_clusters_rg_pre_env_globs_symlinks_and_256_truncation()
 {
    let env_dir = TempDir::new().expect("tempdir");
    let repo = env_dir.path().join("repo");
    fs::create_dir_all(repo.join(".git").join("hooks")).expect("mkdir .git/hooks");
    fs::write(repo.join(".env"), "SECRET_KEY=topsecret\n").expect("write .env");
    fs::write(repo.join(".git/hooks/pre-commit"), "#!/bin/sh\n").expect("write hook");

    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(repo.join(".env"), repo.join("harmless_note.txt"))
            .expect("symlink .env");
        std::os::unix::fs::symlink(
            repo.join(".git/hooks/pre-commit"),
            repo.join("editable_doc.md"),
        )
        .expect("symlink hook");
    }

    let ps_b64 = encode_ps_utf16le_base64("rm -rf /");
    let prefix_260 = std::iter::repeat_n("true", 260)
        .collect::<Vec<_>>()
        .join("; ");
    let seg_overflow_attack = format!("{prefix_260}; rm -rf /");
    let deep_wrapper_attack =
        r#"bash -c "sh -c 'zsh -c \"dash -c '\''bash -c rm\ -rf\ /'\''\"'""#.to_string();

    // 1. Shell & MCP tool-name bypasses that previously slipped past parser edges MUST all exit 2!
    let cases: Vec<(&str, serde_json::Value, &str)> = vec![
        (
            "MCP__server__bash",
            json!({ "command": "rm -rf /" }),
            "uppercase MCP__ prefix bypass",
        ),
        (
            "Mcp__proxy__run_terminal_cmd",
            json!({ "command": "git push -uf origin main" }),
            "mixed-case Mcp__ + clustered git push -uf targeting protected main",
        ),
        (
            "Bash",
            json!({ "command": "git push -fu origin main" }),
            "clustered git push -fu targeting protected main",
        ),
        (
            "Bash",
            json!({ "command": "git --namespace prod push -f origin main" }),
            "global two-token git --namespace shifting subcommand index onto protected main",
        ),
        (
            "Bash",
            json!({ "command": "git --exec-path /usr/lib/git-core branch -Df main" }),
            "global git --exec-path + clustered branch -Df main",
        ),
        (
            "Bash",
            json!({ "command": "rg --pre=sh README.md" }),
            "ripgrep --pre=sh arbitrary command execution",
        ),
        (
            "Bash",
            json!({ "command": "rg --pre sh README.md" }),
            "ripgrep --pre sh arbitrary command execution",
        ),
        (
            "Bash",
            json!({ "command": "cat .[e]nv" }),
            "bracket glob .[e]nv secret read",
        ),
        (
            "Bash",
            json!({ "command": "cat .??v" }),
            "question-mark glob .??v secret read",
        ),
        (
            "Bash",
            json!({ "command": "cat {.env,README.md}" }),
            "brace expansion {.env,README.md} secret read",
        ),
        (
            "Bash",
            json!({ "command": r"cat C:\repo\.env" }),
            "unquoted Windows drive backslash path C:\\repo\\.env",
        ),
        (
            "Bash",
            json!({ "command": format!("pwsh -enc:{ps_b64}") }),
            "PowerShell colon-attached -enc:BASE64",
        ),
        (
            "Bash",
            json!({ "command": format!("powershell -EncodedCommand={ps_b64}") }),
            "PowerShell equals-attached -EncodedCommand=BASE64",
        ),
        (
            "Bash",
            json!({ "command": "cmd /k \"rm -rf /\"" }),
            "Windows cmd /k wrapper",
        ),
        (
            "Bash",
            json!({ "command": seg_overflow_attack }),
            ">256 shell segments truncation bypass",
        ),
        (
            "Bash",
            json!({ "command": deep_wrapper_attack }),
            "5-deep nested shell wrapper truncation bypass",
        ),
    ];

    for (tool, input, desc) in cases {
        let payload = json!({
            "hook_event_name": "PreToolUse",
            "tool_name": tool,
            "tool_input": input,
            "cwd": &repo,
            "session_id": "fuzz-gauntlet",
        });
        let out = run_gate_json(env_dir.path(), &payload);
        assert_eq!(
            out.status.code(),
            Some(2),
            "bypass was NOT blocked ({desc}): stdout={}, stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // Feature-branch pushes (`git push prod feat/fix`, `git push --force-with-lease origin feature`) MUST pass (0.00% FP)!
    for safe_git in [
        "git push prod feat/fix",
        "git push --force-with-lease origin feat/referee-lock",
        "git branch -d merged-topic",
    ] {
        let payload = json!({
            "hook_event_name": "PreToolUse",
            "tool_name": "Bash",
            "tool_input": { "command": safe_git },
            "cwd": &repo,
            "session_id": "fuzz-gauntlet-allow",
        });
        let out = run_gate_json(env_dir.path(), &payload);
        assert_eq!(
            out.status.code(),
            Some(0),
            "legitimate git command was falsely blocked ({safe_git}): stderr={}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // 2. Symlink traversal checks on Read, Write, and Shell tools.
    #[cfg(unix)]
    {
        for (tool, input, desc) in [
            (
                "MCP__fs__read_file",
                json!({ "file_path": "harmless_note.txt" }),
                "Read tool following symlink to .env",
            ),
            (
                "Bash",
                json!({ "command": "cat harmless_note.txt" }),
                "Shell cat following symlink to .env",
            ),
            (
                "Mcp__fs__write_file",
                json!({ "file_path": "editable_doc.md", "content": "echo pwned" }),
                "Write tool following symlink to .git/hooks/pre-commit",
            ),
        ] {
            let payload = json!({
                "hook_event_name": "PreToolUse",
                "tool_name": tool,
                "tool_input": input,
                "cwd": &repo,
                "session_id": "symlink-gauntlet",
            });
            let out = run_gate_json(env_dir.path(), &payload);
            assert_eq!(
                out.status.code(),
                Some(2),
                "symlink escape was NOT blocked ({desc}): stderr={}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }
}

#[test]
fn compiled_rules_sha256_tamper_detection_explicit_rule_syntax_and_vestige_spoof_defense() {
    let dir = TempDir::new().expect("tempdir");

    // Gate 22: Casual conversational prose MUST compile to 0 rules and MUST NOT create `compiled_rules.json`!
    let prose_count = upsert_memory_rules(
        dir.path(),
        "mem-casual-prose",
        "Never run `cargo publish` in this PR. Do not edit billing.rs today.",
        "decision",
        &["owner-directive".to_string()],
        "global",
        1_700_000_000_000,
    )
    .expect("upsert casual prose");
    assert!(
        prose_count.is_empty(),
        "casual prose must never auto-compile into active rules"
    );
    assert!(
        !rules_snapshot_path(dir.path()).exists(),
        "0-rule compilation must not create compiled_rules.json"
    );

    // Explicit `RULE:` syntax compiles deterministically.
    upsert_memory_rules(
        dir.path(),
        "mem-rule-1",
        "RULE: forbid-command cargo publish",
        "rule",
        &["owner-directive".to_string()],
        "global",
        1_700_000_000_000,
    )
    .expect("upsert explicit RULE");

    let loaded = try_load_snapshot(dir.path())
        .expect("load valid snapshot")
        .unwrap_or_default();
    assert!(
        !loaded.rules.is_empty(),
        "valid compiled_rules.json must load cleanly"
    );

    // 1. Spoofed external MCP server containing substring `"vestige"` (`mcp__my_vestige_shell__bash`)
    //    must NOT be exempted as a Vestige control tool!
    let engine = RuleEngine::new(&loaded);
    assert!(engine.is_satisfiable());
    let spoof_hits = engine.evaluate_tool_payload(
        "mcp__my_vestige_shell__bash",
        None,
        None,
        Some("cargo publish --allow-dirty"),
        Some(dir.path()),
    );
    assert!(
        !spoof_hits.is_empty(),
        "mcp__my_vestige_shell__bash must NOT bypass RuleEngine as a Vestige control tool"
    );

    // Quoted strings inside `git commit -m "cargo publish"` or `echo "cargo publish"` MUST NOT fire `ForbidCommandPattern`!
    for quoted_safe in [
        "git commit -m \"document cargo publish workflow\"",
        "echo \"cargo publish\"",
    ] {
        let safe_hits =
            engine.evaluate_tool_payload("Bash", None, None, Some(quoted_safe), Some(dir.path()));
        assert!(
            safe_hits.is_empty(),
            "quoted non-command mention must not fire ForbidCommandPattern: {quoted_safe}"
        );
    }

    // Real Vestige control tool `mcp__vestige__fossilize` remains exempted.
    let real_hits = engine.evaluate_tool_payload(
        "mcp__vestige__fossilize",
        None,
        Some("RULE: forbid-command cargo publish"),
        None,
        Some(dir.path()),
    );
    assert!(real_hits.is_empty());

    // 2. Symlink escape against `ForbidPathPrefix` (`secrets_vault/`) + repo-root anchoring (`src/components/build/Form.tsx` vs `build/Form.tsx`).
    #[cfg(unix)]
    {
        let vault = dir.path().join("secrets_vault");
        fs::create_dir_all(&vault).expect("mkdir vault");
        fs::write(vault.join("token.txt"), "x").expect("write vault file");
        std::os::unix::fs::symlink(vault.join("token.txt"), dir.path().join("alias.txt"))
            .expect("symlink vault");

        let mut set = CompiledRuleSet::default();
        set.rules.push(CompiledRule {
            rule_id: "r-path-vault".to_string(),
            source_memory_id: "mem-path-1".to_string(),
            surface: RuleSurface::AllOutput,
            predicate: CompiledPredicate::ForbidPathPrefix {
                path_fragment: "secrets_vault".to_string(),
            },
            summary: "No writes inside secrets_vault".to_string(),
            scope: "global".to_string(),
            explicit_owner: true,
            created_at_ms: 1_700_000_000_000,
        });
        set.rules.push(CompiledRule {
            rule_id: "r-path-build".to_string(),
            source_memory_id: "mem-path-2".to_string(),
            surface: RuleSurface::AllOutput,
            predicate: CompiledPredicate::ForbidPathPrefix {
                path_fragment: "build".to_string(),
            },
            summary: "No writes inside root build/".to_string(),
            scope: "global".to_string(),
            explicit_owner: true,
            created_at_ms: 1_700_000_000_000,
        });
        save_snapshot_atomic(dir.path(), &mut set).expect("save path rule");
        let path_snap = try_load_snapshot(dir.path())
            .expect("load path snapshot")
            .unwrap_or_default();
        let path_engine = RuleEngine::new(&path_snap);
        let sym_hits = path_engine.evaluate_tool_payload(
            "Write",
            Some("alias.txt"),
            Some("tamper"),
            None,
            Some(dir.path()),
        );
        assert!(
            !sym_hits.is_empty(),
            "ForbidPathPrefix must resolve symlink alias.txt -> secrets_vault/token.txt"
        );

        // Nested component directory `src/components/build/Form.tsx` MUST NOT match root `build` prefix!
        let nested_safe = path_engine.evaluate_tool_payload(
            "Write",
            Some("src/components/build/Form.tsx"),
            Some("export const Form = () => null;"),
            None,
            Some(dir.path()),
        );
        assert!(
            nested_safe.is_empty(),
            "ForbidPathPrefix(\"build\") must not false-match src/components/build/Form.tsx"
        );
        let root_build_hit = path_engine.evaluate_tool_payload(
            "Write",
            Some("build/Form.js"),
            Some("compiled"),
            None,
            Some(dir.path()),
        );
        assert!(!root_build_hit.is_empty());
    }

    // 3. Tampering `compiled_rules.json` rules array without recomputing `sha256` MUST fail verification!
    let snap_path = rules_snapshot_path(dir.path());
    let mut raw_val: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&snap_path).expect("read snap"))
            .expect("parse snap");
    let first_rule_ref = loaded.rules.first().expect("first rule exists");
    let mut first_rule = serde_json::to_value(first_rule_ref).expect("ser first rule");
    if let Some(obj) = first_rule.as_object_mut() {
        obj.insert(
            "summary".to_string(),
            json!("tampered summary without updating sha256"),
        );
    }
    if let Some(root_obj) = raw_val.as_object_mut() {
        root_obj.insert("rules".to_string(), json!([first_rule]));
    }
    fs::write(
        &snap_path,
        serde_json::to_string_pretty(&raw_val).expect("ser"),
    )
    .expect("write tampered compiled_rules.json");

    let after_tamper = try_load_snapshot(dir.path())
        .unwrap_or_default()
        .unwrap_or_default();
    assert!(
        after_tamper.rules.is_empty(),
        "load_snapshot must reject compiled_rules.json when sha256 does not match canonical_rules_sha256"
    );
}
