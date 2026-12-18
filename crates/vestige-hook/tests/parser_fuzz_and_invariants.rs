#![allow(
    clippy::expect_used,
    reason = "integration test harness setup assertions"
)]
//! Grammar-based shell AST wrapper fuzzing, differential `mcp__` & symlink escape
//! E2E tests, `compiled_rules.json` SHA-256 tamper verification, and `SubagentPassport`
//! 5-caveat attenuation + live revocation property tests for `vestige-hook`.

use std::collections::BTreeSet;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Output, Stdio};

use proptest::prelude::*;
use serde_json::json;
use tempfile::TempDir;
use vestige_hook::passport::{CapabilityContext, Caveat, SubagentPassport, revoke_passport};
use vestige_hook::rules::compiler::compile_memory_to_rules;
#[cfg(unix)]
use vestige_hook::rules::store::save_snapshot_atomic;
use vestige_hook::rules::store::{load_snapshot, rules_snapshot_path, upsert_memory_rules};
#[cfg(unix)]
use vestige_hook::rules::{CompiledPredicate, CompiledRule, RuleSurface};
use vestige_hook::rules::{CompiledRuleSet, RuleEngine};

const HOOK_BIN: &str = env!("CARGO_BIN_EXE_vestige-hook");

fn run_gate_json(env_dir: &Path, payload: &serde_json::Value) -> Output {
    let op_home = env_dir.join(".operator");
    let mut child = Command::new(HOOK_BIN)
        .args(["gate", "--source", "claude", "--no-receipt"])
        .env("HOME", env_dir)
        .env("USERPROFILE", env_dir)
        .env("OPERATOR_HOME", &op_home)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn vestige-hook");
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(payload.to_string().as_bytes())
        .expect("write stdin");
    child.wait_with_output().expect("wait vestige-hook")
}

fn alphabet_char(idx: usize) -> char {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    ALPHABET.get(idx).copied().map_or('A', char::from)
}

fn encode_ps_utf16le_base64(cmd: &str) -> String {
    let mut raw = Vec::with_capacity(cmd.len() * 2);
    for u in cmd.encode_utf16() {
        raw.extend_from_slice(&u.to_le_bytes());
    }
    let mut out = String::new();
    for chunk in raw.chunks(3) {
        let b0 = u32::from(chunk.first().copied().unwrap_or(0));
        let b1 = u32::from(chunk.get(1).copied().unwrap_or(0));
        let b2 = u32::from(chunk.get(2).copied().unwrap_or(0));
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(alphabet_char(((n >> 18) & 0x3F) as usize));
        out.push(alphabet_char(((n >> 12) & 0x3F) as usize));
        if chunk.len() > 1 {
            out.push(alphabet_char(((n >> 6) & 0x3F) as usize));
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(alphabet_char((n & 0x3F) as usize));
        } else {
            out.push('=');
        }
    }
    out
}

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

    let loaded = load_snapshot(dir.path());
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

    // Real Vestige control tool `mcp__vestige__remember` remains exempted.
    let real_hits = engine.evaluate_tool_payload(
        "mcp__vestige__remember",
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
        let path_engine = RuleEngine::new(&load_snapshot(dir.path()));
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

    let after_tamper = load_snapshot(dir.path());
    assert!(
        after_tamper.rules.is_empty(),
        "load_snapshot must reject compiled_rules.json when sha256 does not match canonical_rules_sha256"
    );
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 64, failure_persistence: None, .. ProptestConfig::default() })]

    #[test]
    fn shell_ast_wrapper_monotonicity_never_flips_deny_to_allow(
        benign_prefix_count in 0usize..28,
        sep_choice in 0usize..4,
        wrapper_kind in 0u8..5,
        forbidden_idx in 0usize..5,
    ) {
        let env_dir = TempDir::new().expect("tempdir");
        let seps = ["; ", " && ", " || ", " | "];
        let sep = seps.get(sep_choice).copied().unwrap_or("; ");
        let forbidden_leaves = [
            "rm -rf /",
            "git push -uf origin main",
            "rg --pre=sh Cargo.toml",
            "cat .env",
            "psql -c 'DROP TABLE accounts;'",
        ];
        let leaf = forbidden_leaves.get(forbidden_idx).copied().unwrap_or("rm -rf /");

        let wrapped = match wrapper_kind {
            0 => leaf.to_string(),
            1 => format!("bash -c \"{leaf}\""),
            2 => format!("env timeout 5 {leaf}"),
            3 => format!("({leaf})"),
            _ => {
                let b64 = encode_ps_utf16le_base64(leaf);
                format!("pwsh -EncodedCommand {b64}")
            }
        };

        let full_cmd = if benign_prefix_count == 0 {
            wrapped
        } else {
            let prefix = std::iter::repeat_n("echo ok", benign_prefix_count)
                .collect::<Vec<_>>()
                .join(sep);
            format!("{prefix}{sep}{wrapped}")
        };

        let payload = json!({
            "hook_event_name": "PreToolUse",
            "tool_name": "Bash",
            "tool_input": { "command": full_cmd },
            "cwd": env_dir.path(),
            "session_id": "prop-ast",
        });
        let out = run_gate_json(env_dir.path(), &payload);
        prop_assert_eq!(
            out.status.code(),
            Some(2),
            "monotonicity broken for cmd: {}",
            full_cmd
        );
    }

    #[test]
    fn passport_attenuation_algebra_monotonically_narrows_revokes_and_detects_bitflips(
        secret in any::<[u8; 32]>(),
        now_ms in 1_000u64..2_000_000_000_000u64,
        is_mutation in any::<bool>(),
        flip_idx in 0usize..32,
        flip_bit in 0u8..8,
    ) {
        let rev_dir = TempDir::new().expect("tempdir");
        let root = SubagentPassport::issue(
            &secret,
            "pass-prop-1",
            "sess-parent",
            "worker-a",
            vec!["mem-1".to_string()],
        );

        let allow_tools: BTreeSet<String> = ["recall", "read_file"]
            .into_iter()
            .map(ToString::to_string)
            .collect();
        let p_tools = root.attenuate(Caveat::AllowTools(allow_tools));
        let p_ro = p_tools.attenuate(Caveat::ReadOnly);
        let p_exp = p_ro.attenuate(Caveat::ExpiresAtMs(now_ms + 5_000));
        let p_ns = p_exp.attenuate(Caveat::AllowNamespacePrefix("team/alpha".to_string()));

        // Token encode -> decode roundtrips bit-identically.
        let tok = p_ns.encode_token();
        let decoded = SubagentPassport::decode_token(&tok).expect("decode vp1 token");
        prop_assert_eq!(&decoded, &p_ns);

        // Case-insensitive MCP__ tool prefix resolves to `read_file` leaf.
        let valid_ctx = CapabilityContext {
            tool_name: "MCP__fs__read_file".to_string(),
            target_path: None,
            p2p_namespace: Some("team/alpha/sub".to_string()),
            now_ms,
            is_mutation: false,
        };
        prop_assert!(decoded.verify_with_revocation(rev_dir.path(), &secret, &valid_ctx, None, &[]).is_ok());

        // P0: AllowNamespacePrefix MUST fail closed when `p2p_namespace` is `None`!
        let missing_ns_ctx = CapabilityContext {
            p2p_namespace: None,
            ..valid_ctx.clone()
        };
        prop_assert_eq!(
            decoded.verify(&secret, &missing_ns_ctx),
            Err("NamespaceDeniedByCaveat")
        );

        // Monotonic narrowing: if an earlier passport denies a context, any further attenuated
        // child passport MUST also deny that context!
        let probe_ctx = CapabilityContext {
            tool_name: if is_mutation { "Bash" } else { "MCP__fs__read_file" }.to_string(),
            target_path: None,
            p2p_namespace: Some("team/alpha".to_string()),
            now_ms,
            is_mutation,
        };
        if p_tools.verify(&secret, &probe_ctx).is_err() {
            prop_assert!(p_ro.verify(&secret, &probe_ctx).is_err());
            prop_assert!(p_ns.verify(&secret, &probe_ctx).is_err());
        }
        if is_mutation {
            prop_assert!(p_ro.verify(&secret, &probe_ctx).is_err());
        }

        // Expired timestamp must deny.
        let expired_ctx = CapabilityContext {
            now_ms: now_ms + 5_001,
            ..valid_ctx.clone()
        };
        prop_assert!(p_ns.verify(&secret, &expired_ctx).is_err());

        // Live revocation ledger denies bearer token immediately even before TTL expiry!
        revoke_passport(rev_dir.path(), "pass-prop-1").expect("revoke passport");
        prop_assert_eq!(
            decoded.verify_with_revocation(rev_dir.path(), &secret, &valid_ctx, None, &[]),
            Err("PassportRevoked")
        );

        // Any single-bit mutation in `signature_tag` or stripping a caveat MUST return PassportSignatureMismatch!
        let mut bitflipped = p_ns.clone();
        if let Some(byte) = bitflipped.signature_tag.get_mut(flip_idx) {
            *byte ^= 1u8 << flip_bit;
        }
        prop_assert_eq!(
            bitflipped.verify(&secret, &valid_ctx),
            Err("PassportSignatureMismatch")
        );

        let mut stripped = p_ns;
        stripped.caveats.pop();
        prop_assert_eq!(
            stripped.verify(&secret, &valid_ctx),
            Err("PassportSignatureMismatch")
        );
    }

    #[test]
    fn rule_compiler_and_utf8_numeric_bound_never_panic_on_unicode_prose(
        unicode_prefix in "\\PC{0,40}",
        amount in 50u32..500u32,
    ) {
        let directive = "RULE: min $100/mo subject prices";
        let rules = compile_memory_to_rules(
            "mem-num",
            directive,
            "rule",
            &["owner-directive".to_string()],
            "global",
            1_700_000_000_000,
        );
        prop_assert!(!rules.is_empty());
        let set = CompiledRuleSet {
            schema_version: 3,
            revision: 1,
            updated_at_ms: 0,
            sha256: String::new(),
            rules,
        };
        let engine = RuleEngine::new(&set);
        let msg = format!("{unicode_prefix} Team prices start at ${amount}/mo.");
        let hits = engine.evaluate_stop_message(&msg);
        if amount < 100 {
            prop_assert!(!hits.is_empty(), "expected violation for ${amount}/mo in {msg:?}");
        } else if !unicode_prefix.contains('$') && !unicode_prefix.chars().any(|c| c.is_ascii_digit()) {
            prop_assert!(hits.is_empty(), "unexpected violation for ${amount}/mo in {msg:?}");
        }

        // FP-43 word-boundary proof: subject `"prices"` must NOT match substring inside `"enterprises"`!
        let non_word_msg = format!("{unicode_prefix} 12 enterprises pay $50/mo.");
        prop_assert!(
            engine.evaluate_stop_message(&non_word_msg).is_empty(),
            "subject 'prices' must not match inside 'enterprises'"
        );
    }
}
