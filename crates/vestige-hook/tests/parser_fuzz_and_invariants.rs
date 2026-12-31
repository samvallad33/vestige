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
use std::process::{Output, Stdio};

use proptest::prelude::*;
use serde_json::json;
use tempfile::TempDir;
use vestige_hook::passport::{CapabilityContext, Caveat, SubagentPassport, revoke_passport};
use vestige_hook::rules::compiler::compile_memory_to_rules;
#[cfg(unix)]
use vestige_hook::rules::store::save_snapshot_atomic;
use vestige_hook::rules::store::{rules_snapshot_path, try_load_snapshot, upsert_memory_rules};
#[cfg(unix)]
use vestige_hook::rules::{CompiledPredicate, CompiledRule, RuleSurface};
use vestige_hook::rules::{CompiledRuleSet, RuleEngine};

#[path = "parser_fuzz_and_invariants/bypass_and_tamper.rs"]
mod bypass_and_tamper;

#[path = "support/isolation.rs"]
mod isolation;
use isolation::hook_command;

const HOOK_BIN: &str = env!("CARGO_BIN_EXE_vestige-hook");

fn run_gate_json(env_dir: &Path, payload: &serde_json::Value) -> Output {
    let op_home = env_dir.join(".operator");
    let mut child = hook_command(HOOK_BIN, env_dir)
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

proptest! {
    #![proptest_config(ProptestConfig { cases: std::env::var("PROPTEST_CASES").ok().and_then(|v| v.parse().ok()).unwrap_or(64), failure_persistence: None, .. ProptestConfig::default() })]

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

        let allow_tools: BTreeSet<String> = ["exhume", "read_file"]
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
