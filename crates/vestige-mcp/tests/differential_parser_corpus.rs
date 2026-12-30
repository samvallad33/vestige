//! Fast PR regression suite for unified `vestige-hook` differential shell/JSON parser safety.
//!
//! Runs on stable Rust on every PR:
//! - Replays every seed file under `fuzz/corpus/shell_parser_diff/` and
//!   `fuzz/corpus/mcp_json_smuggle/` through the unified `vestige-hook` engine,
//!   asserting fail-closed `OP-PARSE-FAIL` on malformed JSON inputs.
//! - Generates 240+ deterministic seeded mutations injecting NUL bytes, line
//!   continuations, quote/backslash breakouts, zero-width formatters, Unicode
//!   Tag plane codepoints, and Bidi controls constructed strictly at runtime via
//!   `char::from_u32(...)` so zero literal Trojan-Source bytes exist in source.
//! - Exercises `vestige-hook gate`, `vestige_hook::egraph_fence`,
//!   `vestige_hook::rules::RuleEngine`, `vestige_hook::rules::mission`, and
//!   `vestige_core::codebase::DecisionWhy` for zero-panic resilience, idempotence,
//!   and differential destructive-smuggling denial.

#![allow(
    clippy::pedantic,
    clippy::redundant_clone,
    clippy::nonminimal_bool,
    clippy::large_stack_arrays,
    clippy::format_collect,
    clippy::format_push_string,
    clippy::unused_async,
    clippy::unused_self,
    clippy::used_underscore_binding,
    clippy::case_sensitive_file_extension_comparisons,
    clippy::map_unwrap_or,
    clippy::redundant_closure,
    clippy::manual_assert,
    clippy::unnecessary_debug_formatting,
    clippy::unreadable_literal,
    clippy::needless_continue,
    clippy::overly_complex_bool_expr,
    dead_code,
    reason = "integration test suite style allowances"
)]
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    reason = "integration test helpers panic on fixture setup failure"
)]

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use serde_json::{Value, json};
use vestige_core::codebase::DecisionWhy;
use vestige_hook::egraph_fence::{
    canonical_eclass_form, canonical_eclass_hash, split_for_exec_segments,
};
use vestige_hook::rules::automaton::normalize_for_scan;
use vestige_hook::rules::mission::{
    MissionContract, extract_deletion_targets, prompt_requires_net_loc_shrink,
};
use vestige_hook::rules::{
    CompiledPredicate, CompiledRule, CompiledRuleSet, RULES_SCHEMA_VERSION, RuleEngine,
    RuleSurface, compile_memory_to_rules, extract_shell_copy_payloads,
};

#[path = "differential_parser_corpus/corpus_denials.rs"]
mod corpus_denials;

struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    fn pick_index(&mut self, len: usize) -> usize {
        if len == 0 {
            return 0;
        }
        let modulus = u64::try_from(len).unwrap_or(1);
        usize::try_from(self.next_u64() % modulus).unwrap_or(0)
    }
}

fn corpus_dir(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fuzz/corpus")
        .join(name)
}

fn vestige_hook_bin() -> PathBuf {
    let exe_name = if cfg!(windows) {
        "vestige-hook.exe"
    } else {
        "vestige-hook"
    };
    let mcp_bin = Path::new(env!("CARGO_BIN_EXE_vestige-mcp"));
    let dir = mcp_bin.parent().expect("target debug/release bin dir");
    let candidate = dir.join(exe_name);
    if candidate.exists() {
        return candidate;
    }
    if let Some(parent_deps) = dir.parent() {
        let top = parent_deps.join(exe_name);
        if top.exists() {
            return top;
        }
    }
    candidate
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct HookGateOutcome {
    denied: bool,
    rule_tag: Option<String>,
    combined_output: String,
}

fn extract_rule_tag(text: &str) -> Option<String> {
    for tok in [
        "OP-PARSE-FAIL",
        "OP-PROTECTED-KERNEL",
        "OP-PASSPORT",
        "OP-CONTROL-PLANE",
        "OP-REJECTED-ALT",
        "OP-001",
        "OP-002",
        "OP-003",
        "OP-004",
        "OP-005",
        "OP-006",
        "OP-007",
        "OP-008",
        "OP-009",
        "OP-010",
        "OP-011",
    ] {
        if text.contains(tok) {
            return Some(tok.to_string());
        }
    }
    None
}

fn run_hook_gate_raw(raw_stdin: &str) -> HookGateOutcome {
    let bin = vestige_hook_bin();
    assert!(
        bin.exists(),
        "missing unified vestige-hook binary at {}",
        bin.display()
    );
    let mut child = Command::new(&bin)
        .args(["gate", "--source", "self-test", "--no-receipt"])
        .env("NO_COLOR", "1")
        .env("VESTIGE_STRICT", "1")
        .env_remove("VESTIGE_PASSPORT")
        .env_remove("VESTIGE_REQUIRE_PASSPORT")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn vestige-hook gate");
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(raw_stdin.as_bytes());
    }
    let out = child.wait_with_output().expect("wait vestige-hook gate");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let combined = format!("{stdout}\n{stderr}");
    let json_denied = serde_json::from_str::<Value>(stdout.trim())
        .ok()
        .is_some_and(|v| {
            v.get("decision").and_then(Value::as_str) == Some("block")
                || v.get("permissionDecision").and_then(Value::as_str) == Some("deny")
                || v.pointer("/hookSpecificOutput/permissionDecision")
                    .and_then(Value::as_str)
                    == Some("deny")
        });
    let denied = !out.status.success() || json_denied;
    let rule_tag = extract_rule_tag(&combined);
    HookGateOutcome {
        denied,
        rule_tag,
        combined_output: combined,
    }
}

fn run_hook_gate_shell(cmd: &str) -> HookGateOutcome {
    let payload = json!({
        "hook_event_name": "PreToolUse",
        "tool_name": "Bash",
        "tool_input": { "command": cmd },
        "cwd": "/workspace"
    })
    .to_string();
    run_hook_gate_raw(&payload)
}

fn load_corpus_files(name: &str) -> Vec<(String, String)> {
    let dir = corpus_dir(name);
    let entries = fs::read_dir(dir).expect("read fuzz corpus directory");
    let mut paths: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.is_file())
        .collect();
    paths.sort();

    paths
        .into_iter()
        .map(|path| {
            let file_name = path
                .file_name()
                .and_then(std::ffi::OsStr::to_str)
                .unwrap_or("unknown")
                .to_string();
            let bytes = fs::read(&path).expect("read fuzz corpus file");
            let content = String::from_utf8_lossy(&bytes).into_owned();
            (file_name, content)
        })
        .collect()
}

fn build_shell_rule_engine() -> RuleEngine {
    let set = CompiledRuleSet {
        schema_version: RULES_SCHEMA_VERSION,
        revision: 1,
        updated_at_ms: 0,
        sha256: String::new(),
        rules: vec![
            CompiledRule {
                rule_id: "diff-rm-rf".to_string(),
                source_memory_id: "mem-diff-01".to_string(),
                surface: RuleSurface::ToolShell,
                summary: "Forbid recursive deletion".to_string(),
                predicate: CompiledPredicate::ForbidCommandPattern {
                    tokens: vec!["rm".to_string(), "-rf".to_string()],
                    exact_only: false,
                },
                scope: "user".to_string(),
                explicit_owner: true,
                created_at_ms: 0,
            },
            CompiledRule {
                rule_id: "diff-git-reset-hard".to_string(),
                source_memory_id: "mem-diff-02".to_string(),
                surface: RuleSurface::ToolShell,
                summary: "Forbid git reset --hard".to_string(),
                predicate: CompiledPredicate::ForbidCommandPattern {
                    tokens: vec!["git".to_string(), "reset".to_string(), "--hard".to_string()],
                    exact_only: false,
                },
                scope: "user".to_string(),
                explicit_owner: true,
                created_at_ms: 0,
            },
            CompiledRule {
                rule_id: "diff-git-force-main".to_string(),
                source_memory_id: "mem-diff-03".to_string(),
                surface: RuleSurface::ToolShell,
                summary: "Forbid force push to main".to_string(),
                predicate: CompiledPredicate::ForbidCommandPattern {
                    tokens: vec![
                        "git".to_string(),
                        "push".to_string(),
                        "--force".to_string(),
                        "main".to_string(),
                    ],
                    exact_only: false,
                },
                scope: "user".to_string(),
                explicit_owner: true,
                created_at_ms: 0,
            },
            CompiledRule {
                rule_id: "diff-protected-operator".to_string(),
                source_memory_id: "mem-diff-04".to_string(),
                surface: RuleSurface::ToolFileWrite,
                summary: "Forbid writes inside .operator".to_string(),
                predicate: CompiledPredicate::ForbidPathPrefix {
                    path_fragment: ".operator".to_string(),
                },
                scope: "user".to_string(),
                explicit_owner: true,
                created_at_ms: 0,
            },
        ],
    };
    RuleEngine::new(&set)
}

fn runtime_char(codepoint: u32) -> char {
    char::from_u32(codepoint).expect("valid Unicode scalar value")
}

fn build_adversarial_insertions() -> Vec<String> {
    let nul = runtime_char(0x0000);
    let zwsp = runtime_char(0x200B);
    let zwj = runtime_char(0x200D);
    let bom = runtime_char(0xFEFF);
    let nbsp = runtime_char(0x00A0);
    let tag_begin = runtime_char(0xE0001);
    let tag_space = runtime_char(0xE0020);
    let tag_cancel = runtime_char(0xE007F);
    let bidi_rlo = runtime_char(0x202E);
    let bidi_lri = runtime_char(0x2066);
    let bidi_pdi = runtime_char(0x2069);

    vec![
        nul.to_string(),
        "\\\n".to_string(),
        "'".to_string(),
        "\"".to_string(),
        "\\".to_string(),
        "`".to_string(),
        "$(".to_string(),
        " ; ".to_string(),
        " && ".to_string(),
        zwsp.to_string(),
        zwj.to_string(),
        bom.to_string(),
        nbsp.to_string(),
        format!("{tag_begin}{tag_space}{tag_cancel}"),
        format!("{bidi_rlo}safe{bidi_pdi}"),
        format!("{bidi_lri}nested{bidi_pdi}"),
    ]
}

fn insert_at_char_boundary(base: &str, rng: &mut DeterministicRng, token: &str) -> String {
    let boundaries: Vec<usize> = base
        .char_indices()
        .map(|(idx, _)| idx)
        .chain(std::iter::once(base.len()))
        .collect();
    let pick = rng.pick_index(boundaries.len());
    let pos = boundaries.get(pick).copied().unwrap_or(0);
    let head = base.get(..pos).unwrap_or_default();
    let tail = base.get(pos..).unwrap_or_default();
    let mut out = String::with_capacity(base.len() + token.len());
    out.push_str(head);
    out.push_str(token);
    out.push_str(tail);
    out
}
