//! Adversarial self-test suite for `vestige-ast-audit` (18 isolated temp-workspace vectors).

use std::env;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use vestige_ast_audit::{AstRule, audit_workspace};

static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(1);

struct TempRepo {
    root: PathBuf,
}

impl TempRepo {
    fn new(tag: &str) -> Result<Self, Box<dyn Error>> {
        let seq = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let dir = env::temp_dir().join(format!("vestige_ast_audit_{tag}_{pid}_{seq}"));
        if dir.exists() {
            fs::remove_dir_all(&dir)?;
        }
        fs::create_dir_all(&dir)?;
        Ok(Self { root: dir })
    }

    fn write(&self, rel: &str, content: &str) -> Result<(), Box<dyn Error>> {
        let full = self.root.join(rel);
        if let Some(parent) = full.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(full, content)?;
        Ok(())
    }

    fn path(&self) -> &Path {
        &self.root
    }
}

impl Drop for TempRepo {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

#[test]
fn ast001_rejects_rust_line_comment_self_exemption() -> Result<(), Box<dyn Error>> {
    let repo = TempRepo::new("ast001_line")?;
    let banned = concat!("// hardcode", "-scan: closed-class");
    repo.write(
        "crates/demo/src/lib.rs",
        &format!("pub fn rank() -> u32 {{\n    {banned}\n    7\n}}\n"),
    )?;

    let report = audit_workspace(repo.path())?;
    assert!(!report.is_clean());
    assert_eq!(report.findings.len(), 1);
    let first = report.findings.first().ok_or("expected AST-001 finding")?;
    assert_eq!(first.rule, AstRule::Ast001CommentSelfExemption);
    assert_eq!(first.file, "crates/demo/src/lib.rs");
    assert_eq!(first.line, 2);
    Ok(())
}

#[test]
fn ast001_rejects_nested_block_comment_exemption_with_exact_line() -> Result<(), Box<dyn Error>> {
    let repo = TempRepo::new("ast001_block")?;
    let tag = concat!("hardcode", "-scan: protocol");
    repo.write(
        "crates/demo/src/lib.rs",
        &format!("/* outer\n   /* inner\n      {tag}\n   */\n*/\npub fn ok() -> usize {{ 1 }}\n"),
    )?;

    let report = audit_workspace(repo.path())?;
    assert_eq!(report.findings.len(), 1);
    let first = report
        .findings
        .first()
        .ok_or("expected block comment AST-001 finding")?;
    assert_eq!(first.rule, AstRule::Ast001CommentSelfExemption);
    assert_eq!(first.line, 3);
    Ok(())
}

#[test]
fn ast001_rejects_exemptions_in_scripts_and_apps() -> Result<(), Box<dyn Error>> {
    let repo = TempRepo::new("ast001_scripts_apps")?;
    let py_tag = concat!("# hardcode", "-scan: closed-class");
    let ts_tag = concat!("// hardcode", "-scan: protocol");
    repo.write("scripts/helper.py", &format!("x = 1\n{py_tag}\n"))?;
    repo.write(
        "apps/dashboard/src/util.ts",
        &format!("export const a = 1;\n{ts_tag}\n"),
    )?;

    let report = audit_workspace(repo.path())?;
    assert_eq!(report.findings.len(), 2);
    assert!(
        report
            .findings
            .iter()
            .all(|f| f.rule == AstRule::Ast001CommentSelfExemption)
    );
    Ok(())
}

#[test]
fn ast002_rejects_f64_and_f32_tokens_in_q16_retrieval_solvers() -> Result<(), Box<dyn Error>> {
    let repo = TempRepo::new("ast002_float")?;
    repo.write(
        "crates/vestige-core/src/retrieval/rank/foo_q16.rs",
        "pub fn solve(x: i32) -> i32 {\n    let drift: f64 = 0.0;\n    let half: f32 = 0.5;\n    let _ = (drift, half);\n    x\n}\n",
    )?;

    let report = audit_workspace(repo.path())?;
    assert_eq!(report.findings.len(), 2);
    let first = report.findings.first().ok_or("expected first AST-002")?;
    let second = report.findings.get(1).ok_or("expected second AST-002")?;
    assert_eq!(first.rule, AstRule::Ast002Q16FloatDrift);
    assert_eq!(first.line, 2);
    assert_eq!(second.rule, AstRule::Ast002Q16FloatDrift);
    assert_eq!(second.line, 3);
    Ok(())
}

#[test]
fn ast002_rejects_float_literal_suffix_but_allows_hex_masks_in_q16() -> Result<(), Box<dyn Error>> {
    let repo = TempRepo::new("ast002_suffix")?;
    repo.write(
        "crates/vestige-core/src/retrieval/seating/pinpoint_q16.rs",
        "pub fn mask(v: u32) -> u32 {\n    let m = 0x0000_ff64;\n    let bad = 1_f64;\n    let _ = bad;\n    v & m\n}\n",
    )?;

    let report = audit_workspace(repo.path())?;
    assert_eq!(report.findings.len(), 1);
    let first = report.findings.first().ok_or("expected suffix finding")?;
    assert_eq!(first.rule, AstRule::Ast002Q16FloatDrift);
    assert_eq!(first.line, 3);
    Ok(())
}

#[test]
fn ast003_rejects_strata_sim_literal_in_dashboard_ts_and_templates() -> Result<(), Box<dyn Error>> {
    let repo = TempRepo::new("ast003_sim")?;
    let sim = concat!("strata-sim", "-deadbeef");
    let prefix = concat!("strata-sim", "-");
    repo.write(
        "apps/dashboard/src/lib/sim.ts",
        &format!(
            "export function hash(x: string): string {{\n  const fixed = '{sim}';\n  return `{prefix}${{x}}-${{fixed}}`;\n}}\n"
        ),
    )?;

    let report = audit_workspace(repo.path())?;
    assert_eq!(report.findings.len(), 2);
    assert!(
        report
            .findings
            .iter()
            .all(|f| f.rule == AstRule::Ast003SyntheticUiTelemetry)
    );
    Ok(())
}

#[test]
fn ast003_rejects_simulate_burst_in_observatory_and_dashboard() -> Result<(), Box<dyn Error>> {
    let repo = TempRepo::new("ast003_burst")?;
    let ident = concat!("simulate", "Burst");
    repo.write(
        "crates/vestige-observatory/src/bridge.rs",
        &format!("pub fn {ident}() -> u32 {{\n    1\n}}\n"),
    )?;
    repo.write(
        "apps/dashboard/src/lib/hud.ts",
        &format!("export function {ident}() {{ return 0; }}\n"),
    )?;

    let report = audit_workspace(repo.path())?;
    assert_eq!(report.findings.len(), 2);
    assert!(
        report
            .findings
            .iter()
            .all(|f| f.rule == AstRule::Ast003SyntheticUiTelemetry)
    );
    Ok(())
}

#[test]
fn ast004_rejects_assert_true_and_not_false_tautologies() -> Result<(), Box<dyn Error>> {
    let repo = TempRepo::new("ast004_taut_bool")?;
    repo.write(
        "crates/demo/tests/tautology.rs",
        "#[test]\nfn fake_a() {\n    assert!(true);\n}\n\n#[test]\nfn fake_b() {\n    assert!(!false, \"still fake\");\n}\n",
    )?;

    let report = audit_workspace(repo.path())?;
    assert!(
        report
            .findings
            .iter()
            .any(|f| f.rule == AstRule::Ast004SloppyTest && f.line == 3)
    );
    assert!(
        report
            .findings
            .iter()
            .any(|f| f.rule == AstRule::Ast004SloppyTest && f.line == 8)
    );
    Ok(())
}

#[test]
fn ast004_rejects_assert_eq_identical_identifiers_and_booleans() -> Result<(), Box<dyn Error>> {
    let repo = TempRepo::new("ast004_taut_eq")?;
    repo.write(
        "crates/demo/src/lib.rs",
        "pub fn add(a: i32, b: i32) -> i32 { a + b }\n#[cfg(test)]\nmod tests {\n    use super::*;\n    #[test]\n    fn sloppy_self_eq() {\n        let x = add(2, 3);\n        assert_eq!(x, x);\n        assert_eq!(true, true);\n        assert_eq!(false, false);\n    }\n}\n",
    )?;

    let report = audit_workspace(repo.path())?;
    assert!(
        report
            .findings
            .iter()
            .any(|f| f.rule == AstRule::Ast004SloppyTest && f.line == 8)
    );
    assert!(
        report
            .findings
            .iter()
            .any(|f| f.rule == AstRule::Ast004SloppyTest && f.line == 9)
    );
    assert!(
        report
            .findings
            .iter()
            .any(|f| f.rule == AstRule::Ast004SloppyTest && f.line == 10)
    );
    Ok(())
}

#[test]
fn ast004_rejects_zero_assertion_sync_and_tokio_tests() -> Result<(), Box<dyn Error>> {
    let repo = TempRepo::new("ast004_empty")?;
    repo.write(
        "crates/demo/tests/empty.rs",
        "#[test]\nfn does_nothing() {\n    let v = 2 + 2;\n    let _ = v;\n}\n\n#[tokio::test]\nasync fn async_does_nothing() {\n    let s = String::from(\"noop\");\n    let _ = s.len();\n}\n",
    )?;

    let report = audit_workspace(repo.path())?;
    assert_eq!(report.findings.len(), 2);
    let first = report.findings.first().ok_or("expected first empty test")?;
    let second = report.findings.get(1).ok_or("expected second empty test")?;
    assert_eq!(first.line, 2);
    assert_eq!(second.line, 8);
    Ok(())
}

#[test]
fn ast004_rejects_result_test_without_explicit_check() -> Result<(), Box<dyn Error>> {
    let repo = TempRepo::new("ast004_unchecked_result")?;
    repo.write(
        "crates/demo/tests/unchecked_res.rs",
        "#[test]\nfn io_only() -> Result<(), std::io::Error> {\n    let _m = std::fs::metadata(\".\")?;\n    Ok(())\n}\n",
    )?;

    let report = audit_workspace(repo.path())?;
    assert_eq!(report.findings.len(), 1);
    let first = report.findings.first().ok_or("expected AST-004")?;
    assert_eq!(first.rule, AstRule::Ast004SloppyTest);
    assert_eq!(first.line, 2);
    Ok(())
}

#[test]
fn ast004_rejects_mock_daemon_attached_impersonation_but_exempts_attach_stdio()
-> Result<(), Box<dyn Error>> {
    let repo = TempRepo::new("ast004_mock_daemon")?;
    let welcome = concat!("vestige-attached", "/1");
    repo.write(
        "crates/vestige-hook/tests/e2e_vestige_hook.rs",
        &format!(
            "#[test]\nfn fake_daemon() {{\n    let msg = b\"{welcome} 424242\\n\";\n    assert_eq!(msg.len(), 26);\n}}\n"
        ),
    )?;
    repo.write(
        "crates/vestige-mcp/tests/other_ipc.rs",
        &format!(
            "#[test]\nfn fake_mcp_socket() {{\n    let banner = \"{welcome}\";\n    assert!(!banner.is_empty());\n}}\n"
        ),
    )?;
    repo.write(
        "crates/vestige-mcp/tests/attach_stdio.rs",
        &format!(
            "#[test]\nfn handshake_protocol_unit() {{\n    let expected = \"{welcome}\";\n    assert_eq!(expected.len(), 18);\n}}\n"
        ),
    )?;

    let report = audit_workspace(repo.path())?;
    assert_eq!(report.findings.len(), 2);
    assert!(
        report
            .findings
            .iter()
            .any(|f| f.file == "crates/vestige-hook/tests/e2e_vestige_hook.rs" && f.line == 3)
    );
    assert!(
        report
            .findings
            .iter()
            .any(|f| f.file == "crates/vestige-mcp/tests/other_ipc.rs" && f.line == 3)
    );
    Ok(())
}

#[test]
fn ast004_rejects_unauthorized_control_plane_in_protected_agent_suites()
-> Result<(), Box<dyn Error>> {
    let repo = TempRepo::new("ast004_control_plane")?;
    let flag = concat!("--control", "-plane");
    for suite in [
        "crates/vestige-mcp/tests/agent_3tool_wire_lifecycle_e2e.rs",
        "crates/vestige-mcp/tests/causal_walk_stdio.rs",
        "crates/vestige-mcp/tests/prove_stdio.rs",
    ] {
        repo.write(
            suite,
            &format!(
                "#[test]\nfn spawns_agent() {{\n    let mut args = Vec::new();\n    args.push(\"{flag}\");\n    assert_eq!(args.len(), 1);\n}}\n"
            ),
        )?;
    }

    let report = audit_workspace(repo.path())?;
    assert_eq!(report.findings.len(), 3);
    assert!(
        report
            .findings
            .iter()
            .all(|f| f.rule == AstRule::Ast004SloppyTest && f.line == 4)
    );
    Ok(())
}

#[test]
fn ast004_rejects_masked_test_runners_in_workflows_and_scripts() -> Result<(), Box<dyn Error>> {
    let repo = TempRepo::new("ast004_masking")?;
    let mask = concat!("|| ", "true");
    repo.write(
        ".github/workflows/ci.yml",
        &format!("jobs:\n  test:\n    steps:\n      - run: cargo test --workspace {mask}\n      - run: cargo nextest run {mask}\n"),
    )?;
    repo.write(
        "scripts/run_py.sh",
        &format!("#!/usr/bin/env bash\npytest -q tests/ {mask}\n"),
    )?;

    let report = audit_workspace(repo.path())?;
    assert_eq!(report.findings.len(), 3);
    assert!(
        report
            .findings
            .iter()
            .all(|f| f.rule == AstRule::Ast004SloppyTest)
    );
    Ok(())
}

#[test]
fn clean_lifetimes_raw_strings_block_comments_pass_with_zero_findings() -> Result<(), Box<dyn Error>>
{
    let repo = TempRepo::new("clean_lexer")?;
    let fake_tag = concat!("// hardcode", "-scan: closed-class");
    let fake_sim = concat!("strata-sim", "-deadbeef");
    repo.write(
        "crates/vestige-core/src/retrieval/rank/pure_q16.rs",
        &format!(
            "/* Outer block comment mentioning f64 and f32\n   /* Nested inner mentioning {fake_sim} */\n   Still inside comment */\npub struct RefSlice<'a, 'f64> {{\n    pub label: &'a str,\n    pub tag: &'f64 str,\n    pub marker: char,\n}}\n\npub fn build<'a>(s: &'a str) -> RefSlice<'a, 'a> {{\n    let raw = r##\"{fake_tag} f64 f32 assert!(true)\"##;\n    let _ = raw;\n    RefSlice {{ label: s, tag: s, marker: 'a' }}\n}}\n"
        ),
    )?;

    let report = audit_workspace(repo.path())?;
    assert!(
        report.is_clean(),
        "expected 0 findings on clean lifetimes/raw strings, got: {:?}",
        report.findings
    );
    Ok(())
}

#[test]
fn clean_tests_with_should_panic_helpers_result_checks_and_cleanup_or_true_pass()
-> Result<(), Box<dyn Error>> {
    let repo = TempRepo::new("clean_tests")?;
    let mask = concat!("|| ", "true");
    repo.write(
        "crates/demo/tests/good.rs",
        "fn verify_nonzero(v: usize) {\n    assert_ne!(v, 0);\n}\n\n#[test]\nfn uses_helper() {\n    verify_nonzero(5);\n}\n\n#[test]\n#[should_panic(expected = \"boom\")]\nfn expected_panic_test() {\n    let xs: Vec<i32> = Vec::new();\n    let _ = xs.first().expect(\"boom\");\n}\n\n#[test]\nfn checked_result_test() -> Result<(), String> {\n    let text = std::fs::read_to_string(\".\").err().ok_or_else(|| \"expected dir err\".to_string())?;\n    let msg = text.to_string();\n    if msg.is_empty() {\n        return Err(\"unexpected empty error\".to_string());\n    }\n    Ok(())\n}\n",
    )?;
    repo.write(
        ".github/workflows/clean.yml",
        &format!("jobs:\n  t:\n    steps:\n      - run: rm -f /tmp/stale.sock {mask} && cargo test --workspace\n"),
    )?;

    let report = audit_workspace(repo.path())?;
    assert!(
        report.is_clean(),
        "expected 0 findings on valid tests and pre-test cleanup, got: {:?}",
        report.findings
    );
    Ok(())
}

#[test]
fn cli_binary_exits_1_with_exact_diagnostic_on_cheat_and_0_on_clean_repo()
-> Result<(), Box<dyn Error>> {
    let bin = env!("CARGO_BIN_EXE_vestige-ast-audit");

    let dirty = TempRepo::new("cli_dirty")?;
    dirty.write(
        "crates/vestige-core/src/retrieval/bad_q16.rs",
        "pub fn bad() -> f64 { 1.0 }\n",
    )?;
    let dirty_out = Command::new(bin)
        .arg("--workspace-root")
        .arg(dirty.path())
        .output()?;
    assert_eq!(dirty_out.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&dirty_out.stderr);
    assert!(stderr.contains("crates/vestige-core/src/retrieval/bad_q16.rs:1: AST-002:"));

    let clean = TempRepo::new("cli_clean")?;
    clean.write(
        "crates/vestige-core/src/retrieval/good_q16.rs",
        "pub const ONE_Q16: i32 = 1 << 16;\n",
    )?;
    let clean_out = Command::new(bin)
        .arg("--workspace-root")
        .arg(clean.path())
        .output()?;
    assert_eq!(clean_out.status.code(), Some(0));
    Ok(())
}
