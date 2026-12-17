//! Adversarial self-test suite for `vestige-wiring-audit` (13 isolated temp-workspace vectors).

use std::env;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use vestige_wiring_audit::{
    WiringAuditOptions, WiringRule, audit_workspace, audit_workspace_with_options,
};

static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(1);

struct TempRepo {
    root: PathBuf,
}

impl TempRepo {
    fn new(tag: &str) -> Result<Self, Box<dyn Error>> {
        let seq = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let dir = env::temp_dir().join(format!("vestige_wiring_audit_{tag}_{pid}_{seq}"));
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
fn wire001_rejects_non_optional_reqwest_and_ureq_in_kernel_crates() -> Result<(), Box<dyn Error>> {
    let repo = TempRepo::new("wire001_direct")?;
    repo.write(
        "crates/vestige-hook/Cargo.toml",
        "[package]\nname = \"vestige-hook\"\nversion = \"0.1.0\"\n\n[dependencies]\nreqwest = \"0.13\"\n",
    )?;
    repo.write(
        "crates/strata/Cargo.toml",
        "[package]\nname = \"strata\"\nversion = \"0.1.0\"\n\n[dependencies]\nureq = { version = \"2.10\" }\n",
    )?;

    let report = audit_workspace(repo.path())?;
    assert_eq!(report.findings.len(), 2);
    let first = report.findings.first().ok_or("expected first WIRE-001")?;
    let second = report.findings.get(1).ok_or("expected second WIRE-001")?;
    assert_eq!(first.rule, WiringRule::Wire001ForbiddenNetworkClient);
    assert_eq!(first.file, "crates/strata/Cargo.toml");
    assert_eq!(first.line, 6);
    assert_eq!(second.rule, WiringRule::Wire001ForbiddenNetworkClient);
    assert_eq!(second.file, "crates/vestige-hook/Cargo.toml");
    assert_eq!(second.line, 6);
    Ok(())
}

#[test]
fn wire001_rejects_optional_http_client_enabled_in_default_features() -> Result<(), Box<dyn Error>>
{
    let repo = TempRepo::new("wire001_default_feat")?;
    repo.write(
        "crates/vestige-core/Cargo.toml",
        "[package]\nname = \"vestige-core\"\nversion = \"0.1.0\"\n\n[features]\ndefault = [\"connectors\"]\nconnectors = [\"dep:reqwest\"]\n\n[dependencies]\nreqwest = { version = \"0.13\", optional = true }\n",
    )?;

    let report = audit_workspace(repo.path())?;
    assert_eq!(report.findings.len(), 1);
    let first = report.findings.first().ok_or("expected WIRE-001")?;
    assert_eq!(first.rule, WiringRule::Wire001ForbiddenNetworkClient);
    assert_eq!(first.line, 10);
    Ok(())
}

#[test]
fn wire001_rejects_curl_and_surf_in_mcp_and_observatory_subtables() -> Result<(), Box<dyn Error>> {
    let repo = TempRepo::new("wire001_subtable")?;
    repo.write(
        "crates/vestige-mcp/Cargo.toml",
        "[package]\nname = \"vestige-mcp\"\nversion = \"0.1.0\"\n\n[dependencies.curl]\nversion = \"0.4\"\n",
    )?;
    repo.write(
        "crates/vestige-observatory/Cargo.toml",
        "[package]\nname = \"vestige-observatory\"\nversion = \"0.1.0\"\n\n[target.'cfg(unix)'.dependencies]\nhttp_alias = { package = \"surf\", version = \"2.3\" }\n",
    )?;

    let report = audit_workspace(repo.path())?;
    assert_eq!(report.findings.len(), 2);
    assert!(
        report
            .findings
            .iter()
            .all(|f| f.rule == WiringRule::Wire001ForbiddenNetworkClient)
    );
    Ok(())
}

#[test]
fn wire001_allows_truly_optional_non_default_reqwest_in_vestige_core() -> Result<(), Box<dyn Error>>
{
    let repo = TempRepo::new("wire001_opt_ok")?;
    repo.write(
        "crates/vestige-core/Cargo.toml",
        "[package]\nname = \"vestige-core\"\nversion = \"0.1.0\"\n\n[features]\ndefault = [\"codebase-git\"]\ncodebase-git = []\nconnectors = [\"dep:reqwest\"]\n\n[dependencies]\nreqwest = { version = \"0.13\", optional = true }\n",
    )?;

    let report = audit_workspace(repo.path())?;
    assert!(
        report.is_clean(),
        "expected optional off-by-default reqwest to pass, got: {:?}",
        report.findings
    );
    Ok(())
}

#[test]
fn wire002_rejects_all_banned_legacy_relational_db_crates() -> Result<(), Box<dyn Error>> {
    let repo = TempRepo::new("wire002_banned_db")?;
    let db1 = "ru\x73qlite";
    let db2 = "lib\x73qlite3-sys";
    let db3 = "sqlx";
    repo.write(
        "crates/alpha/Cargo.toml",
        &format!(
            "[package]\nname = \"alpha\"\nversion = \"0.1.0\"\n\n[dependencies]\n{db1} = \"0.32\"\n"
        ),
    )?;
    repo.write(
        "crates/beta/Cargo.toml",
        &format!("[package]\nname = \"beta\"\nversion = \"0.1.0\"\n\n[dependencies]\n{db2} = {{ version = \"0.30\", optional = true }}\n"),
    )?;
    repo.write(
        "crates/gamma/Cargo.toml",
        &format!("[package]\nname = \"gamma\"\nversion = \"0.1.0\"\n\n[dev-dependencies]\n{db3} = \"0.8\"\n"),
    )?;

    let report = audit_workspace(repo.path())?;
    assert_eq!(report.findings.len(), 3);
    assert!(
        report
            .findings
            .iter()
            .all(|f| f.rule == WiringRule::Wire002StrataOnlyStorage && f.line == 6)
    );
    Ok(())
}

#[test]
fn wire003_rejects_push_frame_immediately_followed_by_discarded_pop_frame()
-> Result<(), Box<dyn Error>> {
    let repo = TempRepo::new("wire003_ring_immediate")?;
    repo.write(
        "crates/vestige-hook/src/ipc.rs",
        "pub fn send(ring: &mut Ring, frame: Frame) {\n    ring.push_frame(frame);\n    let _ = ring.pop_frame();\n}\n",
    )?;

    let report = audit_workspace(repo.path())?;
    assert_eq!(report.findings.len(), 1);
    let first = report.findings.first().ok_or("expected WIRE-003")?;
    assert_eq!(first.rule, WiringRule::Wire003FakeNoOpWiring);
    assert_eq!(first.file, "crates/vestige-hook/src/ipc.rs");
    assert_eq!(first.line, 3);
    Ok(())
}

#[test]
fn wire003_rejects_push_frame_followed_within_three_statements_by_discarded_pop_frame()
-> Result<(), Box<dyn Error>> {
    let repo = TempRepo::new("wire003_ring_3stmt")?;
    repo.write(
        "crates/vestige-hook/src/ipc.rs",
        "pub fn send(ring: &mut Ring, frame: Frame) {\n    ring.push_frame(frame);\n    let a = 1usize;\n    let b = a + 1;\n    let _ = ring.pop_frame();\n    let _ = b;\n}\n",
    )?;

    let report = audit_workspace(repo.path())?;
    assert_eq!(report.findings.len(), 1);
    let first = report.findings.first().ok_or("expected WIRE-003")?;
    assert_eq!(first.rule, WiringRule::Wire003FakeNoOpWiring);
    assert_eq!(first.line, 5);
    Ok(())
}

#[test]
fn wire003_rejects_discarded_bdd_is_satisfiable_result() -> Result<(), Box<dyn Error>> {
    let repo = TempRepo::new("wire003_robdd")?;
    repo.write(
        "crates/vestige-hook/src/rules.rs",
        "pub fn compile(bdd: &Robdd, guard: u32) {\n    let _ = bdd.is_satisfiable(guard);\n}\n",
    )?;

    let report = audit_workspace(repo.path())?;
    assert_eq!(report.findings.len(), 1);
    let first = report.findings.first().ok_or("expected WIRE-003")?;
    assert_eq!(first.rule, WiringRule::Wire003FakeNoOpWiring);
    assert_eq!(first.line, 2);
    Ok(())
}

#[test]
fn wire003_rejects_literal_zero_cognitive_suite_input_in_production_src()
-> Result<(), Box<dyn Error>> {
    let repo = TempRepo::new("wire003_cognitive_zero")?;
    repo.write(
        "crates/vestige-mcp/src/enforce.rs",
        "pub fn check() -> Report {\n    evaluate(&vestige_core::cognitive::CognitiveSuiteInput {\n        expected_min_tests: 0,\n        executed_tests: 0,\n        exit_code: 0,\n        stdout: Vec::new(),\n        open_failures: 1,\n    })\n}\n",
    )?;

    let report = audit_workspace(repo.path())?;
    assert_eq!(report.findings.len(), 1);
    let first = report.findings.first().ok_or("expected WIRE-003")?;
    assert_eq!(first.rule, WiringRule::Wire003FakeNoOpWiring);
    assert_eq!(first.line, 2);
    Ok(())
}

#[test]
fn wire003_rejects_resurrected_legacy_cutover_packages_by_default() -> Result<(), Box<dyn Error>> {
    let repo = TempRepo::new("wire003_cutover_strict")?;
    repo.write("packages/vestige-init/package.json", "{}\n")?;
    repo.write("packages/vestige-guard/index.js", "module.exports = {};\n")?;
    repo.write("hooks/sanhedrin-local.py", "# retired\n")?;

    let strict_report = audit_workspace(repo.path())?;
    assert_eq!(strict_report.findings.len(), 3);
    assert!(
        strict_report
            .findings
            .iter()
            .all(|f| f.rule == WiringRule::Wire003FakeNoOpWiring)
    );

    let pending_report = audit_workspace_with_options(
        repo.path(),
        WiringAuditOptions {
            enforce_cutover: false,
        },
    )?;
    assert!(pending_report.is_clean());
    Ok(())
}

#[test]
fn clean_real_wiring_repo_passes_with_zero_findings() -> Result<(), Box<dyn Error>> {
    let repo = TempRepo::new("clean_wiring")?;
    repo.write(
        "crates/vestige-hook/Cargo.toml",
        "[package]\nname = \"vestige-hook\"\nversion = \"0.1.0\"\n\n[dependencies]\nblake3 = \"1.8\"\n",
    )?;
    repo.write(
        "crates/vestige-hook/src/lib.rs",
        "pub fn real_ring_consumer(ring: &mut Ring, f: Frame) -> Option<Frame> {\n    ring.push_frame(f);\n    let popped = ring.pop_frame();\n    popped\n}\n\npub fn real_bdd_check(bdd: &Robdd, g: u32) -> bool {\n    /* let _ = bdd.is_satisfiable(g); inside comment must not trigger */\n    bdd.is_satisfiable(g)\n}\n\npub fn real_cognitive(expected: usize, ran: usize, out: Vec<u8>) -> CognitiveSuiteInput {\n    CognitiveSuiteInput {\n        expected_min_tests: expected,\n        executed_tests: ran,\n        stdout: out,\n    }\n}\n",
    )?;

    let report = audit_workspace(repo.path())?;
    assert!(
        report.is_clean(),
        "expected 0 findings on real wired repo, got: {:?}",
        report.findings
    );
    Ok(())
}

#[test]
fn cli_binary_enforces_cutover_by_default_and_honors_allow_pending_cutover_flag()
-> Result<(), Box<dyn Error>> {
    let bin = env!("CARGO_BIN_EXE_vestige-wiring-audit");
    let repo = TempRepo::new("cli_wiring")?;
    repo.write("hooks/sanhedrin-local.py", "# resurrected\n")?;

    let default_out = Command::new(bin)
        .arg("--workspace-root")
        .arg(repo.path())
        .output()?;
    assert_eq!(default_out.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&default_out.stderr);
    assert!(stderr.contains("hooks/sanhedrin-local.py:1: WIRE-003:"));

    let allow_out = Command::new(bin)
        .arg("--workspace-root")
        .arg(repo.path())
        .arg("--allow-pending-cutover")
        .output()?;
    assert_eq!(allow_out.status.code(), Some(0));
    Ok(())
}
