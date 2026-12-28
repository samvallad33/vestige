use std::path::{Path, PathBuf};

use serde_json::json;

use super::super::*;

type TestResult = Result<(), Box<dyn std::error::Error>>;

const FILE: &str = "src/big.rs";
/// Past the old 2 MiB skip, inside what the check reads.
const LARGE: usize = 3 * 1024 * 1024;
/// Past what the check reads.
const TOO_LARGE: usize = 17 * 1024 * 1024;

/// A store whose Decision-Why rejects `MAX_RETRIES = 99` in `FILE`, and the repo that holds it.
struct Fixture {
    _dir: tempfile::TempDir,
    global: Global,
    storage: Arc<Storage>,
    repo: PathBuf,
}

impl Fixture {
    fn new() -> Result<Self, Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let store_dir = dir.path().join("store");
        let storage = crate::strata_memory::open(&store_dir)?;
        let repo = dir.path().join("repo");
        std::fs::create_dir_all(repo.join("src"))?;
        std::fs::create_dir_all(repo.join(".git"))?;
        storage.ingest(vestige_core::IngestInput {
            content: "Retry budget.\n\n[DECISION-WHY]\nRoot Cause: unbounded retries exhausted the pool\nInvariant: retries stay bounded\nRejected Alternatives:\n- `MAX_RETRIES = 99` => REJECTED: it exhausted the connection pool\nVerification: cargo test retry_budget".to_string(),
            node_type: "decision".to_string(),
            tags: vec!["has:decision-why".to_string(), format!("file:{FILE}")],
            ..Default::default()
        })?;
        let global = Global {
            dir: store_dir.join("reflex"),
            p: Persisted::default(),
            sessions: HashMap::new(),
            in_flight: Vec::new(),
            dirty: false,
            last_persist: 0,
            last_heartbeat: 0,
            bg_running: false,
        };
        Ok(Self {
            _dir: dir,
            global,
            storage,
            repo,
        })
    }

    fn cwd(&self) -> String {
        self.repo.to_string_lossy().to_string()
    }

    fn file(&self) -> PathBuf {
        self.repo.join(FILE)
    }

    fn input(&self, event: &str, session: &str) -> Input {
        Input {
            event: event.to_string(),
            session: session.to_string(),
            host: "claude".to_string(),
            cwd: self.cwd(),
            ..Default::default()
        }
    }

    /// The deny an `Edit` of `FILE` gets once its fence has been walked, or "" when it is allowed.
    fn edit(&mut self, old: &str, new: &str) -> Result<String, Box<dyn std::error::Error>> {
        let sigs = compute_file_fence_sigs(&*self.storage, FILE, Some(&self.repo), "user")?;
        self.global.session("edit").ledger.fenced_files = sigs;
        let mut inp = self.input("PreToolUse", "edit");
        inp.tool = "Edit".to_string();
        inp.file = FILE.to_string();
        inp.tool_input = json!({"file_path": FILE, "old_string": old, "new_string": new});
        let mut decision = HostDecision::default();
        pre_tool_decision(&mut self.global, &inp, &self.storage, &mut decision);
        Ok(decision.permission_reason.unwrap_or_default()) // SILENT-OK: an allowed call has no reason
    }
}

fn source(retries: u32, size: usize) -> String {
    const PAD: &str = "// padding\n";
    let mut text = format!("pub const MAX_RETRIES: u32 = {retries};\n");
    text.push_str(&PAD.repeat(size / PAD.len()));
    text
}

fn git(repo: &Path, args: &[&str]) -> Result<String, Box<dyn std::error::Error>> {
    let out = std::process::Command::new("git")
        .arg("-C")
        .arg(repo)
        .args(["-c", "user.name=t", "-c", "user.email=t@example.invalid"])
        .args(args)
        .output()?;
    if !out.status.success() {
        return Err(format!("git {args:?}: {}", String::from_utf8_lossy(&out.stderr)).into());
    }
    Ok(String::from_utf8(out.stdout)?.trim().to_string())
}

#[test]
fn an_edit_completing_a_rejected_fix_in_a_large_file_is_denied() -> TestResult {
    let mut f = Fixture::new()?;
    std::fs::write(f.file(), source(3, LARGE))?;
    let deny = f.edit("= 3;", "= 99;")?;
    assert!(
        deny.contains("OP-REJECTED-ALT") && deny.contains("MAX_RETRIES = 99"),
        "{deny:?}"
    );
    Ok(())
}

#[test]
fn a_rejected_fix_written_into_a_large_file_is_caught_after_the_call() -> TestResult {
    let mut f = Fixture::new()?;
    let cwd = f.cwd();
    std::fs::write(f.file(), source(3, LARGE))?;
    let ledger = &mut f.global.session("s").ledger;
    capture_effect_snapshots(ledger, &*f.storage, &cwd);
    std::fs::write(f.repo.join(FILE), source(99, LARGE))?;
    let alerts = verify_effect_snapshots(ledger, &*f.storage, &cwd, false);
    assert!(
        alerts
            .iter()
            .any(|a| a.contains("now contains a rejected value")),
        "{alerts:?}"
    );
    assert_eq!(ledger.rejected_disk_debts.len(), 1);
    Ok(())
}

#[test]
fn an_edit_of_a_file_too_large_to_check_is_denied() -> TestResult {
    let mut f = Fixture::new()?;
    std::fs::write(f.file(), source(3, TOO_LARGE))?;
    let deny = f.edit("= 3;", "= 4;")?;
    assert!(deny.contains("cannot be checked"), "{deny:?}");
    Ok(())
}

#[test]
fn a_change_to_a_file_too_large_to_check_holds_stop() -> TestResult {
    let mut f = Fixture::new()?;
    let cwd = f.cwd();
    std::fs::write(f.file(), source(3, TOO_LARGE))?;
    let ledger = &mut f.global.session("s").ledger;
    capture_effect_snapshots(ledger, &*f.storage, &cwd);
    std::fs::write(f.repo.join(FILE), source(4444, TOO_LARGE))?;
    let alerts = verify_effect_snapshots(ledger, &*f.storage, &cwd, false);
    assert!(
        alerts.iter().any(|a| a.contains("cannot be checked")),
        "{alerts:?}"
    );
    let stop = f.input("Stop", "s");
    let reasons = debts(&mut f.global, &stop, &f.storage, &ExternalProbes::default());
    assert!(
        reasons
            .iter()
            .any(|r| r.contains("OP-REJECTED-ALT-DEBT") && r.contains("cannot be checked")),
        "{reasons:?}"
    );
    Ok(())
}

#[test]
fn an_untracked_file_is_not_taken_to_have_come_from_git() -> TestResult {
    let mut f = Fixture::new()?;
    let cwd = f.cwd();
    git(&f.repo, &["init", "-q"])?;
    let tree = git(&f.repo, &["write-tree"])?;
    let commit = git(&f.repo, &["commit-tree", &tree, "-m", "empty"])?;
    git(&f.repo, &["update-ref", "HEAD", &commit])?;
    std::fs::write(f.file(), source(3, 0))?;
    let ledger = &mut f.global.session("s").ledger;
    capture_effect_snapshots(ledger, &*f.storage, &cwd);
    std::fs::write(f.repo.join(FILE), source(99, 0))?;
    let alerts = verify_effect_snapshots(ledger, &*f.storage, &cwd, false);
    assert!(
        alerts
            .iter()
            .any(|a| a.contains("now contains a rejected value")),
        "{alerts:?}"
    );
    Ok(())
}

#[test]
fn an_unreadable_record_is_an_error_not_a_shorter_protected_list() {
    let repo = RepoScope::new("");
    let ids = vec!["mem-unreadable".to_string()];
    let no_retired = super::super::rejected::decision_why_files_from(
        Err("retired read failed"),
        ids.clone(),
        |_| Ok(None),
        &repo,
    );
    assert!(
        no_retired
            .as_ref()
            .is_err_and(|why| why.contains("retired read failed")),
        "{no_retired:?}"
    );
    let no_record = super::super::rejected::decision_why_files_from(
        Ok(HashSet::new()),
        ids,
        |_| Err("record read failed"),
        &repo,
    );
    assert!(
        no_record
            .as_ref()
            .is_err_and(|why| why.contains("record read failed")),
        "{no_record:?}"
    );
}
