use super::*;

type TestResult = Result<(), Box<dyn std::error::Error>>;

/// The `git-root:` value `fossilize` writes for a repo.
fn git_root_tag(repo: &Path) -> Result<String, std::io::Error> {
    let full = std::fs::canonicalize(repo)?
        .to_string_lossy()
        .replace('\\', "/");
    Ok(format!(
        "git-root:{}",
        full.strip_prefix("//?/").unwrap_or(&full)
    ))
}

/// A session standing in a scratch folder that has edited `src/lib.rs` in the repo
/// `edited` by full path. The repo `other` holds a file of the same name.
struct Bench {
    td: tempfile::TempDir,
    g: Global,
    storage: Arc<Storage>,
    cwd: String,
}

const SESSION: &str = "sess-scratch-cwd";

impl Bench {
    fn new() -> Result<Self, Box<dyn std::error::Error>> {
        let td = tempfile::tempdir()?;
        let scratch = td.path().join("scratch");
        std::fs::create_dir_all(&scratch)?;
        for repo in ["edited", "other"] {
            std::fs::create_dir_all(td.path().join(repo).join(".git"))?;
            std::fs::create_dir_all(td.path().join(repo).join("src"))?;
            std::fs::write(td.path().join(repo).join("src/lib.rs"), "pub fn x() {}\n")?;
        }
        let cwd = scratch.to_string_lossy().to_string();
        assert!(find_git_root_for(&cwd).is_none(), "cwd must not be a repo");
        let storage = crate::strata_memory::open(td.path().join("store"))?;
        let g = Global {
            dir: td.path().join("store/reflex"),
            p: Persisted::default(),
            sessions: HashMap::new(),
            in_flight: Vec::new(),
            dirty: false,
            last_persist: 0,
            last_heartbeat: 0,
            bg_running: false,
        };
        let mut bench = Self {
            td,
            g,
            storage,
            cwd,
        };
        let file = bench.path("edited/src/lib.rs");
        bench.post_tool("Edit", json!({ "file_path": file }), Value::Null);
        assert_eq!(
            bench.g.session(SESSION).ledger.edited,
            vec!["src/lib.rs".to_string()]
        );
        Ok(bench)
    }

    fn path(&self, rel: &str) -> String {
        self.td.path().join(rel).to_string_lossy().to_string()
    }

    fn post_tool(&mut self, tool: &str, tool_input: Value, tool_response: Value) {
        let input = Input {
            event: "PostToolUse".to_string(),
            session: SESSION.to_string(),
            host: "claude".to_string(),
            tool: tool.to_string(),
            cwd: self.cwd.clone(),
            file: v_str(&tool_input, &["file_path"])
                .unwrap_or_default()
                .to_string(),
            tool_input,
            tool_response,
            ..Default::default()
        };
        let _ = observe(
            &mut self.g,
            &input,
            &self.storage,
            &ExternalProbes::default(),
        );
    }

    /// Whether a `fossilize` call alone, with nothing in the store, marks the edit saved.
    fn remember_marks_saved(&mut self, tool_input: Value) -> bool {
        self.post_tool(
            "mcp__vestige__fossilize",
            tool_input,
            json!({ "nodeId": "mem-0000000000000099" }),
        );
        !self.g.session(SESSION).ledger.saved.is_empty()
    }
}

/// Saves one memory for the file, tagged for `memory_repo` if one is given, stops, and
/// returns what Stop said.
fn stop_from_scratch_folder(
    memory_repo: Option<&str>,
) -> Result<Option<String>, Box<dyn std::error::Error>> {
    let mut bench = Bench::new()?;
    let mut tags = vec!["file:src/lib.rs".to_string()];
    if let Some(repo) = memory_repo {
        tags.push(git_root_tag(&bench.td.path().join(repo))?);
    }
    bench.storage.ingest(vestige_core::IngestInput {
        content: "src/lib.rs:1 x stays public.".to_string(),
        node_type: "decision".to_string(),
        tags,
        ..Default::default()
    })?;
    let stop = Input {
        event: "Stop".to_string(),
        session: SESSION.to_string(),
        host: "claude".to_string(),
        cwd: bench.cwd.clone(),
        ..Default::default()
    };
    let decision = decide(
        &mut bench.g,
        &stop,
        &bench.storage,
        "",
        &ExternalProbes::default(),
    );
    Ok(decision.block_reason)
}

#[test]
fn memory_for_the_edited_repo_settles_the_edit_from_a_scratch_cwd() -> TestResult {
    let reason = stop_from_scratch_folder(Some("edited"))?;
    assert!(reason.is_none(), "Stop must not block: {reason:?}");
    Ok(())
}

#[test]
fn memory_for_another_repo_does_not_settle_the_edit() -> TestResult {
    let reason = stop_from_scratch_folder(Some("other"))?.unwrap_or_default();
    assert!(reason.contains("UNSAVED-EDITS"), "{reason}");
    assert!(
        reason.contains("/edited\""),
        "the suggested repo_path must be the edited repo: {reason}"
    );
    Ok(())
}

#[test]
fn memory_naming_no_repo_does_not_settle_the_edit() -> TestResult {
    let reason = stop_from_scratch_folder(None)?.unwrap_or_default();
    assert!(reason.contains("UNSAVED-EDITS"), "{reason}");
    Ok(())
}

#[test]
fn a_remember_call_for_another_repo_path_leaves_the_edit_owed() -> TestResult {
    let mut bench = Bench::new()?;
    let (edited, other) = (bench.path("edited"), bench.path("other"));
    let file = bench.path("edited/src/lib.rs");
    assert!(!bench.remember_marks_saved(json!({
        "action": "save", "repo_path": other, "files": ["src/lib.rs"]
    })));
    assert!(!bench.remember_marks_saved(json!({
        "action": "save", "repo_path": other, "files": [file]
    })));
    // The same call anchored to the edited repo pays, so the refusals above were judged.
    assert!(bench.remember_marks_saved(json!({
        "action": "save", "repo_path": edited, "files": ["src/lib.rs"]
    })));
    Ok(())
}

#[test]
fn a_remember_call_naming_another_repos_file_leaves_the_edit_owed() -> TestResult {
    let mut bench = Bench::new()?;
    let other = bench.path("other/src/lib.rs");
    let edited = bench.path("edited/src/lib.rs");
    assert!(!bench.remember_marks_saved(json!({ "action": "save", "files": [other] })));
    assert!(bench.remember_marks_saved(json!({ "action": "save", "files": [edited] })));
    Ok(())
}

#[test]
fn an_edit_with_no_recorded_repo_is_judged_by_the_cwd() -> TestResult {
    let mut bench = Bench::new()?;
    let (edited, other) = (bench.path("edited"), bench.path("other"));
    // A ledger saved before repos were recorded.
    bench.g.session(SESSION).ledger.edited_roots.clear();
    let for_other = json!({ "action": "save", "repo_path": other, "files": ["src/lib.rs"] });
    let for_edited = json!({ "action": "save", "repo_path": edited, "files": ["src/lib.rs"] });
    // A scratch cwd is neither repo, so neither call pays.
    assert!(!bench.remember_marks_saved(for_other.clone()));
    assert!(!bench.remember_marks_saved(for_edited.clone()));
    bench.cwd = edited;
    assert!(!bench.remember_marks_saved(for_other));
    assert!(bench.remember_marks_saved(for_edited));
    Ok(())
}
