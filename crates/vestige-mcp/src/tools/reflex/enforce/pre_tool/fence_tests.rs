use super::*;

type TestResult = Result<(), Box<dyn std::error::Error>>;

const SESSION: &str = "s-cross-repo";
const ROUTE: &str = "contract:/api/fx/settle";

/// The checkouts that share one store: two repos of one org, one of another org, and one with no
/// `origin`.
const REPOS: [(&str, &str); 4] = [
    ("api", "git@github.com:acme/api.git"),
    ("web", "https://github.com/acme/web.git"),
    ("partner", "https://github.com/globex/web.git"),
    ("local", ""),
];

struct Bench {
    td: tempfile::TempDir,
    g: Global,
    storage: Arc<Storage>,
}

impl Bench {
    fn new() -> Result<Self, Box<dyn std::error::Error>> {
        let td = tempfile::tempdir()?;
        for (name, origin) in REPOS {
            let repo = td.path().join(name);
            std::fs::create_dir_all(repo.join(".git"))?;
            std::fs::create_dir_all(repo.join("src"))?;
            std::fs::write(repo.join("src/lib.rs"), "pub fn x() {}\n")?;
            if !origin.is_empty() {
                std::fs::write(
                    repo.join(".git").join("config"),
                    format!("[remote \"origin\"]\n\turl = {origin}\n"),
                )?;
            }
        }
        let storage = crate::strata_memory::open(td.path().join("store"))?;
        let g = Global {
            dir: td.path().join("store").join("reflex"),
            p: Persisted::default(),
            sessions: HashMap::new(),
            in_flight: Vec::new(),
            dirty: false,
            last_persist: 0,
            last_heartbeat: 0,
            bg_running: false,
        };
        Ok(Self { td, g, storage })
    }

    fn path(&self, rel: &str) -> String {
        self.td.path().join(rel).to_string_lossy().to_string()
    }

    /// Saves a decision with the repo tags `fossilize` adds for that checkout.
    fn save(
        &self,
        repo: &str,
        content: &str,
        extra_tags: &[&str],
    ) -> Result<String, Box<dyn std::error::Error>> {
        let scope = RepoScope::new(&self.path(repo));
        let mut tags = vec![format!("git-root:{}", scope.root_key())];
        tags.extend(scope.canonical_repo().map(|r| format!("repo:{r}")));
        tags.extend(scope.canonical_org().map(|o| format!("org:{o}")));
        tags.extend(extra_tags.iter().map(|t| (*t).to_string()));
        let node = self.storage.ingest(vestige_core::IngestInput {
            content: content.to_string(),
            node_type: "decision".to_string(),
            tags,
            ..Default::default()
        })?;
        Ok(node.id)
    }

    /// Records that `memory` is derived from `cause`.
    fn derive(&self, memory: &str, cause: &str) -> TestResult {
        let now = Utc::now();
        self.storage
            .save_connection(&vestige_core::ConnectionRecord {
                source_id: memory.to_string(),
                target_id: cause.to_string(),
                strength: 0.9,
                link_type: "derived_from".to_string(),
                created_at: now,
                last_activated: now,
                activation_count: 1,
            })?;
        Ok(())
    }

    /// What Vestige adds to one tool call made by a session standing in `repo`.
    fn hints(
        &mut self,
        repo: &str,
        tool: &str,
        file: &str,
        command: &str,
        tool_input: Value,
    ) -> Vec<String> {
        let inp = Input {
            event: "PreToolUse".to_string(),
            session: SESSION.to_string(),
            host: "claude-code".to_string(),
            tool: tool.to_string(),
            file: file.to_string(),
            command: command.to_string(),
            cwd: self.path(repo),
            tool_input,
            ..Input::default()
        };
        let mut d = HostDecision::default();
        attach_kernel_auto_walk(&mut self.g, &inp, &self.storage, &mut d);
        d.rewrite_notes
    }

    /// The hints for writing a new file that calls the route by its full URL.
    fn hints_for_new_caller(&mut self, repo: &str) -> Vec<String> {
        let body = r#"await fetch("http://localhost:4173/api/fx/settle", { method: "POST" });"#;
        self.hints(
            repo,
            "Write",
            "src/caller.ts",
            "",
            json!({ "file_path": "src/caller.ts", "content": body }),
        )
    }
}

fn no_hints() -> Vec<String> {
    Vec::new()
}

#[test]
fn auto_walk_shows_only_the_history_of_the_files_own_repo() -> TestResult {
    let mut bench = Bench::new()?;
    // `web` is saved last, so its memory is the newest one tagged `file:src/lib.rs`.
    for repo in ["api", "web"] {
        let cause = bench.save(repo, &format!("{repo} root cause"), &["file:src/db.rs"])?;
        let fix = bench.save(repo, &format!("{repo} decision"), &["file:src/lib.rs"])?;
        bench.derive(&fix, &cause)?;
    }
    for (repo, other) in [("api", "web"), ("web", "api")] {
        let notes = bench.hints(repo, "Read", "src/lib.rs", "", json!({}));
        assert_eq!(notes.len(), 1, "{notes:?}");
        let note = notes.concat();
        assert!(note.contains(&format!("{repo} root cause")), "{note}");
        assert!(!note.contains(other), "{other} leaked into {repo}: {note}");
    }
    assert_eq!(
        bench.hints("local", "Read", "src/lib.rs", "", json!({})),
        no_hints(),
        "a repo with no memory of the file gets no hint"
    );
    Ok(())
}

#[test]
fn auto_walk_leaves_out_a_cause_that_sits_in_another_repo() -> TestResult {
    let mut bench = Bench::new()?;
    let cause = bench.save("web", "web root cause", &["file:src/net.rs"])?;
    let fix = bench.save("api", "api decision", &["file:src/lib.rs"])?;
    bench.derive(&fix, &cause)?;
    let notes = bench.hints("api", "Read", "src/lib.rs", "", json!({}));
    assert_eq!(notes.len(), 1, "{notes:?}");
    let note = notes.concat();
    assert!(note.contains("api decision"), "{note}");
    assert!(!note.contains("web root cause"), "{note}");
    Ok(())
}

#[test]
fn a_file_is_judged_by_its_own_repo_not_by_where_the_session_stands() -> TestResult {
    let mut bench = Bench::new()?;
    bench.save("api", "api decision", &["file:src/lib.rs"])?;
    bench.save("web", "web decision", &["file:src/lib.rs"])?;

    let web_file = bench.path("web/src/lib.rs");
    let note = bench
        .hints("api", "Read", &web_file, "", json!({}))
        .concat();
    assert!(note.contains("web decision"), "{note}");
    assert!(!note.contains("api decision"), "{note}");

    // The same file by its full and its relative path is one target.
    let api_file = bench.path("api/src/lib.rs");
    let notes = bench.hints(
        "api",
        "Edit",
        &api_file,
        "",
        json!({ "file_path": "src/lib.rs" }),
    );
    assert_eq!(notes.len(), 1, "{notes:?}");
    assert!(notes.concat().contains("api decision"), "{notes:?}");
    Ok(())
}

#[test]
fn contract_hints_show_the_newest_two_live_notes() -> TestResult {
    let mut bench = Bench::new()?;
    let mut ids = Vec::new();
    for version in 1..=4 {
        ids.push(bench.save("api", &format!("settle v{version}"), &[ROUTE])?);
    }
    bench.storage.suppress_memory(&ids[3])?;
    let (v3, v2) = (&ids[2], &ids[1]);
    assert_eq!(
        bench.hints_for_new_caller("web"),
        [format!(
            "Vestige Cross-Repo Contract [{ROUTE}]: {v3} [github.com/acme/api]: settle v3 | {v2} [github.com/acme/api]: settle v2"
        )]
    );
    Ok(())
}

#[test]
fn commit_receipts_do_not_push_a_decision_out_of_a_contract_hint() -> TestResult {
    let mut bench = Bench::new()?;
    let decision = bench.save("api", "settle takes integer cents", &[ROUTE])?;
    for n in 1..=3 {
        bench.save(
            "api",
            &format!("COMMIT RECEIPT {n}"),
            &[
                ROUTE,
                crate::commit_receipt::RECEIPT_TAG,
                crate::commit_receipt::AUTO_TAG,
            ],
        )?;
    }
    assert_eq!(
        bench.hints_for_new_caller("web"),
        [format!(
            "Vestige Cross-Repo Contract [{ROUTE}]: {decision} [github.com/acme/api]: settle takes integer cents"
        )]
    );
    Ok(())
}

#[test]
fn contracts_cross_repos_only_when_both_name_the_same_org() -> TestResult {
    let mut bench = Bench::new()?;
    bench.save("api", "settle takes integer cents", &[ROUTE])?;
    let from_api = bench.hints_for_new_caller("web");
    assert_eq!(from_api.len(), 1, "a sibling repo sees it: {from_api:?}");
    for (repo, why) in [
        ("partner", "another org"),
        ("local", "no origin, so no known org"),
        ("api", "its own repo"),
    ] {
        assert_eq!(bench.hints_for_new_caller(repo), no_hints(), "{why}");
    }

    // The other way round: a note whose own org is unknown or different stays home.
    bench.save("local", "settle from a folder with no origin", &[ROUTE])?;
    bench.save("partner", "settle from another org", &[ROUTE])?;
    assert_eq!(bench.hints_for_new_caller("web"), from_api);
    Ok(())
}

#[test]
fn contract_hints_reach_commands_and_every_way_of_writing_a_file() -> TestResult {
    let mut bench = Bench::new()?;
    bench.save("api", "settle takes integer cents", &[ROUTE])?;
    let expected = bench.hints_for_new_caller("web");
    assert_eq!(expected.len(), 1, "{expected:?}");

    // A command names a route but no file.
    assert_eq!(
        bench.hints(
            "web",
            "Bash",
            "",
            "curl -s http://localhost:4173/api/fx/settle",
            json!({}),
        ),
        expected
    );
    for tool_input in [
        json!({ "new_string": "get('/api/fx/settle')" }),
        json!({ "edits": [{ "new_string": "get('/api/fx/settle')" }] }),
        json!({ "CodeContent": "get('/api/fx/settle')" }),
        json!({ "ReplacementContent": "get('/api/fx/settle')" }),
        json!({ "ReplacementChunks": [{ "ReplacementContent": "get('/api/fx/settle')" }] }),
    ] {
        assert_eq!(
            bench.hints("web", "Edit", "src/caller.ts", "", tool_input.clone()),
            expected,
            "{tool_input}"
        );
    }
    // Text that is being removed is not a use of the route.
    assert_eq!(
        bench.hints(
            "web",
            "Edit",
            "src/caller.ts",
            "",
            json!({ "old_string": "get('/api/fx/settle')", "new_string": "" }),
        ),
        no_hints()
    );
    Ok(())
}
