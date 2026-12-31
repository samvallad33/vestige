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

#[test]
fn remote_url_normalization_handles_uppercase_ipv6_query_and_rejects_local() {
    assert_eq!(
        normalize_git_remote_url("HTTPS://GitHub.com/Org/Repo.GIT?ref=main#top"),
        Some((
            "github.com/org/repo".to_string(),
            Some("github.com/org".to_string())
        ))
    );
    assert_eq!(
        normalize_git_remote_url("ssh://git@[2001:db8::1]:2222/org/repo.git"),
        Some((
            "[2001:db8::1]/org/repo".to_string(),
            Some("[2001:db8::1]/org".to_string())
        ))
    );
    assert_eq!(
        normalize_git_remote_url("https://[::1]/org/repo.git"),
        Some(("[::1]/org/repo".to_string(), Some("[::1]/org".to_string())))
    );
    assert_eq!(
        normalize_git_remote_url("https://user:p@ss@github.com/org/repo@v2.git"),
        Some((
            "github.com/org/repo@v2".to_string(),
            Some("github.com/org".to_string())
        ))
    );
    for local in [
        "file:///home/alice/repos/payments.git",
        "FILE:///C:/repos/payments.git",
        "/srv/git/payments.git",
        "../sibling-repo.git",
        "./local-repo.git",
    ] {
        assert_eq!(normalize_git_remote_url(local), None, "local={local}");
    }
}

#[test]
fn relative_gitdir_worktree_resolves_parent_origin() {
    let td = tempfile::tempdir().expect("tempdir");
    let main_repo = td.path().join("main");
    let wt_repo = td.path().join("wt1");
    std::fs::create_dir_all(main_repo.join(".git").join("worktrees").join("wt1")).expect("git");
    std::fs::write(
        main_repo.join(".git").join("config"),
        "[remote \"origin\"]\n\turl = https://github.com/samvallad33/payments.git\n",
    )
    .expect("cfg");
    std::fs::create_dir_all(&wt_repo).expect("wt");
    std::fs::write(wt_repo.join(".git"), "gitdir: ../main/.git/worktrees/wt1\n").expect("dotgit");
    let scope = RepoScope::new(&wt_repo.to_string_lossy());
    assert_eq!(
        scope.canonical_repo(),
        Some("github.com/samvallad33/payments")
    );
    assert_eq!(scope.canonical_org(), Some("github.com/samvallad33"));
}

#[test]
fn failure_rsb_and_causal_walk_stay_inside_their_own_repo() -> TestResult {
    let mut b = Bench::new()?;
    let api_id = b.save(
        "api",
        "API checkout failure lesson",
        &["file:src/checkout.js"],
    )?;
    let web_id = b.save(
        "web",
        "Web checkout failure lesson",
        &["file:src/checkout.js"],
    )?;
    let api_cwd = b.path("api");
    let causes = collect_rsb_cause_ids(
        &b.storage,
        "src/checkout.js",
        "npm test",
        "Error in src/checkout.js:12",
        &api_cwd,
        &["src/checkout.js".to_string()],
        25,
    );
    assert!(causes.contains(&api_id), "api cause missing: {causes:?}");
    assert!(!causes.contains(&web_id), "web cause leaked: {causes:?}");

    let mut inp = Input::default();
    inp.session = "s-fail".to_string();
    inp.agent = "main".to_string();
    inp.cwd = api_cwd;
    inp.file = "src/checkout.js".to_string();
    inp.command = "npm test".to_string();
    inp.error = "Error in src/checkout.js:12".to_string();
    let lines = failure_causal_walk_lines(&mut b.g, &inp, &b.storage);
    assert!(
        lines.iter().all(|l| !l.contains(&web_id)),
        "web note leaked into failure walk: {lines:?}"
    );
    Ok(())
}

#[test]
fn normalizes_https_ssh_and_scp_git_remotes_to_canonical_repo_and_org() {
    let cases = [
        "https://github.com/SamVallad33/payment-clearinghouse.git",
        "git@github.com:samvallad33/payment-clearinghouse.git",
        "ssh://git@github.com/samvallad33/payment-clearinghouse",
        "https://token@github.com/samvallad33/payment-clearinghouse/",
    ];
    for url in cases {
        let parsed = normalize_git_remote_url(url);
        assert_eq!(
            parsed,
            Some((
                "github.com/samvallad33/payment-clearinghouse".to_string(),
                Some("github.com/samvallad33".to_string()),
            )),
            "url={url}"
        );
    }
}

#[test]
fn canonical_repo_matches_across_different_clones_and_isolates_other_repos() {
    let td1 = tempfile::tempdir().expect("tempdir 1");
    let td2 = tempfile::tempdir().expect("tempdir 2");
    let td_other = tempfile::tempdir().expect("tempdir other");

    std::fs::create_dir_all(td1.path().join(".git")).expect("git1");
    std::fs::write(
        td1.path().join(".git").join("config"),
        r#"[remote "origin"]
	url = git@github.com:samvallad33/payments.git
"#,
    )
    .expect("cfg1");

    std::fs::create_dir_all(td2.path().join(".git")).expect("git2");
    std::fs::write(
        td2.path().join(".git").join("config"),
        r#"[remote "origin"]
	url = https://github.com/samvallad33/payments.git
"#,
    )
    .expect("cfg2");

    std::fs::create_dir_all(td_other.path().join(".git")).expect("git other");
    std::fs::write(
        td_other.path().join(".git").join("config"),
        r#"[remote "origin"]
	url = https://github.com/samvallad33/storefront.git
"#,
    )
    .expect("cfg other");

    let scope_clone2 = RepoScope::new(&td2.path().to_string_lossy());
    let scope_other = RepoScope::new(&td_other.path().to_string_lossy());

    let record_tags = vec![
        format!("git-root:{}", td1.path().to_string_lossy()),
        "repo:github.com/samvallad33/payments".to_string(),
        "org:github.com/samvallad33".to_string(),
    ];
    assert!(
        scope_clone2.matches(&record_tags),
        "second clone with matching canonical remote must match"
    );
    assert!(
        !scope_other.matches(&record_tags),
        "different repo in same org must not inherit repo-scoped locks"
    );

    let org_tags = vec![
        "scope:org:github.com/samvallad33".to_string(),
        "repo:github.com/samvallad33/payments".to_string(),
    ];
    assert!(
        scope_other.matches(&org_tags),
        "explicit scope:org tag must match sibling repos in same org"
    );

    let global_tags = vec![
        "scope:user".to_string(),
        "repo:github.com/other/unrelated".to_string(),
    ];
    assert!(scope_other.matches(&global_tags));
}

#[test]
fn extracts_api_contract_tags_without_static_assets() {
    let tags = extract_contract_tags(
        "POST /api/fx/settle?dry=1 calls /v1/checkout and ignores /api/bundle.js",
    );
    assert_eq!(
        tags,
        vec![
            "contract:/api/fx/settle".to_string(),
            "contract:/v1/checkout".to_string(),
        ]
    );
}
