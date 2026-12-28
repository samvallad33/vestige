use super::*;

impl Fixture {
    /// `prove` on v1..v2 with `test` as the one-line test.
    pub(super) fn prove_with(&self, report: &Path, test: &str, extra: &[&str]) -> Ran {
        let mut args = self.prove_args(report);
        args.extend(["--test", test].map(str::to_string));
        args.extend(extra.iter().map(|arg| (*arg).to_string()));
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        vestige(&self.store, &args)
    }
}

#[test]
fn walk_verify_prove_survives_a_test_that_rewrites_tracked_files() {
    // The test edits two tracked files and leaves a file behind on every
    // run, the way a build that rewrites a lockfile does. One of the files
    // differs from commit to commit, so a checkout that is not forced
    // would refuse to move on.
    let fixture = fixture(&Plan::default());
    let report_path = fixture.path("report.json");
    let test = r##"echo "left by the test" >> notes.txt; echo "# built" >> calc.sh; echo artifact > built.out; out=$(sh calc.sh 2 3); echo "2+3=$out"; test "$out" = 5"##;
    let ran = fixture.prove_with(&report_path, test, &[]);
    assert!(ran.ok, "{}", ran.text());
    let report = read_json(&report_path);
    assert_eq!(
        report["first_bad_commit"],
        fixture.commits[BREAKING].as_str(),
        "{}",
        ran.text()
    );
    let phases = phases(&report);
    for phase in ["candidate", "parent", "bisect", "lines", "without", "undo"] {
        assert!(phases.contains(&phase), "no {phase} run in {phases:?}");
    }
    assert!(ran.stdout.contains("5 of 5 rungs hold"), "{}", ran.stdout);
    // What the test left behind is in no patch.
    let patch = std::fs::read_to_string(fixture.path("report.undo.patch")).unwrap();
    assert!(!patch.contains("left by the test"), "{patch}");
    assert!(!patch.contains("built"), "{patch}");
    assert!(fixture.check(&report_path).ok);
    fixture.assert_no_worktree_left();
    assert_eq!(git(&fixture.repo, NOW, &["status", "--porcelain"]), "");
}

#[test]
fn walk_verify_prove_takes_a_good_ref_that_is_not_an_ancestor() {
    let fixture = fixture(&Plan::default());
    let breaking = &fixture.commits[BREAKING];
    let report_path = fixture.path("report.json");
    let mut args = fixture.prove_args(&report_path);
    let good = args.iter().position(|arg| arg == "--good").unwrap();
    args[good + 1] = "side".to_string();
    args.extend(["--test", TEST, "--no-why"].map(str::to_string));
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let ran = vestige(&fixture.store, &args);
    assert!(ran.ok, "{}", ran.text());
    let report = read_json(&report_path);

    // It says what git bisect will do about it, and git bisect does it:
    // the merge base, c2, is tested before anything is bisected.
    assert!(
        ran.stdout
            .contains("side is not an ancestor of v2: git bisect tests their merge base first"),
        "{}",
        ran.stdout
    );
    assert_eq!(report["window_commits"], 10);
    let merge_base = probe_on(&report, &fixture.commits[2]);
    assert_eq!(merge_base["phase"], "bisect");
    assert_eq!(merge_base["verdict"], "good");
    // Leads that side already contains are outside the range.
    let outside = report["walk"]["dropped"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|row| row["why"] == "outside side..v2")
        .count();
    assert_eq!(outside, 3, "c0, c1 and c2: {}", report["walk"]["dropped"]);
    assert_eq!(report["first_bad_commit"], breaking.as_str());
    assert_eq!(
        rungs(&report),
        [("LEAD", true), ("BOUNDARY", true), ("CONFIRMED", true)]
            .map(|(name, holds)| (name.to_string(), holds))
    );
    assert!(fixture.check(&report_path).ok);
    fixture.assert_no_worktree_left();
}

/// A repository and a store whose only memory is a failure report that
/// shares nothing with any other memory: the walk has no lead to give.
pub(super) struct Bare {
    pub(super) dir: TempDir,
    pub(super) repo: PathBuf,
    pub(super) store: PathBuf,
    pub(super) failure: String,
}

impl Bare {
    pub(super) fn new() -> Self {
        let dir = TempDir::new().expect("temp dir");
        let repo = dir.path().join("repo");
        let store = dir.path().join("store");
        std::fs::create_dir_all(&repo).unwrap();
        git(&repo, NOW, &["init", "-q", "-b", "main"]);
        let failure = ingest(
            &store,
            "Failure report: the build went red and nobody knows since when",
            "failure,red-build",
        );
        Self {
            dir,
            repo,
            store,
            failure,
        }
    }

    pub(super) fn commit(&self, subject: &str) -> String {
        git(&self.repo, NOW, &["add", "-A"]);
        git(&self.repo, NOW, &["commit", "-q", "-m", subject]);
        git(&self.repo, NOW, &["rev-parse", "HEAD"])
    }

    pub(super) fn prove(&self, test: &str) -> (Ran, PathBuf) {
        let report = self.dir.path().join("report.json");
        let ran = vestige(
            &self.store,
            &[
                "prove",
                "--logged-write",
                &self.failure,
                "--repo",
                path_arg(&self.repo),
                "--good",
                "good",
                "--bad",
                "bad",
                "--test",
                test,
                "--reported-at",
                "2026-03-01T00:00:00Z",
                "--report",
                path_arg(&report),
            ],
        );
        (ran, report)
    }
}

#[test]
fn walk_verify_prove_handles_a_merge_as_the_first_bad_commit_with_no_leads() {
    // Two branches that each pass; together they fail. The merge is the
    // first bad commit.
    let bare = Bare::new();
    let write = |name: &str, text: &str| std::fs::write(bare.repo.join(name), text).unwrap();
    write("a.txt", "a\n");
    write("b.txt", "b\n");
    bare.commit("Base");
    git(&bare.repo, NOW, &["tag", "good"]);
    git(&bare.repo, NOW, &["checkout", "-q", "-b", "right"]);
    write("b.txt", "y\n");
    let right = bare.commit("Right: b becomes y");
    git(&bare.repo, NOW, &["checkout", "-q", "main"]);
    write("a.txt", "x\n");
    let left = bare.commit("Left: a becomes x");
    git(
        &bare.repo,
        NOW,
        &["merge", "-q", "--no-ff", "-m", "Merge right", "right"],
    );
    let merge = git(&bare.repo, NOW, &["rev-parse", "HEAD"]);
    git(&bare.repo, NOW, &["tag", "bad"]);

    let test = r#"if [ "$(cat a.txt)" = x ] && [ "$(cat b.txt)" = y ]; then echo "x meets y"; exit 1; fi; echo fine"#;
    let (ran, report_path) = bare.prove(test);
    assert!(ran.ok, "{}", ran.text());
    let report = read_json(&report_path);

    // No lead: the walk says so and git bisect over the whole range decides.
    assert_eq!(report["walk"]["reached"], 0);
    assert_eq!(report["protocol"]["candidates"], json!([]));
    assert!(
        ran.stdout
            .contains("The walk reaches 0 of them over recorded links."),
        "{}",
        ran.stdout
    );
    assert!(
        ran.stdout.contains(
            "The first bad commit is not among the leads; the full git bisect takes over."
        ),
        "{}",
        ran.stdout
    );
    assert_eq!(report["found_in_runs"], 0);
    assert_eq!(report["first_bad_commit"], merge.as_str(), "{}", ran.text());
    assert_eq!(probe_on(&report, &left)["verdict"], "good");
    assert_eq!(probe_on(&report, &right)["verdict"], "good");

    // Its changes are read against its first parent: one change, b.txt.
    assert!(
        ran.stdout.contains(&format!(
            "{} is a merge: its changes are read against its first parent {}",
            &merge[..10],
            &left[..10]
        )),
        "{}",
        ran.stdout
    );
    let why = &report["why"];
    assert_eq!(why["changes_in_commit"], 1);
    assert_eq!(why["minimal_failing_changes"][0]["file"], "b.txt");
    assert_eq!(why["commit_without_minimal"], Value::Null);
    // Undone the same way: back to the first parent's side.
    assert_eq!(why["undo_how"], "whole commit");
    assert_eq!(why["undo_on_bad"], "good");
    let patch = std::fs::read_to_string(bare.dir.path().join("report.undo.patch")).unwrap();
    assert!(patch.contains("-y\n+b\n"), "{patch}");
    assert!(!patch.contains("a.txt"), "{patch}");

    assert_eq!(
        rungs(&report),
        [
            ("LEAD", false),
            ("BOUNDARY", true),
            ("CONFIRMED", true),
            ("ISOLATED", true),
            ("REVERSED", true),
        ]
        .map(|(name, holds)| (name.to_string(), holds))
    );
    assert_eq!(
        rung(&report, "ISOLATED")["statement"],
        "the commit is one change, and the commit before it passes"
    );
    assert_eq!(
        rung(&report, "ISOLATED")["proof"],
        rung(&report, "BOUNDARY")["proof"]
    );

    // The check wants both parents of a merge recorded good.
    let checked = vestige(&bare.store, &["prove", "--check", path_arg(&report_path)]);
    assert!(checked.ok, "{}", checked.text());
    assert_eq!(
        checked.stdout.matches(": recorded verdict good").count(),
        3,
        "two parents and the undo: {}",
        checked.stdout
    );
    assert!(
        checked
            .stdout
            .contains("the commit is a single change, covered by the parent run"),
        "{}",
        checked.stdout
    );
    assert_eq!(
        git(&bare.repo, NOW, &["worktree", "list"]).lines().count(),
        1
    );
}

#[test]
fn walk_verify_prove_handles_a_root_commit_as_the_first_bad_commit() {
    // A second history with its own root is merged in, and that root
    // brings the file the test trips over.
    let bare = Bare::new();
    std::fs::write(bare.repo.join("ok.txt"), "ok\n").unwrap();
    bare.commit("Base");
    git(&bare.repo, NOW, &["tag", "good"]);
    git(&bare.repo, NOW, &["checkout", "-q", "--orphan", "other"]);
    git(&bare.repo, NOW, &["rm", "-q", "-rf", "."]);
    std::fs::write(bare.repo.join("poison.txt"), "poison\n").unwrap();
    let root = bare.commit("Other history: add poison");
    git(&bare.repo, NOW, &["checkout", "-q", "main"]);
    git(
        &bare.repo,
        NOW,
        &[
            "merge",
            "-q",
            "--no-ff",
            "--allow-unrelated-histories",
            "-m",
            "Merge other",
            "other",
        ],
    );
    git(&bare.repo, NOW, &["tag", "bad"]);

    let (ran, report_path) =
        bare.prove(r"if [ -e poison.txt ]; then echo poisoned; exit 1; fi; echo clean");
    assert!(ran.ok, "{}", ran.text());
    let report = read_json(&report_path);
    assert_eq!(report["first_bad_commit"], root.as_str(), "{}", ran.text());
    assert_eq!(report["window_commits"], 2);
    assert!(
        ran.stdout.contains(&format!(
            "{} is a root commit: it has no parent to apply its changes to, so the search inside it is skipped",
            &root[..10]
        )),
        "{}",
        ran.stdout
    );
    let why = &report["why"];
    assert_eq!(why["changes_in_commit"], 0);
    assert_eq!(why["minimal_failing_changes"], json!([]));
    // It can still be undone on the bad ref, and that is tested.
    assert_eq!(why["undo_how"], "whole commit");
    assert_eq!(why["undo_on_bad"], "good");
    assert_eq!(
        rungs(&report),
        [
            ("LEAD", false),
            ("BOUNDARY", false),
            ("CONFIRMED", true),
            ("ISOLATED", false),
            ("REVERSED", true),
        ]
        .map(|(name, holds)| (name.to_string(), holds))
    );
    assert_eq!(
        rung(&report, "ISOLATED")["statement"],
        "a root commit has no parent to apply its changes to, so they were not searched"
    );
    let checked = vestige(&bare.store, &["prove", "--check", path_arg(&report_path)]);
    assert!(checked.ok, "{}", checked.text());
    assert!(
        checked
            .stdout
            .contains("the commit's changes were not searched"),
        "{}",
        checked.stdout
    );
    assert_eq!(
        git(&bare.repo, NOW, &["worktree", "list"]).lines().count(),
        1
    );
}

#[cfg(unix)]
#[test]
fn walk_verify_prove_runs_none_of_the_repositorys_hooks() {
    // A worktree shares its repository's hooks, so every checkout prove and
    // `git bisect` make would fire the user's post-checkout hook (husky,
    // dependency installs, anything). prove must not run them: the user's
    // checkout is never touched, and neither is anything their hooks touch.
    use std::os::unix::fs::PermissionsExt;
    let fixture = fixture(&Plan::default());
    let marker = fixture.path("hook-ran");
    let hooks = fixture.repo.join(".git/hooks");
    std::fs::create_dir_all(&hooks).unwrap();
    for name in [
        "post-checkout",
        "post-commit",
        "pre-commit",
        "post-merge",
        "post-rewrite",
    ] {
        let hook = hooks.join(name);
        std::fs::write(
            &hook,
            format!("#!/bin/sh\necho {name} >> '{}'\n", marker.display()),
        )
        .unwrap();
        std::fs::set_permissions(&hook, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let report_path = fixture.path("report.json");
    let ran = fixture.prove(&report_path, &[]);
    assert!(ran.ok, "{}", ran.text());
    assert!(
        !marker.exists(),
        "prove ran the repository's hooks: {}",
        std::fs::read_to_string(&marker).unwrap_or_default()
    );
    assert_eq!(
        read_json(&report_path)["first_bad_commit"],
        fixture.commits[BREAKING].as_str()
    );
    fixture.assert_no_worktree_left();
}
