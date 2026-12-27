use super::*;

#[test]
fn walk_verify_prove_lets_bisect_decide_when_the_walk_missed_the_commit() {
    // Nobody ever recorded the breaking commit: it has no memory.
    let fixture = fixture(&Plan {
        remembered: (0..=12).filter(|index| *index != BREAKING).collect(),
        ..Plan::default()
    });
    let breaking = &fixture.commits[BREAKING];
    let report_path = fixture.path("report.json");
    let ran = fixture.prove(&report_path, &["--no-why"]);
    assert!(ran.ok, "{}", ran.text());
    let report = read_json(&report_path);

    let candidates = report["walk"]["candidates"].as_array().unwrap();
    assert!(
        candidates
            .iter()
            .all(|lead| lead["commit"] != breaking.as_str()),
        "{candidates:?}"
    );
    // One link away the earliest failing lead's parent fails too, so the
    // leads two links away are added; they do not hold the boundary either.
    assert!(
        ran.stdout.contains("leads within 1 link of the report: 2"),
        "{}",
        ran.stdout
    );
    assert!(
        ran.stdout.contains("leads within 2 links of the report: 8"),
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
    assert!(
        !ran.stdout.contains("fails and its parent passes"),
        "{}",
        ran.stdout
    );

    // git bisect still names it; the card says the walk did not.
    assert_eq!(report["first_bad_commit"], breaking.as_str());
    assert_eq!(report["walk_lead_rank"], Value::Null);
    assert!(
        ran.stdout.contains(
            "The walk did not reach this commit. The tested result stands; the walk missed it."
        ),
        "{}",
        ran.stdout
    );
    assert!(!ran.stdout.contains("Found in "), "{}", ran.stdout);
    assert_eq!(
        rungs(&report),
        [("LEAD", false), ("BOUNDARY", true), ("CONFIRMED", true)]
            .map(|(name, holds)| (name.to_string(), holds))
    );
    assert_eq!(rung(&report, "LEAD")["proof"], "the walk did not reach it");
    assert!(ran.stdout.contains("2 of 3 rungs hold"), "{}", ran.stdout);
    assert_eq!(probe_on(&report, breaking)["verdict"], "bad");
    assert_eq!(
        probe_on(&report, &fixture.commits[BREAKING - 1])["verdict"],
        "good"
    );
    assert_eq!(report["why"], Value::Null);
    let result = report["result_memory"].as_str().expect("a result memory");
    let storage = vestige_mcp::strata_memory::open(&fixture.store).expect("open the store");
    let node = storage.get_node(result).unwrap().expect("the result");
    assert!(
        node.content.contains("had not reached this commit"),
        "{}",
        node.content
    );
    assert!(
        node.content.ends_with("Lines not searched."),
        "{}",
        node.content
    );
    drop(storage);

    let checked = fixture.check(&report_path);
    assert!(checked.ok, "{}", checked.text());
    assert!(
        checked.stdout.contains("LEAD      no "),
        "{}",
        checked.stdout
    );
    fixture.assert_no_worktree_left();
}

#[test]
fn walk_verify_prove_says_when_the_recorded_verdicts_contradict_each_other() {
    // A bug that comes and goes: the test fails from c5, passes again
    // while extra.txt has exactly two lines (c9 to c11), and fails on v2.
    // The breaking commit has no memory, so step 4 tests later leads.
    let fixture = fixture(&Plan {
        remembered: (0..=12).filter(|index| *index != BREAKING).collect(),
        ..Plan::default()
    });
    let breaking = &fixture.commits[BREAKING];
    let report_path = fixture.path("report.json");
    let test = r#"out=$(sh calc.sh 2 3); two=$(printf 'extra\nmore'); if [ "$out" != 5 ] && [ "$(cat extra.txt 2>/dev/null)" != "$two" ]; then echo "2+3=$out"; exit 1; fi; echo fine"#;
    let ran = fixture.prove_with(&report_path, test, &["--no-why"]);
    assert!(ran.ok, "{}", ran.text());
    let report = read_json(&report_path);

    // git bisect arrives at the breaking commit, and a later lead that
    // was tested passes: the run says so instead of calling it confirmed.
    assert_eq!(
        report["first_bad_commit"],
        breaking.as_str(),
        "{}",
        ran.text()
    );
    let passing = probe_on(&report, &fixture.commits[10]);
    assert_eq!(passing["verdict"], "good");
    let contradiction = format!(
        "run {}: {} tested GOOD but contains the named commit",
        passing["n"],
        fixture.short(10)
    );
    let contradictions = report["contradictions"]
        .as_array()
        .expect("contradictions array");
    assert!(
        contradictions.contains(&json!(contradiction)),
        "expected {contradiction} in {contradictions:?}"
    );
    assert!(
        contradictions.iter().all(|entry| {
            entry
                .as_str()
                .is_some_and(|s| s.ends_with("tested GOOD but contains the named commit"))
        }),
        "unexpected contradiction entries: {contradictions:?}"
    );
    assert!(ran.stdout.contains(&contradiction), "{}", ran.stdout);
    assert!(
        ran.stdout.contains(
            "The recorded verdicts contradict each other, so this commit is NOT confirmed."
        ),
        "{}",
        ran.stdout
    );
    let confirmed = rung(&report, "CONFIRMED");
    assert_eq!(confirmed["holds"], false);
    let plural = if contradictions.len() == 1 {
        "verdict"
    } else {
        "verdicts"
    };
    assert_eq!(
        confirmed["statement"],
        format!(
            "git bisect names it, but {} recorded {} contradict it",
            contradictions.len(),
            plural
        )
    );
    // The boundary itself was tested and stands.
    assert_eq!(rung(&report, "BOUNDARY")["holds"], true);
    assert!(ran.stdout.contains("1 of 3 rungs hold"), "{}", ran.stdout);
    let checked = fixture.check(&report_path);
    assert!(checked.ok, "{}", checked.text());
    assert!(
        checked.stdout.contains("CONFIRMED no "),
        "{}",
        checked.stdout
    );
    assert!(
        checked
            .stdout
            .contains(&format!("contradiction, {contradiction}")),
        "{}",
        checked.stdout
    );
    fixture.assert_no_worktree_left();
}

#[test]
fn walk_verify_prove_widens_to_farther_leads_until_one_holds_the_boundary() {
    // The report names notes.txt. The commits that touched notes are one
    // link away; the breaking commit, which never touched it, is two.
    let fixture = fixture(&Plan {
        failure_names: "notes.txt",
        ..Plan::default()
    });
    let breaking = &fixture.commits[BREAKING];
    let report_path = fixture.path("report.json");
    let ran = fixture.prove(&report_path, &["--no-why"]);
    assert!(ran.ok, "{}", ran.text());
    let report = read_json(&report_path);

    let lead = report["walk"]["candidates"]
        .as_array()
        .unwrap()
        .iter()
        .find(|lead| lead["commit"] == breaking.as_str())
        .expect("the breaking commit is a lead");
    assert_eq!(lead["depth"], 2);
    let tier = |line: &str| {
        ran.stdout
            .find(line)
            .unwrap_or_else(|| panic!("no line {line:?} in {}", ran.stdout))
    };
    let first = tier("leads within 1 link of the report: ");
    let second = tier("leads within 2 links of the report: ");
    let boundary = tier(&format!(
        "{} fails and its parent passes.",
        fixture.short(BREAKING)
    ));
    assert!(first < second && second < boundary, "{}", ran.stdout);

    assert_eq!(report["first_bad_commit"], breaking.as_str());
    assert_eq!(report["walk_lead_rank"], lead["rank"]);
    assert_eq!(
        rungs(&report),
        [("LEAD", true), ("BOUNDARY", true), ("CONFIRMED", true)]
            .map(|(name, holds)| (name.to_string(), holds))
    );
    // Runs made for the first tier are reused in the second, not repeated.
    let probes = report["probes"].as_array().unwrap();
    let mut seen: Vec<&str> = probes
        .iter()
        .map(|probe| probe["commit"].as_str().unwrap())
        .collect();
    seen.sort_unstable();
    seen.dedup();
    assert_eq!(seen.len(), probes.len(), "a commit was tested twice");
    assert_eq!(
        report["found_in_runs"].as_u64().unwrap() as usize,
        probes
            .iter()
            .filter(|probe| probe["phase"] == "candidate" || probe["phase"] == "parent")
            .count()
    );
    assert!(fixture.check(&report_path).ok);
}

#[test]
fn walk_verify_prove_caps_the_runs_on_leads_not_the_leads() {
    let fixture = fixture(&Plan::default());
    let breaking = &fixture.commits[BREAKING];

    // Three runs are enough for the three closest leads and the parent,
    // though seven more leads are on record: none of them is cut off, and
    // the breaking commit is not one of the newest three.
    let enough = fixture.path("enough.json");
    let ran = fixture.prove(&enough, &["--no-why", "--max-candidates", "3"]);
    assert!(ran.ok, "{}", ran.text());
    let report = read_json(&enough);
    assert_eq!(report["protocol"]["max_candidates"], 3);
    assert_eq!(report["walk"]["kept"], 10);
    assert_eq!(report["found_in_runs"], 3);
    assert!(
        ran.stdout.contains("fails and its parent passes."),
        "{}",
        ran.stdout
    );
    assert!(!ran.stdout.contains("the cap of"), "{}", ran.stdout);
    assert_eq!(report["first_bad_commit"], breaking.as_str());

    // With two, the cap is reached before the parent is tested. It says
    // so, and git bisect names the commit all the same.
    let capped = fixture.path("capped.json");
    let ran = fixture.prove(&capped, &["--no-why", "--max-candidates", "2"]);
    assert!(ran.ok, "{}", ran.text());
    let report = read_json(&capped);
    assert!(
        ran.stdout
            .contains("the cap of 2 test runs on leads is reached; the full git bisect takes over"),
        "{}",
        ran.stdout
    );
    assert!(
        !ran.stdout.contains("fails and its parent passes"),
        "{}",
        ran.stdout
    );
    assert!(!ran.stdout.contains("Found in "), "{}", ran.stdout);
    assert_eq!(report["found_in_runs"], 2);
    let phases = phases(&report);
    assert_eq!(
        phases.iter().filter(|phase| **phase == "candidate").count(),
        2
    );
    assert!(!phases.contains(&"parent"), "{phases:?}");
    assert_eq!(report["first_bad_commit"], breaking.as_str());
    assert_eq!(rungs(&report)[1], ("BOUNDARY".to_string(), true));

    // None at all: every lead is left to git bisect.
    let none = fixture.path("none.json");
    let ran = fixture.prove(&none, &["--no-why", "--max-candidates", "0"]);
    assert!(ran.ok, "{}", ran.text());
    assert!(
        ran.stdout
            .contains("the cap of 0 test runs on leads is reached"),
        "{}",
        ran.stdout
    );
    assert_eq!(read_json(&none)["first_bad_commit"], breaking.as_str());
    for report in [&enough, &capped, &none] {
        assert!(fixture.check(report).ok);
    }
    fixture.assert_no_worktree_left();
}

/// The variables `git bisect run` exports to its command.
pub(super) const GIT_LOCATION_VARS: [&str; 8] = [
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_COMMON_DIR",
    "GIT_PREFIX",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_NAMESPACE",
];

#[test]
fn walk_verify_prove_keeps_git_variables_and_spaces_out_of_the_way() {
    // Every path has a space in it: the repository, the store, the report,
    // the test script, the scratch directory and the binary itself.
    let fixture = fixture(&Plan {
        dir_prefix: "walk verify ",
        ..Plan::default()
    });
    let breaking = &fixture.commits[BREAKING];
    let tmp = fixture.path("tmp dir");
    std::fs::create_dir(&tmp).unwrap();
    let bin_dir = fixture.path("bin dir");
    std::fs::create_dir(&bin_dir).unwrap();
    let binary = bin_dir.join("vestige");
    std::os::unix::fs::symlink(env!("CARGO_BIN_EXE_vestige"), &binary).unwrap();
    let report_path = fixture.path("the report.json");

    // A test that itself uses git, and refuses to give a verdict when any
    // variable that points git somewhere is set. Under a plain
    // `git bisect run` they are.
    let script = fixture.path("the test.sh");
    let seen = fixture.path("phases seen.txt");
    write_script(
        &script,
        &format!(
            r#"for name in {vars}; do
  eval "value=\${{$name-}}"
  if [ -n "$value" ]; then echo "$name leaked into the test"; exit 125; fi
done
git rev-parse --git-dir > /dev/null || {{ echo "git does not work here"; exit 125; }}
git rev-parse HEAD >> '{seen}'
out=$(sh calc.sh 2 3); echo "2+3=$out"; test "$out" = 5"#,
            vars = GIT_LOCATION_VARS.join(" "),
            seen = seen.display(),
        ),
    );

    // A repository the environment points at. `git bisect run` sets these
    // for its command; a hook or an alias sets them for whatever it runs.
    let decoy = fixture.path("decoy repo");
    std::fs::create_dir(&decoy).unwrap();
    git(&decoy, NOW, &["init", "-q", "-b", "main"]);
    std::fs::write(decoy.join("precious.txt"), "committed\n").unwrap();
    git(&decoy, NOW, &["add", "-A"]);
    git(&decoy, NOW, &["commit", "-q", "-m", "Precious"]);
    std::fs::write(decoy.join("precious.txt"), "committed\nand unsaved work\n").unwrap();
    std::fs::write(decoy.join("untracked.txt"), "untracked\n").unwrap();
    let decoy_before = checkout_state(&decoy);
    let decoy_git = decoy.join(".git");

    let mut args = fixture.prove_args(&report_path);
    args.extend(["--oracle", path_arg(&script)].map(str::to_string));
    let mut command = vestige_command(&binary, &fixture.store);
    command
        .args(&args)
        .env("TMPDIR", &tmp)
        .env("GIT_DIR", &decoy_git)
        .env("GIT_WORK_TREE", &decoy)
        .env("GIT_INDEX_FILE", decoy_git.join("index"))
        .env("GIT_COMMON_DIR", &decoy_git)
        .env("GIT_PREFIX", "sub/")
        .env("GIT_OBJECT_DIRECTORY", decoy_git.join("objects"))
        .env(
            "GIT_ALTERNATE_OBJECT_DIRECTORIES",
            decoy_git.join("objects"),
        )
        .env("GIT_NAMESPACE", "decoy");
    let ran = ran(command);
    assert!(ran.ok, "{}", ran.text());
    let report = read_json(&report_path);

    assert_eq!(
        report["first_bad_commit"],
        breaking.as_str(),
        "{}",
        ran.text()
    );
    assert_eq!(report["repo"], path_arg(&fixture.repo));
    assert_eq!(report["oracle"]["file"], "the test.sh");
    assert!(ran.stdout.contains("5 of 5 rungs hold"), "{}", ran.stdout);
    // No run in any phase saw one of the variables: none is "cannot test".
    let probes = report["probes"].as_array().unwrap();
    for probe in probes {
        assert_ne!(probe["verdict"], "skip", "{probe}");
    }
    let phases = phases(&report);
    for phase in ["baseline", "candidate", "parent", "bisect", "lines", "undo"] {
        assert!(phases.contains(&phase), "no {phase} run in {phases:?}");
    }
    // The test's own git acted on the worktree under test, in every phase:
    // it saw the commits that were tested, never the decoy's.
    let seen = std::fs::read_to_string(&seen).unwrap();
    let decoy_head = git(&decoy, NOW, &["rev-parse", "HEAD"]);
    assert_eq!(seen.lines().count(), probes.len());
    assert!(!seen.contains(&decoy_head), "{seen}");
    assert!(seen.contains(breaking.as_str()), "{seen}");

    // The repository the environment pointed at was never acted on.
    assert_eq!(checkout_state(&decoy), decoy_before);
    assert_eq!(
        std::fs::read_to_string(decoy.join("precious.txt")).unwrap(),
        "committed\nand unsaved work\n"
    );
    assert_eq!(git(&decoy, NOW, &["worktree", "list"]).lines().count(), 1);
    assert!(!decoy_git.join("BISECT_LOG").exists());

    // The scratch directory, spaces and all, is gone.
    let left: Vec<_> = std::fs::read_dir(&tmp)
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    assert!(left.is_empty(), "left in the scratch directory: {left:?}");
    fixture.assert_no_worktree_left();
    assert!(fixture.path("the report.undo.patch").exists());
    let mut check = vestige_command(&binary, &fixture.store);
    check.args(["prove", "--check", path_arg(&report_path)]);
    let checked = ran_ok(check);
    assert!(
        checked
            .stdout
            .contains("undo patch the report.undo.patch: sha256 matches the report"),
        "{}",
        checked.stdout
    );
}

pub(super) fn ran_ok(command: Command) -> Ran {
    let ran = ran(command);
    assert!(ran.ok, "{}", ran.text());
    ran
}

#[test]
fn walk_verify_prove_reports_a_bisect_that_aborts_instead_of_trusting_it() {
    // The hidden subcommand, failing on its own, exits where git bisect
    // aborts (128 and above), never with the code of a bad commit.
    let dir = TempDir::new().unwrap();
    for mode in ["probe", "sim", "no-such-mode"] {
        let ran = vestige(
            dir.path(),
            &["_prove", mode, path_arg(&dir.path().join("no cfg.json"))],
        );
        assert_eq!(ran.code, Some(255), "{mode}: {}", ran.text());
        assert!(
            ran.stderr
                .contains(&format!("vestige _prove {mode} failed: ")),
            "{}",
            ran.text()
        );
    }
    let garbled = dir.path().join("cfg.json");
    std::fs::write(&garbled, "{\"repo\": ").unwrap();
    let ran = vestige(dir.path(), &["_prove", "probe", path_arg(&garbled)]);
    assert_eq!(ran.code, Some(255), "{}", ran.text());

    // The whole flow, with the subcommand dying in the middle of a bisect:
    // the test kills the process that runs it when that process is the
    // hidden subcommand.
    let fixture = fixture(&Plan::default());
    let script = fixture.path("test.sh");
    write_script(
        &script,
        r#"case "$(ps -o args= -p $PPID)" in
  *"_prove probe"*) kill -9 $PPID; sleep 1 ;;
esac
out=$(sh calc.sh 2 3); echo "2+3=$out"; test "$out" = 5"#,
    );
    let report_path = fixture.path("report.json");
    let mut args = fixture.prove_args(&report_path);
    args.extend(["--oracle", path_arg(&script)].map(str::to_string));
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let ran = vestige(&fixture.store, &args);

    // No first bad commit is named, the run says that git bisect did not
    // name one and shows what git said, and it does not exit 0.
    assert_eq!(ran.code, Some(1), "{}", ran.text());
    assert!(
        ran.stdout
            .contains("git bisect did not name a first bad commit. Its output:"),
        "{}",
        ran.stdout
    );
    assert!(
        ran.stdout.contains("bisect run failed"),
        "git's own reason is shown: {}",
        ran.stdout
    );
    assert!(
        !ran.stdout.contains("is the first bad commit"),
        "{}",
        ran.stdout
    );
    assert!(!ran.stdout.contains("Verdict"), "{}", ran.stdout);
    // What was tested before the abort is still on record and checks out;
    // nothing is claimed beyond it.
    let report = read_json(&report_path);
    assert_eq!(report["first_bad_commit"], Value::Null);
    assert_eq!(report["verdict_card"], json!([]));
    assert_eq!(report["why"], Value::Null);
    assert_eq!(report["result_memory"], Value::Null);
    assert_eq!(report["plain_bisect_runs_replayed"], Value::Null);
    assert!(!phases(&report).contains(&"bisect"));
    let checked = fixture.check(&report_path);
    assert!(checked.ok, "{}", checked.text());
    assert!(
        checked
            .stdout
            .contains("this report names no first bad commit"),
        "{}",
        checked.stdout
    );
    assert!(!fixture.path("report.undo.patch").exists());
    fixture.assert_no_worktree_left();
}
