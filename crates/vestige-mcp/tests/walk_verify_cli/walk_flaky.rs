use super::*;

#[test]
fn walk_verify_prove_counts_a_hanging_test_as_cannot_test() {
    let fixture = fixture(&Plan::default());
    let breaking = &fixture.commits[BREAKING];
    let hanging = &fixture.commits[3];
    let child_pid = fixture.path("child.pid");
    // On one of the leads the test starts a child of its own and hangs.
    let script = fixture.path("test.sh");
    write_script(
        &script,
        &format!(
            r#"if [ "$(git rev-parse HEAD)" = "{hanging}" ]; then
  sleep 300 &
  echo $! > '{pid}'
  echo "about to hang"
  sleep 300
fi
out=$(sh calc.sh 2 3); echo "2+3=$out"; test "$out" = 5"#,
            pid = child_pid.display(),
        ),
    );
    let report_path = fixture.path("report.json");
    let mut args = fixture.prove_args(&report_path);
    args.extend(["--oracle", path_arg(&script), "--timeout", "2", "--no-why"].map(str::to_string));
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let started = Instant::now();
    let ran = vestige(&fixture.store, &args);
    assert!(ran.ok, "{}", ran.text());
    assert!(
        started.elapsed() < Duration::from_secs(120),
        "the hang was not cut short: {:?}",
        started.elapsed()
    );
    let report = read_json(&report_path);

    // The run on that commit was killed and gave no verdict; its result
    // line says why.
    let hung = probe_on(&report, hanging);
    assert_eq!(hung["verdict"], "skip");
    assert_eq!(hung["exit"], 125);
    assert_eq!(
        hung["oracle_said"],
        "timed out after 2 seconds, counted as cannot test"
    );
    assert!(
        ran.stdout.contains(&format!(
            "[tested] {} SKIP timed out after 2 seconds, counted as cannot test",
            fixture.short(3)
        )),
        "{}",
        ran.stdout
    );
    // The process it had started is gone with it.
    let pid = std::fs::read_to_string(&child_pid).unwrap();
    let pid_trimmed = pid.trim();
    let alive = Command::new("kill")
        .args(["-0", pid_trimmed])
        .output()
        .expect("spawn kill");
    let is_zombie = if cfg!(target_os = "macos") {
        Command::new("ps")
            .args(["-o", "stat=", "-p", pid_trimmed])
            .output()
            .is_ok_and(|out| {
                out.status.success() && String::from_utf8_lossy(&out.stdout).trim().starts_with('Z')
            })
    } else {
        std::fs::read_to_string(format!("/proc/{pid_trimmed}/status")).is_ok_and(|st| {
            st.lines()
                .any(|l| l.starts_with("State:") && l.contains('Z'))
        })
    };
    assert!(
        !alive.status.success() || is_zombie,
        "the test's child {pid} is still running"
    );
    // It left the line-up, and the commit was found without it.
    assert_eq!(report["first_bad_commit"], breaking.as_str());
    assert!(
        ran.stdout.contains("fails and its parent passes."),
        "{}",
        ran.stdout
    );
    assert_eq!(
        rungs(&report),
        [("LEAD", true), ("BOUNDARY", true), ("CONFIRMED", true)]
            .map(|(name, holds)| (name.to_string(), holds))
    );
    assert!(fixture.check(&report_path).ok);
    fixture.assert_no_worktree_left();
}

#[test]
fn walk_verify_prove_flaky_names_a_commit_that_fails_some_of_the_time() {
    let fixture = fixture(&Plan::default());
    let breaking = &fixture.commits[BREAKING];
    // Deterministic flakiness, counted per checked-out state in files
    // outside the repository. Once calc.sh subtracts, the test passes ten
    // runs and then fails three, over and over. On v2 the bug shows more
    // often: nine runs in twenty. So the bad end measures a failure rate
    // (9 of 20) well above the rate of the commit that introduced it, and
    // every bad commit passes its first ten runs.
    let counts = fixture.path("counts");
    std::fs::create_dir(&counts).unwrap();
    let script = fixture.path("flaky.sh");
    write_script(
        &script,
        &format!(
            r#"out=$(sh calc.sh 2 3)
if [ "$out" = 5 ]; then echo "2+3=$out"; exit 0; fi
key=$(cat calc.sh README.md notes.txt extra.txt CHANGES.txt 2>/dev/null | cksum | tr -d ' ')
count='{counts}'/"$key"
n=$(cat "$count" 2>/dev/null || echo 0)
n=$((n + 1))
echo "$n" > "$count"
if [ "$(cat extra.txt 2>/dev/null)" = "$(printf 'extra\nmore\nand more')" ]; then
  at=$(( (n - 1) % 20 + 1 ))
  if [ $((at % 2)) -eq 0 ] && [ "$at" -le 18 ]; then echo "2+3=$out on run $n"; exit 1; fi
elif [ $(( (n - 1) % 13 )) -ge 10 ]; then
  echo "2+3=$out on run $n"; exit 1
fi
echo "2+3=$out, but run $n got lucky""#,
            counts = counts.display(),
        ),
    );
    let fixture_file = fixture.path("inputs.txt");
    std::fs::write(&fixture_file, "2 3\n").unwrap();
    let report_path = fixture.path("report.json");
    let mut args = fixture.prove_args(&report_path);
    args.extend(
        [
            "--oracle",
            path_arg(&script),
            "--flaky",
            "--strength-runs",
            "40",
            "--also-hash",
            path_arg(&fixture_file),
        ]
        .map(str::to_string),
    );
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let ran = vestige(&fixture.store, &args);
    assert!(ran.ok, "{}", ran.text());
    let report = read_json(&report_path);

    // The two ends, in batches of ten until they differ beyond chance:
    // 5 of 10 failures are not enough, 9 of 20 are.
    let probes = report["probes"].as_array().unwrap();
    assert_eq!(probes[0]["commit"], fixture.commits[0].as_str());
    assert_eq!(probes[0]["phase"], "baseline");
    assert_eq!(probes[0]["verdict"], "good");
    assert_eq!(probes[0]["oracle_said"], "failed 0 of 20 runs");
    assert_eq!(
        (&probes[0]["runs"], &probes[0]["fails"]),
        (&json!(20), &json!(0))
    );
    assert_eq!(probes[1]["commit"], fixture.commits[12].as_str());
    assert_eq!(probes[1]["verdict"], "bad");
    assert_eq!(probes[1]["oracle_said"], "failed 9 of 20 runs");
    assert_eq!(
        (&probes[1]["runs"], &probes[1]["fails"]),
        (&json!(20), &json!(9))
    );
    assert_eq!(probes[0]["at"], probes[1]["at"]);
    assert!(
        ran.stdout
            .contains("The two ends differ beyond chance (p = 0.00061). Each commit is now tested repeatedly until the evidence is decisive at 0.01."),
        "{}",
        ran.stdout
    );

    // A bad commit is judged against the lower bound of that rate, not
    // against the rate as measured (walk-verify.py 8, flaky_baseline).
    let stats = &report["flaky"]["stats"];
    assert_eq!(stats["p0"], json!(0.5 / 21.0));
    assert_eq!(stats["p1_point_estimate"], json!(9.5 / 21.0));
    let p1 = stats["p1"].as_f64().unwrap();
    assert!((p1 - 0.23057789677592416).abs() < 1e-12, "{p1}");
    assert_eq!(
        (&stats["alpha"], &stats["beta"]),
        (&json!(0.01), &json!(0.01))
    );
    assert_eq!(stats["max_runs"], 200);

    // Every later verdict is a sequential test. A state that never fails
    // is good after 20 passes; one that passes ten runs and then fails
    // three is bad after 25 runs, 5 of them failures.
    for probe in &probes[2..] {
        let (runs, fails) = (
            probe["runs"].as_u64().unwrap(),
            probe["fails"].as_u64().unwrap(),
        );
        match (
            probe["phase"].as_str().unwrap(),
            probe["verdict"].as_str().unwrap(),
        ) {
            ("strength", _) => assert_eq!(runs, 40, "{probe}"),
            (_, "good") => assert_eq!((runs, fails), (20, 0), "{probe}"),
            (_, "bad") => assert_eq!((runs, fails), (25, 5), "{probe}"),
            (_, other) => panic!("an undecided verdict {other}: {probe}"),
        }
        assert!(
            probe["oracle_said"]
                .as_str()
                .unwrap()
                .starts_with(&format!("failed {fails} of {runs} runs")),
            "{probe}"
        );
    }
    assert_eq!(probe_on(&report, breaking)["verdict"], "bad");

    // This is a run the measured rate would have got wrong: judged against
    // 9 of 20, eight passes in a row call a commit GOOD, and every bad
    // commit here passes its first ten runs. The breaking commit and every
    // commit after it would have tested good, and git bisect would have
    // named v2.
    let against_point_estimate = Stats {
        p0: stats["p0"].as_f64().unwrap(),
        p1: stats["p1_point_estimate"].as_f64().unwrap(),
        p1_point_estimate: stats["p1_point_estimate"].as_f64().unwrap(),
        alpha: 0.01,
        beta: 0.01,
        max_runs: 200,
    };
    let mut wald = Wald::new(&against_point_estimate);
    let called_good_after = (1..=10).find(|_| wald.observe(false).is_some());
    assert_eq!(called_good_after, Some(8));

    // The same commit, the same change, and one more rung.
    assert_eq!(
        report["first_bad_commit"],
        breaking.as_str(),
        "{}",
        ran.text()
    );
    assert_eq!(report["contradictions"], json!([]));
    assert_eq!(report["found_in_runs"], 3);
    assert!(
        ran.stdout
            .contains("Found in 3 commits tested on the walk's 10 leads."),
        "{}",
        ran.stdout
    );
    assert_eq!(
        report["why"]["minimal_failing_changes"],
        json!([{"file": "calc.sh", "line": 15, "added": ["sum=$((a - b))"]}])
    );
    assert_eq!(
        rungs(&report),
        [
            ("LEAD", true),
            ("BOUNDARY", true),
            ("CONFIRMED", true),
            ("ISOLATED", true),
            ("REVERSED", true),
            ("REPEATED", true),
        ]
        .map(|(name, holds)| (name.to_string(), holds))
    );
    assert!(ran.stdout.contains("6 of 6 rungs hold"), "{}", ran.stdout);

    // How strong: forty runs with the commit, forty without.
    let strength = &report["flaky"]["strength"];
    let (with, without) = (&strength["with"], &strength["without"]);
    assert_eq!((&with["fails"], &with["runs"]), (&json!(10), &json!(40)));
    assert_eq!(
        (&without["fails"], &without["runs"]),
        (&json!(0), &json!(40))
    );
    let p = strength["fisher_p"].as_f64().unwrap();
    assert!((p - 0.0005148281748755058).abs() < 1e-15, "{p}");
    let times = strength["at_least_times"].as_f64().unwrap();
    assert!((times - 1.4406207089840726).abs() < 1e-9, "{times}");
    let repeated = rung(&report, "REPEATED");
    assert_eq!(
        repeated["statement"],
        "it fails 10 of 40 times with the commit and 0 of 40 without (p = 0.00051)"
    );
    assert_eq!(
        repeated["proof"],
        format!("runs {},{}", with["probe"], without["probe"])
    );
    assert!(
        ran.stdout
            .contains("With this commit the test fails 10 of 40 times. Without it, 0 of 40."),
        "{}",
        ran.stdout
    );
    assert!(
        ran.stdout
            .contains("Chance of that split if the commit made no difference: 0.00051. Failure is at least 1.4 times more likely with it"),
        "{}",
        ran.stdout
    );
    let total: u64 = probes
        .iter()
        .map(|probe| probe["runs"].as_u64().unwrap())
        .sum();
    assert_eq!(report["flaky"]["test_runs_total"], total);
    assert!(
        ran.stdout.contains(&format!(
            "{} results recorded from {total} test runs",
            probes.len()
        )),
        "{}",
        ran.stdout
    );

    // The settings and the extra file are part of the frozen protocol.
    let protocol = &report["protocol"];
    assert_eq!(
        protocol["flaky"],
        json!({"alpha": 0.01, "max_runs_per_commit": 200, "baseline_max": 100, "strength_runs": 40})
    );
    let hashed = protocol["also_hashed"].as_object().unwrap();
    assert_eq!(hashed.len(), 1);
    assert_eq!(
        hashed["inputs.txt"],
        // `printf '2 3\n' | shasum -a 256`
        "337b794ce718a09a620090d53541c3b4640a64133bbee2188444810cd3169f81"
    );

    let checked = fixture.check(&report_path);
    assert!(checked.ok, "{}", checked.text());
    for line in [
        "REPEATED  yes  it fails 10 of 40 times with the commit and 0 of 40 without (p = 0.00051)",
        "also frozen: inputs.txt sha256 ",
    ] {
        assert!(checked.stdout.contains(line), "{line}: {}", checked.stdout);
    }
    // The strength claim is held against the recorded counts.
    let mut tampered = report.clone();
    tampered["verdict_card"]
        .as_array_mut()
        .unwrap()
        .push(json!({"rung": "REPEATED", "holds": true, "statement": "s", "proof": "p"}));
    tampered["probes"]
        .as_array_mut()
        .unwrap()
        .truncate(probes.len() - 2);
    tampered["chain_head"] = tampered["probes"][probes.len() - 3]["hash"].clone();
    let tampered_path = fixture.path("tampered.json");
    std::fs::write(
        &tampered_path,
        serde_json::to_string_pretty(&tampered).unwrap(),
    )
    .unwrap();
    let rejected = fixture.check(&tampered_path);
    assert_eq!(rejected.code, Some(1), "{}", rejected.text());
    assert!(
        rejected
            .stdout
            .contains("the card says REPEATED holds, but the recorded runs do not back it."),
        "{}",
        rejected.stdout
    );
    fixture.assert_no_worktree_left();
}

#[test]
fn walk_verify_prove_flaky_stops_when_the_ends_do_not_differ() {
    let fixture = fixture(&Plan::default());
    let report_path = fixture.path("report.json");
    // The test passes on both ends, every time.
    let mut args = fixture.prove_args(&report_path);
    args.extend(["--test", "true", "--flaky", "--baseline-max", "20"].map(str::to_string));
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let ran = vestige(&fixture.store, &args);
    assert_eq!(ran.code, Some(1), "{}", ran.text());
    assert!(
        ran.stdout.contains(
            "After 20 runs on each end the failure rates are not clearly different (p = 1), so nothing can be decided with this test."
        ),
        "{}",
        ran.stdout
    );
    assert!(!report_path.exists());
    fixture.assert_no_worktree_left();

    // A test that can never be run does not loop for ever.
    let mut args = fixture.prove_args(&report_path);
    args.extend(["--test", "exit 125", "--flaky"].map(str::to_string));
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let ran = vestige(&fixture.store, &args);
    assert_eq!(ran.code, Some(1), "{}", ran.text());
    assert!(
        ran.stdout.contains("The test could not be run on v2"),
        "{}",
        ran.stdout
    );
    assert!(!report_path.exists());
    fixture.assert_no_worktree_left();
}

#[test]
fn walk_verify_prove_refuses_what_it_cannot_decide_and_leaves_nothing_behind() {
    let fixture = fixture(&Plan::default());
    let report_path = fixture.path("report.json");
    let memories_before = {
        let storage = vestige_mcp::strata_memory::open(&fixture.store).expect("open the store");
        storage.get_stats().expect("stats").total_nodes
    };
    let refused = |extra: &[&str], replace: &[(&str, &str)], message: &str| {
        let mut args = fixture.prove_args(&report_path);
        for (flag, value) in replace {
            let at = args
                .iter()
                .position(|arg| arg == flag)
                .unwrap_or_else(|| panic!("no {flag}"));
            args[at + 1] = (*value).to_string();
        }
        args.extend(extra.iter().map(|arg| (*arg).to_string()));
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        let ran = vestige(&fixture.store, &args);
        assert_eq!(ran.code, Some(1), "{message}: {}", ran.text());
        assert!(ran.stdout.contains(message), "{message}: {}", ran.text());
        assert!(!report_path.exists(), "{message}: a report was written");
        fixture.assert_no_worktree_left();
    };
    let test = ["--test", TEST];

    // The two ends the wrong way round, the same, or not there.
    refused(
        &test,
        &[("--good", "v2"), ("--bad", "v1")],
        "there is no commit in v2..v1",
    );
    refused(&test, &[("--bad", "v1")], "there is no commit in v1..v1");
    refused(&test, &[("--good", "v0")], "cannot resolve --good/--bad");
    refused(
        &test,
        &[("--repo", path_arg(fixture.dir.path()))],
        "--repo is not a git repository",
    );
    refused(
        &test,
        &[("--repo", path_arg(&fixture.path("nowhere")))],
        "--repo is not a directory",
    );
    // No test, or one that cannot be run.
    refused(&[], &[], "give --test 'one command' or --oracle script");
    refused(&["--test", "  "], &[], "--test is empty");
    refused(
        &["--oracle", path_arg(&fixture.path("no-such-test.sh"))],
        &[],
        "there is no test script at",
    );
    let not_executable = fixture.path("plain.sh");
    std::fs::write(&not_executable, "#!/bin/sh\nexit 0\n").unwrap();
    refused(
        &["--oracle", path_arg(&not_executable)],
        &[],
        "the test script is not executable",
    );
    // Settings that mean nothing.
    refused(
        &test,
        &[("--reported-at", "yesterday")],
        "--reported-at wants RFC 3339",
    );
    refused(&test, &[("--slug", "a,b")], "--slug becomes one tag");
    refused(
        &["--test", TEST, "--flaky", "--alpha", "0.7"],
        &[],
        "--alpha is the accepted chance of a wrong verdict",
    );
    refused(
        &["--test", TEST, "--flaky", "--strength-runs", "0"],
        &[],
        "--strength-runs must be from 1 to 500",
    );
    refused(
        &["--test", TEST, "--flaky", "--baseline-max", "501"],
        &[],
        "--baseline-max must be from 1 to 500",
    );
    refused(
        &[
            "--test",
            TEST,
            "--also-hash",
            path_arg(&fixture.path("gone.txt")),
        ],
        &[],
        "cannot read the --also-hash file",
    );
    // A failure memory that is not in the store.
    refused(
        &test,
        &[("--logged-write", "mem-00000000000fffff")],
        "The walk could not start from mem-00000000000fffff",
    );
    // A report in a directory that is not there.
    let mut args = fixture.prove_args(&fixture.path("no/such/dir/report.json"));
    args.extend(test.map(str::to_string));
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let ran = vestige(&fixture.store, &args);
    assert_eq!(ran.code, Some(1), "{}", ran.text());
    assert!(
        ran.stdout
            .contains("the directory for --report does not exist"),
        "{}",
        ran.text()
    );

    // None of the refusals wrote a memory.
    let storage = vestige_mcp::strata_memory::open(&fixture.store).expect("open the store");
    assert_eq!(
        storage.get_stats().expect("stats").total_nodes,
        memories_before
    );
    drop(storage);

    // A test that passes on both ends decides nothing: the two runs are
    // on record, there is no report, the worktree is gone.
    let ran = fixture.prove_with(&report_path, "true", &[]);
    assert_eq!(ran.code, Some(1), "{}", ran.text());
    assert!(
        ran.stdout.contains(
            "The script does not pass on v1 and fail on v2, so nothing can be decided with it."
        ),
        "{}",
        ran.text()
    );
    assert!(!report_path.exists(), "no report for an undecided run");
    fixture.assert_no_worktree_left();
    // So does one that cannot run at all, or dies instead of failing.
    for test in ["no-such-command-anywhere", "kill -9 $$"] {
        let ran = fixture.prove_with(&report_path, test, &[]);
        assert_eq!(ran.code, Some(1), "{}", ran.text());
        assert!(
            ran.stdout.contains("so nothing can be decided with it."),
            "{}",
            ran.text()
        );
        assert!(!report_path.exists());
        fixture.assert_no_worktree_left();
    }
}
