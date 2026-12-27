use super::*;

#[test]
fn walk_verify_prove_goes_from_the_walk_to_a_checked_report() {
    let fixture = fixture(&Plan::default());
    let breaking = &fixture.commits[BREAKING];
    let report_path = fixture.path("report.json");

    // The user is in the middle of something: a modified file, a staged
    // file and an untracked one.
    std::fs::write(fixture.repo.join("notes.txt"), "notes\nmine, unsaved\n").unwrap();
    std::fs::write(fixture.repo.join("staged.txt"), "staged\n").unwrap();
    git(&fixture.repo, NOW, &["add", "staged.txt"]);
    std::fs::write(fixture.repo.join("untracked.txt"), "untracked\n").unwrap();
    let before = checkout_state(&fixture.repo);

    // The walk on its own, before anything is proved.
    let walk = walk_printed(&fixture.store, &fixture.failure);

    let ran = fixture.prove(&report_path, &[]);
    assert!(ran.ok, "{}", ran.text());
    let report = read_json(&report_path);

    // The leads `prove` used are the walk's causes: the same memories, at
    // the same ranks and depths, in the same order, each naming its commit.
    let named: Vec<&Cause> = walk.iter().filter(|cause| cause.sha.is_some()).collect();
    assert_eq!(report["walk"]["reached"], named.len(), "{}", ran.text());
    let candidates = report["walk"]["candidates"].as_array().unwrap();
    assert_eq!(report["walk"]["kept"], candidates.len());
    let mut last_rank = 0;
    for candidate in candidates {
        let rank = candidate["rank"].as_u64().unwrap();
        assert!(rank > last_rank, "leads out of walk order: {candidates:?}");
        last_rank = rank;
        let cause = &walk[rank as usize - 1];
        assert_eq!(cause.rank, rank);
        assert_eq!(candidate["memory"], cause.memory.as_str());
        assert_eq!(candidate["depth"], cause.depth);
        let sha = cause.sha.as_deref().expect("a lead names a commit");
        assert!(
            candidate["commit"].as_str().unwrap().starts_with(sha),
            "{candidate} is not {sha}"
        );
    }
    // Every dropped lead is one of the walk's causes too.
    for row in report["walk"]["dropped"].as_array().unwrap() {
        let sha = row["commit"].as_str().unwrap();
        assert!(
            named.iter().any(|cause| cause.sha.as_deref() == Some(sha)),
            "{sha} was dropped but the walk never printed it"
        );
    }
    // The protocol froze exactly those leads, in that order.
    let frozen: Vec<&Value> = candidates.iter().map(|lead| &lead["commit"]).collect();
    let protocol = &report["protocol"];
    assert_eq!(
        protocol["candidates"]
            .as_array()
            .unwrap()
            .iter()
            .collect::<Vec<_>>(),
        frozen
    );

    // What the walk reaches here: one link away the commits that touched
    // calc.sh, two links away the older commits that share a file with one
    // of those.
    let depth_of = |index: usize| {
        candidates
            .iter()
            .find(|lead| lead["commit"] == fixture.commits[index].as_str())
            .map(|lead| lead["depth"].as_u64().unwrap())
    };
    for near in [3, BREAKING, 10] {
        assert_eq!(depth_of(near), Some(1), "c{near}");
    }
    for far in [1, 2, 4, 6, 7, 8, 9] {
        assert_eq!(depth_of(far), Some(2), "c{far}");
    }
    assert_eq!(candidates.len(), 10);
    let mut dropped: Vec<&str> = report["walk"]["dropped"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["why"].as_str().unwrap())
        .collect();
    dropped.sort_unstable();
    assert_eq!(
        dropped,
        [
            "committed 2026-01-20, after the report",
            "not a commit in this repo",
            "outside v1..v2",
        ]
    );
    assert!(ran.stdout.contains("[recorded link] #"), "{}", ran.stdout);
    assert!(
        ran.stdout
            .contains("dropped deadbeef99: not a commit in this repo"),
        "{}",
        ran.stdout
    );

    // Closest links first: the three leads one link away hold the
    // boundary, so the seven two links away are never looked at. Three
    // runs: the breaking commit, the lead before it, its parent.
    assert!(
        ran.stdout.contains("leads within 1 link of the report: 3"),
        "{}",
        ran.stdout
    );
    assert!(
        !ran.stdout.contains("leads within 2 links"),
        "{}",
        ran.stdout
    );
    assert!(
        ran.stdout.contains(&format!(
            "{} fails and its parent passes.",
            fixture.short(BREAKING)
        )),
        "{}",
        ran.stdout
    );
    assert_eq!(report["found_in_runs"], 3);
    let step_four: Vec<(&str, &str)> = report["probes"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|probe| probe["phase"] == "candidate" || probe["phase"] == "parent")
        .map(|probe| {
            (
                probe["commit"].as_str().unwrap(),
                probe["verdict"].as_str().unwrap(),
            )
        })
        .collect();
    assert_eq!(
        step_four,
        [
            (breaking.as_str(), "bad"),
            (fixture.commits[3].as_str(), "good"),
            (fixture.commits[4].as_str(), "good"),
        ]
    );

    // The tested answer.
    assert_eq!(
        report["first_bad_commit"],
        breaking.as_str(),
        "{}",
        ran.text()
    );
    assert_eq!(report["tool"], "vestige prove (walk-verify 8)");
    assert_eq!(report["contradictions"], json!([]));
    assert_eq!(report["window_commits"], 12);
    assert_eq!(
        report["walk_lead_rank"],
        candidates
            .iter()
            .find(|lead| lead["commit"] == breaking.as_str())
            .unwrap()["rank"]
    );
    let plain = report["plain_bisect_runs_replayed"]
        .as_u64()
        .expect("a replayed count");
    assert!(
        (3..=4).contains(&plain),
        "12 commits bisect in 3 or 4 runs, not {plain}"
    );
    assert!(
        ran.stdout.contains(&format!(
            "[tested] git bisect: {} is the first bad commit",
            &breaking[..10]
        )),
        "{}",
        ran.stdout
    );
    assert!(
        ran.stdout.contains(&format!(
            "Found in 3 test runs on the walk's 10 leads. Plain git bisect needs {plain} on the same 12 commits"
        )),
        "{}",
        ran.stdout
    );
    assert!(ran.stdout.contains("reused probe"), "{}", ran.stdout);

    // Why: one of the four changes, the rest passes without it, undoing
    // the commit on the bad ref passes.
    let why = &report["why"];
    assert_eq!(why["changes_in_commit"], 4);
    assert_eq!(why["search_complete"], true);
    assert_eq!(
        why["minimal_failing_changes"],
        json!([{"file": "calc.sh", "line": 15, "added": ["sum=$((a - b))"]}])
    );
    assert_eq!(why["commit_without_minimal"], "good");
    assert_eq!(why["undo_on_bad"], "good");
    assert_eq!(why["undo_how"], "whole commit");
    let patch_path = fixture.path("report.undo.patch");
    assert_eq!(why["undo_patch"]["file"], "report.undo.patch");
    assert_eq!(why["undo_patch"]["applies_to"], "v2");
    let patch = std::fs::read_to_string(&patch_path).expect("the undo patch beside the report");
    assert!(patch.contains("-sum=$((a - b))"), "{patch}");
    assert!(patch.contains("+sum=$((a + b))"), "{patch}");
    // The whole commit: the file it added is removed again.
    assert!(patch.contains("deleted file mode"), "{patch}");
    assert!(patch.contains("CHANGES.txt"), "{patch}");
    // The patch is the undo that was tested: it applies to v2 as it is.
    let scratch = fixture.path("apply-check");
    git(
        &fixture.repo,
        NOW,
        &[
            "worktree",
            "add",
            "-q",
            "--detach",
            path_arg(&scratch),
            "v2",
        ],
    );
    git(&scratch, NOW, &["apply", "--check", path_arg(&patch_path)]);
    git(
        &fixture.repo,
        NOW,
        &["worktree", "remove", "--force", path_arg(&scratch)],
    );

    // The protocol was frozen before the first test.
    assert_eq!(
        protocol["rule"],
        "exit 0 good, 125 cannot test, any other code bad"
    );
    assert_eq!(protocol["good"], fixture.commits[0].as_str());
    assert_eq!(protocol["bad"], fixture.commits[12].as_str());
    assert_eq!(protocol["oracle_sha256"], report["oracle"]["sha256"]);
    assert_eq!(protocol["also_hashed"], json!({}));
    assert_eq!(protocol["flaky"], Value::Null);
    assert_eq!(report["flaky"], Value::Null);
    assert!(protocol["frozen_at"].as_str().unwrap() <= report["probes"][0]["at"].as_str().unwrap());
    assert!(
        ran.stdout.contains("Protocol frozen before any test"),
        "{}",
        ran.stdout
    );

    // The verdict card: five rungs, all of them hold.
    assert_eq!(
        rungs(&report),
        [
            ("LEAD", true),
            ("BOUNDARY", true),
            ("CONFIRMED", true),
            ("ISOLATED", true),
            ("REVERSED", true),
        ]
        .map(|(name, holds)| (name.to_string(), holds))
    );
    assert_eq!(
        rung(&report, "ISOLATED")["statement"],
        "1 of its 4 changes alone causes it, and the rest passes without it"
    );
    assert_eq!(
        rung(&report, "REVERSED")["statement"],
        "undoing the whole commit on v2 makes the test pass again"
    );
    assert_eq!(rung(&report, "BOUNDARY")["proof"], "runs 3,5");
    assert!(ran.stdout.contains("5 of 5 rungs hold"), "{}", ran.stdout);
    assert!(
        ran.stdout
            .contains("In plain git log order this is commit 8 of 12."),
        "{}",
        ran.stdout
    );
    assert!(
        ran.stdout.contains("Not claimed: why the authors"),
        "{}",
        ran.stdout
    );

    // The probe log: numbered, chained, one memory per run. The bisect
    // phase holds the runs `git bisect run` made through the hidden
    // subcommand, on commits no earlier step had tested.
    let probes = report["probes"].as_array().unwrap();
    let phases = phases(&report);
    for phase in [
        "baseline",
        "candidate",
        "parent",
        "bisect",
        "lines",
        "without",
        "undo",
    ] {
        assert!(phases.contains(&phase), "no {phase} run in {phases:?}");
    }
    assert_eq!(probes[0]["oracle_said"], "2+3=5");
    assert_eq!(probes[1]["oracle_said"], "2+3=-1");
    assert_eq!(report["chain_head"], probes.last().unwrap()["hash"]);
    assert_eq!(report["oracle"]["file"], "test-command.sh");
    assert!(
        ran.stdout.contains("Every run is a memory in the store"),
        "{}",
        ran.stdout
    );
    let storage = vestige_mcp::strata_memory::open(&fixture.store).expect("open the store");
    for (index, probe) in probes.iter().enumerate() {
        assert_eq!(probe["n"], index + 1);
        assert!(probe.get("runs").is_none(), "one run, one verdict");
        let id = probe["memory"].as_str().expect("every run is a memory");
        let node = storage.get_node(id).unwrap().expect("the probe memory");
        assert_eq!(node.node_type, "event");
        assert_eq!(node.source.as_deref(), Some("walk-verify"));
        let verdict = probe["verdict"].as_str().unwrap();
        assert_eq!(
            node.tags,
            ["oracle-probe", &format!("probe-{verdict}"), "tinyproj"]
        );
        assert!(
            node.content.starts_with("Oracle probe: "),
            "{}",
            node.content
        );
    }
    for (id, tag) in [
        (report["result_memory"].as_str(), "oracle-result"),
        (report["protocol"]["memory"].as_str(), "oracle-protocol"),
    ] {
        let id = id.unwrap_or_else(|| panic!("no {tag} memory"));
        let node = storage.get_node(id).unwrap().expect("the memory");
        assert_eq!(node.tags, [tag, "tinyproj"]);
    }
    drop(storage);

    // The user's checkout is exactly as it was, down to the unsaved edit,
    // and the worktree is gone.
    assert_eq!(checkout_state(&fixture.repo), before);
    assert_eq!(
        std::fs::read_to_string(fixture.repo.join("notes.txt")).unwrap(),
        "notes\nmine, unsaved\n"
    );
    assert!(fixture.repo.join("untracked.txt").exists());
    fixture.assert_no_worktree_left();

    // A second walk says what the first one said: proving added nothing
    // upstream of the failure.
    assert_eq!(walk_printed(&fixture.store, &fixture.failure), walk);

    // The report re-verifies, a second run will not overwrite it or its
    // patch, and a copy with one verdict changed does not pass.
    let checked = fixture.check(&report_path);
    assert!(checked.ok, "{}", checked.text());
    for line in [
        "hash chain intact",
        ": recorded verdict bad",
        ": recorded verdict good",
        ": hash matches",
        "LEAD      yes  the walk reached it over recorded links (lead ",
        "REVERSED  yes  undoing the whole commit on v2 makes the test pass again",
        "minimal failing change: calc.sh line 15",
        "the commit without it: recorded verdict good",
        "undo on v2 (whole commit): recorded verdict good",
        "undo patch report.undo.patch: sha256 matches the report",
    ] {
        assert!(checked.stdout.contains(line), "{line}: {}", checked.stdout);
    }
    let again = fixture.prove(&report_path, &[]);
    assert_eq!(again.code, Some(1), "{}", again.text());
    assert!(
        again.stdout.contains("refusing to overwrite"),
        "{}",
        again.text()
    );
    let beside_patch = fixture.prove(&fixture.path("report"), &[]);
    assert!(!beside_patch.ok, "{}", beside_patch.text());
    assert!(
        beside_patch.stdout.contains("report.undo.patch"),
        "an existing undo patch is not overwritten either: {}",
        beside_patch.text()
    );

    let mut tampered = report.clone();
    let changed = tampered["probes"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|probe| probe["commit"] == breaking.as_str())
        .expect("a run on the breaking commit");
    changed["verdict"] = json!("good");
    let tampered_path = fixture.path("tampered.json");
    std::fs::write(
        &tampered_path,
        serde_json::to_string_pretty(&tampered).unwrap(),
    )
    .unwrap();
    let rejected = fixture.check(&tampered_path);
    assert_eq!(rejected.code, Some(1), "{}", rejected.text());
    assert!(
        rejected.stdout.contains("hash does not match"),
        "{}",
        rejected.text()
    );
    // A card rung flipped to yes, outside the hash chain, is caught by the
    // runs it claims.
    let mut flattered = report.clone();
    flattered["why"]["undo_on_bad"] = json!("bad");
    std::fs::write(
        &tampered_path,
        serde_json::to_string_pretty(&flattered).unwrap(),
    )
    .unwrap();
    assert_eq!(fixture.check(&tampered_path).code, Some(1));
    // The undo patch edited after the fact.
    std::fs::write(&patch_path, format!("{patch}\n# and one more line\n")).unwrap();
    let repatched = fixture.check(&report_path);
    assert_eq!(repatched.code, Some(1), "{}", repatched.text());
    assert!(
        repatched.stdout.contains("DOES NOT MATCH the report"),
        "{}",
        repatched.text()
    );
}

#[test]
fn walk_verify_prove_undoes_only_the_found_lines_when_the_whole_commit_conflicts() {
    let fixture = fixture(&Plan {
        later_commit_conflicts: true,
        ..Plan::default()
    });
    let report_path = fixture.path("report.json");
    let ran = fixture.prove(&report_path, &[]);
    assert!(ran.ok, "{}", ran.text());
    let report = read_json(&report_path);
    assert_eq!(
        report["first_bad_commit"],
        fixture.commits[BREAKING].as_str()
    );
    assert!(
        ran.stdout.contains(
            "the whole commit no longer undoes cleanly on v2 (later commits touched other parts of it), so only the lines found are undone"
        ),
        "{}",
        ran.stdout
    );
    let why = &report["why"];
    assert_eq!(why["undo_how"], "found lines only");
    assert_eq!(why["undo_on_bad"], "good");
    assert_eq!(
        why["minimal_failing_changes"],
        json!([{"file": "calc.sh", "line": 15, "added": ["sum=$((a - b))"]}])
    );
    // The patch undoes that one hunk and nothing else of the commit.
    let patch = std::fs::read_to_string(fixture.path("report.undo.patch")).unwrap();
    assert!(patch.contains("+sum=$((a + b))"), "{patch}");
    assert!(!patch.contains("CHANGES.txt"), "{patch}");
    assert!(!patch.contains("README.md"), "{patch}");
    assert!(
        !patch.contains("adds two"),
        "the header hunk stays: {patch}"
    );
    assert_eq!(
        rung(&report, "REVERSED")["statement"],
        "undoing just those lines on v2 makes the test pass again"
    );
    assert!(ran.stdout.contains("5 of 5 rungs hold"), "{}", ran.stdout);
    assert!(
        ran.stdout
            .contains("Undo just that change on v2 and the bug is gone."),
        "{}",
        ran.stdout
    );
    let checked = fixture.check(&report_path);
    assert!(checked.ok, "{}", checked.text());
    assert!(
        checked
            .stdout
            .contains("undo on v2 (found lines only): recorded verdict good"),
        "{}",
        checked.stdout
    );
    fixture.assert_no_worktree_left();
}

#[test]
fn walk_verify_prove_says_so_when_the_lines_can_no_longer_be_undone() {
    let fixture = fixture(&Plan {
        later_commit_rewrites_the_line: true,
        ..Plan::default()
    });
    let report_path = fixture.path("report.json");
    let ran = fixture.prove(&report_path, &[]);
    assert!(ran.ok, "{}", ran.text());
    let report = read_json(&report_path);
    assert_eq!(
        report["first_bad_commit"],
        fixture.commits[BREAKING].as_str(),
        "{}",
        ran.text()
    );
    // The line is found on the parent as before...
    let why = &report["why"];
    assert_eq!(
        why["minimal_failing_changes"],
        json!([{"file": "calc.sh", "line": 15, "added": ["sum=$((a - b))"]}])
    );
    assert_eq!(why["commit_without_minimal"], "good");
    // ...but on v2 neither the commit nor that hunk applies in reverse.
    // Nothing is tested, nothing is claimed, no patch is written.
    assert!(
        ran.stdout.contains(
            "later commits rewrote these exact lines, so they cannot be undone mechanically on v2"
        ),
        "{}",
        ran.stdout
    );
    assert_eq!(why["undo_on_bad"], "rewritten");
    assert_eq!(why["undo_how"], Value::Null);
    assert!(why.get("undo_patch").is_none(), "{why}");
    assert!(!fixture.path("report.undo.patch").exists());
    assert!(!phases(&report).contains(&"undo"));
    assert_eq!(
        rungs(&report),
        [
            ("LEAD", true),
            ("BOUNDARY", true),
            ("CONFIRMED", true),
            ("ISOLATED", true),
            ("REVERSED", false),
        ]
        .map(|(name, holds)| (name.to_string(), holds))
    );
    let reversed = rung(&report, "REVERSED");
    assert_eq!(
        reversed["statement"],
        "later commits rewrote these lines on v2; there is no mechanical undo"
    );
    assert_eq!(reversed["proof"], "no run");
    assert!(ran.stdout.contains("4 of 5 rungs hold"), "{}", ran.stdout);
    let checked = fixture.check(&report_path);
    assert!(checked.ok, "{}", checked.text());
    assert!(
        checked
            .stdout
            .contains("undo on v2: none applies, later commits rewrote these lines"),
        "{}",
        checked.stdout
    );
    fixture.assert_no_worktree_left();
}
