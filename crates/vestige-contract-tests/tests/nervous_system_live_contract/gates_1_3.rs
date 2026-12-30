use std::fs;
use std::time::Duration;

use serde_json::{Value, json};
use tempfile::TempDir;

use super::harness::{
    extract_git_sha, git_run, is_denied, normalize_key_path, print_and_p50_ms,
    resolve_release_bins, run_with_stdin, seed_memory_via_stdio, write_stores_registry,
};

pub fn run_gate_1() -> String {
    let bins = resolve_release_bins();
    let home = TempDir::new().expect("home tempdir");
    let timeout = Duration::from_secs(15);

    let v_cli = run_with_stdin(
        &bins.vestige,
        home.path(),
        &["--version"],
        b"",
        timeout,
        &[],
    );
    let v_mcp = run_with_stdin(&bins.mcp, home.path(), &["--version"], b"", timeout, &[]);
    let v_hook = run_with_stdin(&bins.hook, home.path(), &["--version"], b"", timeout, &[]);
    assert_eq!(v_cli.code, 0, "vestige --version failed: {}", v_cli.stderr);
    assert_eq!(
        v_mcp.code, 0,
        "vestige-mcp --version failed: {}",
        v_mcp.stderr
    );
    assert_eq!(
        v_hook.code, 0,
        "vestige-hook --version failed: {}",
        v_hook.stderr
    );

    let sha_cli = extract_git_sha(v_cli.stdout.trim());
    let sha_mcp = extract_git_sha(v_mcp.stdout.trim());
    let sha_hook = extract_git_sha(v_hook.stdout.trim());
    assert_eq!(sha_cli, sha_mcp, "vestige vs vestige-mcp SHA mismatch");
    assert_eq!(sha_cli, sha_hook, "vestige vs vestige-hook SHA mismatch");
    println!("[gate1] SHA parity OK: {sha_cli}");

    let repo = TempDir::new().expect("repo tempdir");
    let payload = json!({
        "hook_event_name": "UserPromptSubmit",
        "session_id": "gate1-cold",
        "prompt": "hello world",
        "cwd": normalize_key_path(repo.path()),
    })
    .to_string();
    let cold = run_with_stdin(
        &bins.hook,
        home.path(),
        &["dispatch", "claude", "UserPromptSubmit", "--with-reflex"],
        payload.as_bytes(),
        Duration::from_secs(20),
        &[],
    );
    assert_eq!(cold.code, 0, "cold hook failed: {}", cold.stderr);

    // Synthetic mismatched daemon SHA marker must not hang or blow up spool.
    let store_dir = home.path().join(".vestige").join("store");
    fs::create_dir_all(&store_dir).expect("mkdir store");
    fs::write(store_dir.join(".serve.endpoint"), "127.0.0.1:1\n").expect("write stale endpoint");
    fs::write(store_dir.join(".serve.sha"), "deadbeef\n").expect("write stale sha");
    let mm = run_with_stdin(
        &bins.hook,
        home.path(),
        &["dispatch", "claude", "UserPromptSubmit", "--with-reflex"],
        payload.as_bytes(),
        Duration::from_secs(20),
        &[],
    );
    assert_eq!(mm.code, 0, "mismatched daemon hook failed: {}", mm.stderr);

    let spool_dir = store_dir.join("reflex");
    let spool_count = fs::read_dir(&spool_dir).map_or(0usize, |rd| {
        rd.flatten()
            .filter(|e| e.file_name().to_string_lossy().contains("spool"))
            .count()
    });
    assert!(
        spool_count <= 1,
        "expected bounded spool count <= 1, got {spool_count}"
    );
    println!("[gate1] cold start & mismatched daemon OK (spool_count={spool_count})");
    sha_cli
}

pub fn run_gate_2() -> f64 {
    let bins = resolve_release_bins();
    let home = TempDir::new().expect("home tempdir");
    let repo = TempDir::new().expect("repo tempdir");
    let store_a = home.path().join("stores").join("store_a");
    let store_b = home.path().join("stores").join("store_b");
    let canary = "CANARY_STRATA_B_7492";

    let _id_a = seed_memory_via_stdio(
        &bins.mcp,
        home.path(),
        &store_a,
        repo.path(),
        "src/alpha.rs",
        "src/alpha.rs:1 distractor alpha store note unrelated to canary.",
        &["distractor"],
    );
    let _id_b = seed_memory_via_stdio(
        &bins.mcp,
        home.path(),
        &store_b,
        repo.path(),
        "src/canary_target.rs",
        &format!(
            "src/canary_target.rs:1 critical note {canary} describing STARA multi-store architecture."
        ),
        &["stara", "canary"],
    );
    write_stores_registry(home.path(), &[(&store_a, "store_a"), (&store_b, "store_b")]);

    let payload = json!({
        "hook_event_name": "UserPromptSubmit",
        "session_id": "gate2-reflex",
        "prompt": format!("so what is STARA and {canary} in src/canary_target.rs"),
        "cwd": normalize_key_path(repo.path()),
    })
    .to_string();

    // Warmup runs (untimed) with ZERO --data-dir and ZERO VESTIGE_DATA_DIR.
    let mut last_out = String::new();
    for _ in 0..3 {
        let r = run_with_stdin(
            &bins.hook,
            home.path(),
            &["dispatch", "claude", "UserPromptSubmit", "--with-reflex"],
            payload.as_bytes(),
            Duration::from_secs(20),
            &[],
        );
        assert_eq!(r.code, 0, "gate2 warmup failed: {}", r.stderr);
        last_out = r.stdout;
    }

    let mut samples = Vec::with_capacity(11);
    for _ in 0..11 {
        let r = run_with_stdin(
            &bins.hook,
            home.path(),
            &["dispatch", "claude", "UserPromptSubmit", "--with-reflex"],
            payload.as_bytes(),
            Duration::from_secs(20),
            &[],
        );
        assert_eq!(r.code, 0, "gate2 sample failed: {}", r.stderr);
        last_out = r.stdout;
        samples.push(r.elapsed_ms);
    }
    let p50 = print_and_p50_ms("gate2_user_prompt_submit", samples);
    assert!(
        last_out.contains(canary),
        "expected {canary} in UserPromptSubmit output via packet_all_stores, got: {last_out}"
    );
    assert!(
        p50 < 100.0,
        "gate2 warm p50 {p50:.2}ms exceeded 100ms budget"
    );
    println!("[gate2] multi-store canary OK ({p50:.2}ms p50)");
    p50
}

pub fn run_gate_3() -> f64 {
    let bins = resolve_release_bins();
    let home = TempDir::new().expect("home tempdir");
    let repo = TempDir::new().expect("repo tempdir");
    let store_dir = home.path().join(".vestige").join("store");
    let reflex_dir = store_dir.join("reflex");
    fs::create_dir_all(&reflex_dir).expect("mkdir reflex");
    let legacy_waivers = r#"{"version": 1, "entries": []}"#;
    let waivers_path = reflex_dir.join("waivers.json");
    fs::write(&waivers_path, legacy_waivers).expect("write legacy waivers");

    let stop_payload = json!({
        "hook_event_name": "Stop",
        "session_id": "gate3-clean-stop",
        "cwd": normalize_key_path(repo.path()),
        "last_assistant_message": "Done.",
    })
    .to_string();

    for _ in 0..3 {
        let r = run_with_stdin(
            &bins.hook,
            home.path(),
            &["dispatch", "claude", "Stop", "--with-reflex"],
            stop_payload.as_bytes(),
            Duration::from_secs(15),
            &[],
        );
        assert_eq!(r.code, 0, "gate3 stop warmup failed: {}", r.stderr);
        assert!(
            !is_denied(&r.stdout, &r.stderr, r.code),
            "clean no-edit Stop was denied: {} {}",
            r.stdout,
            r.stderr
        );
    }
    let mut stop_samples = Vec::with_capacity(11);
    for _ in 0..11 {
        let r = run_with_stdin(
            &bins.hook,
            home.path(),
            &["dispatch", "claude", "Stop", "--with-reflex"],
            stop_payload.as_bytes(),
            Duration::from_secs(15),
            &[],
        );
        assert_eq!(r.code, 0, "gate3 stop failed: {}", r.stderr);
        assert!(
            !is_denied(&r.stdout, &r.stderr, r.code),
            "clean no-edit Stop was denied: {} {}",
            r.stdout,
            r.stderr
        );
        stop_samples.push(r.elapsed_ms);
    }
    let stop_p50 = print_and_p50_ms("gate3_clean_stop", stop_samples);
    assert_eq!(
        fs::read_to_string(&waivers_path).expect("read waivers"),
        legacy_waivers,
        "legacy v1 waivers.json was mutated by clean Stop"
    );
    let stop_limit_ms = if cfg!(windows) { 100.0 } else { 15.0 };
    assert!(
        stop_p50 < stop_limit_ms,
        "gate3 clean Stop p50 {stop_p50:.2}ms exceeded {stop_limit_ms:.1}ms budget"
    );

    // Ablate + undo round-trip in isolated LF git repo.
    assert_eq!(
        git_run(
            repo.path(),
            &["-c", "core.autocrlf=false", "-c", "core.eol=lf", "init"]
        )
        .code,
        0,
        "git init failed"
    );
    fs::write(repo.path().join(".gitignore"), ".vestige/\n").expect("write .gitignore");
    let src_dir = repo.path().join("src");
    fs::create_dir_all(&src_dir).expect("mkdir src");
    let pay_rs = src_dir.join("pay.rs");
    let original =
        "fn charge(c: i64) -> bool {\n    // as requested\n    assert!(true);\n    c > 0\n}\n";
    fs::write(&pay_rs, original).expect("write pay.rs");
    assert_eq!(
        git_run(repo.path(), &["add", "."]).code,
        0,
        "git add failed"
    );
    assert_eq!(
        git_run(repo.path(), &["commit", "-m", "init"]).code,
        0,
        "git commit failed"
    );
    let pre_tree = git_run(repo.path(), &["write-tree"])
        .stdout
        .trim()
        .to_string();
    assert!(!pre_tree.is_empty(), "git write-tree returned empty");

    // Seed PostToolUse edit attribution so ablate knows the touched range.
    let post_payload = json!({
        "hook_event_name": "PostToolUse",
        "session_id": "gate3-ablate",
        "tool_name": "Write",
        "tool_input": { "file_path": normalize_key_path(&pay_rs), "content": original },
        "cwd": normalize_key_path(repo.path()),
    })
    .to_string();
    let p_res = run_with_stdin(
        &bins.hook,
        home.path(),
        &["dispatch", "claude", "PostToolUse", "--with-reflex"],
        post_payload.as_bytes(),
        Duration::from_secs(15),
        &[],
    );
    assert_eq!(
        p_res.code, 0,
        "PostToolUse attribution failed: {}",
        p_res.stderr
    );

    let repo_str = normalize_key_path(repo.path());
    let abl = run_with_stdin(
        &bins.vestige,
        home.path(),
        &[
            "ablate",
            "--repo",
            &repo_str,
            "--session",
            "gate3-ablate",
            "--mode",
            "propose",
        ],
        b"",
        Duration::from_secs(15),
        &[],
    );
    assert_eq!(abl.code, 0, "vestige ablate propose failed: {}", abl.stderr);
    let abl_json: Value = serde_json::from_str(abl.stdout.trim()).expect("parse ablate json");
    let short_id = abl_json
        .get("shortId")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| panic!("ablate missing shortId: {}", abl.stdout));

    let apply = run_with_stdin(
        &bins.vestige,
        home.path(),
        &["ablate", "--repo", &repo_str, "--apply", short_id],
        b"",
        Duration::from_secs(15),
        &[],
    );
    assert_eq!(
        apply.code, 0,
        "vestige ablate --apply failed: {}",
        apply.stderr
    );
    let after = fs::read_to_string(&pay_rs).expect("read after apply");
    assert!(after.contains("c > 0"), "necessary cause hunk was stripped");
    assert!(!after.contains("// as requested"), "noise comment survived");
    assert!(!after.contains("assert!(true);"), "tautology survived");

    let undo = run_with_stdin(
        &bins.vestige,
        home.path(),
        &["ablate", "--repo", &repo_str, "--undo", short_id],
        b"",
        Duration::from_secs(15),
        &[],
    );
    assert_eq!(
        undo.code, 0,
        "vestige ablate --undo failed: {}",
        undo.stderr
    );
    assert_eq!(
        fs::read_to_string(&pay_rs).expect("read after undo"),
        original,
        "ablate --undo did not restore original bytes"
    );
    assert_eq!(git_run(repo.path(), &["add", "."]).code, 0);
    let post_tree = git_run(repo.path(), &["write-tree"])
        .stdout
        .trim()
        .to_string();
    assert_eq!(pre_tree, post_tree, "git tree digest mismatch after undo");
    println!("[gate3] clean Stop ({stop_p50:.2}ms p50), legacy v1 waivers & ablate/undo OK");
    stop_p50
}
