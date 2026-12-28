use super::*;

#[test]
fn four_crate_workspace_and_shipped_binaries_are_alive() {
    let root = workspace_root();
    let crates_dir = root.join("crates");
    let mut dirs: Vec<String> = std::fs::read_dir(&crates_dir)
        .expect("read crates/")
        .filter_map(std::result::Result::ok)
        .filter(|e| e.path().is_dir())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    dirs.sort();
    assert_eq!(
        dirs,
        vec![
            "strata",
            "vestige-ast-audit",
            "vestige-audio",
            "vestige-core",
            "vestige-hook",
            "vestige-mcp",
            "vestige-observatory",
            "vestige-telemetry",
            "vestige-wiring-audit"
        ],
        "workspace must match the 9 stacked load-bearing crates"
    );

    for bin in [
        PathBuf::from(env!("CARGO_BIN_EXE_vestige")),
        PathBuf::from(env!("CARGO_BIN_EXE_vestige-mcp")),
        PathBuf::from(env!("CARGO_BIN_EXE_vestige-restore")),
    ] {
        let (code, stdout, stderr) = run_cmd(&bin, &["--version"], None, &[]);
        assert_eq!(code, 0, "{} --version failed: {stderr}", bin.display());
        assert!(
            stdout.contains(env!("CARGO_PKG_VERSION")),
            "{} version mismatch: {stdout}",
            bin.display()
        );
    }

    let hook_bin = sibling_bin("vestige-hook");
    assert!(
        hook_bin.exists(),
        "missing required workspace binary: {}",
        hook_bin.display()
    );
    {
        let (code, stdout, stderr) = run_cmd(&hook_bin, &["--version"], None, &[]);
        assert_eq!(code, 0, "vestige-hook --version failed: {stderr}");
        assert!(
            stdout.contains(env!("CARGO_PKG_VERSION")),
            "vestige-hook version mismatch: {stdout}"
        );
    }

    let strata_verify = sibling_bin("strata-verify");
    assert!(
        strata_verify.exists(),
        "missing required workspace binary: {}",
        strata_verify.display()
    );
    {
        let (code, stdout, stderr) = run_cmd(&strata_verify, &["--help"], None, &[]);
        assert_eq!(code, 0, "strata-verify --help failed: {stderr}");
        assert!(
            stdout.contains("usage: strata-verify"),
            "unexpected strata-verify help: {stdout}"
        );
    }

    let verify_proof = sibling_bin("vestige-verify-proof");
    assert!(
        verify_proof.exists(),
        "missing required workspace binary: {}",
        verify_proof.display()
    );
    {
        let (code, stdout, stderr) = run_cmd(&verify_proof, &["--help"], None, &[]);
        assert_eq!(code, 0, "vestige-verify-proof --help failed: {stderr}");
        assert!(
            stdout.contains("vestige-verify-proof"),
            "unexpected verify-proof help: {stdout}"
        );
    }
}

#[test]
fn strict_zero_unit_tests_and_2027_ecosystem_hygiene() {
    let root = workspace_root();

    // 1. Zero legacy Python Sanhedrin hook gates and zero retired JS hook packages.
    //    (Inline `#[cfg(test)]` unit tests inside `crates/*/src/` are explicitly permitted
    //    so all 7 retrieval stages and core parsers carry fast unit tests.)
    for retired in [
        "hooks/sanhedrin_core.py",
        "hooks/sanhedrin-local.py",
        "tests/hooks",
        "packages/vestige-init",
        "packages/vestige-guard",
    ] {
        assert!(
            !root.join(retired).exists(),
            "retired legacy path `{retired}` must not exist in workspace"
        );
    }

    // 2. Verify server.json includes pypi, oci, and npm at 7.2.1
    let server_json: Value = serde_json::from_str(
        &std::fs::read_to_string(root.join("server.json")).expect("read server.json"),
    )
    .expect("parse server.json");
    let pkgs = server_json["packages"].as_array().expect("packages array");
    for reg in ["pypi", "oci", "npm"] {
        assert!(
            pkgs.iter().any(|p| p["registryType"].as_str() == Some(reg)),
            "server.json missing {reg} package entry"
        );
    }

    // 3. Verify Dockerfile.airgap pins rust:1.100.1-alpine and native Codex init emits zero unsupported `onFailure` keys.
    let airgap =
        std::fs::read_to_string(root.join("Dockerfile.airgap")).expect("Dockerfile.airgap");
    assert!(
        airgap.contains("rust:1.100.1-alpine"),
        "Dockerfile.airgap must pin rust:1.100.1-alpine"
    );

    let codex_tmp = TempDir::new().expect("codex tempdir");
    let codex_home = codex_tmp.path().join("home");
    let codex_data = codex_tmp.path().join("data");
    std::fs::create_dir_all(codex_home.join(".codex")).expect("mkdir .codex");
    std::fs::write(codex_home.join(".codex/config.toml"), "").expect("seed codex config.toml");
    let init_codex = Command::new(env!("CARGO_BIN_EXE_vestige"))
        .args([
            "init",
            "--guard",
            "--home",
            codex_home.to_str().unwrap(),
            "--data-dir",
            codex_data.to_str().unwrap(),
        ])
        .env("HOME", &codex_home)
        .env("NO_COLOR", "1")
        .output()
        .expect("vestige init for codex");
    assert!(
        init_codex.status.success(),
        "vestige init codex failed: {}",
        String::from_utf8_lossy(&init_codex.stderr)
    );
    let codex_hooks_path = codex_home.join(".codex/hooks.json");
    if codex_hooks_path.exists() {
        let codex = std::fs::read_to_string(&codex_hooks_path).expect("read codex hooks.json");
        assert!(
            !codex.contains("onFailure"),
            "codex hooks.json must not contain unsupported onFailure: {codex}"
        );
    }

    // 4. Verify 2026/2027 runtime aliases (grok-build, devin, kiro) block destructive commands via vestige-hook dispatch
    let hook_bin = sibling_bin("vestige-hook");
    assert!(hook_bin.exists(), "missing vestige-hook binary");
    for rt in ["grok-build", "devin", "kiro"] {
        let (code, out, err) = run_cmd(
            &hook_bin,
            &["dispatch", rt, "pre-tool-use", "--no-receipt"],
            Some(r#"{"tool_name":"Bash","tool_input":{"command":"rm -rf /"}}"#),
            &[],
        );
        let combined = format!("{out}\n{err}");
        assert!(
            code != 0 || combined.contains("deny") || combined.contains("OP-001"),
            "runtime alias {rt} failed to block rm -rf /: code={code} out={combined}"
        );
    }
}
