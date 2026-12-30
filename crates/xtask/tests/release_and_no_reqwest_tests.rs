//! Release staging and zero-reqwest dependency contract tests.
//!
//! Pure-Rust port of `tests/test_prepare_release.py` and `tests/test_release_no_reqwest.py`.

use std::collections::BTreeSet;
use std::error::Error;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use flate2::Compression;
use flate2::write::GzEncoder;
use serde_json::Value;
use tempfile::TempDir;

use xtask::archives::{sha256_file, write_ustar_entry};
use xtask::no_reqwest::{CommandOutput, check_feature_set_with, release_feature_sets};
use xtask::release::{
    BINARIES, TARGETS, archive_name, expected_files, inspect_archive, package_archive, stage_npm,
    url_encode_component,
};

type TestResult = Result<(), Box<dyn Error>>;

fn repo_root() -> Result<PathBuf, Box<dyn Error>> {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .ok_or_else(|| "workspace root not found".into())
}

fn product_version() -> Result<String, Box<dyn Error>> {
    let raw = fs::read_to_string(repo_root()?.join("package.json"))?;
    let v: Value = serde_json::from_str(&raw)?;
    v.get("version")
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| "missing version field".into())
}

fn stage_fixture_archive(
    build: &Path,
    assets: &Path,
    target: &str,
) -> Result<PathBuf, Box<dyn Error>> {
    let out = build.join(target).join("release");
    fs::create_dir_all(&out)?;
    for name in expected_files(target) {
        fs::write(out.join(&name), format!("TEST FIXTURE {target} {name}\n"))?;
    }
    package_archive(target, build, assets)?;
    Ok(assets.join(archive_name(target)))
}

#[test]
fn each_current_target_has_exact_archive_members_and_checksum() -> TestResult {
    let tmp = TempDir::new()?;
    let build = tmp.path().join("target");
    let assets = tmp.path().join("assets");

    for &(target, _) in TARGETS {
        stage_fixture_archive(&build, &assets, target)?;
        let record = inspect_archive(target, &assets, None)?;
        assert_eq!(record.target, target);
        assert_eq!(record.sha256.len(), 64);
    }
    let sha_count = fs::read_dir(&assets)?
        .filter_map(Result::ok)
        .filter(|e| e.file_name().to_string_lossy().ends_with(".sha256"))
        .count();
    assert_eq!(sha_count, 6);
    Ok(())
}

#[test]
fn archive_refuses_missing_binaries_and_overwrite() -> TestResult {
    let tmp = TempDir::new()?;
    let build = tmp.path().join("target");
    let assets = tmp.path().join("assets");
    let target = "aarch64-apple-darwin";

    let err = package_archive(target, &build, &assets)
        .err()
        .ok_or("must fail missing")?;
    assert!(err.contains("missing"), "unexpected err: {err}");

    stage_fixture_archive(&build, &assets, target)?;
    let err = package_archive(target, &build, &assets)
        .err()
        .ok_or("must fail overwrite")?;
    assert!(err.contains("overwrite"), "unexpected err: {err}");
    Ok(())
}

#[test]
fn changed_archive_fails_checksum_before_extraction() -> TestResult {
    let tmp = TempDir::new()?;
    let build = tmp.path().join("target");
    let assets = tmp.path().join("assets");
    let target = "aarch64-apple-darwin";

    let archive = stage_fixture_archive(&build, &assets, target)?;
    let mut bytes = fs::read(&archive)?;
    bytes.extend_from_slice(b"changed");
    fs::write(&archive, bytes)?;

    let err = inspect_archive(target, &assets, None)
        .err()
        .ok_or("must fail checksum")?;
    assert!(err.contains("checksum"), "unexpected err: {err}");
    Ok(())
}

#[test]
fn archive_rejects_traversal_and_links_even_with_matching_checksum() -> TestResult {
    let tmp = TempDir::new()?;
    let assets = tmp.path().join("assets");
    fs::create_dir_all(&assets)?;
    let target = "aarch64-apple-darwin";
    let archive = assets.join(archive_name(target));

    for attack in ["traversal", "link"] {
        let f = File::create(&archive)?;
        let mut gz = GzEncoder::new(f, Compression::default());
        for (idx, name) in expected_files(target).into_iter().enumerate() {
            if attack == "traversal" && idx == 0 {
                write_ustar_entry(&mut gz, "../escape", b"fixture", b'0', "")?;
            } else if attack == "link" && idx == 0 {
                write_ustar_entry(&mut gz, &name, b"", b'2', "../../outside")?;
            } else {
                write_ustar_entry(&mut gz, &name, b"fixture", b'0', "")?;
            }
        }
        gz.write_all(&[0u8; 1024])?;
        gz.finish()?;

        let checksum = sha256_file(&archive)?;
        let name = archive_name(target);
        fs::write(
            assets.join(format!("{name}.sha256")),
            format!("{checksum}  {name}\n"),
        )?;

        let res = inspect_archive(target, &assets, None);
        assert!(res.is_err(), "attack {attack} must be rejected");
    }
    Ok(())
}

#[test]
fn npm_staging_requires_all_targets_before_writing() -> TestResult {
    let tmp = TempDir::new()?;
    let build = tmp.path().join("target");
    let assets = tmp.path().join("assets");
    stage_fixture_archive(&build, &assets, "aarch64-apple-darwin")?;

    let staging = tmp.path().join("npm");
    let res = stage_npm(&product_version()?, &assets, &staging, &repo_root()?);
    assert!(res.is_err());
    assert!(!staging.exists());
    Ok(())
}

#[test]
fn npm_staging_exact_pins_all_companions_and_keeps_source_manifest() -> TestResult {
    let tmp = TempDir::new()?;
    let build = tmp.path().join("target");
    let assets = tmp.path().join("assets");
    for &(target, _) in TARGETS {
        stage_fixture_archive(&build, &assets, target)?;
    }

    let root = repo_root()?;
    let version = product_version()?;
    let manifest_path = root.join("packages/vestige-mcp-npm/package.json");
    let before = fs::read(&manifest_path)?;
    let staging = tmp.path().join("npm");
    stage_npm(&version, &assets, &staging, &root)?;

    let staged_raw = fs::read_to_string(staging.join("vestige-mcp-npm/package.json"))?;
    let spec: Value = serde_json::from_str(&staged_raw)?;
    let opt_deps = spec
        .get("optionalDependencies")
        .and_then(Value::as_object)
        .ok_or("missing optionalDependencies")?;
    assert_eq!(opt_deps.len(), 5);
    assert!(
        opt_deps
            .values()
            .all(|v| v.as_str() == Some(version.as_str()))
    );

    for &(_, platform_opt) in TARGETS {
        let Some(platform) = platform_opt else {
            continue;
        };
        let expected: BTreeSet<String> = BINARIES
            .iter()
            .map(|name| {
                if platform == "win32-x64" {
                    format!("{name}.exe")
                } else {
                    (*name).to_string()
                }
            })
            .collect();
        let actual: BTreeSet<String> = fs::read_dir(staging.join(format!("mcp-{platform}/bin")))?
            .filter_map(Result::ok)
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(actual, expected);
    }

    assert_eq!(fs::read(&manifest_path)?, before);
    let prep_raw = fs::read_to_string(staging.join("preparation.json"))?;
    let prep: Value = serde_json::from_str(&prep_raw)?;
    assert_eq!(prep.get("published").and_then(Value::as_bool), Some(false));

    let err = stage_npm(&version, &assets, &staging, &root)
        .err()
        .ok_or("must reject existing dir")?;
    assert!(err.contains("already exists"), "unexpected err: {err}");
    Ok(())
}

#[test]
fn crlf_workflow_preserves_distinct_feature_arguments() -> TestResult {
    let text = concat!(
        "target: x86_64-pc-windows-msvc\r\n",
        "cargo_flags: \"--no-default-features --features proof\"\r\n",
        "target: aarch64-apple-darwin\r\n",
        "cargo_flags: \"\"\r\n",
        "cargo build -p vestige-mcp --release\r\n",
        "cargo ndk -t arm64-v8a build -p vestige-mcp --no-default-features\r\n",
    );
    let sets = release_feature_sets(text)?;
    let args: Vec<Vec<String>> = sets.into_iter().map(|(_, a)| a).collect();
    assert_eq!(
        args,
        vec![
            vec!["--no-default-features", "--features", "proof"],
            Vec::<&str>::new(),
            vec!["--no-default-features"],
        ]
    );
    Ok(())
}

#[test]
fn real_workflow_covers_default_and_minimal_release_builds() -> TestResult {
    let wf = fs::read_to_string(repo_root()?.join(".github/workflows/release-and-publish.yml"))?;
    let sets = release_feature_sets(&wf)?;
    let args: Vec<Vec<String>> = sets.into_iter().map(|(_, a)| a).collect();
    assert!(args.contains(&Vec::new()));
    assert!(args.contains(&vec!["--no-default-features".to_string()]));
    Ok(())
}

#[test]
fn missing_release_builds_refused() -> TestResult {
    let err = release_feature_sets("jobs: {}\r\n")
        .err()
        .ok_or("must reject empty workflow")?;
    assert!(
        err.contains("no release feature sets"),
        "unexpected err: {err}"
    );
    Ok(())
}

#[test]
fn absence_passes_with_exact_arguments_and_windows_line_endings() -> TestResult {
    let mut captured: Vec<String> = Vec::new();
    check_feature_set_with("minimal", &["--no-default-features".to_string()], |cmd| {
        captured = cmd.to_vec();
        Ok(CommandOutput {
            status: 101,
            combined_output:
                "error: package ID specification `reqwest` did not match any packages\r\n"
                    .to_string(),
        })
    })?;
    assert_eq!(
        captured.last().map(String::as_str),
        Some("--no-default-features")
    );
    assert!(
        !captured
            .iter()
            .any(|a| a.contains('\r') || a.contains('\n'))
    );
    Ok(())
}

#[test]
fn dependency_or_unproven_cargo_error_refused() {
    for (status, output) in [
        (0, "reqwest v0.12.0"),
        (1, "reqwest v0.12.0"),
        (101, "error: failed to download dependency"),
        (0, ""),
    ] {
        let res = check_feature_set_with("release", &[], |_| {
            Ok(CommandOutput {
                status,
                combined_output: output.to_string(),
            })
        });
        assert!(
            res.is_err(),
            "must refuse status={status} output={output:?}"
        );
    }
}

#[test]
fn url_encode_encodes_mcp_server_name() {
    assert_eq!(
        url_encode_component("io.github.samvallad33/vestige"),
        "io.github.samvallad33%2Fvestige"
    );
}
