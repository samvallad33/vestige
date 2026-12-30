use std::env;
use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use xtask::no_reqwest::check_no_reqwest;
use xtask::release::{
    cargo_lock_version, check_version, package_archive, stage_npm, url_encode_component,
    verify_assets, verify_server_json,
};

fn write_out(msg: &str) {
    let _ = writeln!(io::stdout(), "{msg}"); // SILENT-OK: best-effort CLI stdout
}

fn write_err(msg: &str) {
    let _ = writeln!(io::stderr(), "{msg}"); // SILENT-OK: best-effort CLI stderr
}

fn workspace_root() -> PathBuf {
    env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

fn take_flag(args: &mut std::iter::Skip<env::Args>, flag: &str) -> Result<String, String> {
    args.next()
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn run() -> Result<String, String> {
    let mut args = env::args().skip(1);
    let Some(cmd) = args.next() else {
        return Err(
            "usage: xtask <check-version|archive|verify|npm|check-no-reqwest|verify-server-json|cargo-lock-version|url-encode> [args]"
                .to_string(),
        );
    };
    let root = workspace_root();

    match cmd.as_str() {
        "check-version" => {
            let mut version = String::new();
            while let Some(arg) = args.next() {
                if arg == "--version" {
                    version = take_flag(&mut args, "--version")?;
                } else if let Some(v) = arg.strip_prefix("--version=") {
                    version = v.to_string();
                } else {
                    return Err(format!("unknown flag: {arg}"));
                }
            }
            check_version(&version, &root)
        }
        "archive" => {
            let mut target = String::new();
            let mut build_root = root.join("target");
            let mut output = PathBuf::new();
            while let Some(arg) = args.next() {
                match arg.as_str() {
                    "--target" => target = take_flag(&mut args, "--target")?,
                    "--build-root" => {
                        build_root = PathBuf::from(take_flag(&mut args, "--build-root")?);
                    }
                    "--output" => output = PathBuf::from(take_flag(&mut args, "--output")?),
                    other => return Err(format!("unknown flag: {other}")),
                }
            }
            if target.is_empty() || output.as_os_str().is_empty() {
                return Err("archive requires --target and --output".to_string());
            }
            let record = package_archive(&target, &build_root, &output)?;
            serde_json::to_string(&record).map_err(|e| format!("json error: {e}"))
        }
        "verify" => {
            let mut assets = PathBuf::new();
            while let Some(arg) = args.next() {
                if arg == "--assets" {
                    assets = PathBuf::from(take_flag(&mut args, "--assets")?);
                } else {
                    return Err(format!("unknown flag: {arg}"));
                }
            }
            if assets.as_os_str().is_empty() {
                return Err("verify requires --assets".to_string());
            }
            let record = verify_assets(&assets)?;
            serde_json::to_string_pretty(&record).map_err(|e| format!("json error: {e}"))
        }
        "npm" => {
            let mut version = String::new();
            let mut assets = PathBuf::new();
            let mut output = PathBuf::new();
            while let Some(arg) = args.next() {
                match arg.as_str() {
                    "--version" => version = take_flag(&mut args, "--version")?,
                    "--assets" => assets = PathBuf::from(take_flag(&mut args, "--assets")?),
                    "--output" => output = PathBuf::from(take_flag(&mut args, "--output")?),
                    other => return Err(format!("unknown flag: {other}")),
                }
            }
            if version.is_empty() || assets.as_os_str().is_empty() || output.as_os_str().is_empty()
            {
                return Err("npm requires --version, --assets, and --output".to_string());
            }
            stage_npm(&version, &assets, &output, &root)
        }
        "check-no-reqwest" => {
            let mut workflow = root.join(".github/workflows/release-and-publish.yml");
            while let Some(arg) = args.next() {
                if arg == "--workflow" {
                    workflow = PathBuf::from(take_flag(&mut args, "--workflow")?);
                } else {
                    return Err(format!("unknown flag: {arg}"));
                }
            }
            let lines = check_no_reqwest(&root, &workflow)?;
            Ok(lines.join("\n"))
        }
        "verify-server-json" => {
            let mut version = String::new();
            let mut name = String::new();
            while let Some(arg) = args.next() {
                match arg.as_str() {
                    "--version" => version = take_flag(&mut args, "--version")?,
                    "--name" => name = take_flag(&mut args, "--name")?,
                    other => return Err(format!("unknown flag: {other}")),
                }
            }
            if version.is_empty() || name.is_empty() {
                return Err("verify-server-json requires --version and --name".to_string());
            }
            verify_server_json(&root, &version, &name)
        }
        "cargo-lock-version" => {
            let name = args
                .next()
                .ok_or_else(|| "cargo-lock-version requires <crate-name>".to_string())?;
            cargo_lock_version(&root, &name)
        }
        "url-encode" => {
            let value = args
                .next()
                .ok_or_else(|| "url-encode requires <value>".to_string())?;
            Ok(url_encode_component(&value))
        }
        other => Err(format!("unknown xtask subcommand: {other}")),
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(output) => {
            write_out(&output);
            ExitCode::SUCCESS
        }
        Err(err) => {
            write_err(&format!("Release preparation failed: {err}"));
            ExitCode::from(1)
        }
    }
}
