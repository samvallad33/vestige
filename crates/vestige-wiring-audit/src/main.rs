#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "CLI wiring audit binary outputs structured file:line: rule: detail diagnostics"
)]

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use vestige_wiring_audit::{WiringAuditOptions, audit_workspace_with_options};

fn main() -> ExitCode {
    let mut workspace_root = PathBuf::from(".");
    let mut options = WiringAuditOptions::default();
    let mut args = env::args().skip(1);

    while let Some(arg) = args.next() {
        if arg == "--workspace-root" {
            let Some(val) = args.next() else {
                eprintln!(
                    "vestige-wiring-audit: error: --workspace-root requires a <path> argument"
                );
                return ExitCode::from(2);
            };
            workspace_root = PathBuf::from(val);
        } else if let Some(val) = arg.strip_prefix("--workspace-root=") {
            workspace_root = PathBuf::from(val);
        } else if arg == "--enforce-cutover" {
            options.enforce_cutover = true;
        } else if arg == "--allow-pending-cutover" {
            options.enforce_cutover = false;
        } else if arg == "--help" || arg == "-h" {
            println!(
                "Usage: vestige-wiring-audit [--workspace-root <path>] [--enforce-cutover | --allow-pending-cutover]"
            );
            return ExitCode::SUCCESS;
        } else {
            eprintln!("vestige-wiring-audit: error: unrecognized argument '{arg}'");
            return ExitCode::from(2);
        }
    }

    match audit_workspace_with_options(&workspace_root, options) {
        Ok(report) => {
            if report.is_clean() {
                println!(
                    "vestige-wiring-audit: PASS (0 findings across {} manifests and {} source files)",
                    report.scanned_manifests, report.scanned_sources
                );
                ExitCode::SUCCESS
            } else {
                for finding in &report.findings {
                    eprintln!("{finding}");
                }
                eprintln!(
                    "vestige-wiring-audit: FAIL ({} finding(s) across {} manifests and {} source files)",
                    report.findings.len(),
                    report.scanned_manifests,
                    report.scanned_sources
                );
                ExitCode::from(1)
            }
        }
        Err(err) => {
            eprintln!("vestige-wiring-audit: error: {err}");
            ExitCode::from(2)
        }
    }
}
