#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "CLI audit binary outputs structured file:line: rule: detail diagnostics"
)]

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use vestige_ast_audit::audit_workspace;

fn main() -> ExitCode {
    let mut workspace_root = PathBuf::from(".");
    let mut args = env::args().skip(1);

    while let Some(arg) = args.next() {
        if arg == "--workspace-root" {
            let Some(val) = args.next() else {
                eprintln!("vestige-ast-audit: error: --workspace-root requires a <path> argument");
                return ExitCode::from(2);
            };
            workspace_root = PathBuf::from(val);
        } else if let Some(val) = arg.strip_prefix("--workspace-root=") {
            workspace_root = PathBuf::from(val);
        } else if arg == "--help" || arg == "-h" {
            println!("Usage: vestige-ast-audit [--workspace-root <path>]");
            return ExitCode::SUCCESS;
        } else {
            eprintln!("vestige-ast-audit: error: unrecognized argument '{arg}'");
            return ExitCode::from(2);
        }
    }

    match audit_workspace(&workspace_root) {
        Ok(report) => {
            if report.is_clean() {
                println!(
                    "vestige-ast-audit: PASS (0 findings across {} scanned files)",
                    report.scanned_files
                );
                ExitCode::SUCCESS
            } else {
                for finding in &report.findings {
                    eprintln!("{finding}");
                }
                eprintln!(
                    "vestige-ast-audit: FAIL ({} finding(s) across {} scanned files)",
                    report.findings.len(),
                    report.scanned_files
                );
                ExitCode::from(1)
            }
        }
        Err(err) => {
            eprintln!("vestige-ast-audit: error: {err}");
            ExitCode::from(2)
        }
    }
}
