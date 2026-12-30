#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "CLI audit binary outputs structured file:line: rule: detail diagnostics"
)]

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use vestige_ast_audit::audit_workspace;
use vestige_ast_audit::fail_open::audit_fail_open;
use vestige_ast_audit::junit::check_junit_file;
use vestige_ast_audit::line_ceiling::{HARD_CEILING, check_line_ceiling};
use vestige_ast_audit::silent_failures::check_silent_failures;

enum Mode {
    Workspace,
    FailOpen,
    SilentFailures,
    LineCeiling,
    Junit { path: PathBuf },
}

fn main() -> ExitCode {
    let mut workspace_root = PathBuf::from(".");
    let mut mode = Mode::Workspace;
    let mut base_ref = String::from("HEAD~1");
    let mut all_new_only = false;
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
        } else if arg == "--base" {
            let Some(val) = args.next() else {
                eprintln!("vestige-ast-audit: error: --base requires a <git-ref> argument");
                return ExitCode::from(2);
            };
            base_ref = val;
        } else if let Some(val) = arg.strip_prefix("--base=") {
            base_ref = val.to_string();
        } else if arg == "--all-new-only" {
            all_new_only = true;
        } else if arg == "--fail-open-audit" {
            mode = Mode::FailOpen;
        } else if arg == "--check-silent-failures" {
            mode = Mode::SilentFailures;
        } else if arg == "--check-line-ceiling" {
            mode = Mode::LineCeiling;
        } else if arg == "--check-junit" {
            let Some(val) = args.next() else {
                eprintln!("vestige-ast-audit: error: --check-junit requires a <path> argument");
                return ExitCode::from(2);
            };
            mode = Mode::Junit {
                path: PathBuf::from(val),
            };
        } else if let Some(val) = arg.strip_prefix("--check-junit=") {
            mode = Mode::Junit {
                path: PathBuf::from(val),
            };
        } else if arg == "--help" || arg == "-h" {
            println!(
                "Usage: vestige-ast-audit [--workspace-root <path>] [--fail-open-audit] [--check-silent-failures --base <ref>] [--check-line-ceiling --base <ref> [--all-new-only]] [--check-junit <path>]"
            );
            return ExitCode::SUCCESS;
        } else {
            eprintln!("vestige-ast-audit: error: unrecognized argument '{arg}'");
            return ExitCode::from(2);
        }
    }

    match mode {
        Mode::Workspace => match audit_workspace(&workspace_root) {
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
        },
        Mode::FailOpen => match audit_fail_open(&workspace_root) {
            Ok(report) => {
                if report.is_clean() {
                    println!(
                        "vestige-ast-audit --fail-open-audit: PASS (0 findings across {} security-zone files, {} allowlisted)",
                        report.scanned_files, report.allowlisted_files
                    );
                    ExitCode::SUCCESS
                } else {
                    for finding in &report.findings {
                        eprintln!("{finding}");
                    }
                    eprintln!(
                        "vestige-ast-audit --fail-open-audit: FAIL ({} finding(s) across {} security-zone files)",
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
        },
        Mode::SilentFailures => match check_silent_failures(&workspace_root, &base_ref) {
            Ok(report) => {
                if report.findings.is_empty() {
                    println!(
                        "check-silent-failures: OK (0 new unannotated suppressions on critical paths)"
                    );
                    ExitCode::SUCCESS
                } else {
                    eprintln!(
                        "FAIL: {} new unannotated silent-failure pattern(s) detected:",
                        report.findings.len()
                    );
                    for f in report.findings.iter().take(50) {
                        eprintln!("  - {}:{} [{}]: {}", f.file, f.line, f.label, f.snippet);
                    }
                    eprintln!(
                        "Fix by propagating/logging the error or adding `// SILENT-OK: <reason>`."
                    );
                    ExitCode::from(1)
                }
            }
            Err(err) => {
                eprintln!("ERROR: {err}");
                ExitCode::from(2)
            }
        },
        Mode::LineCeiling => match check_line_ceiling(&workspace_root, &base_ref, all_new_only) {
            Ok(report) => {
                for w in &report.warnings {
                    println!(
                        "WARN: {} is {} lines (sweet spot: 250-450, hard ceiling: {HARD_CEILING})",
                        w.file, w.lines
                    );
                }
                if report.violations.is_empty() {
                    println!(
                        "check-logic-line-ceiling: OK ({} file(s) checked)",
                        report.checked_files
                    );
                    ExitCode::SUCCESS
                } else {
                    eprintln!(
                        "FAIL: {} logic .rs file(s) violate the {HARD_CEILING}-line hard ceiling:",
                        report.violations.len()
                    );
                    for v in &report.violations {
                        let delta = v
                            .prev_lines
                            .map_or_else(|| " (new file)".to_string(), |p| format!(" (was {p})"));
                        eprintln!("  - {}: {} lines{delta}", v.file, v.lines);
                    }
                    ExitCode::from(1)
                }
            }
            Err(err) => {
                eprintln!("ERROR: {err}");
                ExitCode::from(2)
            }
        },
        Mode::Junit { path } => match check_junit_file(&path) {
            Ok(report) => {
                println!(
                    "[check-nextest-junit] tests={} failures={} errors={} skipped={}",
                    report.total_tests,
                    report.total_failures,
                    report.total_errors,
                    report.skipped_cases.len()
                );
                for case in &report.skipped_cases {
                    eprintln!("[check-nextest-junit] UNEXPECTED SKIP: {case}");
                }
                if report.is_passing() {
                    ExitCode::SUCCESS
                } else {
                    ExitCode::from(1)
                }
            }
            Err(err) => {
                eprintln!("ERROR: {err}");
                ExitCode::from(1)
            }
        },
    }
}
