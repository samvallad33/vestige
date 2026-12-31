//! Shell AST security analysis powered by `brush-parser`.
//!
//! Replaces string-splitting shell inspection with full POSIX/bash AST
//! traversal for static/dynamic write-target extraction, `git` history/bypass
//! detection, control-plane protection, and strict CLI help matching.

use std::io::Cursor;

use brush_parser::ast::{
    self, Command, CommandPrefixOrSuffixItem, CompoundCommand, IoFileRedirectKind,
    IoFileRedirectTarget, IoRedirect, RedirectList, SimpleCommand,
};
use brush_parser::{Parser, ParserOptions};

#[path = "shell_ast/indirect.rs"]
mod indirect;
#[path = "shell_ast/substitutions.rs"]
mod substitutions;
#[path = "shell_ast/targets.rs"]
mod targets;
#[path = "shell_ast/unwrap.rs"]
mod unwrap;
#[path = "shell_ast/walk.rs"]
mod walk;
use indirect::{
    feeds_stdin, is_posix_shell, parse_script_word, piped_literal_script, reads_script_from_stdin,
    walk_stdin_script,
};
use substitutions::{
    walk_as_word, walk_in_subshell, walk_redirect_values, walk_test_expr, walk_value_text,
};
pub use targets::*;
use unwrap::{
    find_dash_c_script, inspect_io_redirect, unwrap_env, unwrap_nice, unwrap_simple_prefix,
    unwrap_stdbuf, unwrap_sudo, unwrap_timeout,
};
use walk::{git_subcommand, is_short_flag_with_n, parse_into, walk_compound_list};

const MAX_WRAPPER_DEPTH: usize = 4;

/// Structured summary extracted from parsing a shell command with `brush-parser`.
#[derive(Debug, Default, Clone)]
pub struct ShellAnalysis {
    pub parse_failed: bool,
    pub has_dynamic_write: bool,
    pub write_targets: Vec<String>,
    pub simple_commands: Vec<ParsedCommand>,
    pub export_or_env_vars: Vec<String>,
    /// Targets written by a child shell started before any `cd`: no `cd` prefix applies.
    pub unprefixed_targets: Vec<String>,
    /// Index in `write_targets` where the first top-level `cd`/`pushd` takes effect.
    pub write_targets_before_cd: Option<usize>,
}

/// One unwrapped simple command invocation observed anywhere in the AST.
#[derive(Debug, Clone)]
pub struct ParsedCommand {
    pub env_assignments: Vec<String>,
    pub words: Vec<String>,
    /// Run by a child shell (substitution or subshell), not as a statement of this sequence.
    pub in_subshell: bool,
}

impl ParsedCommand {
    fn is_cd(&self) -> bool {
        !self.in_subshell
            && self
                .words
                .first()
                .is_some_and(|w| w == "cd" || w == "pushd")
    }
}

/// Parse `command` with `brush-parser` and recursively analyze all subshells,
/// pipelines, compound blocks, function bodies, redirections, wrappers, and nested
/// `-c` shell scripts. Fails closed (`parse_failed = true`, `has_dynamic_write = true`)
/// if parsing fails.
pub fn analyze_shell(command: &str) -> ShellAnalysis {
    let mut analysis = ShellAnalysis::default();
    if command.trim().is_empty() {
        return analysis;
    }
    parse_into(command, 0, &mut analysis);
    analysis
}

/// Extract static write targets plus whether the command contains any dynamic,
/// process-substitution, `eval`, or unparseable write target (`fail closed`).
pub fn extract_write_targets(command: &str) -> (Vec<String>, bool) {
    let analysis = analyze_shell(command);
    let has_dynamic_write = analysis.has_dynamic_write;
    let targets = write_targets_from_analysis(&analysis);
    (targets, has_dynamic_write)
}

/// Apply `cd`/`pushd` relative-path prefixing to a previously computed [`ShellAnalysis`].
pub fn write_targets_from_analysis(analysis: &ShellAnalysis) -> Vec<String> {
    let mut targets = analysis.write_targets.clone();
    // `cmd_before; cd dir && write x` leaves `cmd_before`'s targets alone and writes `dir/x`.
    let mut cds = analysis.simple_commands.iter().filter(|c| c.is_cd());
    if let (Some(cd), None) = (cds.next(), cds.next())
        && let Some(dir) = cd.words.get(1).filter(|d| !d.starts_with(['-', '~', '$']))
    {
        let dir = dir.trim_end_matches(['/', '\\']).to_string();
        let start = analysis
            .write_targets_before_cd
            .unwrap_or(0)
            .min(targets.len());
        if let Some(after_cd) = targets.get_mut(start..) {
            for t in after_cd {
                if !t.starts_with(['/', '~', '$']) && t.as_bytes().get(1) != Some(&b':') {
                    *t = format!("{dir}/{t}");
                }
            }
        }
    }
    let mut deduped = Vec::with_capacity(targets.len() + analysis.unprefixed_targets.len());
    for target in targets
        .into_iter()
        .chain(analysis.unprefixed_targets.iter().cloned())
    {
        if !deduped.contains(&target) {
            deduped.push(target);
        }
    }
    deduped
}

/// True when any parsed command in `command` (including wrappers and `-c` scripts)
/// invokes `git ... commit`.
pub fn is_git_commit_ast(command: &str) -> bool {
    let analysis = analyze_shell(command);
    analysis.simple_commands.iter().any(|cmd| {
        git_subcommand(&cmd.words).is_some_and(|(sub, _)| sub.eq_ignore_ascii_case("commit"))
    })
}

/// True when any parsed command in `command` invokes `git checkout`, `git switch`, or `git merge`.
pub fn is_git_checkout_or_merge_ast(command: &str) -> bool {
    let analysis = analyze_shell(command);
    analysis.simple_commands.iter().any(|cmd| {
        git_subcommand(&cmd.words).is_some_and(|(sub, _)| {
            matches!(
                sub.to_ascii_lowercase().as_str(),
                "checkout" | "switch" | "merge"
            )
        })
    })
}

/// True when any parsed command in `command` mutates git commit history.
pub fn is_git_history_write_ast(command: &str) -> bool {
    let analysis = analyze_shell(command);
    analysis.simple_commands.iter().any(|cmd| {
        git_subcommand(&cmd.words).is_some_and(|(sub, _)| {
            matches!(
                sub.to_ascii_lowercase().as_str(),
                "commit" | "commit-tree" | "cherry-pick" | "am" | "revert" | "merge"
            )
        })
    })
}

/// True iff the entire shell input parses cleanly into a single simple command
/// with zero writes, zero dynamic targets, and `--help` / `-h` / `help`.
/// Prevents chained payloads like `cargo --help && rm foo` from unlocking gates.
pub fn is_pure_cli_help_ast(command: &str) -> bool {
    let analysis = analyze_shell(command);
    if analysis.parse_failed
        || analysis.has_dynamic_write
        || !write_targets_from_analysis(&analysis).is_empty()
        || analysis.simple_commands.len() != 1
    {
        return false;
    }
    let Some(cmd) = analysis.simple_commands.first() else {
        return false;
    };
    let exe = cmd.words.first().map_or_default(|w| exe_basename(w));
    let tail = cmd.words.get(1..).unwrap_or(&[]);
    let is_interp = matches!(
        exe.as_str(),
        "sh" | "bash"
            | "zsh"
            | "dash"
            | "fish"
            | "cmd"
            | "powershell"
            | "pwsh"
            | "python"
            | "python3"
            | "py"
            | "node"
            | "perl"
            | "ruby"
    );
    if is_interp
        && tail.iter().any(|arg| {
            let low = arg.to_ascii_lowercase();
            matches!(
                low.as_str(),
                "-c" | "-e" | "--eval" | "-command" | "-encodedcommand" | "-enc" | "-ec"
            ) || low.starts_with("-c=")
                || low.starts_with("-e=")
                || low.starts_with("--eval=")
        })
    {
        return false;
    }
    tail.iter()
        .any(|arg| arg == "--help" || arg == "-h" || arg == "--version")
}

/// Detect shell attempts to touch `.serve.control`, spawn `--control-plane`,
/// override `VESTIGE_BIN` / `GIT_CONFIG_*` / `core.hooksPath`, run `git commit-tree`,
/// or pass `--no-verify` / `-n` to mutating git subcommands.
pub fn detect_git_or_control_bypass_ast(command: &str) -> Option<String> {
    let analysis = analyze_shell(command);
    let any_token_control = analysis.simple_commands.iter().any(|cmd| {
        cmd.words
            .iter()
            .chain(cmd.env_assignments.iter())
            .any(|tok| {
                let low = tok.to_ascii_lowercase();
                low.contains(".serve.control") || low.contains("vestige-attach/1")
            })
    });
    if any_token_control {
        return Some(
            "Vestige Security Gate [OP-CONTROL-PLANE]: Direct shell access to `.serve.control` or control-plane IPC handshakes is forbidden."
                .to_string(),
        );
    }

    let global_env_bypass = analysis.export_or_env_vars.iter().any(|var| {
        let low = var.to_ascii_lowercase();
        low.starts_with("vestige_bin=")
            || low.starts_with("git_config_parameters=")
            || low.starts_with("git_config_count=")
    });

    for cmd in &analysis.simple_commands {
        let Some(first) = cmd.words.first() else {
            continue;
        };
        let exe = exe_basename(first);
        if matches!(exe.as_str(), "vestige-mcp" | "vestige")
            && cmd.words.iter().any(|w| w == "--control-plane")
        {
            return Some(
                "Vestige Security Gate [OP-CONTROL-PLANE]: Agent shell invocation of `--control-plane` is forbidden."
                    .to_string(),
            );
        }

        if exe == "git" {
            let local_env_bypass = cmd.env_assignments.iter().any(|assign| {
                let low = assign.to_ascii_lowercase();
                low.starts_with("vestige_bin=")
                    || low.starts_with("git_config_parameters=")
                    || low.starts_with("git_config_count=")
            });
            if local_env_bypass || global_env_bypass {
                return Some(
                    "Vestige Security Gate [OP-GIT-BYPASS]: Overriding `VESTIGE_BIN` or `GIT_CONFIG_*` on git commands is forbidden."
                        .to_string(),
                );
            }
            if let Some(msg) = check_git_command_bypass(&cmd.words) {
                return Some(msg);
            }
        }
    }

    if analysis.parse_failed {
        let low = command.to_ascii_lowercase();
        if low.contains(".serve.control")
            || low.contains("vestige-attach/1")
            || low.contains("--control-plane")
        {
            return Some(
                "Vestige Security Gate [OP-CONTROL-PLANE]: Blocked unparseable shell command referencing restricted control-plane token/flag."
                    .to_string(),
            );
        }
        if low.contains("core.hookspath")
            || low.contains("vestige_bin=")
            || low.contains("git_config_parameters=")
            || low.contains("git_config_count=")
            || low.contains("commit-tree")
            || low.contains("--no-verify")
        {
            return Some(
                "Vestige Security Gate [OP-GIT-BYPASS]: Blocked unparseable shell command referencing git hook/config bypass."
                    .to_string(),
            );
        }
    }

    None
}

fn check_git_command_bypass(words: &[String]) -> Option<String> {
    let mut idx = 1usize;
    let mut subcmd = "";
    while let Some(w) = words.get(idx) {
        let low = w.to_ascii_lowercase();
        if low.contains("core.hookspath") {
            return Some(
                "Vestige Security Gate [OP-GIT-BYPASS]: Overriding `core.hooksPath` to bypass Vestige git hooks is forbidden."
                    .to_string(),
            );
        }
        if matches!(
            w.as_str(),
            "-C" | "-c" | "--git-dir" | "--work-tree" | "--namespace" | "--config-env"
        ) {
            if let Some(next_val) = words.get(idx + 1)
                && next_val.to_ascii_lowercase().contains("core.hookspath")
            {
                return Some(
                    "Vestige Security Gate [OP-GIT-BYPASS]: Overriding `core.hooksPath` to bypass Vestige git hooks is forbidden."
                        .to_string(),
                );
            }
            idx += 2;
            continue;
        }
        if w.starts_with("--git-dir=")
            || w.starts_with("--work-tree=")
            || w.starts_with("--namespace=")
            || w.starts_with("--config-env=")
        {
            idx += 1;
            continue;
        }
        if w.starts_with('-') {
            idx += 1;
            continue;
        }
        subcmd = w.as_str();
        idx += 1;
        break;
    }

    if subcmd.eq_ignore_ascii_case("config") {
        for arg in words.get(idx..).unwrap_or(&[]) {
            if arg.to_ascii_lowercase().contains("core.hookspath") {
                return Some(
                    "Vestige Security Gate [OP-GIT-BYPASS]: Overriding `core.hooksPath` to bypass Vestige git hooks is forbidden."
                        .to_string(),
                );
            }
        }
    }

    if subcmd.eq_ignore_ascii_case("commit-tree") {
        return Some(
            "Vestige Security Gate [OP-GIT-BYPASS]: Plumbing `git commit-tree` bypasses commit-msg and pre-commit provenance hooks; use `git commit`."
                .to_string(),
        );
    }

    if matches!(
        subcmd.to_ascii_lowercase().as_str(),
        "commit" | "merge" | "cherry-pick" | "push" | "am"
    ) {
        let sub_args = words.get(idx..).unwrap_or(&[]);
        let mut sidx = 0usize;
        while let Some(arg) = sub_args.get(sidx) {
            if arg == "--" {
                break;
            }
            if matches!(
                arg.as_str(),
                "-m" | "-F"
                    | "-C"
                    | "-c"
                    | "-t"
                    | "--message"
                    | "--file"
                    | "--author"
                    | "--template"
                    | "--date"
            ) {
                sidx += 2;
                continue;
            }
            if arg.starts_with("-m")
                || arg.starts_with("-F")
                || arg.starts_with("-C")
                || arg.starts_with("-c")
                || arg.starts_with("-t")
                || arg.starts_with("--message=")
                || arg.starts_with("--file=")
                || arg.starts_with("--author=")
                || arg.starts_with("--template=")
                || arg.starts_with("--date=")
            {
                sidx += 1;
                continue;
            }
            if arg == "--no-verify"
                || (subcmd.eq_ignore_ascii_case("commit") && is_short_flag_with_n(arg))
            {
                return Some(
                    "Vestige Security Gate [OP-GIT-BYPASS]: `--no-verify` / `-n` is forbidden on git commands."
                        .to_string(),
                );
            }
            sidx += 1;
        }
    }
    None
}
