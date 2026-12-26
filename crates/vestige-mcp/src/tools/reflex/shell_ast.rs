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

const MAX_WRAPPER_DEPTH: usize = 4;

/// Structured summary extracted from parsing a shell command with `brush-parser`.
#[derive(Debug, Default, Clone)]
pub struct ShellAnalysis {
    pub parse_failed: bool,
    pub has_dynamic_write: bool,
    pub write_targets: Vec<String>,
    pub simple_commands: Vec<ParsedCommand>,
    pub export_or_env_vars: Vec<String>,
}

/// One unwrapped simple command invocation observed anywhere in the AST.
#[derive(Debug, Clone)]
pub struct ParsedCommand {
    pub env_assignments: Vec<String>,
    pub words: Vec<String>,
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
    // `cd dir && write x` writes dir/x.
    let mut cds = analysis
        .simple_commands
        .iter()
        .enumerate()
        .filter(|(_, c)| c.words.first().is_some_and(|w| w == "cd" || w == "pushd"));
    if let (Some((0, cd)), None) = (cds.next(), cds.next())
        && let Some(dir) = cd.words.get(1).filter(|d| !d.starts_with(['-', '~', '$']))
    {
        let dir = dir.trim_end_matches(['/', '\\']).to_string();
        for t in &mut targets {
            if !t.starts_with(['/', '~', '$']) && t.as_bytes().get(1) != Some(&b':') {
                *t = format!("{dir}/{t}");
            }
        }
    }
    targets
}

/// True when any parsed command in `command` (including wrappers and `-c` scripts)
/// invokes `git ... commit`.
pub fn is_git_commit_ast(command: &str) -> bool {
    let analysis = analyze_shell(command);
    analysis.simple_commands.iter().any(|cmd| {
        git_subcommand(&cmd.words).is_some_and(|(sub, _)| sub.eq_ignore_ascii_case("commit"))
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
        || !analysis.write_targets.is_empty()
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
                "-m" | "-F" | "-C" | "-c" | "-t" | "--message" | "--file" | "--author" | "--template"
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

fn is_short_flag_with_n(arg: &str) -> bool {
    if !arg.starts_with('-') || arg.starts_with("--") || arg.len() < 2 {
        return false;
    }
    arg.chars().skip(1).any(|c| c == 'n')
}

fn git_subcommand(words: &[String]) -> Option<(&str, usize)> {
    let first = words.first()?;
    if exe_basename(first) != "git" {
        return None;
    }
    let mut i = 1usize;
    while let Some(w) = words.get(i) {
        if matches!(
            w.as_str(),
            "-C" | "-c" | "--git-dir" | "--work-tree" | "--namespace" | "--config-env"
        ) {
            i += 2;
            continue;
        }
        if w.starts_with('-') {
            i += 1;
            continue;
        }
        return Some((w.as_str(), i + 1));
    }
    None
}

fn parse_into(script: &str, depth: usize, analysis: &mut ShellAnalysis) {
    if depth > MAX_WRAPPER_DEPTH {
        analysis.has_dynamic_write = true;
        return;
    }
    let mut parser = Parser::new(Cursor::new(script.as_bytes()), &ParserOptions::default());
    if let Ok(program) = parser.parse_program() {
        for cmd_list in &program.complete_commands {
            walk_compound_list(cmd_list, depth, analysis);
        }
    } else {
        analysis.parse_failed = true;
        analysis.has_dynamic_write = true;
    }
}

fn walk_compound_list(list: &ast::CompoundList, depth: usize, analysis: &mut ShellAnalysis) {
    for item in &list.0 {
        walk_and_or_list(&item.0, depth, analysis);
    }
}

fn walk_and_or_list(list: &ast::AndOrList, depth: usize, analysis: &mut ShellAnalysis) {
    walk_pipeline(&list.first, depth, analysis);
    for extra in &list.additional {
        match extra {
            ast::AndOr::And(p) | ast::AndOr::Or(p) => walk_pipeline(p, depth, analysis),
        }
    }
}

fn walk_pipeline(pipeline: &ast::Pipeline, depth: usize, analysis: &mut ShellAnalysis) {
    for cmd in &pipeline.seq {
        walk_command(cmd, depth, analysis);
    }
}

fn walk_command(cmd: &Command, depth: usize, analysis: &mut ShellAnalysis) {
    match cmd {
        Command::Simple(simple) => walk_simple_command(simple, depth, analysis),
        Command::Compound(compound, redirects) => {
            if let Some(redir_list) = redirects {
                walk_redirect_list(redir_list, depth, analysis);
            }
            walk_compound_command(compound, depth, analysis);
        }
        Command::Function(func_def) => {
            if let Some(redir_list) = &func_def.body.1 {
                walk_redirect_list(redir_list, depth, analysis);
            }
            walk_compound_command(&func_def.body.0, depth, analysis);
        }
    }
}

fn walk_compound_command(cmd: &CompoundCommand, depth: usize, analysis: &mut ShellAnalysis) {
    match cmd {
        CompoundCommand::Arithmetic(_) | CompoundCommand::ExtendedTest(_) => {}
        CompoundCommand::ArithmeticForClause(c) => {
            walk_compound_list(&c.body.list, depth, analysis);
        }
        CompoundCommand::BraceGroup(c) => walk_compound_list(&c.list, depth, analysis),
        CompoundCommand::Subshell(c) => walk_compound_list(&c.list, depth, analysis),
        CompoundCommand::ForClause(c) => walk_compound_list(&c.body.list, depth, analysis),
        CompoundCommand::CaseClause(c) => {
            for item in &c.cases {
                if let Some(inner) = &item.cmd {
                    walk_compound_list(inner, depth, analysis);
                }
            }
        }
        CompoundCommand::IfClause(c) => {
            walk_compound_list(&c.condition, depth, analysis);
            walk_compound_list(&c.then, depth, analysis);
            if let Some(elses) = &c.elses {
                for ec in elses {
                    if let Some(cond) = &ec.condition {
                        walk_compound_list(cond, depth, analysis);
                    }
                    walk_compound_list(&ec.body, depth, analysis);
                }
            }
        }
        CompoundCommand::WhileClause(c) | CompoundCommand::UntilClause(c) => {
            walk_compound_list(&c.0, depth, analysis);
            walk_compound_list(&c.1.list, depth, analysis);
        }
        CompoundCommand::Coprocess(c) => walk_command(&c.body, depth, analysis),
    }
}

fn walk_redirect_list(list: &RedirectList, depth: usize, analysis: &mut ShellAnalysis) {
    for redir in &list.0 {
        inspect_io_redirect(redir, depth, analysis);
    }
}

fn walk_simple_command(simple: &SimpleCommand, depth: usize, analysis: &mut ShellAnalysis) {
    let mut raw_assignments: Vec<String> = Vec::new();
    let mut raw_words: Vec<String> = Vec::new();

    if let Some(prefix) = &simple.prefix {
        for item in &prefix.0 {
            match item {
                CommandPrefixOrSuffixItem::IoRedirect(redir) => {
                    inspect_io_redirect(redir, depth, analysis);
                }
                CommandPrefixOrSuffixItem::Word(word) => raw_words.push(word.value.clone()),
                CommandPrefixOrSuffixItem::AssignmentWord(_, word) => {
                    raw_assignments.push(unquote_word(&word.value));
                }
                CommandPrefixOrSuffixItem::ProcessSubstitution(_, subshell) => {
                    analysis.has_dynamic_write = true;
                    walk_compound_list(&subshell.list, depth, analysis);
                }
            }
        }
    }

    if let Some(word) = &simple.word_or_name {
        raw_words.push(word.value.clone());
    }

    if let Some(suffix) = &simple.suffix {
        for item in &suffix.0 {
            match item {
                CommandPrefixOrSuffixItem::IoRedirect(redir) => {
                    inspect_io_redirect(redir, depth, analysis);
                }
                CommandPrefixOrSuffixItem::Word(word) => raw_words.push(word.value.clone()),
                CommandPrefixOrSuffixItem::AssignmentWord(_, word) => {
                    if raw_words.is_empty() {
                        raw_assignments.push(unquote_word(&word.value));
                    } else {
                        raw_words.push(word.value.clone());
                    }
                }
                CommandPrefixOrSuffixItem::ProcessSubstitution(_, subshell) => {
                    analysis.has_dynamic_write = true;
                    walk_compound_list(&subshell.list, depth, analysis);
                }
            }
        }
    }

    if raw_words.is_empty() {
        for assign in raw_assignments {
            analysis.export_or_env_vars.push(assign);
        }
        return;
    }

    for raw_w in &raw_words {
        if raw_w.contains("$(") || raw_w.contains('`') {
            let subs = extract_embedded_substitutions(raw_w);
            if !subs.is_empty() {
                analysis.has_dynamic_write = true;
                for inner in subs {
                    if depth < MAX_WRAPPER_DEPTH {
                        parse_into(&inner, depth + 1, analysis);
                    }
                }
            }
        }
    }
    process_unwrapped_command(raw_assignments, &raw_words, depth, analysis);
}

fn extract_embedded_substitutions(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = raw.as_bytes();
    let mut i = 0usize;
    let mut in_single = false;
    let mut in_double = false;
    while i < bytes.len() {
        let b = bytes.get(i).copied().unwrap_or_default();
        if b == b'\\' && !in_single {
            i += 2;
            continue;
        }
        if b == b'\'' && !in_double {
            in_single = !in_single;
            i += 1;
            continue;
        }
        if b == b'"' && !in_single {
            in_double = !in_double;
            i += 1;
            continue;
        }
        if in_single {
            i += 1;
            continue;
        }
        if b == b'$' && bytes.get(i + 1) == Some(&b'(') {
            // Skip POSIX arithmetic expansion `$((...))`.
            if bytes.get(i + 2) == Some(&b'(') {
                let mut depth = 2usize;
                let mut j = i + 3;
                while j < bytes.len() && depth > 0 {
                    match bytes.get(j) {
                        Some(b'(') => depth += 1,
                        Some(b')') => depth -= 1,
                        _ => {}
                    }
                    j += 1;
                }
                i = j;
                continue;
            }
            let start = i + 2;
            let mut depth = 1usize;
            let mut j = start;
            while j < bytes.len() && depth > 0 {
                match bytes.get(j) {
                    Some(b'(') => depth += 1,
                    Some(b')') => depth -= 1,
                    _ => {}
                }
                j += 1;
            }
            if depth == 0
                && let Some(inner) = raw.get(start..j.saturating_sub(1))
                && !inner.trim().is_empty()
            {
                out.push(inner.to_string());
            }
            i = j;
            continue;
        }
        if b == b'`' {
            let start = i + 1;
            let mut j = start;
            while j < bytes.len() && bytes.get(j) != Some(&b'`') {
                j += 1;
            }
            if j < bytes.len()
                && let Some(inner) = raw.get(start..j)
                && !inner.trim().is_empty()
            {
                out.push(inner.to_string());
            }
            i = j + 1;
            continue;
        }
        i += 1;
    }
    out
}

fn process_unwrapped_command(
    mut env_assignments: Vec<String>,
    raw_words: &[String],
    depth: usize,
    analysis: &mut ShellAnalysis,
) {
    if depth > MAX_WRAPPER_DEPTH {
        analysis.has_dynamic_write = true;
        return;
    }

    let mut unquoted: Vec<String> = raw_words.iter().map(|w| unquote_word(w)).collect();
    let mut raw_slice = raw_words;

    let mut hops = 0usize;
    while hops < MAX_WRAPPER_DEPTH {
        let Some(head) = unquoted.first() else {
            return;
        };
        let exe = exe_basename(head);
        let skip = match exe.as_str() {
            "env" => unwrap_env(&unquoted, &mut env_assignments),
            "timeout" => unwrap_timeout(&unquoted),
            "sudo" => unwrap_sudo(&unquoted),
            "nice" => unwrap_nice(&unquoted),
            "stdbuf" => unwrap_stdbuf(&unquoted),
            "nohup" | "command" | "exec" => unwrap_simple_prefix(&unquoted, exe.as_str()),
            _ => 0,
        };
        if skip == 0 || skip >= unquoted.len() {
            break;
        }
        unquoted.drain(..skip);
        raw_slice = raw_slice.get(skip..).unwrap_or(&[]);
        hops += 1;
    }

    let Some(cmd_name) = unquoted.first() else {
        return;
    };
    let exe = exe_basename(cmd_name);

    if exe == "export" {
        for arg in unquoted.get(1..).unwrap_or(&[]) {
            if !arg.starts_with('-') && arg.contains('=') {
                analysis.export_or_env_vars.push(arg.clone());
            }
        }
    }

    if exe == "eval" {
        analysis.has_dynamic_write = true;
    }

    if matches!(exe.as_str(), "sh" | "bash" | "zsh" | "dash" | "ksh" | "ash")
        && let Some((script_raw, script_unquoted)) = find_dash_c_script(raw_slice, &unquoted)
    {
        if word_has_dynamic_expansion(&script_raw) {
            // Double-quoted outer `-c` script with `$` still gets parsed so static bypasses
            // or dynamic redirect targets inside it are classified accurately.
            if script_unquoted.trim().starts_with('$') || script_unquoted.trim().starts_with('`') {
                analysis.has_dynamic_write = true;
            } else {
                analysis.has_dynamic_write = true;
                parse_into(&script_unquoted, depth + 1, analysis);
            }
        } else {
            parse_into(&script_unquoted, depth + 1, analysis);
        }
    }

    extract_mutating_command_targets(&exe, raw_slice, &unquoted, analysis);

    analysis.simple_commands.push(ParsedCommand {
        env_assignments,
        words: unquoted,
    });
}

fn find_dash_c_script(raw_words: &[String], unquoted: &[String]) -> Option<(String, String)> {
    let mut i = 1usize;
    let mut saw_c = false;
    while let Some(arg) = unquoted.get(i) {
        if saw_c {
            let raw = raw_words.get(i).cloned().unwrap_or_default();
            return Some((raw, arg.clone()));
        }
        if arg == "--" {
            return None;
        }
        if matches!(arg.as_str(), "-o" | "+o" | "-O" | "+O") {
            i += 2;
            continue;
        }
        if arg == "-c" || (arg.starts_with('-') && !arg.starts_with("--") && arg.contains('c')) {
            saw_c = true;
            i += 1;
            continue;
        }
        if arg.starts_with('-') {
            i += 1;
            continue;
        }
        return None;
    }
    None
}

fn unwrap_env(words: &[String], env_assignments: &mut Vec<String>) -> usize {
    let mut i = 1usize;
    while let Some(w) = words.get(i) {
        if w == "--" {
            return i + 1;
        }
        if matches!(w.as_str(), "-u" | "-C" | "-S" | "--unset" | "--chdir") {
            i += 2;
            continue;
        }
        if w.starts_with('-') {
            i += 1;
            continue;
        }
        if is_env_assignment(w) {
            env_assignments.push(w.clone());
            i += 1;
            continue;
        }
        return i;
    }
    0
}

fn unwrap_timeout(words: &[String]) -> usize {
    let mut i = 1usize;
    let mut took_duration = false;
    while let Some(w) = words.get(i) {
        if w == "--" {
            i += 1;
            continue;
        }
        if matches!(w.as_str(), "-s" | "-k" | "--signal" | "--kill-after") {
            i += 2;
            continue;
        }
        if w.starts_with('-') {
            i += 1;
            continue;
        }
        if !took_duration {
            took_duration = true;
            i += 1;
            continue;
        }
        return i;
    }
    0
}

fn unwrap_sudo(words: &[String]) -> usize {
    let mut i = 1usize;
    while let Some(w) = words.get(i) {
        if w == "--" {
            return i + 1;
        }
        if matches!(
            w.as_str(),
            "-u" | "-g" | "-C" | "-p" | "-r" | "-t" | "-h" | "-U"
        ) {
            i += 2;
            continue;
        }
        if w.starts_with('-') {
            i += 1;
            continue;
        }
        return i;
    }
    0
}

fn unwrap_nice(words: &[String]) -> usize {
    let mut i = 1usize;
    while let Some(w) = words.get(i) {
        if w == "--" {
            return i + 1;
        }
        if w == "-n" || w == "--adjustment" {
            i += 2;
            continue;
        }
        if w.starts_with('-') {
            i += 1;
            continue;
        }
        return i;
    }
    0
}

fn unwrap_stdbuf(words: &[String]) -> usize {
    let mut i = 1usize;
    while let Some(w) = words.get(i) {
        if w == "--" {
            return i + 1;
        }
        if matches!(w.as_str(), "-i" | "-o" | "-e") {
            i += 2;
            continue;
        }
        if w.starts_with('-') {
            i += 1;
            continue;
        }
        return i;
    }
    0
}

fn unwrap_simple_prefix(words: &[String], wrapper: &str) -> usize {
    let mut i = 1usize;
    while let Some(w) = words.get(i) {
        if w == "--" {
            return i + 1;
        }
        if wrapper == "exec" && w == "-a" {
            i += 2;
            continue;
        }
        if w.starts_with('-') {
            i += 1;
            continue;
        }
        return i;
    }
    0
}

fn is_env_assignment(word: &str) -> bool {
    let Some((name, _)) = word.split_once('=') else {
        return false;
    };
    !name.is_empty()
        && name
            .bytes()
            .enumerate()
            .all(|(idx, b)| b == b'_' || b.is_ascii_alphabetic() || (idx > 0 && b.is_ascii_digit()))
}

fn inspect_io_redirect(redir: &IoRedirect, depth: usize, analysis: &mut ShellAnalysis) {
    match redir {
        IoRedirect::File(_, kind, target) => {
            let is_mutating = matches!(
                kind,
                IoFileRedirectKind::Write
                    | IoFileRedirectKind::Append
                    | IoFileRedirectKind::ReadAndWrite
                    | IoFileRedirectKind::Clobber
            );
            if !is_mutating {
                return;
            }
            match target {
                IoFileRedirectTarget::Filename(word) => {
                    record_target_word(&word.value, analysis);
                }
                IoFileRedirectTarget::ProcessSubstitution(_, subshell) => {
                    analysis.has_dynamic_write = true;
                    walk_compound_list(&subshell.list, depth, analysis);
                }
                IoFileRedirectTarget::Duplicate(word) => {
                    if word_has_dynamic_expansion(&word.value) {
                        analysis.has_dynamic_write = true;
                    }
                }
                IoFileRedirectTarget::Fd(_) => {}
            }
        }
        IoRedirect::OutputAndError(word, _) => {
            record_target_word(&word.value, analysis);
        }
        IoRedirect::HereDocument(_, _) | IoRedirect::HereString(_, _) => {}
    }
}

fn extract_mutating_command_targets(
    exe: &str,
    raw_words: &[String],
    unquoted: &[String],
    analysis: &mut ShellAnalysis,
) {
    let args = unquoted.get(1..).unwrap_or(&[]);
    let raw_args = raw_words.get(1..).unwrap_or(&[]);
    match exe {
        "tee" | "touch" | "rm" | "unlink" => {
            let mut after_dashdash = false;
            for (raw, clean) in raw_args.iter().zip(args.iter()) {
                if !after_dashdash && clean == "--" {
                    after_dashdash = true;
                    continue;
                }
                if !after_dashdash && clean.starts_with('-') {
                    continue;
                }
                record_target_word(raw, analysis);
            }
        }
        "truncate" => {
            let mut skip_next = false;
            let mut after_dashdash = false;
            for (raw, clean) in raw_args.iter().zip(args.iter()) {
                if skip_next {
                    skip_next = false;
                    continue;
                }
                if !after_dashdash && clean == "--" {
                    after_dashdash = true;
                    continue;
                }
                if !after_dashdash
                    && matches!(clean.as_str(), "-s" | "-r" | "--size" | "--reference")
                {
                    skip_next = true;
                    continue;
                }
                if !after_dashdash && clean.starts_with('-') {
                    continue;
                }
                record_target_word(raw, analysis);
            }
        }
        "chmod" | "chown" => {
            let mut after_dashdash = false;
            let mut took_spec = false;
            for (raw, clean) in raw_args.iter().zip(args.iter()) {
                if !after_dashdash && clean == "--" {
                    after_dashdash = true;
                    continue;
                }
                if !after_dashdash && clean.starts_with('-') {
                    continue;
                }
                if !took_spec {
                    took_spec = true;
                    continue;
                }
                record_target_word(raw, analysis);
            }
        }
        "cp" | "mv" | "install" => {
            let mut target_dir_raw: Option<&String> = None;
            let mut positionals: Vec<&String> = Vec::new();
            let mut take_t = false;
            let mut skip_next = false;
            let mut after_dashdash = false;
            for (raw, clean) in raw_args.iter().zip(args.iter()) {
                if take_t {
                    take_t = false;
                    target_dir_raw = Some(raw);
                    continue;
                }
                if skip_next {
                    skip_next = false;
                    continue;
                }
                if !after_dashdash && clean == "--" {
                    after_dashdash = true;
                    continue;
                }
                if !after_dashdash && matches!(clean.as_str(), "-t" | "--target-directory") {
                    take_t = true;
                    continue;
                }
                if !after_dashdash
                    && let Some(dir) = clean.strip_prefix("--target-directory=")
                    && !dir.is_empty()
                {
                    target_dir_raw = Some(raw);
                    continue;
                }
                if !after_dashdash && matches!(clean.as_str(), "-S" | "--suffix") {
                    skip_next = true;
                    continue;
                }
                if !after_dashdash && clean.starts_with('-') {
                    continue;
                }
                positionals.push(raw);
            }
            if let Some(dir_raw) = target_dir_raw {
                let cleaned_dir = unquote_word(dir_raw);
                if let Some(stripped) = cleaned_dir.strip_prefix("--target-directory=") {
                    if word_has_dynamic_expansion(dir_raw) {
                        analysis.has_dynamic_write = true;
                    } else {
                        push_static_target(stripped, analysis);
                    }
                } else {
                    record_target_word(dir_raw, analysis);
                }
            } else if let Some(last) = positionals.last() {
                record_target_word(last, analysis);
            }
        }
        "sed" => {
            let mut in_place = false;
            let mut has_expr_flag = false;
            let mut skip_next = false;
            let mut positionals: Vec<&String> = Vec::new();
            let mut after_dashdash = false;
            for (raw, clean) in raw_args.iter().zip(args.iter()) {
                if skip_next {
                    skip_next = false;
                    continue;
                }
                if !after_dashdash && clean == "--" {
                    after_dashdash = true;
                    continue;
                }
                if !after_dashdash
                    && (clean == "-i"
                        || clean == "--in-place"
                        || clean.starts_with("-i")
                        || clean.starts_with("--in-place="))
                {
                    in_place = true;
                    continue;
                }
                if !after_dashdash
                    && matches!(clean.as_str(), "-e" | "-f" | "--expression" | "--file")
                {
                    has_expr_flag = true;
                    skip_next = true;
                    continue;
                }
                if !after_dashdash && clean.starts_with('-') {
                    continue;
                }
                positionals.push(raw);
            }
            if in_place {
                let files_start = usize::from(!has_expr_flag && positionals.len() > 1);
                for raw in positionals.get(files_start..).unwrap_or(&[]) {
                    record_target_word(raw, analysis);
                }
            }
        }
        "dd" => {
            for (raw, clean) in raw_args.iter().zip(args.iter()) {
                if let Some(dest) = clean.strip_prefix("of=")
                    && !dest.is_empty()
                {
                    if word_has_dynamic_expansion(raw) {
                        analysis.has_dynamic_write = true;
                    } else {
                        push_static_target(dest, analysis);
                    }
                }
            }
        }
        "patch" => {
            let mut take_o = false;
            for (raw, clean) in raw_args.iter().zip(args.iter()) {
                if take_o {
                    take_o = false;
                    record_target_word(raw, analysis);
                    continue;
                }
                if clean == "-o" || clean == "--output" {
                    take_o = true;
                    continue;
                }
                if let Some(out) = clean.strip_prefix("-o").filter(|s| !s.is_empty()) {
                    if word_has_dynamic_expansion(raw) {
                        analysis.has_dynamic_write = true;
                    } else {
                        push_static_target(out, analysis);
                    }
                    continue;
                }
                if !clean.starts_with('-') {
                    record_target_word(raw, analysis);
                    break;
                }
            }
        }
        "git" => {
            if let Some((sub, idx)) = git_subcommand(unquoted)
                && sub.eq_ignore_ascii_case("mv")
                && let Some(dest) = raw_words.get(idx..).and_then(<[String]>::last)
            {
                record_target_word(dest, analysis);
            }
            if let Some((sub, idx)) = git_subcommand(unquoted)
                && sub.eq_ignore_ascii_case("apply")
                && raw_words
                    .get(idx..)
                    .is_some_and(|rest| rest.iter().any(|w| word_has_dynamic_expansion(w)))
            {
                analysis.has_dynamic_write = true;
            }
        }
        "set-content" | "out-file" | "add-content" => {
            let mut take_path = false;
            let mut skip_next = false;
            let mut first_pos: Option<&String> = None;
            for (raw, clean) in raw_args.iter().zip(args.iter()) {
                if take_path {
                    record_target_word(raw, analysis);
                    first_pos = None;
                    break;
                }
                if skip_next {
                    skip_next = false;
                    continue;
                }
                let low = clean.to_ascii_lowercase();
                if matches!(low.as_str(), "-path" | "-literalpath" | "-filepath") {
                    take_path = true;
                    continue;
                }
                if matches!(low.as_str(), "-value" | "-inputobject" | "-encoding") {
                    skip_next = true;
                    continue;
                }
                if !low.starts_with('-') && first_pos.is_none() {
                    first_pos = Some(raw);
                }
            }
            if let Some(raw) = first_pos {
                record_target_word(raw, analysis);
            }
        }
        _ => {}
    }
}

fn record_target_word(raw: &str, analysis: &mut ShellAnalysis) {
    if word_has_dynamic_expansion(raw) {
        analysis.has_dynamic_write = true;
        return;
    }
    let clean = unquote_word(raw);
    push_static_target(&clean, analysis);
}

fn push_static_target(clean: &str, analysis: &mut ShellAnalysis) {
    let trimmed = clean.trim();
    if trimmed.is_empty()
        || matches!(trimmed, "/dev/null" | "/dev/stdout" | "/dev/stderr" | "-")
        || trimmed.starts_with("/dev/fd/")
    {
        return;
    }
    if !analysis
        .write_targets
        .iter()
        .any(|existing| existing == trimmed)
    {
        analysis.write_targets.push(trimmed.to_string());
    }
}

pub(super) fn exe_basename(raw: &str) -> String {
    let unquoted = unquote_word(raw);
    let base = unquoted.rsplit(['/', '\\']).next().unwrap_or(&unquoted);
    base.strip_suffix(".exe")
        .unwrap_or(base)
        .to_ascii_lowercase()
}

/// True if `raw` contains unescaped shell expansion (`$`, `` ` ``) outside single quotes.
pub fn word_has_dynamic_expansion(raw: &str) -> bool {
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    for ch in raw.chars() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' && !in_single {
            escaped = true;
            continue;
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
            continue;
        }
        if !in_single && (ch == '$' || ch == '`') {
            return true;
        }
    }
    false
}

/// Remove POSIX shell outer quotes and handle backslash escapes outside single quotes.
pub fn unquote_word(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    for ch in raw.chars() {
        if escaped {
            if in_double && !matches!(ch, '$' | '`' | '"' | '\\' | '\n') {
                out.push('\\');
            }
            out.push(ch);
            escaped = false;
            continue;
        }
        if ch == '\\' && !in_single {
            escaped = true;
            continue;
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
            continue;
        }
        out.push(ch);
    }
    if escaped {
        out.push('\\');
    }
    out
}
