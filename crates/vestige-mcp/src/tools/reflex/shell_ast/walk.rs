use super::{
    Command, CommandPrefixOrSuffixItem, CompoundCommand, Cursor, MAX_WRAPPER_DEPTH, ParsedCommand,
    Parser, ParserOptions, RedirectList, ShellAnalysis, SimpleCommand, ast, exe_basename,
    extract_mutating_command_targets, find_dash_c_script, inspect_io_redirect, unquote_word,
    unwrap_env, unwrap_nice, unwrap_simple_prefix, unwrap_stdbuf, unwrap_sudo, unwrap_timeout,
    word_has_dynamic_expansion,
};

pub(super) fn is_short_flag_with_n(arg: &str) -> bool {
    if !arg.starts_with('-') || arg.starts_with("--") || arg.len() < 2 {
        return false;
    }
    arg.chars().skip(1).any(|c| c == 'n')
}

pub(super) fn git_subcommand(words: &[String]) -> Option<(&str, usize)> {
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

pub(super) fn parse_into(script: &str, depth: usize, analysis: &mut ShellAnalysis) {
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

pub(super) fn walk_compound_list(
    list: &ast::CompoundList,
    depth: usize,
    analysis: &mut ShellAnalysis,
) {
    for item in &list.0 {
        walk_and_or_list(&item.0, depth, analysis);
    }
}

pub(super) fn walk_and_or_list(list: &ast::AndOrList, depth: usize, analysis: &mut ShellAnalysis) {
    walk_pipeline(&list.first, depth, analysis);
    for extra in &list.additional {
        match extra {
            ast::AndOr::And(p) | ast::AndOr::Or(p) => walk_pipeline(p, depth, analysis),
        }
    }
}

pub(super) fn walk_pipeline(pipeline: &ast::Pipeline, depth: usize, analysis: &mut ShellAnalysis) {
    for cmd in &pipeline.seq {
        walk_command(cmd, depth, analysis);
    }
}

pub(super) fn walk_command(cmd: &Command, depth: usize, analysis: &mut ShellAnalysis) {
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

pub(super) fn walk_compound_command(
    cmd: &CompoundCommand,
    depth: usize,
    analysis: &mut ShellAnalysis,
) {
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

pub(super) fn walk_redirect_list(list: &RedirectList, depth: usize, analysis: &mut ShellAnalysis) {
    for redir in &list.0 {
        inspect_io_redirect(redir, depth, analysis);
    }
}

pub(super) fn walk_simple_command(
    simple: &SimpleCommand,
    depth: usize,
    analysis: &mut ShellAnalysis,
) {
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

pub(super) fn extract_embedded_substitutions(raw: &str) -> Vec<String> {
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

pub(super) fn process_unwrapped_command(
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
