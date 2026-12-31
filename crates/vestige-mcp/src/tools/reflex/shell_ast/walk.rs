use super::{
    Command, CommandPrefixOrSuffixItem, CompoundCommand, Cursor, IoRedirect, MAX_WRAPPER_DEPTH,
    ParsedCommand, Parser, ParserOptions, RedirectList, ShellAnalysis, SimpleCommand, ast,
    exe_basename, extract_mutating_command_targets, feeds_stdin, find_dash_c_script,
    inspect_io_redirect, is_posix_shell, parse_script_word, piped_literal_script,
    reads_script_from_stdin, unquote_word, unwrap_env, unwrap_nice, unwrap_simple_prefix,
    unwrap_stdbuf, unwrap_sudo, unwrap_timeout, walk_as_word, walk_in_subshell, walk_stdin_script,
    walk_test_expr, walk_value_text,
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
    for (idx, cmd) in pipeline.seq.iter().enumerate() {
        walk_command(cmd, depth, analysis);
        if let Some(upstream) = idx.checked_sub(1).and_then(|i| pipeline.seq.get(i))
            && let Some(script) = piped_literal_script(upstream, cmd)
        {
            walk_in_subshell(analysis, |child| parse_into(&script, depth + 1, child));
        }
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
        // Quotes do not stop expansion inside arithmetic (`(( a['$(cmd)'] ))` runs `cmd`).
        CompoundCommand::Arithmetic(c) => walk_value_text(&c.expr.value, true, depth, analysis),
        CompoundCommand::ExtendedTest(c) => walk_test_expr(&c.expr, depth, analysis),
        CompoundCommand::ArithmeticForClause(c) => {
            for expr in [&c.initializer, &c.condition, &c.updater]
                .into_iter()
                .flatten()
            {
                walk_value_text(&expr.value, true, depth, analysis);
            }
            walk_compound_list(&c.body.list, depth, analysis);
        }
        CompoundCommand::BraceGroup(c) => walk_compound_list(&c.list, depth, analysis),
        CompoundCommand::Subshell(c) => walk_in_subshell(analysis, |child| {
            walk_compound_list(&c.list, depth, child);
        }),
        CompoundCommand::ForClause(c) => {
            for word in c.values.iter().flatten() {
                walk_value_text(&word.value, false, depth, analysis);
            }
            walk_compound_list(&c.body.list, depth, analysis);
        }
        CompoundCommand::CaseClause(c) => {
            walk_value_text(&c.value.value, false, depth, analysis);
            for item in &c.cases {
                for pattern in &item.patterns {
                    walk_value_text(&pattern.value, false, depth, analysis);
                }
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
        CompoundCommand::Coprocess(c) => {
            if let Some(name) = &c.name {
                walk_value_text(&name.value, false, depth, analysis);
            }
            walk_command(&c.body, depth, analysis);
        }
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
    let mut stdin: Vec<&IoRedirect> = Vec::new();

    if let Some(prefix) = &simple.prefix {
        for item in &prefix.0 {
            match item {
                CommandPrefixOrSuffixItem::IoRedirect(redir) => {
                    inspect_io_redirect(redir, depth, analysis);
                    if feeds_stdin(redir) {
                        stdin.push(redir);
                    }
                }
                CommandPrefixOrSuffixItem::Word(word) => raw_words.push(word.value.clone()),
                CommandPrefixOrSuffixItem::AssignmentWord(_, word) => {
                    walk_value_text(&word.value, false, depth, analysis);
                    raw_assignments.push(unquote_word(&word.value));
                }
                CommandPrefixOrSuffixItem::ProcessSubstitution(_, subshell) => {
                    analysis.has_dynamic_write = true;
                    walk_in_subshell(analysis, |child| {
                        walk_compound_list(&subshell.list, depth, child);
                    });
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
                    if feeds_stdin(redir) {
                        stdin.push(redir);
                    }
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
                    walk_in_subshell(analysis, |child| {
                        walk_compound_list(&subshell.list, depth, child);
                    });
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
        walk_as_word(raw_w, depth, analysis);
    }
    process_unwrapped_command(raw_assignments, &raw_words, &stdin, depth, analysis);
}

pub(super) fn process_unwrapped_command(
    mut env_assignments: Vec<String>,
    raw_words: &[String],
    stdin: &[&IoRedirect],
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
        if exe == "env" {
            let mut j = 1usize;
            while let Some(w) = unquoted.get(j) {
                if w == "--" {
                    break;
                }
                if matches!(w.as_str(), "-S" | "--split-string") {
                    if let (Some(raw_arg), Some(clean_arg)) =
                        (raw_slice.get(j + 1), unquoted.get(j + 1))
                    {
                        parse_script_word(raw_arg, clean_arg, depth, analysis);
                    } else {
                        analysis.has_dynamic_write = true;
                    }
                    j += 2;
                    continue;
                }
                if let Some(clean_arg) = w.strip_prefix("--split-string=") {
                    let raw_arg = raw_slice
                        .get(j)
                        .and_then(|r| r.strip_prefix("--split-string="))
                        .unwrap_or(clean_arg);
                    parse_script_word(raw_arg, clean_arg, depth, analysis);
                    j += 1;
                    continue;
                }
                if matches!(w.as_str(), "-C" | "--chdir") || w.starts_with("--chdir=") {
                    analysis.has_dynamic_write = true;
                    j += if w.starts_with("--chdir=") { 1 } else { 2 };
                    continue;
                }
                if !w.starts_with('-') && !w.contains('=') {
                    break;
                }
                j += 1;
            }
        }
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

    if is_posix_shell(&exe)
        && let Some((script_raw, script_unquoted)) = find_dash_c_script(raw_slice, &unquoted)
    {
        if exe.starts_with('$') {
            analysis.has_dynamic_write = true;
        }
        parse_script_word(&script_raw, &script_unquoted, depth, analysis);
    }
    if reads_script_from_stdin(&exe, unquoted.get(1..).unwrap_or(&[])) {
        walk_stdin_script(&exe, stdin, depth, analysis);
    }

    extract_mutating_command_targets(&exe, raw_slice, &unquoted, analysis);

    let cmd = ParsedCommand {
        env_assignments,
        words: unquoted,
        in_subshell: false,
    };
    if cmd.is_cd() && analysis.write_targets_before_cd.is_none() {
        analysis.write_targets_before_cd = Some(analysis.write_targets.len());
    }
    analysis.simple_commands.push(cmd);
}
