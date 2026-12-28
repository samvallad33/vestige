//! Scripts a shell reads from stdin: here-documents, here-strings, and literal pipes.

use super::substitutions::unescape_backticked;
use super::{
    Command, CommandPrefixOrSuffixItem, IoFileRedirectKind, IoRedirect, MAX_WRAPPER_DEPTH,
    ShellAnalysis, exe_basename, parse_into, unquote_word, unwrap_env, unwrap_nice,
    unwrap_simple_prefix, unwrap_stdbuf, unwrap_sudo, unwrap_timeout, walk_in_subshell,
    word_has_dynamic_expansion,
};

/// A shell whose `-c` argument is a script, including variables that name the current shell.
pub(super) fn is_posix_shell(exe: &str) -> bool {
    matches!(
        exe,
        "sh" | "bash" | "zsh" | "dash" | "ksh" | "ash" | "$shell" | "${shell}" | "$0"
    )
}

fn is_powershell(exe: &str) -> bool {
    matches!(exe, "pwsh" | "powershell")
}

/// A script handed to a child shell as one word: a `-c` argument or a here-string.
pub(super) fn parse_script_word(
    raw: &str,
    unquoted: &str,
    depth: usize,
    analysis: &mut ShellAnalysis,
) {
    if word_has_dynamic_expansion(raw) {
        analysis.has_dynamic_write = true;
        if unquoted.trim().starts_with(['$', '`']) {
            return;
        }
    }
    parse_into(unquoted, depth + 1, analysis);
}

/// True for a redirection that replaces what the command reads on stdin.
pub(super) fn feeds_stdin(redirect: &IoRedirect) -> bool {
    match redirect {
        IoRedirect::HereDocument(fd, _) | IoRedirect::HereString(fd, _) => {
            matches!(fd, None | Some(0))
        }
        IoRedirect::File(fd, kind, _) => match fd {
            Some(fd) => *fd == 0,
            None => matches!(
                kind,
                IoFileRedirectKind::Read
                    | IoFileRedirectKind::ReadAndWrite
                    | IoFileRedirectKind::DuplicateInput
            ),
        },
        IoRedirect::OutputAndError(..) => false,
    }
}

fn names_stdin(word: &str) -> bool {
    matches!(word, "-" | "/dev/stdin" | "/dev/fd/0" | "/proc/self/fd/0")
}

/// True when this invocation takes the script it runs from stdin. `args` follow the program name.
pub(super) fn reads_script_from_stdin(exe: &str, args: &[String]) -> bool {
    if is_powershell(exe) {
        powershell_reads_stdin(args)
    } else if is_posix_shell(exe) || exe == "fish" {
        posix_shell_reads_stdin(args)
    } else {
        matches!(exe, "source" | ".") && args.first().is_some_and(|file| names_stdin(file))
    }
}

fn posix_shell_reads_stdin(args: &[String]) -> bool {
    let mut i = 0usize;
    while let Some(arg) = args.get(i) {
        match arg.as_str() {
            "--help" | "--version" => return false,
            "--rcfile" | "--init-file" => i += 2,
            "--" | "-" => return args.get(i + 1).is_none_or(|file| names_stdin(file)),
            long if long.starts_with("--") => i += 1,
            flags if flags.len() > 1 && flags.starts_with(['-', '+']) => {
                if flags.starts_with('-') && flags.contains('c') {
                    return false;
                }
                if flags.starts_with('-') && flags.contains('s') {
                    return true;
                }
                i += if flags.ends_with(['o', 'O']) { 2 } else { 1 };
            }
            script_file => return names_stdin(script_file),
        }
    }
    true
}

fn powershell_reads_stdin(args: &[String]) -> bool {
    for (i, arg) in args.iter().enumerate() {
        let low = arg.to_ascii_lowercase();
        if matches!(low.as_str(), "-h" | "-help" | "--help" | "-?" | "--version") {
            return false;
        }
        if std::path::Path::new(arg)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("ps1"))
        {
            return false;
        }
        let Some(flag) = low.strip_prefix(['-', '/']).filter(|flag| !flag.is_empty()) else {
            continue;
        };
        if "command".starts_with(flag) || "file".starts_with(flag) {
            return args.get(i + 1).is_none_or(|value| value == "-");
        }
        if flag == "ec" || "encodedcommand".starts_with(flag) {
            return false;
        }
    }
    true
}

/// What a shell reads as its script. A here-document or here-string is parsed like a `-c` argument.
/// Anything else cannot be read here, so it is marked dynamic.
pub(super) fn walk_stdin_script(
    exe: &str,
    stdin: &[&IoRedirect],
    depth: usize,
    analysis: &mut ShellAnalysis,
) {
    let mut readable = !stdin.is_empty() && !is_powershell(exe) && !exe.starts_with('$');
    for redirect in stdin {
        match redirect {
            IoRedirect::HereDocument(_, here) => {
                let body = &here.doc.value;
                let script = if here.requires_expansion {
                    analysis.has_dynamic_write |= expands_in_here_document(body);
                    unescape_backticked(body)
                } else {
                    body.clone()
                };
                walk_in_subshell(analysis, |child| parse_into(&script, depth + 1, child));
            }
            IoRedirect::HereString(_, word) => {
                let unquoted = unquote_word(&word.value);
                walk_in_subshell(analysis, |child| {
                    parse_script_word(&word.value, &unquoted, depth, child);
                });
            }
            IoRedirect::File(..) | IoRedirect::OutputAndError(..) => readable = false,
        }
    }
    if !readable {
        analysis.has_dynamic_write = true;
    }
}

fn expands_in_here_document(body: &str) -> bool {
    let mut chars = body.chars();
    while let Some(ch) = chars.next() {
        match ch {
            '\\' => {
                chars.next();
            }
            '$' | '`' => return true,
            _ => {}
        }
    }
    false
}

fn collect_simple_words(cmd: &Command) -> Option<(Vec<String>, bool)> {
    let Command::Simple(simple) = cmd else {
        return None;
    };
    let mut words = Vec::new();
    let mut has_stdin_redir = false;
    if let Some(prefix) = &simple.prefix {
        for item in &prefix.0 {
            match item {
                CommandPrefixOrSuffixItem::Word(word) => words.push(word.value.clone()),
                CommandPrefixOrSuffixItem::IoRedirect(redir) => {
                    has_stdin_redir |= feeds_stdin(redir);
                }
                _ => {}
            }
        }
    }
    if let Some(word) = &simple.word_or_name {
        words.push(word.value.clone());
    }
    if let Some(suffix) = &simple.suffix {
        for item in &suffix.0 {
            match item {
                CommandPrefixOrSuffixItem::Word(word) => words.push(word.value.clone()),
                CommandPrefixOrSuffixItem::IoRedirect(redir) => {
                    has_stdin_redir |= feeds_stdin(redir);
                }
                _ => {}
            }
        }
    }
    Some((words, has_stdin_redir))
}

fn decode_basic_escapes(text: &str, decode_percent: bool) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.peek().copied() {
                Some('n') => {
                    chars.next();
                    out.push('\n');
                }
                Some('r') => {
                    chars.next();
                    out.push('\r');
                }
                Some('t') => {
                    chars.next();
                    out.push('\t');
                }
                Some('\\') => {
                    chars.next();
                    out.push('\\');
                }
                _ => out.push('\\'),
            }
        } else if decode_percent && ch == '%' && chars.peek() == Some(&'%') {
            chars.next();
            out.push('%');
        } else {
            out.push(ch);
        }
    }
    out
}

fn has_format_specifier(fmt: &str) -> bool {
    let mut chars = fmt.chars();
    while let Some(ch) = chars.next() {
        if ch == '%' && chars.next() != Some('%') {
            return true;
        }
    }
    false
}

/// If `upstream | downstream` pipes a literal `echo`/`printf` script into a shell reading stdin,
/// return that script so the AST walker can inspect it.
pub(super) fn piped_literal_script(upstream: &Command, downstream: &Command) -> Option<String> {
    let (ds_raw, ds_has_stdin_redir) = collect_simple_words(downstream)?;
    if ds_has_stdin_redir {
        return None;
    }
    let mut ds_words: Vec<String> = ds_raw.iter().map(|w| unquote_word(w)).collect();
    let mut dummy_env = Vec::new();
    let mut hops = 0usize;
    while hops < MAX_WRAPPER_DEPTH {
        let head = ds_words.first()?;
        let exe = exe_basename(head);
        let skip = match exe.as_str() {
            "env" => unwrap_env(&ds_words, &mut dummy_env),
            "timeout" => unwrap_timeout(&ds_words),
            "sudo" => unwrap_sudo(&ds_words),
            "nice" => unwrap_nice(&ds_words),
            "stdbuf" => unwrap_stdbuf(&ds_words),
            "nohup" | "command" | "exec" => unwrap_simple_prefix(&ds_words, exe.as_str()),
            _ => 0,
        };
        if skip == 0 || skip >= ds_words.len() {
            break;
        }
        ds_words.drain(..skip);
        hops += 1;
    }
    let ds_exe = exe_basename(ds_words.first()?);
    if !reads_script_from_stdin(&ds_exe, ds_words.get(1..).unwrap_or(&[])) {
        return None;
    }

    let (us_raw, _) = collect_simple_words(upstream)?;
    let us_exe = exe_basename(us_raw.first()?);
    let raw_args = us_raw.get(1..).unwrap_or(&[]);
    if raw_args.iter().any(|w| word_has_dynamic_expansion(w)) {
        return None;
    }
    let args: Vec<String> = raw_args.iter().map(|w| unquote_word(w)).collect();
    let script = match us_exe.as_str() {
        "echo" => {
            let mut idx = 0usize;
            let mut interpret_escapes = false;
            while let Some(arg) = args.get(idx) {
                let is_echo_flag = arg.len() > 1
                    && arg.starts_with('-')
                    && arg.chars().skip(1).all(|c| matches!(c, 'n' | 'e' | 'E'));
                if !is_echo_flag {
                    break;
                }
                if arg.contains('e') && !arg.contains('E') {
                    interpret_escapes = true;
                } else if arg.contains('E') {
                    interpret_escapes = false;
                }
                idx += 1;
            }
            let joined = args.get(idx..).unwrap_or(&[]).join(" ");
            if interpret_escapes {
                decode_basic_escapes(&joined, false)
            } else {
                joined
            }
        }
        "printf" => match args.as_slice() {
            [fmt] if !has_format_specifier(fmt) => decode_basic_escapes(fmt, true),
            [fmt, val] if matches!(fmt.as_str(), "%s" | "%s\\n" | "%s\n") => val.clone(),
            _ => return None,
        },
        _ => return None,
    };
    (!script.trim().is_empty()).then_some(script)
}

#[cfg(test)]
#[path = "indirect/tests.rs"]
mod tests;
