use super::{
    IoFileRedirectKind, IoFileRedirectTarget, IoRedirect, ShellAnalysis, record_target_word,
    walk_compound_list, walk_in_subshell, walk_redirect_values, word_has_dynamic_expansion,
};

pub(super) fn find_dash_c_script(
    raw_words: &[String],
    unquoted: &[String],
) -> Option<(String, String)> {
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

pub(super) fn unwrap_env(words: &[String], env_assignments: &mut Vec<String>) -> usize {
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

pub(super) fn unwrap_timeout(words: &[String]) -> usize {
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

pub(super) fn unwrap_sudo(words: &[String]) -> usize {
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

pub(super) fn unwrap_nice(words: &[String]) -> usize {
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

pub(super) fn unwrap_stdbuf(words: &[String]) -> usize {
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

pub(super) fn unwrap_simple_prefix(words: &[String], wrapper: &str) -> usize {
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

pub(super) fn is_env_assignment(word: &str) -> bool {
    let Some((name, _)) = word.split_once('=') else {
        return false;
    };
    !name.is_empty()
        && name
            .bytes()
            .enumerate()
            .all(|(idx, b)| b == b'_' || b.is_ascii_alphabetic() || (idx > 0 && b.is_ascii_digit()))
}

/// `1`, `2`, `-` or `1-`, as in `2>&1` and `>&-`.
fn names_descriptor(word: &str) -> bool {
    word.strip_suffix('-')
        .unwrap_or(word)
        .bytes()
        .all(|b| b.is_ascii_digit())
}

pub(super) fn inspect_io_redirect(redir: &IoRedirect, depth: usize, analysis: &mut ShellAnalysis) {
    walk_redirect_values(redir, depth, analysis);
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
                match target {
                    IoFileRedirectTarget::ProcessSubstitution(_, subshell) => {
                        walk_in_subshell(analysis, |value| {
                            walk_compound_list(&subshell.list, depth, value);
                        });
                    }
                    // `>&word` writes a file unless the word names a descriptor.
                    IoFileRedirectTarget::Duplicate(word)
                        if matches!(kind, IoFileRedirectKind::DuplicateOutput)
                            && !names_descriptor(&word.value) =>
                    {
                        record_target_word(&word.value, analysis);
                    }
                    _ => {}
                }
                return;
            }
            match target {
                IoFileRedirectTarget::Filename(word) => {
                    record_target_word(&word.value, analysis);
                }
                IoFileRedirectTarget::ProcessSubstitution(_, subshell) => {
                    analysis.has_dynamic_write = true;
                    walk_in_subshell(analysis, |child| {
                        walk_compound_list(&subshell.list, depth, child);
                    });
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
