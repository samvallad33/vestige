use super::{base_exe_name, decode_ansi_c_escape, is_env_assignment_tok};

pub(super) fn scan_balanced_group(
    chars: &[char],
    start: usize,
    open_ch: char,
    close_ch: char,
    require_closed: bool,
) -> Option<(String, usize)> {
    let (mut j, mut depth, mut sq, mut dq, mut inner, mut case_depth) =
        (start, 1usize, false, false, String::new(), 0usize);
    while let Some(&ch) = chars.get(j) {
        if ch == '\\'
            && !sq
            && let Some(&nxt) = chars.get(j + 1)
        {
            inner.push(ch);
            inner.push(nxt);
            j += 2;
            continue;
        }
        if ch == '\'' && !dq {
            sq = !sq;
        } else if ch == '"' && !sq {
            dq = !dq;
        } else if !sq && !dq {
            if open_ch == '(' && (ch.is_ascii_alphabetic() || ch == '_') {
                let is_word_start = j == start
                    || chars
                        .get(j - 1)
                        .is_some_and(|p| p.is_whitespace() || matches!(*p, ';' | '&' | '|' | '('));
                if is_word_start {
                    let mut end = j;
                    while chars
                        .get(end)
                        .is_some_and(|c| c.is_ascii_alphanumeric() || *c == '_')
                    {
                        end += 1;
                    }
                    let word: String = chars.get(j..end).unwrap_or_default().iter().collect(); // SILENT-OK: the range is always inside the text
                    if word == "case" {
                        case_depth = case_depth.saturating_add(1);
                    } else if word == "esac" && case_depth > 0 {
                        case_depth -= 1;
                    }
                }
            }
            if ch == open_ch {
                depth += 1;
            } else if ch == close_ch && !(open_ch == '(' && case_depth > 0 && depth == 1) {
                depth -= 1;
                if depth == 0 {
                    break;
                }
            }
        }
        inner.push(ch);
        j += 1;
    }
    if require_closed && depth != 0 {
        return None;
    }
    Some((inner, j + 1))
}

pub(super) fn is_array_assign_open_paren(chars: &[char], paren_idx: usize) -> bool {
    if paren_idx == 0 || chars.get(paren_idx.saturating_sub(1)) != Some(&'=') {
        return false;
    }
    let eq_idx = if paren_idx >= 2 && chars.get(paren_idx - 2) == Some(&'+') {
        paren_idx - 2
    } else {
        paren_idx - 1
    };
    if eq_idx == 0 {
        return false;
    }
    let mut start = eq_idx;
    while start > 0
        && chars
            .get(start - 1)
            .is_some_and(|c| c.is_ascii_alphanumeric() || *c == '_')
    {
        start -= 1;
    }
    start < eq_idx
        && chars
            .get(start)
            .is_some_and(|c| c.is_ascii_alphabetic() || *c == '_')
        && (start == 0
            || chars
                .get(start - 1)
                .is_some_and(|c| c.is_whitespace() || matches!(*c, ';' | '&' | '|' | '(')))
}

pub(super) fn is_command_head_position(chars: &[char], brace_idx: usize) -> bool {
    // POSIX compound `{ list; }` requires `{` in command-head position AND followed by whitespace!
    if !chars.get(brace_idx + 1).is_some_and(|c| c.is_whitespace()) {
        return false;
    }
    let mut k = brace_idx;
    while k > 0 && chars.get(k - 1).is_some_and(|c| matches!(*c, ' ' | '\t')) {
        k -= 1;
    }
    if k == 0 {
        return true;
    }
    chars
        .get(k - 1)
        .is_some_and(|c| matches!(*c, ';' | '\n' | '\r' | '&' | '|' | '('))
}

pub(super) fn extract_embedded_shell_fragments(seg: &str, command_subs_only: bool) -> Vec<String> {
    let chars: Vec<char> = seg.chars().collect();
    let (mut frags, mut in_single, mut in_double, mut i) = (Vec::new(), false, false, 0usize);
    while let Some(&c) = chars.get(i) {
        if c == '\\' && !in_single && i + 1 < chars.len() {
            i += 2;
            continue;
        }
        if !in_single && !in_double && c == '$' && chars.get(i + 1) == Some(&'\'') {
            let (_, next_i) = decode_ansi_c_escape(&chars, i + 2);
            i = next_i;
            continue;
        }
        if c == '\'' && !in_double {
            in_single = !in_single;
            i += 1;
            continue;
        }
        if c == '"' && !in_single {
            in_double = !in_double;
            i += 1;
            continue;
        }
        if c == '`' && !in_single {
            let next_ch = chars.get(i.saturating_add(1)).copied();
            let is_ps_escape_char = next_ch.is_some_and(|nx| {
                matches!(
                    nx.to_ascii_lowercase(),
                    'n' | 'r' | 't' | '0' | 'a' | 'b' | 'f' | 'v' | '"' | '\'' | '$' | '`'
                )
            });
            let after_ch = chars.get(i.saturating_add(2)).copied();
            let is_ps_escape_quote_or_sigil =
                in_double && matches!(next_ch, Some('"' | '\'' | '$' | '`'));
            let is_ps_escape_at_quote_end = in_double
                && is_ps_escape_char
                && after_ch.is_none_or(|after| matches!(after, '"' | '`'));
            if is_ps_escape_quote_or_sigil || is_ps_escape_at_quote_end {
                i = i.saturating_add(2);
                continue;
            }
            let (mut j, mut inner, mut found_close) = (i.saturating_add(1), String::new(), false);
            while let Some(&ch) = chars.get(j) {
                if ch == '\\'
                    && let Some(&nxt) = chars.get(j.saturating_add(1))
                {
                    inner.push(nxt);
                    j = j.saturating_add(2);
                    continue;
                }
                if ch == '`' {
                    found_close = true;
                    break;
                }
                inner.push(ch);
                j = j.saturating_add(1);
            }
            if found_close {
                let closing_is_ps_escape = in_double
                    && is_ps_escape_char
                    && !inner.chars().any(char::is_whitespace)
                    && chars.get(j.saturating_add(1)).is_some_and(|nx| {
                        matches!(
                            nx.to_ascii_lowercase(),
                            'n' | 'r' | 't' | '0' | 'a' | 'b' | 'f' | 'v' | '"' | '\'' | '$' | '`'
                        )
                    });
                if closing_is_ps_escape {
                    i = i.saturating_add(2);
                } else {
                    if !inner.trim().is_empty() {
                        frags.push(inner.trim().to_string());
                    }
                    i = j.saturating_add(1);
                }
            } else {
                i = i.saturating_add(1);
            }
            continue;
        }
        let is_dollar_double_sub = !in_single
            && c == '$'
            && chars.get(i + 1) == Some(&'(')
            && chars.get(i + 2) == Some(&'(')
            && scan_balanced_group(&chars, i + 2, '(', ')', true).is_some_and(|(sub, next_idx)| {
                chars.get(next_idx) != Some(&')')
                    || sub.contains(';')
                    || sub.contains('|')
                    || sub.contains('&')
                    || sub.contains("rm ")
                    || sub.contains("$(")
            });
        let is_dollar_sub = !in_single
            && c == '$'
            && chars.get(i + 1) == Some(&'(')
            && (chars.get(i + 2) != Some(&'(') || is_dollar_double_sub);
        let is_proc_sub = !command_subs_only
            && !in_single
            && !in_double
            && matches!(c, '<' | '>')
            && chars.get(i + 1) == Some(&'(');
        let is_bare_sub = !command_subs_only
            && !in_single
            && !in_double
            && c == '('
            && !is_array_assign_open_paren(&chars, i);
        if is_dollar_sub || is_proc_sub || is_bare_sub {
            let start = if is_bare_sub { i + 1 } else { i + 2 };
            if let Some((inner, next_i)) = scan_balanced_group(&chars, start, '(', ')', false) {
                if !inner.trim().is_empty() {
                    frags.push(inner.trim().to_string());
                }
                i = next_i;
                continue;
            }
        }
        if !command_subs_only
            && !in_single
            && !in_double
            && c == '{'
            && is_command_head_position(&chars, i)
            && let Some((inner, next_i)) = scan_balanced_group(&chars, i + 1, '{', '}', true)
            && !inner.trim().is_empty()
        {
            frags.push(inner.trim().to_string());
            i = next_i;
            continue;
        }
        i += 1;
    }
    frags
}

/// Strips shell execution wrappers (`env`, `sudo`, `nice`, `nohup`, `time`, `timeout`, `exec`, `command` without `-v`/`-V`).
/// Never unwraps `command -v` / `command -V`, `export`, or `set` (`FP-27`)!
pub(super) fn strip_shell_wrappers(toks: &[String]) -> &[String] {
    let mut idx = 0;
    while let Some(tok) = toks.get(idx) {
        // Strip leading redirection tokens such as `>/dev/null <cmd>` or `2>&1 <cmd>`.
        let bytes = tok.as_bytes();
        let fd_end = bytes.iter().take_while(|b| b.is_ascii_digit()).count();
        if let Some(after_fd) = bytes.get(fd_end..)
            && (after_fd.starts_with(b">")
                || after_fd.starts_with(b"<")
                || after_fd.starts_with(b"&>"))
        {
            let op_end = after_fd
                .iter()
                .take_while(|b| matches!(**b, b'>' | b'<' | b'|' | b'&'))
                .count();
            idx += if after_fd.len() == op_end && toks.get(idx + 1).is_some() {
                2
            } else {
                1
            };
            continue;
        }
        let exe = base_exe_name(tok);
        if exe == "command" {
            // POSIX `command -v <name>` / `command -V <name>` checks existence without executing `<name>`!
            let is_lookup_only = toks
                .iter()
                .skip(idx + 1)
                .take_while(|a| a.starts_with('-') && a.as_str() != "--")
                .any(|a| {
                    a == "-v"
                        || a == "-V"
                        || a.strip_prefix('-')
                            .filter(|s| !s.starts_with('-'))
                            .is_some_and(|s| s.contains('v') || s.contains('V'))
                });
            if is_lookup_only {
                break;
            }
        }
        if matches!(
            exe.as_str(),
            "env"
                | "time"
                | "nice"
                | "command"
                | "builtin"
                | "nohup"
                | "sudo"
                | "stdbuf"
                | "exec"
                | "&"
        ) {
            idx += 1;
            while let Some(arg) = toks.get(idx) {
                if arg == "--" {
                    idx += 1;
                    break;
                }
                if exe == "env" && is_env_assignment_tok(arg) {
                    idx += 1;
                    continue;
                }
                if !arg.starts_with('-') {
                    break;
                }
                let takes_val = matches!(
                    (exe.as_str(), arg.as_str()),
                    ("nice", "-n")
                        | ("sudo", "-u" | "-g" | "-C")
                        | ("env", "-u" | "-C" | "--chdir" | "--unset")
                        | ("stdbuf", "-i" | "-o" | "-e")
                        | ("exec", "-a")
                );
                idx += if takes_val { 2 } else { 1 };
            }
        } else if exe == "timeout" {
            idx += 1;
            while let Some(arg) = toks.get(idx) {
                if !arg.starts_with('-') {
                    idx += 1;
                    break;
                }
                idx += if matches!(arg.as_str(), "-k" | "-s" | "--kill-after" | "--signal") {
                    2
                } else {
                    1
                };
            }
        } else if matches!(tok.as_str(), "{" | "(") {
            idx += 1;
        } else if is_env_assignment_tok(tok) {
            idx += 1;
            if toks.get(idx).map(String::as_str) == Some("=") {
                idx += 2;
            }
        } else {
            break;
        }
    }
    toks.get(idx..).unwrap_or(&[])
}
