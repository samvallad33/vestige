use std::collections::VecDeque;

use super::automaton::normalize_for_scan;

#[derive(Clone, Debug)]
pub(super) struct QuotedWord {
    text: String,
    quoted: bool,
}

fn tokenize_segment_with_quotes(seg: &str) -> Vec<QuotedWord> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut saw_quote = false;
    let chars: Vec<char> = seg.chars().collect();
    let mut i = 0usize;
    while let Some(&ch) = chars.get(i) {
        if ch == '\\'
            && !in_single
            && let Some(&nx) = chars.get(i + 1)
        {
            cur.push(nx);
            i += 2;
            continue;
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
            saw_quote = true;
            i += 1;
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
            saw_quote = true;
            i += 1;
            continue;
        }
        if !in_single && !in_double && ch.is_whitespace() {
            if !cur.is_empty() || saw_quote {
                out.push(QuotedWord {
                    text: std::mem::take(&mut cur),
                    quoted: saw_quote,
                });
                saw_quote = false;
            }
            i += 1;
            continue;
        }
        cur.push(ch);
        i += 1;
    }
    if !cur.is_empty() || saw_quote {
        out.push(QuotedWord {
            text: cur,
            quoted: saw_quote,
        });
    }
    out
}

fn exe_base_lower(tok: &str) -> String {
    let norm = tok.replace('\\', "/");
    let leaf = norm.rsplit('/').next().unwrap_or(&norm);
    leaf.strip_suffix(".exe")
        .unwrap_or(leaf)
        .to_ascii_lowercase()
}

fn is_env_var_assign(tok: &str) -> bool {
    tok.split_once('=').is_some_and(|(lhs, _)| {
        !lhs.is_empty()
            && !lhs.starts_with('-')
            && lhs.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
    })
}

fn unwrap_leading_command_wrappers(words: &[QuotedWord]) -> &[QuotedWord] {
    let mut idx = 0usize;
    while let Some(w) = words.get(idx) {
        if !w.quoted && is_env_var_assign(&w.text) {
            idx += 1;
            continue;
        }
        let base = exe_base_lower(&w.text);
        if base == "command" {
            let has_v = words
                .iter()
                .skip(idx + 1)
                .take_while(|a| a.text.starts_with('-') && a.text != "--")
                .any(|a| a.text.contains('v') || a.text.contains('V'));
            if has_v {
                break;
            }
        }
        if matches!(
            base.as_str(),
            "env" | "time" | "nice" | "command" | "builtin" | "nohup" | "sudo" | "stdbuf" | "exec"
        ) {
            idx += 1;
            while let Some(arg) = words.get(idx) {
                if arg.text == "--" {
                    idx += 1;
                    break;
                }
                if !arg.quoted && base == "env" && is_env_var_assign(&arg.text) {
                    idx += 1;
                    continue;
                }
                if !arg.text.starts_with('-') {
                    break;
                }
                let takes_val = matches!(
                    (base.as_str(), arg.text.as_str()),
                    ("nice", "-n")
                        | ("sudo", "-u" | "-g" | "-C")
                        | ("env", "-u" | "-C" | "--chdir" | "--unset")
                        | ("stdbuf", "-i" | "-o" | "-e")
                );
                idx += if takes_val { 2 } else { 1 };
            }
            continue;
        }
        if base == "timeout" {
            idx += 1;
            while let Some(arg) = words.get(idx) {
                if !arg.text.starts_with('-') {
                    idx += 1;
                    break;
                }
                idx += if matches!(arg.text.as_str(), "-k" | "-s" | "--kill-after" | "--signal") {
                    2
                } else {
                    1
                };
            }
            continue;
        }
        break;
    }
    words.get(idx..).unwrap_or(&[])
}

pub(super) struct ExpandedSegments {
    pub(super) segments: Vec<Vec<QuotedWord>>,
    pub(super) truncated: bool,
}

pub(super) fn expand_all_command_segments(cmd: &str) -> ExpandedSegments {
    const MAX_SEGMENTS: usize = 256;
    const MAX_CMD_BYTES: usize = 262_144;
    if cmd.len() > MAX_CMD_BYTES {
        return ExpandedSegments {
            segments: Vec::new(),
            truncated: true,
        };
    }
    let norm = normalize_for_scan(cmd, false);
    let mut queue: VecDeque<String> = split_shell_segments(&norm).into();
    let mut out = Vec::new();
    let mut truncated = false;
    for _ in 0..MAX_SEGMENTS {
        let Some(seg) = queue.pop_front() else {
            break;
        };
        let words = tokenize_segment_with_quotes(&seg);
        let unwrapped = unwrap_leading_command_wrappers(&words);
        if unwrapped.is_empty() {
            continue;
        }
        for inner in extract_shell_wrapper_bodies(unwrapped, &seg) {
            for sub in split_shell_segments(&inner) {
                queue.push_back(sub);
            }
        }
        out.push(unwrapped.to_vec());
    }
    if !queue.is_empty() {
        truncated = true;
    }
    ExpandedSegments {
        segments: out,
        truncated,
    }
}

fn is_message_value_flag(head_base: &str, flag: &str) -> bool {
    matches!(head_base, "git" | "gh")
        && matches!(
            flag,
            "-m" | "--message" | "-t" | "--title" | "-b" | "--body" | "-F" | "--file"
        )
}

pub(super) fn matches_exact_command_segment_expanded(
    segments: &[Vec<QuotedWord>],
    forbidden_tokens: &[String],
) -> bool {
    let expected: Vec<String> = forbidden_tokens
        .iter()
        .map(|t| t.trim_matches(['"', '\'']).to_ascii_lowercase())
        .filter(|t| !t.is_empty())
        .collect();
    if expected.is_empty() {
        return false;
    }
    segments.iter().any(|words| {
        if words.len() != expected.len() {
            return false;
        }
        words.iter().enumerate().all(|(i, w)| {
            let Some(exp) = expected.get(i) else {
                return false;
            };
            if i == 0 {
                exe_base_lower(&w.text) == exe_base_lower(exp)
            } else {
                w.text.to_ascii_lowercase() == *exp
            }
        })
    })
}

/// Evaluates `ForbidCommandPattern` strictly against parsed AST command heads and
/// command/flag tokens, matching quoted subcommands like `gh "pr" merge` while
/// skipping commit/PR message values after `-m`/`--message`.
pub(super) fn matches_ast_command_pattern_expanded(
    segments: &[Vec<QuotedWord>],
    forbidden_tokens: &[String],
) -> bool {
    let expected: Vec<String> = forbidden_tokens
        .iter()
        .map(|t| t.trim_matches(['"', '\'']).to_ascii_lowercase())
        .filter(|t| !t.is_empty())
        .collect();
    let Some(exp_head) = expected.first() else {
        return false;
    };
    let exp_head_base = exe_base_lower(exp_head);

    segments.iter().any(|words| {
        let Some(actual_head) = words.first() else {
            return false;
        };
        if exe_base_lower(&actual_head.text) != exp_head_base {
            return false;
        }
        let mut cursor = 1usize;
        for req_tok in expected.iter().skip(1) {
            let mut found = false;
            while let Some(w) = words.get(cursor) {
                let prev_is_msg_flag = cursor > 1
                    && words
                        .get(cursor - 1)
                        .is_some_and(|p| is_message_value_flag(&exp_head_base, &p.text));
                cursor += 1;
                if prev_is_msg_flag {
                    continue;
                }
                if w.text.to_ascii_lowercase() == *req_tok {
                    found = true;
                    break;
                }
            }
            if !found {
                return false;
            }
        }
        true
    })
}

fn split_shell_segments(cmd: &str) -> Vec<String> {
    let (mut segments, mut cur) = (Vec::new(), String::new());
    let (mut in_single, mut in_double) = (false, false);
    let chars: Vec<char> = cmd.chars().collect();
    let mut i = 0usize;
    while let Some(&ch) = chars.get(i) {
        if ch == '\\'
            && !in_single
            && let Some(&nx) = chars.get(i + 1)
        {
            cur.push(ch);
            cur.push(nx);
            i += 2;
            continue;
        }
        // ANSI-C `$'...'` quoting: handle `\'` and `\\` without inverting single-quote state.
        if !in_single && !in_double && ch == '$' && chars.get(i + 1) == Some(&'\'') {
            cur.push('$');
            cur.push('\'');
            i += 2;
            while let Some(&ac) = chars.get(i) {
                if ac == '\\'
                    && let Some(&anx) = chars.get(i + 1)
                {
                    cur.push(ac);
                    cur.push(anx);
                    i += 2;
                    continue;
                }
                cur.push(ac);
                i += 1;
                if ac == '\'' {
                    break;
                }
            }
            continue;
        }
        // Unquoted `#` starts a shell comment until end of line; apostrophes inside comments must not hide later lines.
        if !in_single
            && !in_double
            && ch == '#'
            && (i == 0
                || chars
                    .get(i - 1)
                    .is_some_and(|p| p.is_whitespace() || matches!(*p, ';' | '&' | '|' | '(')))
        {
            if cur.trim().is_empty() {
                cur.clear();
            } else {
                segments.push(std::mem::take(&mut cur));
            }
            while let Some(&cc) = chars.get(i) {
                i += 1;
                if cc == '\n' {
                    break;
                }
            }
            continue;
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
            cur.push(ch);
        } else if ch == '"' && !in_single {
            in_double = !in_double;
            cur.push(ch);
        } else if !in_single && !in_double {
            let next = chars.get(i + 1).copied();
            if (ch == '>' || ch == '<') && next == Some('&') {
                cur.push(ch);
                cur.push('&');
                i += 2;
                continue;
            }
            if ch == '&' && next == Some('>') {
                cur.push('&');
                cur.push('>');
                i += 2;
                continue;
            }
            if (ch == '&' && next == Some('&')) || (ch == '|' && next == Some('|')) {
                if cur.trim().is_empty() {
                    cur.clear();
                } else {
                    segments.push(std::mem::take(&mut cur));
                }
                i += 2;
                continue;
            }
            if matches!(ch, ';' | '|' | '&' | '\n' | '\r' | '(' | ')') {
                if cur.trim().is_empty() {
                    cur.clear();
                } else {
                    segments.push(std::mem::take(&mut cur));
                }
                i += 1;
                continue;
            }
            cur.push(ch);
        } else {
            cur.push(ch);
        }
        i += 1;
    }
    if !cur.trim().is_empty() {
        segments.push(cur);
    }
    segments
}

/// Matches forbidden/gated shell verbs strictly at the unwrapped command head (`FP-43`),
/// never on non-command arguments (`cargo test rg` or `git commit -m "grep"`).
pub(super) fn find_matching_shell_verb(cmd: &str, verbs: &[String]) -> Option<String> {
    if verbs.is_empty() {
        return None;
    }
    let expanded = expand_all_command_segments(cmd);
    if expanded.truncated {
        return verbs.first().cloned();
    }
    for words in expanded.segments {
        let Some(head_word) = words.first() else {
            continue;
        };
        let head_base = exe_base_lower(&head_word.text);
        let head_no_sh = head_base.strip_suffix(".sh").unwrap_or(&head_base);
        for verb in verbs {
            let v_low = verb.trim().to_ascii_lowercase();
            let v_words: Vec<&str> = v_low.split_whitespace().collect();
            let Some(&first_target) = v_words.first() else {
                continue;
            };
            if head_base != first_target && head_no_sh != first_target {
                continue;
            }
            if v_words.len() == 1 {
                return Some(verb.clone());
            }
            let tail_matches = v_words.iter().skip(1).enumerate().all(|(offset, &target)| {
                words
                    .get(offset + 1)
                    .is_some_and(|w| exe_base_lower(&w.text) == target)
            });
            if tail_matches {
                return Some(verb.clone());
            }
        }
    }
    None
}

fn extract_shell_wrapper_bodies(unwrapped: &[QuotedWord], raw_seg: &str) -> Vec<String> {
    let mut bodies = Vec::new();
    if let Some(head) = unwrapped.first() {
        let base = exe_base_lower(&head.text);
        let is_shell_var = head.text.starts_with('$')
            && matches!(
                head.text.trim().to_ascii_lowercase().as_str(),
                "$shell" | "${shell}" | "$comspec" | "${comspec}" | "$0"
            );
        if base == "eval" && unwrapped.len() >= 2 {
            let joined = unwrapped
                .iter()
                .skip(1)
                .map(|w| w.text.as_str())
                .collect::<Vec<_>>()
                .join(" ");
            if !joined.trim().is_empty() {
                bodies.push(joined);
            }
        } else if is_shell_var
            || matches!(
                base.as_str(),
                "sh" | "bash" | "zsh" | "dash" | "pwsh" | "powershell" | "cmd"
            )
        {
            for (idx, w) in unwrapped.iter().enumerate().skip(1) {
                let low = w.text.to_ascii_lowercase();
                if matches!(
                    low.as_str(),
                    "-c" | "-lc" | "-ic" | "-xc" | "-ec" | "-command" | "/c" | "/k" | "/r"
                ) {
                    if let Some(script) = unwrapped.get(idx + 1)
                        && !script.text.trim().is_empty()
                    {
                        bodies.push(script.text.clone());
                    }
                    break;
                }
            }
        } else if base == "env" {
            for (idx, w) in unwrapped.iter().enumerate().skip(1) {
                if matches!(w.text.as_str(), "-S" | "--split-string")
                    && let Some(script) = unwrapped.get(idx + 1)
                {
                    bodies.push(script.text.clone());
                }
            }
        }
    }

    // Also extract command substitutions `$(...)` and backticks outside single quotes.
    let chars: Vec<char> = raw_seg.chars().collect();
    let mut in_single = false;
    let mut i = 0usize;
    while let Some(&c) = chars.get(i) {
        if c == '\\' && !in_single {
            i += 2;
            continue;
        }
        if c == '\'' {
            in_single = !in_single;
            i += 1;
            continue;
        }
        if !in_single && c == '$' && chars.get(i + 1) == Some(&'(') {
            let (mut depth, mut j, mut inner) = (1usize, i + 2, String::new());
            while let Some(&ch) = chars.get(j) {
                if ch == '(' {
                    depth += 1;
                } else if ch == ')' {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                inner.push(ch);
                j += 1;
            }
            if !inner.trim().is_empty() {
                bodies.push(inner.trim().to_string());
            }
            i = j + 1;
            continue;
        }
        if !in_single && c == '`' {
            let (mut j, mut inner) = (i + 1, String::new());
            while let Some(&ch) = chars.get(j) {
                if ch == '`' {
                    break;
                }
                inner.push(ch);
                j += 1;
            }
            if !inner.trim().is_empty() {
                bodies.push(inner.trim().to_string());
            }
            i = j + 1;
            continue;
        }
        i += 1;
    }
    bodies
}
