//! PowerShell text that evaluates to a value and is never run as a command.
//!
//! Two statement shapes only: one double-quoted literal, and `$name=` followed by `$(...)` or
//! one double-quoted literal. Anything this reader is unsure of is left to the OP-002 check.

use std::collections::HashSet;

use super::{ParsedSeg, parse_shell_commands_for_dialect};

#[derive(Default)]
pub(super) struct PsInert {
    /// Segments, as split from the command, that are values.
    exact: HashSet<String>,
    /// The same segments as the e-graph rewrites them (quotes removed, head lowercased).
    rewritten: HashSet<String>,
    /// Every segment split from the command, so a rewritten form never excuses one of them.
    split: HashSet<String>,
}

impl PsInert {
    pub(super) fn covers(&self, raw: &str) -> bool {
        self.exact.contains(raw) || (self.rewritten.contains(raw) && !self.split.contains(raw))
    }
}

#[derive(Default)]
struct PsText {
    /// Byte offsets where a statement begins, outside every quote and paren.
    starts: Vec<usize>,
    /// Byte ranges of double-quoted literals, quotes included.
    strings: Vec<(usize, usize)>,
    /// Byte ranges of the inside of every `$(...)`, at any depth.
    bodies: Vec<(usize, usize)>,
}

enum Frame {
    Str(usize),
    Sub(usize),
    Paren,
}

/// Reads PowerShell quoting, where `\` is an ordinary character. `None` for unbalanced text.
/// Callers must already have rejected backticks, here-strings and block comments.
fn read_ps(text: &str) -> Option<PsText> {
    let bytes = text.as_bytes();
    let (mut out, mut open, mut at_start) = (PsText::default(), Vec::new(), true);
    let mut i = 0usize;
    while let Some(&b) = bytes.get(i) {
        let opens_sub = b == b'$' && bytes.get(i + 1) == Some(&b'(');
        if matches!(open.last(), Some(Frame::Str(_))) {
            if opens_sub {
                open.push(Frame::Sub(i + 2));
                i += 2;
                continue;
            }
            if b == b'"' {
                if bytes.get(i + 1) == Some(&b'"') {
                    i += 2;
                    continue;
                }
                if let Some(Frame::Str(from)) = open.pop() {
                    out.strings.push((from, i + 1));
                }
            }
            i += 1;
            continue;
        }
        let in_paren = matches!(open.last(), Some(Frame::Paren));
        if matches!(b, b';' | b'{') || (matches!(b, b'\n' | b'\r') && !in_paren) {
            at_start = true;
            i += 1;
            continue;
        }
        if at_start && !b.is_ascii_whitespace() {
            if !in_paren {
                out.starts.push(i);
            }
            at_start = false;
        }
        if opens_sub {
            open.push(Frame::Sub(i + 2));
            i += 2;
            continue;
        }
        match b {
            b'\'' => i += text.get(i + 1..)?.find('\'')? + 1,
            b'"' => open.push(Frame::Str(i)),
            b'(' => open.push(Frame::Paren),
            b')' => match open.pop()? {
                Frame::Sub(from) => out.bodies.push((from, i)),
                Frame::Paren => {}
                Frame::Str(_) => return None,
            },
            _ => {}
        }
        i += 1;
    }
    open.is_empty().then_some(out)
}

/// The inner `$(...)` bodies of `raw` when the whole statement is a value, else `None`.
fn is_ps_safe_escape(b: u8) -> bool {
    matches!(
        b.to_ascii_lowercase(),
        b'n' | b'r' | b't' | b'0' | b'a' | b'b' | b'f' | b'v' | b'"' | b'\'' | b'$' | b'`'
    )
}

fn has_unrecognized_ps_backtick(shell: &str) -> bool {
    let bytes = shell.as_bytes();
    let mut i = 0usize;
    while let Some(&b) = bytes.get(i) {
        if b == b'`' {
            if let Some(&nx) = bytes.get(i + 1)
                && is_ps_safe_escape(nx)
            {
                i += 2;
                continue;
            }
            return true;
        }
        i += 1;
    }
    false
}

fn value_bodies(raw: &str) -> Option<Vec<&str>> {
    let text = read_ps(raw)?;
    let end = raw
        .trim_end_matches(|c: char| c == '}' || c.is_whitespace())
        .len();
    let is_literal = |from: usize| text.strings.contains(&(from, end));
    let assigned = raw
        .strip_prefix('$')
        .and_then(|rest| rest.split_once('='))
        .and_then(|(name, rhs)| {
            let trimmed_name = name.trim_end();
            let valid = !trimmed_name.is_empty()
                && trimmed_name
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_');
            if !valid {
                return None;
            }
            let rhs_trim = rhs.trim_start();
            let rhs_offset = 1 + name.len() + 1 + (rhs.len() - rhs_trim.len());
            Some((rhs_trim, rhs_offset))
        });
    let is_value = match assigned {
        Some((rhs_trim, rhs_offset)) => rhs_trim.starts_with("$(") || is_literal(rhs_offset),
        None => is_literal(0),
    };
    is_value.then(|| {
        text.bodies
            .iter()
            .filter_map(|&(from, to)| raw.get(from..to))
            .collect()
    })
}

/// Finds the value statements of a PowerShell command and adds each of their `$(...)` bodies
/// to `segs`, so the other checks see them without relying on POSIX quoting rules.
pub(super) fn ps_inert_values(is_ps: bool, shell: &str, segs: &mut Vec<ParsedSeg>) -> PsInert {
    let mut inert = PsInert::default();
    // Backticks, here-strings, block comments and typographic quotes change where PowerShell
    // ends a string. A POSIX shell in the command runs a quoted string as a command name.
    let unreadable = has_unrecognized_ps_backtick(shell)
        || shell.contains("<#")
        || shell.contains("@'")
        || shell.contains("@\"")
        || shell
            .chars()
            .any(|c| ('\u{2018}'..='\u{201F}').contains(&c));
    let runs_posix = segs.iter().any(|s| {
        matches!(
            s.exe.as_str(),
            "sh" | "bash" | "zsh" | "dash" | "ksh" | "ash" | "wsl" | "env" | "eval"
        )
    });
    if !is_ps || unreadable || runs_posix {
        return inert;
    }
    let Some(command) = read_ps(shell) else {
        return inert;
    };
    let mut inner = Vec::new();
    for seg in &*segs {
        let mut found = shell.match_indices(seg.raw.as_str()).peekable();
        // Every place this text appears must start a statement (`& "..."` runs the string) and
        // must not feed a pipe (`"..." | iex` runs it too).
        let stays_a_value = |(at, text): (usize, &str)| {
            let piped = shell
                .get(at + text.len()..)
                .is_some_and(|rest| rest.trim_start().starts_with('|'));
            command.starts.contains(&at) && !piped
        };
        if found.peek().is_none() || !found.all(stays_a_value) {
            continue;
        }
        let Some(bodies) = value_bodies(&seg.raw) else {
            continue;
        };
        for body in bodies {
            inner.extend(parse_shell_commands_for_dialect(body, true));
        }
        inert.exact.insert(seg.raw.clone());
        if let Some(toks) = vestige_hook::egraph_fence::split_for_exec_token_lists(&seg.raw).last()
        {
            inert.rewritten.insert(toks.join(" "));
        }
    }
    for extra in inner {
        if !segs.iter().any(|existing| existing.raw == extra.raw) {
            segs.push(extra);
        }
    }
    inert.split = segs.iter().map(|s| s.raw.clone()).collect();
    inert
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::super::{EvalReq, evaluate_gate};

    fn denied_by(tool: &str, cmd: &str) -> Option<String> {
        let verdict = evaluate_gate(&EvalReq {
            event: "PreToolUse".to_string(),
            tool_name: tool.to_string(),
            command: Some(cmd.to_string()),
            data_dir: Some(PathBuf::from("__nonexistent_test_data_dir__")),
            ..EvalReq::default()
        });
        verdict.deny.then(|| verdict.rule_id.unwrap_or_default())
    }

    #[test]
    fn powershell_negation_is_not_history_expansion() {
        for cmd in [
            "if (!(Test-Path x)) { 'missing' }",
            "if (!$found) { 'missing' }",
        ] {
            assert_eq!(denied_by("PowerShell", cmd), None, "{cmd}");
        }
        assert_eq!(denied_by("Bash", "!!").as_deref(), Some("OP-002"));
    }

    #[test]
    fn a_powershell_value_is_allowed_and_an_invoked_one_is_not() {
        for cmd in [
            r#"$n = 1; "count: $($files.Count)""#,
            "$n=$(Get-ChildItem).Count",
            r#"$n="count: $($files.Count)""#,
            r#"if ($x) { $a = 1; "count: $($files.Count)" }"#,
        ] {
            assert_eq!(denied_by("PowerShell", cmd), None, "{cmd}");
        }
        assert_eq!(
            denied_by("Bash", r#""$(Get-Thing)""#).as_deref(),
            Some("OP-002")
        );
        for cmd in [
            "& $(Get-Thing) x",
            r#"& "$(Get-Thing)""#,
            r#""$(Get-Thing)"; & "$(Get-Thing)""#,
            r#""$(Get-Thing)"; & $(Get-Thing)"#,
            "& (\n\"$(Get-Thing)\"\n)",
            r#""$(Get-Thing)" x"#,
            r#""$(Get-Thing)" | iex"#,
            "\"$(Get-Thing)\"\n| iex",
            r#"bash -c 'true; "$(Get-Thing)"'"#,
        ] {
            assert_eq!(
                denied_by("PowerShell", cmd).as_deref(),
                Some("OP-002"),
                "{cmd}"
            );
        }
    }

    /// The value itself passes OP-002, so the rule named is the one for the command inside it.
    #[test]
    fn substitutions_inside_an_exempt_value_are_still_checked() {
        for cmd in [
            r#""done: $(rm -rf /)""#,
            r"$n=$(rm -rf /).Count",
            r#""C:\x\$(rm -rf /)""#,
            r#""($((mkfs.ext4 /dev/sda)))""#,
        ] {
            assert_eq!(
                denied_by("PowerShell", cmd).as_deref(),
                Some("OP-001"),
                "{cmd}"
            );
        }
    }
}
