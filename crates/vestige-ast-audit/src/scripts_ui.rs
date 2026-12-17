//! Comment, UI telemetry, and shell/workflow exit-code masking scanners for
//! `scripts/**`, `apps/**`, and `.github/workflows/*.yml`.

use crate::{AstRule, Finding};

const BANNED_SCAN_TAG: &str = concat!("hardcode", "-scan:");
const BANNED_SIM_PREFIX: &str = concat!("strata-sim", "-");
const BANNED_SIM_IDENT: &str = concat!("simulate", "Burst");

/// Scans JS/TS/Svelte/HTML/WGSL/CSS files for banned scan-exemption comments (AST-001)
/// and optionally for `strata-sim-` string/template literals and `simulateBurst`
/// identifiers (AST-003).
pub fn scan_c_or_js_like(
    rel_path: &str,
    src: &str,
    check_ast001: bool,
    check_ast003: bool,
    findings: &mut Vec<Finding>,
) {
    let chars: Vec<char> = src.chars().collect();
    let mut pos = 0usize;
    let mut line = 1usize;

    let peek = |idx: usize| chars.get(idx).copied();

    while let Some(ch) = peek(pos) {
        if ch == '\n' {
            line = line.saturating_add(1);
            pos = pos.saturating_add(1);
            continue;
        }

        // Line comment `// ...`
        if ch == '/' && peek(pos.saturating_add(1)) == Some('/') {
            let comment_line = line;
            pos = pos.saturating_add(2);
            let mut buf = String::new();
            while let Some(c) = peek(pos) {
                if c == '\n' {
                    break;
                }
                buf.push(c);
                pos = pos.saturating_add(1);
            }
            if check_ast001 && buf.contains(BANNED_SCAN_TAG) {
                findings.push(Finding {
                    file: rel_path.to_string(),
                    line: comment_line,
                    rule: AstRule::Ast001CommentSelfExemption,
                    detail: format!("forbidden '{BANNED_SCAN_TAG}' comment self-exemption"),
                });
            }
            continue;
        }

        // Block comment `/* ... */`
        if ch == '/' && peek(pos.saturating_add(1)) == Some('*') {
            pos = pos.saturating_add(2);
            let mut current_line = line;
            let mut seg = String::new();
            while let Some(c) = peek(pos) {
                if c == '*' && peek(pos.saturating_add(1)) == Some('/') {
                    pos = pos.saturating_add(2);
                    break;
                }
                if c == '\n' {
                    if check_ast001 && seg.contains(BANNED_SCAN_TAG) {
                        findings.push(Finding {
                            file: rel_path.to_string(),
                            line: current_line,
                            rule: AstRule::Ast001CommentSelfExemption,
                            detail: format!("forbidden '{BANNED_SCAN_TAG}' comment self-exemption"),
                        });
                    }
                    seg.clear();
                    line = line.saturating_add(1);
                    current_line = line;
                } else {
                    seg.push(c);
                }
                pos = pos.saturating_add(1);
            }
            if check_ast001 && seg.contains(BANNED_SCAN_TAG) {
                findings.push(Finding {
                    file: rel_path.to_string(),
                    line: current_line,
                    rule: AstRule::Ast001CommentSelfExemption,
                    detail: format!("forbidden '{BANNED_SCAN_TAG}' comment self-exemption"),
                });
            }
            continue;
        }

        // HTML comment `<!-- ... -->`
        if ch == '<'
            && peek(pos.saturating_add(1)) == Some('!')
            && peek(pos.saturating_add(2)) == Some('-')
            && peek(pos.saturating_add(3)) == Some('-')
        {
            pos = pos.saturating_add(4);
            let mut current_line = line;
            let mut seg = String::new();
            while let Some(c) = peek(pos) {
                if c == '-'
                    && peek(pos.saturating_add(1)) == Some('-')
                    && peek(pos.saturating_add(2)) == Some('>')
                {
                    pos = pos.saturating_add(3);
                    break;
                }
                if c == '\n' {
                    if check_ast001 && seg.contains(BANNED_SCAN_TAG) {
                        findings.push(Finding {
                            file: rel_path.to_string(),
                            line: current_line,
                            rule: AstRule::Ast001CommentSelfExemption,
                            detail: format!("forbidden '{BANNED_SCAN_TAG}' comment self-exemption"),
                        });
                    }
                    seg.clear();
                    line = line.saturating_add(1);
                    current_line = line;
                } else {
                    seg.push(c);
                }
                pos = pos.saturating_add(1);
            }
            if check_ast001 && seg.contains(BANNED_SCAN_TAG) {
                findings.push(Finding {
                    file: rel_path.to_string(),
                    line: current_line,
                    rule: AstRule::Ast001CommentSelfExemption,
                    detail: format!("forbidden '{BANNED_SCAN_TAG}' comment self-exemption"),
                });
            }
            continue;
        }

        // Quoted strings `'...'`, `"..."`, or template literals `` `...` ``
        if matches!(ch, '\'' | '"' | '`') {
            let quote = ch;
            let lit_start_line = line;
            pos = pos.saturating_add(1);
            let mut lit = String::new();
            let mut hit_line = lit_start_line;
            while let Some(c) = peek(pos) {
                if c == quote {
                    pos = pos.saturating_add(1);
                    break;
                }
                if c == '\\' {
                    pos = pos.saturating_add(1);
                    if let Some(esc) = peek(pos) {
                        if esc == '\n' {
                            line = line.saturating_add(1);
                        } else {
                            lit.push(esc);
                        }
                        pos = pos.saturating_add(1);
                    }
                    continue;
                }
                if c == '\n' {
                    if check_ast003 && lit.contains(BANNED_SIM_PREFIX) {
                        findings.push(Finding {
                            file: rel_path.to_string(),
                            line: hit_line,
                            rule: AstRule::Ast003SyntheticUiTelemetry,
                            detail: format!(
                                "forbidden synthetic UI telemetry literal '{BANNED_SIM_PREFIX}'"
                            ),
                        });
                        lit.clear();
                    }
                    line = line.saturating_add(1);
                    hit_line = line;
                } else {
                    lit.push(c);
                }
                pos = pos.saturating_add(1);
            }
            if check_ast003 && lit.contains(BANNED_SIM_PREFIX) {
                findings.push(Finding {
                    file: rel_path.to_string(),
                    line: hit_line,
                    rule: AstRule::Ast003SyntheticUiTelemetry,
                    detail: format!(
                        "forbidden synthetic UI telemetry literal '{BANNED_SIM_PREFIX}'"
                    ),
                });
            }
            continue;
        }

        // Identifiers (`simulateBurst`)
        if ch == '_' || ch == '$' || ch.is_alphabetic() {
            let ident_line = line;
            let mut ident = String::new();
            while let Some(c) = peek(pos) {
                if c == '_' || c == '$' || c.is_alphanumeric() {
                    ident.push(c);
                    pos = pos.saturating_add(1);
                } else {
                    break;
                }
            }
            if check_ast003 && ident == BANNED_SIM_IDENT {
                findings.push(Finding {
                    file: rel_path.to_string(),
                    line: ident_line,
                    rule: AstRule::Ast003SyntheticUiTelemetry,
                    detail: format!(
                        "forbidden synthetic UI telemetry identifier '{BANNED_SIM_IDENT}'"
                    ),
                });
            }
            continue;
        }

        pos = pos.saturating_add(1);
    }
}

/// Scans hash-commented files (`.py`, `.sh`, `.yml`, `.yaml`, `.toml`, etc.)
/// for banned scan-exemption comments (AST-001).
pub fn scan_hash_comment_file(rel_path: &str, src: &str, findings: &mut Vec<Finding>) {
    for (idx, raw_line) in src.lines().enumerate() {
        let line_no = idx.saturating_add(1);
        if let Some(comment) = extract_hash_or_slash_comment(raw_line)
            && comment.contains(BANNED_SCAN_TAG)
        {
            findings.push(Finding {
                file: rel_path.to_string(),
                line: line_no,
                rule: AstRule::Ast001CommentSelfExemption,
                detail: format!("forbidden '{BANNED_SCAN_TAG}' comment self-exemption"),
            });
        }
    }
}

fn extract_hash_or_slash_comment(line: &str) -> Option<String> {
    let chars: Vec<char> = line.chars().collect();
    let mut pos = 0usize;
    let mut in_single = false;
    let mut in_double = false;

    while let Some(ch) = chars.get(pos).copied() {
        if ch == '\\' && (in_single || in_double) {
            pos = pos.saturating_add(2);
            continue;
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
            pos = pos.saturating_add(1);
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
            pos = pos.saturating_add(1);
            continue;
        }
        if !in_single
            && !in_double
            && (ch == '#' || (ch == '/' && chars.get(pos.saturating_add(1)) == Some(&'/')))
        {
            let rest: String = chars.get(pos..)?.iter().collect();
            return Some(rest);
        }
        pos = pos.saturating_add(1);
    }
    None
}

/// Scans `.github/workflows/*.yml` and `scripts/*.sh` for silent test-runner
/// exit-code masking (`|| true` appended to `cargo test`, `nextest`, or `pytest`).
pub fn scan_test_runner_exit_masking(rel_path: &str, src: &str, findings: &mut Vec<Finding>) {
    // Join backslash-continued lines while preserving the physical line number of each fragment.
    let mut logical_cmds: Vec<(usize, String)> = Vec::new();
    let mut acc = String::new();
    let mut acc_line = 1usize;

    for (idx, raw_line) in src.lines().enumerate() {
        let line_no = idx.saturating_add(1);
        let stripped = strip_unquoted_hash_comment(raw_line);
        let trimmed_end = stripped.trim_end();
        if acc.is_empty() {
            acc_line = line_no;
        }
        if let Some(without_backslash) = trimmed_end.strip_suffix('\\') {
            acc.push_str(without_backslash);
            acc.push(' ');
            // Update acc_line if the test runner starts on a continuation line
        } else {
            acc.push_str(trimmed_end);
            if acc.trim().is_empty() {
                acc.clear();
            } else {
                logical_cmds.push((acc_line, std::mem::take(&mut acc)));
            }
        }
    }
    if !acc.trim().is_empty() {
        logical_cmds.push((acc_line, acc));
    }

    for (line_no, cmd_line) in logical_cmds {
        // Split at `;` and `&&` so `rm -f /tmp/x || true && cargo test` does not false-positive.
        for segment in split_shell_conjunctions(&cmd_line) {
            if let Some(runner) = find_masked_test_runner(&segment) {
                findings.push(Finding {
                    file: rel_path.to_string(),
                    line: line_no,
                    rule: AstRule::Ast004SloppyTest,
                    detail: format!(
                        "silent test-runner exit-code masking ('|| true' appended to '{runner}')"
                    ),
                });
            }
        }
    }
}

fn strip_unquoted_hash_comment(line: &str) -> String {
    let chars: Vec<char> = line.chars().collect();
    let mut out = String::with_capacity(line.len());
    let mut pos = 0usize;
    let mut in_single = false;
    let mut in_double = false;

    while let Some(ch) = chars.get(pos).copied() {
        if ch == '\\' && !in_single {
            out.push(ch);
            if let Some(next) = chars.get(pos.saturating_add(1)).copied() {
                out.push(next);
                pos = pos.saturating_add(2);
                continue;
            }
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
        } else if ch == '"' && !in_single {
            in_double = !in_double;
        } else if ch == '#' && !in_single && !in_double {
            let prev_is_space_or_start = pos == 0
                || chars
                    .get(pos.saturating_sub(1))
                    .is_some_and(|p| p.is_whitespace());
            if prev_is_space_or_start {
                break;
            }
        }
        out.push(ch);
        pos = pos.saturating_add(1);
    }
    out
}

fn split_shell_conjunctions(cmd: &str) -> Vec<String> {
    let chars: Vec<char> = cmd.chars().collect();
    let mut segments = Vec::new();
    let mut current = String::new();
    let mut pos = 0usize;
    let mut in_single = false;
    let mut in_double = false;

    while let Some(ch) = chars.get(pos).copied() {
        if ch == '\\' && !in_single {
            current.push(ch);
            if let Some(next) = chars.get(pos.saturating_add(1)).copied() {
                current.push(next);
                pos = pos.saturating_add(2);
                continue;
            }
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
            current.push(ch);
            pos = pos.saturating_add(1);
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
            current.push(ch);
            pos = pos.saturating_add(1);
            continue;
        }
        if !in_single && !in_double {
            if ch == ';' {
                segments.push(std::mem::take(&mut current));
                pos = pos.saturating_add(1);
                continue;
            }
            if ch == '&' && chars.get(pos.saturating_add(1)) == Some(&'&') {
                segments.push(std::mem::take(&mut current));
                pos = pos.saturating_add(2);
                continue;
            }
        }
        current.push(ch);
        pos = pos.saturating_add(1);
    }
    if !current.trim().is_empty() {
        segments.push(current);
    }
    segments
}

fn find_masked_test_runner(segment: &str) -> Option<&'static str> {
    // Tokenize whitespace-separated words and `||` operator outside quotes.
    let words = shell_words_with_or(segment);
    let mut runner: Option<&'static str> = None;

    for (idx, word) in words.iter().enumerate() {
        if runner.is_none() {
            if word == "pytest" || word.ends_with("/pytest") {
                runner = Some("pytest");
            } else if word == "nextest" || word == "cargo-nextest" {
                runner = Some("nextest");
            } else if word == "cargo" {
                // Check subsequent word (skipping `+toolchain` if present)
                let mut next_idx = idx.saturating_add(1);
                if words.get(next_idx).is_some_and(|w| w.starts_with('+')) {
                    next_idx = next_idx.saturating_add(1);
                }
                match words.get(next_idx).map(String::as_str) {
                    Some("test" | "t") => runner = Some("cargo test"),
                    Some("nextest") => runner = Some("cargo nextest"),
                    _ => {}
                }
            }
        } else if word == "||"
            && let Some(after) = words.get(idx.saturating_add(1)).map(String::as_str)
            && matches!(after, "true" | "/bin/true" | "/usr/bin/true" | ":")
        {
            return runner;
        }
    }
    None
}

fn shell_words_with_or(segment: &str) -> Vec<String> {
    let chars: Vec<char> = segment.chars().collect();
    let mut words = Vec::new();
    let mut current = String::new();
    let mut pos = 0usize;
    let mut in_single = false;
    let mut in_double = false;

    while let Some(ch) = chars.get(pos).copied() {
        if ch == '\'' && !in_double {
            in_single = !in_single;
            pos = pos.saturating_add(1);
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
            pos = pos.saturating_add(1);
            continue;
        }
        if !in_single && !in_double {
            if ch.is_whitespace() || ch == '(' || ch == ')' {
                if !current.is_empty() {
                    words.push(std::mem::take(&mut current));
                }
                pos = pos.saturating_add(1);
                continue;
            }
            if ch == '|' && chars.get(pos.saturating_add(1)) == Some(&'|') {
                if !current.is_empty() {
                    words.push(std::mem::take(&mut current));
                }
                words.push("||".to_string());
                pos = pos.saturating_add(2);
                continue;
            }
            if ch == '|' {
                if !current.is_empty() {
                    words.push(std::mem::take(&mut current));
                }
                words.push("|".to_string());
                pos = pos.saturating_add(1);
                continue;
            }
        }
        current.push(ch);
        pos = pos.saturating_add(1);
    }
    if !current.is_empty() {
        words.push(current);
    }
    words
}
