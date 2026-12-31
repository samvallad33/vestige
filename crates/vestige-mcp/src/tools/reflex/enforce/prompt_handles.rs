use super::*;

pub(super) fn anti_spiral_pre_tool_check(
    g: &Global,
    inp: &Input,
    current_fail_key: &str,
) -> Option<String> {
    let s = g.sessions.get(&inp.session)?;
    if !pairing::is_shell(&inp.tool) {
        // Read, Grep, Glob, and file Edit tools are NEVER blocked by Anti-Spiral (`FP-47`).
        return None;
    }
    let count = s.ledger.repeated_failure.blocks(current_fail_key)?;
    Some(format!(
        "Vestige Anti-Spiral [Stage 1]: `{current_fail_key}` ended in the same failure {count} times, and the edits in between did not change it. Call `causal_walk` or `recall` to look at the recorded cause before running it again."
    ))
}

pub(in crate::tools::reflex) fn is_edit_tool(tool: &str) -> bool {
    matches!(
        tool_leaf(tool).to_ascii_lowercase().as_str(),
        "edit"
            | "edit_file"
            | "editfile"
            | "write"
            | "write_file"
            | "writefile"
            | "write_to_file"
            | "create"
            | "create_file"
            | "multiedit"
            | "multi_edit"
            | "notebookedit"
            | "notebook_edit"
            | "replace"
            | "replace_in_file"
            | "replace_file_content"
            | "multi_replace_file_content"
            | "search_and_replace"
            | "insert_content"
            | "str_replace_editor"
            | "apply_patch"
            | "apply_diff"
            | "fs_write"
            | "fswrite"
    )
}

pub(super) fn tool_leaf(tool: &str) -> &str {
    let trimmed = tool.trim();
    if trimmed.len() > 12
        && trimmed
            .as_bytes()
            .get(..12)
            .is_some_and(|p| p.eq_ignore_ascii_case(b"mcp_vestige_"))
    {
        return trimmed.get(12..).unwrap_or(trimmed);
    }
    trimmed
        .rsplit("__")
        .next()
        .unwrap_or(trimmed)
        .rsplit([':', '/'])
        .next()
        .unwrap_or(trimmed)
}

pub(super) fn normalize_command(command: &str) -> String {
    command.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub(super) fn parse_exit(error: &str) -> Option<i64> {
    error
        .lines()
        .find_map(|line| pairing::parse_exit_code_line(line.trim()))
}

pub(super) fn is_token_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn is_bare_code_filename(tok: &str) -> bool {
    let low = tok.to_ascii_lowercase();
    if matches!(low.as_str(), "makefile" | "dockerfile" | "justfile") {
        return true;
    }
    let Some((stem, ext)) = low.rsplit_once('.') else {
        return false;
    };
    !stem.is_empty()
        && stem
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
        && matches!(
            ext,
            "rs" | "ts"
                | "tsx"
                | "js"
                | "jsx"
                | "mjs"
                | "cjs"
                | "py"
                | "go"
                | "java"
                | "kt"
                | "c"
                | "h"
                | "cpp"
                | "hpp"
                | "cs"
                | "rb"
                | "sql"
                | "toml"
                | "yaml"
                | "yml"
                | "json"
                | "md"
                | "ps1"
                | "sh"
                | "ftl"
                | "lock"
                | "css"
                | "html"
                | "tf"
                | "proto"
                | "zig"
                | "swift"
                | "php"
                | "lua"
                | "nix"
                | "xml"
                | "txt"
                | "env"
        )
}

fn looks_like_repo_path(s: &str) -> bool {
    if !s.contains('/') {
        return false;
    }
    let parts: Vec<&str> = s.split('/').filter(|p| !p.is_empty()).collect();
    let Some(last) = parts.last().copied() else {
        return false;
    };
    let first_dot = parts.first().is_some_and(|p| p.starts_with('.'));
    parts.len() >= 3
        || is_bare_code_filename(last)
        || last.contains('.')
        || last.contains('_')
        || first_dot
}

pub(super) fn prompt_handles(prompt: &str) -> Vec<String> {
    let mut out = memory_handles(prompt);
    for sha in commit_handles(prompt) {
        push_unique(&mut out, &format!("commit:{sha}"));
    }
    for token in prompt.split_whitespace() {
        let trimmed = token.trim_matches(|c: char| {
            matches!(
                c,
                '"' | '\''
                    | '`'
                    | '('
                    | ')'
                    | '['
                    | ']'
                    | '{'
                    | '}'
                    | '<'
                    | '>'
                    | ','
                    | '.'
                    | ';'
                    | '?'
                    | '!'
                    | '*'
            )
        });
        let trimmed = trimmed.trim_end_matches(':');
        if trimmed.is_empty() || trimmed.len() > 260 || trimmed.contains("://") {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("file:") {
            let norm = strip_file_line_col_suffix(rest).replace('\\', "/");
            if !norm.is_empty() {
                push_unique(&mut out, &format!("file:{norm}"));
            }
            continue;
        }
        if trimmed.starts_with("symbol:") {
            push_unique(&mut out, trimmed);
            continue;
        }
        if trimmed.starts_with("OP-")
            && trimmed.len() <= 48
            && trimmed
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
        {
            push_unique(&mut out, &format!("op-rule-{trimmed}"));
            continue;
        }
        let candidate = if let Some((lhs, rhs)) = trimmed.rsplit_once('=')
            && !lhs.is_empty()
            && !rhs.is_empty()
            && (rhs.contains('/') || rhs.contains('\\') || is_bare_code_filename(rhs))
        {
            rhs
        } else {
            trimmed
        };
        let cleaned = strip_file_line_col_suffix(candidate).replace('\\', "/");
        if cleaned.is_empty() {
            continue;
        }
        if looks_like_repo_path(&cleaned) || is_bare_code_filename(&cleaned) {
            push_unique(&mut out, &cleaned);
        }
    }
    out.truncate(MAX_CITATIONS);
    out
}

pub(super) fn touched_scopes(inp: &Input) -> Vec<String> {
    let mut out = Vec::new();
    if !inp.file.is_empty()
        && let Some(parent) = Path::new(&inp.file).parent().and_then(|p| p.to_str())
        && !parent.is_empty()
        && parent != "/"
    {
        push_unique(&mut out, parent);
    }
    for token in inp.command.split_whitespace() {
        let token = token.trim_matches(|c: char| matches!(c, '"' | '\'' | '`'));
        if token.contains('/')
            && !token.starts_with('-')
            && !token.contains("://")
            && token.len() <= 240
        {
            push_unique(&mut out, token);
        }
    }
    out
}

pub(super) fn memory_handles(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0;
    while let Some(tail) = text.get(i..) {
        if tail.is_empty() {
            break;
        }
        if let Some((handle, len)) = take_prefixed(text, i, "mem-", 16, 16)
            .or_else(|| take_prefixed(text, i, "op-receipt-", 16, 16))
            .or_else(|| take_prefixed(text, i, "op-rule-", 1, 64))
            .or_else(|| take_prefixed(text, i, "eff-", 8, 64))
        {
            push_unique(&mut out, &handle);
            i += len.max(1);
            continue;
        }
        if let Some(candidate) = uuid_at(text, i) {
            push_unique(&mut out, candidate);
            i += 36;
            continue;
        }
        i += tail.chars().next().map_or(1, char::len_utf8);
    }
    out.truncate(MAX_CITATIONS);
    out
}

pub(super) fn take_prefixed(
    s: &str,
    i: usize,
    prefix: &str,
    min: usize,
    max: usize,
) -> Option<(String, usize)> {
    let rest = s.get(i..)?.strip_prefix(prefix)?;
    if i > 0 && is_token_char(s.get(..i)?.chars().next_back()?) {
        return None;
    }
    let body: String = rest
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || matches!(*c, '_' | '.' | '-'))
        .collect();
    let valid = if matches!(prefix, "mem-" | "op-receipt-" | "eff-") {
        (min..=max).contains(&body.len()) && is_hex(&body)
    } else {
        (min..=max).contains(&body.len()) && is_rule(&body)
    };
    valid.then(|| (format!("{prefix}{body}"), prefix.len() + body.len()))
}

pub(super) fn uuid_at(s: &str, i: usize) -> Option<&str> {
    let candidate = s.get(i..)?.get(..36)?;
    if !is_memory_id(candidate) || candidate.starts_with("mem-") {
        return None;
    }
    if i > 0
        && s.get(..i)?
            .chars()
            .next_back()
            .is_some_and(|c| is_token_char(c) || c == '/' || c == '\\')
    {
        return None;
    }
    if s.get(i + 36..)
        .and_then(|rest| rest.chars().next())
        .is_some_and(|c| c == '/' || c == '\\')
    {
        return None;
    }
    Some(candidate)
}

pub(super) fn commit_handles(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let lower = text.to_ascii_lowercase();
    let mut offset = 0usize;
    while let Some(tail) = lower.get(offset..) {
        let Some(rel_at) = tail.find("commit:") else {
            break;
        };
        let abs_at = offset + rel_at;
        let left_bounded = abs_at == 0
            || lower
                .get(..abs_at)
                .and_then(|p| p.chars().next_back())
                .is_none_or(|c| !is_token_char(c));
        let after_idx = abs_at + "commit:".len();
        let after = lower.get(after_idx..).unwrap_or("");
        if left_bounded && let Some(sha) = hex_run(after, 7, 40) {
            push_unique(&mut out, &sha);
            offset = after_idx + sha.len();
        } else {
            offset = after_idx;
        }
    }
    out.truncate(MAX_CITATIONS);
    out
}

pub(super) fn strip_file_line_col_suffix(raw: &str) -> &str {
    let before_hash = raw.split('#').next().unwrap_or(raw);
    let mut cur = before_hash;
    for _ in 0..2 {
        if let Some((prefix, tail)) = cur.rsplit_once(':')
            && !prefix.is_empty()
            && !(prefix.len() == 1 && prefix.bytes().all(|b| b.is_ascii_alphabetic()))
            && !tail.is_empty()
            && tail
                .bytes()
                .all(|b| b.is_ascii_digit() || matches!(b, b'-' | b'L' | b'C'))
            && tail.bytes().any(|b| b.is_ascii_digit())
        {
            cur = prefix;
        } else {
            break;
        }
    }
    cur
}

pub(super) fn file_handles(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut offset = 0usize;
    while let Some(tail) = text.get(offset..) {
        let Some(rel_at) = tail.find("file:") else {
            break;
        };
        let abs_at = offset + rel_at;
        let prev_char = text.get(..abs_at).and_then(|p| p.chars().next_back());
        let left_bounded = prev_char.is_none_or(|c| !is_token_char(c) && c != '/');
        let after_idx = abs_at + "file:".len();
        let after = text.get(after_idx..).unwrap_or("");
        if left_bounded && !after.starts_with("//") {
            let token: String = after
                .chars()
                .take_while(|c| {
                    !c.is_whitespace()
                        && !matches!(
                            *c,
                            '`' | '"'
                                | '\''
                                | '('
                                | ')'
                                | '['
                                | ']'
                                | '{'
                                | '}'
                                | '<'
                                | '>'
                                | ','
                                | ';'
                        )
                })
                .collect();
            let trimmed = token.trim_end_matches(['.', ':', ',']);
            let clean = strip_file_line_col_suffix(trimmed);
            if !clean.is_empty()
                && !clean.contains("://")
                && !clean.starts_with('$')
                && clean.len() <= 240
            {
                push_unique(&mut out, clean);
            }
            offset = after_idx + token.len().max(1);
        } else {
            offset = after_idx;
        }
    }
    out.truncate(MAX_CITATIONS);
    out
}

pub(super) fn hex_run(s: &str, min: usize, max: usize) -> Option<String> {
    let run: String = s.chars().take_while(char::is_ascii_hexdigit).collect();
    if !(min..=max).contains(&run.len()) {
        return None;
    }
    if s.len() == run.len() {
        return Some(run);
    }
    let next = s.get(run.len()..)?.chars().next()?;
    if is_token_char(next) { None } else { Some(run) }
}

pub(super) fn push_unique(out: &mut Vec<String>, value: &str) {
    if !value.is_empty() && !out.iter().any(|v| v == value) {
        out.push(value.to_string());
    }
}

pub(super) fn commit_exists(cwd: &str, sha: &str) -> bool {
    !cwd.is_empty()
        && is_hex(sha)
        && (7..=40).contains(&sha.len())
        && std::process::Command::new("git")
            .args(["-C", cwd, "rev-parse", "--verify", "--quiet"])
            .arg(format!("{sha}^{{commit}}"))
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
}

pub(super) fn cited_file_exists(cwd: &str, path: &str) -> bool {
    let clean = strip_file_line_col_suffix(path.trim());
    if clean.is_empty() || clean.contains('\0') {
        return false;
    }
    let p = Path::new(clean);
    if p.is_absolute() {
        return p.exists();
    }
    if cwd.is_empty() {
        return false;
    }
    if Path::new(cwd).join(p).exists() {
        return true;
    }
    find_git_root_for(cwd).is_some_and(|root| Path::new(&root).join(p).exists())
}

pub(super) fn dirty_worktree(path: &str) -> Option<String> {
    let p = Path::new(path);
    if path.is_empty() || !p.is_dir() {
        return None;
    }
    let output = std::process::Command::new("git")
        .args(["-C", path, "status", "--porcelain"])
        .output()
        .ok();
    match output {
        Some(out) if out.status.success() => {
            (!String::from_utf8_lossy(&out.stdout).trim().is_empty())
                .then(|| format!("Vestige ledger: worktree {path} has uncommitted changes."))
        }
        _ => dir_has_file(p).then(|| {
            format!("Vestige ledger: worktree {path} holds files git does not track as a checkout.")
        }),
    }
}

pub(super) fn dir_has_file(dir: &Path) -> bool {
    let mut stack = vec![dir.to_path_buf()];
    let mut seen = 0;
    while let Some(next) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&next) else {
            continue;
        };
        for entry in rd.flatten() {
            seen += 1;
            let path = entry.path();
            if seen > 200 || path.is_file() {
                return true;
            }
            if path.is_dir() {
                stack.push(path);
            }
        }
    }
    false
}

#[derive(Clone, Copy)]
pub(super) struct Span {
    pub(super) start: Option<i64>,
    pub(super) end: Option<i64>,
}

pub(super) fn colliding_path(tool_calls: &Value) -> Option<String> {
    let rows = tool_calls.as_array()?;
    let mut edits: Vec<(String, Span)> = Vec::new();
    for row in rows {
        if !is_edit_tool(v_str(row, &["tool_name", "tool"]).unwrap_or("")) {
            continue;
        }
        let input = row.get("tool_input").unwrap_or(&Value::Null);
        let path = v_str(input, &["file_path", "path", "notebook_path"]).unwrap_or("");
        if path.is_empty() {
            continue;
        }
        edits.push((
            path.to_string(),
            Span {
                start: input.get("start_line").and_then(Value::as_i64),
                end: input.get("end_line").and_then(Value::as_i64),
            },
        ));
    }
    for (i, (path_i, span_i)) in edits.iter().enumerate() {
        for (path_j, span_j) in edits.iter().skip(i + 1) {
            if path_i == path_j && spans_overlap(*span_i, *span_j) {
                return Some(path_i.clone());
            }
        }
    }
    None
}

pub(super) fn spans_overlap(a: Span, b: Span) -> bool {
    let (Some(a0), Some(a1)) = (a.start, a.end) else {
        return true;
    };
    let (Some(b0), Some(b1)) = (b.start, b.end) else {
        return true;
    };
    let (a0, a1) = (a0.min(a1), a0.max(a1));
    let (b0, b1) = (b0.min(b1), b0.max(b1));
    a0 <= b1 && b0 <= a1
}

pub(super) fn list_or_none(items: &[String]) -> String {
    if items.is_empty() {
        "none".into()
    } else {
        items.join(", ")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_handles_strips_key_eq_and_filters_prose_slashes() {
        let handles = prompt_handles(
            "Check and/or read/write CI/CD then fix --file=crates/foo/bar.rs and path=Cargo.lock",
        );
        assert!(
            handles.iter().any(|h| h == "crates/foo/bar.rs"),
            "got: {handles:?}"
        );
        assert!(
            handles.iter().any(|h| h == "Cargo.lock"),
            "got: {handles:?}"
        );
        assert!(
            !handles
                .iter()
                .any(|h| h == "and/or" || h == "read/write" || h == "CI/CD")
        );
    }
}
