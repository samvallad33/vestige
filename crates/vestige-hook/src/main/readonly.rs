use super::{
    Path, SepOp, base_exe_name, has_unquoted_file_redirect_target,
    is_protected_kernel_path_with_context, is_sensitive_secret_path, lexical_normalize_path,
    looks_like_secret_dotfile_glob, split_top_level_segments_with_ops, tokenize_shell_segment,
};

fn has_unsafe_readonly_meta(cmd: &str) -> bool {
    let chars: Vec<char> = cmd.chars().collect();
    let (mut sq, mut dq, mut i) = (false, false, 0usize);
    while let Some(&c) = chars.get(i) {
        if c == '\\' && !sq && let Some(&next) = chars.get(i + 1) {
            if !dq || matches!(next, '"' | '\\' | '$' | '`') {
                i += 2;
                continue;
            }
        }
        if c == '\'' && !dq {
            sq = !sq;
            i += 1;
            continue;
        }
        if c == '"' && !sq {
            dq = !dq;
            i += 1;
            continue;
        }
        if dq && (c == '`' || (c == '$' && chars.get(i + 1) == Some(&'('))) {
            return true;
        }
        if !sq && !dq {
            if matches!(c, '\n' | '\r' | '`' | '<' | '(' | ')' | '{' | '}' | '@' | '$') {
                return true;
            }
            if c == '>' {
                if i > 0 && chars.get(i - 1) == Some(&'&') {
                    return true;
                }
                if chars.get(i + 1) == Some(&'&')
                    && chars.get(i + 2).is_some_and(|d| d.is_ascii_digit() || *d == '-')
                {
                    i += 3;
                    continue;
                }
                if has_unquoted_file_redirect_target(cmd.get(i..).unwrap_or("")) {
                    return true;
                }
            }
        }
        i += 1;
    }
    sq || dq
}

pub(super) fn contains_invisible_smuggling_char(c: char) -> bool {
    let code = u32::from(c);
    code == 0
        || (0x200B..=0x200F).contains(&code)
        || (0x202A..=0x202E).contains(&code)
        || (0x2060..=0x206F).contains(&code)
        || code == 0xFEFF
        || (0xE0000..=0xE007F).contains(&code)
}

pub(super) fn strip_shell_comment_for_dialect(cmd: &str, is_ps: bool) -> String {
    let mut clean = String::with_capacity(cmd.len());
    for ch in cmd.chars() {
        if contains_invisible_smuggling_char(ch) {
            continue;
        }
        let code = u32::from(ch);
        if matches!(code, 0x00A0 | 0x2000..=0x200A | 0x202F | 0x205F | 0x3000) {
            clean.push(' ');
        } else {
            clean.push(ch);
        }
    }
    let chars: Vec<char> = clean.chars().collect();
    let mut out = String::with_capacity(clean.len());
    let (mut sq, mut dq, mut i) = (false, false, 0usize);
    while let Some(&c) = chars.get(i) {
        if is_ps
            && c == '`'
            && !sq
            && let Some(&nx) = chars.get(i + 1)
        {
            out.push(c);
            out.push(nx);
            i += 2;
            continue;
        }
        if !is_ps
            && c == '\\'
            && !sq
            && let Some(&nx) = chars.get(i + 1)
        {
            out.push(c);
            out.push(nx);
            i += 2;
            continue;
        }
        // ANSI-C `$'...'` quoting: preserve `\'` and `\\` without inverting single-quote state.
        if !sq && !dq && c == '$' && chars.get(i + 1) == Some(&'\'') {
            out.push('$');
            out.push('\'');
            i += 2;
            while let Some(&ac) = chars.get(i) {
                if ac == '\\'
                    && let Some(&anx) = chars.get(i + 1)
                {
                    out.push(ac);
                    out.push(anx);
                    i += 2;
                    continue;
                }
                out.push(ac);
                i += 1;
                if ac == '\'' {
                    break;
                }
            }
            continue;
        }
        if c == '\'' && !dq {
            sq = !sq;
            out.push(c);
            i += 1;
            continue;
        }
        if c == '"' && !sq {
            dq = !dq;
            out.push(c);
            i += 1;
            continue;
        }
        if !sq
            && !dq
            && c == '#'
            && (i == 0
                || chars
                    .get(i - 1)
                    .is_some_and(|p| p.is_whitespace() || matches!(*p, ';' | '&' | '|' | '(')))
        {
            while let Some(&cc) = chars.get(i) {
                if cc == '\n' {
                    break;
                }
                i += 1;
            }
            continue;
        }
        out.push(c);
        i += 1;
    }
    out
}

pub(super) fn is_rg_pre_flag(tok_lower: &str) -> bool {
    matches!(tok_lower, "--pre" | "--pre-glob")
        || tok_lower.starts_with("--pre=")
        || tok_lower.starts_with("--pre-glob=")
}

/// Extracts only genuine target file/directory path operands from `rg` / `grep` arguments,
/// skipping the regex search pattern (`rg ".env.local" src/` -> pattern is `".env.local"`, path is `"src/"`)!
pub(super) fn extract_search_tool_file_operands<'a>(exe: &str, args: &'a [String]) -> Vec<&'a str> {
    let mut paths = Vec::new();
    let mut has_explicit_pattern_flag = false;
    let mut idx = 0usize;
    while let Some(tok) = args.get(idx) {
        let low = tok.to_ascii_lowercase();
        if matches!(low.as_str(), "-e" | "--regexp") {
            has_explicit_pattern_flag = true;
            idx += 2;
            continue;
        }
        if low.starts_with("--regexp=") || (tok.starts_with("-e") && tok.len() > 2) {
            has_explicit_pattern_flag = true;
            idx += 1;
            continue;
        }
        if matches!(low.as_str(), "-f" | "--file") {
            has_explicit_pattern_flag = true;
            if let Some(p) = args.get(idx + 1) {
                paths.push(p.as_str());
            }
            idx += 2;
            continue;
        }
        if let Some(p) = tok.strip_prefix("-f").filter(|s| !s.is_empty()) {
            has_explicit_pattern_flag = true;
            paths.push(p);
            idx += 1;
            continue;
        }
        if let Some(p) = tok.strip_prefix("--file=") {
            has_explicit_pattern_flag = true;
            paths.push(p);
            idx += 1;
            continue;
        }
        if matches!(low.as_str(), "--files") && matches!(exe, "rg" | "ripgrep") {
            has_explicit_pattern_flag = true;
        }
        idx += 1;
    }

    let mut seen_positional = 0usize;
    let mut after_dd = false;
    let mut i = 0usize;
    while let Some(tok) = args.get(i) {
        if after_dd {
            if has_explicit_pattern_flag || seen_positional > 0 {
                paths.push(tok.as_str());
            }
            seen_positional += 1;
            i += 1;
            continue;
        }
        if tok == "--" {
            after_dd = true;
            i += 1;
            continue;
        }
        let low = tok.to_ascii_lowercase();
        if matches!(
            low.as_str(),
            "-e" | "--regexp"
                | "-f"
                | "--file"
                | "-g"
                | "--glob"
                | "-t"
                | "--type"
                | "-T"
                | "--type-not"
                | "-m"
                | "--max-count"
                | "-A"
                | "-B"
                | "-C"
                | "--after-context"
                | "--before-context"
                | "--context"
                | "--color"
                | "--threads"
                | "-j"
                | "--max-depth"
                | "--max-filesize"
                | "--include"
                | "--exclude"
                | "--exclude-dir"
        ) {
            i += 2;
            continue;
        }
        if tok.starts_with('-') {
            i += 1;
            continue;
        }
        if has_explicit_pattern_flag || seen_positional > 0 {
            paths.push(tok.as_str());
        }
        seen_positional += 1;
        i += 1;
    }
    paths
}

pub(super) fn is_strictly_readonly_shell_in_cwd(
    cmd: &str,
    cwd: Option<&str>,
    data_dir: Option<&Path>,
) -> bool {
    if cmd.chars().any(contains_invisible_smuggling_char) {
        return false;
    }
    let trimmed = cmd.trim();
    if trimmed.is_empty() {
        return true;
    }
    if has_unsafe_readonly_meta(trimmed) {
        return false;
    }
    let segs = split_top_level_segments_with_ops(trimmed);
    if segs.is_empty() {
        return true;
    }
    if segs
        .iter()
        .any(|(_, op)| matches!(op, Some(SepOp::Background | SepOp::Newline)))
    {
        return false;
    }
    segs.iter()
        .all(|(seg, _)| is_strictly_readonly_single_segment(seg, cwd, data_dir))
}

fn is_strictly_readonly_single_segment(
    trimmed: &str,
    cwd: Option<&str>,
    data_dir: Option<&Path>,
) -> bool {
    let toks = tokenize_shell_segment(trimmed);
    let Some(first_raw) = toks.first() else {
        return true;
    };
    if first_raw.contains(['/', '\\']) {
        return false;
    }
    let first = base_exe_name(first_raw);
    let args = toks.get(1..).unwrap_or(&[]);

    if first == "command"
        && args
            .first()
            .is_some_and(|a| matches!(a.as_str(), "-v" | "-V"))
        && args.len() <= 3
    {
        return true;
    }
    if (first == "tail"
        && args.iter().any(|t| {
            t == "--follow"
                || t.starts_with("--follow=")
                || t.strip_prefix('-')
                    .filter(|s| !s.starts_with('-'))
                    .is_some_and(|s| s.contains('f') || s.contains('F'))
        }))
        || (matches!(first.as_str(), "rg" | "ripgrep")
            && args.iter().any(|t| is_rg_pre_flag(&t.to_ascii_lowercase())))
        || (first == "git"
            && args
                .iter()
                .any(|t| t == "-o" || t.to_ascii_lowercase().starts_with("--output")))
    {
        return false;
    }
    if first == "git"
        && args
            .first()
            .is_some_and(|a| a.eq_ignore_ascii_case("branch"))
    {
        return args.iter().skip(1).all(|t| {
            matches!(
                t.as_str(),
                "-a" | "--all"
                    | "-r"
                    | "--remotes"
                    | "-v"
                    | "-vv"
                    | "--verbose"
                    | "--list"
                    | "--show-current"
                    | "--merged"
                    | "--no-merged"
                    | "--color"
                    | "--no-color"
            )
        });
    }

    let path_candidates: Vec<&str> = if matches!(
        first.as_str(),
        "rg" | "ripgrep" | "grep" | "egrep" | "fgrep"
    ) {
        extract_search_tool_file_operands(&first, args)
    } else {
        args.iter().map(String::as_str).collect()
    };

    for raw_tok in path_candidates {
        let cleaned = raw_tok.trim_matches(['"', '\'']);
        if looks_like_secret_dotfile_glob(cleaned) {
            return false;
        }
        let candidate = if let Some((_, rhs)) = cleaned.split_once('=') {
            rhs
        } else if let Some(rest) = cleaned.strip_prefix("-f").filter(|r| !r.is_empty()) {
            rest
        } else if cleaned.starts_with('-') {
            continue;
        } else {
            cleaned
        };
        if !candidate.is_empty() {
            let resolved = lexical_normalize_path(candidate, cwd);
            if is_sensitive_secret_path(&resolved)
                || is_protected_kernel_path_with_context(&resolved, false, data_dir)
            {
                return false;
            }
        }
    }
    let exact_git_ro = first == "git"
        && args.first().is_some_and(|sub| {
            matches!(
                sub.to_ascii_lowercase().as_str(),
                "status" | "log" | "diff" | "show" | "rev-parse"
            )
        })
        && !args.iter().any(|t| {
            let low = t.to_ascii_lowercase();
            matches!(low.as_str(), "--ext-diff" | "-x" | "--exec")
                || low.starts_with("--ext-diff=")
                || low.starts_with("--exec=")
        });
    let exact_git_remote_v = first == "git"
        && args.len() == 2
        && args
            .first()
            .is_some_and(|a| a.eq_ignore_ascii_case("remote"))
        && args.get(1).is_some_and(|a| a == "-v");
    let exact_gh_run_ro = first == "gh"
        && args.first().is_some_and(|a| a.eq_ignore_ascii_case("run"))
        && args
            .get(1)
            .is_some_and(|a| matches!(a.to_ascii_lowercase().as_str(), "list" | "view"));
    matches!(
        first.as_str(),
        "get-childitem"
            | "gci"
            | "ls"
            | "dir"
            | "pwd"
            | "cat"
            | "get-content"
            | "select-string"
            | "rg"
            | "ripgrep"
            | "grep"
            | "findstr"
            | "head"
            | "tail"
            | "wc"
            | "which"
            | "where"
            | "whoami"
    ) || exact_git_ro
        || exact_git_remote_v
        || exact_gh_run_ro
}
