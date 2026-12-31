use super::{
    Path, contains_invisible_smuggling_char, split_native_shell_segments,
    tokenize_native_shell_segment,
};

fn has_unsafe_native_readonly_meta(cmd: &str) -> bool {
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
            if c == '&' {
                let prev = i.checked_sub(1).and_then(|p| chars.get(p)).copied();
                let next = chars.get(i + 1).copied();
                if next == Some('&') {
                    i += 2;
                    continue;
                }
                if prev == Some('>') && next.is_some_and(|d| matches!(d, '1' | '2')) {
                    i += 1;
                    continue;
                }
                return true;
            }
            if c == '>' && has_native_file_redirect_target(&cmd.get(i..).unwrap_or("").to_ascii_lowercase()) {
                return true;
            }
        }
        i += 1;
    }
    sq || dq
}

pub(super) fn is_strictly_readonly_shell_in_cwd(cmd: &str, cwd: Option<&str>) -> bool {
    if cmd.chars().any(contains_invisible_smuggling_char) {
        return false;
    }
    let trimmed = cmd.trim();
    if trimmed.is_empty() {
        return true;
    }
    if trimmed.contains("\\\"") || has_unsafe_native_readonly_meta(trimmed) {
        return false;
    }
    let segs = split_native_shell_segments(trimmed);
    if segs.is_empty() {
        return true;
    }
    segs.iter()
        .all(|seg| is_strictly_readonly_native_single_segment(seg, cwd))
}

fn is_strictly_readonly_native_single_segment(trimmed: &str, cwd: Option<&str>) -> bool {
    let raw_toks = tokenize_native_shell_segment(trimmed);
    let Some(first_raw) = raw_toks.first() else {
        return true;
    };
    if first_raw.contains(['/', '\\']) {
        return false;
    }
    let first_owned = first_raw.to_ascii_lowercase();
    let args = raw_toks.get(1..).unwrap_or(&[]);
    let is_search_tool = matches!(first_owned.as_str(), "rg" | "ripgrep" | "grep" | "egrep" | "fgrep");
    let has_pattern_flag = args.iter().any(|t| {
        matches!(t.as_str(), "-e" | "--regexp" | "-f" | "--file")
            || t.starts_with("--regexp=")
            || t.starts_with("--file=")
    });
    let mut seen_positional = 0usize;
    for tok in args {
        let unquoted = tok.trim_matches(|c: char| matches!(c, '"' | '\''));
        if unquoted.is_empty() {
            continue;
        }
        let candidate = if let Some((_, rhs)) = unquoted.split_once('=') {
            rhs
        } else if let Some(rest) = unquoted.strip_prefix("-f").filter(|r| !r.is_empty()) {
            rest
        } else if unquoted.starts_with('-') {
            continue;
        } else {
            if is_search_tool && !has_pattern_flag && seen_positional == 0 {
                seen_positional += 1;
                continue;
            }
            seen_positional += 1;
            unquoted
        };
        if !candidate.is_empty() {
            let resolved = lexical_normalize_native_path_with_cwd(candidate, cwd);
            if is_sensitive_secret_path(&resolved) || is_protected_kernel_path(&resolved) {
                return false;
            }
        }
    }
    let lower = trimmed.to_ascii_lowercase();
    let first = first_owned.as_str();
    if first == "tail"
        && trimmed
            .split_whitespace()
            .skip(1)
            .any(|a| a == "-f" || a.eq_ignore_ascii_case("--follow"))
    {
        return false;
    }
    if lower.starts_with("git ")
        && lower
            .split_whitespace()
            .skip(1)
            .any(|t| t == "-o" || t.starts_with("--output"))
    {
        return false;
    }
    if matches!(first, "rg" | "ripgrep")
        && lower.split_whitespace().skip(1).any(|t| {
            matches!(t, "--pre" | "--pre-glob")
                || t.starts_with("--pre=")
                || t.starts_with("--pre-glob=")
        })
    {
        return false;
    }
    if lower.contains(['(', ')', '{', '}', '@', '$']) {
        return false;
    }
    let toks: Vec<&str> = lower.split_whitespace().collect();
    if first == "git" && toks.get(1) == Some(&"branch") {
        return toks.iter().skip(2).all(|a| {
            matches!(
                *a,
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
    let exact_git_ro = first == "git"
        && toks
            .get(1)
            .is_some_and(|sub| matches!(*sub, "status" | "log" | "diff" | "show" | "rev-parse"))
        && !toks.iter().any(|t| {
            matches!(*t, "--ext-diff" | "-x" | "--exec")
                || t.starts_with("--ext-diff=")
                || t.starts_with("--exec=")
        });
    matches!(
        first,
        "get-childitem"
            | "gci"
            | "ls"
            | "dir"
            | "pwd"
            | "cat"
            | "get-content"
            | "select-string"
            | "rg"
            | "grep"
            | "findstr"
            | "head"
            | "tail"
            | "wc"
            | "which"
            | "where"
            | "whoami"
    ) || exact_git_ro
        || (first == "gh"
            && toks.get(1) == Some(&"run")
            && toks.get(2).is_some_and(|s| matches!(*s, "list" | "view")))
        || toks.as_slice() == ["git", "remote", "-v"]
}

pub(super) fn is_shell_tool(tool: &str) -> bool {
    vestige_hook::rules::is_shell_tool_name(tool)
}

pub(super) fn is_read_tool(tool: &str) -> bool {
    matches!(
        tool.to_ascii_lowercase().as_str(),
        "read"
            | "read_file"
            | "read_files"
            | "read_resource"
            | "list_resources"
            | "view"
            | "view_file"
            | "view_file_outline"
            | "view_code_item"
            | "cat"
            | "grep"
            | "grep_search"
            | "ripgrep"
            | "search"
            | "search_files"
            | "find_in_files"
            | "glob"
            | "find_by_name"
            | "list_dir"
            | "list_files"
    )
}

pub(super) fn is_write_tool(tool: &str) -> bool {
    matches!(
        tool.to_ascii_lowercase().as_str(),
        "write"
            | "edit"
            | "multiedit"
            | "multi_edit"
            | "notebookedit"
            | "notebook_edit"
            | "apply_patch"
            | "apply_diff"
            | "str_replace_editor"
            | "create"
            | "create_file"
            | "edit_file"
            | "editfile"
            | "write_file"
            | "writefile"
            | "write_to_file"
            | "replace"
            | "replace_in_file"
            | "search_and_replace"
            | "insert_content"
            | "replace_file_content"
            | "multi_replace_file_content"
    )
}

pub(super) fn strip_native_ntfs_ads_and_trailing_dots(norm: &str) -> String {
    let parts: Vec<&str> = norm.split('/').collect();
    let last_idx = parts.len().saturating_sub(1);
    parts
        .into_iter()
        .enumerate()
        .map(|(idx, seg)| {
            if seg == "." || seg == ".." || (idx == 0 && seg.len() == 2 && seg.ends_with(':')) {
                return seg;
            }
            let no_ads = if idx == last_idx && !seg.starts_with("$env:") {
                seg.split(':').next().unwrap_or(seg)
            } else {
                seg
            };
            no_ads.trim_end_matches(['.', ' '])
        })
        .collect::<Vec<_>>()
        .join("/")
}

pub(super) fn has_native_file_redirect_target(lower: &str) -> bool {
    let bytes = lower.as_bytes();
    let (mut sq, mut dq, mut i) = (false, false, 0usize);
    while let Some(&b) = bytes.get(i) {
        if b == b'\\' && !sq && let Some(&next) = bytes.get(i + 1) {
            if !dq || matches!(next, b'"' | b'\\' | b'$' | b'`') {
                i += 2;
                continue;
            }
        }
        if b == b'\'' && !dq {
            sq = !sq;
            i += 1;
            continue;
        }
        if b == b'"' && !sq {
            dq = !dq;
            i += 1;
            continue;
        }
        if !sq && !dq && b == b'>' {
            if i > 0 && matches!(bytes.get(i - 1), Some(b'=' | b'-')) {
                i += 1;
                continue;
            }
            let mut j = i + 1;
            if bytes.get(j) == Some(&b'>') {
                j += 1;
            }
            if bytes.get(j) == Some(&b'&') && matches!(bytes.get(j + 1), Some(b'1' | b'2')) {
                i = j + 2;
                continue;
            }
            while bytes.get(j).is_some_and(|ch| matches!(ch, b' ' | b'\t')) {
                j += 1;
            }
            let rest = lower.get(j..).unwrap_or("");
            let is_null_target = ["/dev/null", "$null"].iter().any(|null_dev| {
                rest.strip_prefix(null_dev).is_some_and(|after| {
                    after.is_empty()
                        || after.as_bytes().first().is_some_and(|b| {
                            b.is_ascii_whitespace() || matches!(b, b';' | b'|' | b'&' | b')' | b'}')
                        })
                })
            });
            if is_null_target {
                i = j + 1;
                continue;
            }
            return true;
        }
        i += 1;
    }
    false
}

pub(super) fn has_path_component(p: &str, seg: &str) -> bool {
    let rel = p.trim_start_matches("./");
    rel == seg
        || rel.starts_with(seg) && rel.as_bytes().get(seg.len()) == Some(&b'/')
        || p.ends_with(seg)
            && p.len() > seg.len()
            && p.as_bytes().get(p.len() - seg.len() - 1) == Some(&b'/')
        || p.contains(&format!("/{seg}/"))
}

pub(super) fn ends_with_path(p: &str, suffix: &str) -> bool {
    let rel = p.trim_start_matches("./");
    rel == suffix
        || (p.ends_with(suffix)
            && p.len() > suffix.len()
            && p.as_bytes().get(p.len() - suffix.len() - 1) == Some(&b'/'))
}

pub(super) fn is_sensitive_secret_path(path: &str) -> bool {
    const SECRET_LEAVES: &[&str] = &[
        ".env",
        "id_rsa",
        "id_ed25519",
        "id_dsa",
        "id_ecdsa",
        "credentials.json",
        "auth.json",
        "strata.key",
        ".npmrc",
        ".pypirc",
        ".netrc",
        ".git-credentials",
        "authorized_keys",
        "known_hosts",
    ];
    let p = strip_native_ntfs_ads_and_trailing_dots(
        &lexical_normalize_native_path(path).to_ascii_lowercase(),
    );
    let leaf = p.rsplit('/').next().unwrap_or(p.as_str());
    if matches!(
        leaf,
        ".env.example" | ".env.sample" | ".env.template" | ".env.dist"
    ) {
        return false;
    }
    let ext = Path::new(leaf)
        .extension()
        .and_then(std::ffi::OsStr::to_str)
        .unwrap_or("");
    SECRET_LEAVES.contains(&leaf)
        || leaf.starts_with(".env.")
        || matches!(ext, "pem" | "key" | "p8" | "p12" | "pfx" | "jks")
        || (leaf.starts_with("secret") && matches!(ext, "json" | "yaml" | "yml" | "toml" | "txt"))
        || [".ssh", ".aws", ".kube", ".gnupg", ".config/gh"]
            .iter()
            .any(|seg| has_path_component(&p, seg))
        || ends_with_path(&p, "etc/shadow")
}

pub(super) fn lexical_normalize_native_path(path: &str) -> String {
    lexical_normalize_native_path_with_cwd(path, None)
}

pub(super) fn has_windows_drive_prefix(s: &str) -> bool {
    s.as_bytes().first().is_some_and(u8::is_ascii_alphabetic) && s.as_bytes().get(1) == Some(&b':')
}

pub(super) fn lexical_normalize_native_path_with_cwd(raw: &str, cwd: Option<&str>) -> String {
    let trimmed = raw.trim().replace('\\', "/");
    let combined = if trimmed.starts_with('/')
        || trimmed.starts_with('~')
        || has_windows_drive_prefix(&trimmed)
    {
        trimmed
    } else if let Some(base) = cwd.filter(|c| !c.trim().is_empty()) {
        format!("{}/{trimmed}", base.trim().replace('\\', "/"))
    } else {
        trimmed
    };
    let leading = combined.starts_with('/');
    let has_drive_root = has_windows_drive_prefix(&combined);
    let mut parts: Vec<&str> = Vec::new();
    for seg in combined.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                if parts.len() > usize::from(has_drive_root) && parts.last().copied() != Some("..")
                {
                    parts.pop();
                } else if !leading && !has_drive_root {
                    parts.push("..");
                }
            }
            other => parts.push(other),
        }
    }
    if leading {
        format!("/{}", parts.join("/"))
    } else {
        parts.join("/")
    }
}

pub(super) fn is_protected_kernel_path(path: &str) -> bool {
    let p = strip_native_ntfs_ads_and_trailing_dots(
        &lexical_normalize_native_path(path).to_ascii_lowercase(),
    );
    let rel = p.trim_start_matches("./");
    [".operator", ".vestige", ".gemini/config/plugins/vestige"]
        .iter()
        .any(|seg| has_path_component(&p, seg))
        || rel.starts_with(".gemini/config/plugins/vestige")
        || [".git/hooks/", ".claude/hooks/", ".gemini/hooks/"]
            .iter()
            .any(|d| rel.starts_with(d) || p.contains(&format!("/{d}")))
        || [
            ".claude/settings.json",
            ".cursor/hooks.json",
            "compiled_rules.json",
            "strata.key",
        ]
        .iter()
        .any(|f| ends_with_path(&p, f))
        || p.contains("/rules/compiled_rules")
        || (p.contains("/log/")
            && Path::new(&p)
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("seg")))
}

pub(super) fn push_unique_candidate_path(out: &mut Vec<String>, raw: &str) {
    let trimmed = raw.trim().trim_matches(|c: char| c == '"' || c == '\'');
    if !trimmed.is_empty()
        && trimmed != "/dev/null"
        && !out.iter().any(|existing| existing == trimmed)
    {
        out.push(trimmed.to_string());
    }
}
