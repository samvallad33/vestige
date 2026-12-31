use super::*;

pub(super) fn is_test_execution_command(cmd: &str) -> bool {
    let analysis = super::super::shell_ast::analyze_shell(cmd);
    analysis.simple_commands.iter().any(|sc| {
        let Some(first) = sc.words.first() else {
            return false;
        };
        let exe = super::super::shell_ast::exe_basename(first);
        let args: Vec<&str> = sc.words.iter().skip(1).map(String::as_str).collect();
        if args
            .iter()
            .any(|a| matches!(*a, "--help" | "-h" | "--list" | "--no-run" | "--version"))
        {
            return false;
        }
        match exe.as_str() {
            "cargo" => {
                let sub = args
                    .iter()
                    .find(|a| !a.starts_with('+'))
                    .copied()
                    .unwrap_or("");
                matches!(sub, "test" | "nextest")
            }
            "pytest" | "vitest" | "jest" | "mocha" => true,
            "go" => args.first().copied() == Some("test"),
            "node" => args.contains(&"--test"),
            "python" | "python3" | "py" => {
                args.first().copied() == Some("-m")
                    && matches!(args.get(1).copied(), Some("pytest" | "unittest"))
            }
            _ => false,
        }
    })
}

pub(in crate::tools::reflex) fn isolate_unexpected_efference_diff(
    declared_targets: &[String],
    observed_modified: &[String],
    cwd: &str,
) -> Vec<String> {
    let declared_norm: Vec<String> = declared_targets
        .iter()
        .map(|p| normalize_repo_path(p, cwd))
        .filter(|p| !p.is_empty())
        .collect();
    observed_modified
        .iter()
        .map(|p| normalize_repo_path(p, cwd))
        .filter(|norm| !norm.is_empty() && !declared_norm.iter().any(|d| d == norm))
        .collect()
}

pub(super) fn strip_verbatim_win_prefix(s: String) -> String {
    if let Some(rest) = s.strip_prefix("//?/") {
        rest.to_string()
    } else if let Some(rest) = s.strip_prefix("\\\\?\\") {
        rest.replace('\\', "/")
    } else {
        s
    }
}

pub(super) fn has_win_drive_prefix(s: &str) -> bool {
    s.as_bytes().first().is_some_and(u8::is_ascii_alphabetic) && s.as_bytes().get(1) == Some(&b':')
}

pub(super) fn lexical_collapse_slashes(raw: &str) -> String {
    let norm = raw.replace('\\', "/");
    let leading_slash = norm.starts_with('/');
    let has_drive = has_win_drive_prefix(&norm);
    let mut parts: Vec<&str> = Vec::new();
    for seg in norm.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                if parts.len() > usize::from(has_drive) && parts.last().copied() != Some("..") {
                    parts.pop();
                } else if !leading_slash && !has_drive {
                    parts.push("..");
                }
            }
            other => parts.push(other),
        }
    }
    if leading_slash {
        format!("/{}", parts.join("/"))
    } else {
        parts.join("/")
    }
}

pub(super) fn canonicalize_deepest_path(p: &str) -> String {
    let path = Path::new(p);
    let mut probe = path;
    let mut suffix = Vec::new();
    while !probe.exists() {
        let (Some(name), Some(parent)) = (probe.file_name(), probe.parent()) else {
            return p.to_string();
        };
        suffix.push(name);
        probe = parent;
    }
    if probe.exists()
        && let Ok(mut canon) = dunce::canonicalize(probe)
    {
        for comp in suffix.into_iter().rev() {
            canon.push(comp);
        }
        return strip_verbatim_win_prefix(canon.to_string_lossy().replace('\\', "/"));
    }
    p.to_string()
}

static GIT_ROOT_CACHE: std::sync::OnceLock<std::sync::Mutex<HashMap<String, Option<String>>>> =
    std::sync::OnceLock::new();

pub(super) fn find_git_root_for(start: &str) -> Option<String> {
    if start.trim().is_empty() {
        return None;
    }
    let cache = GIT_ROOT_CACHE.get_or_init(|| std::sync::Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock()
        && let Some(hit) = guard.get(start)
    {
        return hit.clone();
    }
    let canon = canonicalize_deepest_path(&lexical_collapse_slashes(start));
    let mut cur = Path::new(&canon);
    if cur.is_file() {
        cur = cur.parent()?;
    }
    let mut found = None;
    for _ in 0..32 {
        if cur.join(".git").exists() {
            found = Some(strip_verbatim_win_prefix(
                cur.to_string_lossy().replace('\\', "/"),
            ));
            break;
        }
        let Some(parent) = cur.parent() else {
            break;
        };
        cur = parent;
    }
    if let Ok(mut guard) = cache.lock() {
        if guard.len() > 256 {
            guard.clear();
        }
        guard.insert(start.to_string(), found.clone());
    }
    found
}

pub(super) fn strip_dir_prefix_rel(full: &str, base: &str) -> Option<String> {
    let base_clean = base.trim_end_matches('/');
    if base_clean.is_empty() {
        return None;
    }
    if full.len() > base_clean.len()
        && full.as_bytes().get(base_clean.len()) == Some(&b'/')
        && full
            .get(..base_clean.len())
            .is_some_and(|p| p.eq_ignore_ascii_case(base_clean))
    {
        return Some(
            full.get(base_clean.len() + 1..)
                .unwrap_or("")
                .trim_start_matches("./")
                .to_string(),
        );
    }
    None
}

/// True when `fossilize` can save a lesson for this file: it is inside the git repo being worked in.
pub(super) fn is_savable_repo_path(raw: &str, cwd: &str) -> bool {
    let norm = normalize_repo_path(raw, cwd);
    let is_abs = |p: &str| p.starts_with('/') || has_win_drive_prefix(p);
    if norm.is_empty() || is_abs(&norm) {
        return false;
    }
    if cwd.trim().is_empty() {
        return true;
    }
    let Some(root) = find_git_root_for(cwd) else {
        return false;
    };
    let raw_n = raw.trim().replace('\\', "/");
    !is_abs(&raw_n)
        || strip_dir_prefix_rel(
            &canonicalize_deepest_path(&lexical_collapse_slashes(&raw_n)),
            &root,
        )
        .is_some()
}

/// `raw` without its line range or symbol, joined to `cwd` and resolved on disk. Empty when
/// `raw` names nothing.
fn resolve_raw_path(raw: &str, cwd: &str) -> String {
    let base = raw.trim().split('#').next().unwrap_or("");
    let no_range = match base.rsplit_once(':') {
        Some((prefix, suffix))
            if !suffix.is_empty()
                && suffix.bytes().all(|b| b.is_ascii_digit() || b == b'-')
                && suffix.bytes().any(|b| b.is_ascii_digit()) =>
        {
            prefix
        }
        _ => base,
    };
    let trimmed = no_range.trim().replace('\\', "/");
    if trimmed.is_empty() {
        return String::new();
    }
    let is_abs = trimmed.starts_with('/') || has_win_drive_prefix(&trimmed);
    let combined = if is_abs || cwd.trim().is_empty() {
        lexical_collapse_slashes(&trimmed)
    } else {
        lexical_collapse_slashes(&format!("{}/{}", cwd.trim().replace('\\', "/"), trimmed))
    };
    if is_abs || !cwd.trim().is_empty() {
        canonicalize_deepest_path(&combined)
    } else {
        combined
    }
}

/// The repo `normalize_repo_path` makes `raw` relative to. Ask while `raw` still says where
/// the file is: the relative path alone cannot.
pub(super) fn edit_repo_root(raw: &str, cwd: &str) -> Option<String> {
    let resolved = resolve_raw_path(raw, cwd);
    if resolved.is_empty() {
        return None;
    }
    find_git_root_for(&resolved).or_else(|| find_git_root_for(cwd))
}

pub(in crate::tools::reflex) fn normalize_repo_path(raw: &str, cwd: &str) -> String {
    let resolved = resolve_raw_path(raw, cwd);
    if resolved.is_empty() {
        return String::new();
    }
    if let Some(git_root) = find_git_root_for(&resolved).or_else(|| find_git_root_for(cwd))
        && let Some(rel) = strip_dir_prefix_rel(&resolved, &git_root)
    {
        return rel;
    }
    if !cwd.trim().is_empty() {
        let cwd_canon = canonicalize_deepest_path(&lexical_collapse_slashes(cwd.trim()));
        if let Some(rel) = strip_dir_prefix_rel(&resolved, &cwd_canon) {
            return rel;
        }
    }
    resolved.trim_start_matches("./").to_string()
}

pub(super) fn is_known_safe_readonly_tool(tool: &str) -> bool {
    let trimmed = tool.trim().to_ascii_lowercase();
    if trimmed.starts_with("mcp__") {
        return false;
    }
    matches!(
        trimmed.as_str(),
        "read"
            | "read_file"
            | "read_files"
            | "read_many_files"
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
            | "list_code_definition_names"
            | "ls"
            | "websearch"
            | "webfetch"
            | "search_web"
            | "web_search"
            | "read_url_content"
            | "fetch_url"
            | "google_web_search"
            | "todowrite"
            | "todo_write"
            | "todoread"
            | "askuserquestion"
            | "ask_user_question"
            | "enterplanmode"
            | "exitplanmode"
            | "skill"
            | "update_focus"
            | "update_steps"
            | "ask_question"
            | "toolsearch"
            | "tool_search"
    )
}
