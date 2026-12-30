//! Test lock levels.
//!
//! Level 1 (`test_lock = true`) blocks test files and edits that mention a test attribute.
//! Level 2 also blocks any change to an inline test block, to the files that decide which
//! tests run, and new code that behaves differently under test.
//!
//! This inspects tool calls. A program the agent runs can still write files, so CI that runs
//! the base branch's tests remains the backstop.

use super::{
    Path, PathBuf, added_lines, fs, strip_slash_line_comment, text_touches_inline_rust_tests,
};

/// `false`/`0` is off and `true`/`1` is level 1. Any other value, non-root section override,
/// or malformed TOML syntax fails closed to level 2. The highest of `test_lock` and
/// `test_lock_level` wins.
pub(super) fn parse_policy_toml_test_lock_level(raw: &str) -> u8 {
    let mut in_section = false;
    let mut max_level: u8 = 0;
    let mut saw_key = false;
    for raw_line in raw.lines() {
        let mut in_single = false;
        let mut in_double = false;
        let mut escaped = false;
        let mut comment_at = raw_line.len();
        for (idx, ch) in raw_line.char_indices() {
            if escaped {
                escaped = false;
                continue;
            }
            if in_double {
                if ch == '\\' {
                    escaped = true;
                } else if ch == '"' {
                    in_double = false;
                }
                continue;
            }
            if in_single {
                if ch == '\'' {
                    in_single = false;
                }
                continue;
            }
            match ch {
                '"' => in_double = true,
                '\'' => in_single = true,
                '#' => {
                    comment_at = idx;
                    break;
                }
                _ => {}
            }
        }
        if in_single || in_double {
            return 2;
        }
        let line = raw_line[..comment_at].trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') {
            if !line.ends_with(']') {
                return 2;
            }
            let header = line[1..line.len() - 1].trim();
            if header.is_empty() {
                return 2;
            }
            in_section = true;
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            return 2;
        };
        let key_t = key.trim();
        if key_t.is_empty() {
            return 2;
        }
        let val_t = value.trim();
        if val_t.is_empty() {
            return 2;
        }
        if matches!(key_t, "test_lock" | "test_lock_level") {
            if in_section {
                return 2;
            }
            saw_key = true;
            let level = match val_t {
                "false" | "0" => 0,
                "true" | "1" => 1,
                _ => 2,
            };
            max_level = max_level.max(level);
        }
    }
    if saw_key { max_level } else { 0 }
}

/// Parses `forbid_python` from `.vestige/policy.toml`.
/// `false`/`0` is off; `true`/`1` or any malformed value/section override fails closed to `true`.
pub(super) fn parse_policy_toml_forbid_python(raw: &str) -> bool {
    let mut in_section = false;
    let mut forbid = false;
    for raw_line in raw.lines() {
        let mut in_single = false;
        let mut in_double = false;
        let mut escaped = false;
        let mut comment_at = raw_line.len();
        for (idx, ch) in raw_line.char_indices() {
            if escaped {
                escaped = false;
                continue;
            }
            if in_double {
                if ch == '\\' {
                    escaped = true;
                } else if ch == '"' {
                    in_double = false;
                }
                continue;
            }
            if in_single {
                if ch == '\'' {
                    in_single = false;
                }
                continue;
            }
            match ch {
                '"' => in_double = true,
                '\'' => in_single = true,
                '#' => {
                    comment_at = idx;
                    break;
                }
                _ => {}
            }
        }
        if in_single || in_double {
            return true;
        }
        let line = raw_line[..comment_at].trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') {
            if !line.ends_with(']') {
                return true;
            }
            in_section = true;
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            return true;
        };
        let key_t = key.trim();
        let val_t = value.trim();
        if key_t == "forbid_python" {
            if in_section {
                return true;
            }
            if !matches!(val_t, "false" | "0") {
                forbid = true;
            }
        }
    }
    forbid
}

pub(super) fn is_python_file_path(raw: &str) -> bool {
    let norm = raw.replace('\\', "/").to_ascii_lowercase();
    let trimmed = norm.trim().trim_end_matches(['.', ' ']);
    let candidate = crate::owasp_testlock::strip_windows_ads(trimmed).trim_end_matches(['.', ' ']);
    let leaf = candidate.rsplit('/').next().unwrap_or(candidate);
    std::path::Path::new(leaf).extension().is_some_and(|ext| {
        ext.eq_ignore_ascii_case("py")
            || ext.eq_ignore_ascii_case("pyw")
            || ext.eq_ignore_ascii_case("pyi")
    })
}

pub(super) fn is_python_shell_exe(exe: &str) -> bool {
    let leaf = exe
        .replace('\\', "/")
        .to_ascii_lowercase()
        .rsplit('/')
        .next()
        .unwrap_or("")
        .to_string();
    let base = leaf.strip_suffix(".exe").unwrap_or(&leaf);
    if matches!(base, "python" | "python3" | "py") {
        return true;
    }
    if let Some(rest) = base.strip_prefix("python3.") {
        return !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit());
    }
    false
}

/// Files that decide which tests run, or whether a failure counts.
pub(super) fn is_test_control_path(raw: &str) -> bool {
    let raw_low = raw.replace('\\', "/").to_ascii_lowercase();
    let stripped = crate::owasp_testlock::strip_windows_ads(&raw_low).trim_end_matches(['.', ' ']);
    let path = format!("/{stripped}");
    let file = path.rsplit('/').next().unwrap_or("");
    let in_dir = |dir: &str| path.ends_with(&format!("/{dir}/{file}"));
    matches!(file, "conftest.py" | "pytest.ini")
        || file.starts_with("jest.config.")
        || file.starts_with("vitest.config.")
        || (file == "nextest.toml" && in_dir(".config"))
        || (file == "mutants.toml" && in_dir(".cargo"))
        || (file.starts_with("check-") && in_dir("scripts"))
}

/// Everything from the item that carries the first test attribute to the end of the file.
/// It starts after the previous item, so an attribute or wrapper added above the tests to
/// disable them counts as a change. No brace matching, which string literals would fool.
fn test_tail(src: &str) -> String {
    let lines: Vec<&str> = src.lines().collect();
    let Some(marker) = lines.iter().enumerate().position(|(idx, line)| {
        if !text_touches_inline_rust_tests(line) {
            return false;
        }
        // A standalone test cfg attribute decorating only a `use ...;` import must not lock
        // thousands of lines of production code below it.
        let compact: String = strip_slash_line_comment(line)
            .chars()
            .filter(|c| !c.is_whitespace())
            .collect();
        if compact.starts_with("#[cfg(") && compact.ends_with(")]") && compact.contains("test") {
            let next_code = lines
                .iter()
                .skip(idx + 1)
                .map(|l| strip_slash_line_comment(l).trim())
                .find(|l| !l.is_empty() && !l.starts_with("#["));
            if next_code.is_some_and(|n| n.starts_with("use ") || n.starts_with("pub use ")) {
                return false;
            }
        }
        true
    }) else {
        return String::new();
    };
    let start = lines
        .iter()
        .take(marker)
        .rposition(|line| {
            let code = strip_slash_line_comment(line).trim_end();
            code.ends_with('}') || code.ends_with(';')
        })
        .map_or(0, |previous_item_end| previous_item_end + 1);
    lines.get(start..).unwrap_or(&[]).join("\n")
}

/// A new line that skips tests or lets code tell that it is being tested.
fn is_test_dodge(line: &str, is_manifest: bool) -> bool {
    let compact: String = strip_slash_line_comment(line)
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    if is_manifest {
        compact.contains("test=false")
            || compact.contains("autotests=false")
            || compact.contains("harness=false")
            || compact == "[[test]]"
    } else {
        compact.contains("cfg!(test)")
            || compact.contains("cfg(not(test))")
            || compact.starts_with("#![cfg(")
    }
}

/// Current content of the target. A file that does not exist yet reads as empty.
fn read_current(path: &str, cwd: Option<&str>) -> Result<String, ()> {
    let mut full = PathBuf::from(path);
    if full.is_relative()
        && let Some(base) = cwd
    {
        full = Path::new(base).join(full);
    }
    match fs::read_to_string(full) {
        Ok(text) => Ok(text.replace('\r', "")),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(String::new()),
        Err(_) => Err(()),
    }
}

/// Why level 2 blocks this write, if it does.
pub(super) fn strict_write_violation(
    path: &str,
    cwd: Option<&str>,
    old_text: Option<&str>,
    new_text: Option<&str>,
) -> Option<&'static str> {
    if is_test_control_path(path) {
        return Some("this file decides which tests run");
    }
    let lower = path.to_ascii_lowercase();
    let is_manifest = lower.ends_with("cargo.toml");
    let is_rust = lower.as_bytes().ends_with(b".rs");
    if !is_rust && !is_manifest {
        return None;
    }
    let Ok(before) = read_current(path, cwd) else {
        return Some("the current file cannot be read");
    };
    let new = new_text.unwrap_or("").replace('\r', "");
    let old = old_text.unwrap_or("").replace('\r', "");
    let after = if old.is_empty() {
        Some(new.clone())
    } else {
        before.contains(&old).then(|| before.replace(&old, &new))
    };
    let dodges = |line: &str| is_test_dodge(line, is_manifest);
    match after {
        Some(after) if is_rust && test_tail(&before) != test_tail(&after) => {
            Some("it changes an inline test block")
        }
        Some(after) => added_lines(&before, &after)
            .into_iter()
            .any(dodges)
            .then_some("it adds a way to skip or detect tests"),
        None if is_rust && !test_tail(&before).is_empty() => {
            Some("the edit cannot be matched against a file that has inline tests")
        }
        None => new
            .lines()
            .any(dodges)
            .then_some("it adds a way to skip or detect tests"),
    }
}

/// Whether a git command rewrites or removes files in the working tree. A `checkout` counts
/// only when it can name paths, so switching to a branch is left alone.
pub(super) fn git_rewrites_paths(args: &[String], cwd: Option<&str>) -> bool {
    let mut rest = args.iter().map(String::as_str);
    let sub = loop {
        match rest.next() {
            Some("-C" | "-c" | "--git-dir" | "--work-tree") => {
                rest.next();
            }
            Some(arg) if arg.starts_with('-') => {}
            other => break other,
        }
    };
    let tail: Vec<&str> = rest.collect();
    let has = |flags: &[&str]| tail.iter().any(|arg| flags.contains(arg));
    let exists = |arg: &str| {
        cwd.map_or_else(|| PathBuf::from(arg), |base| Path::new(base).join(arg))
            .exists()
    };
    match sub {
        Some("rm" | "mv") => true,
        Some("clean") => !has(&["-n", "--dry-run"]),
        Some("restore") => !has(&["--staged", "-S"]) || has(&["--worktree", "-W"]),
        Some("checkout") => tail.iter().any(|arg| {
            matches!(*arg, "--" | "." | ":/")
                || arg.starts_with("--pathspec-from-file")
                || (!arg.starts_with('-') && exists(arg))
        }),
        _ => false,
    }
}

/// Whether removing or rewriting this target would take whole test folders with it.
pub(super) fn is_test_dir_target(token: &str) -> bool {
    let path = token.replace('\\', "/").to_ascii_lowercase();
    matches!(
        path.trim_end_matches('/').rsplit('/').next(),
        Some("tests" | "__tests__")
    )
}

/// Whether a path named by a mutating shell command is protected at level 2.
pub(super) fn strict_shell_target(token: &str, cwd: Option<&str>) -> bool {
    is_test_control_path(token)
        || (token.to_ascii_lowercase().ends_with(".rs")
            && read_current(token, cwd).map_or(true, |src| !test_tail(&src).is_empty()))
}
