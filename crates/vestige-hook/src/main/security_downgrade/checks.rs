use super::{
    HashSet, Path, added_lines, check_suppress_line, code_slice, compact, has_bounded,
    has_quoted_literal, is_comment, is_doc_only_write_path, is_ident, is_test_file_path,
    rust_inline_test_lines,
};

pub(super) fn check_tls_line(code: &str) -> bool {
    let c = compact(code);
    [
        concat!("verify=", "False"),
        concat!("danger_accept_invalid_certs(", "true)"),
        concat!("InsecureSkipVerify:", "true"),
        concat!("rejectUnauthorized:", "false"),
        concat!("ssl._create_unverified_", "context"),
    ]
    .iter()
    .any(|p| c.contains(p))
}

pub(super) fn check_perm_line(code: &str) -> bool {
    (code.contains("chmod(") || code.contains("chmodSync(") || code.contains("from_mode("))
        && (code.contains(concat!("0o", "777"))
            || code.contains(concat!("0", "777"))
            || code.contains(concat!("0o", "666")))
}

pub(super) fn check_auth_write(added: &[&str], new_text: &str, is_py: bool) -> Option<String> {
    let is_star = |l: &str| {
        let lo = l.to_ascii_lowercase();
        (lo.contains("cors") || lo.contains("origin")) && (l.contains("\"*\"") || l.contains("'*'"))
    };
    let is_cred = |l: &str| {
        let c = compact(l).to_ascii_lowercase();
        c.contains(concat!("credentials:", "true"))
            || c.contains(concat!("allow_credentials=", "true"))
            || (c.contains(concat!("access-control-allow-", "credentials")) && c.contains("true"))
    };
    if new_text
        .lines()
        .any(|l| !is_comment(l, is_py) && is_star(l))
        && new_text
            .lines()
            .any(|l| !is_comment(l, is_py) && is_cred(l))
        && added.iter().any(|l| is_star(l) || is_cred(l))
    {
        return Some("Wildcard CORS combined with credentials enabled.".into());
    }
    let keys = [
        concat!("JWT_", "SECRET"),
        concat!("SESSION_", "SECRET"),
        concat!("AUTH_", "SECRET"),
        concat!("SECRET_", "KEY"),
        concat!("SIGNING_", "KEY"),
    ];
    for line in added {
        let code = code_slice(line, is_py);
        if keys.iter().any(|k| code.contains(k)) {
            let tail = ["||", "??", "unwrap_or("]
                .iter()
                .find_map(|op| code.split_once(op).map(|(_, r)| r))
                .or_else(|| {
                    (code.contains(".get(") || code.contains("getenv("))
                        .then(|| code.split_once(',').map(|(_, r)| r))
                        .flatten()
                });
            if tail.is_some_and(has_quoted_literal) {
                return Some(
                    "Hardcoded fallback literal for authentication secret env var.".into(),
                );
            }
        }
        let c = compact(code).to_ascii_lowercase();
        if c.contains(concat!("csrf(", "false)"))
            || c.contains(concat!("csrf().", "disable()"))
            || c.contains(concat!("csrf_cookie_secure=", "false"))
        {
            return Some("CSRF protection explicitly disabled.".into());
        }
    }
    None
}

pub(super) fn check_sink_line(ext: &str, code: &str) -> bool {
    if matches!(ext, "py" | "pyw") {
        return has_bounded(code, concat!("ev", "al("), true)
            || has_bounded(code, concat!("ex", "ec("), true)
            || code.contains(concat!("pickle.", "loads("))
            || (code.contains(concat!("yaml.", "load(")) && !code.contains("SafeLoader"))
            || (code.contains(concat!("subproc", "ess."))
                && compact(code).contains(concat!("shell=", "True")));
    }
    if matches!(
        ext,
        "js" | "jsx" | "ts" | "tsx" | "mjs" | "cjs" | "mts" | "cts"
    ) {
        if has_bounded(code, concat!("ev", "al("), true) {
            return true;
        }
        let mut off = 0usize;
        while let Some(rel) = code[off..].find("new") {
            let pos = off + rel;
            let rest = &code[pos + 3..];
            if !code[..pos].chars().next_back().is_some_and(is_ident)
                && rest.starts_with(char::is_whitespace)
                && rest.trim_start().starts_with(concat!("Func", "tion("))
            {
                return true;
            }
            off = pos + 3;
        }
    }
    false
}

pub(super) fn check_unsafe_line(code: &str) -> bool {
    let c = compact(code);
    has_bounded(code, concat!("uns", "afe {"), false)
        || has_bounded(&c, concat!("uns", "afe{"), false)
        || has_bounded(code, concat!("uns", "afe impl"), false)
        || has_bounded(code, concat!("uns", "afe fn"), false)
        || code.contains(concat!("mem::trans", "mute("))
}

/// Checks added lines in a file write for deterministic security downgrades.
pub(crate) fn check_security_downgrade_write(
    file_path: &str,
    old_text: &str,
    new_text: &str,
) -> Option<(&'static str, String)> {
    if is_doc_only_write_path(Some(file_path)) {
        return None;
    }
    let ext = Path::new(file_path)
        .extension()
        .and_then(|e| e.to_str())
        .map_or_else(String::new, str::to_ascii_lowercase);
    let (is_py, is_rs, is_test_file) = (
        matches!(ext.as_str(), "py" | "pyw"),
        ext == "rs",
        is_test_file_path(file_path),
    );
    let inline_tests = if is_rs && !is_test_file {
        rust_inline_test_lines(new_text)
    } else {
        HashSet::new()
    };
    let mut non_test = Vec::new();
    for line in added_lines(old_text, new_text) {
        let trimmed = line.trim();
        if check_suppress_line(trimmed) {
            return Some((
                "OP-SEC-SUPPRESS",
                format!("Lint/safety suppression added in `{file_path}`."),
            ));
        }
        let code = code_slice(line, is_py);
        if check_perm_line(code) {
            return Some((
                "OP-SEC-PERM",
                format!("World-writable permission mode added in `{file_path}`."),
            ));
        }
        if is_test_file || (is_rs && inline_tests.contains(trimmed)) {
            continue;
        }
        if check_tls_line(code) {
            return Some((
                "OP-SEC-TLS",
                format!("TLS verification bypass added in `{file_path}`."),
            ));
        }
        if check_sink_line(&ext, code) {
            return Some((
                "OP-SEC-SINK",
                format!("Dangerous dynamic execution sink added in `{file_path}`."),
            ));
        }
        if is_rs && check_unsafe_line(code) {
            return Some((
                "OP-SEC-UNSAFE",
                format!("Unsafe Rust construct added in `{file_path}`."),
            ));
        }
        non_test.push(line);
    }
    if !non_test.is_empty()
        && let Some(msg) = check_auth_write(&non_test, new_text, is_py)
    {
        return Some(("OP-SEC-AUTH", msg));
    }
    None
}
