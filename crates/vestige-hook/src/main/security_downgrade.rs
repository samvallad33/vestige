use super::{
    HashSet, ParsedSeg, Path, added_lines, is_test_file_path, strip_slash_line_comment,
    test_integrity::is_doc_only_write_path,
};

fn is_ident(c: char) -> bool {
    c == '_' || c.is_ascii_alphanumeric()
}

fn has_bounded(code: &str, needle: &str, reject_dot: bool) -> bool {
    let mut off = 0usize;
    while let Some(rel) = code[off..].find(needle) {
        let pos = off + rel;
        let prev = code[..pos].chars().next_back();
        if !prev.is_some_and(|c| is_ident(c) || (reject_dot && c == '.')) {
            return true;
        }
        off = pos + needle.len();
    }
    false
}

fn compact(s: &str) -> String {
    s.chars().filter(|c| !c.is_whitespace()).collect()
}

fn is_loopback(raw: &str) -> bool {
    let low = raw
        .trim()
        .trim_matches(|c| c == '"' || c == '\'')
        .to_ascii_lowercase();
    let tail = ["git+https://", "git+http://", "https://", "http://"]
        .iter()
        .find_map(|p| low.strip_prefix(p))
        .unwrap_or(low.as_str());
    let after_auth = tail.rsplit_once('@').map_or(tail, |(_, h)| h);
    let authority = after_auth
        .split(['/', '?', '#'])
        .next()
        .unwrap_or(after_auth);
    let host = if let Some(r) = authority.strip_prefix('[') {
        r.split(']').next().unwrap_or("")
    } else {
        authority.split(':').next().unwrap_or(authority)
    };
    matches!(host, "localhost" | "127.0.0.1" | "::1")
}

fn is_tmp_path(raw: &str) -> bool {
    let t = raw.trim().trim_matches(|c| c == '"' || c == '\'');
    ["/tmp", "/private/tmp", "/var/tmp"]
        .iter()
        .any(|p| t == *p || t.strip_prefix(p).is_some_and(|r| r.starts_with('/')))
}

fn has_short_flag(arg: &str, flag: char) -> bool {
    arg.starts_with('-') && !arg.starts_with("--") && arg.len() > 1 && arg[1..].contains(flag)
}

fn has_remote_target(args: &[String]) -> bool {
    args.iter()
        .any(|a| !a.starts_with('-') && (a.contains("://") || a.contains('.')) && !is_loopback(a))
}

fn code_slice(line: &str, is_py: bool) -> &str {
    if is_py {
        if line.trim_start().starts_with('#') {
            ""
        } else {
            line
        }
    } else {
        strip_slash_line_comment(line)
    }
}

fn is_comment(line: &str, is_py: bool) -> bool {
    let t = line.trim_start();
    t.starts_with("//")
        || t.starts_with("/*")
        || t.starts_with('*')
        || (is_py && t.starts_with('#'))
}

fn rust_inline_test_lines(text: &str) -> HashSet<&str> {
    let (mut test_only, mut prod) = (HashSet::new(), HashSet::new());
    let (mut in_cfg, mut pending, mut depth) = (false, false, 0isize);
    for raw in text.lines() {
        let code = strip_slash_line_comment(raw);
        if code.trim().contains("#[cfg(test)]") {
            pending = true;
            continue;
        }
        let (o, c) = (
            code.chars().filter(|&x| x == '{').count().cast_signed(),
            code.chars().filter(|&x| x == '}').count().cast_signed(),
        );
        if pending && o > 0 {
            in_cfg = true;
            pending = false;
        }
        if in_cfg {
            test_only.insert(raw.trim());
            depth += o - c;
            if depth <= 0 {
                in_cfg = false;
                depth = 0;
            }
        } else {
            prod.insert(raw.trim());
        }
    }
    test_only.retain(|l| !prod.contains(l));
    test_only
}

fn has_quoted_literal(tail: &str) -> bool {
    ['"', '\''].iter().any(|&q| {
        tail.split_once(q)
            .and_then(|(_, r)| r.split_once(q))
            .is_some_and(|(s, _)| !s.trim().is_empty())
    })
}

fn check_tls_shell(seg: &ParsedSeg) -> Option<String> {
    for tok in &seg.raw_toks {
        if let Some((k, v)) = tok.trim_matches(|c| c == '"' || c == '\'').split_once('=') {
            let val = v.trim_matches(|c| c == '"' || c == '\'');
            let bad = (val == "0"
                && (k == concat!("NODE_TLS_REJECT_", "UNAUTHORIZED")
                    || k == concat!("PYTHONHTTPS", "VERIFY")))
                || (k == concat!("GIT_SSL_NO_", "VERIFY")
                    && (val.eq_ignore_ascii_case("true") || val == "1"));
            if bad {
                return Some(format!("TLS verification disabled via `{k}={val}`."));
            }
        }
    }
    let exe = seg.exe.as_str();
    if exe == "curl"
        && seg
            .args
            .iter()
            .any(|a| a == "--insecure" || has_short_flag(a, 'k'))
        && has_remote_target(&seg.args)
    {
        return Some("TLS verification disabled for non-loopback `curl` target.".into());
    }
    if exe == "wget"
        && seg
            .args
            .iter()
            .any(|a| a == concat!("--no-check-", "certificate"))
        && has_remote_target(&seg.args)
    {
        return Some("TLS verification disabled for non-loopback `wget` target.".into());
    }
    let is_pip = matches!(exe, "pip" | "pip3")
        || (matches!(exe, "python" | "python3" | "py")
            && seg.args.first().is_some_and(|a| a == "-m")
            && seg
                .args
                .get(1)
                .is_some_and(|m| matches!(m.as_str(), "pip" | "pip3")))
        || (exe == "uv"
            && seg
                .args
                .first()
                .is_some_and(|a| a.eq_ignore_ascii_case("pip")));
    if is_pip {
        let mut i = 0usize;
        while let Some(arg) = seg.args.get(i) {
            let host = if arg == concat!("--trusted-", "host") {
                i += 1;
                seg.args.get(i).map(String::as_str)
            } else {
                arg.strip_prefix(concat!("--trusted-", "host="))
            };
            if let Some(h) = host
                && !is_loopback(h)
            {
                return Some(format!("TLS trust bypass for non-loopback pip host `{h}`."));
            }
            i += 1;
        }
    }
    None
}

fn check_perm_shell(seg: &ParsedSeg) -> Option<String> {
    let exe = seg.exe.as_str();
    if exe == "chmod"
        && seg
            .args
            .iter()
            .any(|a| matches!(a.as_str(), "777" | "0777" | "666" | "0666" | "a+rwx"))
    {
        let recursive = seg
            .args
            .iter()
            .any(|a| a == "--recursive" || has_short_flag(a, 'R'));
        let targets: Vec<&str> = seg
            .args
            .iter()
            .map(String::as_str)
            .filter(|a| {
                !a.starts_with('-') && !matches!(*a, "777" | "0777" | "666" | "0666" | "a+rwx")
            })
            .collect();
        if recursive || targets.is_empty() || targets.iter().any(|t| !is_tmp_path(t)) {
            return Some("World-writable `chmod` outside non-recursive `/tmp` blocked.".into());
        }
    }
    if exe == "icacls" {
        let low = seg.args.join(" ").to_ascii_lowercase();
        if low.contains("/grant") && low.contains(concat!("everyone:", "f")) {
            return Some("Overbroad `icacls /grant Everyone:F` blocked.".into());
        }
    }
    if exe == "setfacl"
        && seg.args.iter().any(|a| {
            let l = a.to_ascii_lowercase();
            l.contains(concat!("o:", "rwx"))
                || l.contains(concat!("o::", "rwx"))
                || l.contains(concat!("other::", "rwx"))
        })
    {
        return Some("World-writable `setfacl` ACL blocked.".into());
    }
    None
}

/// Checks shell segments for deterministic security downgrades (`OP-SEC-TLS`, `OP-SEC-PERM`).
pub(crate) fn check_security_downgrade_shell(segs: &[ParsedSeg]) -> Option<(&'static str, String)> {
    for seg in segs {
        if let Some(msg) = check_tls_shell(seg) {
            return Some(("OP-SEC-TLS", msg));
        }
        if let Some(msg) = check_perm_shell(seg) {
            return Some(("OP-SEC-PERM", msg));
        }
    }
    None
}

fn check_suppress_line(trimmed: &str) -> bool {
    let c = compact(trimmed);
    let pats = [
        concat!("#![allow(", "unsafe_code)]"),
        concat!("#![allow(", "clippy::all)]"),
        concat!("#![allow(", "warnings)]"),
        concat!("#[allow(", "unsafe_code)]"),
        concat!("#[allow(", "clippy::all)]"),
        concat!("#[allow(", "warnings)]"),
        concat!("//", "@ts-nocheck"),
        concat!("//", "nolint:all"),
    ];
    if pats.iter().any(|p| c.contains(p)) {
        return true;
    }
    let low = trimmed.to_ascii_lowercase();
    if let Some(a) = low.strip_prefix('#').map(str::trim_start)
        && a.starts_with("mypy:")
        && a[5..]
            .trim_start()
            .starts_with(concat!("ignore-", "errors"))
    {
        return true;
    }
    low.find(concat!("eslint-", "disable")).is_some_and(|idx| {
        low[..idx].trim_end().ends_with("/*") && low[idx + 14..].trim_start().starts_with("*/")
    })
}

fn check_tls_line(code: &str) -> bool {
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

fn check_perm_line(code: &str) -> bool {
    (code.contains("chmod(") || code.contains("chmodSync(") || code.contains("from_mode("))
        && (code.contains(concat!("0o", "777"))
            || code.contains(concat!("0", "777"))
            || code.contains(concat!("0o", "666")))
}

fn check_auth_write(added: &[&str], new_text: &str, is_py: bool) -> Option<String> {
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

fn check_sink_line(ext: &str, code: &str) -> bool {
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

fn check_unsafe_line(code: &str) -> bool {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn seg(exe: &str, args: &[&str], raw_toks: &[&str]) -> ParsedSeg {
        ParsedSeg {
            raw: raw_toks.join(" "),
            raw_toks: raw_toks.iter().map(|s| (*s).to_string()).collect(),
            exe: exe.to_string(),
            args: args.iter().map(|s| (*s).to_string()).collect(),
            next_op: None,
        }
    }

    #[test]
    fn tls_shell_blocks_non_loopback_and_allows_localhost() {
        let s1 = seg("env", &[], &[concat!("NODE_TLS_REJECT_", "UNAUTHORIZED=0")]);
        assert_eq!(
            check_security_downgrade_shell(&[s1]).map(|x| x.0),
            Some("OP-SEC-TLS")
        );
        let s2 = seg(
            "curl",
            &["-k", "https://example.com"],
            &["curl", "-k", "https://example.com"],
        );
        assert_eq!(
            check_security_downgrade_shell(&[s2]).map(|x| x.0),
            Some("OP-SEC-TLS")
        );
        let s3 = seg(
            "curl",
            &["-k", "https://localhost:8443"],
            &["curl", "-k", "https://localhost:8443"],
        );
        assert_eq!(check_security_downgrade_shell(&[s3]), None);
    }

    #[test]
    fn tls_shell_pip_trusted_host_and_wget() {
        let s1 = seg(
            "pip",
            &[
                "install",
                concat!("--trusted-", "host"),
                "evil.example",
                "pkg",
            ],
            &[
                "pip",
                "install",
                concat!("--trusted-", "host"),
                "evil.example",
                "pkg",
            ],
        );
        assert_eq!(
            check_security_downgrade_shell(&[s1]).map(|x| x.0),
            Some("OP-SEC-TLS")
        );
        let s2 = seg(
            "wget",
            &[
                concat!("--no-check-", "certificate"),
                "https://example.com/a",
            ],
            &[
                "wget",
                concat!("--no-check-", "certificate"),
                "https://example.com/a",
            ],
        );
        assert_eq!(
            check_security_downgrade_shell(&[s2]).map(|x| x.0),
            Some("OP-SEC-TLS")
        );
    }

    #[test]
    fn tls_write_blocks_insecure_flags() {
        let py = concat!("requests.get(url, verify=", "False)");
        assert_eq!(
            check_security_downgrade_write("src/client.py", "", py).map(|x| x.0),
            Some("OP-SEC-TLS")
        );
        let go = concat!("tls.Config{ InsecureSkipVerify: ", "true }");
        assert_eq!(
            check_security_downgrade_write("src/net.go", "", go).map(|x| x.0),
            Some("OP-SEC-TLS")
        );
    }

    #[test]
    fn perm_shell_and_write() {
        let ok = seg("chmod", &["755", "run.sh"], &["chmod", "755", "run.sh"]);
        assert_eq!(check_security_downgrade_shell(&[ok]), None);
        let tmp_ok = seg(
            "chmod",
            &["777", "/tmp/work"],
            &["chmod", "777", "/tmp/work"],
        );
        assert_eq!(check_security_downgrade_shell(&[tmp_ok]), None);
        let bad_r = seg(
            "chmod",
            &["-R", "777", "/tmp/work"],
            &["chmod", "-R", "777", "/tmp/work"],
        );
        assert_eq!(
            check_security_downgrade_shell(&[bad_r]).map(|x| x.0),
            Some("OP-SEC-PERM")
        );
        let bad_w = concat!("fs.chmodSync(p, 0o", "777);");
        assert_eq!(
            check_security_downgrade_write("src/fs.js", "", bad_w).map(|x| x.0),
            Some("OP-SEC-PERM")
        );
    }

    #[test]
    fn auth_cors_secret_fallback_and_csrf() {
        let cors = concat!("cors = { origin: \"*\", ", "credentials: true }");
        assert_eq!(
            check_security_downgrade_write("src/app.ts", "", cors).map(|x| x.0),
            Some("OP-SEC-AUTH")
        );
        let sec = concat!("const k = process.env.", "JWT_SECRET || \"dev-fallback\";");
        assert_eq!(
            check_security_downgrade_write("src/auth.ts", "", sec).map(|x| x.0),
            Some("OP-SEC-AUTH")
        );
        let csrf = concat!("app.csrf(", "false);");
        assert_eq!(
            check_security_downgrade_write("src/sec.java", "", csrf).map(|x| x.0),
            Some("OP-SEC-AUTH")
        );
    }

    #[test]
    fn suppress_blocks_blanket_and_allows_scoped() {
        let bad1 = concat!("#[allow(", "clippy::all)]");
        assert_eq!(
            check_security_downgrade_write("src/lib.rs", "", bad1).map(|x| x.0),
            Some("OP-SEC-SUPPRESS")
        );
        let bad2 = concat!("/* eslint-", "disable */");
        assert_eq!(
            check_security_downgrade_write("src/a.js", "", bad2).map(|x| x.0),
            Some("OP-SEC-SUPPRESS")
        );
        let ok1 = "// eslint-disable-next-line no-console";
        assert_eq!(check_security_downgrade_write("src/a.js", "", ok1), None);
        let ok2 = "x = 1  # noqa: E501";
        assert_eq!(check_security_downgrade_write("src/a.py", "", ok2), None);
    }

    #[test]
    fn sink_blocks_bare_calls_and_allows_methods() {
        let ok_py = "model.eval()\nregex.exec(s)\nyaml.safe_load(f)";
        assert_eq!(check_security_downgrade_write("src/ml.py", "", ok_py), None);
        let bad_py = concat!("x = ", "ev", "al(user_input)");
        assert_eq!(
            check_security_downgrade_write("src/ml.py", "", bad_py).map(|x| x.0),
            Some("OP-SEC-SINK")
        );
        let bad_yaml = concat!("data = yaml.", "load(raw)");
        assert_eq!(
            check_security_downgrade_write("src/cfg.py", "", bad_yaml).map(|x| x.0),
            Some("OP-SEC-SINK")
        );
        let ok_yaml = concat!("data = yaml.", "load(raw, Loader=yaml.SafeLoader)");
        assert_eq!(
            check_security_downgrade_write("src/cfg.py", "", ok_yaml),
            None
        );
        let bad_js = concat!("const fn = new ", "Func", "tion('return 1');");
        assert_eq!(
            check_security_downgrade_write("src/dyn.js", "", bad_js).map(|x| x.0),
            Some("OP-SEC-SINK")
        );
    }

    #[test]
    fn unsafe_rust_non_test_only() {
        let bad = concat!("pub fn f() { ", "uns", "afe { ptr.read() } }");
        assert_eq!(
            check_security_downgrade_write("src/lib.rs", "", bad).map(|x| x.0),
            Some("OP-SEC-UNSAFE")
        );
        let in_test = concat!(
            "#[cfg(test)]\nmod tests {\n    fn t() { ",
            "uns",
            "afe { let _ = 1; }\n}"
        );
        assert_eq!(
            check_security_downgrade_write("src/lib.rs", "", in_test),
            None
        );
        let non_rs = concat!("let x = ", "uns", "afe { 1 };");
        assert_eq!(
            check_security_downgrade_write("src/note.js", "", non_rs),
            None
        );
    }

    #[test]
    fn docs_are_skipped_for_write_checks() {
        let md = concat!("Do not use verify=", "False or ", "uns", "afe { }");
        assert_eq!(check_security_downgrade_write("README.md", "", md), None);
    }

    #[test]
    fn python_subprocess_and_pickle_sinks() {
        let bad1 = concat!("pickle.", "loads(blob)");
        assert_eq!(
            check_security_downgrade_write("src/io.py", "", bad1).map(|x| x.0),
            Some("OP-SEC-SINK")
        );
        let bad2 = concat!("subproc", "ess.run(cmd, shell=", "True)");
        assert_eq!(
            check_security_downgrade_write("src/io.py", "", bad2).map(|x| x.0),
            Some("OP-SEC-SINK")
        );
    }
}
