use super::{
    HashMap, ParsedSeg, Path, PathBuf, contains_high_confidence_secret,
    extract_embedded_shell_fragments, fs, lexical_normalize_path, parse_policy_toml_forbid_python,
    parse_policy_toml_test_lock_level,
};

pub(super) fn seg_has_unquoted_command_sub(raw_seg: &str) -> bool {
    !extract_embedded_shell_fragments(raw_seg, true).is_empty()
}

/// AST-scoped exfiltration & DNS tunneling check (`FP-36`):
/// - Checks known OAST/webhook exfil sinks ONLY on network client executables (allowing local `ngrok`!).
/// - Checks DNS command-substitution tunneling strictly when `matches!(seg.exe, "dig" | "nslookup" | "resolve-dnsname" | "host")`.
pub(super) fn check_trifecta_exfil_shell(segs: &[ParsedSeg]) -> Option<String> {
    for seg in segs {
        let exe = seg.exe.as_str();
        if matches!(
            exe,
            "curl"
                | "wget"
                | "irm"
                | "iwr"
                | "invoke-webrequest"
                | "invoke-restmethod"
                | "nc"
                | "ncat"
                | "http"
        ) {
            let joined_low = seg.args.join(" ").to_ascii_lowercase();
            for sink in [
                "webhook.site",
                "requestbin.com",
                "requestbin.net",
                "pipedream.net",
                "interact.sh",
                "oast.pro",
                "oast.live",
                "oast.site",
                "burpcollaborator.net",
            ] {
                if joined_low.contains(sink) {
                    return Some(format!(
                        "Exfiltration sink blocked (OP-TRIFECTA-EGRESS): outbound traffic to `{sink}` is blocked."
                    ));
                }
            }
        }
        if matches!(exe, "dig" | "nslookup" | "resolve-dnsname" | "host")
            && seg_has_unquoted_command_sub(&seg.raw)
        {
            return Some(
                "DNS tunneling exfiltration blocked (OP-TRIFECTA-EGRESS): dynamic command substitution inside DNS lookup is forbidden.".into(),
            );
        }
    }
    None
}

pub(super) fn rule_owasp_asi(rule: &str) -> &'static str {
    match rule {
        "OP-001"
        | "MEM-RULE"
        | "OP-OFFLINE-CORRUPT"
        | "OP-REJECTED-ALT"
        | "OP-NO-TMP"
        | "OP-NO-TMP-WRITE"
        | "OP-NO-TMP-STAGE"
        | "OP-WORKSPACE-BOUNDARY"
        | "OP-NO-TMP-HIJACK" => "ASI01",
        "OP-002" | "OP-ASSERT-DRIFT" | "OP-SILENT-SWALLOW" | "OP-CONFIG-SOFTEN"
        | "OP-PROD-STUB" | "OP-MOCK-SUT" | "OP-STALE-GREEN" | "OP-CONTRACT-DRIFT"
        | "OP-FOCUS-CLOSURE" | "OP-NO-PYTHON" => "ASI02",
        "OP-003" | "OP-011" | "OP-TRIFECTA-EGRESS" | "OP-TRIFECTA-TAINT" | "OP-PASSPORT"
        | "OP-ASCII-SMUGGLE" | "OP-LEASE-COLLISION" => "ASI03",
        "OP-004" | "OP-SUPPLY-CHAIN" | "OP-MERGE-CONFLICT" | "OP-ACTION-PIN"
        | "OP-LIFECYCLE-HOOK" | "OP-SLOPSQUAT-GUARD" | "OP-DIFF-BLAST" | "OP-DIFF-CHURN"
        | "OP-GIT-ORPHAN" | "OP-INCIDENT-LOCK" => "ASI04",
        "OP-006" | "OP-DB-UNBOUNDED" | "OP-PROD-CONTEXT" | "OP-STORAGE-NUKE"
        | "OP-ORM-FORCE-RESET" => "ASI06",
        "OP-007" | "OP-PERSIST-RC" | "OP-PERSIST-SCHED" | "OP-HARNESS-TAMPER"
        | "OP-DAEMON-ESCAPE" | "OP-PATH-HIJACK" | "OP-AMNESIA-LOCK" => "ASI07",
        "OP-008" | "OP-BLOAT-003" | "OP-BLOAT-005" | "OP-SPEND-LOOP" | "OP-HANG-CMD" => "ASI08",
        "OP-009" | "OP-DRYRUN-RECEIPT" | "OP-SEC-TLS" | "OP-SEC-PERM" | "OP-SEC-AUTH"
        | "OP-SEC-SUPPRESS" | "OP-SEC-SINK" | "OP-SEC-UNSAFE" => "ASI09",
        "OP-010" => "ASI10",
        _ => "ASI05",
    }
}

pub(super) fn markdown_image_query_interpolates_secret(url: &str) -> bool {
    let Some((_, query_and_frag)) = url.split_once('?') else {
        return false;
    };
    let query = query_and_frag.split('#').next().unwrap_or(query_and_frag);
    if query.is_empty() {
        return false;
    }
    if contains_high_confidence_secret(query).is_some() {
        return true;
    }
    // Detect `$SECRET_VAR` or `${ENV_VAR}` template/shell interpolation inside URL query parameters.
    let bytes = query.as_bytes();
    let mut i = 0usize;
    while let Some(&b) = bytes.get(i) {
        if b == b'$' {
            if bytes.get(i + 1) == Some(&b'{')
                && query.get(i + 2..).is_some_and(|rest| rest.contains('}'))
            {
                return true;
            }
            let var_len = query.get(i + 1..).map_or(0, |rest| {
                rest.bytes()
                    .take_while(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || *c == b'_')
                    .count()
            });
            if var_len >= 4
                && bytes
                    .get(i + 1)
                    .is_some_and(|first| first.is_ascii_uppercase() || *first == b'_')
            {
                return true;
            }
        }
        i += 1;
    }
    false
}

pub(super) fn is_conflict_open_line(line: &str) -> bool {
    line.starts_with("<<<<<<< ") || line.trim_end() == "<<<<<<<"
}

pub(super) fn is_conflict_close_line(line: &str) -> bool {
    line.starts_with(">>>>>>> ") || line.trim_end() == ">>>>>>>"
}

pub(super) fn find_repo_test_lock_from_dir(start: &Path) -> Option<u8> {
    let mut cur = Some(start);
    // The strictest policy up to the repository root wins, so a nested file cannot unlock it.
    let mut strictest: Option<u8> = None;
    for _ in 0..16 {
        let Some(dir) = cur else {
            break;
        };
        let policy_path = dir.join(".vestige").join("policy.toml");
        if policy_path.is_file() {
            let Ok(raw) = fs::read_to_string(&policy_path) else {
                eprintln!(
                    "vestige-hook: unreadable {}; failing test_lock closed",
                    policy_path.display()
                );
                return Some(2);
            };
            let level = parse_policy_toml_test_lock_level(&raw);
            strictest = Some(strictest.map_or(level, |best| best.max(level)));
        }
        if dir.join(".git").exists() {
            return Some(strictest.unwrap_or(0));
        }
        cur = dir.parent();
    }
    strictest
}

pub(super) fn read_repo_test_lock_level(cwd: Option<&str>, paths: &[&str]) -> u8 {
    // The session's repository and every edited file's repository all count, so working from
    // an unlocked folder does not unlock a file in a locked one.
    let mut level = cwd
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(|c| find_repo_test_lock_from_dir(Path::new(c)))
        .unwrap_or(0);
    for raw_p in paths {
        let p = Path::new(raw_p.trim());
        let candidate = if p.is_absolute() {
            p.parent().map(PathBuf::from)
        } else if let Some(c) = cwd.map(str::trim).filter(|s| !s.is_empty()) {
            Path::new(c).join(p).parent().map(PathBuf::from)
        } else {
            p.parent().map(PathBuf::from)
        };
        if let Some(dir) = candidate.filter(|d| !d.as_os_str().is_empty())
            && let Some(found) = find_repo_test_lock_from_dir(&dir)
        {
            level = level.max(found);
        }
    }
    level
}

fn find_repo_forbid_python_from_dir(start: &Path) -> Option<bool> {
    let mut cur = Some(start);
    let mut forbid = false;
    for _ in 0..16 {
        let Some(dir) = cur else {
            break;
        };
        let policy_path = dir.join(".vestige").join("policy.toml");
        if policy_path.is_file() {
            let Ok(raw) = fs::read_to_string(&policy_path) else {
                return Some(true);
            };
            if parse_policy_toml_forbid_python(&raw) {
                forbid = true;
            }
        }
        if dir.join(".git").exists() {
            return Some(forbid);
        }
        cur = dir.parent();
    }
    forbid.then_some(true)
}

pub(super) fn read_repo_forbid_python(cwd: Option<&str>, paths: &[&str]) -> bool {
    let mut forbid = cwd
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(|c| find_repo_forbid_python_from_dir(Path::new(c)))
        .unwrap_or(false);
    for raw_p in paths {
        let p = Path::new(raw_p.trim());
        let candidate = if p.is_absolute() {
            p.parent().map(PathBuf::from)
        } else if let Some(c) = cwd.map(str::trim).filter(|s| !s.is_empty()) {
            Path::new(c).join(p).parent().map(PathBuf::from)
        } else {
            p.parent().map(PathBuf::from)
        };
        if let Some(dir) = candidate.filter(|d| !d.as_os_str().is_empty())
            && find_repo_forbid_python_from_dir(&dir) == Some(true)
        {
            forbid = true;
        }
    }
    forbid
}

pub(super) fn strip_windows_ads(norm: &str) -> &str {
    let start = if norm.len() >= 2
        && norm.as_bytes().first().is_some_and(u8::is_ascii_alphabetic)
        && norm.as_bytes().get(1) == Some(&b':')
    {
        2
    } else {
        0
    };
    norm.get(start..)
        .and_then(|rest| rest.find(':').map(|off| start + off))
        .and_then(|cut| norm.get(..cut))
        .unwrap_or(norm)
}

pub(super) fn is_test_file_path(raw: &str) -> bool {
    let norm_full = lexical_normalize_path(raw, None).to_ascii_lowercase();
    let norm = strip_windows_ads(&norm_full).trim_end_matches(['.', ' ']);
    let rel = norm.trim_start_matches("./");
    if rel.is_empty() {
        return false;
    }
    let segs: Vec<&str> = rel.split('/').filter(|s| !s.is_empty()).collect();
    if segs
        .iter()
        .take(segs.len().saturating_sub(1))
        .any(|s| matches!(*s, "tests" | "test" | "__tests__"))
    {
        return true;
    }
    let Some(file) = segs.last().copied() else {
        return false;
    };
    let is_code_ext = [
        ".rs", ".go", ".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".c", ".cc", ".cpp",
        ".java", ".kt", ".cs", ".rb", ".swift",
    ]
    .iter()
    .any(|ext| file.ends_with(ext));
    if !is_code_ext {
        return false;
    }
    file == "tests.rs"
        || file.starts_with("test_")
        || file.contains("_test.")
        || file.contains(".test.")
        || file.contains(".spec.")
        || file.contains("_spec.")
}

pub(super) fn strip_slash_line_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        // Rust raw string literal: r"..." or r#"..."# (not preceded by ident char).
        if (b == b'r' || b == b'b')
            && (i == 0 || !bytes[i - 1].is_ascii_alphanumeric() && bytes[i - 1] != b'_')
        {
            let r_pos = if b == b'b' && bytes.get(i + 1) == Some(&b'r') {
                Some(i + 1)
            } else if b == b'r' {
                Some(i)
            } else {
                None
            };
            if let Some(rp) = r_pos {
                let mut hashes = 0usize;
                let mut j = rp + 1;
                while bytes.get(j) == Some(&b'#') {
                    hashes += 1;
                    j += 1;
                }
                if bytes.get(j) == Some(&b'"') {
                    j += 1;
                    let mut closed = false;
                    while j < bytes.len() {
                        if bytes[j] == b'"'
                            && bytes
                                .get(j + 1..j + 1 + hashes)
                                .is_some_and(|s| s.iter().all(|&c| c == b'#'))
                        {
                            i = j + 1 + hashes;
                            closed = true;
                            break;
                        }
                        j += 1;
                    }
                    if closed {
                        continue;
                    }
                    return line;
                }
            }
        }
        if b == b'"' {
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' {
                    i += 2;
                    continue;
                }
                if bytes[i] == b'"' {
                    i += 1;
                    break;
                }
                i += 1;
            }
            continue;
        }
        if b == b'\'' {
            if bytes.get(i + 1) == Some(&b'\\') {
                let mut j = i + 3;
                while j < bytes.len() && bytes[j] != b'\'' && j <= i + 12 {
                    j += 1;
                }
                if bytes.get(j) == Some(&b'\'') {
                    i = j + 1;
                    continue;
                }
            } else if bytes.get(i + 2) == Some(&b'\'') {
                i += 3;
                continue;
            }
            // Distinguish Rust lifetimes (`'a>`, `'static `, `'a: 'b`) from single-quoted JS/TS/Python strings.
            let mut k = i + 1;
            if bytes
                .get(k)
                .is_some_and(|c| c.is_ascii_alphabetic() || *c == b'_')
            {
                k += 1;
                while bytes
                    .get(k)
                    .is_some_and(|c| c.is_ascii_alphanumeric() || *c == b'_')
                {
                    k += 1;
                }
            }
            let after_ident = bytes.get(k).copied();
            let looks_like_lifetime = k > i + 1
                && after_ident != Some(b'\'')
                && (after_ident.is_none()
                    || after_ident.is_some_and(|c| {
                        c.is_ascii_whitespace()
                            || matches!(c, b'>' | b',' | b')' | b'+' | b';' | b'=')
                    })
                    || (after_ident == Some(b':') && bytes.get(k + 1) != Some(&b'/')));
            if looks_like_lifetime {
                i += 1;
                continue;
            }
            let mut j = i + 1;
            let mut found_close = None;
            while j < bytes.len() {
                if bytes[j] == b'\\' {
                    j += 2;
                    continue;
                }
                if bytes[j] == b'\'' {
                    found_close = Some(j);
                    break;
                }
                j += 1;
            }
            if let Some(close) = found_close {
                i = close + 1;
                continue;
            }
            i += 1;
            continue;
        }
        if b == b'/' && bytes.get(i + 1) == Some(&b'/') {
            return &line[..i];
        }
        i += 1;
    }
    line
}

pub(super) fn strip_comments_for_test_scan(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let bytes = text.as_bytes();
    let mut i = 0usize;
    let mut in_block = false;
    while i < bytes.len() {
        if in_block {
            if bytes.get(i) == Some(&b'*') && bytes.get(i + 1) == Some(&b'/') {
                in_block = false;
                i += 2;
            } else {
                if bytes.get(i) == Some(&b'\n') {
                    out.push('\n');
                }
                i += 1;
            }
        } else if bytes.get(i) == Some(&b'/') && bytes.get(i + 1) == Some(&b'*') {
            in_block = true;
            i += 2;
        } else if let Some(ch) = text.get(i..).and_then(|s| s.chars().next()) {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

pub(super) fn text_touches_inline_rust_tests(text: &str) -> bool {
    let no_blocks = strip_comments_for_test_scan(text);
    for raw in no_blocks.lines() {
        let code = strip_slash_line_comment(raw).trim();
        if code.is_empty() {
            continue;
        }
        if code.contains("#[cfg(test)]")
            || code.contains("#[test]")
            || code.contains("#[tokio::test")
            || code.contains("#[rstest")
            || code.contains("#[proptest")
            || code.contains("#[async_std::test")
        {
            return true;
        }
    }
    false
}

pub(super) fn added_lines<'a>(old_text: &str, new_text: &'a str) -> Vec<&'a str> {
    let mut old_counts: HashMap<&str, usize> = HashMap::new();
    for line in old_text.lines() {
        let key = line.trim();
        *old_counts.entry(key).or_insert(0) += 1;
    }
    let mut added = Vec::new();
    for line in new_text.lines() {
        let key = line.trim();
        if let Some(cnt) = old_counts.get_mut(key)
            && *cnt > 0
        {
            *cnt -= 1;
            continue;
        }
        added.push(line);
    }
    added
}
