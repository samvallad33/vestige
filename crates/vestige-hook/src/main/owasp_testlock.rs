use super::{
    HashMap, ParsedSeg, Path, PathBuf, contains_high_confidence_secret,
    extract_embedded_shell_fragments, fs, lexical_normalize_path,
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
        "OP-001" | "MEM-RULE" | "OP-OFFLINE-CORRUPT" | "OP-REJECTED-ALT" => "ASI01",
        "OP-002" => "ASI02",
        "OP-003" | "OP-011" | "OP-TRIFECTA-EGRESS" | "OP-PASSPORT" => "ASI03",
        "OP-004" | "OP-SUPPLY-CHAIN" | "OP-MERGE-CONFLICT" => "ASI04",
        "OP-006" => "ASI06",
        "OP-007" => "ASI07",
        "OP-008" => "ASI08",
        "OP-009" => "ASI09",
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

pub(super) fn parse_policy_toml_test_lock(raw: &str) -> bool {
    for line in raw.lines() {
        let no_comment = line.split('#').next().unwrap_or(line).trim();
        if no_comment.is_empty() || no_comment.starts_with('[') {
            continue;
        }
        if let Some((k, v)) = no_comment.split_once('=')
            && k.trim() == "test_lock"
        {
            return v.trim() == "true";
        }
    }
    false
}

pub(super) fn find_repo_test_lock_from_dir(start: &Path) -> Option<bool> {
    let mut cur = Some(start);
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
                return Some(true);
            };
            return Some(parse_policy_toml_test_lock(&raw));
        }
        if dir.join(".git").exists() {
            return Some(false);
        }
        cur = dir.parent();
    }
    None
}

pub(super) fn read_repo_test_lock_enabled(cwd: Option<&str>, paths: &[&str]) -> bool {
    if let Some(c) = cwd.map(str::trim).filter(|s| !s.is_empty())
        && let Some(found) = find_repo_test_lock_from_dir(Path::new(c))
    {
        return found;
    }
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
            return found;
        }
    }
    false
}

pub(super) fn is_test_file_path(raw: &str) -> bool {
    let norm = lexical_normalize_path(raw, None).to_ascii_lowercase();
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
    let trimmed = line.trim_start();
    if trimmed.starts_with("//") {
        ""
    } else if let Some((code, _)) = line.split_once("//") {
        if !line.contains("\"//") && (line.trim_start().starts_with('#') || !line.contains("://")) {
            code
        } else {
            line
        }
    } else {
        line
    }
}

pub(super) fn text_touches_inline_rust_tests(text: &str) -> bool {
    for raw in text.lines() {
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
