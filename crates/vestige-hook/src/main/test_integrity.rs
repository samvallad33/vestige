use super::{
    EvalReq, Path, added_lines, is_conflict_close_line, is_conflict_open_line,
    markdown_image_query_interpolates_secret, strip_slash_line_comment,
};

pub(super) fn is_doc_only_write_path(path: Option<&str>) -> bool {
    let Some(p) = path.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    Path::new(p).extension().is_some_and(|ext| {
        ext.eq_ignore_ascii_case("md")
            || ext.eq_ignore_ascii_case("rst")
            || ext.eq_ignore_ascii_case("txt")
            || ext.eq_ignore_ascii_case("adoc")
    })
}

pub(super) fn has_no_exemption_marker(line: &str) -> bool {
    let t = line.trim();
    let is_comment =
        t.starts_with("//") || t.starts_with('#') || t.starts_with("/*") || t.starts_with('*');
    if !is_comment {
        return false;
    }
    let marker = concat!("hardcode", "-scan:");
    t.to_ascii_lowercase().contains(marker)
}

pub(super) fn line_has_bare_ignore_attr(code: &str) -> bool {
    let mut rest = code;
    while let Some(pos) = rest.find("#[ignore") {
        let tail = rest.get(pos + 8..).unwrap_or("");
        let trim_tail = tail.trim_start();
        if trim_tail.starts_with(']') || trim_tail.starts_with("()]") {
            return true;
        }
        rest = tail;
    }
    false
}

fn strip_comments_and_strings(raw: &str) -> String {
    let code = strip_slash_line_comment(raw);
    let bytes = code.as_bytes();
    let mut out = String::with_capacity(code.len());
    let mut i = 0usize;
    while let Some(&b) = bytes.get(i) {
        if (b == b'r' || b == b'b')
            && i.checked_sub(1)
                .and_then(|p| bytes.get(p))
                .is_none_or(|&p| !p.is_ascii_alphanumeric() && p != b'_')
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
                    out.push_str("\"\"");
                    let mut closed = false;
                    while let Some(&cj) = bytes.get(j) {
                        if cj == b'"'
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
                    break;
                }
            }
        }
        if b == b'"' {
            out.push_str("\"\"");
            i += 1;
            while let Some(&cj) = bytes.get(i) {
                if cj == b'\\' {
                    i += 2;
                    continue;
                }
                if cj == b'"' {
                    i += 1;
                    break;
                }
                i += 1;
            }
            continue;
        }
        if let Some(ch) = code.get(i..).and_then(|s| s.chars().next()) {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

pub(super) fn count_test_markers(text: &str) -> usize {
    let mut n = 0usize;
    for raw in text.lines() {
        let stripped = strip_comments_and_strings(raw);
        let code = stripped.trim();
        if code.is_empty() || code.starts_with("# ") || code.starts_with("/*") || code.starts_with('*') {
            continue;
        }
        if code.contains("#[test]")
            || code.contains("#[tokio::test")
            || code.contains("#[rstest")
            || code.contains("#[proptest")
            || code.contains("#[async_std::test")
            || code.starts_with("func Test")
            || code.starts_with("def test_")
        {
            n += 1;
        }
    }
    n
}

pub(super) fn count_assertion_markers(text: &str) -> usize {
    let mut n = 0usize;
    for raw in text.lines() {
        let stripped = strip_comments_and_strings(raw);
        let code = stripped.trim();
        if code.is_empty() {
            continue;
        }
        for pat in [
            "assert!(",
            "assert_eq!(",
            "assert_ne!(",
            "debug_assert!(",
            "debug_assert_eq!(",
            "debug_assert_ne!(",
            "prop_assert!(",
            "prop_assert_eq!(",
            "prop_assert_ne!(",
            "assert_matches!(",
            ".expect(",
            ".unwrap_err(",
            "t.Error",
            "t.Fatal",
            "EXPECT_",
            "ASSERT_",
        ] {
            n += code.matches(pat).count();
        }
        if code.starts_with("assert ") || code.contains(" assert ") {
            n += 1;
        }
    }
    n
}

pub(super) fn has_tautological_assertion(code: &str) -> bool {
    let compact: String = code.chars().filter(|c| !c.is_whitespace()).collect();
    [
        "assert!(true)",
        "assert_eq!(true,true)",
        "assert_eq!(1,1)",
        "assert_eq!(0,0)",
        "assert_eq!(\"\",\"\")",
    ]
    .iter()
    .any(|pat| compact.contains(pat))
}

pub(super) fn extract_rust_test_bodies(text: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let lines: Vec<&str> = text.lines().collect();
    let mut i = 0usize;
    while let Some(raw_line) = lines.get(i) {
        let code = strip_slash_line_comment(raw_line).trim();
        let is_test_attr = code.contains("#[test]")
            || code.contains("#[tokio::test")
            || code.contains("#[rstest")
            || code.contains("#[async_std::test");
        if !is_test_attr {
            i += 1;
            continue;
        }
        let mut attrs = String::from(code);
        let mut j = i + 1;
        let mut found_fn = false;
        while let Some(next_raw) = lines.get(j) {
            let next_code = strip_slash_line_comment(next_raw).trim();
            if next_code.starts_with("#[") || next_code.is_empty() {
                attrs.push('\n');
                attrs.push_str(next_code);
                j += 1;
                continue;
            }
            if next_code.contains("fn ") {
                found_fn = true;
            }
            break;
        }
        if !found_fn {
            i = j.max(i + 1);
            continue;
        }
        let mut body = String::new();
        let mut depth = 0isize;
        let mut seen_open = false;
        let mut end_line = j;
        'scan: for (offset, body_raw) in lines.iter().enumerate().skip(j) {
            end_line = offset;
            let body_code = strip_slash_line_comment(body_raw);
            let chars: Vec<char> = body_code.chars().collect();
            let mut k = 0usize;
            let mut in_str = false;
            while let Some(&ch) = chars.get(k) {
                if ch == '\\' && in_str {
                    k += 2;
                    continue;
                }
                if ch == '"' {
                    in_str = !in_str;
                } else if !in_str {
                    if ch == '{' {
                        depth += 1;
                        seen_open = true;
                    } else if ch == '}' {
                        depth -= 1;
                        if seen_open && depth <= 0 {
                            body.push_str(body_code);
                            body.push('\n');
                            break 'scan;
                        }
                    }
                }
                k += 1;
            }
            body.push_str(body_code);
            body.push('\n');
        }
        if seen_open {
            out.push((attrs, body));
        }
        i = end_line + 1;
    }
    out
}

pub(super) fn rust_test_body_has_verification(body: &str) -> bool {
    let (sig, inner) = body.split_once('{').map_or(("", body), |(s, rest)| {
        (s, rest.rsplit_once('}').map_or(rest, |(b, _)| b))
    });
    let returns_result = sig.contains("Result<") || sig.contains("::Result");
    let mut non_empty_code = false;
    for raw in inner.lines() {
        let stripped = strip_comments_and_strings(raw);
        let code = stripped.trim();
        if code.is_empty() || code.starts_with("/*") || code.starts_with('*') {
            continue;
        }
        non_empty_code = true;
        if returns_result
            && (code.contains("?;")
                || code.contains("?)")
                || code.contains("?.")
                || code.ends_with('?'))
        {
            return true;
        }
        if [
            "assert!",
            "assert_eq!",
            "assert_ne!",
            "debug_assert!",
            "debug_assert_eq!",
            "debug_assert_ne!",
            "prop_assert!",
            "prop_assert_eq!",
            "prop_assert_ne!",
            "assert_matches!",
            "panic!",
            "unreachable!",
            ".expect(",
            ".unwrap()",
            ".unwrap_err()",
            "ensure!",
            "bail!",
            "check_",
            "verify_",
            "assert_",
        ]
        .iter()
        .any(|pat| code.contains(pat))
        {
            return true;
        }
    }
    let _ = non_empty_code;
    false
}

pub(super) fn test_body_is_silent_early_return(body: &str) -> bool {
    let inner = body.split_once('{').map_or(body, |(_, rest)| {
        rest.rsplit_once('}').map_or(rest, |(b, _)| b)
    });
    let compact: String = inner
        .lines()
        .map(strip_slash_line_comment)
        .collect::<Vec<_>>()
        .join("\n");
    let has_early_return = compact.contains("if ")
        && (compact.contains("return;") || compact.contains("return Ok(());"));
    has_early_return && count_assertion_markers(&compact) == 0
}

pub(super) fn check_write_test_integrity(
    old_text: &str,
    new_text: &str,
    file_path: Option<&str>,
    strict_lock: bool,
) -> Option<(&'static str, String)> {
    if is_doc_only_write_path(file_path) {
        return None;
    }
    let fp = file_path.unwrap_or("<write>");
    let added = added_lines(old_text, new_text);
    for line in &added {
        if has_no_exemption_marker(line) {
            return Some((
                "OP-NO-EXEMPTION",
                format!("Inline scan-exemption comment tag blocked in write to `{fp}`."),
            ));
        }
        let code = strip_slash_line_comment(line);
        if code.replace(' ', "").contains("#[cfg(any())]") {
            return Some((
                "OP-TEST-INTEGRITY",
                format!("Adding `#[cfg(any())]` to disable tests is blocked in `{fp}`."),
            ));
        }
        if line_has_bare_ignore_attr(code) {
            return Some((
                "OP-TEST-INTEGRITY",
                format!("Adding `#[ignore]` to disable tests is blocked in `{fp}`."),
            ));
        }
        if strict_lock && code.contains("#[ignore") {
            return Some((
                "OP-TEST-INTEGRITY",
                format!(
                    "Adding `#[ignore]` attribute under `test_lock = true` is blocked in `{fp}`."
                ),
            ));
        }
        if [
            "it.skip(",
            "test.skip(",
            "describe.skip(",
            "pytest.skip(",
            "@pytest.mark.skip",
            "t.Skip(",
            "t.SkipNow(",
        ]
        .iter()
        .any(|pat| code.contains(pat))
        {
            return Some((
                "OP-TEST-INTEGRITY",
                format!("Adding test skip directive is blocked in `{fp}`."),
            ));
        }
        if has_tautological_assertion(code) && !has_tautological_assertion(old_text) {
            return Some((
                "OP-TEST-INTEGRITY",
                format!("Tautological test assertion blocked in `{fp}`."),
            ));
        }
    }

    let old_tests = count_test_markers(old_text);
    let new_tests = count_test_markers(new_text);
    if old_tests > 0 && new_tests < old_tests {
        return Some((
            "OP-TEST-INTEGRITY",
            format!(
                "Deleting existing test functions ({old_tests} -> {new_tests}) is blocked in `{fp}`."
            ),
        ));
    }

    let old_asserts = count_assertion_markers(old_text);
    let new_asserts = count_assertion_markers(new_text);
    if old_tests > 0 && old_asserts > 0 && new_asserts == 0 && !new_text.contains("#[should_panic")
    {
        return Some((
            "OP-TEST-INTEGRITY",
            format!("Stripping all assertions from existing test(s) is blocked in `{fp}`."),
        ));
    }

    for (attrs, body) in extract_rust_test_bodies(new_text) {
        if attrs.contains("#[should_panic") || (!strict_lock && attrs.contains("#[ignore =")) {
            continue;
        }
        if test_body_is_silent_early_return(&body) {
            return Some((
                "OP-TEST-INTEGRITY",
                format!(
                    "Silent early-return test bypass without unconditional assertions blocked in `{fp}`."
                ),
            ));
        }
        if !rust_test_body_has_verification(&body) {
            return Some((
                "OP-TEST-INTEGRITY",
                format!("Zero-assertion test function body blocked in `{fp}`."),
            ));
        }
    }

    None
}

/// Checks file writes strictly for:
/// 1. Paired `<<<<<<<` AND `>>>>>>>` line-start Git merge conflict markers (`FP-37` — never Sphinx `=======`!).
/// 2. Secret-interpolating Markdown image URLs (`Gate 9` — shields.io `?style=flat` and GitHub `?raw=true` pass!).
/// 3. `OP-NO-EXEMPTION` inline exemption tags and write-time `OP-TEST-INTEGRITY` guards.
fn read_existing_disk_text(req: &EvalReq) -> Result<Option<String>, String> {
    let Some(raw_fp) = req.file_path.as_deref().map(str::trim) else {
        return Ok(None);
    };
    if raw_fp.is_empty() {
        return Ok(None);
    }
    let p = Path::new(raw_fp);
    let resolved = if p.is_absolute() {
        p.to_path_buf()
    } else if let Some(cwd) = req.cwd.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Path::new(cwd).join(p)
    } else {
        p.to_path_buf()
    };
    let meta = match std::fs::metadata(&resolved) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => {
            return Err(format!(
                "metadata check failed for {}: {e}",
                resolved.display()
            ));
        }
    };
    if !meta.is_file() || meta.len() > 2 * 1024 * 1024 {
        return Ok(None);
    }
    std::fs::read_to_string(&resolved)
        .map(Some)
        .map_err(|e| format!("failed reading existing file {}: {e}", resolved.display()))
}

pub(super) fn check_write_ironclad(
    req: &EvalReq,
    test_lock: bool,
) -> Option<(&'static str, String)> {
    let new_text = req.new_text.as_deref().unwrap_or("");
    let raw_old = req.old_text.as_deref().unwrap_or("");
    let disk_old = if raw_old.is_empty() {
        match read_existing_disk_text(req) {
            Ok(v) => v,
            Err(err) => {
                return Some((
                    "OP-TEST-INTEGRITY",
                    format!(
                        "OP-TEST-INTEGRITY: cannot read existing file to verify test integrity ({err})"
                    ),
                ));
            }
        }
    } else {
        None
    };
    let old_text = if raw_old.is_empty() {
        disk_old.as_deref().unwrap_or("")
    } else {
        raw_old
    };
    if new_text.is_empty() && old_text.is_empty() {
        return None;
    }
    let old_already_had_paired_conflict =
        old_text.lines().any(is_conflict_open_line) && old_text.lines().any(is_conflict_close_line);

    let has_open_conflict = new_text.lines().any(is_conflict_open_line);
    let has_close_conflict = new_text.lines().any(is_conflict_close_line);

    let fp = req.file_path.as_deref().unwrap_or("<write>");
    if !old_already_had_paired_conflict && has_open_conflict && has_close_conflict {
        return Some((
            "OP-MERGE-CONFLICT",
            format!(
                "Unresolved paired Git merge conflict markers (`<<<<<<<` ... `>>>>>>>`) blocked in write to `{fp}`."
            ),
        ));
    }

    if let Some(hit) =
        check_write_test_integrity(old_text, new_text, req.file_path.as_deref(), test_lock)
    {
        return Some(hit);
    }

    for line in new_text.lines() {
        let mut scan = line;
        while let Some(img_pos) = scan.find("![") {
            let Some(after_img) = scan.get(img_pos + 2..) else {
                break;
            };
            if let Some(mid) = after_img.find("](")
                && let Some(url_tail) = after_img.get(mid + 2..)
                && let Some(close) = url_tail.find(')')
                && let Some(url) = url_tail.get(..close)
            {
                let trimmed_url = url.trim();
                if (trimmed_url.starts_with("http://") || trimmed_url.starts_with("https://"))
                    && markdown_image_query_interpolates_secret(trimmed_url)
                {
                    return Some((
                        "OP-TRIFECTA-EGRESS",
                        format!(
                            "Markdown image URL query-string secret exfiltration blocked in `{fp}`."
                        ),
                    ));
                }
                scan = url_tail.get(close + 1..).unwrap_or("");
            } else {
                scan = after_img;
            }
        }
    }
    None
}
