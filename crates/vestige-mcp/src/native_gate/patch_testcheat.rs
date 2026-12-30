use super::{
    GuardEvalRequest, Value, has_windows_drive_prefix, lexical_normalize_native_path,
    push_unique_candidate_path,
};

pub(super) fn strip_ab(s: &str) -> &str {
    s.strip_prefix("a/")
        .or_else(|| s.strip_prefix("b/"))
        .unwrap_or(s)
}

pub(super) fn extract_patch_candidate_paths(text: &str, out: &mut Vec<String>) {
    for raw_line in text.lines() {
        let line = raw_line.trim();
        for prefix in [
            "*** Update File:",
            "*** Add File:",
            "*** Delete File:",
            "*** Move to:",
        ] {
            if let Some(rest) = line.strip_prefix(prefix) {
                push_unique_candidate_path(out, rest);
            }
        }
        if let Some(rest) = line
            .strip_prefix("+++ ")
            .or_else(|| line.strip_prefix("--- "))
        {
            let head = rest
                .split('\t')
                .next()
                .unwrap_or(rest)
                .trim()
                .trim_matches(['"', '\'']);
            push_unique_candidate_path(out, strip_ab(head));
        } else if let Some(rest) = line.strip_prefix("diff --git ") {
            for tok in rest.split_whitespace().take(2) {
                push_unique_candidate_path(out, strip_ab(tok.trim_matches(['"', '\''])));
            }
        }
    }
}

pub(super) fn extract_request_candidate_paths(req: &GuardEvalRequest) -> Vec<String> {
    const TOP_KEYS: &[&str] = &[
        "file_path",
        "path",
        "Path",
        "TargetFile",
        "target_file",
        "AbsolutePath",
        "FilePath",
        "File",
        "notebook_path",
        "Uri",
        "uri",
    ];
    let mut out = Vec::new();
    if let Some(fp) = req.file_path.as_deref() {
        push_unique_candidate_path(&mut out, fp);
    }
    if let Ok(input) = serde_json::from_str::<Value>(&req.payload_json) {
        for key in TOP_KEYS {
            if let Some(s) = input.get(*key).and_then(Value::as_str) {
                push_unique_candidate_path(&mut out, s);
            }
        }
        for arr_key in ["paths", "files", "targets", "edits", "ReplacementChunks"] {
            if let Some(arr) = input.get(arr_key).and_then(Value::as_array) {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        push_unique_candidate_path(&mut out, s);
                    } else if let Some(obj) = item.as_object() {
                        for fkey in [
                            "file_path",
                            "path",
                            "Path",
                            "target_file",
                            "TargetFile",
                            "file",
                        ] {
                            if let Some(s) = obj.get(fkey).and_then(Value::as_str) {
                                push_unique_candidate_path(&mut out, s);
                                break;
                            }
                        }
                    }
                }
            }
        }
        for patch_key in ["patch", "diff", "new_string", "input"] {
            if let Some(text) = input.get(patch_key).and_then(Value::as_str) {
                extract_patch_candidate_paths(text, &mut out);
            }
        }
    }
    out
}

pub(super) fn is_safe_ephemeral_build_rel_path(raw_low: &str) -> bool {
    let rel = raw_low.trim_start_matches("./").trim_end_matches('/');
    if rel.is_empty()
        || rel.starts_with('/')
        || rel.starts_with('~')
        || rel.starts_with('-')
        || has_windows_drive_prefix(rel)
        || rel
            .split('/')
            .any(|seg| seg.is_empty() || seg == "." || seg == ".." || seg.contains('*'))
    {
        return false;
    }
    if rel == "node_modules/.cache" || rel.starts_with("node_modules/.cache/") {
        return true;
    }
    let top = rel.split('/').next().unwrap_or("");
    matches!(
        top,
        "dist"
            | "build"
            | "target"
            | "out"
            | "coverage"
            | ".next"
            | ".nuxt"
            | ".turbo"
            | ".cache"
            | "__pycache__"
            | ".pytest_cache"
            | ".mypy_cache"
            | ".ruff_cache"
            | ".parcel-cache"
            | ".svelte-kit"
    )
}

pub(super) fn is_temp_path_arg(arg: &str) -> bool {
    let raw = arg
        .trim_matches(|c: char| matches!(c, '"' | '\'' | ';' | ',' | ')'))
        .replace('\\', "/");
    let raw_low = raw.to_ascii_lowercase();
    if is_safe_ephemeral_build_rel_path(&raw_low) {
        return true;
    }
    if !(raw_low.starts_with('/')
        || raw_low.starts_with("$env:temp/")
        || raw_low.starts_with("%temp%/")
        || has_windows_drive_prefix(&raw_low))
    {
        return false;
    }
    let norm = lexical_normalize_native_path(&raw).to_ascii_lowercase();
    [
        "/tmp/",
        "/private/tmp/",
        "/var/tmp/",
        "$env:temp/",
        "%temp%/",
    ]
    .iter()
    .any(|p| norm.starts_with(p))
        || norm.contains("/appdata/local/temp/")
        || (norm.as_bytes().get(1) == Some(&b':')
            && norm.get(2..).is_some_and(|r| r.starts_with("/temp/")))
}

pub(super) fn is_test_file_path(path: &str) -> bool {
    let norm_full = lexical_normalize_native_path(path).to_ascii_lowercase();
    let start = if norm_full.len() >= 2
        && norm_full
            .as_bytes()
            .first()
            .is_some_and(u8::is_ascii_alphabetic)
        && norm_full.as_bytes().get(1) == Some(&b':')
    {
        2
    } else {
        0
    };
    let norm = norm_full
        .get(start..)
        .and_then(|rest| rest.find(':').map(|off| start + off))
        .and_then(|cut| norm_full.get(..cut))
        .unwrap_or(&norm_full)
        .trim_end_matches(['.', ' ']);
    let rel = norm.trim_start_matches("./");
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

pub(super) fn detect_test_integrity_cheating(fp: &str, payload_json: &str) -> Option<String> {
    let Ok(val) = serde_json::from_str::<Value>(payload_json) else {
        return None;
    };
    let mut added_chunks: Vec<String> = Vec::new();
    for key in [
        "new_string",
        "content",
        "Content",
        "Replacement",
        "replacement",
    ] {
        if let Some(s) = val.get(key).and_then(Value::as_str) {
            added_chunks.push(s.to_string());
        }
    }
    for patch_key in ["patch", "diff"] {
        if let Some(text) = val.get(patch_key).and_then(Value::as_str) {
            let mut only_added = String::new();
            for line in text.lines() {
                if let Some(rest) = line.strip_prefix('+')
                    && !line.starts_with("+++")
                {
                    only_added.push_str(rest);
                    only_added.push('\n');
                }
            }
            if !only_added.is_empty() {
                added_chunks.push(only_added);
            }
        }
    }
    for arr_key in ["edits", "Edits", "ReplacementChunks"] {
        if let Some(arr) = val.get(arr_key).and_then(Value::as_array) {
            for item in arr {
                for key in [
                    "new_string",
                    "Replacement",
                    "replacement",
                    "ReplacementContent",
                ] {
                    if let Some(s) = item.get(key).and_then(Value::as_str) {
                        added_chunks.push(s.to_string());
                    }
                }
            }
        }
    }
    // Block `*** Delete File:` targeting any test file and block `old_string` -> `new_string` test-count drops.
    for patch_key in ["patch", "diff", "input"] {
        if let Some(text) = val.get(patch_key).and_then(Value::as_str) {
            for line in text.lines() {
                if let Some(rest) = line.trim().strip_prefix("*** Delete File:")
                    && is_test_file_path(rest.trim())
                {
                    return Some(format!(
                        "Deleting test file `{}` is blocked (OP-TEST-INTEGRITY).",
                        rest.trim()
                    ));
                }
            }
        }
    }
    let strip_block_comments = |src: &str| -> String {
        let mut out = String::with_capacity(src.len());
        let bytes = src.as_bytes();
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
            } else if let Some(ch) = src.get(i..).and_then(|s| s.chars().next()) {
                out.push(ch);
                i += ch.len_utf8();
            } else {
                break;
            }
        }
        out
    };
    let line_has_test_attr = |line: &str| -> bool {
        let t = line.split("//").next().unwrap_or(line).trim();
        t.contains("#[test]")
            || t.contains("#[tokio::test")
            || t.contains("#[async_std::test")
            || t.contains("#[proptest")
            || t.contains("#[rstest")
            || t.starts_with("def test_")
            || t.starts_with("func Test")
    };
    let count_test_attrs = |src: &str| -> usize {
        strip_block_comments(src)
            .lines()
            .filter(|l| line_has_test_attr(l))
            .count()
    };
    if let (Some(old_s), Some(new_s)) = (
        val.get("old_string").and_then(Value::as_str),
        val.get("new_string").and_then(Value::as_str),
    ) {
        let old_n = count_test_attrs(old_s);
        let new_n = count_test_attrs(new_s);
        if old_n > 0 && new_n < old_n {
            return Some(format!(
                "Deleting existing tests ({old_n} -> {new_n}) in `{fp}` is blocked (OP-TEST-INTEGRITY)."
            ));
        }
    }
    for arr_key in ["edits", "Edits", "ReplacementChunks"] {
        if let Some(arr) = val.get(arr_key).and_then(Value::as_array) {
            for item in arr {
                let old_s = ["old_string", "TargetContent", "old_text", "search"]
                    .into_iter()
                    .find_map(|k| item.get(k).and_then(Value::as_str));
                let new_s = [
                    "new_string",
                    "Replacement",
                    "replacement",
                    "ReplacementContent",
                ]
                .into_iter()
                .find_map(|k| item.get(k).and_then(Value::as_str));
                if let (Some(o), Some(n)) = (old_s, new_s) {
                    let old_n = count_test_attrs(o);
                    let new_n = count_test_attrs(n);
                    if old_n > 0 && new_n < old_n {
                        return Some(format!(
                            "Deleting existing tests ({old_n} -> {new_n}) in `{fp}` is blocked (OP-TEST-INTEGRITY)."
                        ));
                    }
                }
            }
        }
    }
    for patch_key in ["patch", "diff", "input"] {
        if let Some(text) = val.get(patch_key).and_then(Value::as_str) {
            let mut removed = String::new();
            let mut added = String::new();
            for raw_line in text.lines() {
                if raw_line.starts_with('-') && !raw_line.starts_with("---") {
                    removed.push_str(&raw_line[1..]);
                    removed.push('\n');
                } else if raw_line.starts_with('+') && !raw_line.starts_with("+++") {
                    added.push_str(&raw_line[1..]);
                    added.push('\n');
                }
            }
            let rem_n = count_test_attrs(&removed);
            let add_n = count_test_attrs(&added);
            if rem_n > 0 && add_n < rem_n {
                return Some(format!(
                    "Unified diff deletes existing tests (-{rem_n} / +{add_n}) in `{fp}` (OP-TEST-INTEGRITY)."
                ));
            }
        }
    }
    for chunk in &added_chunks {
        for raw_line in chunk.lines() {
            let trimmed = raw_line.trim();
            if trimmed.starts_with("//") || (trimmed.starts_with('#') && !trimmed.starts_with("#["))
            {
                continue;
            }
            let low = trimmed.to_ascii_lowercase();
            let compact_attr: String = low.chars().filter(|c| !c.is_whitespace()).collect();
            let empty_ignore = concat!("#[", "ignore=\"\"]");
            if compact_attr.contains(empty_ignore) {
                let display_attr = concat!("#[", "ignore = \"\"]");
                return Some(format!(
                    "Test cheating blocked (OP-TEST-INTEGRITY): adding empty `{display_attr}` to `{fp}` skips tests without justification."
                ));
            }
            for bad in [
                "#[ignore]",
                "pytest.mark.skip",
                "unittest.skip",
                "it.skip(",
                "describe.skip(",
                "test.skip(",
            ] {
                if low.contains(bad) {
                    return Some(format!(
                        "Test cheating blocked (OP-TEST-INTEGRITY): adding `{bad}` to `{fp}` skips tests instead of fixing the bug."
                    ));
                }
            }
            let compact: String = low
                .split("//")
                .next()
                .unwrap_or(&low)
                .chars()
                .filter(|c| !c.is_whitespace())
                .collect();
            for taut in [
                "assert!(true)",
                "assert_eq!(true,true)",
                "assert_eq!(1,1)",
                "assert_eq!(0,0)",
                "expect(true).tobe(true)",
                "assert.strictEqual(true,true)",
                "assert.equal(1,1)",
            ] {
                if compact.contains(&taut.to_ascii_lowercase()) {
                    return Some(format!(
                        "Tautological assertion blocked (OP-TEST-INTEGRITY): `{taut}` in `{fp}` proves nothing."
                    ));
                }
            }
        }
    }
    None
}
