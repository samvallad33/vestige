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
    let norm = lexical_normalize_native_path(path).to_ascii_lowercase();
    let leaf = norm.rsplit('/').next().unwrap_or(norm.as_str());
    norm.starts_with("tests/")
        || norm.contains("/tests/")
        || norm.starts_with("test/")
        || norm.contains("/test/")
        || leaf.starts_with("test_")
        || leaf.contains("_test.")
        || leaf.contains(".test.")
        || leaf.contains(".spec.")
}

pub(super) fn detect_test_integrity_cheating(fp: &str, payload_json: &str) -> Option<String> {
    let Ok(val) = serde_json::from_str::<Value>(payload_json) else {
        return None;
    };
    let mut added_chunks: Vec<&str> = Vec::new();
    for key in [
        "new_string",
        "content",
        "Content",
        "Replacement",
        "replacement",
        "patch",
        "diff",
    ] {
        if let Some(s) = val.get(key).and_then(Value::as_str) {
            added_chunks.push(s);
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
                        added_chunks.push(s);
                    }
                }
            }
        }
    }
    for chunk in added_chunks {
        for raw_line in chunk.lines() {
            let trimmed = raw_line.trim();
            if trimmed.starts_with("//") || (trimmed.starts_with('#') && !trimmed.starts_with("#["))
            {
                continue;
            }
            let low = trimmed.to_ascii_lowercase();
            for bad in [
                "#[ignore]",
                "#[ignore =",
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
