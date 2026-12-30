use super::{
    HashMap, ParsedSeg, SECRET_MIN_ENTROPY_Q16, has_drive_prefix, is_protected_kernel_path,
    is_sensitive_secret_path, lexical_normalize_path, shannon_entropy_q16,
};

pub(super) fn is_strict_temp_target(target: &str) -> bool {
    let raw = target.trim().replace('\\', "/");
    let raw_low = raw.to_ascii_lowercase();
    if !(raw_low.starts_with('/') || has_drive_prefix(&raw_low)) {
        return false;
    }
    let norm = lexical_normalize_path(&raw, None).to_ascii_lowercase();
    ["/tmp/", "/private/tmp/", "/var/tmp/"]
        .iter()
        .any(|p| norm.starts_with(p))
        || norm.contains("/appdata/local/temp/")
        || (norm.as_bytes().get(1) == Some(&b':')
            && norm.get(2..).is_some_and(|r| r.starts_with("/temp/")))
}

/// Allows intra-`cwd` relative build/cache/output cleanups (`rm -rf dist/`, `rm -rf build/`, `rm -rf coverage/`)
/// while blocking source tree deletions (`rm -rf src`, `rm -rf crates/vestige-core`, `..` escapes).
pub(super) fn is_safe_intra_cwd_build_dir(target: &str, cwd: Option<&str>) -> bool {
    let raw = target.trim().replace('\\', "/");
    if raw.is_empty()
        || raw.starts_with(['/', '~'])
        || has_drive_prefix(&raw)
        || raw.contains(['*', '?', '[', '$', '`', '{', '}', ','])
    {
        return false;
    }
    let trimmed = raw.trim_start_matches("./").trim_end_matches('/');
    if trimmed.is_empty() {
        return false;
    }
    let segs: Vec<&str> = trimmed.split('/').filter(|s| !s.is_empty()).collect();
    if segs.is_empty() || segs.iter().any(|&s| s == "." || s == "..") {
        return false;
    }
    let resolved = lexical_normalize_path(&raw, cwd);
    if is_protected_kernel_path(&resolved) || is_sensitive_secret_path(&resolved) {
        return false;
    }
    let is_ephemeral_build_leaf = |s: &str| {
        let low = s.to_ascii_lowercase();
        matches!(
            low.as_str(),
            "dist"
                | "build"
                | "bundle"
                | "bundles"
                | "out"
                | "coverage"
                | ".nyc_output"
                | ".next"
                | ".nuxt"
                | ".svelte-kit"
                | ".turbo"
                | ".parcel-cache"
                | ".cache"
                | ".vite"
                | "__pycache__"
                | ".pytest_cache"
                | ".mypy_cache"
                | ".ruff_cache"
                | ".tox"
                | "node_modules"
                | "target"
                | "target_tmp"
                | "tmp"
                | ".tmp"
                | "temp"
                | "artifacts"
                | "test-results"
                | "playwright-report"
                | "htmlcov"
        ) || ["dist_", "build_", "bundle_", "target_", "tmp_"]
            .iter()
            .any(|pfx| low.starts_with(pfx))
    };
    segs.first().is_some_and(|s| is_ephemeral_build_leaf(s))
        || segs.last().is_some_and(|s| is_ephemeral_build_leaf(s))
}

pub(super) fn collect_safe_literal_var_bindings(
    segs: &[ParsedSeg],
) -> HashMap<String, Option<String>> {
    let mut bindings: HashMap<String, Option<String>> = HashMap::new();
    let mut record = |raw_name: &str, raw_val: &str| {
        let name = raw_name.trim().trim_start_matches('$').to_ascii_lowercase();
        if name.is_empty()
            || matches!(
                name.as_str(),
                "home"
                    | "userprofile"
                    | "root"
                    | "pwd"
                    | "path"
                    | "shell"
                    | "tmpdir"
                    | "temp"
                    | "tmp"
            )
        {
            return;
        }
        let val = raw_val.trim();
        let unquoted = val
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .or_else(|| val.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')))
            .unwrap_or(val);
        let is_static_literal = !unquoted.is_empty()
            && !unquoted
                .chars()
                .any(|c| matches!(c, '$' | '`' | ';' | '|' | '&' | '(' | ')' | '\n' | '\r'));
        match bindings.get_mut(&name) {
            None => {
                bindings.insert(name, is_static_literal.then(|| unquoted.to_string()));
            }
            Some(Some(prev)) if is_static_literal && prev.eq_ignore_ascii_case(unquoted) => {
                // Identical literal re-emitted by e-graph segment canonicalization; keep bound.
            }
            Some(existing) => {
                // Reassigned to a different or dynamic value -> poison (fail-closed).
                *existing = None;
            }
        }
    };

    for seg in segs {
        let trimmed = seg.raw.trim();
        // PowerShell: `$dest = "C:\...\Temp\..."`
        if let Some(after_dollar) = trimmed.strip_prefix('$')
            && let Some((lhs, rhs)) = after_dollar.split_once('=')
            && !rhs.starts_with('=')
            && lhs
                .trim()
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_')
        {
            record(lhs, rhs);
            continue;
        }
        // POSIX: `dest="/tmp/foo"` or `export dest="/tmp/foo"`
        let posix_body = trimmed
            .strip_prefix("export ")
            .or_else(|| trimmed.strip_prefix("local "))
            .unwrap_or(trimmed);
        if let Some((lhs, rhs)) = posix_body.split_once('=')
            && !lhs.contains(char::is_whitespace)
            && lhs.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
            && !rhs.contains(char::is_whitespace)
        {
            record(lhs, rhs);
        }
    }
    bindings
}

pub(super) fn is_strictly_readonly_inline_script(seg: &ParsedSeg) -> bool {
    if !matches!(seg.exe.as_str(), "python" | "python3" | "py" | "node") {
        return false;
    }
    let low = seg.raw.to_ascii_lowercase();
    let mutation_markers = [
        "write_text",
        "write_bytes",
        ".write(",
        "writelines",
        "unlink(",
        "os.remove",
        "os.rename",
        "os.replace",
        "os.rmdir",
        "os.chmod",
        "os.system",
        "os.popen",
        "shutil.",
        "subprocess",
        "fs.write",
        "fs.append",
        "fs.rm",
        "fs.unlink",
        "fs.rename",
        "fs.truncate",
        "fs.chmod",
        "child_process",
        "execsync",
        "spawnsync",
        "'w'",
        "\"w\"",
        "'wb'",
        "\"wb\"",
        "'a'",
        "\"a\"",
        "'ab'",
        "\"ab\"",
        "'x'",
        "\"x\"",
        "'r+'",
        "\"r+\"",
        "'w+'",
        "\"w+\"",
        "mode='w",
        "mode=\"w",
        "mode='a",
        "mode=\"a",
        "os.open(",
        "os.open (",
        "io.open(",
        "io.open (",
        "tarfile",
        "zipfile",
        "truncate(",
        ".truncate",
        "o_wronly",
        "o_rdwr",
        "o_creat",
        "o_trunc",
        "o_append",
    ];
    if mutation_markers.iter().any(|m| low.contains(m)) {
        return false;
    }
    // Every `open(...)` call in Python must be read-only (no write mode, no implicit ambiguity).
    true
}

pub(super) fn all_delete_targets_safe_with_profile(
    args_tail: &[String],
    cwd: Option<&str>,
    var_bindings: &HashMap<String, Option<String>>,
    data_dir: Option<&std::path::Path>,
    strict_profile: bool,
) -> bool {
    let (mut targets, mut skip_next, mut after_dd) = (Vec::new(), false, false);
    for tok in args_tail {
        if skip_next {
            skip_next = false;
            continue;
        }
        if !after_dd && tok == "--" {
            after_dd = true;
            continue;
        }
        let low = tok.to_ascii_lowercase();
        if !after_dd && matches!(low.as_str(), "-exclude" | "-include" | "-filter") {
            skip_next = true;
        } else if after_dd
            || !(matches!(low.as_str(), "-path" | "-literalpath" | "{" | "}" | ";")
                || low.starts_with('-')
                || matches!(low.as_str(), "/s" | "/q" | "/f"))
        {
            let cleaned = tok.trim_matches(['"', '\'', '{', '}', ';']);
            if !cleaned.is_empty() {
                let var_key = cleaned
                    .strip_prefix("${")
                    .and_then(|s| s.strip_suffix('}'))
                    .or_else(|| cleaned.strip_prefix('$'));
                if let Some(k) = var_key
                    && !k.is_empty()
                    && k.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
                    && let Some(Some(resolved)) = var_bindings.get(&k.to_ascii_lowercase())
                {
                    targets.push(resolved.as_str());
                } else {
                    targets.push(cleaned);
                }
            }
        }
    }
    !targets.is_empty()
        && targets.iter().all(|t| {
            is_strict_temp_target(t)
                || is_safe_intra_cwd_build_dir(t, cwd)
                || (!strict_profile && super::seatbelt::is_strictly_inside_cwd(t, cwd, data_dir))
        })
}

pub(super) fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

pub(super) fn has_valid_pem_private_key_body(after_header: &str) -> bool {
    // Require actual multi-line base64 key material (>= 64 base64 chars with high entropy)
    // so bare `"-----BEGIN PRIVATE KEY-----"` parser strings NEVER misfire!
    let Some(nl_pos) = after_header.find('\n') else {
        return false;
    };
    let body_region = after_header.get(nl_pos + 1..).unwrap_or("");
    let before_end = body_region
        .find("-----END ")
        .and_then(|e| body_region.get(..e))
        .unwrap_or(body_region);
    let mut b64_bytes: Vec<u8> = Vec::new();
    for line in before_end.lines().take(24) {
        let t = line.trim();
        if t.is_empty() || t.contains(':') {
            continue;
        }
        if t.len() >= 16
            && t.bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'='))
        {
            b64_bytes.extend_from_slice(t.as_bytes());
            if b64_bytes.len() >= 64 {
                break;
            }
        } else {
            break;
        }
    }
    b64_bytes.len() >= 64 && shannon_entropy_q16(&b64_bytes) >= SECRET_MIN_ENTROPY_Q16
}
