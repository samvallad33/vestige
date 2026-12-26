use super::{
    MAX_FINDINGS_PER_KIND, MIN_TOKEN_SECRET_ENTROPY, SecretConfidence, SecretFinding, SecretKind,
    has_mixed_classes, shannon_entropy,
};

pub(super) fn push_finding(
    findings: &mut Vec<SecretFinding>,
    kind: SecretKind,
    confidence: SecretConfidence,
    value: &str,
) {
    if findings.iter().filter(|f| f.kind == kind).count() >= MAX_FINDINGS_PER_KIND {
        return;
    }
    let hex = blake3::hash(value.as_bytes()).to_hex();
    let short = hex.as_str().get(..32).unwrap_or(hex.as_str());
    let finding = SecretFinding {
        kind,
        confidence,
        fingerprint: format!("blake3:{short}"),
    };
    if !findings.contains(&finding) {
        findings.push(finding);
    }
}

pub(super) fn is_ident_boundary_char(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-')
}

pub(super) fn is_base64_payload_char(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'/' | b'=')
}

/// Rejects matches embedded inside a larger (`>= 40` byte) contiguous base64 blob
/// (e.g. `...+AKIA5F7G9H2J4K6L8M3N/xyz...`).
pub(super) fn is_embedded_in_base64_blob(bytes: &[u8], start: usize, end: usize) -> bool {
    let left_b64 = start
        .checked_sub(1)
        .and_then(|idx| bytes.get(idx))
        .is_some_and(|&b| matches!(b, b'+' | b'/'));
    let right_b64 = bytes
        .get(end)
        .is_some_and(|&b| matches!(b, b'+' | b'/' | b'='));
    if !left_b64 && !right_b64 {
        return false;
    }
    // Preserve `://` URI authority boundaries if any.
    if left_b64 && start >= 3 && bytes.get(start - 3..start) == Some(b"://") && !right_b64 {
        return false;
    }
    let mut b_start = start;
    while b_start > 0
        && bytes
            .get(b_start - 1)
            .is_some_and(|&b| is_base64_payload_char(b))
    {
        b_start -= 1;
    }
    let mut b_end = end;
    while bytes.get(b_end).is_some_and(|&b| is_base64_payload_char(b)) {
        b_end += 1;
    }
    b_end.saturating_sub(b_start) >= 40
}

pub(super) fn has_token_boundaries(bytes: &[u8], start: usize, end: usize) -> bool {
    let left_ok = start
        .checked_sub(1)
        .and_then(|idx| bytes.get(idx))
        .is_none_or(|&b| !is_ident_boundary_char(b));
    let right_ok = bytes.get(end).is_none_or(|&b| !is_ident_boundary_char(b));
    left_ok && right_ok && !is_embedded_in_base64_blob(bytes, start, end)
}

pub(super) fn has_repeated_run(s: &str, min_run: usize) -> bool {
    let mut prev = 0u8;
    let mut run = 0usize;
    for b in s.bytes() {
        let low = b.to_ascii_lowercase();
        if low == prev {
            run += 1;
            if run >= min_run {
                return true;
            }
        } else {
            prev = low;
            run = 1;
        }
    }
    false
}

pub(super) fn is_placeholder_secret(full: &str, suffix: &str) -> bool {
    let low = full.to_ascii_lowercase();
    let suf_low = suffix.to_ascii_lowercase();
    for marker in [
        "example",
        "placeholder",
        "changeme",
        "dummy",
        "sample",
        "replace_me",
        "replaceme",
        "your_key",
        "your-key",
        "your_token",
        "your-token",
        "your_secret",
        "your-secret",
        "test_key",
        "test-key",
        "00000",
        "11111",
        "xxxxx",
        "aaaaa",
        "12345",
        "abcdef",
        "12341234",
    ] {
        if low.contains(marker) || suf_low.contains(marker) {
            return true;
        }
    }
    has_repeated_run(suffix, 5)
}

pub(super) fn passes_token_secret_quality(full: &str, suffix: &str) -> bool {
    !is_placeholder_secret(full, suffix) && shannon_entropy(full) >= MIN_TOKEN_SECRET_ENTROPY
}

pub(super) fn exact_prefixed_runs<'a>(
    content: &'a str,
    prefix: &str,
    suffix_len: usize,
    allowed: fn(u8) -> bool,
) -> Vec<&'a str> {
    let bytes = content.as_bytes();
    content
        .match_indices(prefix)
        .filter_map(|(start, _)| {
            let body_start = start + prefix.len();
            let end = body_start + suffix_len;
            if end > bytes.len() || !has_token_boundaries(bytes, start, end) {
                return None;
            }
            let suffix = content.get(body_start..end)?;
            if !suffix.bytes().all(allowed) {
                return None;
            }
            let full = content.get(start..end)?;
            passes_token_secret_quality(full, suffix).then_some(full)
        })
        .collect()
}

pub(super) fn bounded_range_prefixed_runs<'a>(
    content: &'a str,
    prefix: &str,
    min_len: usize,
    max_len: usize,
    allowed: fn(u8) -> bool,
) -> Vec<&'a str> {
    let bytes = content.as_bytes();
    content
        .match_indices(prefix)
        .filter_map(|(start, _)| {
            let body = start + prefix.len();
            let mut end = body;
            while bytes.get(end).is_some_and(|&b| allowed(b)) {
                end += 1;
            }
            if !has_token_boundaries(bytes, start, end) {
                return None;
            }
            let suffix = content.get(body..end)?;
            let full = content.get(start..end)?;
            ((min_len..=max_len).contains(&suffix.len())
                && passes_token_secret_quality(full, suffix))
            .then_some(full)
        })
        .collect()
}

pub(super) fn min_prefixed_runs<'a>(
    content: &'a str,
    prefix: &str,
    min_len: usize,
    allowed: fn(u8) -> bool,
) -> Vec<&'a str> {
    let bytes = content.as_bytes();
    content
        .match_indices(prefix)
        .filter_map(|(start, _)| {
            let body = start + prefix.len();
            let mut end = body;
            while bytes.get(end).is_some_and(|&b| allowed(b)) {
                end += 1;
            }
            if !has_token_boundaries(bytes, start, end) {
                return None;
            }
            let run = content.get(body..end)?;
            let full = content.get(start..end)?;
            (run.len() >= min_len
                && has_mixed_classes(run)
                && passes_token_secret_quality(full, run))
            .then_some(full)
        })
        .collect()
}

pub(super) fn is_alphanumeric(byte: u8) -> bool {
    byte.is_ascii_alphanumeric()
}

pub(super) fn is_alphanumeric_or_underscore(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

pub(super) fn is_urlsafe_key_char(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-')
}

pub(super) fn is_aws_key_char(byte: u8) -> bool {
    byte.is_ascii_uppercase() || byte.is_ascii_digit()
}

pub(super) fn is_slack_token_char(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'-'
}

pub(super) fn is_secret_value_char(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'~' | b'.' | b'_' | b'-')
}

pub(super) fn is_labelled_unquoted_char(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'~' | b'.' | b'_' | b'-' | b'+' | b'/' | b'=')
}

pub(super) fn slack_token_runs(content: &str) -> Vec<&str> {
    let bytes = content.as_bytes();
    let mut values = Vec::new();
    for (start, _) in content.match_indices("xox") {
        let Some(rest) = bytes.get(start..) else {
            continue;
        };
        if rest.len() < 5
            || !rest
                .get(3)
                .is_some_and(|b| matches!(b, b'b' | b'p' | b'a' | b'r' | b's'))
            || rest.get(4) != Some(&b'-')
        {
            continue;
        }
        let mut end = start + 5;
        while bytes.get(end).is_some_and(|&b| is_slack_token_char(b)) {
            end += 1;
        }
        if !has_token_boundaries(bytes, start, end) {
            continue;
        }
        let Some(value) = content.get(start..end) else {
            continue;
        };
        let suffix = content.get(start + 5..end).unwrap_or("");
        let mut segs = value.split('-');
        let _prefix = segs.next();
        let s1 = segs.next().unwrap_or("");
        let s2 = segs.next().unwrap_or("");
        let structured = s1.len() >= 6
            && s1.bytes().all(|b| b.is_ascii_digit())
            && s2.len() >= 6
            && s2.bytes().all(|b| b.is_ascii_digit())
            && segs.any(|seg| seg.len() >= 16 && seg.bytes().all(is_alphanumeric));
        if structured && passes_token_secret_quality(value, suffix) {
            values.push(value);
        }
    }
    values
}
