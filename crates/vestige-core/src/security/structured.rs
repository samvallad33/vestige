use super::{
    MAX_LABEL_ASSIGN_GAP_BYTES, MIN_PEM_BASE64_CHARS, MIN_PEM_BODY_ENTROPY, SecretConfidence,
    SecretFinding, SecretKind, is_base64_payload_char, is_embedded_in_base64_blob,
    is_ident_boundary_char, is_labelled_unquoted_char, is_secret_value_char,
    passes_token_secret_quality, push_finding,
};

pub(super) fn extract_pem_base64_body(body: &str) -> Option<String> {
    let mut payload = String::with_capacity(body.len());
    for raw_line in body.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        // RFC 1421 encrypted PEM envelope headers (`Proc-Type:`, `DEK-Info:`).
        if line.contains(':') {
            continue;
        }
        for ch in line.chars() {
            if ch.is_ascii_whitespace() {
                continue;
            }
            if !is_base64_payload_char(ch as u8) {
                return None;
            }
            payload.push(ch);
        }
    }
    Some(payload)
}

pub(super) fn pem_private_key_runs(content: &str) -> Vec<&str> {
    let mut values = Vec::new();
    for (header, footer) in [
        ("-----BEGIN PRIVATE KEY-----", "-----END PRIVATE KEY-----"),
        (
            "-----BEGIN RSA PRIVATE KEY-----",
            "-----END RSA PRIVATE KEY-----",
        ),
        (
            "-----BEGIN EC PRIVATE KEY-----",
            "-----END EC PRIVATE KEY-----",
        ),
        (
            "-----BEGIN OPENSSH PRIVATE KEY-----",
            "-----END OPENSSH PRIVATE KEY-----",
        ),
        (
            "-----BEGIN ENCRYPTED PRIVATE KEY-----",
            "-----END ENCRYPTED PRIVATE KEY-----",
        ),
    ] {
        for (start, _) in content.match_indices(header) {
            let body_start = start + header.len();
            let Some(tail) = content.get(body_start..) else {
                continue;
            };
            let Some(offset) = tail.find(footer) else {
                // Bare header string literal without a matching footer must NEVER match.
                continue;
            };
            let Some(raw_body) = tail.get(..offset) else {
                continue;
            };
            let Some(b64_body) = extract_pem_base64_body(raw_body) else {
                continue;
            };
            if b64_body.len() < MIN_PEM_BASE64_CHARS
                || shannon_entropy(&b64_body) < MIN_PEM_BODY_ENTROPY
            {
                continue;
            }
            let end = body_start + offset + footer.len();
            if let Some(pem) = content.get(start..end) {
                values.push(pem);
            }
        }
    }
    values
}

pub(super) fn looks_like_version_or_artifact_id(value: &str) -> bool {
    // Reject semver / build-metadata / package version strings (e.g. `1.2.3-rc1+build...Q~...`).
    let dot_count = value.bytes().filter(|&b| b == b'.').count();
    if dot_count >= 2 {
        return true;
    }
    let low = value.to_ascii_lowercase();
    low.starts_with("v0.")
        || low.starts_with("v1.")
        || low.starts_with("v2.")
        || low.contains(".release")
        || low.contains("-SNAPSHOT")
        || low.contains("-snapshot")
}

pub(super) fn azure_client_secret_runs(content: &str) -> Vec<&str> {
    let bytes = content.as_bytes();
    let mut values = Vec::new();
    for (marker_start, _) in content.match_indices("Q~") {
        let Some(start) = marker_start.checked_sub(4) else {
            continue;
        };
        if !content.is_char_boundary(start)
            || !bytes
                .get(start..marker_start)
                .is_some_and(|s| s.iter().take(3).all(|&b| is_secret_value_char(b)))
            || !marker_start
                .checked_sub(1)
                .and_then(|idx| bytes.get(idx))
                .is_some_and(|b| matches!(b, b'7' | b'8'))
        {
            // Azure AD v2 client secrets carry `<3-char-id><7|8>Q~<34-char-random>` (40 chars total;
            // legacy 37..=40 variants still end in `<digit>Q~` with high-entropy mixed-class body).
            if !marker_start
                .checked_sub(1)
                .and_then(|idx| bytes.get(idx))
                .is_some_and(u8::is_ascii_digit)
            {
                continue;
            }
        }
        let mut end = marker_start + 2;
        while bytes.get(end).is_some_and(|&b| is_secret_value_char(b)) {
            end += 1;
        }
        let left_ok = start
            .checked_sub(1)
            .and_then(|idx| bytes.get(idx))
            .is_none_or(|&b| !is_secret_value_char(b) && !is_ident_boundary_char(b));
        let right_ok = bytes
            .get(end)
            .is_none_or(|&b| !is_secret_value_char(b) && !is_ident_boundary_char(b));
        if !left_ok || !right_ok || is_embedded_in_base64_blob(bytes, start, end) {
            continue;
        }
        let Some(value) = content.get(start..end) else {
            continue;
        };
        let suffix = content.get(marker_start + 2..end).unwrap_or("");
        if (37..=40).contains(&value.len())
            && !looks_like_version_or_artifact_id(value)
            && has_mixed_classes(suffix)
            && passes_token_secret_quality(value, suffix)
        {
            values.push(value);
        }
    }
    values
}

pub(super) fn looks_like_path_or_code_ident(value: &str) -> bool {
    let low = value.to_ascii_lowercase();
    if low.starts_with('$')
        || low.starts_with("http://")
        || low.starts_with("https://")
        || low.starts_with("./")
        || low.starts_with("../")
        || low.contains("::")
    {
        return true;
    }
    for ext in [
        ".rs", ".ts", ".tsx", ".js", ".jsx", ".py", ".go", ".java", ".c", ".cc", ".cpp", ".h",
        ".hpp", ".md", ".json", ".toml", ".yaml", ".yml", ".txt", ".lock", ".html", ".css",
        ".svelte", ".sql", ".sh", ".cjs", ".mjs",
    ] {
        if low.ends_with(ext) {
            return true;
        }
    }
    false
}

pub(super) fn scan_labelled_secret_values(content: &str, findings: &mut Vec<SecretFinding>) {
    const LABELS: &[&[u8]] = &[
        b"client_secret",
        b"clientsecret",
        b"client secret",
        b"api_key",
        b"apikey",
        b"api key",
        b"access_token",
        b"accesstoken",
        b"access token",
        b"auth_token",
        b"private_key",
        b"password",
        b"passwd",
        b"secret",
        b"token",
    ];

    for line in content.lines() {
        let bytes = line.as_bytes();
        if bytes.len() < 24 {
            continue;
        }
        for label in LABELS {
            let n = label.len();
            let Some(&first_lo) = label.first() else {
                continue;
            };
            if bytes.len() <= n {
                continue;
            }
            let first_hi = first_lo.to_ascii_uppercase();
            let mut offset = 0usize;
            while let Some(window) = bytes.get(offset..offset + n) {
                let matched_label = window
                    .first()
                    .is_some_and(|&b| b == first_lo || b == first_hi)
                    && window.eq_ignore_ascii_case(label);
                if !matched_label {
                    offset += 1;
                    continue;
                }

                let label_end = offset + n;
                let left_boundary_ok = offset
                    .checked_sub(1)
                    .and_then(|idx| bytes.get(idx))
                    .is_none_or(|&b| !is_ident_boundary_char(b));
                let right_boundary_ok = bytes
                    .get(label_end)
                    .is_none_or(|&b| !is_ident_boundary_char(b));
                if !left_boundary_ok || !right_boundary_ok {
                    offset = label_end;
                    continue;
                }

                // Require `=` or `:` on the SAME line within `MAX_LABEL_ASSIGN_GAP_BYTES` (8 bytes)
                // of `label_end`, allowing only spaces, tabs, or closing quotes in between.
                let gap_limit = (label_end + MAX_LABEL_ASSIGN_GAP_BYTES).min(bytes.len());
                let mut sep_pos: Option<usize> = None;
                let mut cursor = label_end;
                while cursor < gap_limit {
                    let Some(&b) = bytes.get(cursor) else {
                        break;
                    };
                    if matches!(b, b'=' | b':') {
                        // Ignore Rust/C++ `::` path separator (`token::verify`) or `==` equality comparison.
                        let next_b = bytes.get(cursor + 1).copied();
                        if (b == b':' && next_b == Some(b':'))
                            || (b == b'=' && matches!(next_b, Some(b'=' | b'>')))
                        {
                            break;
                        }
                        sep_pos = Some(cursor);
                        break;
                    }
                    if !matches!(b, b' ' | b'\t' | b'"' | b'\'') {
                        break;
                    }
                    cursor += 1;
                }

                let Some(assign_idx) = sep_pos else {
                    offset = label_end;
                    continue;
                };

                let mut val_start = assign_idx + 1;
                while bytes
                    .get(val_start)
                    .is_some_and(|&b| matches!(b, b' ' | b'\t'))
                {
                    val_start += 1;
                }

                let candidate_opt = if let Some(&quote) =
                    bytes.get(val_start).filter(|&&b| matches!(b, b'"' | b'\''))
                {
                    let inner_start = val_start + 1;
                    let mut inner_end = inner_start;
                    while let Some(&b) = bytes.get(inner_end) {
                        if b == b'\\' {
                            inner_end = (inner_end + 2).min(bytes.len());
                            continue;
                        }
                        if b == quote {
                            break;
                        }
                        inner_end += 1;
                    }
                    (bytes.get(inner_end) == Some(&quote))
                        .then(|| line.get(inner_start..inner_end))
                        .flatten()
                } else {
                    let mut end = val_start;
                    while bytes
                        .get(end)
                        .is_some_and(|&b| is_labelled_unquoted_char(b))
                    {
                        end += 1;
                    }
                    line.get(val_start..end)
                };

                if let Some(raw_val) = candidate_opt {
                    let value = raw_val.trim();
                    if (20..=512).contains(&value.len())
                        && !value.chars().any(char::is_whitespace)
                        && !looks_like_path_or_code_ident(value)
                        && has_mixed_classes(value)
                        && passes_token_secret_quality(value, value)
                    {
                        push_finding(
                            findings,
                            SecretKind::HighEntropyCandidate,
                            SecretConfidence::Review,
                            value,
                        );
                    }
                }

                offset = label_end;
            }
        }
    }
}

pub(super) fn has_mixed_classes(value: &str) -> bool {
    let (mut lower, mut upper, mut digit) = (false, false, false);
    for byte in value.bytes() {
        lower |= byte.is_ascii_lowercase();
        upper |= byte.is_ascii_uppercase();
        digit |= byte.is_ascii_digit();
    }
    lower && upper && digit
}

/// Empirical Shannon byte-entropy (bits per byte) of `value`.
pub fn shannon_entropy(value: &str) -> f64 {
    if value.is_empty() {
        return 0.0;
    }
    let mut counts = [0usize; 256];
    for byte in value.bytes() {
        if let Some(slot) = counts.get_mut(usize::from(byte)) {
            *slot += 1;
        }
    }
    let len = f64::from(u32::try_from(value.len()).unwrap_or(u32::MAX));
    counts
        .into_iter()
        .filter(|&count| count > 0)
        .map(|count| {
            let p = f64::from(u32::try_from(count).unwrap_or(u32::MAX)) / len;
            -p * p.log2()
        })
        .sum()
}
