//! Local non-retentive secret-detection primitives for memory ingestion.

use std::fmt;

/// Window size walked per secret-scan pass (16 MiB). Inputs larger than this are
/// scanned in overlapping windows of `MAX_SCAN_BYTES` with `SCAN_WINDOW_OVERLAP_BYTES`
/// overlap so no tail content is silently skipped.
pub const MAX_SCAN_BYTES: usize = 16 * 1024 * 1024;
/// Byte overlap preserved between consecutive 16 MiB secret-scan windows so secrets
/// (including multi-KiB PEM private keys) straddling a window boundary are never missed.
pub const SCAN_WINDOW_OVERLAP_BYTES: usize = 16 * 1024;
/// Maximum distinct findings kept per [`SecretKind`].
pub const MAX_FINDINGS_PER_KIND: usize = 64;
/// Minimum Shannon entropy (bits/byte) required on token-bounded and labeled secrets.
pub const MIN_TOKEN_SECRET_ENTROPY: f64 = 3.8;
/// Minimum Shannon entropy (bits/byte) required on PEM base64 private key payloads.
pub const MIN_PEM_BODY_ENTROPY: f64 = 4.0;
/// Minimum base64 payload characters required between PEM header and footer.
pub const MIN_PEM_BASE64_CHARS: usize = 64;
/// Maximum same-line byte distance allowed between a secret label and `=` or `:`.
pub const MAX_LABEL_ASSIGN_GAP_BYTES: usize = 8;

/// Controls whether a caller deliberately permits a detected credential to be stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SecretPolicy {
    #[default]
    Reject,
    AllowExplicitly,
}

/// Confidence attached to a possible credential finding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SecretConfidence {
    Blocking,
    Review,
}

impl fmt::Display for SecretConfidence {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Blocking => "blocking",
            Self::Review => "review",
        })
    }
}

/// Provider-specific or audit-only secret classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SecretKind {
    GoogleApiKey,
    GitHubToken,
    GitLabToken,
    AwsAccessKeyId,
    SlackToken,
    PemPrivateKey,
    AzureClientSecret,
    AnthropicApiKey,
    OpenAiApiKey,
    StripeLiveKey,
    HighEntropyCandidate,
}

impl SecretKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::GoogleApiKey => "Google API key",
            Self::GitHubToken => "GitHub token",
            Self::GitLabToken => "GitLab token",
            Self::AwsAccessKeyId => "AWS access key ID",
            Self::SlackToken => "Slack token",
            Self::PemPrivateKey => "PEM private key",
            Self::AzureClientSecret => "Azure client secret",
            Self::AnthropicApiKey => "Anthropic API key",
            Self::OpenAiApiKey => "OpenAI API key",
            Self::StripeLiveKey => "Stripe live key",
            Self::HighEntropyCandidate => "high-entropy credential candidate",
        }
    }
}

impl fmt::Display for SecretKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Non-retentive description of a detected credential (class + BLAKE3 fingerprint).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SecretFinding {
    pub kind: SecretKind,
    pub confidence: SecretConfidence,
    pub fingerprint: String,
}

impl SecretFinding {
    pub fn blocks_ingestion(&self) -> bool {
        self.confidence == SecretConfidence::Blocking
    }
}

impl fmt::Display for SecretFinding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ({})", self.kind, self.fingerprint)
    }
}

/// Scan `content` for known blocking credential shapes and review-only entropy candidates.
/// Payloads exceeding [`MAX_SCAN_BYTES`] (16 MiB) are scanned in overlapping UTF-8 aligned
/// windows so no tail secret or boundary-straddling credential is silently skipped.
pub fn scan_secrets(content: &str) -> Vec<SecretFinding> {
    let mut findings = Vec::new();
    if content.len() <= MAX_SCAN_BYTES {
        scan_secrets_window(content, &mut findings);
        return findings;
    }

    let mut start = 0usize;
    while start < content.len() {
        let target_end = start.saturating_add(MAX_SCAN_BYTES).min(content.len());
        let mut end = content.floor_char_boundary(target_end);
        if end <= start {
            end = content.ceil_char_boundary(target_end.min(content.len()));
            if end <= start {
                break;
            }
        }
        if let Some(window) = content.get(start..end) {
            scan_secrets_window(window, &mut findings);
        }
        if end >= content.len() {
            break;
        }
        let next_start = content.floor_char_boundary(end.saturating_sub(SCAN_WINDOW_OVERLAP_BYTES));
        start = if next_start > start { next_start } else { end };
    }
    findings
}

fn scan_secrets_window(content: &str, findings: &mut Vec<SecretFinding>) {
    let mut add_blocking = |kind: SecretKind, matches: Vec<&str>| {
        for value in matches {
            push_finding(findings, kind, SecretConfidence::Blocking, value);
        }
    };

    add_blocking(
        SecretKind::GoogleApiKey,
        exact_prefixed_runs(content, "AIza", 35, is_urlsafe_key_char),
    );
    for prefix in ["ghp_", "gho_", "ghu_", "ghs_", "ghr_"] {
        add_blocking(
            SecretKind::GitHubToken,
            exact_prefixed_runs(content, prefix, 36, is_alphanumeric),
        );
    }
    add_blocking(
        SecretKind::GitHubToken,
        exact_prefixed_runs(content, "github_pat_", 82, is_alphanumeric_or_underscore),
    );
    add_blocking(
        SecretKind::GitLabToken,
        bounded_range_prefixed_runs(content, "glpat-", 20, 64, is_urlsafe_key_char),
    );
    for prefix in ["AKIA", "ASIA", "ABIA", "ACCA", "A3T"] {
        add_blocking(
            SecretKind::AwsAccessKeyId,
            exact_prefixed_runs(content, prefix, 20 - prefix.len(), is_aws_key_char),
        );
    }
    add_blocking(SecretKind::SlackToken, slack_token_runs(content));
    add_blocking(SecretKind::PemPrivateKey, pem_private_key_runs(content));
    add_blocking(
        SecretKind::AzureClientSecret,
        azure_client_secret_runs(content),
    );
    add_blocking(
        SecretKind::AnthropicApiKey,
        min_prefixed_runs(content, "sk-ant-", 40, is_urlsafe_key_char),
    );
    for prefix in ["sk-proj-", "sk-svcacct-", "sk-admin-"] {
        add_blocking(
            SecretKind::OpenAiApiKey,
            min_prefixed_runs(content, prefix, 40, is_urlsafe_key_char),
        );
    }
    add_blocking(
        SecretKind::OpenAiApiKey,
        exact_prefixed_runs(content, "sk-", 48, is_alphanumeric)
            .into_iter()
            .filter(|v| has_mixed_classes(v))
            .collect(),
    );
    for prefix in ["sk_live_", "rk_live_"] {
        add_blocking(
            SecretKind::StripeLiveKey,
            min_prefixed_runs(content, prefix, 24, is_alphanumeric),
        );
    }

    scan_labelled_secret_values(content, findings);
}

fn push_finding(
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

fn is_ident_boundary_char(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-')
}

fn is_base64_payload_char(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'/' | b'=')
}

/// Rejects matches embedded inside a larger (`>= 40` byte) contiguous base64 blob
/// (e.g. `...+AKIA5F7G9H2J4K6L8M3N/xyz...`).
fn is_embedded_in_base64_blob(bytes: &[u8], start: usize, end: usize) -> bool {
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

fn has_token_boundaries(bytes: &[u8], start: usize, end: usize) -> bool {
    let left_ok = start
        .checked_sub(1)
        .and_then(|idx| bytes.get(idx))
        .is_none_or(|&b| !is_ident_boundary_char(b));
    let right_ok = bytes.get(end).is_none_or(|&b| !is_ident_boundary_char(b));
    left_ok && right_ok && !is_embedded_in_base64_blob(bytes, start, end)
}

fn has_repeated_run(s: &str, min_run: usize) -> bool {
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

fn is_placeholder_secret(full: &str, suffix: &str) -> bool {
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

fn passes_token_secret_quality(full: &str, suffix: &str) -> bool {
    !is_placeholder_secret(full, suffix) && shannon_entropy(full) >= MIN_TOKEN_SECRET_ENTROPY
}

fn exact_prefixed_runs<'a>(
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

fn bounded_range_prefixed_runs<'a>(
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

fn min_prefixed_runs<'a>(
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

fn is_alphanumeric(byte: u8) -> bool {
    byte.is_ascii_alphanumeric()
}

fn is_alphanumeric_or_underscore(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

fn is_urlsafe_key_char(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-')
}

fn is_aws_key_char(byte: u8) -> bool {
    byte.is_ascii_uppercase() || byte.is_ascii_digit()
}

fn is_slack_token_char(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'-'
}

fn is_secret_value_char(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'~' | b'.' | b'_' | b'-')
}

fn is_labelled_unquoted_char(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'~' | b'.' | b'_' | b'-' | b'+' | b'/' | b'=')
}

fn slack_token_runs(content: &str) -> Vec<&str> {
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

fn extract_pem_base64_body(body: &str) -> Option<String> {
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

fn pem_private_key_runs(content: &str) -> Vec<&str> {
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

fn looks_like_version_or_artifact_id(value: &str) -> bool {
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

fn azure_client_secret_runs(content: &str) -> Vec<&str> {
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

fn looks_like_path_or_code_ident(value: &str) -> bool {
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

fn scan_labelled_secret_values(content: &str, findings: &mut Vec<SecretFinding>) {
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

fn has_mixed_classes(value: &str) -> bool {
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

#[cfg(test)]
mod tests {
    use super::{MAX_SCAN_BYTES, SecretKind, scan_secrets};

    #[test]
    fn scan_secrets_scans_overlapping_windows_past_16_mib_without_truncation() {
        let prefix = ["gh", "p_"].concat();
        let boundary_token = format!("{prefix}9kQ4mX7vP2nR8wL5cT1bZ6jH3yF0dS8uE4aM");
        let tail_token = format!("{prefix}7wR3pN9kV5xM2cQ8jL4tB6hY1fD0sU9eK3nP");

        // Place one token straddling the exact 16 MiB window edge and a second token past 16 MiB.
        let mut payload = String::with_capacity(MAX_SCAN_BYTES + 4096);
        let pad_before_boundary = MAX_SCAN_BYTES - 12;
        payload.extend(std::iter::repeat_n(' ', pad_before_boundary));
        payload.push_str(&boundary_token);
        payload.extend(std::iter::repeat_n(' ', 2048));
        payload.push_str(&tail_token);
        payload.push('\n');

        let findings = scan_secrets(&payload);
        let gh_hits = findings
            .iter()
            .filter(|f| f.kind == SecretKind::GitHubToken && f.blocks_ingestion())
            .count();
        assert_eq!(
            gh_hits, 2,
            "both boundary-straddling and post-16MiB tokens must be detected without truncation: {findings:?}"
        );
    }
}
