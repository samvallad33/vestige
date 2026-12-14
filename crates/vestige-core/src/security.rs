//! Local non-retentive secret-detection primitives for memory ingestion.

use std::fmt;

/// Largest content the secret scanner will walk (16 MiB).
pub const MAX_SCAN_BYTES: usize = 16 * 1024 * 1024;
/// Maximum distinct findings kept per [`SecretKind`].
pub const MAX_FINDINGS_PER_KIND: usize = 64;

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
pub fn scan_secrets(content: &str) -> Vec<SecretFinding> {
    let mut findings = Vec::new();
    let content = if content.len() > MAX_SCAN_BYTES {
        let end = content.floor_char_boundary(MAX_SCAN_BYTES);
        tracing::warn!(
            bytes = content.len(),
            scanned = end,
            "Secret scan truncated to its byte budget; the tail was not scanned"
        );
        content.get(..end).unwrap_or(content)
    } else {
        content
    };

    let mut add_blocking = |kind: SecretKind, matches: Vec<&str>| {
        for value in matches {
            push_finding(&mut findings, kind, SecretConfidence::Blocking, value);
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

    scan_labelled_secret_values(content, &mut findings);
    findings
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
            let end = start + prefix.len() + suffix_len;
            (end <= bytes.len()
                && start
                    .checked_sub(1)
                    .and_then(|idx| bytes.get(idx))
                    .is_none_or(|&b| !allowed(b))
                && bytes
                    .get(start + prefix.len()..end)
                    .is_some_and(|slice| slice.iter().all(|&byte| allowed(byte)))
                && bytes.get(end).is_none_or(|&b| !allowed(b)))
            .then(|| content.get(start..end))
            .flatten()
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
            if start
                .checked_sub(1)
                .and_then(|idx| bytes.get(idx))
                .is_some_and(|&b| is_urlsafe_key_char(b))
            {
                return None;
            }
            let body = start + prefix.len();
            let mut end = body;
            while bytes.get(end).is_some_and(|&b| allowed(b)) {
                end += 1;
            }
            let run = content.get(body..end)?;
            (run.len() >= min_len && has_mixed_classes(run))
                .then(|| content.get(start..end))
                .flatten()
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
            || start
                .checked_sub(1)
                .and_then(|idx| bytes.get(idx))
                .is_some_and(|&b| is_slack_token_char(b))
        {
            continue;
        }
        let mut end = start + 5;
        while bytes.get(end).is_some_and(|&b| is_slack_token_char(b)) {
            end += 1;
        }
        let Some(value) = content.get(start..end) else {
            continue;
        };
        let mut segs = value.split('-');
        let _prefix = segs.next();
        let s1 = segs.next().unwrap_or("");
        let s2 = segs.next().unwrap_or("");
        let structured = s1.len() >= 6
            && s1.bytes().all(|b| b.is_ascii_digit())
            && s2.len() >= 6
            && s2.bytes().all(|b| b.is_ascii_digit())
            && segs.any(|seg| seg.len() >= 16 && seg.bytes().all(is_alphanumeric));
        if structured && bytes.get(end).is_none_or(|&b| !is_slack_token_char(b)) {
            values.push(value);
        }
    }
    values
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
            let Some(tail) = content.get(start + header.len()..) else {
                continue;
            };
            let end = tail.find(footer).map_or(start + header.len(), |offset| {
                start + header.len() + offset + footer.len()
            });
            if let Some(pem) = content.get(start..end) {
                values.push(pem);
            }
        }
    }
    values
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
                .is_some_and(u8::is_ascii_digit)
        {
            continue;
        }
        let mut end = marker_start + 2;
        while bytes.get(end).is_some_and(|&b| is_secret_value_char(b)) {
            end += 1;
        }
        let Some(value) = content.get(start..end) else {
            continue;
        };
        if (37..=40).contains(&value.len())
            && start
                .checked_sub(1)
                .and_then(|idx| bytes.get(idx))
                .is_none_or(|&b| !is_secret_value_char(b))
            && bytes.get(end).is_none_or(|&b| !is_secret_value_char(b))
        {
            values.push(value);
        }
    }
    values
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
        b"password",
    ];
    let bytes = content.as_bytes();
    if bytes.len() < 38 {
        return;
    }
    for label in LABELS {
        let n = label.len();
        let Some(&first_lo) = label.first() else {
            continue;
        };
        if bytes.len() < n {
            continue;
        }
        let first_hi = first_lo.to_ascii_uppercase();
        let mut offset = 0;
        while let Some(window) = bytes.get(offset..offset + n) {
            if window
                .first()
                .is_some_and(|&b| b == first_lo || b == first_hi)
                && window.eq_ignore_ascii_case(label)
            {
                let label_end = offset + n;
                let mut start = label_end;
                while bytes.get(start).is_some_and(|&b| !is_secret_value_char(b)) {
                    start += 1;
                }
                let mut end = start;
                while bytes.get(end).is_some_and(|&b| is_secret_value_char(b)) {
                    end += 1;
                }
                if let Some(value) = content.get(start..end)
                    && value.len() >= 32
                    && has_mixed_classes(value)
                    && shannon_entropy(value) >= 3.5
                {
                    push_finding(
                        findings,
                        SecretKind::HighEntropyCandidate,
                        SecretConfidence::Review,
                        value,
                    );
                }
                offset = label_end;
            } else {
                offset += 1;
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

fn shannon_entropy(value: &str) -> f64 {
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
