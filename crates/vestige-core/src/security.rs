//! Local non-retentive secret-detection primitives for memory ingestion.

use std::fmt;

#[path = "security/prefix.rs"]
mod prefix;
#[path = "security/structured.rs"]
mod structured;
use prefix::{
    bounded_range_prefixed_runs, exact_prefixed_runs, is_alphanumeric,
    is_alphanumeric_or_underscore, is_aws_key_char, is_base64_payload_char,
    is_embedded_in_base64_blob, is_ident_boundary_char, is_labelled_unquoted_char,
    is_secret_value_char, is_urlsafe_key_char, min_prefixed_runs, passes_token_secret_quality,
    push_finding, slack_token_runs,
};
pub use structured::*;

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
