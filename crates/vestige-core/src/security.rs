//! Local secret-detection primitives for memory ingestion.
//!
//! Vestige is often handed transcripts, incident notes, and configuration
//! snippets.  Those are useful memories, but they are also a common route for
//! credentials to enter a long-lived local store.  This module deliberately
//! keeps detection local, dependency-free, and non-retentive: callers receive
//! a credential class and a short BLAKE3 fingerprint, never the matched value.

use std::fmt;

/// Controls whether a caller deliberately permits a detected credential to be
/// stored. The default is always [`SecretPolicy::Reject`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SecretPolicy {
    /// Refuse provider-specific credential shapes before any write side effect.
    #[default]
    Reject,
    /// Allow storage only when the immediate caller made an explicit choice.
    AllowExplicitly,
}

/// The confidence attached to a possible credential finding.
///
/// Only [`SecretConfidence::Blocking`] findings reject a write by default.
/// Entropy-only findings are returned by audits for human review, but are not
/// safe enough to reject automatically (UUIDs, hashes, and model identifiers
/// often look random too).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SecretConfidence {
    /// A provider-specific credential shape with a low false-positive rate.
    Blocking,
    /// A suspicious value that needs review but must not block ordinary data.
    Review,
}

impl fmt::Display for SecretConfidence {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Blocking => write!(f, "blocking"),
            Self::Review => write!(f, "review"),
        }
    }
}

/// A provider-specific or audit-only secret classification.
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
    /// Stable, human-readable name suitable for safe user-facing errors.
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

/// A safe description of a detected credential.
///
/// The matched value is intentionally not stored here, so propagating or
/// logging a finding cannot leak the credential it describes.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SecretFinding {
    pub kind: SecretKind,
    pub confidence: SecretConfidence,
    pub fingerprint: String,
}

impl SecretFinding {
    /// Whether this finding rejects a normal write.
    pub fn blocks_ingestion(&self) -> bool {
        self.confidence == SecretConfidence::Blocking
    }
}

impl fmt::Display for SecretFinding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ({})", self.kind, self.fingerprint)
    }
}

/// Scan content for known credential shapes and audit-only suspicious values.
///
/// This intentionally avoids returning matched strings.  Provider-specific
/// matches are blocking; the high-entropy fallback is review-only.
pub fn scan_secrets(content: &str) -> Vec<SecretFinding> {
    let mut findings = Vec::new();
    // Work budget: the scan is linear per pattern, so a pathological blob is
    // bounded at MAX_SCAN_BYTES (far above any ingest cap) and the tail is
    // reported instead of silently skipped. Findings are also deduplicated by
    // fingerprint, and capped per kind (see `push_finding`), so a blob that
    // repeats one token a million times costs one entry, not a million.
    let content = if content.len() > MAX_SCAN_BYTES {
        let mut end = MAX_SCAN_BYTES;
        while !content.is_char_boundary(end) {
            end -= 1;
        }
        tracing::warn!(
            bytes = content.len(),
            scanned = end,
            "Secret scan truncated to its byte budget; the tail was not scanned"
        );
        &content[..end]
    } else {
        content
    };

    // Google API keys are `AIza` followed by 35 URL-safe base64 characters.
    for value in exact_prefixed_runs(content, "AIza", 35, is_urlsafe_key_char) {
        push_finding(
            &mut findings,
            SecretKind::GoogleApiKey,
            SecretConfidence::Blocking,
            value,
        );
    }

    // GitHub publishes stable token formats: classic tokens have 36 characters
    // after their prefix and fine-grained tokens have 82. Exact shapes plus
    // delimiters avoid treating documentation or identifier-like prose as a
    // credential.
    for prefix in ["ghp_", "gho_", "ghu_", "ghs_", "ghr_"] {
        for value in exact_prefixed_runs(content, prefix, 36, is_alphanumeric) {
            push_finding(
                &mut findings,
                SecretKind::GitHubToken,
                SecretConfidence::Blocking,
                value,
            );
        }
    }
    for value in exact_prefixed_runs(content, "github_pat_", 82, is_alphanumeric_or_underscore) {
        push_finding(
            &mut findings,
            SecretKind::GitHubToken,
            SecretConfidence::Blocking,
            value,
        );
    }

    // AKIA is the long-lived IAM key prefix; ASIA is the temporary STS form.
    for prefix in ["AKIA", "ASIA", "ABIA", "ACCA", "A3T"] {
        for value in exact_prefixed_runs(content, prefix, 20 - prefix.len(), is_aws_key_char) {
            push_finding(
                &mut findings,
                SecretKind::AwsAccessKeyId,
                SecretConfidence::Blocking,
                value,
            );
        }
    }

    for value in slack_token_runs(content) {
        push_finding(
            &mut findings,
            SecretKind::SlackToken,
            SecretConfidence::Blocking,
            value,
        );
    }

    for value in pem_private_key_runs(content) {
        push_finding(
            &mut findings,
            SecretKind::PemPrivateKey,
            SecretConfidence::Blocking,
            value,
        );
    }

    // Azure AD client secrets use the distinctive `...<digit>Q~...` shape.
    // The documented/observed form has three URL-safe characters, a digit,
    // and then 31–34 more characters after `Q~`. This catches the reported
    // secret even when it was copied into an unlabelled transcript.
    for value in azure_client_secret_runs(content) {
        push_finding(
            &mut findings,
            SecretKind::AzureClientSecret,
            SecretConfidence::Blocking,
            value,
        );
    }

    // Anthropic keys are `sk-ant-` plus a long URL-safe run. A real key mixes
    // lower case, upper case and digits, which a kebab-case slug that happens
    // to start with `sk-ant-` does not.
    for value in min_prefixed_runs(content, "sk-ant-", 40, is_urlsafe_key_char) {
        push_finding(
            &mut findings,
            SecretKind::AnthropicApiKey,
            SecretConfidence::Blocking,
            value,
        );
    }

    // OpenAI project and service-account keys carry a named prefix. The
    // legacy form is `sk-` plus exactly 48 alphanumerics.
    for prefix in ["sk-proj-", "sk-svcacct-", "sk-admin-"] {
        for value in min_prefixed_runs(content, prefix, 40, is_urlsafe_key_char) {
            push_finding(
                &mut findings,
                SecretKind::OpenAiApiKey,
                SecretConfidence::Blocking,
                value,
            );
        }
    }
    for value in exact_prefixed_runs(content, "sk-", 48, is_alphanumeric) {
        if has_mixed_classes(value) {
            push_finding(
                &mut findings,
                SecretKind::OpenAiApiKey,
                SecretConfidence::Blocking,
                value,
            );
        }
    }

    // Stripe live secret and restricted keys. Test-mode keys (`sk_test_`) are
    // meant to be shared in fixtures and are not blocked.
    for prefix in ["sk_live_", "rk_live_"] {
        for value in min_prefixed_runs(content, prefix, 24, is_alphanumeric) {
            push_finding(
                &mut findings,
                SecretKind::StripeLiveKey,
                SecretConfidence::Blocking,
                value,
            );
        }
    }

    scan_labelled_secret_values(content, &mut findings);
    findings
}

/// Largest content the secret scanner will walk (16 MiB). Ingest paths cap
/// content far below this; the budget only bounds a runaway caller.
pub const MAX_SCAN_BYTES: usize = 16 * 1024 * 1024;

/// Most distinct findings kept per secret kind. One is enough to block a
/// write; the cap keeps a blob of thousands of tokens from growing the report.
pub const MAX_FINDINGS_PER_KIND: usize = 64;

fn push_finding(
    findings: &mut Vec<SecretFinding>,
    kind: SecretKind,
    confidence: SecretConfidence,
    value: &str,
) {
    if findings.iter().filter(|f| f.kind == kind).count() >= MAX_FINDINGS_PER_KIND {
        return;
    }
    let digest = blake3::hash(value.as_bytes()).to_hex().to_string();
    let finding = SecretFinding {
        kind,
        confidence,
        // 128 bits is enough to correlate local audit hits without making
        // ordinary report output a feasible secret-recovery oracle.
        fingerprint: format!("blake3:{}", &digest[..32]),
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
            // `then`, not `then_some`: the slice must not be built before the
            // bounds check, or a prefix near the end of the text panics.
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

/// `prefix` followed by a run of at least `min_len` allowed characters that
/// mixes lower case, upper case and digits. The run is taken to its end, so
/// the fingerprint covers the whole token. A prefix that continues an
/// identifier (`risk-ant-...`, `task_live_...`) is not a token start.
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
            if run.len() >= min_len && has_mixed_classes(run) {
                content.get(start..end)
            } else {
                None
            }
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
        if start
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
            && s1.bytes().all(|byte| byte.is_ascii_digit())
            && s2.len() >= 6
            && s2.bytes().all(|byte| byte.is_ascii_digit())
            && segs.any(|segment| segment.len() >= 16 && segment.bytes().all(is_alphanumeric));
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
            let end = tail.find(footer).map_or(
                start + header.len(),
                |offset| start + header.len() + offset + footer.len(),
            );
            if let Some(pem) = content.get(start..end) {
                values.push(pem);
            }
        }
    }
    values
}

fn is_secret_value_char(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'~' | b'.' | b'_' | b'-')
}

fn azure_client_secret_runs(content: &str) -> Vec<&str> {
    let bytes = content.as_bytes();
    let mut values = Vec::new();

    for (marker_start, _) in content.match_indices("Q~") {
        // `abc8Q~...`: three allowed characters and a digit precede `Q~`.
        let Some(start) = marker_start.checked_sub(4) else {
            continue;
        };
        if !content.is_char_boundary(start)
            || !bytes
                .get(start..marker_start)
                .is_some_and(|s| s.iter().take(3).all(|byte| is_secret_value_char(*byte)))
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
    let mut lower = false;
    let mut upper = false;
    let mut digit = false;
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
        .filter(|count| *count > 0)
        .map(|count| {
            let probability = f64::from(u32::try_from(count).unwrap_or(u32::MAX)) / len;
            -probability * probability.log2()
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_known_provider_credentials_without_retaining_them() {
        let github = format!("ghp_{}", "A".repeat(36));
        let google = format!("AIza{}", "A".repeat(35));
        let content = format!("github={github}\ngoogle={google}");

        let findings = scan_secrets(&content);
        assert_eq!(findings.len(), 2);
        assert!(findings.iter().all(SecretFinding::blocks_ingestion));
        assert!(
            findings
                .iter()
                .all(|finding| !format!("{finding:?}").contains(&github))
        );
        assert!(
            findings
                .iter()
                .any(|finding| finding.kind == SecretKind::GitHubToken)
        );
        assert!(
            findings
                .iter()
                .any(|finding| finding.kind == SecretKind::GoogleApiKey)
        );
    }

    #[test]
    fn classifies_labelled_high_entropy_values_for_review_only() {
        let value = "abCDeFgHiJkLmNoPqRsTuVwXyZ0123456789";
        let findings = scan_secrets(&format!("client_secret: {value}"));

        assert!(
            findings
                .iter()
                .any(|finding| finding.kind == SecretKind::HighEntropyCandidate)
        );
        assert!(findings.iter().all(|finding| !finding.blocks_ingestion()));
    }

    #[test]
    fn finds_unlabelled_azure_client_secret_shape() {
        let azure = format!("abc8Q~{}", "a".repeat(31));
        let findings = scan_secrets(&format!("copied credential: {azure}"));

        assert!(findings.iter().any(|finding| {
            finding.kind == SecretKind::AzureClientSecret && finding.blocks_ingestion()
        }));
        assert!(
            findings
                .iter()
                .all(|finding| !format!("{finding:?}").contains(&azure))
        );
    }

    #[test]
    fn requires_exact_structured_provider_shapes() {
        let github_lookalike = format!("github_pat_{}", "a".repeat(50));
        let slack_lookalike = format!("xoxb-{}", "a".repeat(24));
        let github = format!("ghp_{}", "A".repeat(36));
        let slack = format!("xoxb-123456-654321-{}", "a".repeat(24));
        let findings = scan_secrets(&format!(
            "examples: {github_lookalike} {slack_lookalike}; active: {github} {slack}"
        ));

        assert_eq!(
            findings
                .iter()
                .filter(|finding| finding.kind == SecretKind::GitHubToken)
                .count(),
            1
        );
        assert!(
            findings
                .iter()
                .any(|finding| finding.kind == SecretKind::SlackToken)
        );
    }

    #[test]
    fn finds_model_provider_and_stripe_live_keys() {
        // Obviously fake bodies: a repeated three-character pattern.
        let body = "aB3".repeat(32);
        let anthropic = format!("sk-ant-api03-{body}");
        let openai_project = format!("sk-proj-{body}");
        let openai_legacy = format!("sk-{}", "aB3".repeat(16));
        let stripe = format!("sk_live_{}", "aB3".repeat(10));
        let content = format!(
            "ANTHROPIC_API_KEY={anthropic}\nOPENAI_API_KEY={openai_project}\nold: {openai_legacy}\nstripe: \"{stripe}\""
        );

        let findings = scan_secrets(&content);
        let count = |kind| findings.iter().filter(|f| f.kind == kind).count();
        assert_eq!(count(SecretKind::AnthropicApiKey), 1, "{findings:?}");
        assert_eq!(count(SecretKind::OpenAiApiKey), 2, "{findings:?}");
        assert_eq!(count(SecretKind::StripeLiveKey), 1, "{findings:?}");
        assert!(
            findings
                .iter()
                .filter(|f| f.kind != SecretKind::HighEntropyCandidate)
                .all(SecretFinding::blocks_ingestion)
        );
        for token in [&anthropic, &openai_project, &openai_legacy, &stripe] {
            assert!(!format!("{findings:?}").contains(token.as_str()));
        }
    }

    #[test]
    fn model_provider_lookalikes_are_not_blocked() {
        let findings = scan_secrets(concat!(
            "slug: sk-ant-colony-optimization-for-vehicle-routing-problems-in-large-graphs\n",
            "word: risk-ant-aB3aB3aB3aB3aB3aB3aB3aB3aB3aB3aB3aB3aB3aB3aB3aB3\n",
            "short: sk-ant-aB3 and sk-proj-aB3aB3\n",
            "test mode: sk_test_aB3aB3aB3aB3aB3aB3aB3aB3aB3aB3\n",
            "prose: set sk-proj- keys in the vault, never in a memory\n",
            "flat: sk-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n",
        ));
        assert!(
            findings.iter().all(|finding| !finding.blocks_ingestion()),
            "{findings:?}"
        );
    }

    #[test]
    fn a_prefix_near_the_end_of_the_text_never_panics() {
        // Every exact-length prefix, with fewer bytes after it than the shape
        // needs. Before the fix the slice was built before the bounds check.
        for tail in [
            "sk-",
            "ghp_",
            "AIza",
            "AKIA",
            "github_pat_",
            "sk-abc",
            "task sk-",
            "desk-",
        ] {
            let findings = scan_secrets(&format!("note ends with {tail}"));
            assert!(
                findings.iter().all(|f| !f.blocks_ingestion()),
                "{tail}: {findings:?}"
            );
            let findings = scan_secrets(tail);
            assert!(
                findings.iter().all(|f| !f.blocks_ingestion()),
                "{tail}: {findings:?}"
            );
        }
    }

    #[test]
    fn generic_labelled_tilde_text_is_review_only() {
        let findings = scan_secrets("password rotation note: only~a~placeholder~value");
        assert!(findings.iter().all(|finding| !finding.blocks_ingestion()));
    }

    #[test]
    fn pem_fingerprints_cover_key_material_not_only_the_header() {
        let first = scan_secrets("-----BEGIN PRIVATE KEY-----\nAAAA\n-----END PRIVATE KEY-----");
        let second = scan_secrets("-----BEGIN PRIVATE KEY-----\nBBBB\n-----END PRIVATE KEY-----");
        assert_eq!(first.len(), 1);
        assert_eq!(second.len(), 1);
        assert_ne!(first[0].fingerprint, second[0].fingerprint);
        assert_eq!(first[0].fingerprint.len(), "blake3:".len() + 32);
    }

    #[test]
    fn ordinary_configuration_text_is_not_flagged() {
        let findings = scan_secrets(
            "Set OPENAI_API_KEY in the shell and rotate credentials outside the repository.",
        );
        assert!(findings.is_empty());
    }
}

#[cfg(test)]
mod scan_budget {
    use super::{MAX_FINDINGS_PER_KIND, MAX_SCAN_BYTES, SecretKind, scan_secrets};

    #[test]
    fn findings_are_capped_per_kind() {
        // 500 distinct GitHub tokens in one blob: the report keeps at most the cap.
        let mut blob = String::new();
        for i in 0..500 {
            blob.push_str(&format!("ghp_{:036} ", i));
        }
        let findings = scan_secrets(&blob);
        let github = findings
            .iter()
            .filter(|f| f.kind == SecretKind::GitHubToken)
            .count();
        assert!(github > 0, "tokens must still be detected");
        assert!(
            github <= MAX_FINDINGS_PER_KIND,
            "{github} findings exceed the per-kind cap"
        );
    }

    #[test]
    fn oversized_content_is_scanned_up_to_the_budget_and_never_panics() {
        // A token before the budget is found; the scan does not panic on a
        // multibyte boundary at the cut.
        let mut blob = String::from("ghp_");
        blob.push_str(&"a".repeat(36));
        blob.push(' ');
        blob.push_str(&"é".repeat(MAX_SCAN_BYTES / 2 + 8));
        let findings = scan_secrets(&blob);
        assert!(
            findings.iter().any(|f| f.kind == SecretKind::GitHubToken),
            "token before the budget must be reported"
        );
    }
}
