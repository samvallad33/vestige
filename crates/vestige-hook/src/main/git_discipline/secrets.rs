use super::{SECRET_MIN_ENTROPY_Q16, is_ident_byte, shannon_entropy_q16};

pub(super) fn is_placeholder_cred(s: &str) -> bool {
    let low = s.to_ascii_lowercase();
    matches!(
        low.as_str(),
        "user"
            | "username"
            | "pass"
            | "password"
            | "pwd"
            | "token"
            | "secret"
            | "changeme"
            | "placeholder"
            | "redacted"
    ) || low.starts_with('<')
        || low.starts_with('$')
        || low.starts_with('{')
        || low.starts_with("your_")
        || low.chars().all(|c| c == '*' || c == 'x')
}

pub(super) fn contains_url_basic_auth(text: &str) -> bool {
    let low = text.to_ascii_lowercase();
    for scheme in ["https://", "http://"] {
        for (pos, _) in low.match_indices(scheme) {
            let rest = text.get(pos + scheme.len()..).unwrap_or("");
            let auth_end = rest
                .find(|c: char| matches!(c, '/' | '?' | '#') || c.is_ascii_whitespace())
                .unwrap_or(rest.len());
            let authority = rest.get(..auth_end).unwrap_or("");
            let Some((creds, host_port)) = authority.rsplit_once('@') else {
                continue;
            };
            let host = host_port
                .split(':')
                .next()
                .unwrap_or(host_port)
                .to_ascii_lowercase();
            if matches!(
                host.as_str(),
                "" | "localhost" | "127.0.0.1" | "0.0.0.0" | "example.com" | "example.org"
            ) || host_port.starts_with("[::1]")
            {
                continue;
            }
            if let Some((user, pass)) = creds.split_once(':')
                && !user.is_empty()
                && !pass.is_empty()
                && !(is_placeholder_cred(user) && is_placeholder_cred(pass))
                && !is_placeholder_cred(pass)
            {
                return true;
            }
        }
    }
    false
}

pub(crate) fn contains_extended_secret(text: &str) -> Option<&'static str> {
    let bytes = text.as_bytes();
    for (pos, _) in text.match_indices("AIza") {
        if pos > 0 && bytes.get(pos - 1).copied().is_some_and(is_ident_byte) {
            continue;
        }
        let rest = text.get(pos + 4..).unwrap_or("");
        let body_len = rest
            .bytes()
            .take_while(|b| b.is_ascii_alphanumeric() || matches!(*b, b'_' | b'-'))
            .count();
        let end = pos + 4 + body_len;
        if body_len == 35
            && !bytes.get(end).copied().is_some_and(is_ident_byte)
            && let Some(full) = text.get(pos..end)
            && shannon_entropy_q16(full.as_bytes()) >= SECRET_MIN_ENTROPY_Q16
        {
            return Some("GoogleApiKey");
        }
    }
    for (marker, kind, min_body) in [
        ("sk_live_", "StripeLiveKey", 20usize),
        ("rk_live_", "StripeRestrictedKey", 20),
        ("gho_", "GitHubOAuthToken", 24),
        ("ghu_", "GitHubUserToken", 24),
        ("ghs_", "GitHubServerToken", 24),
        ("ghr_", "GitHubRefreshToken", 24),
        ("xoxp-", "SlackUserToken", 20),
        ("npm_", "NpmToken", 24),
        ("sbp_", "SupabaseToken", 24),
        ("sb_secret_", "SupabaseSecretKey", 20),
        ("FlyV1", "FlyIoToken", 20),
    ] {
        for (pos, _) in text.match_indices(marker) {
            if pos > 0
                && bytes
                    .get(pos - 1)
                    .copied()
                    .is_some_and(|b| is_ident_byte(b) || b == b'-')
            {
                continue;
            }
            let start = pos + marker.len();
            let rest = text.get(start..).unwrap_or("");
            let body_len = rest
                .bytes()
                .take_while(|b| b.is_ascii_alphanumeric() || matches!(*b, b'_' | b'-'))
                .count();
            if body_len < min_body {
                continue;
            }
            if let Some(full) = text.get(pos..start + body_len)
                && shannon_entropy_q16(full.as_bytes()) >= SECRET_MIN_ENTROPY_Q16
            {
                return Some(kind);
            }
        }
    }
    if contains_url_basic_auth(text) {
        return Some("UrlBasicAuth");
    }
    None
}
