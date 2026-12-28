//! Normalization, surface tokenization, typed slots, and speaker nickname index.

use crate::retrieval::*;

#[path = "normalize/speakers.rs"]
mod speakers;
pub(in crate::retrieval) use speakers::*;

pub(in crate::retrieval) fn stem_term(s: &str) -> String {
    format!("\u{1}stem:{s}")
}

/// Object tokens of a personal constraint.
pub(in crate::retrieval) fn typed_slot_tokens(text: &str) -> Vec<(String, String)> {
    // URI schemes are protocol structure, not a topical vocabulary.
    const SKIP_KEYS: &[&str] = &["http", "https", "mailto", "file"];
    let mut out = Vec::new();
    for line in text.lines() {
        let trimmed_line = line.trim();
        if trimmed_line.starts_with('[') || trimmed_line.starts_with("```") {
            continue;
        }
        // Check structured `Key: Value` at line/clause head (up to 2 words for key, 1-2 words for value).
        if let Some((lhs, rhs)) = trimmed_line.split_once(':') {
            let key_words: Vec<&str> = lhs.split_whitespace().collect();
            if (1..=2).contains(&key_words.len())
                && key_words.iter().all(|w| {
                    w.len() >= 2
                        && w.chars()
                            .all(|c| c.is_ascii_alphabetic() || c == '_' || c == '-')
                })
            {
                let norm_key = key_words.join("_").to_lowercase();
                if !SKIP_KEYS.contains(&norm_key.as_str()) {
                    for val in rhs
                        .split(|c: char| {
                            !c.is_ascii_alphanumeric() && c != '_' && c != '-' && c != '$'
                        })
                        .filter(|w| !w.is_empty())
                        .take(2)
                    {
                        let clean_val = val.trim_matches('$').to_lowercase();
                        if clean_val.len() >= 2 && !stopwords().contains(clean_val.as_str()) {
                            out.push((norm_key.clone(), clean_val));
                        }
                    }
                }
            }
        }
        // Also check inline `key:value` tokens without spaces.
        for raw in trimmed_line.split_whitespace() {
            let tok = raw.trim_matches(|c: char| {
                !c.is_ascii_alphanumeric() && c != ':' && c != '_' && c != '-'
            });
            let Some((key, value)) = tok.split_once(':') else {
                continue;
            };
            let kl = key.to_lowercase();
            if kl.len() >= 2
                && kl.chars().all(|c| c.is_ascii_alphabetic())
                && !SKIP_KEYS.contains(&kl.as_str())
                && !value.is_empty()
                && value
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
            {
                out.push((kl, value.to_lowercase()));
            }
        }
    }
    out
}

/// Pure byte-exact technical handle extractor for Retroactive Salience Backfill (RSB): URLs, emails, commit SHAs (7..=40 hex with >=1 alpha + >=1 digit), issue refs (`PROJ-123`), version tags (`v1.2.3`), and file paths (`dir/file.ext`).
/// Standard numeric-encoding, hash, crypto, and RFC/ISO/IEEE specification prefixes that MUST NOT
/// be misclassified as cross-repo Jira/Linear `IssueRef` identifiers (`FP-67`).
fn is_non_issue_spec_prefix(proj: &str) -> bool {
    matches!(
        proj,
        "SHA"
            | "UTF"
            | "AES"
            | "RSA"
            | "ED"
            | "ECDSA"
            | "HMAC"
            | "PBKDF"
            | "ARGON"
            | "BLAKE"
            | "CRC"
            | "MD"
            | "DES"
            | "TLS"
            | "SSL"
            | "HTTP"
            | "RFC"
            | "ISO"
            | "IEC"
            | "IEEE"
            | "FIPS"
            | "NIST"
            | "ANSI"
            | "ASCII"
            | "PKCS"
            | "ASN"
            | "IPV"
            | "FSRS"
            | "SIMD"
            | "AVX"
            | "SSE"
            | "WASM"
            | "GCC"
            | "LLVM"
            | "JDK"
            | "PEP"
            | "EIP"
            | "BIP"
            | "CVE"
            | "CWE"
    )
}

#[inline]
pub(in crate::retrieval) fn scopes_compatible(a: &str, b: &str) -> bool {
    a.is_empty() || b.is_empty() || a == b
}

pub(in crate::retrieval) fn extract_exact_technical_handles(text: &str) -> Vec<String> {
    extract_exact_technical_handles_scoped(text, "")
}

pub(in crate::retrieval) fn extract_exact_technical_handles_scoped(
    text: &str,
    scope: &str,
) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = DetHashSet::default();
    for raw_tok in text.split_whitespace() {
        let tok = raw_tok.trim_matches(|c: char| {
            matches!(
                c,
                '(' | ')' | '[' | ']' | '{' | '}' | '<' | '>' | ',' | ';' | '"' | '\'' | '`'
            )
        });
        let tok_clean = tok.trim_end_matches('.');
        if tok_clean.len() < 3 {
            continue;
        }
        // 1. URL
        if tok_clean.starts_with("http://") || tok_clean.starts_with("https://") {
            let h = format!("\u{1}h:url:{}", tok_clean.to_lowercase());
            if seen.insert(h.clone()) {
                out.push(h);
            }
            continue;
        }
        // 2. Email
        if let Some((local, dom)) = tok_clean.split_once('@') {
            if !local.is_empty()
                && dom.contains('.')
                && !dom.starts_with('.')
                && !dom.ends_with('.')
                && local
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '%' | '+' | '-'))
                && dom
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-'))
            {
                let h = format!("\u{1}h:email:{}", tok_clean.to_lowercase());
                if seen.insert(h.clone()) {
                    out.push(h);
                }
                continue;
            }
        }
        // 3. IssueRef (`ABC-123`) — exclude encoding/hash/spec prefixes (`SHA-256`, `UTF-8`, `AES-256`, `FSRS-7`, etc.)
        if let Some((proj, num)) = tok_clean.split_once('-') {
            if (2..=10).contains(&proj.len())
                && proj.chars().all(|c| c.is_ascii_uppercase())
                && !is_non_issue_spec_prefix(proj)
                && !num.is_empty()
                && num.len() <= 7
                && num.chars().all(|c| c.is_ascii_digit())
            {
                let h = if scope.is_empty() {
                    format!("\u{1}h:issue:{}", tok_clean.to_lowercase())
                } else {
                    format!("\u{1}h:issue:{scope}:{}", tok_clean.to_lowercase())
                };
                if seen.insert(h.clone()) {
                    out.push(h);
                }
                continue;
            }
        }
        // 4. CommitSha (7..=40 hex with >=1 hex letter and >=1 digit)
        if (7..=40).contains(&tok_clean.len())
            && tok_clean.chars().all(|c| c.is_ascii_hexdigit())
            && tok_clean.chars().any(|c| c.is_ascii_digit())
            && tok_clean
                .chars()
                .any(|c| matches!(c.to_ascii_lowercase(), 'a'..='f'))
        {
            let h = format!(
                "\u{1}h:sha:{}",
                &tok_clean.to_lowercase()[..7.min(tok_clean.len())]
            );
            if seen.insert(h.clone()) {
                out.push(h);
            }
            continue;
        }
        // 5. Version (`v1.2` or `1.2.3`)
        let ver_cand = tok_clean
            .strip_prefix('v')
            .or_else(|| tok_clean.strip_prefix('V'))
            .unwrap_or(tok_clean);
        let ver_parts: Vec<&str> = ver_cand.split('.').collect();
        if ver_parts.len() >= 2
            && (tok_clean.starts_with('v') || tok_clean.starts_with('V') || ver_parts.len() >= 3)
            && ver_parts
                .iter()
                .all(|p| !p.is_empty() && p.len() <= 5 && p.chars().all(|c| c.is_ascii_digit()))
        {
            let h = if scope.is_empty() {
                format!("\u{1}h:ver:{ver_cand}")
            } else {
                format!("\u{1}h:ver:{scope}:{ver_cand}")
            };
            if seen.insert(h.clone()) {
                out.push(h);
            }
            continue;
        }
        // 6. FilePath (`dir/file.ext` or `src\file.rs`)
        let norm_path = tok_clean.replace('\\', "/");
        if norm_path.contains('/')
            && !norm_path.contains("://")
            && norm_path.chars().any(|c| c.is_ascii_alphabetic())
            && norm_path
                .rsplit('/')
                .next()
                .is_some_and(|leaf| leaf.contains('.') && leaf.len() >= 3)
        {
            let h = if scope.is_empty() {
                format!("\u{1}h:path:{}", norm_path.to_lowercase())
            } else {
                format!("\u{1}h:path:{scope}:{}", norm_path.to_lowercase())
            };
            if seen.insert(h.clone()) {
                out.push(h);
            }
        }
    }
    out
}

pub(in crate::retrieval) fn digit_token_set(text: &str) -> DetHashSet<String> {
    raw_tokens(text)
        .into_iter()
        .filter(|w| w.chars().any(|c| c.is_ascii_digit()))
        .collect()
}

pub(in crate::retrieval) fn closed_locative(w: &str) -> bool {
    matches!(
        w,
        "in" | "at" | "to" | "from" | "on" | "into" | "over" | "by"
    )
}

/// Split an ASCII lowercase compound word (`len >= 7`) into two WordNet-attested content words (`left`, `right`) of length >= 3 (e.g.
pub(in crate::retrieval) fn split_wordnet_compound(w: &str) -> Option<(&str, &str)> {
    let bytes = w.as_bytes();
    if bytes.len() < 7 || !bytes.iter().all(|b| b.is_ascii_lowercase()) {
        return None;
    }
    if [
        "ing", "tion", "sion", "ment", "ness", "able", "ible", "less", "ship", "hood", "ward",
        "ical", "ious", "eous", "ally", "ated", "ting", "ized", "ised",
    ]
    .iter()
    .any(|suf| w.ends_with(suf))
    {
        return None;
    }
    let mut best: Option<(&str, &str, usize)> = None;
    for k in 3..=(bytes.len() - 3) {
        let left = &w[..k];
        let right = &w[k..];
        if !crate::retrieval::query::tokens::is_content(left)
            || !crate::retrieval::query::tokens::is_content(right)
        {
            continue;
        }
        if crate::wordnet::senses(left).is_empty() || crate::wordnet::senses(right).is_empty() {
            continue;
        }
        // Prefer balanced splits (larger min(left.len, right.len)).
        let balance = left.len().min(right.len());
        if best.is_none_or(|(_, _, b)| balance > b) {
            best = Some((left, right, balance));
        }
    }
    best.map(|(l, r, _)| (l, r))
}

/// Deterministic English derivational stem normalization (`-tion/-sion/-ment/-ical/-al/-ity/-ness/-ive/-ous`) verified strictly against Princeton WordNet 3.1 (`wordnet::senses`), returning attested base lemmas (e.g.
pub(in crate::retrieval) fn derivational_base_stems(w: &str) -> Vec<String> {
    let bytes = w.as_bytes();
    if bytes.len() < 5 || !bytes.iter().all(|b| b.is_ascii_lowercase()) {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut try_push = |cand: String| {
        if cand.len() >= 4
            && cand != w
            && !crate::wordnet::senses(&cand).is_empty()
            && !out.contains(&cand)
        {
            out.push(cand);
        }
    };
    const SUFFIX_RULES: &[(&str, &[&str])] = &[
        ("ational", &["ation", "ate"]),
        ("ation", &["ate", ""]),
        ("ition", &["ite", ""]),
        ("ption", &["be", "b", "pt"]),
        ("tion", &["te", "t", ""]),
        ("sion", &["de", "d", "se", ""]),
        ("ment", &[""]),
        ("ical", &["ic", "y", ""]),
        ("ally", &["al", ""]),
        ("al", &["", "e"]),
        ("ity", &["", "e"]),
        ("ness", &[""]),
        ("ive", &["", "e"]),
        ("ous", &["", "e", "y"]),
        ("ist", &["", "ism", "e"]),
        ("ery", &["e", "", "t"]),
        ("ry", &["e", ""]),
        ("ing", &["ery"]),
        ("nt", &["n", "nery"]),
        ("scribe", &["scription"]),
    ];
    for &(suf, repls) in SUFFIX_RULES {
        if let Some(base) = w.strip_suffix(suf)
            && base.len() >= 3
        {
            for &rep in repls {
                try_push(format!("{base}{rep}"));
            }
        }
    }
    out
}

/// True when two lowercase ASCII words differ by at most 1 single-character edit (insertion, deletion, substitution, or adjacent transposition), used strictly to rescue OOV query typos (`df == 0`, `len >= 6`, e.g. `educaton <-> education`).
pub(in crate::retrieval) fn ascii_edit_dist_le_1(a: &str, b: &str) -> bool {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    let la = ab.len();
    let lb = bb.len();
    if la.abs_diff(lb) > 1 || la < 5 || lb < 5 {
        return false;
    }
    if la == lb {
        let mut diffs = Vec::new();
        for i in 0..la {
            if ab[i] != bb[i] {
                diffs.push(i);
                if diffs.len() > 2 {
                    return false;
                }
            }
        }
        return diffs.len() == 1
            || (diffs.len() == 2
                && diffs[1] == diffs[0] + 1
                && ab[diffs[0]] == bb[diffs[1]]
                && ab[diffs[1]] == bb[diffs[0]]);
    }
    let (short, long) = if la < lb { (ab, bb) } else { (bb, ab) };
    let (mut i, mut j, mut skipped) = (0usize, 0usize, false);
    while i < short.len() && j < long.len() {
        if short[i] == long[j] {
            i += 1;
            j += 1;
        } else if !skipped {
            skipped = true;
            j += 1;
        } else {
            return false;
        }
    }
    true
}
