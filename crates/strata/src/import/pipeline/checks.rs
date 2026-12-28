//! Secret scanning, vector stripping, deterministic ID derivation, and chunk splitting.

use std::collections::BTreeSet;

use serde_json::Value;

use super::types::{SecretFinding, VectorAuditStub};

pub(super) const MAX_TEXT_BYTES: usize = 2 * 1024 * 1024;
const MIN_SECRET_ENTROPY_BITS: f64 = 3.8;
const MIN_VECTOR_VALUES_LEN: usize = 8;

const fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

const fn is_sk_token_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
}

fn shannon_entropy_bits(bytes: &[u8]) -> f64 {
    let Ok(len_u32) = u32::try_from(bytes.len()) else {
        return 0.0;
    };
    if len_u32 == 0 {
        return 0.0;
    }
    let mut counts = [0_u32; 256];
    for &b in bytes {
        if let Some(slot) = counts.get_mut(usize::from(b)) {
            *slot = slot.saturating_add(1);
        }
    }
    let total = f64::from(len_u32);
    let mut entropy = 0.0_f64;
    for &count in &counts {
        if count > 0 {
            let p = f64::from(count) / total;
            entropy -= p * p.log2();
        }
    }
    entropy
}

pub(super) fn scan_text_secrets(source_id: &str, text: &str) -> Vec<SecretFinding> {
    let mut patterns = BTreeSet::new();
    let bytes = text.as_bytes();

    if text.contains("-----BEGIN PRIVATE KEY-----") {
        patterns.insert("private_key_pem");
    }
    if text.contains("-----BEGIN RSA PRIVATE KEY-----") {
        patterns.insert("rsa_private_key_pem");
    }

    let mut idx = 0_usize;
    while idx < bytes.len() {
        let prev_is_ident = idx > 0 && bytes.get(idx - 1).is_some_and(|&b| is_ident_byte(b));
        if !prev_is_ident && let Some(tail) = bytes.get(idx..) {
            if tail.starts_with(b"sk-") {
                let is_proj = tail.starts_with(b"sk-proj-");
                let token_body = tail.get(3..).unwrap_or(&[]);
                let token_len = token_body
                    .iter()
                    .take_while(|&&b| is_sk_token_byte(b))
                    .count();
                if let Some(secret_tail) = token_body.get(..token_len)
                    && secret_tail.len() >= 24
                    && shannon_entropy_bits(secret_tail) >= MIN_SECRET_ENTROPY_BITS
                {
                    patterns.insert(if is_proj {
                        "openai_api_key"
                    } else {
                        "openai_legacy_key"
                    });
                }
                idx = idx.saturating_add(3 + token_len);
                continue;
            }
            if tail.starts_with(b"AKIA") || tail.starts_with(b"ASIA") {
                let token_len = tail.iter().take_while(|&&b| is_ident_byte(b)).count();
                if let Some(aws_tok) = tail.get(..token_len)
                    && aws_tok.len() == 20
                    && aws_tok
                        .iter()
                        .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
                    && !aws_tok.ends_with(b"EXAMPLE")
                {
                    patterns.insert("aws_access_key");
                }
                idx = idx.saturating_add(token_len.max(4));
                continue;
            }
            if tail.starts_with(b"ghp_") {
                let body = tail.get(4..).unwrap_or(&[]);
                let token_len = body.iter().take_while(|&&b| is_ident_byte(b)).count();
                if let Some(pat_tail) = body.get(..token_len)
                    && pat_tail.len() >= 24
                    && shannon_entropy_bits(pat_tail) >= MIN_SECRET_ENTROPY_BITS
                {
                    patterns.insert("github_pat");
                }
                idx = idx.saturating_add(4 + token_len);
                continue;
            }
        }
        idx += 1;
    }

    patterns
        .into_iter()
        .map(|pattern| SecretFinding {
            source_id: source_id.to_string(),
            pattern: pattern.to_string(),
        })
        .collect()
}

fn hash_f32_iter(dims: usize, iter: impl Iterator<Item = f32>) -> VectorAuditStub {
    let mut h = blake3::Hasher::new();
    for f in iter {
        h.update(&f.to_le_bytes());
    }
    VectorAuditStub {
        dims,
        blake3_hex: h.finalize().to_hex().to_string(),
    }
}

pub(super) fn strip_vectors_from_metadata(meta: &Value) -> (Value, Option<VectorAuditStub>) {
    let mut cleaned = meta.clone();
    let mut stub = None;
    if let Some(obj) = cleaned.as_object_mut() {
        for (key, min_len) in [
            ("embedding", 1_usize),
            ("vector", 1_usize),
            ("values", MIN_VECTOR_VALUES_LEN),
            ("embeddings", 1_usize),
        ] {
            let should_strip = obj
                .get(key)
                .and_then(Value::as_array)
                .is_some_and(|arr| arr.len() >= min_len && arr.iter().all(Value::is_number));
            if should_strip
                && let Some(val) = obj.remove(key)
                && let Some(arr) = val.as_array()
            {
                stub = Some(hash_f32_iter(
                    arr.len(),
                    arr.iter().map(|v| {
                        #[allow(
                            clippy::cast_possible_truncation,
                            reason = "vector audit stub intentionally normalizes JSON f64 weights to IEEE-754 f32"
                        )]
                        let f = v.as_f64().unwrap_or(0.0) as f32;
                        f
                    }),
                ));
            }
        }
    }
    (cleaned, stub)
}

pub(super) fn compute_vector_stub(vec: &[f32]) -> VectorAuditStub {
    hash_f32_iter(vec.len(), vec.iter().copied())
}

pub(super) fn deterministic_mem_id(slug: &str, collection: &str, source_id: &str) -> String {
    let mut h = blake3::Hasher::new();
    for part in [
        b"strata-import-v1:".as_slice(),
        slug.as_bytes(),
        b":",
        collection.as_bytes(),
        b":",
        source_id.as_bytes(),
    ] {
        h.update(part);
    }
    let hex = h.finalize().to_hex();
    format!("mem-{}", hex.as_str().get(..16).unwrap_or(""))
}

pub(super) fn split_oversized_text(text: &str) -> Vec<String> {
    if text.len() <= MAX_TEXT_BYTES {
        return vec![text.to_string()];
    }
    let mut chunks = Vec::new();
    let mut start = 0_usize;
    while start < text.len() {
        let remaining = text.len() - start;
        if remaining <= MAX_TEXT_BYTES {
            if let Some(tail) = text.get(start..) {
                chunks.push(tail.to_string());
            }
            break;
        }
        let mut end = start + MAX_TEXT_BYTES;
        while end > start && !text.is_char_boundary(end) {
            end -= 1;
        }
        if let Some(window) = text.get(start..end)
            && let Some(nl_pos) = window.rfind('\n')
            && nl_pos > 0
        {
            end = start + nl_pos + 1;
        }
        if end == start {
            break;
        }
        if let Some(piece) = text.get(start..end) {
            chunks.push(piece.to_string());
        }
        start = end;
    }
    chunks
}
