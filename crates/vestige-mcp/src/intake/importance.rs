//! Pure, version-pinned linear-v1 importance scoring for the ingest proof path (INGEST V5, Lane C).

use std::collections::BTreeSet;

use serde_json::json;

use super::entities::EntitySpan;

const WEIGHTS_VERSION: &str = "linear-v1";
const W_ENTITY_DENSITY: f64 = 0.25;
const W_ENTROPY_NORM: f64 = 0.20;
const W_LENGTH_BAND: f64 = 0.15;
const W_TYPE_TOKEN_NORM: f64 = 0.15;
const W_TAG_SIGNAL: f64 = 0.15;
const W_UNIQUE_ENTITY: f64 = 0.10;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImportanceFactors {
    pub length_bytes: usize,
    pub entity_count: usize,
    pub unique_entity_count: usize,
    pub tag_count: usize,
    pub entropy_bits_per_byte: f64,
    pub type_token_ratio: f64,
}

fn usize_to_f64(n: usize) -> f64 {
    f64::from(u32::try_from(n).unwrap_or(u32::MAX))
}

fn compute_factors(content: &str, spans: &[EntitySpan], tags: &[String]) -> ImportanceFactors {
    let unique: BTreeSet<(&str, &str)> = spans
        .iter()
        .map(|s| (s.kind.as_str(), s.surface.as_str()))
        .collect();
    ImportanceFactors {
        length_bytes: content.len(),
        entity_count: spans.len(),
        unique_entity_count: unique.len(),
        tag_count: tags.len(),
        entropy_bits_per_byte: shannon_entropy_bits_per_byte(content),
        type_token_ratio: type_token_ratio(content),
    }
}

pub fn score(f: &ImportanceFactors) -> f64 {
    let entity_count_f64 = usize_to_f64(f.entity_count);
    let entity_density = (entity_count_f64 / 16.0).min(1.0);
    let entropy_norm = clamp01((f.entropy_bits_per_byte - 3.0) / 5.0);
    let length_band =
        1.0 - ((usize_to_f64(f.length_bytes.max(1)) / 512.0).ln().abs() / 16f64.ln()).min(1.0);
    let type_token_norm = clamp01(f.type_token_ratio);
    let tag_signal = (usize_to_f64(f.tag_count) / 8.0).min(1.0);
    let unique_entity_ratio = if f.entity_count == 0 {
        0.0
    } else {
        usize_to_f64(f.unique_entity_count) / entity_count_f64
    };
    clamp01(
        W_ENTITY_DENSITY * entity_density
            + W_ENTROPY_NORM * entropy_norm
            + W_LENGTH_BAND * length_band
            + W_TYPE_TOKEN_NORM * type_token_norm
            + W_TAG_SIGNAL * tag_signal
            + W_UNIQUE_ENTITY * unique_entity_ratio,
    )
}

pub fn compute_and_format(
    content: &str,
    spans: &[EntitySpan],
    tags: &[String],
) -> serde_json::Value {
    let f = compute_factors(content, spans, tags);
    json!({
        "score": round3(score(&f)),
        "formula": WEIGHTS_VERSION,
        "weightsVersion": WEIGHTS_VERSION,
        "factors": {
            "length_bytes": f.length_bytes,
            "entity_count": f.entity_count,
            "unique_entity_count": f.unique_entity_count,
            "tag_count": f.tag_count,
            "entropy_bits_per_byte": round3(f.entropy_bits_per_byte),
            "type_token_ratio": round3(f.type_token_ratio),
        }
    })
}

fn shannon_entropy_bits_per_byte(content: &str) -> f64 {
    let bytes = content.as_bytes();
    if bytes.is_empty() {
        return 0.0;
    }
    let mut histogram = [0usize; 256];
    for &b in bytes {
        if let Some(slot) = histogram.get_mut(usize::from(b)) {
            *slot += 1;
        }
    }
    let total = usize_to_f64(bytes.len());
    let mut bits = 0.0;
    for &count in &histogram {
        if count > 0 {
            let p = usize_to_f64(count) / total;
            bits -= p * p.log2();
        }
    }
    bits
}

fn type_token_ratio(content: &str) -> f64 {
    let words: Vec<String> = content.split_whitespace().map(str::to_lowercase).collect();
    if words.is_empty() {
        return 0.0;
    }
    let unique: BTreeSet<&str> = words.iter().map(String::as_str).collect();
    usize_to_f64(unique.len()) / usize_to_f64(words.len())
}

fn clamp01(x: f64) -> f64 {
    if x.is_nan() { 0.0 } else { x.clamp(0.0, 1.0) }
}

fn round3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}
