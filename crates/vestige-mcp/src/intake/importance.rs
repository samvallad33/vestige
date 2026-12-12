//! Importance scoring for the ingest proof path (INGEST V5, Lane C).
//!
//! Pure function of bytes: no clocks, no RNG, no network, no storage, no
//! globals. Output is version-pinned by [`WEIGHTS_VERSION`]; any change to
//! the formula or its normalizations requires a new version string.
//!
//! Published formula (every weight named):
//!
//! ```text
//! score = clamp01( W_ENTITY_DENSITY  * entity_density       // 0.25
//!                + W_ENTROPY_NORM    * entropy_norm          // 0.20
//!                + W_LENGTH_BAND     * length_band           // 0.15
//!                + W_TYPE_TOKEN_NORM * type_token_norm       // 0.15
//!                + W_TAG_SIGNAL      * tag_signal            // 0.15
//!                + W_UNIQUE_ENTITY   * unique_entity_ratio ) // 0.10
//! ```
//!
//! Normalizations:
//!
//! * `entity_density  = min(1, entity_count / 16)`
//! * `entropy_norm    = clamp01((entropy_bits_per_byte - 3.0) / 5.0)`
//!   where `entropy_bits_per_byte` is the byte-histogram Shannon entropy of
//!   the content (ASCII text lands ~3-6 bits/byte).
//! * `length_band     = 1 - min(1, |ln(max(len,1)/512)| / ln(16))`
//!   (sweet spot 512 bytes, ±4x falloff).
//! * `type_token_norm = clamp01(type_token_ratio)`, where the ratio is
//!   unique words / total words over a whitespace split, lowercased.
//! * `tag_signal      = min(1, tag_count / 8)`
//! * `unique_entity_ratio = 0` when `entity_count == 0`, else
//!   `unique_entity_count / entity_count`; unique = distinct `(kind,
//!   surface)` pairs.
//!
//! [`score`] and [`recompute_from_factors`] are one implementation with two
//! names (byte-identical outputs by construction); responses can therefore
//! recompute a score from logged factors alone.

use std::collections::BTreeSet;

use serde_json::json;

use super::entities::EntitySpan;

const WEIGHTS_VERSION: &str = "linear-v1";

// Named weights of the published linear-v1 formula (sum = 1.0).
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

/// Compute the six importance factors from raw inputs.
///
/// Deterministic and pure; `unique_entity_count` counts distinct
/// `(kind, surface)` pairs (BTreeSet, so no iteration-order dependence).
fn compute_factors(content: &str, spans: &[EntitySpan], tags: &[String]) -> ImportanceFactors {
    let mut unique: BTreeSet<(&str, &str)> = BTreeSet::new();
    for span in spans {
        unique.insert((span.kind.as_str(), span.surface.as_str()));
    }
    ImportanceFactors {
        length_bytes: content.len(),
        entity_count: spans.len(),
        unique_entity_count: unique.len(),
        tag_count: tags.len(),
        entropy_bits_per_byte: shannon_entropy_bits_per_byte(content),
        type_token_ratio: type_token_ratio(content),
    }
}

/// The published linear-v1 score, clamped to `[0, 1]`.
pub fn score(f: &ImportanceFactors) -> f64 {
    recompute_from_factors(f)
}

/// Recompute the score from logged factors alone. This is THE single
/// implementation of the published formula; [`score`] is an alias for it,
/// so the two can never drift.
fn recompute_from_factors(f: &ImportanceFactors) -> f64 {
    let entity_count_f64 = f64::from(u32::try_from(f.entity_count).unwrap_or(u32::MAX));
    let entity_density = (entity_count_f64 / 16.0).min(1.0);
    let entropy_norm = clamp01((f.entropy_bits_per_byte - 3.0) / 5.0);
    let length_f64 = f64::from(u32::try_from(f.length_bytes.max(1)).unwrap_or(u32::MAX));
    let length_band = 1.0 - ((length_f64 / 512.0).ln().abs() / 16f64.ln()).min(1.0);
    let type_token_norm = clamp01(f.type_token_ratio);
    let tag_f64 = f64::from(u32::try_from(f.tag_count).unwrap_or(u32::MAX));
    let tag_signal = (tag_f64 / 8.0).min(1.0);
    let unique_entity_ratio = if f.entity_count == 0 {
        0.0
    } else {
        f64::from(u32::try_from(f.unique_entity_count).unwrap_or(u32::MAX)) / entity_count_f64
    };
    let raw = W_ENTITY_DENSITY * entity_density
        + W_ENTROPY_NORM * entropy_norm
        + W_LENGTH_BAND * length_band
        + W_TYPE_TOKEN_NORM * type_token_norm
        + W_TAG_SIGNAL * tag_signal
        + W_UNIQUE_ENTITY * unique_entity_ratio;
    clamp01(raw)
}

/// Compute factors and render the exact response shape:
/// `{score, formula, weightsVersion, factors}` where `factors` carries all
/// six fields and every f64 is rounded to 3 decimals via
/// `(x * 1000.0).round() / 1000.0`.
pub fn compute_and_format(
    content: &str,
    spans: &[EntitySpan],
    tags: &[String],
) -> serde_json::Value {
    let f = compute_factors(content, spans, tags);
    json!({
        "score": round3(recompute_from_factors(&f)),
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

/// Byte-histogram Shannon entropy in bits per byte; 0.0 for empty input.
fn shannon_entropy_bits_per_byte(content: &str) -> f64 {
    let bytes = content.as_bytes();
    if bytes.is_empty() {
        return 0.0;
    }
    let mut histogram = [0u64; 256];
    for &b in bytes {
        if let Some(slot) = histogram.get_mut(usize::from(b)) {
            *slot += 1;
        }
    }
    let total = f64::from(u32::try_from(bytes.len()).unwrap_or(u32::MAX));
    let mut bits = 0.0;
    for &count in &histogram {
        if count == 0 {
            continue;
        }
        let p = f64::from(u32::try_from(count).unwrap_or(u32::MAX)) / total;
        bits -= p * p.log2();
    }
    bits
}

/// Unique words / total words over a whitespace split, lowercased; 0.0 for
/// empty input.
fn type_token_ratio(content: &str) -> f64 {
    let words: Vec<String> = content.split_whitespace().map(str::to_lowercase).collect();
    if words.is_empty() {
        return 0.0;
    }
    let unique: BTreeSet<&str> = words.iter().map(std::string::String::as_str).collect();
    f64::from(u32::try_from(unique.len()).unwrap_or(u32::MAX))
        / f64::from(u32::try_from(words.len()).unwrap_or(u32::MAX))
}

fn clamp01(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        0.0
    } else if x > 1.0 {
        1.0
    } else {
        x
    }
}

/// 3-decimal rounding, the spec-pinned method: `(x * 1000.0).round() / 1000.0`.
fn round3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}
