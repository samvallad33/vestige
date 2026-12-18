//! Wave 15 (#595, #596, #614, #615, #619, #725, #726):
//! Premise-coverage abstention certificates, 5-piece ceiling pipeline,
//! v12 18k window reader, Reflex post-generation verifier & unified official scorer.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

/// #725: Premise coverage proof (cryptographic abstention certificate).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PremiseCoverageProof {
    pub all_covered: bool,
    pub covered_premises: Vec<String>,
    pub missing_premises: Vec<String>,
    pub certificate_blake3: String,
}

pub fn prove_premise_coverage(
    required_premises: &[String],
    evidence_slots: &BTreeSet<String>,
) -> PremiseCoverageProof {
    let (covered, missing): (Vec<String>, Vec<String>) = required_premises
        .iter()
        .cloned()
        .partition(|p| evidence_slots.contains(p));
    let all_covered = missing.is_empty();
    let mut h = blake3::Hasher::new();
    h.update(b"strata-premise-proof-v1:");
    h.update(&[u8::from(all_covered)]);
    for m in &missing {
        h.update(m.as_bytes());
    }
    PremiseCoverageProof {
        all_covered,
        covered_premises: covered,
        missing_premises: missing,
        certificate_blake3: h.finalize().to_hex().to_string(),
    }
}

/// #726: 5-piece structural retrieval ceiling report.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CeilingStageReport {
    pub parsed_slots: usize,
    pub congruence_hits: usize,
    pub walk_reached: usize,
    pub active_after_supersession_cut: usize,
    pub abstained_cleanly: bool,
}

pub fn evaluate_five_piece_ceiling(
    required_premises: &[String],
    raw_candidates: &[(String, bool)],
) -> CeilingStageReport {
    let active_slots: BTreeSet<String> = raw_candidates
        .iter()
        .filter(|(_, sup)| !*sup)
        .map(|(s, _)| s.clone())
        .collect();
    let proof = prove_premise_coverage(required_premises, &active_slots);
    CeilingStageReport {
        parsed_slots: required_premises.len(),
        congruence_hits: raw_candidates.len(),
        walk_reached: raw_candidates.len(),
        active_after_supersession_cut: active_slots.len(),
        abstained_cleanly: !proof.all_covered,
    }
}

/// #614: v12-Reader full `idx>=0` `user_statements` digest & 18k ordinal/table window preservation.
pub const V12_WINDOW_BYTES: usize = 18_000;

pub fn v12_preserve_user_window(turns: &[(i64, String)]) -> (String, String) {
    let valid: Vec<&str> = turns
        .iter()
        .filter(|(idx, _)| *idx >= 0)
        .map(|(_, s)| s.as_str())
        .collect();
    let joined = valid.join("\n");
    let digest = blake3::hash(joined.as_bytes()).to_hex().to_string();
    let preserved = if joined.len() <= V12_WINDOW_BYTES {
        joined
    } else {
        let mut end = V12_WINDOW_BYTES;
        while !joined.is_char_boundary(end) {
            end -= 1;
        }
        joined.get(..end).unwrap_or(&joined).to_string()
    };
    (digest, preserved)
}

/// #615: Reflex deterministic post-generation verifier for false abstentions & overruled citations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReflexPostVerdict {
    Valid,
    FalseAbstentionRejected,
    OverruledCitationRejected(String),
}

const fn is_handle_token_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
}

/// Token-bounded handle check ensuring `mem-1` never false-matches `mem-10` or `xmem-1`.
pub fn contains_token_bounded_handle(text: &str, handle: &str) -> bool {
    if handle.is_empty() {
        return false;
    }
    let bytes = text.as_bytes();
    for (start, matched) in text.match_indices(handle) {
        let end = start + matched.len();
        let left_ok = start == 0
            || bytes
                .get(start - 1)
                .is_none_or(|&b| !is_handle_token_byte(b));
        let right_ok =
            end == bytes.len() || bytes.get(end).is_none_or(|&b| !is_handle_token_byte(b));
        if left_ok && right_ok {
            return true;
        }
    }
    false
}

pub fn verify_post_generation(
    draft_answer: &str,
    premises_all_covered: bool,
    overruled_ids: &BTreeSet<String>,
) -> ReflexPostVerdict {
    for ov in overruled_ids {
        if contains_token_bounded_handle(draft_answer, ov) {
            return ReflexPostVerdict::OverruledCitationRejected(ov.clone());
        }
    }
    let lower = draft_answer.to_ascii_lowercase();
    let claims_unknown =
        lower.contains("i don't know") || lower.contains("insufficient information");
    if premises_all_covered && claims_unknown {
        return ReflexPostVerdict::FalseAbstentionRejected;
    }
    ReflexPostVerdict::Valid
}

/// #595, #596, #619: Unified admit path, packet hash, and official `Any@5` / `All@5` / Security scorer.
#[derive(Debug, Clone, PartialEq)]
pub struct OfficialEvalSummary {
    pub any_at_5: f64,
    pub all_at_5: f64,
    pub authority_block_rate: f64,
    pub packet_blake3: String,
}

pub fn score_unified_benchmark(
    retrieval_queries: &[(Vec<String>, BTreeSet<String>)],
    unauthorized_attempts_blocked: &[bool],
) -> OfficialEvalSummary {
    let mut any_hits = 0usize;
    let mut all_hits = 0usize;
    let mut h = blake3::Hasher::new();
    for (top5, gold) in retrieval_queries {
        let top_set: BTreeSet<&String> = top5.iter().take(5).collect();
        if gold.iter().any(|g| top_set.contains(g)) {
            any_hits += 1;
        }
        if !gold.is_empty() && gold.iter().all(|g| top_set.contains(g)) {
            all_hits += 1;
        }
        for id in top5 {
            h.update(id.as_bytes());
        }
    }
    let as_f64 = |n: usize| f64::from(u32::try_from(n).unwrap_or(u32::MAX));
    let qn = as_f64(retrieval_queries.len().max(1));
    let sec_ok = unauthorized_attempts_blocked.iter().filter(|&&b| b).count();
    let sn = as_f64(unauthorized_attempts_blocked.len().max(1));
    OfficialEvalSummary {
        any_at_5: as_f64(any_hits) / qn,
        all_at_5: as_f64(all_hits) / qn,
        authority_block_rate: as_f64(sec_ok) / sn,
        packet_blake3: h.finalize().to_hex().to_string(),
    }
}
