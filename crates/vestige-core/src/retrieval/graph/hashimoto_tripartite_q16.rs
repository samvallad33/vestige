//! Pigeonhole Set-Cover Multi-Hop Detection & Closed-Class Plural/Collective Quantifier Gate
//! (`Zero LLM, Zero Vectors`).

use crate::retrieval::query::intent::QueryPlan;

/// Pigeonhole Set-Cover Theorem for corpus-split Multi-Hop queries:
/// If `union_cov >= 2` distinct non-speaker query groups are attested in the corpus
/// yet no single session covers all of them (`max_sess_cov < union_cov`), then by
/// the Pigeonhole Principle answering the query strictly requires >= 2 sessions.
/// Conversely, Single-Hop queries satisfied inside one session have `max_sess_cov == union_cov`.
pub(in crate::retrieval) fn pigeonhole_corpus_split_mh(
    plan: &QueryPlan,
    s_exact_mask: &[u64],
    excluded_speakers: &[String],
) -> bool {
    let mut non_sp_gmask = 0u64;
    for (gi, g) in plan.groups.iter().take(64).enumerate() {
        if !excluded_speakers
            .iter()
            .any(|sp| sp.eq_ignore_ascii_case(g))
        {
            non_sp_gmask |= 1u64 << gi;
        }
    }
    if non_sp_gmask == 0 {
        return false;
    }
    let union_cov = s_exact_mask
        .iter()
        .fold(0u64, |acc, &m| acc | (m & non_sp_gmask))
        .count_ones();
    let max_sess_cov = s_exact_mask
        .iter()
        .map(|&m| (m & non_sp_gmask).count_ones())
        .max()
        .unwrap_or(0);
    union_cov >= 2 && max_sess_cov < union_cov
}

/// Closed-class plural WH (`what`/`which` + `>=4`-char plural word ending in `s`, excluding
/// closed-class auxiliaries/determiners) OR closed-class collective quantifiers
/// (`both`/`common`/`shared`/`together`). Zero open-class nouns.
pub(in crate::retrieval) fn closed_class_plural_or_collective_mh(q_toks_eff: &[String]) -> bool {
    // hardcode-scan: closed-class (WH interrogatives + closed-class auxiliaries/determiners)
    let plural_wh = q_toks_eff.windows(2).any(|p| {
        (p[0] == "what" || p[0] == "which")
            && p[1].len() >= 4
            && p[1].ends_with('s')
            && !p[1].ends_with("ss")
            && !p[1].ends_with("us")
            && !p[1].ends_with("is")
            && !matches!(
                p[1].as_str(),
                "was" | "does" | "has" | "this" | "is" | "kind" | "sort" | "else" | "most"
            )
    });
    // hardcode-scan: closed-class (collective/conjunctive quantifiers)
    let collective = q_toks_eff
        .iter()
        .any(|w| matches!(w.as_str(), "both" | "common" | "shared" | "together"));
    plural_wh || collective
}
