//! Lexical score-shaping steps (Steps 7, 8, 9B, 13, 14, 17).

use crate::retrieval::*;

#[path = "steps/step13_14.rs"]
mod step13_14;
#[path = "steps/step17.rs"]
mod step17;
#[path = "steps/step7_9.rs"]
mod step7_9;
pub(in crate::retrieval) use step7_9::*;
pub(in crate::retrieval) use step13_14::*;
pub(in crate::retrieval) use step17::*;

// ---- moved verbatim from former `src/steps7_10.rs` (was `include!()`d into retrieval.rs) ---- Computer 2 lane: Steps 7-10 helpers (included from retrieval.rs right after rungs.rs).

/// Sam's 7B rare-modifier idf threshold.
pub(in crate::retrieval) const STEP7_RARE_IDF: f32 = 2.2;

/// BM25 idf over turn-own stats, `((n - df + 0.5) / (df + 0.5) + 1).ln().max(0)`.
pub(in crate::retrieval) fn step7_idf(stats: &Stats, term: u32) -> f32 {
    let df = stats.df.get(&term).copied().unwrap_or(0) as f32;
    ((stats.n - df + 0.5) / (df + 0.5) + 1.0).ln().max(0.0)
}

/// Lowercased query words written capitalized somewhere other than sentence start.
pub(in crate::retrieval) fn step7_query_proper_surfaces(q_text: &str) -> DetHashSet<String> {
    let mut out = DetHashSet::default();
    let mut sentence_start = true;
    for raw_word in q_text.split_whitespace() {
        let word = raw_word.trim_matches(|c: char| !c.is_alphanumeric());
        let word = word
            .strip_suffix("'s")
            .or_else(|| word.strip_suffix("’s"))
            .unwrap_or(word);
        if !sentence_start && word.chars().next().is_some_and(|c| c.is_uppercase()) {
            out.insert(word.to_lowercase());
        }
        sentence_start = raw_word.ends_with(['.', '!', '?']);
    }
    out
}
