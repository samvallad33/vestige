//! Weighted Abduction, Peyrard KL-Importance, Bipartite Coherence & Sperber-Wilson LZ77 NCD Pragmatic Intra-Session Reranker (`Q16.16`).

use std::collections::{BTreeMap, BTreeSet};

use crate::conceptnet::reciprocal_two_hop_neighbors;
use crate::retrieval::context::RankCtx;
use crate::retrieval::fusion::aspect_coverage_q16::aspect_ic_q16;
use crate::retrieval::index::normalize::derivational_base_stems;
use crate::retrieval::seating::gricean_constraint_turn_q16::is_implicit_constraint_planning_query;
use crate::retrieval::seating::habitus_energy_q16::is_discourse_closure_or_meta_echo;
use crate::retrieval::seating::revealed_preference_cone_q16::is_factual_past_lookup_query;
use crate::retrieval::{
    DetHashMap, DetHashSet, Index, QueryIntent, QueryPlan, c2_named_session, eff_summary_request,
    raw_tokens, stem, stopwords, turn_is_superseded,
};
use crate::roget::conceptual_neighbors;
use crate::wikidata::upward_containers;
use crate::wordnet::{
    full_lexicon_neighbors, heyting_implication_ic_q16, lcs_sibling_resonance,
    strict_co_hyponym_siblings, upward_hypernyms,
};

#[path = "abduct/factors.rs"]
mod factors;
#[path = "abduct/lexical.rs"]
mod lexical;
#[path = "abduct/session.rs"]
mod session;
#[path = "abduct/view.rs"]
mod view;
use factors::*;
pub(in crate::retrieval) use lexical::*;
use session::*;
use view::*;

/// Signed fixed-point unit `1.0` in `Q16.16` (`2^16`).
pub(in crate::retrieval) const ONE: i64 = 65_536;
const Q16_SHIFT: u32 = 16;

/// Exact `round(65536 * log2(1 + m / 16))` knots for `m in 0..=16`.
const LOG2_MANTISSA_LUT_Q16: [i64; 17] = [
    0, 5_732, 11_136, 16_248, 21_098, 25_711, 30_109, 34_312, 38_336, 42_196, 45_904, 49_472,
    52_911, 56_229, 59_434, 62_534, 65_536,
];

/// Exact `round(65536 * 2^(-m / 16))` knots for `m in 0..=16`.
const EXP2_NEG_LUT_Q16: [u64; 17] = [
    65_536, 62_757, 60_097, 57_549, 55_109, 52_773, 50_535, 48_393, 46_341, 44_376, 42_495, 40_693,
    38_968, 37_316, 35_734, 34_219, 32_768,
];

// Hobbs Weighted Abduction edge backchain cost factors (Q16.16).
const W_SYN_DERIV_Q16: i64 = 0x0000_5999; // ~0.35
const W_WN_CORE_Q16: i64 = 0x0000_9999; // 0.60
const W_CN_DIRECT_Q16: i64 = 0x0000_B333; // 0.70
const W_RELATED_Q16: i64 = 0x0000_CCCD; // 0.80
const ALPHA_DEG_Q16: i64 = 0x0000_147B; // ~0.08 hub degree penalty
const GAMMA_SIB_Q16: i64 = 0x0000_8000; // 0.50 C12-1079 IP sibling/antonym bonus
const HEYTING_SPEC_FACTOR_Q16: i64 = 0x0000_6666; // 0.40 specific=>general implication cost

// Peyrard KL-Divergence Importance weights (Q16.16).
const PEYRARD_ALPHA_Q16: i64 = ONE; // 1.00 session concentration
const PEYRARD_BETA_Q16: i64 = 0x0001_4000; // 1.25 background informativeness
const PEYRARD_PROTECT_FLOOR_Q16: i64 = -4 * ONE; // Slot-0 protection threshold

// Centering syntactic role weights (P13-1010) and RST multipliers (W10-4327).
const ROLE_SUBJECT_Q16: i64 = 3 * ONE;
const ROLE_OBJECT_Q16: i64 = 2 * ONE;
const ROLE_OTHER_Q16: i64 = ONE;
const RST_ONO_HEDGE_Q16: i64 = ONE / 2; // 0.5x
const RST_NEUTRAL_Q16: i64 = ONE; // 1.0x
const RST_MARCU_NUCLEUS_Q16: i64 = (3 * ONE) / 2; // 1.5x

// Sperber-Wilson Relevance Ratio weights (2026.salma-1.5 + ACL 2023 NCD).
const LAMBDA_H_Q16: i64 = 0x0000_6000; // 0.375 mean surprisal weight
const LAMBDA_NCD_Q16: i64 = 2 * ONE; // 2.00 LZ77 NCD weight
const EFFORT_EPS_Q16: i64 = ONE; // 1.00 base cognitive effort
const LAMBDA_LEN_Q16: i64 = 0x0000_6000; // 0.375 log2(1 + |T|) length effort
const LAMBDA_STOP_Q16: i64 = 2 * ONE; // 2.00 filler/stopword effort

// Final fusion weights (Q16.16).
const FUSE_W_SW_Q16: i64 = ONE; // 1.00 Sperber-Wilson relevance
const FUSE_W_PEYRARD_Q16: i64 = 0x0000_A000; // 0.625 Peyrard KL + SALMA
const FUSE_W_COH_Q16: i64 = 0x0000_6000; // 0.375 Bipartite Coherence * RST
const FUSE_W_ABD_Q16: i64 = 0x0000_C000; // 0.75 Direct Abductive + IP proof

// Pure-Rust 32KB-window hash-chained LZ77 constants.
const LZ77_WINDOW: usize = 32_768;
const LZ77_HASH_BITS: usize = 12;
const LZ77_HASH_SIZE: usize = 1 << LZ77_HASH_BITS;
const LZ77_HASH_MASK: usize = LZ77_HASH_SIZE - 1;
const LZ77_MIN_MATCH: usize = 3;
const LZ77_MAX_MATCH: usize = 258;
const LZ77_MAX_CHAIN: usize = 16;
const LZ77_SENTINEL: u32 = u32::MAX;
const MAX_CANON_STREAM_BYTES: usize = 512;

/// Per-turn abductive & pragmatic diagnostic score record in `Q16.16`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::retrieval) struct AbductiveTurnScore {
    pub(in crate::retrieval) turn_idx: usize,
    pub(in crate::retrieval) session_idx: usize,
    pub(in crate::retrieval) abd_gain_q16: i64,
    pub(in crate::retrieval) peyrard_q16: i64,
    pub(in crate::retrieval) coherence_rst_q16: i64,
    pub(in crate::retrieval) ncs_q16: i64,
    pub(in crate::retrieval) sw_rel_q16: i64,
    pub(in crate::retrieval) total_q16: i64,
}

/// Extract ordered unigrams and adjacent content modifier-head bigrams (`SALMA 2026`) plus stopword/wrapper token count for Peyrard KL and Sperber-Wilson effort.
struct TurnLexUnits {
    /// `(unit_key, count)` for unigrams, synthetic `__STOP__`, and adjacent content bigrams.
    units: BTreeMap<String, u32>,
    total_units: u32,
    raw_len: u32,
    stop_or_wrapper_len: u32,
    content_tokens: Vec<String>,
}

const STOP_BUCKET_KEY: &str = "\u{1}__stop__";

// ALGORITHM 1: HOBBS WEIGHTED ABDUCTION + C12-1079 IP SIBLINGS & CU BLOCK

struct QueryAtomSpec {
    word: String,
    stem_word: String,
    ic_q16: i64,
    cost0_q16: i64,
    cu_generic: bool,
    /// Reachable 1-hop concepts `u -> step_factor_q16` in `(0, ONE)`.
    fwd_factors: BTreeMap<String, i64>,
    /// Mutually exclusive WordNet co-hyponym siblings / antonyms (`C12-1079` `IP`).
    ip_siblings: BTreeSet<String>,
}

// ALGORITHM 2: PEYRARD UNIFYING KL-IMPORTANCE + SALMA MODIFIER-HEAD BIGRAMS

struct SessionPeyrardModel {
    /// Unit key -> `log2(P_{D/K}(w)) = alpha*log2(P_D) - beta*log2(P_K) - log2(C_D)` in `Q16.16`.
    log_p_dk_q16: BTreeMap<String, i64>,
    /// Fallback log probability for unseen units.
    fallback_log_p_dk_q16: i64,
}

struct AbductSeatView<'a> {
    ix: &'a Index,
    query: &'a str,
    plan: &'a QueryPlan,
    eff_it: &'a QueryIntent,
    pref_on: bool,
    k: usize,
    ns: usize,
    is_monologue_corpus: bool,
    torrens_locked_head: bool,
    implicit_disclosure_locked: bool,
    q_group_cnt: usize,
    q_group_mask: u64,
    t_exact_mask: &'a [u64],
    final_session_indices: &'a [usize],
}

/// Public Stage-12 intra-session abductive & pragmatic turn seating pass (`Q16.16`).
pub(in crate::retrieval) fn apply_abductive_pragmatic_seating(ctx: &mut RankCtx<'_>) {
    let view = AbductSeatView {
        ix: ctx.ix,
        query: &ctx.q.text,
        plan: &ctx.plan,
        eff_it: &ctx.eff_it,
        pref_on: ctx.pref_on,
        k: ctx.k,
        ns: ctx.ns,
        is_monologue_corpus: ctx.is_monologue_corpus,
        torrens_locked_head: ctx.torrens_locked_head,
        implicit_disclosure_locked: ctx.implicit_disclosure_locked,
        q_group_cnt: ctx.q_group_cnt,
        q_group_mask: ctx.q_group_mask,
        t_exact_mask: &ctx.t_exact_mask,
        final_session_indices: &ctx.final_session_indices,
    };
    apply_abductive_pragmatic_seating_view(&view, &mut ctx.final_turn_indices);
}

#[inline]
fn in_closed_toks_1(s: &str) -> bool {
    const S: &[&str] = &[
        "actually", "advice", "almost", "already", "always", "another", "any", "anyone",
        "anything", "around", "ask", "asked", "back", "best", "better", "bit", "case", "coming",
        "day", "days", "even", "everyone", "feel", "feeling", "filter", "finally", "find", "first",
        "gave", "getting", "give", "giving", "going", "good", "great", "guess", "help", "here",
        "ideas", "just", "keep", "kind", "knew", "know", "known", "last", "lately", "like",
        "liked", "little", "long", "look", "looking", "lot", "made", "make", "making", "many",
        "maybe", "month", "months", "more", "most", "much", "need", "needed", "needs", "never",
        "next", "nice", "nothing", "now", "often", "options", "other", "part", "perhaps", "point",
        "pull", "put", "quite", "rather", "really", "recently", "said", "say", "search", "seem",
        "seems", "short", "some", "someone", "soon", "sort", "still", "stuff", "suggest",
        "suppose", "sure", "take", "taking", "tell", "theme", "then", "there", "thing", "things",
        "think", "thinking", "thought", "time", "times", "tips", "today", "told", "tomorrow",
        "tonight", "too", "took", "try", "trying", "type", "usually", "very", "want", "wanted",
        "wants", "way", "ways", "week", "weeks", "well", "year", "years",
    ];
    const L: &[&str] = &[
        "currently",
        "everything",
        "recommend",
        "recommendations",
        "something",
        "sometimes",
        "suggestions",
        "yesterday",
    ];
    S.binary_search(&s).is_ok() || L.binary_search(&s).is_ok()
}

#[inline]
fn has_closed_cue_2(s: &str) -> bool {
    const S: &[&str] = &[
        "pull up ", "filter ", "find ", "search ", "look up ", "suggest ", "plan ", "draft ",
        "prepare ", "outline ", "help me ", "show me ", "give me ", "compare ", "create ",
        "write ", "build ", "design ", "pick ", "choose ", "select ", "map out ",
    ];
    const L: &[&str] = &[
        "recommend ",
        "put together ",
        "evaluate ",
        "prioritize ",
        "schedule ",
        "organize ",
        "narrow down ",
        "shortlist ",
    ];
    S.iter().any(|p| s.starts_with(p)) || L.iter().any(|p| s.starts_with(p))
}
