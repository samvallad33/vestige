//! CORGI Deontic Policy & Frame-QCL Preference Seating (`Q16.16`).

use std::collections::{BTreeMap, BTreeSet};

use crate::retrieval::context::RankCtx;
use crate::retrieval::fusion::kemeny_mrf::log2_u64_q16;
use crate::retrieval::seating::preference_lattice::{
    is_explicit_stance_directive, is_pref_framing_word,
};
use crate::retrieval::seating::revealed_preference_cone_q16::self_disclosure_strength_q16;
use crate::retrieval::{
    Index, QueryIntent, QueryPlan, StandingRule, WH_QTY, WH_TIME, damerau_levenshtein_le_1,
    eff_summary_request, has_compound_preference_frame, is_content, raw_tokens, stem,
    step14_is_rec_request, stopwords, token_is_temporal_word, turn_is_superseded, wh_slots,
};

#[path = "corgi/apply.rs"]
mod apply;
#[path = "corgi/closed.rs"]
mod closed;
#[path = "corgi/frame.rs"]
mod frame;
#[path = "corgi/lexicon.rs"]
mod lexicon;
#[path = "corgi/rules.rs"]
mod rules;
#[path = "corgi/score.rs"]
mod score;
pub(in crate::retrieval) use apply::*;
use closed::*;
pub(in crate::retrieval) use frame::*;
use lexicon::*;
pub(in crate::retrieval) use rules::*;
pub(in crate::retrieval) use score::*;

/// Unit `1.0` in signed `Q16.16` fixed-point representation (`1 << 16`).
pub(in crate::retrieval) const ONE: i64 = 65_536;

/// WordNet 3.1 noun taxonomy size used for corpus-free intrinsic IC (`log2(N_max)`).
const WN_MAX_NOUN_SYNSETS: u64 = 82_115;

/// Kratzerian detachment gate when `FormatVerify` disagrees with query `AnswerFocus` (`0.125`).
const K_FOCUS_MISMATCH: i64 = 8_192;
/// Kratzerian detachment gate for weak procedural/recommendation crossover (`0.25`).
const K_WEAK_COMPAT: i64 = 16_384;
/// Kratzerian detachment gate for pedagogical guidance under choice/pref queries (`0.75`).
const K_CHOICE_PEDAGOGICAL: i64 = 49_152;

/// DDL arbitration weights in `Q16.16`: Focus (`0.50`), Specificity (`0.40`), Abduction (`0.60`), Contraction (`0.70`).
const W_FOCUS: i64 = 32_768;
const W_SPEC: i64 = 26_214;
const W_ABDUCTION: i64 = 39_321;
const W_CONTRACTION: i64 = 45_875;

/// Minimum slot bridge score (`0.40`) to count a rule restrictor as grounded rather than abducted.
const MATCH_THRESHOLD: i64 = 26_214;

/// Frame-QCL + CP-Net slot weights in `Q16.16`: Target (`0.55`), Eval (`0.25`), Action (`0.15`), Beneficiary (`0.05`).
const W_TARGET: i64 = 36_044;
const W_EVAL: i64 = 16_384;
const W_ACTION: i64 = 9_830;
const W_BENEFICIARY: i64 = 3_277;
/// Frame-QCL hard target guard threshold (`0.40`).
const TAU_TARGET: i64 = 26_214;
/// Penalty (`0.50`) when a preference injects a temporal constraint absent from the query.
const LAMBDA_TIME: i64 = 32_768;

/// Minimum intrinsic IC (`0.375`) required for non-generic target/LCS bridges.
const GENERIC_IC_FLOOR: i64 = 24_576;
/// Intrinsic IC cutoff (`0.4375`) below which a rule noun is demoted to a meta-head tie-breaker.
const GENERIC_HEAD_IC_CUTOFF: i64 = 28_672;

/// Dual-witness gloss bridge strengths (`0.80` direct synset/gloss, `0.70` ancestor, `+0.05` exclusion bonus, `0.85` cap).
const ALPHA_GLOSS_DIRECT: i64 = 52_428;
const ALPHA_GLOSS_ANCESTOR: i64 = 45_875;
const ALPHA_GLOSS_NEG_BONUS: i64 = 3_277;
const ALPHA_GLOSS_CAP: i64 = 55_705;

/// Knowledge-graph 2-hop attenuation factor (`0.75`).
const KG_HOP_DECAY: i64 = 49_152;

/// Signed `Q16.16` fixed-point multiplication.
#[inline]
pub(in crate::retrieval) fn qmul(a: i64, b: i64) -> i64 {
    ((a as i128).saturating_mul(b as i128) >> 16) as i64
}

/// Signed `Q16.16` fixed-point division (returns `0` on zero denominator).
#[inline]
pub(in crate::retrieval) fn qdiv(a: i64, b: i64) -> i64 {
    if b == 0 {
        return 0;
    }
    (((a as i128) << 16) / (b as i128)) as i64
}

/// Closed-class Kratzerian modal base of a query.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::retrieval) enum QueryModalBase {
    EpisodicFact,
    ProceduralHowTo,
    ChoicePref,
}

/// Closed-class WH expected answer focus.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::retrieval) enum AnswerFocus {
    DatePoint,
    TimeOfDay,
    MoneyAmount,
    Quantity,
    General,
}

/// Closed-class Input/Output Logic deontic output class of a standing rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::retrieval) enum DeonticOutputType {
    FormatVerify,
    PedagogicalExplain,
    RecommendationRule,
}

/// Full deterministic CORGI + I/O-Kratzer + DDL score breakdown for one standing rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::retrieval) struct CorgiRuleScore {
    pub(in crate::retrieval) modal_base: QueryModalBase,
    pub(in crate::retrieval) query_focus: AnswerFocus,
    pub(in crate::retrieval) output_type: DeonticOutputType,
    pub(in crate::retrieval) rule_focus: AnswerFocus,
    pub(in crate::retrieval) k_gate_q16: i64,
    pub(in crate::retrieval) match_corgi_q16: i64,
    pub(in crate::retrieval) focus_q16: i64,
    pub(in crate::retrieval) spec_norm_q16: i64,
    pub(in crate::retrieval) h_norm_q16: i64,
    pub(in crate::retrieval) g_norm_q16: i64,
    pub(in crate::retrieval) score_ddl_q16: i64,
    pub(in crate::retrieval) grounded_q_mask: u64,
    pub(in crate::retrieval) matched_restrictors: usize,
    pub(in crate::retrieval) total_restrictors: usize,
}

/// 4-slot closed-class Frame-Semantic decomposition for Frame-QCL / CP-Net scoring.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(in crate::retrieval) struct SemanticFrame {
    pub(in crate::retrieval) actions: Vec<String>,
    pub(in crate::retrieval) targets: Vec<String>,
    pub(in crate::retrieval) evals: Vec<String>,
    pub(in crate::retrieval) beneficiaries: Vec<String>,
    pub(in crate::retrieval) has_time_constraint: bool,
}

/// Deterministic Frame-QCL + CP-Net score breakdown for one candidate preference turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::retrieval) struct FramePrefScore {
    pub(in crate::retrieval) hard_target_guard_q16: i64,
    pub(in crate::retrieval) alpha_target_q16: i64,
    pub(in crate::retrieval) alpha_eval_q16: i64,
    pub(in crate::retrieval) alpha_action_q16: i64,
    pub(in crate::retrieval) alpha_beneficiary_q16: i64,
    pub(in crate::retrieval) beneficiary_contrib_q16: i64,
    pub(in crate::retrieval) unreq_time_penalty_q16: i64,
    pub(in crate::retrieval) score_pref_q16: i64,
}

// CLOSED-CLASS MORPHOLOGY & INTRINSIC WORDNET INFORMATION CONTENT

const MORPH_SUFFIXES: &[(&str, &str)] = &[
    ("ies", "y"),
    ("ied", "y"),
    ("ves", "f"),
    ("ches", "ch"),
    ("shes", "sh"),
    ("ing", "e"),
    ("ing", ""),
    ("ed", "e"),
    ("ed", ""),
    ("es", ""),
    ("s", ""),
];

// PRECOMPUTED PER-QUERY 4-CHANNEL LEXICON BRIDGE CACHE

struct QueryBridgeCache {
    q_words: Vec<String>,
    q_has_exclusion: bool,
    q_wn_anc: Vec<Vec<(u32, u32)>>,
    q_wn_nbrs: Vec<Vec<(&'static str, u16)>>,
    q_wn_up: Vec<Vec<&'static str>>,
    q_roget: Vec<Vec<(&'static str, u16)>>,
    q_cn: Vec<Vec<(&'static str, u16)>>,
    q_wd: Vec<Vec<&'static str>>,
    gloss_synset_qmask: BTreeMap<u32, u64>,
    dual_gloss_lemma_qmask: BTreeMap<&'static str, u64>,
}
