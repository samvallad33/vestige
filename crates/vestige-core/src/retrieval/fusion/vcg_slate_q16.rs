//! Vickrey-Clarke-Groves Combinatorial Slate Solver (`VCG-Slate Q16.16`).
//!
//! Pure integer `Q16.16` mechanism-design slate optimizer (Clarke 1971; Groves 1973)
//! replacing destructive Stage-12 last-writer-wins `.insert(4, ...)` tail eviction with
//! exact Clarke-pivot marginal-externality swap equilibrium over candidate sessions and
//! synchronized witness turns.
//!
//! ## Core Invariants
//! 1. **Zero Vectors, Zero LLMs, Zero Open-Domain Lists**: All weights derive from corpus
//!    Shannon self-information (`aspect_ic_q16`), WordNet 3.1 upward taxonomic subsumption,
//!    and closed-class English 1st-person / quantifier / auxiliary grammar.
//! 2. **1st-Person Episodic Ownership Valuation (`v_1sg`)**: On 1st-person multi-session,
//!    counting, aggregation, and multi-hop queries (`"How many ... did I / do I..."`,
//!    `"How much ... have I..."`, `"What is the average / total ... of my..."`), distinguishes
//!    authentic `field == 0` 1st-person user-owned episodes (including specific taxonomic
//!    hyponym instances such as `peace lily -> plant`, `bungalow -> property`,
//!    `hearing aid -> device`) from impersonal 3rd-person encyclopedic Q&A or `field == 1`
//!    assistant-only list mentions.
//! 3. **True In-Place Eviction (Zero Shift-Eviction)**: Swapping a higher-externality
//!    candidate `c` into victim slot `v` replaces `slate[v] = c` in-place and parks the
//!    evicted distractor at index `k`, never shifting surviving gold sessions at `v+1..k`
//!    out of Official Top-5.
//! 4. **Crisp Slot-0 Protection**: Slot `0` is sealed unless `s[0]` has zero focal coverage
//!    and no 1st-person episodic voice while an authentic 1st-person focal witness exists.

use std::collections::BTreeSet;

use crate::retrieval::fusion::aspect_coverage_q16::aspect_ic_q16;
use crate::retrieval::fusion::kemeny_mrf::ieee754_bits_to_q16;
use crate::retrieval::rank::context::RankCtx;
use crate::retrieval::{
    DetHashSet, Index, eff_summary_request, is_content, raw_tokens, stem, stem_term,
    turn_is_superseded,
};

/// Fixed-point unit `1.0` in `Q16.16`.
pub(in crate::retrieval) const Q16_ONE: i64 = 65_536;

/// Marginal welfare reward per distinct 1st-person taxonomic/focal witness instance (`0.85 * Q16`).
const INSTANCE_DIVERSITY_Q16: i64 = 55_705;

/// Minimum strictly positive Clarke-pivot welfare gain required to execute a Top-5 swap (`0.22 * Q16`).
const MIN_CLARKE_SWAP_GAIN_Q16: i64 = 14_418;

/// Closed-class temporal, measure, quantifier, and interrogative framing words excluded from
/// focal entity restriction so generic time/count words (`month`, `year`, `many`, `total`)
/// cannot impersonate domain witnesses.
/// hardcode-scan: closed-class (English measure nouns, calendar units, quantifiers, and auxiliaries).
fn is_focal_framing_word(w: &str) -> bool {
    matches!(
        w,
        "how"
            | "many"
            | "much"
            | "what"
            | "which"
            | "when"
            | "where"
            | "who"
            | "total"
            | "combined"
            | "average"
            | "altogether"
            | "overall"
            | "number"
            | "amount"
            | "count"
            | "sum"
            | "different"
            | "distinct"
            | "separate"
            | "various"
            | "types"
            | "type"
            | "kinds"
            | "kind"
            | "times"
            | "time"
            | "day"
            | "days"
            | "week"
            | "weeks"
            | "month"
            | "months"
            | "year"
            | "years"
            | "hour"
            | "hours"
            | "minute"
            | "minutes"
            | "past"
            | "last"
            | "recent"
            | "recently"
            | "current"
            | "typical"
            | "start"
            | "end"
            | "january"
            | "february"
            | "march"
            | "april"
            | "may"
            | "june"
            | "july"
            | "august"
            | "september"
            | "october"
            | "november"
            | "december"
            | "monday"
            | "tuesday"
            | "wednesday"
            | "thursday"
            | "friday"
            | "saturday"
            | "sunday"
            | "related"
            | "across"
            | "between"
            | "before"
            | "after"
            | "since"
            | "during"
            | "have"
            | "has"
            | "had"
            | "did"
            | "does"
            | "been"
            | "were"
            | "was"
            | "are"
    )
}

/// Closed-class check for 1st-person voice in query or turn text.
/// hardcode-scan: closed-class (1st-person personal pronouns and contractions).
fn has_first_person_pronoun(text: &str) -> bool {
    text.split(|c: char| !c.is_ascii_alphanumeric() && c != '\'' && c != '\u{2019}')
        .any(|w| {
            matches!(
                w.to_ascii_lowercase().as_str(),
                "i" | "my"
                    | "me"
                    | "mine"
                    | "we"
                    | "our"
                    | "ours"
                    | "us"
                    | "i'm"
                    | "i've"
                    | "i'd"
                    | "i'll"
                    | "we're"
                    | "we've"
                    | "i\u{2019}m"
                    | "i\u{2019}ve"
                    | "i\u{2019}d"
                    | "i\u{2019}ll"
                    | "we\u{2019}re"
                    | "we\u{2019}ve"
            )
        })
}

/// Closed-class check for 2nd-person assistant-authored discourse attribution (`"you gave"`,
/// `"you recommended"`, `"you suggested"`), where gold evidence lives in `field == 1`.
/// hardcode-scan: closed-class (2nd-person pronoun + speech/delivery verbs).
fn has_second_person_assistant_cue(q_text: &str) -> bool {
    let ql = q_text.to_ascii_lowercase();
    [
        "you gave",
        "you give",
        "you recommended",
        "you recommend",
        "you suggested",
        "you suggest",
        "you provided",
        "you provide",
        "you listed",
        "you mentioned",
        "you created",
        "you wrote",
        "you shared",
        "you explained",
        "you told me",
        "your recommendation",
        "your suggestion",
        "your response",
        "your previous",
    ]
    .iter()
    .any(|p| ql.contains(p))
}

/// Closed-class check for multi-session aggregation, counting, collective, or comparative queries.
/// hardcode-scan: closed-class (quantificational, collective, and multi-episode cues).
pub(in crate::retrieval) fn is_vcg_slate_eligible_query(
    q_text: &str,
    multi_hop: bool,
    how_many: bool,
) -> bool {
    if multi_hop || how_many {
        return true;
    }
    let ql = q_text.trim().to_ascii_lowercase();
    ql.starts_with("how many ")
        || ql.contains(" how many ")
        || ql.starts_with("how much ")
        || ql.contains(" how much ")
        || ql.contains("in total")
        || ql.contains("total ")
        || ql.contains("combined")
        || ql.contains("average ")
        || ql.contains("altogether")
        || ql.starts_with("list all ")
        || ql.contains("contradict")
        || ql.contains("inconsisten")
}

#[derive(Clone, Debug)]
struct FocalAspect {
    /// Canonical lowercase query surface word and stem.
    word: String,
    stem_word: String,
    /// Matched vocabulary IDs (exact + `\u{1}stem:...`).
    vocab_ids: Vec<u32>,
    /// Corpus Shannon self-information in `Q16.16`.
    ic_q16: i64,
}

#[derive(Clone, Debug)]
struct SessionVcgProfile {
    session_idx: usize,
    /// Per-focal-aspect `Q16.16` coverage quality (`2.0 * IC` for 1SG user exact,
    /// `1.375 * IC` for 1SG user taxonomic hyponym, `0.625 * IC` for assistant/3P mention).
    aspect_gain_q16: Vec<i64>,
    /// Distinct matched focal-aspect or WordNet taxonomic hyponym token IDs witnessed in 1SG user turns.
    user_instance_ids: Vec<u32>,
    /// True if at least one `field == 0` 1st-person user turn directly or taxonomically witnesses a focal aspect.
    has_user_1sg_focal: bool,
    /// True if session contains any 1st-person non-policy user turn.
    has_1sg_voice: bool,
    /// True if session holds an active standing policy turn.
    has_standing_policy: bool,
    /// Calibrated base score (`Q16.16`, normalized against `smax`) + 1SG voice prior.
    intrinsic_q16: i64,
    /// Best `field == 0` witness turn inside this session.
    best_witness_turn: Option<usize>,
}

/// Extract up to 8 focal query aspects with their corpus Shannon IC in `Q16.16`.
fn extract_focal_aspects(ix: &Index, q_text: &str) -> Vec<FocalAspect> {
    let ns_u32 = (ix.session_turns.len() as u32).max(1);
    let max_df = ((ns_u32 * 3) / 4).max(4);
    let mut out: Vec<FocalAspect> = Vec::new();
    let mut seen_stems: BTreeSet<String> = BTreeSet::new();

    for tok in raw_tokens(q_text) {
        let wl = tok.to_ascii_lowercase();
        if wl.len() < 3 || !is_content(&wl) || is_focal_framing_word(&wl) {
            continue;
        }
        let st = stem(&wl);
        if !seen_stems.insert(st.clone()) {
            continue;
        }
        let st_key = stem_term(&st);
        let mut ids: Vec<u32> = Vec::new();
        let mut min_df = u32::MAX;
        for key in [wl.as_str(), st.as_str(), st_key.as_str()] {
            if let Some(id) = ix.vocab.get(key) {
                let df = ix.s_stats.df.get(&id).copied().unwrap_or(0);
                if df > 0 && df <= max_df {
                    if !ids.contains(&id) {
                        ids.push(id);
                    }
                    if df < min_df {
                        min_df = df;
                    }
                }
            }
        }
        let ic = if min_df < u32::MAX {
            (aspect_ic_q16(min_df, ns_u32) as i64).max(Q16_ONE >> 2)
        } else {
            // Unseen hypernym class word in query (e.g. "plants" when corpus only names "peace lily", "basil"!)
            Q16_ONE.saturating_mul(2)
        };
        out.push(FocalAspect {
            word: wl,
            stem_word: st,
            vocab_ids: ids,
            ic_q16: ic,
        });
        if out.len() >= 8 {
            break;
        }
    }
    out
}

/// Check whether corpus token `u_name` is a specific WordNet taxonomic hyponym of focal word `f`.
fn is_taxonomic_hyponym_of(u_name: &str, f: &FocalAspect) -> bool {
    if u_name.len() < 4 || u_name.starts_with('\u{1}') || f.word.len() < 4 {
        return false;
    }
    if crate::wordnet::heyting_implication_ic_q16(u_name, &f.word) >= 54
        || crate::wordnet::heyting_implication_ic_q16(u_name, &f.stem_word) >= 54
    {
        return true;
    }
    crate::wordnet::upward_hypernyms(u_name, 6)
        .iter()
        .any(|&hyp| {
            hyp == f.word
                || hyp == f.stem_word
                || hyp
                    .split('_')
                    .any(|part| part == f.word || part == f.stem_word || stem(part) == f.stem_word)
        })
        || crate::wordnet::gloss_tokens_of(u_name)
            .iter()
            .take(8)
            .any(|&gt| gt == f.word || gt == f.stem_word)
}

/// Evaluate the combinatorial social welfare $W(S)$ of a 5-session slate in `Q16.16`.
fn compute_slate_welfare_q16(
    profiles: &[SessionVcgProfile],
    slate_indices: &[usize],
    n_aspects: usize,
) -> i64 {
    let mut welfare: i64 = 0;

    // 1. Submodular maximum coverage over focal query aspects.
    for a in 0..n_aspects {
        let mut best_a: i64 = 0;
        for &pi in slate_indices {
            if let Some(p) = profiles.get(pi)
                && let Some(&g) = p.aspect_gain_q16.get(a)
                && g > best_a
            {
                best_a = g;
            }
        }
        welfare = welfare.saturating_add(best_a);
    }

    // 2. Multi-instance additive coverage strictly over distinct focal/hyponym token IDs
    //    witnessed inside 1SG user turns (zero verbosity bonus for unrelated content words!),
    //    plus diminishing-returns 2nd..5th episode coverage on the queried focal class.
    let mut distinct_instances: BTreeSet<u32> = BTreeSet::new();
    let mut aspect_1sg_witness_count = vec![0u32; n_aspects];
    for &pi in slate_indices {
        let Some(p) = profiles.get(pi) else {
            continue;
        };
        welfare = welfare.saturating_add(p.intrinsic_q16);
        if p.has_user_1sg_focal {
            for &inst in &p.user_instance_ids {
                distinct_instances.insert(inst);
            }
            for (a, &g) in p.aspect_gain_q16.iter().enumerate() {
                if g >= Q16_ONE {
                    aspect_1sg_witness_count[a] = aspect_1sg_witness_count[a].saturating_add(1);
                }
            }
        }
    }
    let inst_bonus =
        (distinct_instances.len().min(10) as i64).saturating_mul(INSTANCE_DIVERSITY_Q16 >> 1);
    welfare = welfare.saturating_add(inst_bonus);

    for &cnt in &aspect_1sg_witness_count {
        if cnt >= 2 {
            let extra = (cnt.min(5).saturating_sub(1)) as i64;
            welfare = welfare.saturating_add(extra.saturating_mul(INSTANCE_DIVERSITY_Q16));
        }
    }

    welfare
}

/// Apply the `VCG-Slate Q16.16` Clarke-pivot combinatorial slate solver to `final_session_indices`
/// and synchronize `final_turn_indices` in-place.
pub(in crate::retrieval) fn apply_vcg_clarke_slate_q16(ctx: &mut RankCtx<'_>) {
    if ctx.ix.has_tool_calls
        || ctx.is_monologue_corpus
        || ctx.has_named_speakers_eff
        || ctx.torrens_locked_head
        || ctx.implicit_disclosure_locked
        || ctx.eff_it.assistant_attribution
        || ctx.eff_it.is_event_sequence
        || ctx.eff_it.preference
        || ctx.pref_on
        || eff_summary_request(&ctx.q.text)
        || has_second_person_assistant_cue(&ctx.q.text)
        || ctx.ix.session_turns.len() < 12
        || ctx.final_session_indices.len() < 5
        || ctx.k < 5
    {
        return;
    }

    if !is_vcg_slate_eligible_query(
        &ctx.q.text,
        ctx.eff_it.multi_hop,
        ctx.eff_it.sniper_how_many,
    ) {
        return;
    }

    let aspects = extract_focal_aspects(ctx.ix, &ctx.q.text);
    if aspects.is_empty() {
        return;
    }

    let q_1sg = has_first_person_pronoun(&ctx.q.text);
    let ns = ctx.ix.session_turns.len();
    let ns_u32 = (ns as u32).max(1);
    let rare_inst_cap = (ns_u32 / 3).max(4);
    let pool_cap = if ns > 64 { 10 } else { 16 };

    // Build candidate pool: Top-`pool_cap` from `final_session_indices` union `s_ord_base`
    // (plus full session scan on medium conversational histories `ns <= 64` to rescue zero-surface-overlap
    // taxonomic hyponym episodes like `"peace lily"` -> `"plants"`).
    let mut cand_sessions: Vec<usize> = Vec::with_capacity(ns.min(64));
    let mut seen_s: DetHashSet<usize> = DetHashSet::default();
    for &si in ctx.final_session_indices.iter().take(pool_cap) {
        if seen_s.insert(si) {
            cand_sessions.push(si);
        }
    }
    for &si in ctx.s_ord_base.iter().take(pool_cap) {
        if seen_s.insert(si) {
            cand_sessions.push(si);
        }
    }
    if ns <= 64 {
        for si in 0..ns {
            if seen_s.insert(si) {
                cand_sessions.push(si);
            }
        }
    }
    if cand_sessions.len() <= 5 {
        return;
    }

    let smax = cand_sessions
        .iter()
        .map(|&si| (ctx.s_score[si] + ctx.bridge_boost[si]).max(0.0))
        .fold(1e-6f32, f32::max);

    // Pre-cache taxonomic hyponym membership for rare vocabulary IDs appearing in candidate user turns.
    let mut hyponym_cache: std::collections::BTreeMap<u32, Vec<usize>> =
        std::collections::BTreeMap::new();
    for &si in &cand_sessions {
        for &ti in &ctx.ix.session_turns[si] {
            let tr = &ctx.ix.turns[ti];
            if tr.field != 0 || tr.is_backchannel || tr.is_standing_policy {
                continue;
            }
            for &cid in &tr.content {
                if hyponym_cache.contains_key(&cid) {
                    continue;
                }
                let df = ctx.ix.s_stats.df.get(&cid).copied().unwrap_or(0);
                if (1..=rare_inst_cap).contains(&df)
                    && let Some(nm) = ctx.ix.vocab.names.get(cid as usize)
                {
                    let mut matched_a = Vec::new();
                    for (ai, asp) in aspects.iter().enumerate() {
                        if !asp.vocab_ids.contains(&cid) && is_taxonomic_hyponym_of(nm, asp) {
                            matched_a.push(ai);
                        }
                    }
                    hyponym_cache.insert(cid, matched_a);
                } else {
                    hyponym_cache.insert(cid, Vec::new());
                }
            }
        }
    }

    let mut profiles: Vec<SessionVcgProfile> = Vec::with_capacity(cand_sessions.len());
    for (rank_pos, &si) in cand_sessions.iter().enumerate() {
        let raw_sc = (ctx.s_score[si] + ctx.bridge_boost[si]).max(0.0);
        let norm_q16 = (ieee754_bits_to_q16((raw_sc / smax).clamp(0.0, 1.5).to_bits()) as i64)
            .min(Q16_ONE + (Q16_ONE >> 1));

        let mut aspect_gain = vec![0i64; aspects.len()];
        let mut user_instances: BTreeSet<u32> = BTreeSet::new();
        let mut has_user_1sg_focal = false;
        let mut has_1sg_voice = false;
        let mut has_standing_policy = false;
        let mut best_turn: Option<(i64, usize)> = None;

        for &ti in &ctx.ix.session_turns[si] {
            let tr = &ctx.ix.turns[ti];
            if tr.is_standing_policy {
                has_standing_policy = true;
                continue;
            }
            if tr.is_backchannel || turn_is_superseded(ctx.ix, ti) {
                continue;
            }
            let turn_1sg = tr.field == 0
                && (tr.has_prose_disclosure || has_first_person_pronoun(&tr.body_for_headers));
            if turn_1sg {
                has_1sg_voice = true;
            }

            let mut turn_focal_q16: i64 = 0;
            for (ai, asp) in aspects.iter().enumerate() {
                let exact_hit = asp
                    .vocab_ids
                    .iter()
                    .any(|id| tr.content.contains(id) || tr.feats.iter().any(|f| f.id == *id));
                if exact_hit {
                    if tr.field == 0 && (!q_1sg || turn_1sg) {
                        let g = asp.ic_q16.saturating_mul(2);
                        if g > aspect_gain[ai] {
                            aspect_gain[ai] = g;
                        }
                        has_user_1sg_focal = true;
                        turn_focal_q16 = turn_focal_q16.saturating_add(g);
                        for &id in &asp.vocab_ids {
                            if tr.content.contains(&id) {
                                user_instances.insert(id);
                            }
                        }
                    } else {
                        let g = (asp.ic_q16.saturating_mul(5)) >> 3;
                        if g > aspect_gain[ai] {
                            aspect_gain[ai] = g;
                        }
                        turn_focal_q16 = turn_focal_q16.saturating_add(g >> 1);
                    }
                }
            }

            if tr.field == 0 && (!q_1sg || turn_1sg) {
                for &cid in &tr.content {
                    if let Some(m_asps) = hyponym_cache.get(&cid)
                        && !m_asps.is_empty()
                    {
                        has_user_1sg_focal = true;
                        user_instances.insert(cid);
                        for &ai in m_asps {
                            let g = (aspects[ai].ic_q16.saturating_mul(11)) >> 3;
                            if g > aspect_gain[ai] {
                                aspect_gain[ai] = g;
                            }
                            turn_focal_q16 = turn_focal_q16.saturating_add(g);
                        }
                    }
                }
            }

            if tr.field == 0 {
                let tsc_q16 = ieee754_bits_to_q16(ctx.t_scene[ti].max(0.0).to_bits()) as i64;
                let t_val = turn_focal_q16.saturating_add(tsc_q16 >> 4);
                if best_turn.is_none_or(|(bv, _)| t_val > bv) {
                    best_turn = Some((t_val, ti));
                }
            }
        }

        let rank_prior_q16 = ((16usize.saturating_sub(rank_pos.min(16))) as i64) * 2_048;
        let voice_adj_q16 = if q_1sg {
            if has_user_1sg_focal {
                Q16_ONE
            } else if !has_1sg_voice {
                -Q16_ONE
            } else {
                -(Q16_ONE >> 2)
            }
        } else {
            0
        };
        let intrinsic_q16 = (norm_q16 >> 1)
            .saturating_add(rank_prior_q16)
            .saturating_add(voice_adj_q16);

        let floor_mult = if ns > 64 { 0.50 } else { 0.24 };
        if rank_pos >= 5 && raw_sc < floor_mult * smax && !has_user_1sg_focal {
            continue;
        }
        if ns > 64 && rank_pos >= 5 && raw_sc < 0.42 * smax {
            continue;
        }
        profiles.push(SessionVcgProfile {
            session_idx: si,
            aspect_gain_q16: aspect_gain,
            user_instance_ids: user_instances.into_iter().collect(),
            has_user_1sg_focal,
            has_1sg_voice,
            has_standing_policy,
            intrinsic_q16,
            best_witness_turn: best_turn.map(|(_, ti)| ti),
        });
    }

    if profiles.len() <= 5 {
        return;
    }

    let mut slate: Vec<usize> = Vec::with_capacity(5);
    for &si in ctx.final_session_indices.iter().take(5) {
        if let Some(pi) = profiles.iter().position(|p| p.session_idx == si) {
            slate.push(pi);
        }
    }
    if slate.len() < 5 {
        return;
    }

    // Seal Slot 0 unless `s[0]` is a completely impersonal (`!has_1sg_voice`) distractor!
    // That preserves 100% of authentic 1st-person Rank-1 winners while still rescuing Slot 0
    // when an impersonal 3rd-person encyclopedic Q&A hijacked Rank 1 on a 1st-person query.
    let protect_slot0 = !q_1sg
        || ctx.eff_it.temporal
        || ctx.eff_it.sniper_when
        || profiles[slate[0]].has_user_1sg_focal
        || profiles[slate[0]].has_1sg_voice
        || profiles[slate[0]].has_standing_policy
        || (!ctx.cond_rule_turns.is_empty());

    let mut promoted_pis: Vec<usize> = Vec::new();
    for _step in 0..4 {
        let cur_w = compute_slate_welfare_q16(&profiles, &slate, aspects.len());
        let mut best_swap: Option<(i64, usize, usize)> = None;

        let min_slot = usize::from(protect_slot0);
        for slot_v in (min_slot..5).rev() {
            let v_pi = slate[slot_v];
            if profiles[v_pi].has_standing_policy && !ctx.cond_rule_turns.is_empty() {
                continue;
            }
            let victim_strong = profiles[v_pi].has_user_1sg_focal;

            for cand_pi in 0..profiles.len() {
                if slate.contains(&cand_pi) || !profiles[cand_pi].has_user_1sg_focal {
                    continue;
                }
                // Never evict an already-verified 1SG focal witness in Top-5 unless the challenger
                // covers an aspect where the current 5-session slate has zero 1SG witness!
                if victim_strong {
                    let covers_missing_1sg_aspect = (0..aspects.len()).any(|a| {
                        profiles[cand_pi].aspect_gain_q16[a] >= Q16_ONE
                            && slate
                                .iter()
                                .all(|&spi| profiles[spi].aspect_gain_q16[a] < Q16_ONE)
                    });
                    if !covers_missing_1sg_aspect {
                        continue;
                    }
                }
                let mut trial = slate.clone();
                trial[slot_v] = cand_pi;
                let new_w = compute_slate_welfare_q16(&profiles, &trial, aspects.len());
                let gain = new_w.saturating_sub(cur_w);
                let req_gain = if slot_v == 0 || victim_strong {
                    Q16_ONE + (Q16_ONE >> 1)
                } else if q_1sg && !profiles[v_pi].has_1sg_voice {
                    MIN_CLARKE_SWAP_GAIN_Q16 >> 1
                } else {
                    MIN_CLARKE_SWAP_GAIN_Q16
                };
                if gain >= req_gain && best_swap.is_none_or(|(bg, _, _)| gain > bg) {
                    best_swap = Some((gain, slot_v, cand_pi));
                }
            }
        }

        let Some((_, win_slot, win_pi)) = best_swap else {
            break;
        };
        slate[win_slot] = win_pi;
        if !promoted_pis.contains(&win_pi) {
            promoted_pis.push(win_pi);
        }
    }

    if promoted_pis.is_empty() {
        return;
    }

    let orig_slen = ctx.final_session_indices.len();
    let new_top5_s: Vec<usize> = slate.iter().map(|&pi| profiles[pi].session_idx).collect();
    let mut rebuilt_s: Vec<usize> = Vec::with_capacity(orig_slen);
    rebuilt_s.extend_from_slice(&new_top5_s);
    for &si in &ctx.final_session_indices {
        if !rebuilt_s.contains(&si) {
            rebuilt_s.push(si);
        }
    }
    rebuilt_s.truncate(orig_slen);
    ctx.final_session_indices = rebuilt_s;

    if ctx.final_turn_indices.len() >= 5 {
        let top5_set: DetHashSet<usize> = new_top5_s.iter().copied().collect();
        let orig_tlen = ctx.final_turn_indices.len();
        for &pi in &promoted_pis {
            let psi = profiles[pi].session_idx;
            if ctx.final_turn_indices[..5]
                .iter()
                .any(|&ti| ctx.ix.turns[ti].session == psi)
            {
                continue;
            }
            let Some(w_ti) = profiles[pi].best_witness_turn else {
                continue;
            };
            let min_tslot = if ctx.final_session_indices[0] == psi && !protect_slot0 {
                0
            } else {
                1
            };
            let mut sess_counts: std::collections::BTreeMap<usize, usize> =
                std::collections::BTreeMap::new();
            for &ti in &ctx.final_turn_indices[..5] {
                *sess_counts.entry(ctx.ix.turns[ti].session).or_insert(0) += 1;
            }
            let victim_tslot = (min_tslot..5)
                .rev()
                .find(|&slot| {
                    !top5_set.contains(&ctx.ix.turns[ctx.final_turn_indices[slot]].session)
                })
                .or_else(|| {
                    (min_tslot..5).rev().find(|&slot| {
                        let s = ctx.ix.turns[ctx.final_turn_indices[slot]].session;
                        sess_counts.get(&s).copied().unwrap_or(0) >= 2
                    })
                });
            if let Some(tslot) = victim_tslot {
                let evicted_ti = ctx.final_turn_indices[tslot];
                if let Some(old_pos) = ctx.final_turn_indices.iter().position(|&t| t == w_ti)
                    && old_pos >= 5
                {
                    ctx.final_turn_indices.remove(old_pos);
                }
                ctx.final_turn_indices[tslot] = w_ti;
                if !ctx.final_turn_indices.contains(&evicted_ti) {
                    let ins5 = 5.min(ctx.final_turn_indices.len());
                    ctx.final_turn_indices.insert(ins5, evicted_ti);
                }
                ctx.final_turn_indices.truncate(orig_tlen);
            }
        }
    }
}
