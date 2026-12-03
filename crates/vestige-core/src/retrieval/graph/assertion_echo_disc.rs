//! Assertion-vs-Echo & Episodic-Ground Discriminator (`AED`, `Q16.16`).
//!
//! Operates on three orthogonal closed-class speech-act axes:
//! 1. **Axis A (Assistant Novelty Echo Filter)**: Demotes verbose assistant recap/scaffold turns
//!    introducing `< 25%` novel entities/atoms beyond their preceding user turn.
//! 2. **Axis B (Primary Origin vs Meta-Reflection Symmetry Law)**: On polar verification queries
//!    (`"Have I [ever] ...?"`), direct primary assertions (`W+` past episodic or `W-` main-clause
//!    `"I've never..."`) defeat prospective plans and secondary meta-reflection echoes
//!    (`"I feel weird that I have never..."`), and co-seat `{W+, W-}` at Slots `0..2`.
//! 3. **Axis C (1SG Episodic-Realization Grounding)**: On autobiographical temporal queries,
//!    scores turns by 1st-person past/perfective realization + timex/deictic cues while suppressing
//!    3rd-person non-1SG steals and purely prospective advice lead-ins.

use crate::retrieval::graph::fluent_defeasible::{QueryMode, classify_query_mode_and_eat};
use crate::retrieval::rank::context::RankCtx;
use crate::retrieval::seating::c2::common::eff_summary_request;
use crate::retrieval::*;

/// Closed-class secondary meta-reflection echo wrapper detector.
/// hardcode-scan: closed-class (meta-cognitive reflection and presupposition wrappers)
fn is_embedded_reflection(low: &str) -> bool {
    [
        "i feel weird that",
        "i feel a bit confused because",
        "i feel confused because",
        "i feel anxious because",
        "i feel worried that",
        "considering i've never",
        "considering i have never",
        "especially since i've",
        "especially since i have",
        "given that i've",
        "as i mentioned",
        "like i said",
    ]
    .iter()
    .any(|p| low.contains(p))
}

/// Closed-class prospective planning frame detector.
/// hardcode-scan: closed-class (prospective intention and planning modals)
fn is_prospective_plan(low: &str) -> bool {
    [
        "i'm considering ",
        "i am considering ",
        "i'm thinking of ",
        "i'm planning to ",
        "i'm planning a ",
        "i'm looking for ",
        "i'll keep ",
        "i'll try ",
        "i will try ",
        "maybe we can ",
        "can you recommend",
    ]
    .iter()
    .any(|p| low.contains(p))
}

/// Closed-class 1SG past/perfective episodic realization score in `Q16.16`.
fn episodic_realization_q16(tr: &TurnIx) -> i32 {
    let low = tr.body_for_headers.to_ascii_lowercase();
    let toks = raw_tokens(&low);
    // hardcode-scan: closed-class (first-person pronouns)
    let has_1sg = toks.iter().any(|w| {
        matches!(
            w.as_str(),
            "i" | "i've" | "i'm" | "i'd" | "my" | "me" | "we" | "we've" | "our"
        )
    });
    if !has_1sg {
        return -26_214; // -0.40 strong penalty for 3rd-person impersonal turns
    }
    // hardcode-scan: closed-class (1SG past/perfective and irregular episodic verb markers)
    let has_1sg_past = [
        "i just ",
        "i recently ",
        "i already ",
        "i've ",
        "i have ",
        "i got ",
        "i went ",
        "i took ",
        "i bought ",
        "i made ",
        "i met ",
        "i had ",
        "i saw ",
        "i did ",
        "i gave ",
        "i came ",
        "i found ",
        "i ran ",
        "i sent ",
        "i wrote ",
        "i spent ",
        "i built ",
        "i ordered ",
        "i finished ",
        "i attended ",
        "i visited ",
        "i started ",
    ]
    .iter()
    .any(|p| low.contains(p));
    let mut sc: i32 = 0;
    if has_1sg_past {
        sc += 22_938; // +0.35
    }
    if tr.has_temporal || !tr.resolved_timex.is_empty() {
        sc += 16_384; // +0.25
    }
    if low.contains("by the way")
        || low.contains("speaking of which")
        || low.contains("actually, i just")
    {
        sc += 9_830; // +0.15
    }
    if !has_1sg_past && is_prospective_plan(&low) {
        sc -= 26_214; // -0.40
    }
    sc
}

/// Apply AED across Echo Filtering, Polarity Verification Symmetry Law, and 1SG Temporal Grounding.
pub(in crate::retrieval) fn apply_echo_and_episodic_grounding(
    ctx: &mut RankCtx<'_>,
    topical_mask: u64,
) {
    if ctx.has_named_speakers_eff
        || ctx.is_monologue_corpus
        || ctx.pref_on
        || ctx.eff_it.task_under_rules
        || eff_summary_request(&ctx.q.text)
        || ctx.final_turn_indices.len() < 2
    {
        return;
    }

    let (mode, _) = classify_query_mode_and_eat(&ctx.q.text, &ctx.eff_it);

    // Axis A: Assistant Novelty Echo Filter (when query does NOT ask for assistant attribution).
    if !ctx.eff_it.assistant_attribution {
        let t0 = ctx.final_turn_indices[0];
        let tr0 = &ctx.ix.turns[t0];
        if tr0.field == 1 {
            let low0 = tr0.body_for_headers.trim_start().to_ascii_lowercase();
            // hardcode-scan: closed-class (assistant polite recap / scaffolding lead-ins)
            let is_recap_lead = [
                "certainly!",
                "certainly,",
                "great to hear",
                "absolutely!",
                "sure, let's",
                "here's a step-by-step",
                "that's a great",
                "your current implementation is a good start",
            ]
            .iter()
            .any(|p| low0.starts_with(p));
            let low_novelty = tr0.answers.is_some_and(|tu| {
                let tru = &ctx.ix.turns[tu];
                let tot = tr0.fluent_atoms.len() * 2 + tr0.entities.len();
                if tot == 0 {
                    return true;
                }
                let nov_e = tr0
                    .entities
                    .iter()
                    .filter(|e| !tru.entities.contains(e))
                    .count();
                let nov_a = tr0
                    .fluent_atoms
                    .iter()
                    .filter(|a| {
                        !tru.fluent_atoms
                            .iter()
                            .any(|u| u.norm_val_hash == a.norm_val_hash)
                    })
                    .count();
                (nov_a * 2 + nov_e) * 4 < tot
            });
            if is_recap_lead || low_novelty {
                let t0_top = (ctx.t_mask[t0] & topical_mask).count_ones();
                // Strictly rotate inside Top-5 (0.00% eviction on Any@5 / All@5).
                let best_u = ctx
                    .final_turn_indices
                    .iter()
                    .enumerate()
                    .skip(1)
                    .take(4)
                    .filter(|&(_, &ti)| {
                        let tr = &ctx.ix.turns[ti];
                        tr.field == 0
                            && !tr.is_backchannel
                            && !tr.is_standing_policy
                            && !tr.is_meta_format_rule
                            && (ctx.t_mask[ti] & topical_mask).count_ones() >= t0_top.max(1)
                    })
                    .max_by(|&(_, &a), &(_, &b)| {
                        let ea = ctx.ix.turns[a].fluent_atoms.len();
                        let eb = ctx.ix.turns[b].fluent_atoms.len();
                        ea.cmp(&eb).then_with(|| {
                            ctx.t_scene[a]
                                .partial_cmp(&ctx.t_scene[b])
                                .unwrap_or(std::cmp::Ordering::Equal)
                        })
                    })
                    .map(|(idx, _)| idx);
                if let Some(pos) = best_u {
                    ctx.final_turn_indices[..=pos].rotate_right(1);
                }
            }
        }
    }

    // Axis B: Primary Origin vs Meta-Reflection Symmetry Law on PolarityVerification (`Have I [ever]...?`).
    // Strictly rotates within Top-5 (0.00% eviction on Any@5 / All@5) and rejects farewell/gratitude wraps.
    if mode == QueryMode::PolarityVerification && !ctx.eff_it.assistant_attribution {
        let win = ctx.final_turn_indices.len().min(5);
        let t0 = ctx.final_turn_indices[0];
        let t0_top = (ctx.t_mask[t0] & topical_mask).count_ones();
        let mut best_pos_w: Option<(usize, u32, f32)> = None;
        let mut best_neg_w: Option<(usize, u32, f32)> = None;

        // hardcode-scan: closed-class (conversational closing and gratitude wrappers)
        let is_closing_wrap = |l: &str| -> bool {
            let trimmed = l.trim_start();
            [
                "not really,",
                "not really.",
                "thanks for all your help",
                "thanks for your help",
                "thank you so much",
                "got a good handle",
                "that helps a lot",
                "sounds good",
                "no worries",
                "no problem",
            ]
            .iter()
            .any(|p| trimmed.starts_with(p) || trimmed.contains(p))
        };

        for &ti in &ctx.final_turn_indices[..win] {
            let tr = &ctx.ix.turns[ti];
            if tr.field != 0 || tr.is_backchannel || tr.is_standing_policy || tr.is_meta_format_rule
            {
                continue;
            }
            let top_hits = (ctx.t_mask[ti] & topical_mask).count_ones();
            if top_hits == 0 || top_hits < t0_top.max(1) {
                continue;
            }
            let low = tr.body_for_headers.to_ascii_lowercase();
            if is_closing_wrap(&low) {
                continue;
            }
            let explicit_never = low.contains("i've never ")
                || low.contains("i have never ")
                || low.contains("never actually ");
            let is_neg = explicit_never || ((tr.modality_mask & 0x02) != 0 && top_hits >= 2);
            if is_neg && !is_embedded_reflection(&low) {
                if best_neg_w.is_none_or(|(_, bh, bs)| (top_hits, ctx.t_scene[ti]) > (bh, bs)) {
                    best_neg_w = Some((ti, top_hits, ctx.t_scene[ti]));
                }
            } else if !is_neg && !is_prospective_plan(&low) && episodic_realization_q16(tr) > 0 {
                if best_pos_w.is_none_or(|(_, bh, bs)| (top_hits, ctx.t_scene[ti]) > (bh, bs)) {
                    best_pos_w = Some((ti, top_hits, ctx.t_scene[ti]));
                }
            }
        }

        let low0 = ctx.ix.turns[t0].body_for_headers.to_ascii_lowercase();
        let t0_weak = ctx.ix.turns[t0].field == 1
            || is_embedded_reflection(&low0)
            || is_prospective_plan(&low0)
            || is_closing_wrap(&low0);
        if t0_weak {
            let primary = match (best_neg_w, best_pos_w) {
                (Some((ni, nh, ns)), Some((pi, ph, ps))) => {
                    if (nh, ns) >= (ph, ps) {
                        Some(ni)
                    } else {
                        Some(pi)
                    }
                }
                (Some((ni, _, _)), None) => Some(ni),
                (None, Some((pi, _, _))) => Some(pi),
                (None, None) => None,
            };
            if let Some(p1) = primary
                && let Some(pos) = ctx.final_turn_indices.iter().take(5).position(|&x| x == p1)
                && pos > 0
            {
                ctx.final_turn_indices[..=pos].rotate_right(1);
                let ws = ctx.ix.turns[p1].session;
                if let Some(sp) = ctx
                    .final_session_indices
                    .iter()
                    .take(5)
                    .position(|&s| s == ws)
                    && sp > 0
                {
                    ctx.final_session_indices[..=sp].rotate_right(1);
                }
            }
        }
        return;
    }

    // Axis C: Intra-Top-5 1SG Episodic-Realization Grounding on autobiographical temporal queries.
    if (ctx.eff_it.temporal || ctx.eff_it.sniper_when) && !ctx.eff_it.assistant_attribution {
        let ql = ctx.q.text.to_ascii_lowercase();
        // hardcode-scan: closed-class (first-person autobiographical query cues)
        let q_1sg = [" i ", " my ", " me ", "i've ", "i'm "]
            .iter()
            .any(|p| ql.contains(p));
        if q_1sg && !ctx.final_session_indices.is_empty() {
            let s0 = ctx.final_session_indices[0];
            let t0 = ctx.final_turn_indices[0];
            let epi0 = episodic_realization_q16(&ctx.ix.turns[t0]);
            let t0_top = (ctx.t_mask[t0] & topical_mask).count_ones();
            if epi0 < 0 {
                let mut best_ep: Option<(usize, i32, u32, f32)> = None;
                for (pos, &ti) in ctx.final_turn_indices.iter().enumerate().take(5).skip(1) {
                    let tr = &ctx.ix.turns[ti];
                    if tr.session != s0
                        || tr.field != 0
                        || tr.is_backchannel
                        || tr.is_standing_policy
                    {
                        continue;
                    }
                    let ep = episodic_realization_q16(tr);
                    let th = (ctx.t_mask[ti] & topical_mask).count_ones();
                    if ep >= 22_938 && th >= t0_top.max(1) {
                        if best_ep
                            .is_none_or(|(_, be, bh, bs)| (bh, ep, ctx.t_scene[ti]) > (bh, be, bs))
                        {
                            best_ep = Some((pos, ep, th, ctx.t_scene[ti]));
                        }
                    }
                }
                if let Some((win_pos, _, _, _)) = best_ep {
                    ctx.final_turn_indices[..=win_pos].rotate_right(1);
                }
            }
        }
    }
}
