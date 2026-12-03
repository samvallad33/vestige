//! Span-Anchored Expected Answer-Type (`EAT`) Slot-Density & Polarity Calibrator (`Q16.16`).
//!
//! Computes kernelized local answer-slot surprisal strictly anchored to each candidate's WSDM
//! high-IC span `[anchor_lo, anchor_hi]` (radius `R_slot = 16`), with strict Answer-Novelty
//! filtering (echoed query numbers/entities contribute 0) and Polarity/Negation witnessing.

use crate::retrieval::lexical::scope_burst_mdl_q16::TurnSpanMdl;
use crate::retrieval::*;

const Q16: u64 = 65_536;
const R_SLOT: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::retrieval) enum EatSlotKind {
    None,
    TimePoint,
    QuantityMeasure,
    PolarContradiction,
    Person,
    Location,
    NamedEntity,
    PreferenceConstraint,
    CausalMethod,
}

/// Closed-class grammatical EAT detector (zero open-class wordlists).
pub(in crate::retrieval) fn detect_eat_spec(q_text: &str, eff_it: &QueryIntent) -> EatSlotKind {
    let ql = q_text.trim().to_ascii_lowercase();
    if eff_it.preference {
        return EatSlotKind::PreferenceConstraint;
    }
    if ql.starts_with("have i ") || ql.starts_with("did i ever ") || ql.contains("have i ever ") {
        return EatSlotKind::PolarContradiction;
    }
    if eff_it.sniper_when
        || ql.starts_with("when ")
        || ql.contains("what date")
        || ql.contains("deadline")
    {
        return EatSlotKind::TimePoint;
    }
    if eff_it.sniper_how_many
        || ql.starts_with("how much ")
        || ql.starts_with("how many ")
        || ql.starts_with("how long ")
        || ql.starts_with("how old ")
        || ql.contains("percentage")
        || ql.contains("quota")
        || ql.contains("ratio")
        || ql.contains("score")
        || ql.contains("price")
        || ql.contains("cost")
        || ql.contains("total ")
    {
        return EatSlotKind::QuantityMeasure;
    }
    if ql.starts_with("who ") || ql.starts_with("whose ") || ql.starts_with("whom ") {
        return EatSlotKind::Person;
    }
    if eff_it.sniper_where || ql.starts_with("where ") {
        return EatSlotKind::Location;
    }
    if eff_it.sniper_why
        || ql.starts_with("why ")
        || (eff_it.assistant_attribution && ql.starts_with("how "))
    {
        return EatSlotKind::CausalMethod;
    }
    if ql.starts_with("which ")
        || ql.starts_with("what type ")
        || ql.starts_with("what kind ")
        || ql.starts_with("what brand ")
        || ql.starts_with("what is the name")
    {
        return EatSlotKind::NamedEntity;
    }
    EatSlotKind::None
}

#[inline]
fn dist_to_span(pos: usize, lo: usize, hi: usize) -> usize {
    if pos < lo {
        lo - pos
    } else if pos > hi {
        pos - hi
    } else {
        0
    }
}

/// Score a candidate turn pool by span-anchored local EAT slot density in `Q16.16`.
pub(in crate::retrieval) fn score_turn_pool_eat_density_q16(
    ix: &Index,
    q_text: &str,
    eff_it: &QueryIntent,
    pool: &[usize],
    spans: &[TurnSpanMdl],
) -> Vec<u64> {
    let n = pool.len();
    if n == 0 {
        return Vec::new();
    }
    let kind = detect_eat_spec(q_text, eff_it);
    if kind == EatSlotKind::None {
        return vec![0u64; n];
    }

    // Collect query tokens to enforce Answer Novelty (never credit echoed query numbers/entities).
    let q_words: DetHashSet<String> = raw_tokens(q_text).into_iter().collect();
    let mut q_ids: DetHashSet<u32> = DetHashSet::default();
    for w in &q_words {
        if let Some(id) = ix.vocab.get(w) {
            q_ids.insert(id);
        }
    }

    let mut scores = vec![0u64; n];
    for i in 0..n {
        let ti = pool[i];
        let tr = &ix.turns[ti];
        let sp = spans.get(i).copied().unwrap_or_default();
        let mut psi_raw: u64 = 0;

        let kernel_w = |pos: usize| -> u64 {
            if !sp.has_anchor {
                return Q16 >> 1;
            }
            let d = dist_to_span(pos, sp.anchor_lo, sp.anchor_hi);
            if d >= R_SLOT {
                0
            } else {
                ((R_SLOT - d) as u64 * Q16) / R_SLOT as u64
            }
        };

        match kind {
            EatSlotKind::TimePoint => {
                if !tr.resolved_timex.is_empty() || tr.form_clock {
                    psi_raw = psi_raw.saturating_add(Q16);
                }
                if tr.has_temporal {
                    psi_raw = psi_raw.saturating_add(Q16 >> 1);
                }
            }
            EatSlotKind::QuantityMeasure => {
                for (pos, &(ex_id, _)) in tr.seq.iter().enumerate() {
                    if q_ids.contains(&ex_id) {
                        continue;
                    }
                    let name = ix
                        .vocab
                        .names
                        .get(ex_id as usize)
                        .map(String::as_str)
                        .unwrap_or("");
                    if name.bytes().any(|b| b.is_ascii_digit()) && !name.starts_with('v') {
                        psi_raw = psi_raw.saturating_add(kernel_w(pos));
                    }
                }
                if psi_raw == 0 && (tr.has_numeric || tr.form_digit) {
                    psi_raw = Q16 >> 2;
                }
            }
            EatSlotKind::PolarContradiction => {
                if (tr.modality_mask & 0x02) != 0 {
                    psi_raw = psi_raw.saturating_add(Q16.saturating_mul(3) >> 1);
                }
                let low = tr.body_for_headers.to_ascii_lowercase();
                if low.contains("i've never") || low.contains("i have never") {
                    psi_raw = psi_raw.saturating_add(Q16);
                }
            }
            EatSlotKind::Person | EatSlotKind::NamedEntity => {
                for (pos, &(ex_id, _)) in tr.seq.iter().enumerate() {
                    if !q_ids.contains(&ex_id) && tr.entities.contains(&ex_id) {
                        psi_raw = psi_raw.saturating_add(kernel_w(pos));
                    }
                }
            }
            EatSlotKind::Location => {
                if tr.has_spatial {
                    psi_raw = psi_raw.saturating_add(Q16 >> 1);
                }
                for (pos, &(ex_id, _)) in tr.seq.iter().enumerate() {
                    if !q_ids.contains(&ex_id) && tr.entities.contains(&ex_id) {
                        psi_raw = psi_raw.saturating_add(kernel_w(pos));
                    }
                }
            }
            EatSlotKind::PreferenceConstraint => {
                if tr.has_pref_clause {
                    psi_raw = psi_raw.saturating_add(Q16.saturating_mul(3) >> 1);
                } else if tr.is_personal_constraint && !tr.is_meta_format_rule {
                    psi_raw = psi_raw.saturating_add(Q16);
                }
            }
            EatSlotKind::CausalMethod => {
                if tr.has_causal {
                    psi_raw = psi_raw.saturating_add(Q16);
                }
                if eff_it.assistant_attribution && tr.list_item_count >= 2 {
                    psi_raw = psi_raw.saturating_add(Q16 >> 1);
                }
            }
            EatSlotKind::None => {}
        }

        // BM25-style saturation: psi / (psi + kappa)
        let sat = if psi_raw > 0 {
            ((psi_raw as u128 * Q16 as u128) / (psi_raw.saturating_add(Q16) as u128)) as u64
        } else {
            0
        };
        scores[i] = sat;
    }

    // Current-state freshness coupling (+0..16% tie-breaker strictly among positive-EAT turns).
    if eff_it.current_state && !eff_it.is_event_sequence {
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_key(|&i| (ix.session_ts[ix.turns[pool[i]].session], pool[i]));
        for (rank_ts, &i) in order.iter().enumerate() {
            if scores[i] > 0 {
                let bonus = ((rank_ts as u64) * 10_486) / n.max(1) as u64; // up to +0.16
                scores[i] = ((scores[i] as u128 * (Q16 + bonus) as u128) >> 16) as u64;
            }
        }
    }

    scores
}
