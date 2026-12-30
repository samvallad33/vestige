//! GhostCurrent — Arbitrary-Depth Absorbing Kirchhoff–MDL Multi-Hop Engine (Q16.16) Replaces depth-capped 2-hop heuristics with a single principled integer electrical-network and Rissanen MDL solver: 1. **Epistemic Deficit Gate**: seals Slot 0 on solved single-hop queries (zero regression), opens strictly on coverage/type/supersession/multi-hop epistemic deficits.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap};

use crate::retrieval::graph::ghostlink_dgs::{Q16, integer_sqrt, ochiai_divergence_q16};
use crate::retrieval::graph::supersession::turn_is_superseded;
use crate::retrieval::seating::at1_scorer_q16::{
    QueryAt1Spec, build_query_at1_spec, eval_li_roth_turn,
};
use crate::retrieval::{Index, Query, QueryIntent, QueryPlan};

#[path = "ghostcurrent_mdl_q16/inject_q16.rs"]
mod inject_q16;
#[path = "ghostcurrent_mdl_q16/search_q16.rs"]
mod search_q16;
pub(in crate::retrieval) use inject_q16::*;
pub(in crate::retrieval) use search_q16::*;

const TIER_ENTITY: u64 = 128;
const TIER_SUPERSEDE: u64 = 112;
const TIER_CONTENT: u64 = 72;
const TIER_BRIDGE: u64 = 56;

const MAX_SETTLED: usize = 128;
const MAX_HOPS: u8 = 6;
const MAX_SUP_HOPS: u8 = 16;
const MAX_SEED_TURNS: usize = 8;
const MAX_NEIGHBORS_PER_CARRIER: usize = 10;
const HOP_MDL_COST_Q16: u64 = 2_048; // 0.03125 Q16 per hop beyond hop 1
const MIN_CURRENT_Q16: u64 = 1_024; // 0.015625 Q16 pruning floor
const SUP_FORWARD_DECAY_Q16: u64 = 62_259; // 0.95 Q16 per supersession link
const BELNAP_BOTH_TAU_Q16: u64 = 16_384; // 0.25 Q16 threshold for Belnap Both witness detection (#853)
pub(in crate::retrieval) const GROUND_FLOOR_Q16: u64 = 4_096; // 0.0625 Q16 open-circuit grounding floor (#855)
const NO_CARRIER: u32 = u32::MAX;
const VIRT_Q_CARRIER: u32 = u32::MAX - 1;
const SUPERSEDE_CARRIER: u32 = u32::MAX - 2;

/// Map existing WH-slot bitmask to a human-readable slot label for `#855` Open-Circuit Back-EMF.
pub(in crate::retrieval) fn wh_slot_type_label(q_text: &str) -> Option<&'static str> {
    let bits = crate::retrieval::wh_slots(q_text);
    if (bits & crate::retrieval::WH_PLACE) != 0 {
        Some("LOC")
    } else if (bits & crate::retrieval::WH_PERSON) != 0 {
        Some("HUM")
    } else if (bits & crate::retrieval::WH_TIME) != 0 {
        Some("TIME")
    } else if (bits & crate::retrieval::WH_QTY) != 0 {
        Some("NUM")
    } else if (bits & crate::retrieval::WH_CAUSE) != 0 {
        Some("CAUSE")
    } else {
        None
    }
}

/// Closed-class epistemic contradiction / audit query detector (`#853`).
pub(in crate::retrieval) fn is_contradiction_or_audit_query(q_text: &str) -> bool {
    let low = q_text.to_ascii_lowercase();
    low.contains("contradict")
        || low.contains("inconsisten")
        || low.contains("conflict")
        || low.contains("discrepanc")
        || low.contains("disagree")
        || low.contains("changed their mind")
        || low.contains("refut")
}

/// Closed-class negative-polarity query detector (`#853`).
pub fn query_is_negated(q_text: &str) -> bool {
    let low = q_text.to_ascii_lowercase();
    if low.contains("didn't")
        || low.contains("doesn't")
        || low.contains("don't")
        || low.contains("no longer")
    {
        return true;
    }
    low.split(|c: char| !c.is_ascii_alphabetic())
        .any(|tok| tok == "not" || tok == "never")
}

#[inline]
fn turn_is_negated(ix: &Index, ti: usize) -> bool {
    (ix.turns[ti].modality_mask & 0x02) != 0
}

/// Compact output of GhostCurrent stored on `RankCtx` across Stages 11 and 12.
#[derive(Default, Clone)]
pub(in crate::retrieval) struct GhostCurrentResult {
    pub(in crate::retrieval) deficit_fired: bool,
    pub(in crate::retrieval) can_override_slot0: bool,
    pub(in crate::retrieval) sup_live_leaf_of_h0: Option<usize>,
    pub(in crate::retrieval) ranked_targets: Vec<(usize, u64)>,
    pub(in crate::retrieval) target_scores: BTreeMap<usize, u64>,
    /// AC GhostCurrent (`#853`): per-target Belnap 2-channel admittance `(g_true_q16, g_false_q16)`.
    pub(in crate::retrieval) target_admittance: BTreeMap<usize, (u64, u64)>,
    /// AC GhostCurrent (`#853`): `(v_thesis, v_antithesis)` co-seating pair when Belnap `Both` fires.
    pub(in crate::retrieval) belnap_dual_pair: Option<(usize, usize)>,
    pub(in crate::retrieval) witness_spine: Vec<usize>,
    /// Proof-carrying Strata outcome receipt IDs traversed along `witness_spine` (`#854`).
    pub(in crate::retrieval) witness_receipt_ids: Vec<String>,
    /// Open-Circuit Back-EMF (`#855`): highest absorbed Kirchhoff current on any live sufficient sink.
    pub(in crate::retrieval) best_absorbed_q16: u64,
    /// Open-Circuit Back-EMF (`#855`): residual MDL energy `Q16 - min(best_absorbed_q16, Q16)`.
    pub(in crate::retrieval) best_mdl_energy_q16: u64,
    /// Open-Circuit Back-EMF (`#855`): true when Slot 0 fails sufficiency AND current fails to ground.
    pub(in crate::retrieval) open_circuit: bool,
    /// Open-Circuit Back-EMF (`#855`): turn index of ungrounded frontier node `u_frontier`.
    pub(in crate::retrieval) frontier_turn_idx: Option<usize>,
    /// Open-Circuit Back-EMF (`#855`): uncovered query term groups along the partial chain.
    pub(in crate::retrieval) missing_query_groups: Vec<String>,
    /// Open-Circuit Back-EMF (`#855`): unresolved WH answer slot label if required by query.
    pub(in crate::retrieval) unresolved_slot_type: Option<&'static str>,
}

/// Read-only inputs to `run_ghostcurrent_mdl_q16`.
pub(in crate::retrieval) struct GhostCurrentInput<'a> {
    pub(in crate::retrieval) ix: &'a Index,
    pub(in crate::retrieval) plan: &'a QueryPlan,
    pub(in crate::retrieval) q: &'a Query,
    pub(in crate::retrieval) eff_it: &'a QueryIntent,
    pub(in crate::retrieval) t_own: crate::retrieval::rank::context::Q16Scores<'a>,
    pub(in crate::retrieval) t_exact_mask: &'a [u64],
    pub(in crate::retrieval) final_turn_indices: &'a [usize],
    pub(in crate::retrieval) q_group_mask: u64,
    pub(in crate::retrieval) q_group_cnt: usize,
    pub(in crate::retrieval) deficit_a: bool,
    pub(in crate::retrieval) deficit_b: bool,
    pub(in crate::retrieval) is_encyclopedic_multi_doc: bool,
}

/// Stage-11 direct Top-5 injection context.
pub(in crate::retrieval) struct GhostCurrentStage11Ctx<'a> {
    pub(in crate::retrieval) ix: &'a Index,
    pub(in crate::retrieval) eff_it: &'a QueryIntent,
    pub(in crate::retrieval) pref_on: bool,
    pub(in crate::retrieval) res: &'a GhostCurrentResult,
    pub(in crate::retrieval) t_exact_mask: &'a [u64],
    pub(in crate::retrieval) q_group_mask: u64,
    pub(in crate::retrieval) deficit_a: bool,
    pub(in crate::retrieval) smax_q16: u64,
    pub(in crate::retrieval) k: usize,
    pub(in crate::retrieval) final_turn_indices: &'a mut Vec<usize>,
    pub(in crate::retrieval) t_scene: crate::retrieval::rank::context::Q16ScoresMut<'a>,
    pub(in crate::retrieval) bridge_boost: crate::retrieval::rank::context::Q16ScoresMut<'a>,
}

/// Stage-12 post-AT1 Slot-0 & witness-spine co-seating context.
pub(in crate::retrieval) struct GhostCurrentSlot0Ctx<'a> {
    pub(in crate::retrieval) ix: &'a Index,
    pub(in crate::retrieval) plan: &'a QueryPlan,
    pub(in crate::retrieval) q: &'a Query,
    pub(in crate::retrieval) eff_it: &'a QueryIntent,
    pub(in crate::retrieval) pref_on: bool,
    pub(in crate::retrieval) deficit_a: bool,
    pub(in crate::retrieval) res: &'a GhostCurrentResult,
    pub(in crate::retrieval) t_own: crate::retrieval::rank::context::Q16Scores<'a>,
    pub(in crate::retrieval) t_mask: &'a [u64],
    pub(in crate::retrieval) t_exact_mask: &'a [u64],
    pub(in crate::retrieval) q_group_mask: u64,
    pub(in crate::retrieval) k: usize,
    pub(in crate::retrieval) final_turn_indices: &'a mut Vec<usize>,
    pub(in crate::retrieval) final_session_indices: &'a mut Vec<usize>,
}

/// Pure-integer logarithmic hub conductance in Q16.16.
#[inline]
pub(in crate::retrieval) fn hub_conductance_q16(tier_w: u64, df: u32) -> u64 {
    let d = (df as u64).max(1);
    let log2_p1 = (64 - d.leading_zeros()) as u64;
    let sq = integer_sqrt(d.saturating_mul(Q16)).max(1);
    let num = (tier_w as u128)
        .saturating_mul(Q16 as u128)
        .saturating_mul(Q16 as u128);
    let den = (sq as u128)
        .saturating_mul(log2_p1 as u128)
        .saturating_mul(128u128)
        .max(1);
    (num / den).min(Q16 as u128) as u64
}

/// Series conductance `(g1 * g2) / (g1 + g2)` in Q16.16.
#[inline]
fn series_conductance_q16(g1: u64, g2: u64) -> u64 {
    let sum = (g1 as u128).saturating_add(g2 as u128);
    if sum == 0 {
        return 0;
    }
    ((g1 as u128).saturating_mul(g2 as u128) / sum) as u64
}

#[derive(Clone, Eq, PartialEq)]
struct SearchState {
    conductance_q16: u64,
    depth: u8,
    sup_hops: u8,
    turn: usize,
    last_carrier: u32,
    origin_sess: usize,
    path_idx: usize,
    /// AC GhostCurrent (`#853`): false = constructive truth channel (`G_t`), true = refuted / negated / analepsis-clashing falsity channel (`G_f`).
    polarity_false: bool,
    /// Reichenbach temporal phase `theta_time in {-1, 0, +1}` of current turn's session.
    phase: i8,
}

impl Ord for SearchState {
    fn cmp(&self, other: &Self) -> Ordering {
        self.conductance_q16
            .cmp(&other.conductance_q16)
            .then_with(|| other.depth.cmp(&self.depth))
            .then_with(|| other.turn.cmp(&self.turn))
            .then_with(|| self.polarity_false.cmp(&other.polarity_false))
    }
}

impl PartialOrd for SearchState {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

struct PathNode {
    turn: usize,
    parent: Option<usize>,
    receipt_ids: Vec<String>,
    /// Cumulative exact query-group mask covered along path `Q ~> turn` (`#855`).
    solved_mask: u64,
}

/// Run the full GhostCurrent absorbing Kirchhoff–MDL solver.
pub(in crate::retrieval) fn run_ghostcurrent_mdl_q16(
    inp: &GhostCurrentInput<'_>,
) -> GhostCurrentResult {
    let nt = inp.ix.turns.len();
    if nt < 2 || inp.final_turn_indices.is_empty() {
        return GhostCurrentResult::default();
    }
    if inp.is_encyclopedic_multi_doc && !inp.deficit_a {
        return GhostCurrentResult::default();
    }

    let t_own_q16: Vec<u64> = inp.t_own.to_u64_vec();
    let spec = build_query_at1_spec(inp.ix, inp.plan, inp.q);
    let (deficit_fired, can_override_slot0) =
        evaluate_epistemic_deficit_gate(inp, &spec, &t_own_q16);
    if !deficit_fired {
        return GhostCurrentResult::default();
    }

    let fwd_sup = build_forward_supersession(inp.ix);
    // Walk exact forward revision chain strictly from Slot-0 `h0` to its terminal live leaf.
    let sup_live_leaf_of_h0 = inp.final_turn_indices.first().copied().and_then(|h0| {
        if !turn_is_superseded(inp.ix, h0) {
            return None;
        }
        let mut cur = h0;
        let mut seen: Vec<usize> = vec![h0];
        for _ in 0..MAX_SUP_HOPS {
            let Some(nexts) = fwd_sup.get(&cur) else {
                break;
            };
            let Some(&nxt) = nexts.iter().rev().find(|&&n| !seen.contains(&n)) else {
                break;
            };
            seen.push(nxt);
            cur = nxt;
            if !turn_is_superseded(inp.ix, cur) {
                return Some(cur);
            }
        }
        None
    });
    let max_df = ((nt as u64 * 12) / 100).max(8).min(64) as u32;
    let max_own = inp
        .final_turn_indices
        .iter()
        .take(MAX_SEED_TURNS)
        .map(|&ti| t_own_q16.get(ti).copied().unwrap_or(0))
        .max()
        .unwrap_or(1)
        .max(1);

    let is_contradiction_q = is_contradiction_or_audit_query(&inp.q.text);
    let q_is_neg = query_is_negated(&inp.q.text);
    let strict_false_channel = is_contradiction_q || inp.eff_it.current_state;
    // AC GhostCurrent (#853): precompute Reichenbach temporal phase `theta_time in {-1, 0, +1}` per session.
    let sess_phase: Vec<i8> = (0..inp.ix.session_turns.len())
        .map(|si| {
            let shift = crate::retrieval::graph::reichenbach_roman_belnap_q16::estimate_reichenbach_flashback_shift_q16(
                inp.ix, si,
            );
            if shift < 0 {
                -1i8
            } else if shift > 0 {
                1i8
            } else {
                0i8
            }
        })
        .collect();

    let mut heap: BinaryHeap<SearchState> = BinaryHeap::new();
    let mut paths: Vec<PathNode> = Vec::with_capacity(256);
    let mut seed_mask = 0u64;

    // Dual Source A: Top lexical seed turns
    for &seed_ti in inp.final_turn_indices.iter().take(MAX_SEED_TURNS) {
        if seed_ti >= nt || inp.ix.turns[seed_ti].is_backchannel {
            continue;
        }
        seed_mask |= inp.t_exact_mask.get(seed_ti).copied().unwrap_or(0) & inp.q_group_mask;
        let own = t_own_q16.get(seed_ti).copied().unwrap_or(0);
        let init_g = (Q16 >> 1)
            .saturating_add(((own as u128 * (Q16 >> 1) as u128) / max_own as u128) as u64);
        let seed_sess = inp.ix.turns[seed_ti].session;
        let seed_phase = sess_phase.get(seed_sess).copied().unwrap_or(0);
        let seed_false = strict_false_channel
            && !inp.eff_it.preference
            && !q_is_neg
            && turn_is_negated(inp.ix, seed_ti);
        let seed_turn_mask = inp.t_exact_mask.get(seed_ti).copied().unwrap_or(0) & inp.q_group_mask;
        let p_idx = paths.len();
        paths.push(PathNode {
            turn: seed_ti,
            parent: None,
            receipt_ids: Vec::new(),
            solved_mask: seed_turn_mask,
        });
        heap.push(SearchState {
            conductance_q16: init_g,
            depth: 0,
            sup_hops: 0,
            turn: seed_ti,
            last_carrier: NO_CARRIER,
            origin_sess: seed_sess,
            path_idx: p_idx,
            polarity_false: seed_false,
            phase: seed_phase,
        });
    }

    // Dual Source B: Virtual Query Node `Q` injecting via KITE/WordNet/GeoNames bridge IDs
    let virt_ids = spec.virtual_query_vocab_ids();
    let mut virt_seeded = 0usize;
    for &vid in virt_ids.iter().take(24) {
        if inp.plan.excluded_ids.contains(&vid) {
            continue;
        }
        if let Some(post) = inp.ix.t_postings.get(vid as usize) {
            let df = post.len() as u32;
            if df == 0 || df > max_df {
                continue;
            }
            let g_virt = hub_conductance_q16(TIER_BRIDGE, df);
            if g_virt < MIN_CURRENT_Q16 {
                continue;
            }
            for &raw_ti in post.iter().take(6) {
                let ti = raw_ti as usize;
                if ti >= nt || inp.ix.turns[ti].is_backchannel {
                    continue;
                }
                let ti_sess = inp.ix.turns[ti].session;
                let ti_phase = sess_phase.get(ti_sess).copied().unwrap_or(0);
                let ti_false = strict_false_channel
                    && !inp.eff_it.preference
                    && !q_is_neg
                    && turn_is_negated(inp.ix, ti);
                let ti_mask = inp.t_exact_mask.get(ti).copied().unwrap_or(0) & inp.q_group_mask;
                let p_idx = paths.len();
                paths.push(PathNode {
                    turn: ti,
                    parent: None,
                    receipt_ids: Vec::new(),
                    solved_mask: ti_mask,
                });
                heap.push(SearchState {
                    conductance_q16: g_virt,
                    depth: 1,
                    sup_hops: 0,
                    turn: ti,
                    last_carrier: VIRT_Q_CARRIER,
                    origin_sess: usize::MAX,
                    path_idx: p_idx,
                    polarity_false: ti_false,
                    phase: ti_phase,
                });
                virt_seeded += 1;
                if virt_seeded >= 24 {
                    break;
                }
            }
        }
        if virt_seeded >= 24 {
            break;
        }
    }

    // Parallel AC Kirchhoff accumulation (#853): per-target per-carrier 2-channel `(g_true, g_false)` so distinct agreeing clue paths ADD constructively into `g_true_q16` while negated/refuted/ analepsis-clashing paths accumulate into `g_false_q16`.
    let mut per_target_carrier: BTreeMap<(usize, u32), (u64, u64)> = BTreeMap::new();
    let mut best_path_for_target: BTreeMap<usize, (u64, usize)> = BTreeMap::new();
    let mut target_receipt_ids: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    // Open-Circuit Back-EMF (#855): track settled node conductance/depth/solved-mask, grounded live sinks, WH slot satisfaction, and OOV open-class query terms missing from the corpus.
    let required_wh_slot = wh_slot_type_label(&inp.q.text);
    let oov_query_words: Vec<String> = {
        let mut oov = Vec::new();
        if virt_seeded == 0 {
            for w in crate::retrieval::raw_tokens(&inp.q.text) {
                if w.len() < 3 || !crate::retrieval::is_content(&w) {
                    continue;
                }
                let st_w = crate::retrieval::stem(&w);
                let in_vocab = inp.ix.vocab.get(&w).is_some()
                    || inp
                        .ix
                        .vocab
                        .get(&crate::retrieval::stem_term(&st_w))
                        .is_some();
                if !in_vocab && !oov.contains(&w) {
                    oov.push(w);
                }
            }
        }
        oov
    };
    // Strong WH answer-class grounding for #855 Open-Circuit Back-EMF: requires verified class match (`lr >= 2 || dur >= 2`, e.g. GeoNames/Wikidata/WordNet place, inline date/clock, explicit unit-quantity, or person/org entity) — never a bare `form_midcap` (`lr == 1`) heuristic — so ungrounded bridge turns carrying capitalized entities stay open!
    let turn_satisfies_wh_slot = |ti: usize| -> bool {
        if spec.has_wh_answer_class() {
            let (lr, dur) = eval_li_roth_turn(inp.ix, &spec, ti);
            return lr >= 2 || dur >= 2;
        }
        let tr = &inp.ix.turns[ti];
        match required_wh_slot {
            Some("TIME") => tr.form_clock || !tr.resolved_timex.is_empty(),
            Some("NUM") => tr.form_digit,
            Some("CAUSE") => tr.has_causal,
            _ => false,
        }
    };
    let mut settled_nodes: BTreeMap<usize, (u64, u8, u64)> = BTreeMap::new();
    let mut grounded_sinks: BTreeMap<usize, u64> = BTreeMap::new();
    let mut any_live_affirmative_sink = false;
    let mut any_wh_satisfied = false;
    let mut union_live_mask = 0u64;
    let mut settled = 0usize;
    let mut visited_state: BTreeMap<(usize, u32, bool), u64> = BTreeMap::new();

    while let Some(st) = heap.pop() {
        if settled >= MAX_SETTLED {
            break;
        }
        let key = (st.turn, st.last_carrier, st.polarity_false);
        if visited_state
            .get(&key)
            .is_some_and(|&prev_g| prev_g >= st.conductance_q16)
        {
            continue;
        }
        visited_state.insert(key, st.conductance_q16);
        settled += 1;

        let path_solved = paths[st.path_idx].solved_mask;
        settled_nodes
            .entry(st.turn)
            .and_modify(|(bg, bd, bm)| {
                if st.conductance_q16 > *bg {
                    *bg = st.conductance_q16;
                }
                if st.depth > *bd {
                    *bd = st.depth;
                }
                *bm |= path_solved;
            })
            .or_insert((st.conductance_q16, st.depth, path_solved));

        let tr = &inp.ix.turns[st.turn];
        let is_sup = turn_is_superseded(inp.ix, st.turn);
        if !is_sup && !st.polarity_false && !tr.is_pure_info_question && !tr.is_backchannel {
            union_live_mask |=
                inp.t_exact_mask.get(st.turn).copied().unwrap_or(0) & inp.q_group_mask;
            if (spec.has_wh_answer_class() || required_wh_slot.is_some())
                && turn_satisfies_wh_slot(st.turn)
            {
                any_wh_satisfied = true;
            }
        }

        // Strata Live-Leaf Law: superseded turns have g_sink = 0 and forward current along arbitrary-depth revision chains up to MAX_SUP_HOPS.
        if is_sup {
            if st.sup_hops < MAX_SUP_HOPS
                && let Some(nexts) = fwd_sup.get(&st.turn)
            {
                let g_fwd_base =
                    ((st.conductance_q16 as u128 * SUP_FORWARD_DECAY_Q16 as u128) >> 16) as u64;
                if g_fwd_base >= MIN_CURRENT_Q16 {
                    for &nxt in nexts.iter().take(4) {
                        if path_contains(&paths, st.path_idx, nxt) {
                            continue;
                        }
                        let (m_q16, rcpts) = edge_outcome_plasticity_q16(inp.ix, st.turn, nxt);
                        let g_fwd =
                            crate::composition::apply_outcome_conductance_q16(g_fwd_base, m_q16);
                        if g_fwd < MIN_CURRENT_Q16 {
                            continue;
                        }
                        let nxt_sess = inp.ix.turns[nxt].session;
                        let nxt_phase = sess_phase.get(nxt_sess).copied().unwrap_or(0);
                        let nxt_false = strict_false_channel
                            && !inp.eff_it.preference
                            && !q_is_neg
                            && turn_is_negated(inp.ix, nxt);
                        let nxt_solved = path_solved
                            | (inp.t_exact_mask.get(nxt).copied().unwrap_or(0) & inp.q_group_mask);
                        let p_idx = paths.len();
                        paths.push(PathNode {
                            turn: nxt,
                            parent: Some(st.path_idx),
                            receipt_ids: rcpts,
                            solved_mask: nxt_solved,
                        });
                        heap.push(SearchState {
                            conductance_q16: g_fwd,
                            depth: st.depth.max(1),
                            sup_hops: st.sup_hops + 1,
                            turn: nxt,
                            last_carrier: SUPERSEDE_CARRIER,
                            origin_sess: st.origin_sess,
                            path_idx: p_idx,
                            polarity_false: nxt_false,
                            phase: nxt_phase,
                        });
                    }
                }
            }
            // Strata Live-Leaf Law keeps `g_sink = 0` on superseded nodes for all normal/current-state queries; on contradiction/audit queries (#853), superseded theses also deposit so Belnap `Both` captures both the superseded thesis and its contradicting antithesis.
            if !is_contradiction_q {
                continue;
            }
        }

        // Absorbing sink deposit on live declarative turns reached via >= 1 hop or revision chain
        if st.depth >= 1 && !tr.is_pure_info_question && !tr.is_backchannel {
            let mut sink_g = st.conductance_q16;
            if spec.has_wh_answer_class() {
                let (lr, dur) = eval_li_roth_turn(inp.ix, &spec, st.turn);
                if lr > 0 || dur > 0 {
                    sink_g = sink_g.saturating_add(sink_g / 3);
                } else if lr < 0 || dur < 0 {
                    sink_g >>= 1;
                }
            }
            let new_cov = ((inp.t_exact_mask.get(st.turn).copied().unwrap_or(0) & inp.q_group_mask)
                & !seed_mask)
                .count_ones() as u64;
            if new_cov > 0 {
                let bump = (((sink_g as u128).saturating_mul(new_cov as u128)) >> 2)
                    .min(u64::MAX as u128) as u64;
                sink_g = sink_g.saturating_add(bump);
            }
            if st.origin_sess != usize::MAX && tr.session != st.origin_sess {
                sink_g = sink_g.saturating_add(sink_g >> 3);
            }
            if st.sup_hops > 0 {
                // Live leaf terminating a supersession chain receives priority weight
                sink_g = sink_g.saturating_add(sink_g >> 1);
            }
            if !is_sup && !st.polarity_false && sink_g >= GROUND_FLOOR_Q16 {
                any_live_affirmative_sink = true;
                let has_wh_req = spec.has_wh_answer_class() || required_wh_slot.is_some();
                let wh_sat = has_wh_req && turn_satisfies_wh_slot(st.turn);
                let path_full = inp.q_group_mask != 0
                    && path_solved == inp.q_group_mask
                    && oov_query_words.is_empty();
                let wh_ok = !has_wh_req || wh_sat;
                let grounds_query = st.sup_hops > 0
                    || (path_full && wh_ok)
                    || (wh_sat && (new_cov > 0 || path_solved.count_ones() >= 1))
                    || (!has_wh_req
                        && oov_query_words.is_empty()
                        && inp.q_group_cnt <= 1
                        && new_cov > 0);
                if grounds_query {
                    grounded_sinks
                        .entry(st.turn)
                        .and_modify(|v| {
                            if sink_g > *v {
                                *v = sink_g;
                            }
                        })
                        .or_insert(sink_g);
                }
            }
            let entry = per_target_carrier
                .entry((st.turn, st.last_carrier))
                .or_insert((0, 0));
            if st.polarity_false {
                if sink_g > entry.1 {
                    entry.1 = sink_g;
                }
            } else if sink_g > entry.0 {
                entry.0 = sink_g;
            }
            best_path_for_target
                .entry(st.turn)
                .and_modify(|(bg, bp)| {
                    if sink_g > *bg {
                        *bg = sink_g;
                        *bp = st.path_idx;
                    }
                })
                .or_insert((sink_g, st.path_idx));
            let path_rcpts = reconstruct_receipt_ids(&paths, st.path_idx);
            if !path_rcpts.is_empty() {
                let r_entry = target_receipt_ids.entry(st.turn).or_default();
                for r in path_rcpts {
                    if !r_entry.contains(&r) {
                        r_entry.push(r);
                    }
                }
            }
        }

        if st.depth >= MAX_HOPS {
            continue;
        }

        // Expand outgoing typed carriers with strict Hashimoto non-backtracking (c != last_carrier)
        let mut carriers: Vec<(u32, u64)> = Vec::new();
        for &eid in &tr.entities {
            if eid != st.last_carrier && !inp.plan.excluded_ids.contains(&eid) {
                carriers.push((eid, TIER_ENTITY));
            }
        }
        for &cid in &tr.coref_entities {
            if cid != st.last_carrier
                && !inp.plan.excluded_ids.contains(&cid)
                && !carriers.iter().any(|&(c, _)| c == cid)
            {
                carriers.push((cid, TIER_ENTITY));
            }
        }
        for &tid in &tr.content {
            if tid != st.last_carrier
                && !inp.plan.excluded_ids.contains(&tid)
                && !carriers.iter().any(|&(c, _)| c == tid)
            {
                carriers.push((tid, TIER_CONTENT));
            }
        }

        // Rank carriers by highest hub conductance and expand top 10
        let mut scored_carriers: Vec<(u64, u32)> = Vec::with_capacity(carriers.len());
        for (cid, tw) in carriers {
            let Some(post) = inp.ix.t_postings.get(cid as usize) else {
                continue;
            };
            let df = post.len() as u32;
            if df < 2 || df > max_df {
                continue;
            }
            let g_edge = hub_conductance_q16(tw, df);
            if g_edge >= MIN_CURRENT_Q16 {
                scored_carriers.push((g_edge, cid));
            }
        }
        scored_carriers.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        for (g_edge, cid) in scored_carriers.into_iter().take(10) {
            let Some(post) = inp.ix.t_postings.get(cid as usize) else {
                continue;
            };
            let mdl_cost = if st.depth >= 1 { HOP_MDL_COST_Q16 } else { 0 };
            for &raw_v in post.iter().take(MAX_NEIGHBORS_PER_CARRIER) {
                let v = raw_v as usize;
                if v == st.turn || v >= nt || inp.ix.turns[v].is_backchannel {
                    continue;
                }
                if path_contains(&paths, st.path_idx, v) {
                    continue;
                }
                // #854 Self-Plasticizing Strata Conductance: scale wire conductance by recorded outcome multiplier BEFORE Ohm/Kirchhoff series combination (`r = Q16^2 / kappa_eff`).
                let (m_q16, rcpts) = edge_outcome_plasticity_q16(inp.ix, st.turn, v);
                let g_edge_eff = crate::composition::apply_outcome_conductance_q16(g_edge, m_q16);
                let g_series = series_conductance_q16(st.conductance_q16, g_edge_eff);
                let g_next = g_series.saturating_sub(mdl_cost);
                if g_next < MIN_CURRENT_Q16 {
                    continue;
                }
                let u_sess = inp.ix.turns[st.turn].session;
                let v_sess = inp.ix.turns[v].session;
                let v_phase = sess_phase.get(v_sess).copied().unwrap_or(0);
                // #853 AC Reichenbach-Belnap phase transition: analepsis clash (prospective -> flashback or flashback target on current_state) or negated/refuted turn routes into `G_f`.
                let analepsis_clash =
                    (st.phase == 1 && v_phase == -1) || (inp.eff_it.current_state && v_phase == -1);
                let v_negated = strict_false_channel
                    && !inp.eff_it.preference
                    && !q_is_neg
                    && turn_is_negated(inp.ix, v);
                let next_false = st.polarity_false || analepsis_clash || v_negated;
                let g_hop = if u_sess != v_sess
                    && u_sess < inp.ix.session_rare_nt.len()
                    && v_sess < inp.ix.session_rare_nt.len()
                {
                    let div = ochiai_divergence_q16(
                        &inp.ix.session_rare_nt[u_sess],
                        &inp.ix.session_rare_nt[v_sess],
                    );
                    // Faloutsos divergent conductance lift: 1.0x..1.25x for cross-session complement hops
                    g_next.saturating_add(((g_next as u128 * div as u128) >> 18) as u64)
                } else {
                    g_next
                };
                let v_solved = path_solved
                    | (inp.t_exact_mask.get(v).copied().unwrap_or(0) & inp.q_group_mask);
                let p_idx = paths.len();
                paths.push(PathNode {
                    turn: v,
                    parent: Some(st.path_idx),
                    receipt_ids: rcpts,
                    solved_mask: v_solved,
                });
                heap.push(SearchState {
                    conductance_q16: g_hop,
                    depth: st.depth + 1,
                    sup_hops: st.sup_hops,
                    turn: v,
                    last_carrier: cid,
                    origin_sess: st.origin_sess,
                    path_idx: p_idx,
                    polarity_false: next_false,
                    phase: v_phase,
                });
            }
        }

        // Also follow explicit RSB backward exact_edges (Tier 2)
        for &(deg, target_ti) in tr.exact_edges.iter().take(4) {
            if target_ti >= nt
                || target_ti == st.turn
                || inp.ix.turns[target_ti].is_backchannel
                || path_contains(&paths, st.path_idx, target_ti)
            {
                continue;
            }
            let (m_q16, rcpts) = edge_outcome_plasticity_q16(inp.ix, st.turn, target_ti);
            let g_edge_base = hub_conductance_q16(TIER_SUPERSEDE, deg.max(2));
            let g_edge_eff = crate::composition::apply_outcome_conductance_q16(g_edge_base, m_q16);
            let g_next = series_conductance_q16(st.conductance_q16, g_edge_eff)
                .saturating_sub(if st.depth >= 1 { HOP_MDL_COST_Q16 } else { 0 });
            if g_next < MIN_CURRENT_Q16 {
                continue;
            }
            let t_sess = inp.ix.turns[target_ti].session;
            let t_phase = sess_phase.get(t_sess).copied().unwrap_or(0);
            let refutes_target = tr.supersedes_turns.contains(&target_ti)
                || (strict_false_channel
                    && !inp.eff_it.preference
                    && !q_is_neg
                    && turn_is_negated(inp.ix, target_ti));
            let t_solved = path_solved
                | (inp.t_exact_mask.get(target_ti).copied().unwrap_or(0) & inp.q_group_mask);
            let p_idx = paths.len();
            paths.push(PathNode {
                turn: target_ti,
                parent: Some(st.path_idx),
                receipt_ids: rcpts,
                solved_mask: t_solved,
            });
            heap.push(SearchState {
                conductance_q16: g_next,
                depth: st.depth + 1,
                sup_hops: st.sup_hops,
                turn: target_ti,
                last_carrier: SUPERSEDE_CARRIER,
                origin_sess: st.origin_sess,
                path_idx: p_idx,
                polarity_false: st.polarity_false || refutes_target,
                phase: t_phase,
            });
        }
    }

    // Parallel AC Kirchhoff summation (#853): sum `(g_true, g_false)` across independent carriers.
    let mut target_admittance: BTreeMap<usize, (u64, u64)> = BTreeMap::new();
    for ((ti, _carrier), (gt, gf)) in per_target_carrier {
        let ent = target_admittance.entry(ti).or_insert((0, 0));
        ent.0 = ent.0.saturating_add(gt);
        ent.1 = ent.1.saturating_add(gf);
    }

    // Compute Belnap FOUR_2 effective ranking scores: - On contradiction/audit queries: Belnap `Both` (`g_true >= tau && g_false >= tau`) ranks by Knowledge Order `g_true + g_false`, and conflicting `(v_thesis, v_antithesis)` pairs are extracted for Slots 0 & 1 co-seating.
    let mut totals: BTreeMap<usize, u64> = BTreeMap::new();
    // `(ti, is_belnap_both, knowledge_or_truth_score)` so Belnap `Both` theses (`gt >= tau && gf >= tau`) rank by Knowledge Order `gt + gf` ahead of incidental seed turns.
    let mut best_thesis: Option<(usize, bool, u64)> = None;
    let mut best_antithesis: Option<(usize, u64)> = None;
    for (&ti, &(gt, gf)) in &target_admittance {
        let is_both = gt >= BELNAP_BOTH_TAU_Q16 && gf >= BELNAP_BOTH_TAU_Q16;
        let eff_g = if is_contradiction_q {
            if is_both {
                gt.saturating_add(gf)
            } else {
                gt.max(gf)
            }
        } else {
            gt.saturating_sub(gf)
        };
        if eff_g > 0 {
            totals.insert(ti, eff_g);
        }
        if is_contradiction_q {
            if gt >= BELNAP_BOTH_TAU_Q16 {
                let t_score = if is_both { gt.saturating_add(gf) } else { gt };
                let better = best_thesis.is_none_or(|(prev_ti, prev_both, prev_s)| {
                    (is_both, t_score, std::cmp::Reverse(ti))
                        > (prev_both, prev_s, std::cmp::Reverse(prev_ti))
                });
                if better {
                    best_thesis = Some((ti, is_both, t_score));
                }
            }
            if gf >= BELNAP_BOTH_TAU_Q16
                && best_antithesis
                    .is_none_or(|(prev_ti, prev_g)| gf > prev_g || (gf == prev_g && ti < prev_ti))
            {
                best_antithesis = Some((ti, gf));
            }
        }
    }

    // Identify Belnap `Both` dual-witness pair `(v_thesis, v_antithesis)` on contradiction/audit queries.
    let belnap_dual_pair: Option<(usize, usize)> = if is_contradiction_q {
        let thesis_opt = best_thesis.map(|(t, _, _)| t).or_else(|| {
            inp.final_turn_indices
                .iter()
                .copied()
                .take(MAX_SEED_TURNS)
                .find(|&ti| {
                    ti < nt
                        && !inp.ix.turns[ti].is_backchannel
                        && !inp.ix.turns[ti].is_pure_info_question
                        && !turn_is_negated(inp.ix, ti)
                })
        });
        thesis_opt.and_then(|vt| {
            let anti = best_antithesis
                .filter(|&(va, _)| va != vt)
                .map(|(va, _)| va)
                .or_else(|| {
                    target_admittance
                        .iter()
                        .filter(|&(&ti, &(_, gf))| ti != vt && gf >= BELNAP_BOTH_TAU_Q16)
                        .max_by(|a, b| a.1.1.cmp(&b.1.1).then_with(|| b.0.cmp(a.0)))
                        .map(|(&ti, _)| ti)
                });
            anti.map(|va| (vt, va))
        })
    } else {
        None
    };

    let mut ranked: Vec<(usize, u64)> = totals.iter().map(|(&ti, &g)| (ti, g)).collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked.truncate(12);

    let witness_spine = ranked
        .first()
        .and_then(|&(ti, _)| best_path_for_target.get(&ti).copied())
        .map(|(_, p_idx)| reconstruct_path(&paths, p_idx))
        .unwrap_or_default();
    let mut witness_receipt_ids = ranked
        .first()
        .and_then(|&(ti, _)| target_receipt_ids.remove(&ti))
        .unwrap_or_default();
    witness_receipt_ids.sort();
    witness_receipt_ids.dedup();

    // #855 Open-Circuit Back-EMF: compute best grounded absorbed current, residual MDL energy, circuit closure status, ungrounded frontier `u_frontier`, missing query groups, and WH slot.
    let best_absorbed_q16: u64 = grounded_sinks
        .iter()
        .map(|(&ti, &sink_g)| totals.get(&ti).copied().unwrap_or(sink_g))
        .max()
        .unwrap_or(0);
    let best_mdl_energy_q16 = Q16.saturating_sub(best_absorbed_q16.min(Q16));
    let h0_opt = inp.final_turn_indices.first().copied();
    let has_wh_req = spec.has_wh_answer_class() || required_wh_slot.is_some();
    let h0_fails_sufficiency = h0_opt.map_or(true, |h0| {
        let Some(h0_turn) = inp.ix.turns.get(h0) else {
            return true;
        };
        let h0_sup = turn_is_superseded(inp.ix, h0);
        let h0_cov = (inp.t_exact_mask.get(h0).copied().unwrap_or(0) & inp.q_group_mask)
            .count_ones() as usize;
        let h0_neg = strict_false_channel
            && !inp.eff_it.preference
            && !q_is_neg
            && turn_is_negated(inp.ix, h0);
        let h0_wh_miss = has_wh_req && !turn_satisfies_wh_slot(h0);
        h0_sup
            || h0_neg
            || h0_turn.is_pure_info_question
            || h0_turn.is_backchannel
            || h0_cov == 0
            || !oov_query_words.is_empty()
            || (inp.q_group_cnt >= 2 && h0_cov < inp.q_group_cnt)
            || h0_wh_miss
    });
    let open_circuit = h0_fails_sufficiency
        && (best_absorbed_q16 < GROUND_FLOOR_Q16 || !any_live_affirmative_sink);

    let frontier_turn_idx = if open_circuit {
        let has_non_seed = settled_nodes
            .keys()
            .any(|&ti| Some(ti) != h0_opt && !grounded_sinks.contains_key(&ti));
        let has_deeper = settled_nodes.iter().any(|(&ti, &(_, d, _))| {
            d >= 1 && !grounded_sinks.contains_key(&ti) && (!has_non_seed || Some(ti) != h0_opt)
        });
        settled_nodes
            .iter()
            .filter(|&(&ti, &(_, d, _))| {
                !grounded_sinks.contains_key(&ti)
                    && (!has_non_seed || Some(ti) != h0_opt)
                    && (!has_deeper || d >= 1)
            })
            .max_by(|&(&ta, &(ga, da, ma)), &(&tb, &(gb, db, mb))| {
                let h_a = (inp.q_group_mask & !ma).count_ones() as u128;
                let h_b = (inp.q_group_mask & !mb).count_ones() as u128;
                let emf_a = (ga as u128)
                    .saturating_mul(1 + h_a)
                    .saturating_mul(1 + da as u128);
                let emf_b = (gb as u128)
                    .saturating_mul(1 + h_b)
                    .saturating_mul(1 + db as u128);
                emf_a
                    .cmp(&emf_b)
                    .then_with(|| da.cmp(&db))
                    .then_with(|| tb.cmp(&ta))
            })
            .map(|(&ti, _)| ti)
    } else {
        None
    };

    let missing_query_groups: Vec<String> = if open_circuit {
        let mut missing: Vec<String> = inp
            .plan
            .groups
            .iter()
            .enumerate()
            .take(64)
            .filter(|&(gi, gw)| {
                (inp.q_group_mask & (1u64 << gi)) != 0
                    && (union_live_mask & (1u64 << gi)) == 0
                    && !gw.starts_with('\u{1}')
            })
            .map(|(_, gw)| gw.clone())
            .collect();
        for w in &oov_query_words {
            if !missing.contains(w) {
                missing.push(w.clone());
            }
        }
        missing
    } else {
        Vec::new()
    };

    let unresolved_slot_type = if open_circuit && has_wh_req && !any_wh_satisfied {
        required_wh_slot
    } else {
        None
    };

    GhostCurrentResult {
        deficit_fired,
        can_override_slot0,
        sup_live_leaf_of_h0,
        ranked_targets: ranked,
        target_scores: totals,
        target_admittance,
        belnap_dual_pair,
        witness_spine,
        witness_receipt_ids,
        best_absorbed_q16,
        best_mdl_energy_q16,
        open_circuit,
        frontier_turn_idx,
        missing_query_groups,
        unresolved_slot_type,
    }
}
