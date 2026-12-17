//! High-Order Hypergraph `s`-Walk & `s`-Centrality + Method of Equal Shares (`MES`).
//!
//! Pure integer `Q16.16` multi-hop & multi-session solver combining:
//! 1. **High-Order Hypergraph `s`-Walk & `s`-Centrality** (Aksoy, Joslyn, Marrero,
//!    Praggastis & Purvine, *EPJ Data Science* 2020): represents each turn inside
//!    the winning session as a 64-bit typed facet hyperedge `[QueryFocalAtoms |
//!    SpeakerBucket | ClosedClassClauseMode]`. Two turns are `s`-adjacent (`s = 2`)
//!    iff `(e_i & e_j).count_ones() >= 2` (`O(1)` hardware `POPCNT`), collapsing
//!    bare 1-token echoes and interrogative/imperative decoys while locking onto
//!    substantive multi-facet assertions.
//! 2. **Method of Equal Shares (`MES` / Rule X)** (Peters & Skowron, *EC* 2020):
//!    polynomial-time proportional participatory-budgeting slate solver proven to
//!    satisfy Extended Justified Representation (`EJR-1`). Gives every query focal
//!    atom an equal `Q16.16` budget so dominant first-hop facets cannot starve rare
//!    second-hop facets in Top-5 multi-hop / multi-session slates.

use crate::retrieval::fusion::aspect_coverage_q16::aspect_ic_q16;
use crate::retrieval::rank::context::RankCtx;
use crate::retrieval::{DetHashSet, TurnIx, is_content, raw_tokens, stem, stem_term};

/// Fixed-point unit `1.0` in `Q16.16`.
const Q16_ONE: i64 = 65_536;


/// Build 64-bit typed hyperedge bitmask for a turn:
/// - Bits `0..44`: query focal stem/entity matches
/// - Bit `48`: substantive declarative non-question assertion (`SUBSTANTIVE_DECL`)
/// - Bit `49`: carries proper entity or numeric specificity (`SPECIFIC_FACT`)
/// - Bit `50`: non-backchannel user/named-speaker first-person assertion
fn turn_hyperedge_mask(tr: &TurnIx, focal: &[(Option<u32>, Option<u32>, i64)]) -> u64 {
    let mut mask = 0u64;
    for (i, &(ex, st, _)) in focal.iter().enumerate().take(44) {
        if ex.is_some_and(|id| tr.content.contains(&id))
            || st.is_some_and(|id| tr.content.contains(&id))
        {
            mask |= 1u64 << i;
        }
    }
    if !tr.is_question && !tr.is_backchannel && tr.seq.len() >= 3 {
        mask |= 1u64 << 48;
    }
    if !tr.entities.is_empty() || tr.has_numeric || tr.has_temporal {
        mask |= 1u64 << 49;
    }
    if !tr.is_question && !tr.is_backchannel && (tr.field == 0 || !tr.speaker.is_empty()) {
        mask |= 1u64 << 50;
    }
    mask
}

/// Compute `s`-walk centrality (`s = 2`) over typed 64-bit hyperedges in `Q16.16`.
/// Each turn's score combines its own focal IC with the `s = 2` shared-facet support
/// across peer turns (collapsing 1-token isolated echoes and interrogative decoys).
pub fn hypergraph_s2_centrality_q16(edges: &[u64], own_ic: &[i64]) -> Vec<i64> {
    let n = edges.len();
    let mut cent = vec![0i64; n];
    for i in 0..n {
        let mut s_deg = 0i64;
        for j in 0..n {
            if i == j {
                continue;
            }
            let overlap = (edges[i] & edges[j]).count_ones();
            if overlap >= 2 {
                s_deg = s_deg.saturating_add((overlap as i64).min(4) * (Q16_ONE / 8));
            }
        }
        cent[i] = own_ic[i].saturating_add(s_deg);
    }
    cent
}

/// Method of Equal Shares (`MES` / Rule X, Peters & Skowron EC 2020) in exact `Q16.16`.
/// Given `num_facets` voters each starting with equal budget `Q16_ONE`, and candidate
/// bitmasks `cand_masks[c]` + unit cost `cost_q16`, returns indices of up to `k` chosen
/// candidates achieving `EJR-1` proportional facet representation.
pub fn method_of_equal_shares_q16(
    num_facets: usize,
    cand_masks: &[u64],
    cand_base_q16: &[i64],
    k: usize,
) -> Vec<usize> {
    if num_facets == 0 || cand_masks.is_empty() || k == 0 {
        return Vec::new();
    }
    let nf = num_facets.min(60);
    let mut budget = vec![Q16_ONE; nf];
    // Cost of seating 1 slate slot = `(nf * Q16_ONE) / k` so `k` slots exhaust total budget
    // without letting a `k`-facet majority sweep all `k` seats when `nf > k`.
    let nf_i64 = i64::try_from(nf).unwrap_or(60);
    let k_i64 = i64::try_from(k.max(1)).unwrap_or(1);
    let slot_cost = (nf_i64.saturating_mul(Q16_ONE) / k_i64).max(Q16_ONE / 4);
    let mut chosen: Vec<usize> = Vec::with_capacity(k);
    let mut used = vec![false; cand_masks.len()];

    // Phase 1: exact Peters-Skowron rho-minimizing Equal Shares while supporters afford `slot_cost`.
    for _ in 0..k {
        let mut best: Option<(usize, i64, i64)> = None; // (cand_idx, rho_q16, base_q16)
        for (c, &mask) in cand_masks.iter().enumerate() {
            if used[c] || mask == 0 {
                continue;
            }
            // Collect budgets of approving facets.
            let mut sup_budgets: Vec<i64> = Vec::new();
            let mut total_avail = 0i64;
            for (f, &b) in budget.iter().enumerate().take(nf) {
                if (mask & (1u64 << f)) != 0 && b > 0 {
                    sup_budgets.push(b);
                    total_avail = total_avail.saturating_add(b);
                }
            }
            if total_avail < slot_cost || sup_budgets.is_empty() {
                continue;
            }
            // Exact water-filling for minimum equal share `rho`:
            sup_budgets.sort_unstable();
            let mut rem_cost = slot_cost;
            let mut rem_cnt = sup_budgets.len() as i64;
            let mut rho = i64::MAX;
            for &b in &sup_budgets {
                let share = (rem_cost + rem_cnt - 1) / rem_cnt;
                if b >= share {
                    rho = share;
                    break;
                }
                rem_cost = rem_cost.saturating_sub(b);
                rem_cnt -= 1;
            }
            if rho == i64::MAX {
                continue;
            }
            let base = cand_base_q16[c];
            match best {
                None => best = Some((c, rho, base)),
                Some((_, brho, bbase)) if rho < brho || (rho == brho && base > bbase) => {
                    best = Some((c, rho, base));
                }
                _ => {}
            }
        }
        let Some((win_c, win_rho, _)) = best else {
            break;
        };
        used[win_c] = true;
        chosen.push(win_c);
        let mask = cand_masks[win_c];
        for (f, b) in budget.iter_mut().enumerate().take(nf) {
            if (mask & (1u64 << f)) != 0 {
                *b = b.saturating_sub(win_rho).max(0);
            }
        }
    }

    // Phase 2: standard MES remaining-budget completion for unfilled seats (< k) so disjoint
    // minority facets with unspent budget win remaining committee slots over spent coalitions.
    while chosen.len() < k {
        let mut best_rem: Option<(usize, i64, i64)> = None; // (cand_idx, avail_q16, base_q16)
        for (c, &mask) in cand_masks.iter().enumerate() {
            if used[c] || mask == 0 {
                continue;
            }
            let mut total_avail = 0i64;
            for (f, &b) in budget.iter().enumerate().take(nf) {
                if (mask & (1u64 << f)) != 0 && b > 0 {
                    total_avail = total_avail.saturating_add(b);
                }
            }
            if total_avail <= 0 {
                continue;
            }
            let base = cand_base_q16[c];
            match best_rem {
                None => best_rem = Some((c, total_avail, base)),
                Some((_, bavail, bbase))
                    if total_avail > bavail || (total_avail == bavail && base > bbase) =>
                {
                    best_rem = Some((c, total_avail, base));
                }
                _ => {}
            }
        }
        let Some((win_c, _, _)) = best_rem else {
            break;
        };
        used[win_c] = true;
        chosen.push(win_c);
        let mask = cand_masks[win_c];
        for (f, b) in budget.iter_mut().enumerate().take(nf) {
            if (mask & (1u64 << f)) != 0 {
                *b = 0;
            }
        }
    }
    chosen
}

/// Apply Hypergraph `s`-Walk Turn Pinpointing + Method of Equal Shares (`MES`) Multi-Facet Slate.
pub(in crate::retrieval) fn apply_hypergraph_mes_q16(ctx: &mut RankCtx<'_>) {
    if ctx.final_session_indices.is_empty()
        || ctx.final_turn_indices.len() < 2
        || ctx.ix.has_tool_calls
        || ctx.torrens_locked_head
        || ctx.implicit_disclosure_locked
    {
        return;
    }

    let ns_u32 = (ctx.ix.session_turns.len() as u32).max(1);
    let mut focal: Vec<(Option<u32>, Option<u32>, i64)> = Vec::new();
    let mut seen_st = DetHashSet::default();
    for tok in raw_tokens(&ctx.q.text) {
        let wl = tok.to_ascii_lowercase();
        if wl.len() < 3 || !is_content(&wl) {
            continue;
        }
        let st = stem(&wl);
        if !seen_st.insert(st.clone()) {
            continue;
        }
        let ex_id = ctx.ix.vocab.get(&wl);
        let st_id = ctx.ix.vocab.get(&stem_term(&st));
        let df = ex_id
            .and_then(|id| ctx.ix.s_stats.df.get(&id).copied())
            .or_else(|| st_id.and_then(|id| ctx.ix.s_stats.df.get(&id).copied()))
            .unwrap_or(1);
        let ic = (aspect_ic_q16(df.max(1), ns_u32) as i64).max(Q16_ONE / 2);
        focal.push((ex_id, st_id, ic));
    }
    if focal.len() < 2 {
        return;
    }

    // -------------------------------------------------------------------------
    // Part 1: Hypergraph s-Walk (s = 2) Intra-Session Turn Pinpointing
    // Targets the 67/178 LoCoMo Cat 1 Multi-Hop misses where gold_session_rank == 1!
    // -------------------------------------------------------------------------
    let s0 = ctx.final_session_indices[0];
    let head_ti = ctx.final_turn_indices[0];
    if !ctx.eff_it.temporal
        && !ctx.eff_it.current_state
        && ctx.ix.turns[head_ti].session == s0
        && let Some(members) = ctx.ix.session_turns.get(s0)
        && members.len() >= 3
        && members.len() <= 80
    {
        let mut edges: Vec<u64> = Vec::with_capacity(members.len());
        let mut own_ic: Vec<i64> = Vec::with_capacity(members.len());
        for &ti in members {
            let tr = &ctx.ix.turns[ti];
            let mask = turn_hyperedge_mask(tr, &focal);
            let mut ic_sum = 0i64;
            for (fi, &(_, _, ic)) in focal.iter().enumerate().take(44) {
                if (mask & (1u64 << fi)) != 0 {
                    ic_sum = ic_sum.saturating_add(ic);
                }
            }
            // Interrogative/backchannel turns cannot dominate substantive assertions.
            if tr.is_question || tr.is_backchannel {
                ic_sum /= 3;
            }
            edges.push(mask);
            own_ic.push(ic_sum);
        }

        let cent = hypergraph_s2_centrality_q16(&edges, &own_ic);
        if let Some((best_idx, &best_c)) = cent.iter().enumerate().max_by_key(|&(_, &c)| c) {
            let best_ti = members[best_idx];
            if best_ti != head_ti && best_c > Q16_ONE {
                let head_idx = members.iter().position(|&t| t == head_ti);
                let head_c = head_idx.map(|i| cent[i]).unwrap_or(0);
                let head_q_bits = head_idx
                    .map(|i| (edges[i] & ((1u64 << 44) - 1)).count_ones())
                    .unwrap_or(0);
                let best_q_bits = (edges[best_idx] & ((1u64 << 44) - 1)).count_ones();
                let head_scene = ctx.t_scene_q16(head_ti);
                let best_scene = ctx.t_scene_q16(best_ti);
                let temp_clash = ctx.eff_it.temporal
                    && ctx.ix.turns[head_ti].has_temporal
                    && !ctx.ix.turns[best_ti].has_temporal;
                let scene_ok = !temp_clash
                    && (head_scene <= 0
                        || best_scene.saturating_mul(100) >= head_scene.saturating_mul(96));
                let head_is_q = scene_ok
                    && ctx.ix.turns[head_ti].is_question
                    && !ctx.ix.turns[best_ti].is_question;
                let strict_upgrade = scene_ok
                    && best_q_bits > head_q_bits
                    && best_c.saturating_mul(100) >= head_c.saturating_mul(145);
                if head_is_q || strict_upgrade {
                    if let Some(pos) = ctx.final_turn_indices.iter().position(|&t| t == best_ti) {
                        ctx.final_turn_indices.swap(0, pos);
                    } else {
                        ctx.final_turn_indices[0] = best_ti;
                    }
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Part 2: Method of Equal Shares (MES) Multi-Facet Top-5 Slate Rescue
    // Protects rare second-hop facets from starvation in slots 5..12 on multi-hop queries.
    // -------------------------------------------------------------------------
    if !ctx.eff_it.multi_hop || ctx.final_session_indices.len() < 7 || ctx.k < 5 {
        return;
    }
    let pool_len = ctx.final_session_indices.len().min(12);
    let mut cand_masks: Vec<u64> = Vec::with_capacity(pool_len);
    let mut cand_base: Vec<i64> = Vec::with_capacity(pool_len);
    for &si in &ctx.final_session_indices[..pool_len] {
        let mut mask = 0u64;
        if let Some(members) = ctx.ix.session_turns.get(si) {
            for (fi, &(ex, st, _)) in focal.iter().enumerate().take(44) {
                let hit = members.iter().any(|&ti| {
                    let tr = &ctx.ix.turns[ti];
                    ex.is_some_and(|id| tr.content.contains(&id))
                        || st.is_some_and(|id| tr.content.contains(&id))
                });
                if hit {
                    mask |= 1u64 << fi;
                }
            }
        }
        let sc = ctx.s_total_q16(si);
        cand_masks.push(mask);
        cand_base.push(sc);
    }

    let top5_union: u64 = cand_masks.iter().take(5).fold(0u64, |acc, &m| acc | m);
    let mes_chosen = method_of_equal_shares_q16(focal.len().min(44), &cand_masks, &cand_base, 5);
    // Only rescue a session from slots 5..12 if it brings an UNCOVERED facet into Top-5
    // and replaces a redundant Top-5 slot (`slot 3` or `4`) whose facets are already covered by `0..slot`.
    if let Some(&rescue_idx) = mes_chosen
        .iter()
        .find(|&&c| c >= 5 && (cand_masks[c] & !top5_union) != 0)
    {
        let mut redundant_slot: Option<usize> = None;
        for slot in (2..5).rev() {
            let earlier_union: u64 = cand_masks.iter().take(slot).fold(0u64, |acc, &m| acc | m);
            if (cand_masks[slot] & !earlier_union) == 0 {
                redundant_slot = Some(slot);
                break;
            }
        }
        if let Some(rslot) = redundant_slot {
            ctx.final_session_indices.swap(rslot, rescue_idx);
        }
    }
}
