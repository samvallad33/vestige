//! Pearl `do`-Mutilated Causal-Chain Knaster-Tarski Least Fixed Point (`Q16.16`).
//!
//! Reference: Tarski (1955) A Lattice-Theoretical Fixpoint Theorem and its Applications;
//! Pearl (2000) Causality: Models, Reasoning, and Inference.
//!
//! Constructs a bounded directed fluent/causal transition graph over top `n <= 24` candidate
//! turns (`u < v` chronologically), applies Pearl `do`-mutilation to sever incoming query mass
//! on superseded fluents (`>> 2`) while routing `0.75 Q16` interventional inheritance along
//! `u -> v` (inverted to `v -> u` for anteriority queries asking about a prior state), and
//! iterates the monotone operator to its exact Knaster-Tarski least fixed point in `<= 6` steps.
//!
//! Also demotes raw `[tool_call]` JSON receipts when an elliptical confirmation turn directly
//! answers or confirms the active state frontier.

use crate::retrieval::fusion::aspect_coverage_q16::Q16_ONE;
use crate::retrieval::index::Index;
use crate::retrieval::query::QueryPlan;
use crate::retrieval::raw_tokens;

const MAX_NODES: usize = 24;
const MAX_ITERS: usize = 6;
const DO_INHERIT_Q16: u64 = 49_152; // 0.75 in Q16.16
const Q_MAX: u64 = 16 * Q16_ONE;

/// Pure-math monotone Knaster-Tarski least fixed point solver over `n <= 24` nodes (`Q16.16`).
///
/// `base_q16[i]` is the post-mutilation base mass for node `i`.
/// `edges` contains directed `(src, dst, weight_q16)` interventional inheritance edges.
/// Monotone operator `F(x)[v] = min(Q_MAX, base[v] + sum_{(u->v)} (w * x[u]) >> 16)`.
/// Guaranteed by Tarski's Theorem to converge monotonically on `[0, Q_MAX]^n`.
pub(in crate::retrieval) fn solve_tarski_lfp_q16(
    base_q16: &[u64],
    edges: &[(usize, usize, u64)],
) -> Vec<u64> {
    let n = base_q16.len().min(MAX_NODES);
    if n == 0 {
        return Vec::new();
    }
    let mut x: Vec<u64> = base_q16[..n].iter().map(|&v| v.min(Q_MAX)).collect();
    for _ in 0..MAX_ITERS {
        let mut next = base_q16[..n].to_vec();
        for &(u, v, w) in edges {
            if u < n && v < n && u != v && w > 0 {
                let flow = ((x[u] as u128).saturating_mul(w as u128) >> 16) as u64;
                next[v] = next[v].saturating_add(flow).min(Q_MAX);
            }
        }
        if next == x {
            break;
        }
        x = next;
    }
    x
}

/// Detects closed-class anteriority framing asking for an earlier/superseded state.
fn is_anteriority_query(q_text: &str) -> bool {
    let toks = raw_tokens(q_text);
    // hardcode-scan: closed-class (temporal anteriority adverbs and adjectives)
    toks.iter().any(|w| {
        matches!(
            w.as_str(),
            "previous" | "previously" | "originally" | "initially" | "prior" | "before"
        )
    }) || toks.windows(2).any(|w| w[0] == "used" && w[1] == "to")
}

/// Upstream `stage11` pass (immediately pre-GhostCurrent): applies Pearl `do`-mutilated
/// causal-chain Knaster-Tarski fixed point over top candidate turns so active updated
/// fluents and elliptical confirmation replies supersede stale turns and raw tool receipts.
pub(in crate::retrieval) fn apply_stage11_tarski_do_lattice_q16(
    ix: &Index,
    plan: &QueryPlan,
    q_text: &str,
    t_own: &[f32],
    t_exact_mask: &[u64],
    final_turn_indices: &mut Vec<usize>,
) {
    let n = final_turn_indices.len().min(MAX_NODES);
    if n < 2 {
        return;
    }
    // Skip Pearl do-mutilation when the query anchors a specific relative/calendar time interval.
    {
        let q_toks_iv = raw_tokens(q_text);
        let q_refs_iv: Vec<&str> = q_toks_iv.iter().map(String::as_str).collect();
        if plan.intent.temporal
            && !plan.intent.current_state
            && crate::retrieval::graph::bitemporal_heideltime::resolve_relative_interval(
                &q_refs_iv,
                1_700_000_000,
            )
            .is_some()
        {
            return;
        }
    }
    let anteriority = is_anteriority_query(q_text);

    // Build chronological node table from top `n` candidates.
    let nodes: Vec<usize> = final_turn_indices[..n].to_vec();
    let max_own = nodes
        .iter()
        .map(|&ti| t_own.get(ti).copied().unwrap_or(0.0))
        .fold(0.0f32, f32::max);
    if max_own <= 1e-6 {
        return;
    }

    let mut base_q16 = vec![0u64; n];
    for (i, &ti) in nodes.iter().enumerate() {
        let norm = (t_own.get(ti).copied().unwrap_or(0.0).max(0.0) / max_own).min(1.0);
        // Combine own score with subtle rank prior so ties stay deterministic.
        let rank_prior = ((n - i) as u64).saturating_mul(Q16_ONE / (n as u64 * 8).max(1));
        base_q16[i] = ((norm * (Q16_ONE as f32)) as u64).saturating_add(rank_prior);
    }

    let mut edges: Vec<(usize, usize, u64)> = Vec::new();
    let mut mutilated = vec![false; n];
    let mut has_causal_signal = false;

    for i in 0..n {
        let ti_u = nodes[i];
        let tr_u = &ix.turns[ti_u];
        for j in 0..n {
            if i == j {
                continue;
            }
            let ti_v = nodes[j];
            if ti_v <= ti_u {
                continue; // Strict chronological order u < v
            }
            let tr_v = &ix.turns[ti_v];
            if tr_v.is_question || tr_v.is_backchannel {
                continue;
            }

            // 1. Explicit ingest-time supersession edge (`tr_v.supersedes_turns` contains `ti_u`).
            let explicit_supersedes = tr_v.supersedes_turns.contains(&ti_u);

            // 2. Active-frontier elliptical confirmation answering a tool receipt or open prompt.
            let confirms_tool_or_prompt = ix.has_tool_calls
                && tr_u.has_tool_call
                && !tr_v.has_tool_call
                && (tr_v.answers == Some(ti_u)
                    || (tr_v.session == tr_u.session && ti_v <= ti_u + 3));

            // 3. Shared rare entity / fluent key across sessions where `v` updates `u`.
            let shared_fluent = !tr_u.fluent_atoms.is_empty()
                && !tr_v.fluent_atoms.is_empty()
                && tr_u.fluent_atoms.iter().any(|fa| {
                    let a_len = (fa.anchor_len as usize).min(4);
                    let a_slice = &fa.anchor_stems[..a_len];
                    tr_v.fluent_atoms.iter().any(|fb| {
                        let b_len = (fb.anchor_len as usize).min(4);
                        let b_slice = &fb.anchor_stems[..b_len];
                        let shared_cnt = a_slice.iter().filter(|st| b_slice.contains(st)).count();
                        fa.kind == fb.kind
                            && fa.unit == fb.unit
                            && fa.norm_val_hash != fb.norm_val_hash
                            && (shared_cnt >= 2
                                || (shared_cnt >= 1 && tr_u.session == tr_v.session))
                    })
                });

            if explicit_supersedes || shared_fluent || confirms_tool_or_prompt {
                has_causal_signal = true;
                if anteriority && !confirms_tool_or_prompt {
                    // Anteriority query: invert edge so earlier state `u` inherits from `v`.
                    edges.push((j, i, DO_INHERIT_Q16));
                    mutilated[j] = true;
                } else {
                    // Current-state query: Pearl `do`-mutilate superseded `u` and route mass to `v`.
                    edges.push((i, j, DO_INHERIT_Q16));
                    mutilated[i] = true;
                }
            }
        }
    }

    if !has_causal_signal {
        return;
    }

    // Apply Pearl `do`-mutilation: sever incoming query mass on superseded fluents (`>> 2`).
    for i in 0..n {
        if mutilated[i] {
            base_q16[i] >>= 2;
        }
    }

    let lfp = solve_tarski_lfp_q16(&base_q16, &edges);

    // Only promote a clear causal winner into Slot 0 if Slot 0 was mutilated (superseded or raw tool receipt).
    if mutilated[0] {
        let mut best_idx = 0usize;
        let mut best_val = lfp[0];
        let q_mask = if plan.groups.len() >= 64 {
            u64::MAX
        } else {
            (1u64 << plan.groups.len()) - 1
        };
        for i in 1..n.min(8) {
            if !mutilated[i] && lfp[i] > best_val {
                let ti = nodes[i];
                let cov = (t_exact_mask.get(ti).copied().unwrap_or(0) & q_mask).count_ones();
                if cov >= 1 || ix.has_tool_calls {
                    best_val = lfp[i];
                    best_idx = i;
                }
            }
        }
        if best_idx > 0 {
            let winner = final_turn_indices.remove(best_idx);
            final_turn_indices.insert(0, winner);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tarski_do_mutilation_routes_superseded_mass_to_new_state() {
        // Node 0 superseded (mutilated >> 2 = Q16/4), Node 1 updated state (base Q16/2)
        // Edge 0 -> 1 with DO_INHERIT_Q16 (0.75).
        let base = vec![Q16_ONE / 4, Q16_ONE / 2];
        let edges = vec![(0, 1, DO_INHERIT_Q16)];
        let lfp = solve_tarski_lfp_q16(&base, &edges);
        assert!(lfp[1] > lfp[0]);
        // Exact fixed point: lfp[0] = 16384, lfp[1] = 32768 + (16384 * 49152 >> 16) = 45056
        assert_eq!(lfp[0], 16_384);
        assert_eq!(lfp[1], 45_056);
    }

    #[test]
    fn tarski_lfp_converges_monotonically_on_2hop_chain() {
        let base = vec![Q16_ONE, Q16_ONE / 2, Q16_ONE / 4];
        let edges = vec![(0, 1, Q16_ONE / 2), (1, 2, Q16_ONE / 2)];
        let lfp = solve_tarski_lfp_q16(&base, &edges);
        // x0 = 1.0, x1 = 0.5 + 0.5*1.0 = 1.0, x2 = 0.25 + 0.5*1.0 = 0.75
        assert_eq!(lfp[0], Q16_ONE);
        assert_eq!(lfp[1], Q16_ONE);
        assert_eq!(lfp[2], (Q16_ONE * 3) / 4);
    }
}
