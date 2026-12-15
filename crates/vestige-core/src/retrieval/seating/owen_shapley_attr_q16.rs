//! Owen-Shapley Coalitional Speaker-Attribution Core (`Q16.16`).
//!
//! Reference: Shapley (1953) A Value for n-Person Games; Owen (1977) Values of Games with a Priori Unions.
//!
//! Solves wrong-speaker vocative echo inversions in named-speaker dialogues directly before
//! `rsb_seat_behind` and `rank1_gatekeeper_keep_rsb_head` in `stage08_c2_seating.rs`.
//!
//! Partitions the top `n <= 8` candidate turns into a priori unions `P = {P_1, ..., P_m}` by
//! `(session, speaker)`, strips vocative-addressed queried-speaker tokens from non-queried
//! speakers' credit masks, adds `+1.0 Q16` Agent-Subject synergy for declarative queried-speaker
//! turns covering >= 1 non-speaker query facet, and computes the exact integer Owen value.

use std::collections::{BTreeMap, BTreeSet};

use crate::retrieval::fusion::aspect_coverage_q16::{Q16_ONE, aspect_ic_q16};
use crate::retrieval::index::Index;
use crate::retrieval::query::QueryPlan;
use crate::retrieval::raw_tokens;

const MAX_PLAYERS: usize = 8;

/// Precomputed integer factorials `0!..=8!`.
const FACT: [u64; 9] = [1, 1, 2, 6, 24, 120, 720, 5_040, 40_320];

/// Player specification for the exact Owen-Shapley coalitional game.
#[derive(Clone, Debug)]
pub(in crate::retrieval) struct OwenPlayer {
    pub(in crate::retrieval) union_id: usize,
    pub(in crate::retrieval) facet_mask: u64,
    pub(in crate::retrieval) is_agent_subject: bool,
    pub(in crate::retrieval) is_vocative_echo: bool,
}

/// Computes exact `Q16.16` Owen-Shapley values over `players` (`len <= 8`).
///
/// Characteristic function:
/// `v(S) = sum_{g in union_{i in S} facet_mask[i]} facet_ic_q16[g] + sum_{i in S} agent_bonus[i]`
/// where `agent_bonus = Q16_ONE` for `is_agent_subject` and `0` otherwise.
/// Uses exact Owen (1977) coalitional weights:
/// `W(T, R) = (|T|! (m - |T| - 1)! / m!) * (|R|! (|P_k| - |R| - 1)! / |P_k|!)`.
pub(in crate::retrieval) fn compute_owen_values_q16(
    players: &[OwenPlayer],
    facet_ic_q16: &[u64],
) -> Vec<i64> {
    let n = players.len().min(MAX_PLAYERS);
    if n == 0 {
        return Vec::new();
    }

    // Group player indices by union_id deterministically.
    let mut union_map: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (i, p) in players.iter().take(n).enumerate() {
        union_map.entry(p.union_id).or_default().push(i);
    }
    let unions: Vec<Vec<usize>> = union_map.into_values().collect();
    let m = unions.len();
    if m == 0 || m > MAX_PLAYERS {
        return vec![0i64; n];
    }

    // Precompute aggregate facet mask for each union.
    let union_masks: Vec<u64> = unions
        .iter()
        .map(|members| {
            let mut acc = 0u64;
            for &pi in members {
                acc |= players[pi].facet_mask;
            }
            acc
        })
        .collect();

    let mask_val = |mask: u64| -> u64 {
        let mut s = 0u64;
        let mut bits = mask;
        while bits != 0 {
            let g = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            if let Some(&ic) = facet_ic_q16.get(g) {
                s = s.saturating_add(ic);
            }
        }
        s
    };

    let mut owen = vec![0i64; n];
    let fact_m = FACT[m] as u128;

    for (uk, members) in unions.iter().enumerate() {
        let pk = members.len();
        if pk == 0 || pk > MAX_PLAYERS {
            continue;
        }
        let fact_pk = FACT[pk] as u128;
        let other_unions: Vec<usize> = (0..m).filter(|&u| u != uk).collect();
        let num_t_subsets = 1usize << other_unions.len();

        for (pos_in_u, &pi) in members.iter().enumerate() {
            let other_members: Vec<usize> = members
                .iter()
                .enumerate()
                .filter(|&(j, _)| j != pos_in_u)
                .map(|(_, &idx)| idx)
                .collect();
            let num_r_subsets = 1usize << other_members.len();

            let mut acc_num: i128 = 0;
            let denom: i128 = (fact_m * fact_pk) as i128;

            for t_bits in 0..num_t_subsets {
                let t_sz = t_bits.count_ones() as usize;
                let w_t = (FACT[t_sz] as u128) * (FACT[m - t_sz - 1] as u128);
                let mut t_mask = 0u64;
                for (b, &ou) in other_unions.iter().enumerate() {
                    if (t_bits & (1usize << b)) != 0 {
                        t_mask |= union_masks[ou];
                    }
                }

                for r_bits in 0..num_r_subsets {
                    let r_sz = r_bits.count_ones() as usize;
                    let w_r = (FACT[r_sz] as u128) * (FACT[pk - r_sz - 1] as u128);
                    let mut base_mask = t_mask;
                    for (b, &om) in other_members.iter().enumerate() {
                        if (r_bits & (1usize << b)) != 0 {
                            base_mask |= players[om].facet_mask;
                        }
                    }

                    let added_bits = players[pi].facet_mask & !base_mask;
                    let mut marginal = mask_val(added_bits) as i128;
                    if players[pi].is_agent_subject {
                        marginal += Q16_ONE as i128;
                    }
                    if players[pi].is_vocative_echo {
                        marginal -= (Q16_ONE / 2) as i128;
                    }
                    acc_num += marginal * ((w_t * w_r) as i128);
                }
            }
            owen[pi] = (acc_num / denom.max(1)) as i64;
        }
    }

    owen
}

/// Detects whether a turn begins with a vocative address targeting one of `queried_sp`
/// (e.g., `"Hey Melanie, ..."` or `"Caroline, did you..."`) while spoken by someone else.
fn is_vocative_address_to(body: &str, queried_sp: &BTreeSet<String>) -> bool {
    let head: Vec<String> = raw_tokens(body).into_iter().take(4).collect();
    if head.is_empty() {
        return false;
    }
    // hardcode-scan: closed-class (vocative interjection greetings)
    let starts_greeting = matches!(
        head[0].as_str(),
        "hey" | "hi" | "hello" | "oh" | "well" | "so" | "dear" | "wow" | "aww" | "yeah"
    );
    if queried_sp.contains(&head[0]) {
        return true;
    }
    if starts_greeting && head.len() >= 2 && queried_sp.contains(&head[1]) {
        return true;
    }
    false
}

/// Upstream `stage08` seating pass: runs immediately BEFORE `rsb_seat_behind` and
/// `rank1_gatekeeper_keep_rsb_head` to replace wrong-speaker vocative echoes at Slot 0
/// with the highest Owen-Shapley queried-speaker declarative turn in Top-5.
pub(in crate::retrieval) fn apply_stage08_owen_shapley_attr_seat(
    ix: &Index,
    plan: &QueryPlan,
    q_text: &str,
    t_exact_mask: &[u64],
    t_scene: &[f32],
    final_turn_indices: &mut Vec<usize>,
) {
    if final_turn_indices.len() < 2 {
        return;
    }
    let has_named = ix
        .turns
        .iter()
        .take(64)
        .any(|t| !t.speaker.is_empty() && t.speaker != "user" && t.speaker != "assistant");
    if !has_named {
        return;
    }

    let q_toks = raw_tokens(q_text);
    let mut queried_sp: BTreeSet<String> = BTreeSet::new();
    for t in ix.turns.iter().take(256) {
        let sp = t.speaker.to_ascii_lowercase();
        if !sp.is_empty() && sp != "user" && sp != "assistant" && q_toks.iter().any(|w| w == &sp) {
            queried_sp.insert(sp);
        }
    }
    // Only act when the query names specific speaker(s) (typically 1 queried agent).
    if queried_sp.is_empty() || queried_sp.len() > 2 {
        return;
    }

    // Slot 0 must currently be an UNMENTIONED speaker (otherwise don't disturb a queried speaker head).
    let head_ti = final_turn_indices[0];
    let head_sp = ix.turns[head_ti].speaker.to_ascii_lowercase();
    if queried_sp.contains(&head_sp) {
        return;
    }

    let n = final_turn_indices.len().min(MAX_PLAYERS);
    let ns_u32 = (ix.session_turns.len() as u32).max(1);

    // Build speaker-group mask and per-group IC weights.
    let mut sp_group_mask = 0u64;
    let mut facet_ic_q16 = vec![0u64; plan.groups.len().min(64)];
    for (gi, g_word) in plan.groups.iter().take(64).enumerate() {
        let g_low = g_word.to_ascii_lowercase();
        if queried_sp.contains(&g_low) {
            sp_group_mask |= 1u64 << gi;
        }
        let df = ix
            .vocab
            .get(g_word)
            .and_then(|id| ix.s_stats.df.get(&id).copied())
            .unwrap_or(1);
        facet_ic_q16[gi] = aspect_ic_q16(df.max(1), ns_u32);
    }

    // Assign deterministic union_id per `(session, speaker)`.
    let mut union_ids: BTreeMap<(usize, String), usize> = BTreeMap::new();
    let mut players: Vec<OwenPlayer> = Vec::with_capacity(n);
    for &ti in &final_turn_indices[..n] {
        let tr = &ix.turns[ti];
        let sp_low = tr.speaker.to_ascii_lowercase();
        let next_uid = union_ids.len();
        let uid = *union_ids
            .entry((tr.session, sp_low.clone()))
            .or_insert(next_uid);

        let raw_mask = t_exact_mask.get(ti).copied().unwrap_or(0);
        let is_queried = queried_sp.contains(&sp_low);
        let is_voc_echo = !is_queried && is_vocative_address_to(&tr.body_for_headers, &queried_sp);
        // De-vocative mask: non-queried speakers do not earn speaker-name credit from vocative address.
        let devoc_mask = if !is_queried {
            raw_mask & !sp_group_mask
        } else {
            raw_mask
        };
        let non_sp_hits = (devoc_mask & !sp_group_mask).count_ones();
        let is_agent_subject =
            is_queried && !tr.is_question && !tr.is_backchannel && non_sp_hits >= 1;

        players.push(OwenPlayer {
            union_id: uid,
            facet_mask: devoc_mask,
            is_agent_subject,
            is_vocative_echo: is_voc_echo,
        });
    }

    let owen = compute_owen_values_q16(&players, &facet_ic_q16);
    let head_scene = t_scene.get(head_ti).copied().unwrap_or(0.0);
    let head_owen = owen[0];

    // Only override Slot 0 when Slot 0 is a wrong-speaker vocative echo or interrogative turn.
    if !players[0].is_vocative_echo && !ix.turns[head_ti].is_question {
        return;
    }

    // Search Top-5 for the strongest queried-speaker Agent-Subject turn with strictly higher Owen value.
    let top_win = n.min(5);
    let mut best_pos: Option<usize> = None;
    let mut best_owen = head_owen;
    for pos in 1..top_win {
        let ti = final_turn_indices[pos];
        let tr = &ix.turns[ti];
        let sp_low = tr.speaker.to_ascii_lowercase();
        if !queried_sp.contains(&sp_low) || tr.is_question || tr.is_backchannel {
            continue;
        }
        let sc = t_scene.get(ti).copied().unwrap_or(0.0);
        if sc >= head_scene * 0.65 && owen[pos] > best_owen {
            best_owen = owen[pos];
            best_pos = Some(pos);
        }
    }

    if let Some(pos) = best_pos {
        let winner = final_turn_indices.remove(pos);
        final_turn_indices.insert(0, winner);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn owen_shapley_beats_vocative_echo_with_agent_subject() {
        // Player 0: wrong-speaker vocative echo, de-vocatived mask covers facet 1.
        // Player 1: queried speaker declarative agent-subject covering facet 1.
        let players = vec![
            OwenPlayer {
                union_id: 0,
                facet_mask: 0b10,
                is_agent_subject: false,
                is_vocative_echo: true,
            },
            OwenPlayer {
                union_id: 1,
                facet_mask: 0b10,
                is_agent_subject: true,
                is_vocative_echo: false,
            },
        ];
        let ic = vec![Q16_ONE, Q16_ONE];
        let vals = compute_owen_values_q16(&players, &ic);
        assert!(
            vals[1] > vals[0],
            "queried agent-subject must strictly outrank vocative echo: {:?}",
            vals
        );
    }

    #[test]
    fn vocative_detector_matches_greeting_and_direct_address() {
        let mut qsp = BTreeSet::new();
        qsp.insert("melanie".to_string());
        assert!(is_vocative_address_to(
            "Hey Melanie, how was your trip?",
            &qsp
        ));
        assert!(is_vocative_address_to("Melanie, did you paint that?", &qsp));
        assert!(!is_vocative_address_to(
            "I went hiking with Melanie yesterday.",
            &qsp
        ));
    }
}
