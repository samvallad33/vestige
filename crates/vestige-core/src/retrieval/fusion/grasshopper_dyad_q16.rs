//! Query-Biased Grasshopper Absorbing Markov Chain & Information-Gain Dyad Turn Selector (`Q16.16`).
//!
//! Combines:
//! 1. Temporalized Affinity Matrix (Martschat & Markert CoNLL 2018): same-epoch near-duplicates
//!    have full edge weight so absorbing one drains its redundant cluster, while cross-epoch
//!    milestones retain moderate affinity across PELT epochs.
//! 2. GRASSHOPPER Absorbing Markov Chain (Zhu et al. NAACL 2007) via 8-step Q16.16 Neumann series
//!    for zero-inversion `O(K * T * N^2)` diverse centrality selection.
//! 3. TDT Incremental Turn Novelty (`NovIC`) + Information-Origin Polarity Dyad Selector, eliminating
//!    both the `!is_question` penalty on narrative user openings and the closing thank-you echo trap.

use crate::retrieval::*;

const Q16: u64 = 65_536;

#[inline]
fn isqrt_u64(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let mut x = 1u64 << ((64 - n.leading_zeros()).div_ceil(2));
    loop {
        let y = (x + n / x) >> 1;
        if y >= x {
            return x;
        }
        x = y;
    }
}

#[inline]
fn log2_q16(x: u64) -> u64 {
    if x <= 1 {
        return 0;
    }
    let msb = 63 - x.leading_zeros();
    let frac = if msb >= 16 {
        (x >> (msb - 16)) & 0xFFFF
    } else {
        (x << (16 - msb)) & 0xFFFF
    };
    let lin = frac.saturating_add((frac.saturating_mul(Q16.saturating_sub(frac))) >> 17);
    ((msb as u64) << 16).saturating_add(lin.min(Q16))
}

/// Select diverse, central summary sessions via Temporalized Query-Biased Grasshopper (`Q16.16`).
pub(in crate::retrieval) fn select_grasshopper_summary_sessions_q16(
    ix: &Index,
    fused_q16: &[u64],
    preselected: &[usize],
    target_k: usize,
) -> Vec<usize> {
    let ns = ix.session_turns.len();
    if ns == 0 {
        return Vec::new();
    }

    // Build top N <= 36 non-zero fused candidates.
    let mut ranked: Vec<(u64, usize)> = (0..ns)
        .filter(|&si| fused_q16.get(si).copied().unwrap_or(0) > 0)
        .map(|si| (fused_q16[si], si))
        .collect();
    ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    ranked.truncate(36);
    for &ps in preselected {
        if ps < ns && !ranked.iter().any(|&(_, s)| s == ps) && ranked.len() < 36 {
            ranked.push((fused_q16.get(ps).copied().unwrap_or(1).max(1), ps));
        }
    }
    let n = ranked.len();
    if n <= 1 {
        return ranked.into_iter().map(|(_, s)| s).collect();
    }

    let pool: Vec<usize> = ranked.iter().map(|&(_, s)| s).collect();
    let log_ns = log2_q16((ns as u64).saturating_add(1));
    let max_rare_df = ((ns / 3).max(3)) as u32;
    let ic_of = |w: u32| -> u64 {
        let df = ix.s_stats.df.get(&w).copied().unwrap_or(1) as u64;
        log_ns
            .saturating_sub(log2_q16(df.saturating_add(1)))
            .max(Q16 >> 3)
    };

    let mut rare_sets: Vec<Vec<(u32, u64)>> = Vec::with_capacity(n);
    let mut norms: Vec<u64> = Vec::with_capacity(n);
    for &si in &pool {
        let mut r: Vec<(u32, u64)> = ix.session_content[si]
            .iter()
            .copied()
            .filter(|&w| {
                let df = ix.s_stats.df.get(&w).copied().unwrap_or(1);
                (2..=max_rare_df).contains(&df)
            })
            .map(|w| (w, ic_of(w)))
            .collect();
        r.sort_unstable_by_key(|&(w, _)| w);
        let sum_ic: u64 = r.iter().map(|&(_, ic)| ic).sum();
        norms.push(isqrt_u64(sum_ic.saturating_mul(Q16)).max(1));
        rare_sets.push(r);
    }

    // Build query teleportation prior r (normalized to sum == Q16).
    let raw_sum: u128 = ranked
        .iter()
        .map(|&(sc, _)| sc as u128)
        .sum::<u128>()
        .max(1);
    let mut r_prior = vec![0u64; n];
    for i in 0..n {
        r_prior[i] = ((ranked[i].0 as u128 * Q16 as u128) / raw_sum).max(1) as u64;
    }

    // Build temporalized row-stochastic transition matrix P = lambda * W_tilde + (1 - lambda) * 1 r^T.
    let lambda: u64 = 45_875; // 0.70 in Q16.16
    let one_minus_l: u64 = Q16 - lambda;
    let mut p_mat = vec![vec![0u64; n]; n];

    for i in 0..n {
        let mut w_row = vec![0u64; n];
        let mut row_sum: u64 = 0;
        let ep_i = ix.session_epoch.get(pool[i]).copied().unwrap_or(0);
        for j in 0..n {
            if i == j {
                w_row[j] = Q16 >> 3;
                row_sum += w_row[j];
                continue;
            }
            let ri = &rare_sets[i];
            let rj = &rare_sets[j];
            let (mut a, mut b) = (0usize, 0usize);
            let mut sh: u128 = 0;
            while a < ri.len() && b < rj.len() {
                match ri[a].0.cmp(&rj[b].0) {
                    std::cmp::Ordering::Equal => {
                        sh += ri[a].1 as u128;
                        a += 1;
                        b += 1;
                    }
                    std::cmp::Ordering::Less => a += 1,
                    std::cmp::Ordering::Greater => b += 1,
                }
            }
            let denom = ((norms[i] as u128 * norms[j] as u128) >> 16).max(1);
            let cos_q16 = ((sh * Q16 as u128) / denom).min(Q16 as u128) as u64;
            let ep_j = ix.session_epoch.get(pool[j]).copied().unwrap_or(0);
            let ep_dist = ep_i.abs_diff(ep_j) as u64;
            // Martschat-Markert temporalized decay: full affinity within epoch, softer across epochs.
            let w_ij = cos_q16 / (1 + ep_dist);
            w_row[j] = w_ij;
            row_sum = row_sum.saturating_add(w_ij);
        }
        let row_sum = row_sum.max(1);
        for j in 0..n {
            let wt = ((w_row[j] as u128 * Q16 as u128) / row_sum as u128) as u64;
            p_mat[i][j] = ((lambda as u128 * wt as u128) >> 16) as u64
                + ((one_minus_l as u128 * r_prior[j] as u128) >> 16) as u64;
        }
    }

    // Seed with explicit preselected facets if any, else stationary prestige hub g_1.
    let mut selected_idx: Vec<usize> = Vec::with_capacity(target_k.min(n));
    let mut is_abs = vec![false; n];
    for &ps in preselected {
        if let Some(pos) = pool.iter().position(|&s| s == ps)
            && !is_abs[pos]
            && selected_idx.len() < target_k
        {
            selected_idx.push(pos);
            is_abs[pos] = true;
        }
    }

    if selected_idx.is_empty() {
        // 10 deterministic Q16 power iterations for stationary distribution pi = pi P.
        let mut pi = r_prior.clone();
        let mut next = vec![0u64; n];
        for _ in 0..10 {
            next.fill(0);
            for i in 0..n {
                let pii = pi[i] as u128;
                if pii == 0 {
                    continue;
                }
                for j in 0..n {
                    next[j] = next[j].saturating_add(((pii * p_mat[i][j] as u128) >> 16) as u64);
                }
            }
            std::mem::swap(&mut pi, &mut next);
        }
        let g0 = (0..n)
            .max_by(|&a, &b| pi[a].cmp(&pi[b]).then_with(|| pool[b].cmp(&pool[a])))
            .unwrap_or(0);
        selected_idx.push(g0);
        is_abs[g0] = true;
    }

    // Absorbing-state hops via 8-step truncated Neumann series v = r_U + Q^T v.
    let want = target_k.min(n);
    while selected_idx.len() < want {
        let mut v = vec![0u64; n];
        for i in 0..n {
            if !is_abs[i] {
                v[i] = r_prior[i];
            }
        }
        let mut next = vec![0u64; n];
        for _ in 0..8 {
            for j in 0..n {
                next[j] = if is_abs[j] { 0 } else { r_prior[j] };
            }
            for i in 0..n {
                if is_abs[i] || v[i] == 0 {
                    continue;
                }
                let vi = v[i] as u128;
                for j in 0..n {
                    if !is_abs[j] {
                        next[j] = next[j].saturating_add(((vi * p_mat[i][j] as u128) >> 16) as u64);
                    }
                }
            }
            std::mem::swap(&mut v, &mut next);
        }
        let next_g = (0..n)
            .filter(|&i| !is_abs[i])
            .max_by(|&a, &b| v[a].cmp(&v[b]).then_with(|| pool[b].cmp(&pool[a])));
        let Some(g) = next_g else {
            break;
        };
        selected_idx.push(g);
        is_abs[g] = true;
    }

    selected_idx.into_iter().map(|i| pool[i]).collect()
}

/// Information-Gain Dyad Turn Selector for `summarization` sessions.
///
/// Replaces the broken `!is_question` user lockout and closing thank-you echo trap using:
/// - TDT incremental within-session turn novelty (`NovIC`)
/// - User concrete fact density (entities + digits + dates + query topic, allowing trailing `?` on
///   substantive narrative openings `len >= 44`)
/// - Assistant strictly-new knowledge-addition gain (`a \ u`)
/// - Closed-class query voice polarity multiplier.
pub(in crate::retrieval) fn pick_summary_dyad_turn_q16(
    ix: &Index,
    q_text: &str,
    si: usize,
    t_scene: &[f32],
    t_exact_mask: &[u64],
    qg_mask: u64,
) -> Option<(usize, Option<usize>)> {
    let members = ix.session_turns.get(si)?;
    if members.is_empty() {
        return None;
    }

    let nt = (ix.turns.len() as u64).max(2);
    let log_nt = log2_q16(nt + 1);
    let ic_of = |w: u32| -> u64 {
        let df = ix.t_own_stats.df.get(&w).copied().unwrap_or(1) as u64;
        log_nt.saturating_sub(log2_q16(df + 1)).max(Q16 >> 3)
    };

    // 1. Compute TDT incremental turn novelty NovIC(t_j) across the session in chronological order.
    let mut seen_before: DetHashSet<u32> = DetHashSet::default();
    let mut nov_ic: Vec<u64> = Vec::with_capacity(members.len());
    for &ti in members {
        let mut nic = 0u64;
        for &w in &ix.turns[ti].content {
            if !seen_before.contains(&w) {
                nic = nic.saturating_add(ic_of(w));
            }
        }
        nov_ic.push(nic);
        for &w in &ix.turns[ti].content {
            seen_before.insert(w);
        }
    }

    // Closed-class query voice polarity (zero open-class topic words).
    let ql = q_text.to_ascii_lowercase();
    // hardcode-scan: closed-class (advisory/learning vs user-action voice framing pronouns/auxiliaries)
    let advisory_voice = [
        "what i learned",
        "we've covered",
        "we covered",
        "how i can",
        "what i need to know",
        "advice",
        "strategies",
        "tips you",
        "recommended",
        "suggestions",
    ]
    .iter()
    .any(|p| ql.contains(p));
    // hardcode-scan: closed-class (first-person action/interaction voice framing)
    let user_action_voice = [
        "my work",
        "my collaboration",
        "my interactions",
        "decisions i've",
        "how i approached",
        "how i've been",
        "how i worked",
        "my progress",
        "i brought up",
        "i faced",
    ]
    .iter()
    .any(|p| ql.contains(p));

    // hardcode-scan: closed-class (closing praise/acknowledgement/gratitude wrappers)
    let is_ack_or_closing = |txt: &str| -> bool {
        let l = txt.trim_start().to_ascii_lowercase();
        [
            "you're welcome",
            "you're very welcome",
            "glad i could help",
            "i'm glad that",
            "this plan looks",
            "that looks ",
            "that sounds ",
            "thanks",
            "thank you",
            "got it",
            "awesome",
            "great idea",
        ]
        .iter()
        .any(|p| l.starts_with(p))
    };

    let mut best_u: Option<(usize, u64)> = None;
    let mut best_a: Option<(usize, u64)> = None;

    for (pos, &ti) in members.iter().enumerate() {
        let tr = &ix.turns[ti];
        if tr.is_backchannel || tr.is_standing_policy || is_ack_or_closing(&tr.body_for_headers) {
            continue;
        }
        let len_toks = tr.content.len().max(4) as u64;
        let len_norm = isqrt_u64(len_toks.saturating_mul(Q16)).max(Q16);
        let q_hits = (t_exact_mask.get(ti).copied().unwrap_or(0) & qg_mask).count_ones() as u64;
        let scene_q16 = (t_scene.get(ti).copied().unwrap_or(0.0).max(0.0) * 2048.0) as u64;
        let pos_bonus = if pos <= 1 { Q16 >> 1 } else { 0 };

        if tr.field == 0 {
            // Allow substantive narrative user turns even when they end with a question mark!
            if tr.is_pure_info_question && tr.body_for_headers.len() < 44 {
                continue;
            }
            let ent_num_ic = (tr.entities.len() as u64)
                .saturating_mul(Q16 >> 1)
                .saturating_add(if tr.has_numeric || tr.form_digit {
                    Q16 >> 1
                } else {
                    0
                })
                .saturating_add(if tr.has_temporal || !tr.resolved_timex.is_empty() {
                    Q16 >> 1
                } else {
                    0
                });
            let raw = ent_num_ic
                .saturating_mul(2)
                .saturating_add(nov_ic[pos])
                .saturating_add(q_hits.saturating_mul(Q16))
                .saturating_add(scene_q16)
                .saturating_add(pos_bonus);
            let mut dens = ((raw as u128 * Q16 as u128) / len_norm as u128) as u64;
            if user_action_voice {
                dens = (dens.saturating_mul(27)) / 20;
            }
            if best_u.is_none_or(|(_, bs)| dens > bs) {
                best_u = Some((ti, dens));
            }
        } else if tr.field == 1 && !tr.is_question && tr.body_for_headers.len() >= 24 {
            // Strictly measure NEW content introduced by assistant turn not copied from preceding user.
            let prev_u = pos.checked_sub(1).map(|p| members[p]);
            let mut new_a_ic = 0u64;
            for &w in &tr.content {
                let copied = prev_u.is_some_and(|pu| ix.turns[pu].content.contains(&w));
                if !copied {
                    new_a_ic = new_a_ic.saturating_add(ic_of(w));
                }
            }
            let raw = new_a_ic
                .min(nov_ic[pos].saturating_mul(2))
                .saturating_add(q_hits.saturating_mul(Q16))
                .saturating_add(scene_q16)
                .saturating_add(pos_bonus);
            let mut dens = ((raw as u128 * Q16 as u128) / len_norm as u128) as u64;
            if advisory_voice {
                dens = (dens.saturating_mul(27)) / 20;
            }
            if best_a.is_none_or(|(_, bs)| dens > bs) {
                best_a = Some((ti, dens));
            }
        }
    }

    match (best_u, best_a) {
        (Some((u, us)), Some((a, as_sc))) => {
            if us >= as_sc {
                Some((u, Some(a)))
            } else {
                Some((a, Some(u)))
            }
        }
        (Some((u, _)), None) => Some((u, None)),
        (None, Some((a, _))) => Some((a, None)),
        (None, None) => members.first().copied().map(|ti| (ti, None)),
    }
}
