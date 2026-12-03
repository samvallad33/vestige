//! Shahaf-Guestrin Metro-Map Bottleneck Viterbi Longitudinal Trajectory Solver (`Q16.16`).
//!
//! Solves chronological event-ordering queries over long multi-session histories by finding the
//! maximum-coherence chronological session chain across unsupervised PELT epochs, explicitly
//! maximizing weakest-link bottleneck coherence (`Connecting the Dots`, Shahaf & Guestrin KDD 2010)
//! while preserving shared thread spines and rewarding milestone progression (`1 - 0.5 * Jaccard`).

use crate::retrieval::*;

const Q16: u64 = 65_536;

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

#[inline]
fn isqrt_u128(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let mut x = 1u128 << ((128 - n.leading_zeros()).div_ceil(2));
    loop {
        let y = (x + n / x) >> 1;
        if y >= x {
            return x;
        }
        x = y;
    }
}

/// Result of Metro-Map Viterbi chain decoding.
pub(in crate::retrieval) struct MetroChainResult {
    pub(in crate::retrieval) sessions: Vec<usize>,
    pub(in crate::retrieval) bottleneck_q16: u64,
}

/// Select a coherent chronological session spine via bottleneck-regularized Viterbi DP.
pub(in crate::retrieval) fn select_metro_chain_sessions_q16(
    ix: &Index,
    q_text: &str,
    plan: &QueryPlan,
    candidate_order: &[usize],
    s_score: &[f32],
    bridge_boost: &[f32],
    target_k: usize,
) -> Option<MetroChainResult> {
    let ns = ix.session_turns.len();
    if ns < 6 || candidate_order.len() < 3 {
        return None;
    }

    let k = target_k.clamp(3, 5);
    let log_ns = log2_q16((ns as u64).saturating_add(1));
    let max_rare_df = ((ns / 3).max(3)) as u32;
    let ic_of = |w: u32| -> u64 {
        let df = ix.s_stats.df.get(&w).copied().unwrap_or(1) as u64;
        log_ns
            .saturating_sub(log2_q16(df.saturating_add(1)))
            .max(Q16 >> 3)
    };

    // Extract topic query IDs (excluding closed-class ordering/meta framing words).
    // hardcode-scan: closed-class (chronological ordering and meta-conversational framing tokens)
    let is_order_frame = |w: &str| {
        matches!(
            w,
            "list"
                | "order"
                | "chronological"
                | "brought"
                | "mentioned"
                | "discussed"
                | "different"
                | "aspects"
                | "throughout"
                | "across"
                | "conversations"
                | "conversation"
                | "earliest"
                | "latest"
                | "first"
                | "last"
                | "mention"
                | "specific"
                | "events"
                | "milestones"
                | "timeline"
                | "sequence"
                | "phases"
                | "steps"
                | "topics"
        )
    };

    let mut topic_ids: Vec<(u32, u64)> = Vec::new();
    for qt in &plan.terms {
        if !qt.exact_hit {
            continue;
        }
        let name = ix
            .vocab
            .names
            .get(qt.id as usize)
            .map(String::as_str)
            .unwrap_or("");
        if name.starts_with('\u{1}') || name.starts_with("__") || is_order_frame(name) {
            continue;
        }
        let df = ix.s_stats.df.get(&qt.id).copied().unwrap_or(0);
        if (1..=max_rare_df).contains(&df) && !topic_ids.iter().any(|&(id, _)| id == qt.id) {
            topic_ids.push((qt.id, ic_of(qt.id)));
        }
    }
    if topic_ids.is_empty() {
        for w in raw_tokens(q_text) {
            if !is_content(&w) || is_order_frame(&w) {
                continue;
            }
            if let Some(id) = ix.vocab.get(&w) {
                let df = ix.s_stats.df.get(&id).copied().unwrap_or(0);
                if df >= 1 && !topic_ids.iter().any(|&(tid, _)| tid == id) {
                    topic_ids.push((id, ic_of(id)));
                }
            }
        }
    }

    // Helper: opening substantive user turn for session `si`.
    let opening_user_turn = |si: usize| -> Option<usize> {
        ix.session_turns[si].iter().copied().find(|&ti| {
            let tr = &ix.turns[ti];
            tr.field == 0 && !tr.is_backchannel && !tr.is_standing_policy
        })
    };

    // 1. Build epoch-balanced candidate pool V (|V| <= 48), sorted chronologically by session index.
    let n_epochs = ix.epoch_bounds.len().max(1);
    let per_epoch = 48usize.div_ceil(n_epochs).max(6);
    let mut by_epoch: Vec<Vec<(u64, usize)>> = vec![Vec::new(); n_epochs];

    let max_sight = candidate_order
        .iter()
        .map(|&si| (s_score[si] + bridge_boost[si]).max(0.0))
        .fold(0.0f32, f32::max)
        .max(1e-6);

    for (rank_i, &si) in candidate_order.iter().enumerate() {
        let Some(uti) = opening_user_turn(si) else {
            continue;
        };
        let ep = (ix.session_epoch.get(si).copied().unwrap_or(0) as usize).min(n_epochs - 1);
        let sight_q16 =
            (((s_score[si] + bridge_boost[si]).max(0.0) / max_sight) * Q16 as f32) as u64;
        let mut incipit_ic = 0u64;
        for &(tid, ic) in &topic_ids {
            if ix.turns[uti].content.contains(&tid) {
                incipit_ic = incipit_ic.saturating_add(ic);
            }
        }
        let rank_prior = Q16 / (1 + (rank_i as u64) / 4);
        let score = incipit_ic
            .saturating_mul(2)
            .saturating_add(sight_q16)
            .saturating_add(rank_prior >> 2);
        by_epoch[ep].push((score, si));
    }

    let mut pool: Vec<usize> = Vec::with_capacity(48);
    for ep_list in &mut by_epoch {
        ep_list.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for &(_, si) in ep_list.iter().take(per_epoch) {
            if !pool.contains(&si) {
                pool.push(si);
            }
        }
    }
    for &si in candidate_order.iter().take(24) {
        if pool.len() >= 48 {
            break;
        }
        if opening_user_turn(si).is_some() && !pool.contains(&si) {
            pool.push(si);
        }
    }
    pool.sort_unstable();
    let v_n = pool.len();
    if v_n < 3 {
        return None;
    }

    // 2. Precompute per-node user rare-term sets, IC norms, and node potentials phi(v).
    let mut node_rare: Vec<Vec<(u32, u64)>> = Vec::with_capacity(v_n);
    let mut node_all_u: Vec<DetHashSet<u32>> = Vec::with_capacity(v_n);
    let mut node_norm: Vec<u128> = Vec::with_capacity(v_n);
    let mut phi: Vec<u64> = Vec::with_capacity(v_n);

    let max_topic_ic: u64 = topic_ids.iter().map(|&(_, ic)| ic).sum::<u64>().max(Q16);

    for &si in &pool {
        let mut rare_map: Vec<(u32, u64)> = Vec::new();
        let mut all_u: DetHashSet<u32> = DetHashSet::default();
        let mut incipit_ic: u64 = 0;

        if let Some(uti) = opening_user_turn(si) {
            for &(tid, ic) in &topic_ids {
                if ix.turns[uti].content.contains(&tid) {
                    incipit_ic = incipit_ic.saturating_add(ic);
                }
            }
        }
        for &ti in &ix.session_turns[si] {
            let tr = &ix.turns[ti];
            if tr.field != 0 || tr.is_backchannel || tr.is_standing_policy {
                continue;
            }
            for &w in &tr.content {
                if all_u.insert(w) {
                    let df = ix.s_stats.df.get(&w).copied().unwrap_or(1);
                    if (2..=max_rare_df).contains(&df) {
                        rare_map.push((w, ic_of(w)));
                    }
                }
            }
        }
        rare_map.sort_unstable_by_key(|&(w, _)| w);
        let norm_sq: u128 = rare_map.iter().map(|&(_, ic)| ic as u128).sum();
        let norm = isqrt_u128(norm_sq.saturating_mul(Q16 as u128)).max(1);

        let inc_norm = ((incipit_ic as u128 * Q16 as u128) / max_topic_ic as u128) as u64;
        let inc_sq = ((inc_norm as u128 * inc_norm as u128) >> 16) as u64;
        let sight_q16 =
            (((s_score[si] + bridge_boost[si]).max(0.0) / max_sight) * Q16 as f32) as u64;
        let nov_q16 = ix.session_novelty_q16.get(si).copied().unwrap_or(Q16 >> 1);
        let is_init = opening_user_turn(si).is_some_and(|ti| ix.turns[ti].is_initiative);
        let pot = inc_sq
            .saturating_mul(3)
            .saturating_add(sight_q16)
            .saturating_add(if is_init { Q16 >> 2 } else { 0 })
            .saturating_add(nov_q16 >> 2);

        node_rare.push(rare_map);
        node_all_u.push(all_u);
        node_norm.push(norm);
        phi.push(pot);
    }

    // 3. Pairwise directed longitudinal coherence psi(u -> v) for u < v.
    let edge_psi = |u: usize, v: usize| -> i64 {
        let ru = &node_rare[u];
        let rv = &node_rare[v];
        let mut i = 0usize;
        let mut j = 0usize;
        let mut shared_ic: u128 = 0;
        while i < ru.len() && j < rv.len() {
            match ru[i].0.cmp(&rv[j].0) {
                std::cmp::Ordering::Equal => {
                    shared_ic += ru[i].1 as u128;
                    i += 1;
                    j += 1;
                }
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
            }
        }
        let denom = (node_norm[u].saturating_mul(node_norm[v]) >> 16).max(1);
        let coh_q16 = ((shared_ic.saturating_mul(Q16 as u128)) / denom).min(Q16 as u128) as u64;

        let inter_u = node_all_u[u]
            .iter()
            .filter(|w| node_all_u[v].contains(w))
            .count() as u64;
        let union_u = (node_all_u[u].len() + node_all_u[v].len())
            .saturating_sub(inter_u as usize)
            .max(1) as u64;
        let jacc_q16 = (inter_u.saturating_mul(Q16)) / union_u;
        let prog_factor = Q16.saturating_sub(jacc_q16 >> 1);
        let mut val = ((coh_q16 as u128 * prog_factor as u128) >> 16) as i64;

        let su = pool[u];
        let sv = pool[v];
        if ix
            .session_rsb_back
            .get(sv)
            .is_some_and(|edges| edges.iter().any(|&(_, prev)| prev == su))
        {
            val += (Q16 >> 2) as i64;
        }
        let ep_u = ix.session_epoch.get(su).copied().unwrap_or(0);
        let ep_v = ix.session_epoch.get(sv).copied().unwrap_or(0);
        if ep_u == ep_v {
            val -= ((Q16 * 3) >> 3) as i64;
        }
        val
    };

    // 4. Bottleneck-Regularized Viterbi DP (O(K * |V|^2)).
    let neg_inf = i64::MIN / 4;
    let max_len = k.min(v_n);
    let mut dp = vec![vec![neg_inf; v_n]; max_len + 1];
    let mut bottle = vec![vec![0u64; v_n]; max_len + 1];
    let mut back = vec![vec![usize::MAX; v_n]; max_len + 1];

    for v in 0..v_n {
        dp[1][v] = phi[v] as i64;
        bottle[1][v] = Q16;
    }

    for len in 2..=max_len {
        for v in (len - 1)..v_n {
            let mut best_sc = neg_inf;
            let mut best_u = usize::MAX;
            let mut best_b = 0u64;
            for u in (len - 2)..v {
                if dp[len - 1][u] <= neg_inf / 2 {
                    continue;
                }
                let e_val = edge_psi(u, v);
                let e_pos = e_val.max(0) as u64;
                let new_b = bottle[len - 1][u].min(e_pos);
                let cand = dp[len - 1][u]
                    .saturating_add(phi[v] as i64)
                    .saturating_add((e_val.saturating_mul(3)) >> 1)
                    .saturating_add((new_b as i64) >> 1);
                if cand > best_sc {
                    best_sc = cand;
                    best_u = u;
                    best_b = new_b;
                }
            }
            dp[len][v] = best_sc;
            back[len][v] = best_u;
            bottle[len][v] = best_b;
        }
    }

    // Choose optimal chain length len* in [2..=max_len] by length-normalized score + span bonus.
    let tau_coh: u64 = Q16 >> 4; // 0.0625 minimum weakest-link coherence
    let mut best_end: Option<(usize, usize, i64, u64)> = None;
    for len in 2..=max_len {
        for v in (len - 1)..v_n {
            if dp[len][v] <= neg_inf / 2 {
                continue;
            }
            let b_val = bottle[len][v];
            let span_bonus = if len >= 3 && b_val >= tau_coh {
                ((len as i64) * (Q16 as i64)) >> 2
            } else {
                0
            };
            let norm_sc = (dp[len][v] / len as i64).saturating_add(span_bonus);
            if best_end.is_none_or(|(_, _, bs, _)| norm_sc > bs) {
                best_end = Some((len, v, norm_sc, b_val));
            }
        }
    }

    let (best_len, end_v, _, best_b) = best_end?;
    if best_b < tau_coh {
        return None;
    }

    let mut chain_idx: Vec<usize> = Vec::with_capacity(best_len);
    let mut cur_v = end_v;
    let mut cur_l = best_len;
    while cur_l >= 1 && cur_v < v_n {
        chain_idx.push(cur_v);
        cur_v = back[cur_l][cur_v];
        cur_l -= 1;
    }
    chain_idx.reverse();

    // Order Top-5 slots: highest-potential anchor first for Any@1, followed by chronological chain peers.
    let mut chain_sessions: Vec<usize> = chain_idx.iter().map(|&idx| pool[idx]).collect();
    if let Some((best_pos, _)) = chain_idx
        .iter()
        .enumerate()
        .max_by_key(|&(_, &idx)| (phi[idx], std::cmp::Reverse(pool[idx])))
    {
        if best_pos > 0 {
            let lead = chain_sessions.remove(best_pos);
            chain_sessions.insert(0, lead);
        }
    }

    // Fill remaining slots up to target_k from highest-attachment uncovered epochs, then fallback tail.
    let mut used_ep: DetHashSet<u16> = chain_sessions
        .iter()
        .map(|&si| ix.session_epoch.get(si).copied().unwrap_or(0))
        .collect();
    while chain_sessions.len() < k {
        let mut best_ext: Option<(usize, i64)> = None;
        for (idx, &si) in pool.iter().enumerate() {
            if chain_sessions.contains(&si) {
                continue;
            }
            let max_coh = chain_idx
                .iter()
                .map(|&c| {
                    let (a, b) = if idx < c { (idx, c) } else { (c, idx) };
                    edge_psi(a, b)
                })
                .max()
                .unwrap_or(0);
            let ep = ix.session_epoch.get(si).copied().unwrap_or(0);
            let ep_bonus = if !used_ep.contains(&ep) {
                (Q16 >> 2) as i64
            } else {
                0
            };
            let sc = (phi[idx] as i64)
                .saturating_add(max_coh)
                .saturating_add(ep_bonus);
            if best_ext.is_none_or(|(_, bs)| sc > bs) {
                best_ext = Some((idx, sc));
            }
        }
        let Some((idx, _)) = best_ext else {
            break;
        };
        let si = pool[idx];
        chain_idx.push(idx);
        chain_sessions.push(si);
        used_ep.insert(ix.session_epoch.get(si).copied().unwrap_or(0));
    }

    for &si in candidate_order {
        if !chain_sessions.contains(&si) {
            chain_sessions.push(si);
        }
    }

    Some(MetroChainResult {
        sessions: chain_sessions,
        bottleneck_q16: best_b,
    })
}
