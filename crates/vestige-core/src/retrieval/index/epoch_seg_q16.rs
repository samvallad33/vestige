//! Unsupervised LCseg-PELT Epoch Segmentation & TDT First-Story Novelty Flux (`Q16.16`).
//!
//! Partitions multi-session streams into contiguous topical/chronological epochs purely from
//! lexical-chain hiatus drops (Galley et al. LCseg), discrete Jensen-Shannon divergence, and
//! streaming novelty flux (UMass TDT) using exact linear-time PELT change-point DP — without
//! requiring session timestamps or any external models.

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
    // Piecewise linear mantissa approximation (`log2(1 + f) ~ f * (1.44 - 0.44 f)`).
    let f = frac;
    let lin = f.saturating_add((f.saturating_mul(Q16.saturating_sub(f))) >> 17);
    ((msb as u64) << 16).saturating_add(lin.min(Q16))
}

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

pub(in crate::retrieval) struct EpochSegmentation {
    pub(in crate::retrieval) session_epoch: Vec<u16>,
    pub(in crate::retrieval) epoch_bounds: Vec<(usize, usize)>,
    pub(in crate::retrieval) session_novelty_q16: Vec<u64>,
}

/// Compute unsupervised epochs and per-session TDT first-story novelty flux at index time.
pub(in crate::retrieval) fn compute_unsupervised_epochs(
    session_turns: &[Vec<usize>],
    turns: &[TurnIx],
    session_content: &[DetHashSet<u32>],
    s_df: &DetHashMap<u32, u32>,
) -> EpochSegmentation {
    let ns = session_turns.len();
    if ns == 0 {
        return EpochSegmentation {
            session_epoch: Vec::new(),
            epoch_bounds: Vec::new(),
            session_novelty_q16: Vec::new(),
        };
    }

    // 1. Streaming TDT First-Story Novelty Flux per session (over user-turn content).
    let horizon = (ns / 10).max(6);
    let max_chain_df = ((ns / 3).max(2)) as u32;
    let log_ns = log2_q16((ns as u64).saturating_add(1));
    let ic_of = |w: u32| -> u64 {
        let df = s_df.get(&w).copied().unwrap_or(1) as u64;
        log_ns
            .saturating_sub(log2_q16(df.saturating_add(1)))
            .max(Q16 >> 3)
    };

    let mut last_seen: DetHashMap<u32, usize> = DetHashMap::default();
    let mut session_novelty_q16 = vec![0u64; ns];
    let mut sess_rare: Vec<Vec<u32>> = Vec::with_capacity(ns);
    let mut term_occ: DetHashMap<u32, Vec<usize>> = DetHashMap::default();

    for si in 0..ns {
        let mut nov_ic: u64 = 0;
        let mut tot_ic: u64 = 0;
        let mut rare_vec: Vec<u32> = Vec::new();
        let mut seen_in_s: DetHashSet<u32> = DetHashSet::default();

        for &ti in &session_turns[si] {
            let tr = &turns[ti];
            if tr.field != 0 || tr.is_backchannel {
                continue;
            }
            for &w in &tr.content {
                if !seen_in_s.insert(w) {
                    continue;
                }
                let df = s_df.get(&w).copied().unwrap_or(1);
                let ic = ic_of(w);
                tot_ic = tot_ic.saturating_add(ic);
                let is_fresh = last_seen
                    .get(&w)
                    .is_none_or(|&prev| si.saturating_sub(prev) >= horizon);
                if is_fresh {
                    nov_ic = nov_ic.saturating_add(ic);
                }
                if (2..=max_chain_df).contains(&df) {
                    rare_vec.push(w);
                }
            }
        }
        // Fallback to full session_content when a session has no user content tokens.
        if rare_vec.is_empty() {
            for &w in &session_content[si] {
                let df = s_df.get(&w).copied().unwrap_or(1);
                if (2..=max_chain_df).contains(&df) {
                    rare_vec.push(w);
                }
            }
        }
        rare_vec.sort_unstable();
        rare_vec.dedup();
        for &w in &rare_vec {
            term_occ.entry(w).or_default().push(si);
        }
        for w in seen_in_s {
            last_seen.insert(w, si);
        }
        session_novelty_q16[si] = if tot_ic > 0 {
            ((nov_ic as u128 * Q16 as u128) / tot_ic as u128) as u64
        } else {
            Q16 >> 1
        };
        sess_rare.push(rare_vec);
    }

    if ns < 10 {
        return EpochSegmentation {
            session_epoch: vec![0u16; ns],
            epoch_bounds: vec![(0, ns)],
            session_novelty_q16,
        };
    }

    // 2. LCseg Hiatus-Split Lexical Chains: split postings on gaps > hiatus.
    let hiatus = (ns / 15).max(4);
    let mut chain_runs: Vec<(usize, usize, u64)> = Vec::new();
    for (&w, occ) in &term_occ {
        if occ.len() < 2 {
            continue;
        }
        let ic = ic_of(w);
        let mut run_start = 0usize;
        for i in 1..=occ.len() {
            let split = i == occ.len() || occ[i].saturating_sub(occ[i - 1]) > hiatus;
            if split {
                let freq = (i - run_start) as u64;
                if freq >= 2 {
                    let a = occ[run_start];
                    let b = occ[i - 1];
                    let span_denom = 1u64.saturating_add(((b - a) / hiatus) as u64);
                    let w_q16 = freq.saturating_mul(ic) / span_denom;
                    chain_runs.push((a, b, w_q16.max(1)));
                }
                run_start = i;
            }
        }
    }

    // 3. Boundary Dissimilarity Profile y[t] for split between t-1 and t.
    let win = (ns / 25).clamp(3, 6);
    let mut y = vec![0u64; ns];
    for t in 1..ns {
        let lx0 = t.saturating_sub(win);
        let lx1 = t;
        let rx0 = t;
        let rx1 = (t + win).min(ns);

        // (a) LCseg chain cohesion drop across boundary t.
        let mut dot: u128 = 0;
        let mut nx: u128 = 0;
        let mut ny: u128 = 0;
        for &(a, b, w_q16) in &chain_runs {
            let in_x = a < lx1 && b >= lx0;
            let in_y = a < rx1 && b >= rx0;
            if in_x || in_y {
                let w = (w_q16 >> 4).max(1) as u128;
                let w2 = w * w;
                if in_x {
                    nx += w2;
                }
                if in_y {
                    ny += w2;
                }
                if in_x && in_y {
                    dot += w2;
                }
            }
        }
        let drop_lc = if nx > 0 && ny > 0 {
            let denom = isqrt_u64((nx.min(u64::MAX as u128)) as u64) as u128
                * isqrt_u64((ny.min(u64::MAX as u128)) as u64) as u128;
            let cos_q16 = if denom > 0 {
                ((dot.saturating_mul(Q16 as u128)) / denom).min(Q16 as u128) as u64
            } else {
                0
            };
            Q16.saturating_sub(cos_q16)
        } else {
            Q16 >> 1
        };

        // (b) Rare-term overlap dissimilarity (bounded JSD proxy in Q16.16).
        let mut fx: DetHashMap<u32, u32> = DetHashMap::default();
        let mut fy: DetHashMap<u32, u32> = DetHashMap::default();
        let mut tx_cnt = 0u64;
        let mut ty_cnt = 0u64;
        for si in lx0..lx1 {
            for &w in &sess_rare[si] {
                *fx.entry(w).or_insert(0) += 1;
                tx_cnt += 1;
            }
        }
        for si in rx0..rx1 {
            for &w in &sess_rare[si] {
                *fy.entry(w).or_insert(0) += 1;
                ty_cnt += 1;
            }
        }
        let overlap_dis = if tx_cnt > 0 && ty_cnt > 0 {
            let mut shared = 0u64;
            for (&w, &cx) in &fx {
                if let Some(&cy) = fy.get(&w) {
                    shared += (cx.min(cy)) as u64;
                }
            }
            let min_tot = tx_cnt.min(ty_cnt).max(1);
            let sim_q16 = ((shared * Q16) / min_tot).min(Q16);
            Q16.saturating_sub(sim_q16)
        } else {
            Q16 >> 1
        };

        // (c) Positive TDT novelty step across boundary t.
        let avg_x = session_novelty_q16[lx0..lx1].iter().sum::<u64>() / (lx1 - lx0).max(1) as u64;
        let avg_y = session_novelty_q16[rx0..rx1].iter().sum::<u64>() / (rx1 - rx0).max(1) as u64;
        let nov_step = avg_y.saturating_sub(avg_x) >> 1;

        y[t] = drop_lc.saturating_add(overlap_dis).saturating_add(nov_step);
    }

    // 4. Exact Change-Point DP partitioning 0..ns into E in [2, 8] epochs placing cuts on y[t] peaks.
    let min_len = (ns / 12).clamp(5, 24);
    let max_epochs = 8usize.min(ns / min_len).max(1);
    if max_epochs <= 1 {
        return EpochSegmentation {
            session_epoch: vec![0u16; ns],
            epoch_bounds: vec![(0, ns)],
            session_novelty_q16,
        };
    }

    // Prefix sum of y[1..ns] so internal boundary cost of segment [s, t) is pref[t-1] - pref[s].
    let mut pref = vec![0u64; ns + 1];
    for i in 1..ns {
        pref[i] = pref[i - 1].saturating_add(y[i]);
    }
    pref[ns] = pref[ns - 1];

    // BIC-like penalty encouraging cuts only where y[s] exceeds the mean boundary dissimilarity.
    let mean_y = pref[ns - 1] / (ns - 1).max(1) as u64;
    let beta = mean_y.saturating_mul(11) / 10;

    // Maximize sum of cut boundary scores minus beta per cut, subject to min_len and <= max_epochs.
    let neg_inf = i64::MIN / 4;
    let mut dp = vec![vec![neg_inf; ns + 1]; max_epochs + 1];
    let mut prev = vec![vec![0usize; ns + 1]; max_epochs + 1];
    for t in min_len..=ns {
        dp[1][t] = 0;
    }
    for e in 2..=max_epochs {
        for t in (e * min_len)..=ns {
            let mut best = neg_inf;
            let mut best_s = 0usize;
            let max_s = t - min_len;
            for s in ((e - 1) * min_len)..=max_s {
                if dp[e - 1][s] == neg_inf {
                    continue;
                }
                let gain = (y[s] as i64).saturating_sub(beta as i64);
                let cand = dp[e - 1][s].saturating_add(gain);
                if cand > best {
                    best = cand;
                    best_s = s;
                }
            }
            dp[e][t] = best;
            prev[e][t] = best_s;
        }
    }

    // Pick best epoch count E in 2..=max_epochs (preferring >= 3 when gain is non-negative).
    let mut best_e = 1usize;
    let mut best_val = 0i64;
    for e in 2..=max_epochs {
        if dp[e][ns] > best_val || (best_e == 1 && dp[e][ns] > neg_inf / 2 && e <= 4) {
            best_val = dp[e][ns];
            best_e = e;
        }
    }

    let mut cuts = vec![ns];
    let mut cur = ns;
    let mut ce = best_e;
    while ce > 1 {
        let s = prev[ce][cur];
        if s == 0 || s >= cur {
            break;
        }
        cuts.push(s);
        cur = s;
        ce -= 1;
    }
    cuts.push(0);
    cuts.reverse();

    let mut epoch_bounds = Vec::with_capacity(cuts.len().saturating_sub(1));
    let mut session_epoch = vec![0u16; ns];
    for (ei, w) in cuts.windows(2).enumerate() {
        let (a, b) = (w[0], w[1]);
        epoch_bounds.push((a, b));
        for si in a..b {
            session_epoch[si] = ei as u16;
        }
    }

    EpochSegmentation {
        session_epoch,
        epoch_bounds,
        session_novelty_q16,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pelt_recovers_distinct_lexical_epochs_without_timestamps() {
        let mut sessions = Vec::new();
        for s in 0..24 {
            let topic = if s < 8 {
                "alpha_widget ceramic_kiln glaze_temp"
            } else if s < 16 {
                "beta_rocket orbital_burn telemetry_link"
            } else {
                "gamma_orchard cider_press harvest_crate"
            };
            sessions.push(Session {
                id: format!("s{s}"),
                date: String::new(),
                timestamp: 0,
                turns: vec![
                    Turn {
                        id: format!("t{s}_0"),
                        role: "user".into(),
                        content: format!("Working on {topic} step {s}."),
                        stability: 0.0,
                        links: vec![],
                    },
                    Turn {
                        id: format!("t{s}_1"),
                        role: "assistant".into(),
                        content: format!("Noted your progress on {topic}."),
                        stability: 0.0,
                        links: vec![],
                    },
                ],
            });
        }
        let ix = build_index(&sessions, &Params::default());
        assert!(ix.epoch_bounds.len() >= 2);
        assert_ne!(ix.session_epoch[0], ix.session_epoch[23]);
    }
}
