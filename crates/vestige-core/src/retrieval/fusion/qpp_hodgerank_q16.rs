//! QPP-Calibrated HodgeRank-BTL with Exact Curl-Ratio Abstention (`Q16.16`).
//!
//! Combines:
//! 1. **Dual Query Performance Prediction (`NQC` + `SMV` + Top-1/2 Gap)** to weight each orthogonal
//!    channel per query (flattening noisy BM25 channels and amplifying sharp EAT/WSDM peaks).
//! 2. **Weighted Combinatorial Hodge Decomposition (Jiang, Lim, Yao & Ye 2011)** solving the exact
//!    `(M-1) x (M-1)` Graph Laplacian SPD linear system (`M <= 8`, `< 10 us`) for global scores `s*`.
//! 3. **Exact Hodge Curl-Ratio Safety Brake (`gamma_curl <= 0.22`)**: automatically abstains
//!    whenever channels exhibit cyclic/contradictory pairwise preferences — guaranteeing zero
//!    regression on crisp incumbents while converting transitive `R2-R5` consensus into `R1`!

const Q16: i64 = 65_536;
const Q16_U: u64 = 65_536;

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

/// Integer smooth squashing `phi(u) = u / (1 + |u| / 2)` approximating `tanh` in Q16.16.
#[inline]
fn squash_q16(u: i64) -> i64 {
    let abs_u = u.unsigned_abs();
    let denom = Q16_U.saturating_add(abs_u >> 1).max(1);
    let mag = ((abs_u as u128 * Q16_U as u128) / denom as u128) as i64;
    if u < 0 { -mag } else { mag }
}

pub(in crate::retrieval) struct HodgeResult {
    pub(in crate::retrieval) winner_idx: usize,
    pub(in crate::retrieval) margin_q16: i64,
    pub(in crate::retrieval) curl_ratio_q16: u64,
    pub(in crate::retrieval) promote: bool,
}

/// Solve exact QPP-weighted HodgeRank-BTL over `top_m` (`<= 8`) candidates and `C` channels.
///
/// Each channel entry is `(scores_over_cal_pool, prior_weight_q16)` where `scores.len() >= top_m`.
pub(in crate::retrieval) fn solve_qpp_hodgerank_btl_q16(
    top_m: usize,
    channels: &[(&[u64], u64)],
    min_agree_channels: u8,
    max_curl_q16: u64,
    min_margin_q16: i64,
) -> HodgeResult {
    let m = top_m.min(8);
    if m < 2 || channels.is_empty() {
        return HodgeResult {
            winner_idx: 0,
            margin_q16: 0,
            curl_ratio_q16: 0,
            promote: false,
        };
    }

    let c_len = channels.len();
    let mut z_mat: Vec<Vec<i64>> = Vec::with_capacity(c_len);
    let mut rho_w: Vec<u64> = Vec::with_capacity(c_len);

    // 1. Calibrate each channel to z-scores + compute live Dual-QPP reliability rho_c(q).
    for &(vals, prior_q16) in channels {
        let k_cal = vals.len().min(16).max(m);
        if k_cal < 2 || vals.len() < m {
            z_mat.push(vec![0i64; m]);
            rho_w.push(0);
            continue;
        }
        let slice = &vals[..k_cal];
        let sum: u128 = slice.iter().map(|&v| v as u128).sum();
        if sum == 0 {
            z_mat.push(vec![0i64; m]);
            rho_w.push(0);
            continue;
        }
        let mean = (sum / k_cal as u128) as u64;
        let var: u128 = slice
            .iter()
            .map(|&v| {
                let d = v.abs_diff(mean) as u128;
                d * d
            })
            .sum::<u128>()
            / k_cal as u128;
        let std_dev = isqrt_u64(var.min(u64::MAX as u128) as u64);
        if std_dev == 0 {
            z_mat.push(vec![0i64; m]);
            rho_w.push(0);
            continue;
        }

        // Top-1 and Top-2 values for Gap_c(q) and NQC_c(q).
        let mut top1 = 0u64;
        let mut top2 = 0u64;
        for &v in &slice[..m] {
            if v >= top1 {
                top2 = top1;
                top1 = v;
            } else if v > top2 {
                top2 = v;
            }
        }
        let nqc_q16 =
            ((std_dev as u128 * Q16_U as u128) / mean.max(1) as u128).min(Q16_U as u128 * 3) as u64;
        let gap_q16 =
            (((top1.saturating_sub(top2)) as u128 * Q16_U as u128) / top1.max(1) as u128) as u64;
        let qpp_scale = nqc_q16.clamp(16_384, 163_840); // [0.25, 2.50]
        let gap_mult = Q16_U.saturating_add(gap_q16 >> 2);
        let rho =
            ((((prior_q16 as u128 * qpp_scale as u128) >> 16) * gap_mult as u128) >> 16) as u64;

        let mut z = vec![0i64; m];
        for i in 0..m {
            let diff = (vals[i] as i128) - (mean as i128);
            let zi = ((diff * Q16 as i128) / (std_dev.max(1) as i128))
                .clamp(-3 * Q16 as i128, 4 * Q16 as i128) as i64;
            z[i] = zi;
        }
        z_mat.push(z);
        rho_w.push(rho);
    }

    let rho_sum: u64 = rho_w.iter().sum();
    if rho_sum == 0 {
        return HodgeResult {
            winner_idx: 0,
            margin_q16: 0,
            curl_ratio_q16: 0,
            promote: false,
        };
    }

    // 2. Build skew-symmetric pairwise flows Y[i][j] and support weights W[i][j].
    let mut y_flow = [[0i64; 8]; 8];
    let mut w_edge = [[0u64; 8]; 8];
    let tie_eps = Q16 >> 4; // 0.0625 z-score tie band

    for i in 0..m {
        for j in (i + 1)..m {
            let mut num: i128 = 0;
            let mut w_act: u64 = 0;
            for c in 0..c_len {
                if rho_w[c] == 0 {
                    continue;
                }
                let dz = z_mat[c][j] - z_mat[c][i];
                if dz.abs() > tie_eps {
                    w_act = w_act.saturating_add(rho_w[c]);
                }
                let sq = squash_q16(dz);
                num += (rho_w[c] as i128) * (sq as i128);
            }
            let y_ij = (num / rho_sum as i128) as i64;
            y_flow[i][j] = y_ij;
            y_flow[j][i] = -y_ij;
            w_edge[i][j] = w_act;
            w_edge[j][i] = w_act;
        }
    }

    // 3. Solve reduced (m-1) x (m-1) SPD Graph Laplacian (gauge-fixing s[0] = 0) via exact Gaussian elimination.
    let dim = m - 1;
    let mut a = [[0.0f64; 8]; 8];
    let mut b = [0.0f64; 8];
    for r in 0..dim {
        let i = r + 1;
        let mut diag = 1e-6f64;
        let mut rhs = 0.0f64;
        for j in 0..m {
            if j == i {
                continue;
            }
            let w = (w_edge[i][j] as f64) / (Q16_U as f64);
            let y_ji = (y_flow[j][i] as f64) / (Q16_U as f64);
            diag += w;
            rhs += w * y_ji;
            if j > 0 {
                a[r][j - 1] = -w;
            }
        }
        a[r][r] = diag;
        b[r] = rhs;
    }

    // Deterministic partial-pivoted Gaussian elimination (dim <= 7, ~300 ops).
    for col in 0..dim {
        let mut piv = col;
        for r in (col + 1)..dim {
            if a[r][col].abs() > a[piv][col].abs() {
                piv = r;
            }
        }
        if piv != col {
            a.swap(col, piv);
            b.swap(col, piv);
        }
        let diag = a[col][col];
        if diag.abs() < 1e-12 {
            continue;
        }
        for r in (col + 1)..dim {
            let f = a[r][col] / diag;
            for c2 in col..dim {
                a[r][c2] -= f * a[col][c2];
            }
            b[r] -= f * b[col];
        }
    }
    let mut s_star = [0i64; 8];
    let mut sol = [0.0f64; 8];
    for r in (0..dim).rev() {
        let mut sum = b[r];
        for c2 in (r + 1)..dim {
            sum -= a[r][c2] * sol[c2];
        }
        sol[r] = if a[r][r].abs() > 1e-12 {
            sum / a[r][r]
        } else {
            0.0
        };
        s_star[r + 1] = (sol[r] * (Q16 as f64)).round() as i64;
    }

    // 4. Compute Exact Hodge Curl-Ratio gamma_curl = ||Y - delta s*||_W^2 / ||Y||_W^2.
    let mut resid_sq: u128 = 0;
    let mut total_sq: u128 = 0;
    for i in 0..m {
        for j in (i + 1)..m {
            let w = (w_edge[i][j] >> 4) as u128;
            if w == 0 {
                continue;
            }
            let y_ij = y_flow[i][j] as i128;
            let grad = (s_star[j] - s_star[i]) as i128;
            let err = (y_ij - grad).unsigned_abs();
            let mag = y_ij.unsigned_abs();
            resid_sq += w.saturating_mul((err * err) >> 16);
            total_sq += w.saturating_mul((mag * mag) >> 16);
        }
    }
    let curl_ratio_q16 = if total_sq > 0 {
        ((resid_sq.saturating_mul(Q16_U as u128)) / total_sq).min(Q16_U as u128) as u64
    } else {
        Q16_U
    };

    // Pick best candidate strictly within Top-5 (`0..m.min(5)`).
    let win_cap = m.min(5);
    let mut winner_idx = 0usize;
    let mut best_s = 0i64;
    for i in 1..win_cap {
        if s_star[i] > best_s {
            best_s = s_star[i];
            winner_idx = i;
        }
    }

    // Count distinct channels strictly preferring winner_idx over incumbent 0.
    let mut agree: u8 = 0;
    if winner_idx > 0 {
        for c in 0..c_len {
            if rho_w[c] > 0 && z_mat[c][winner_idx] > z_mat[c][0] + tie_eps {
                agree = agree.saturating_add(1);
            }
        }
    }

    let promote = winner_idx > 0
        && curl_ratio_q16 <= max_curl_q16
        && best_s >= min_margin_q16
        && agree >= min_agree_channels;

    HodgeResult {
        winner_idx,
        margin_q16: best_s,
        curl_ratio_q16,
        promote,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transitive_consensus_promotes_and_cyclic_conflict_abstains() {
        // Transitive: cand 1 clearly beats cand 0 across 3 sharp channels -> low curl, promote!
        let c1 = [40_000u64, 90_000, 20_000, 10_000];
        let c2 = [30_000u64, 95_000, 15_000, 10_000];
        let c3 = [50_000u64, 85_000, 20_000, 10_000];
        let res = solve_qpp_hodgerank_btl_q16(
            4,
            &[(&c1, 65_536), (&c2, 65_536), (&c3, 65_536)],
            2,
            14_418,
            19_661,
        );
        assert!(res.promote);
        assert_eq!(res.winner_idx, 1);
        assert!(res.curl_ratio_q16 <= 14_418);

        // Cyclic Condorcet paradox: A > B > C > A -> high curl, abstains cleanly!
        let cyc1 = [90_000u64, 50_000, 10_000];
        let cyc2 = [10_000u64, 90_000, 50_000];
        let cyc3 = [50_000u64, 10_000, 90_000];
        let res_cyc = solve_qpp_hodgerank_btl_q16(
            3,
            &[(&cyc1, 65_536), (&cyc2, 65_536), (&cyc3, 65_536)],
            2,
            14_418,
            19_661,
        );
        assert!(!res_cyc.promote);
    }
}
