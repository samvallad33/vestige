//! QPP-Calibrated HodgeRank-BTL with Exact Curl-Ratio Abstention (`Q16.16`).

use crate::retrieval::rank::hawkes::isqrt_u64;
const Q16: i64 = 65_536;
const Q16_U: u64 = 65_536;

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
                d.saturating_mul(d)
            })
            .fold(0u128, |a, x| a.saturating_add(x))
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

    let rho_sum: u128 = rho_w
        .iter()
        .fold(0u128, |acc, &x| acc.saturating_add(x as u128));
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

    // 3. Solve reduced (m-1) x (m-1) SPD Graph Laplacian (gauge-fixing s[0] = 0)
    // via exact deterministic Q32.32 fixed-point `i128` partial-pivoted Gaussian elimination.
    const Q32_SHIFT: u32 = 32;
    const Q16_TO_Q32_SHIFT: u32 = 16;
    const RIDGE_Q32: i128 = 4_295; // ~1e-6 * 2^32
    let dim = m - 1;
    let mut a = [[0i128; 8]; 8];
    let mut b = [0i128; 8];
    for r in 0..dim {
        let i = r + 1;
        let mut diag = RIDGE_Q32;
        let mut rhs = 0i128;
        for j in 0..m {
            if j == i {
                continue;
            }
            let w_q32 = (w_edge[i][j] as i128) << Q16_TO_Q32_SHIFT;
            let y_ji_q32 = (y_flow[j][i] as i128) << Q16_TO_Q32_SHIFT;
            diag += w_q32;
            rhs += (w_q32 * y_ji_q32) >> Q32_SHIFT;
            if j > 0 {
                a[r][j - 1] = -w_q32;
            }
        }
        a[r][r] = diag;
        b[r] = rhs;
    }

    let abstain = HodgeResult {
        winner_idx: 0,
        margin_q16: 0,
        curl_ratio_q16: Q16_U,
        promote: false,
    };
    let mut s_star = [0i64; 8];
    let mut sol_q32 = [0i128; 8];
    let mut overflow = false;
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
        if diag.abs() <= 256 {
            return abstain;
        }
        for r in (col + 1)..dim {
            let Some(num) = a[r][col].checked_shl(Q32_SHIFT) else {
                overflow = true;
                break;
            };
            let f_q32 = num / diag;
            for c2 in col..dim {
                let Some(prod) = f_q32.checked_mul(a[col][c2]) else {
                    overflow = true;
                    break;
                };
                let Some(next_a) = a[r][c2].checked_sub(prod >> Q32_SHIFT) else {
                    overflow = true;
                    break;
                };
                a[r][c2] = next_a;
            }
            if overflow {
                break;
            }
            let Some(b_prod) = f_q32.checked_mul(b[col]) else {
                overflow = true;
                break;
            };
            let Some(next_b) = b[r].checked_sub(b_prod >> Q32_SHIFT) else {
                overflow = true;
                break;
            };
            b[r] = next_b;
        }
        if overflow {
            return abstain;
        }
    }
    for r in (0..dim).rev() {
        let mut sum = b[r];
        for c2 in (r + 1)..dim {
            let Some(prod) = a[r][c2].checked_mul(sol_q32[c2]) else {
                return abstain;
            };
            let Some(next_sum) = sum.checked_sub(prod >> Q32_SHIFT) else {
                return abstain;
            };
            sum = next_sum;
        }
        sol_q32[r] = if a[r][r].abs() > 256 {
            match sum.checked_shl(Q32_SHIFT) {
                Some(num) => num / a[r][r],
                None => return abstain,
            }
        } else {
            return abstain;
        };
        let half = if sol_q32[r] >= 0 {
            1i128 << (Q16_TO_Q32_SHIFT - 1)
        } else {
            -(1i128 << (Q16_TO_Q32_SHIFT - 1))
        };
        let Some(rounded) = sol_q32[r].checked_add(half) else {
            return abstain;
        };
        let Ok(narrowed) = i64::try_from(rounded >> Q16_TO_Q32_SHIFT) else {
            return abstain;
        };
        s_star[r + 1] = narrowed;
    }

    // 4. Compute Exact Hodge Curl-Ratio gamma_curl = ||Y - delta s*||_W^2 / ||Y||_W^2.
    let mut resid_sq: u128 = 0;
    let mut total_sq: u128 = 0;
    for i in 0..m {
        for j in (i + 1)..m {
            let w = w_edge[i][j] as u128;
            if w == 0 {
                continue;
            }
            let y_ij = y_flow[i][j] as i128;
            let grad = i128::from(s_star[j]) - i128::from(s_star[i]);
            let err = (y_ij - grad).unsigned_abs();
            let mag = y_ij.unsigned_abs();
            resid_sq = resid_sq.saturating_add(w.saturating_mul(err.saturating_mul(err)));
            total_sq = total_sq.saturating_add(w.saturating_mul(mag.saturating_mul(mag)));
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
