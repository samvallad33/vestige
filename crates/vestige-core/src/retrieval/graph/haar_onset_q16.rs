//! Causal Multi-Resolution Haar Wavelet Innovation Energy + Donoho-Johnstone VisuShrink (`Q16.16`).
//!
//! Reference: Mallat (1989) A Theory for Multiresolution Signal Decomposition: The Wavelet Representation;
//! Donoho & Johnstone (1994) Ideal Spatial Adaptation by Wavelet Shrinkage.
//!
//! Computes causal asymmetric Haar detail `fwd_j[s] - bwd_j[s]` across dyadic window scales
//! `W_j in {1, 2, 4}` over chronological session query-match energy `x[0..ns]`, applies exact
//! integer MAD VisuShrink universal thresholding `lambda = sigma * isqrt(2 ln N)`, and
//! attenuates late recap plateaus via cumulative pre-history factor `Q / (Q + P[s]/x[s])`.
//!
//! Fires upstream in `stage04_floors_and_bridge.rs` on event-sequence / chronological-origin
//! queries before `stage05` submodular session selection.

use crate::retrieval::fusion::aspect_coverage_q16::Q16_ONE;

const DYADIC_SCALES: [usize; 3] = [1, 2, 4];

/// Integer square root (`floor(sqrt(n))`).
fn isqrt_u64(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let mut x = 1u64 << ((64 - n.leading_zeros() + 1) >> 1);
    loop {
        let y = (x + n / x) >> 1;
        if y >= x {
            return x;
        }
        x = y;
    }
}

/// Exact `Q16.16` approximation of `sqrt(2 * ln(n))` using integer log2 and `isqrt`.
/// `2 * ln(n) = 2 * ln(2) * log2(n) ~= 1.38629 * log2(n)`.
fn visushrink_factor_q16(n: usize) -> u64 {
    if n <= 2 {
        return Q16_ONE;
    }
    // 2 * ln(2) in Q16.16 = 90_852.
    let log2_n = (usize::BITS - 1 - n.leading_zeros()) as u64;
    let two_ln_n_q16 = log2_n.saturating_mul(90_852).max(Q16_ONE);
    // sqrt(two_ln_n_q16 * Q16_ONE) yields Q16.16 result.
    isqrt_u64(two_ln_n_q16.saturating_mul(Q16_ONE))
}

/// Computes causal multi-resolution Haar onset innovation energy (`Q16.16`) for a chronological
/// sequence of session query-match energies `x_q16[0..ns]`.
///
/// Returns a per-session multiplier in `[0.82 Q16, 1.28 Q16]` where true onset bursts receive
/// a positive lift and late recap plateaus (`P[s] >> x[s]`, `bwd >= fwd`) are softly attenuated.
pub(in crate::retrieval) fn compute_haar_onset_multipliers_q16(x_q16: &[u64]) -> Vec<u64> {
    let ns = x_q16.len();
    if ns < 4 {
        return vec![Q16_ONE; ns];
    }

    // Prefix sums for O(1) dyadic window averages and cumulative pre-history P[s].
    let mut pref = vec![0u64; ns + 1];
    for i in 0..ns {
        pref[i + 1] = pref[i].saturating_add(x_q16[i]);
    }
    if pref[ns] == 0 {
        return vec![Q16_ONE; ns];
    }

    let mut raw_innov = vec![0i64; ns];
    let mut abs_details: Vec<u64> = Vec::with_capacity(ns);

    for s in 0..ns {
        if x_q16[s] == 0 {
            continue;
        }
        let mut scale_sum: i64 = 0;
        for &w in &DYADIC_SCALES {
            let fwd_end = (s + w).min(ns);
            let fwd_len = (fwd_end - s).max(1) as u64;
            let fwd_avg = pref[fwd_end].saturating_sub(pref[s]) / fwd_len;

            let bwd_start = s.saturating_sub(w);
            let bwd_len = (s - bwd_start) as u64;
            let bwd_avg = if bwd_len == 0 {
                0
            } else {
                pref[s].saturating_sub(pref[bwd_start]) / bwd_len
            };

            let detail = (fwd_avg as i64) - (bwd_avg as i64);
            scale_sum = scale_sum.saturating_add(detail);
        }
        let avg_detail = scale_sum / (DYADIC_SCALES.len() as i64);
        raw_innov[s] = avg_detail;
        abs_details.push(avg_detail.unsigned_abs());
    }

    if abs_details.is_empty() {
        return vec![Q16_ONE; ns];
    }

    // Donoho-Johnstone MAD universal threshold: sigma_hat = median(|d|) / 0.6745 ~= 1.4826 * MAD.
    abs_details.sort_unstable();
    let mad = abs_details[abs_details.len() / 2];
    let sigma = ((mad as u128).saturating_mul(97_164) >> 16) as u64; // 1.4826 in Q16.16
    let lambda = ((sigma as u128).saturating_mul(visushrink_factor_q16(ns) as u128) >> 16) as u64;

    let mut max_shrunk = 0u64;
    let mut shrunk = vec![0u64; ns];
    for s in 0..ns {
        if raw_innov[s] > 0 && x_q16[s] > 0 {
            let pos = raw_innov[s] as u64;
            // Soft VisuShrink thresholding (keep floor of pos/3 when MAD is zero/sparse).
            let th = pos.saturating_sub(lambda >> 1);
            if th > 0 {
                // Cumulative pre-history attenuation: Q / (Q + P[s] / x[s]).
                let pre_ratio_q16 = ((pref[s] as u128).saturating_mul(Q16_ONE as u128)
                    / (x_q16[s].max(1) as u128)) as u64;
                let atten_q16 = ((Q16_ONE as u128).saturating_mul(Q16_ONE as u128)
                    / (Q16_ONE.saturating_add(pre_ratio_q16).max(1) as u128))
                    as u64;
                let val = ((th as u128).saturating_mul(atten_q16 as u128) >> 16) as u64;
                shrunk[s] = val;
                if val > max_shrunk {
                    max_shrunk = val;
                }
            }
        }
    }

    let mut mults = vec![Q16_ONE; ns];
    for s in 0..ns {
        if x_q16[s] == 0 {
            continue;
        }
        if max_shrunk > 0 && shrunk[s] > 0 {
            // Up to +24% onset boost for clean Haar innovation bursts.
            let boost = ((shrunk[s] as u128).saturating_mul(15_729) / (max_shrunk as u128)) as u64;
            mults[s] = Q16_ONE.saturating_add(boost);
        } else if raw_innov[s] < 0 && pref[s] > x_q16[s].saturating_mul(2) {
            // Late recap plateau with heavy prior history: gentle 0.90x attenuation.
            mults[s] = 58_982; // 0.90 in Q16.16
        }
    }
    mults
}

/// Upstream `stage04` hook for chronological event-sequence queries: applies Haar onset
/// multipliers directly to `s_score` before `stage05` submodular session selection.
pub(in crate::retrieval) fn apply_stage04_haar_onset_q16(s_score: &mut [f32]) {
    let ns = s_score.len();
    if ns < 4 {
        return;
    }
    let smax = s_score.iter().copied().fold(0.0f32, f32::max);
    if smax <= 1e-6 {
        return;
    }
    let scale = (Q16_ONE as f32) / smax;
    let x_q16: Vec<u64> = s_score
        .iter()
        .map(|&v| (v.max(0.0) * scale) as u64)
        .collect();
    let mults = compute_haar_onset_multipliers_q16(&x_q16);
    for (si, &m) in mults.iter().enumerate() {
        if m != Q16_ONE && s_score[si] > 0.0 {
            s_score[si] *= (m as f32) / (Q16_ONE as f32);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn haar_onset_lifts_true_origin_above_late_recap() {
        // Sessions 0..2 silent, Session 3 true onset (1.0), Sessions 4..7 continuing/recap (0.9..1.0).
        let x = vec![0, 0, 0, Q16_ONE, Q16_ONE, Q16_ONE, Q16_ONE, Q16_ONE];
        let mults = compute_haar_onset_multipliers_q16(&x);
        assert!(
            mults[3] > mults[7],
            "true onset session must get strictly higher Haar multiplier than late recap: {:?}",
            mults
        );
    }

    #[test]
    fn haar_onset_zero_safe_on_short_or_empty() {
        assert_eq!(compute_haar_onset_multipliers_q16(&[]), Vec::<u64>::new());
        assert_eq!(
            compute_haar_onset_multipliers_q16(&[Q16_ONE, Q16_ONE]),
            vec![Q16_ONE, Q16_ONE]
        );
    }
}
