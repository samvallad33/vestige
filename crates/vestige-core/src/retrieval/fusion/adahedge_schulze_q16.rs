//! Zero-hyperparameter online learning (`AdaHedge`) and clone-proof (`Schulze Beatpath`) ranking
//! in deterministic `Q16.16` integer fixed-point arithmetic.

/// Unit scalar in `Q16.16` fixed-point representation.
pub const Q16_ONE: i64 = 65_536;

/// Unsigned unit scalar in `Q16.16` fixed-point representation.
pub const Q16_ONE_U64: u64 = 65_536;

/// Number of ranking signals fused across experts (`salience`, `recency`, `causal`, `ic`, `tcm`, `act_r`).
pub const SIGNAL_COUNT: usize = 6;

/// High-precision `ln(2)` in `Q32.32` fixed point for integer range reduction.
const LN2_Q32: u128 = 2_977_044_472;

/// Maximum `Q16.16` slate size supported by pairwise Schulze widening.
const MAX_SLATE_CANDIDATES: usize = 64;

/// Maximum bounded learning rate in `Q16.16` (`16.0`) to keep fixed-point exponentials conditioned.
const MAX_ETA_Q16: u64 = 16 * Q16_ONE_U64;

/// Integer natural logarithm `ln(x)` for positive `Q16.16` inputs, returning `Q16.16` signed value.
pub fn ln_q16(x_q16: u64) -> i64 {
    if x_q16 == 0 {
        return i64::MIN / 4;
    }
    let msb = 63_i64 - i64::from(x_q16.leading_zeros());
    let exp_k = msb - 16;
    let m: u128 = if exp_k >= 0 {
        let shift = u32::try_from(exp_k).unwrap_or(0);
        u128::from(x_q16 >> shift)
    } else {
        let shift = u32::try_from(-exp_k).unwrap_or(0);
        u128::from(x_q16) << shift
    };
    let one = u128::from(Q16_ONE_U64);
    let num = m.saturating_sub(one);
    let den = m.saturating_add(one);
    let u = if den > 0 { (num << 16) / den } else { 0 };
    let u2 = (u * u) >> 16;
    let u3 = (u2 * u) >> 16;
    let u5 = (u3 * u2) >> 16;
    let u7 = (u5 * u2) >> 16;
    let ln_m = 2_u128.saturating_mul(u + (u3 / 3) + (u5 / 5) + (u7 / 7));

    let k_abs = u128::from(exp_k.unsigned_abs());
    let k_ln2_q16 = (k_abs * LN2_Q32) >> 16;
    let k_signed = i64::try_from(k_ln2_q16).unwrap_or(i64::MAX / 4);
    let base = if exp_k < 0 { -k_signed } else { k_signed };
    let frac = i64::try_from(ln_m).unwrap_or(0);
    base.saturating_add(frac)
}

/// Integer negative exponential `exp(-x)` for non-negative `Q16.16` input, returning `Q16.16` in `[0, Q16_ONE]`.
pub fn exp_neg_q16(x_q16: u64) -> u64 {
    if x_q16 == 0 {
        return Q16_ONE_U64;
    }
    if x_q16 >= 16 * Q16_ONE_U64 {
        return 0;
    }
    let x_q32 = u128::from(x_q16) << 16;
    let k_u128 = x_q32 / LN2_Q32;
    let r_q32 = x_q32.saturating_sub(k_u128.saturating_mul(LN2_Q32));

    let one_q32: u128 = 1_u128 << 32;
    let t1 = r_q32;
    let t2 = (t1 * t1) >> 32;
    let t3 = (t2 * t1) >> 32;
    let t4 = (t3 * t1) >> 32;
    let t5 = (t4 * t1) >> 32;
    let t6 = (t5 * t1) >> 32;

    let pos = one_q32 + (t2 / 2) + (t4 / 24) + (t6 / 720);
    let neg = t1 + (t3 / 6) + (t5 / 120);
    let e_neg_r_q32 = pos.saturating_sub(neg);
    let shift = u32::try_from(k_u128).unwrap_or(63).min(63);
    let out = (e_neg_r_q32 >> 16) >> shift;
    u64::try_from(out).unwrap_or(0).min(Q16_ONE_U64)
}

/// Normalize positive integer unscaled weights into `[u64; SIGNAL_COUNT]` summing to exact `Q16_ONE_U64`.
fn normalize_weights_q16(raw: &[u64; SIGNAL_COUNT]) -> [u64; SIGNAL_COUNT] {
    let mut total: u128 = 0;
    for &v in raw {
        total = total.saturating_add(u128::from(v.max(1)));
    }
    if total == 0 {
        return uniform_weights_q16();
    }
    let mut out = [0_u64; SIGNAL_COUNT];
    let mut rem_pairs = [(0_u128, 0_usize); SIGNAL_COUNT];
    let mut sum_assigned: u64 = 0;
    for idx in 0..SIGNAL_COUNT {
        let v = u128::from(raw.get(idx).copied().unwrap_or(1).max(1));
        let prod = v.saturating_mul(u128::from(Q16_ONE_U64));
        let q = u64::try_from(prod / total).unwrap_or(0);
        let r = prod % total;
        if let Some(slot) = out.get_mut(idx) {
            *slot = q;
        }
        if let Some(rp) = rem_pairs.get_mut(idx) {
            *rp = (r, idx);
        }
        sum_assigned = sum_assigned.saturating_add(q);
    }
    rem_pairs.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let leftover = usize::try_from(Q16_ONE_U64.saturating_sub(sum_assigned)).unwrap_or(0);
    for (_, idx) in rem_pairs.into_iter().take(leftover) {
        if let Some(slot) = out.get_mut(idx) {
            *slot = slot.saturating_add(1);
        }
    }
    out
}

/// Build uniform normalized initial weights summing strictly to `Q16_ONE_U64`.
fn uniform_weights_q16() -> [u64; SIGNAL_COUNT] {
    let ones = [1_u64; SIGNAL_COUNT];
    normalize_weights_q16(&ones)
}

/// Online `AdaHedge` state in deterministic `Q16.16` fixed-point arithmetic.
///
/// Derives learning rate `eta_t = ln(K) / Delta_{t-1}` solely from the observed mixability gap
/// without any hardcoded expert priors or step-size hyperparameters.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdaHedgeState {
    /// Cumulative signed `Q16.16` loss incurred by each of the 6 ranking signals.
    pub cum_loss_q16: [i64; SIGNAL_COUNT],
    /// Cumulative observed mixability gap `Delta_{t-1}` in `Q16.16`.
    pub mixability_gap_q16: i64,
    /// Number of feedback rounds observed.
    pub rounds: u64,
    /// Current simplex weight vector in `Q16.16` summing to exact `65_536`.
    pub weights_q16: [u64; SIGNAL_COUNT],
}

impl Default for AdaHedgeState {
    fn default() -> Self {
        Self::new()
    }
}

impl AdaHedgeState {
    /// Initializes `AdaHedge` with uniform zero-prior simplex weights.
    pub fn new() -> Self {
        Self {
            cum_loss_q16: [0; SIGNAL_COUNT],
            mixability_gap_q16: 0,
            rounds: 0,
            weights_q16: uniform_weights_q16(),
        }
    }

    /// Computes active `eta_t = ln(K) / Delta_{t-1}` purely from `SIGNAL_COUNT` and `mixability_gap_q16`.
    pub fn learning_rate_q16(&self) -> u64 {
        let ln_k = ln_q16(
            u64::try_from(SIGNAL_COUNT)
                .unwrap_or(1)
                .saturating_mul(Q16_ONE_U64),
        );
        let ln_k_u = u64::try_from(ln_k.max(Q16_ONE)).unwrap_or(Q16_ONE_U64);
        if self.mixability_gap_q16 <= 0 {
            return ln_k_u.clamp(1, MAX_ETA_Q16);
        }
        let gap_u = u128::from(u64::try_from(self.mixability_gap_q16).unwrap_or(1));
        let eta = (u128::from(ln_k_u) << 16) / gap_u;
        u64::try_from(eta)
            .unwrap_or(MAX_ETA_Q16)
            .clamp(1, MAX_ETA_Q16)
    }

    /// Processes a round's `Q16.16` expert loss vector, updates `Delta_t`, and returns the new simplex weights.
    pub fn observe_losses(&mut self, losses_q16: &[i64; SIGNAL_COUNT]) -> [u64; SIGNAL_COUNT] {
        let eta = self.learning_rate_q16();
        let min_loss = losses_q16.iter().copied().min().unwrap_or(0);

        let mut h_shifted_q32: u128 = 0;
        let mut mix_sum_q32: u128 = 0;
        for idx in 0..SIGNAL_COUNT {
            let l_i = losses_q16.get(idx).copied().unwrap_or(0);
            let shifted = u64::try_from(l_i.saturating_sub(min_loss)).unwrap_or(0);
            let w_i = self.weights_q16.get(idx).copied().unwrap_or(0);
            h_shifted_q32 = h_shifted_q32.saturating_add(u128::from(w_i) * u128::from(shifted));

            let scaled =
                u64::try_from((u128::from(eta) * u128::from(shifted)) >> 16).unwrap_or(u64::MAX);
            let exp_term = exp_neg_q16(scaled);
            mix_sum_q32 = mix_sum_q32.saturating_add(u128::from(w_i) * u128::from(exp_term));
        }

        let h_shifted_q16 = i64::try_from(h_shifted_q32 >> 16).unwrap_or(i64::MAX);
        let mix_sum_q16 = u64::try_from(mix_sum_q32 >> 16)
            .unwrap_or(1)
            .clamp(1, Q16_ONE_U64);
        let neg_ln_mix = -ln_q16(mix_sum_q16);
        let m_shifted_u128 =
            (u128::from(u64::try_from(neg_ln_mix.max(0)).unwrap_or(0)) << 16) / u128::from(eta);
        let m_shifted_q16 = i64::try_from(m_shifted_u128).unwrap_or(0);
        let delta_gap = h_shifted_q16.saturating_sub(m_shifted_q16).max(0);
        self.mixability_gap_q16 = self.mixability_gap_q16.saturating_add(delta_gap);

        for idx in 0..SIGNAL_COUNT {
            let l_i = losses_q16.get(idx).copied().unwrap_or(0);
            if let Some(cum) = self.cum_loss_q16.get_mut(idx) {
                *cum = cum.saturating_add(l_i);
            }
        }
        self.rounds = self.rounds.saturating_add(1);

        let eta_next = self.learning_rate_q16();
        let min_cum = self.cum_loss_q16.iter().copied().min().unwrap_or(0);
        let mut raw_weights = [1_u64; SIGNAL_COUNT];
        for idx in 0..SIGNAL_COUNT {
            let cum_i = self.cum_loss_q16.get(idx).copied().unwrap_or(0);
            let shifted = u64::try_from(cum_i.saturating_sub(min_cum)).unwrap_or(0);
            let arg = u64::try_from((u128::from(eta_next) * u128::from(shifted)) >> 16)
                .unwrap_or(u64::MAX);
            if let Some(slot) = raw_weights.get_mut(idx) {
                *slot = exp_neg_q16(arg).max(1);
            }
        }
        self.weights_q16 = normalize_weights_q16(&raw_weights);
        self.weights_q16
    }
}

/// Candidate item evaluated across the 6 `AdaHedge` signals prior to `Schulze Beatpath` ordering.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlateCandidate {
    /// Stable candidate identifier.
    pub id: u64,
    /// `Q16.16` scores along the 6 ranking signals.
    pub signals_q16: [i64; SIGNAL_COUNT],
}

/// Orders up to `64` candidates using the `O(m^3)` Schulze Beatpath widening solver
/// weighted by `voter_weights_q16`. Returns sorted candidate indices into `candidates`.
pub fn schulze_beatpath_rank_q16(
    candidates: &[SlateCandidate],
    voter_weights_q16: &[u64; SIGNAL_COUNT],
) -> Vec<usize> {
    let m = candidates.len().min(MAX_SLATE_CANDIDATES);
    if m == 0 {
        return Vec::new();
    }
    if m == 1 {
        return vec![0];
    }

    let mut defeats = vec![0_u64; m * m];
    for i in 0..m {
        let Some(ci) = candidates.get(i) else {
            continue;
        };
        for j in 0..m {
            if i == j {
                continue;
            }
            let Some(cj) = candidates.get(j) else {
                continue;
            };
            let mut weight_for_i = 0_u64;
            for s in 0..SIGNAL_COUNT {
                let si = ci.signals_q16.get(s).copied().unwrap_or(0);
                let sj = cj.signals_q16.get(s).copied().unwrap_or(0);
                if si > sj {
                    weight_for_i =
                        weight_for_i.saturating_add(voter_weights_q16.get(s).copied().unwrap_or(0));
                }
            }
            if let Some(cell) = defeats.get_mut(i * m + j) {
                *cell = weight_for_i;
            }
        }
    }

    let mut paths = vec![0_u64; m * m];
    for i in 0..m {
        for j in 0..m {
            if i == j {
                continue;
            }
            let dij = defeats.get(i * m + j).copied().unwrap_or(0);
            let dji = defeats.get(j * m + i).copied().unwrap_or(0);
            if dij > dji {
                if let Some(cell) = paths.get_mut(i * m + j) {
                    *cell = dij;
                }
            }
        }
    }

    for i in 0..m {
        for j in 0..m {
            if i == j {
                continue;
            }
            let p_ji = paths.get(j * m + i).copied().unwrap_or(0);
            if p_ji == 0 {
                continue;
            }
            for k in 0..m {
                if i == k || j == k {
                    continue;
                }
                let p_ik = paths.get(i * m + k).copied().unwrap_or(0);
                let via_i = p_ji.min(p_ik);
                let current = paths.get(j * m + k).copied().unwrap_or(0);
                if via_i > current {
                    if let Some(cell) = paths.get_mut(j * m + k) {
                        *cell = via_i;
                    }
                }
            }
        }
    }

    let mut scored: Vec<(usize, i128, usize)> = Vec::with_capacity(m);
    for a in 0..m {
        let mut wins = 0_usize;
        let mut net_margin: i128 = 0;
        for b in 0..m {
            if a == b {
                continue;
            }
            let p_ab = paths.get(a * m + b).copied().unwrap_or(0);
            let p_ba = paths.get(b * m + a).copied().unwrap_or(0);
            if p_ab > p_ba {
                wins += 1;
            }
            net_margin += i128::from(p_ab) - i128::from(p_ba);
        }
        scored.push((wins, net_margin, a));
    }

    scored.sort_by(|x, y| {
        y.0.cmp(&x.0)
            .then_with(|| y.1.cmp(&x.1))
            .then_with(|| x.2.cmp(&y.2))
    });
    scored.into_iter().map(|entry| entry.2).collect()
}

/// Computes clone-proof top-k slate ordering directly from live `AdaHedgeState` weights.
pub fn rank_slate_adahedge_schulze_q16(
    candidates: &[SlateCandidate],
    state: &AdaHedgeState,
) -> Vec<usize> {
    schulze_beatpath_rank_q16(candidates, &state.weights_q16)
}
