/// Priority vote weight for pre-cut BM25TP proximity evidence (`2.0`).
pub(super) const LIFT_W_PRIORITY_Q16: u64 = 131_072;

/// Vote weight for each graph/discourse module (`0.5`).
pub(super) const LIFT_W_MODULE_Q16: u64 = 32_768;

/// Shared budget as a fraction of `sight(top0)` (`0.30`).
pub(super) const LIFT_BUDGET_Q16: u64 = 19_661;

/// Combines module lift votes into one evidence-scaled `Q16.16` budget.
pub(in crate::retrieval) fn unified_evidence_lift_budget_q16(
    modules: &[(bool, &[u64])],
    s_exact_mask: &[u64],
    q_full_mask: u64,
    top0: usize,
    top0_sight_q16: u64,
    smax_q16: u64,
) -> Vec<u64> {
    const Q16_ONE: u64 = 65_536;
    let ns = s_exact_mask.len();
    let mut out = vec![0u64; ns];
    let top0_mask = s_exact_mask.get(top0).copied().unwrap_or(0) & q_full_mask;
    if ns == 0
        || q_full_mask == 0
        || top0_mask == q_full_mask
        || smax_q16 == 0
        || top0_sight_q16 == 0
    {
        return out;
    }
    let budget_q16 = top0_sight_q16.saturating_mul(LIFT_BUDGET_Q16) >> 16;
    for (si, slot) in out.iter_mut().enumerate() {
        let mask = s_exact_mask[si] & q_full_mask;
        if si == top0 || (mask & !top0_mask) == 0 {
            continue;
        }
        let mut evidence_q16 = 0u64;
        let mut priority_vote = false;
        let mut module_votes = 0u32;
        for &(is_priority, lifts) in modules {
            let raw = lifts.get(si).copied().unwrap_or(0);
            if raw == 0 {
                continue;
            }
            let weight_q16 = if is_priority {
                LIFT_W_PRIORITY_Q16
            } else {
                LIFT_W_MODULE_Q16
            };
            if is_priority {
                priority_vote = true;
            } else {
                module_votes += 1;
            }
            let strength_q16 = (raw.saturating_mul(Q16_ONE) / smax_q16).min(Q16_ONE);
            evidence_q16 =
                evidence_q16.saturating_add(weight_q16.saturating_mul(strength_q16) >> 16);
        }
        if priority_vote || module_votes >= 2 {
            *slot = budget_q16.saturating_mul(evidence_q16.min(Q16_ONE)) >> 16;
        }
    }
    out
}

/// Applies a `Q16.16` lift vector to `bridge_boost` while strictly enforcing the invariant Rule-8 crisp-peak ceiling (`s_score[si] + bridge_boost[si] <= 0.90 * sight(top0)`).
pub(super) fn apply_rule8_capped_q16_lifts(
    lifts_q16: &[u64],
    top0: usize,
    top0_ceiling_q16: u64,
    invariant_crisp_lock: bool,
    s_score: &[f32],
    bridge_boost: &mut [f32],
) {
    const Q16_SCALE_F32: f32 = 65_536.0;
    for (si, &raw_lift) in lifts_q16.iter().enumerate() {
        if si == top0 || raw_lift == 0 {
            continue;
        }
        let lift_q16 = if invariant_crisp_lock {
            let cur_q16 = crate::retrieval::fusion::kemeny_mrf::ieee754_bits_to_q16(
                (s_score[si] + bridge_boost[si]).to_bits(),
            );
            raw_lift.min(top0_ceiling_q16.saturating_sub(cur_q16))
        } else {
            raw_lift
        };
        if lift_q16 > 0 {
            bridge_boost[si] += (lift_q16 as f32) / Q16_SCALE_F32;
        }
    }
}
