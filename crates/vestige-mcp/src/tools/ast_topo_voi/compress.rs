use super::*;

/// Executes 3-stage pre-serialization causal graph compression:
/// 1. Weight-guarded and relation-guarded Transitive Reduction,
/// 2. Steiner backbone pruning preserving distinct-terminal paths,
/// 3. Degree-2 chain folding (`@from<@to|rel|hops|pct`).
pub fn compress_causal_topology(
    edges: &[WeightedCausalEdge],
    terminals: &[u64],
) -> CompressedTopology {
    // Stage 1: Relation-guarded & weight-guarded Transitive Reduction (ascending weight).
    let mut ordered: Vec<(usize, &WeightedCausalEdge)> = edges.iter().enumerate().collect();
    ordered.sort_by_key(|a| a.1.weight_q16);

    let mut drop_flags = vec![false; edges.len()];
    for (orig_idx, edge) in ordered {
        if has_strong_alternative_path(
            edges,
            &drop_flags,
            orig_idx,
            edge.from,
            edge.to,
            edge.weight_q16,
            &edge.relation,
        ) && let Some(flag) = drop_flags.get_mut(orig_idx)
        {
            *flag = true;
        }
    }

    let mut folded: Vec<FoldedEdge> = edges
        .iter()
        .enumerate()
        .filter(|(i, _)| !drop_flags.get(*i).copied().unwrap_or(false))
        .map(|(_, e)| FoldedEdge {
            wire: format_folded_wire(e.from, e.to, &e.relation, 1, e.weight_q16),
            from: e.from,
            to: e.to,
            relation: e.relation.clone(),
            hops: 1,
            min_weight_q16: e.weight_q16,
        })
        .collect();

    // Stage 2: Steiner backbone pruning preserving distinct-terminal reachability
    // before folding newly linearized interior chains.
    let term_set: BTreeSet<u64> = terminals.iter().copied().collect();
    if term_set.len() >= 2 {
        let mut fwd_reach: HashMap<u64, (u64, bool)> = HashMap::new();
        let mut q_fwd: VecDeque<(u64, u64)> = VecDeque::new();
        for &t in &term_set {
            fwd_reach.insert(t, (t, false));
            q_fwd.push_back((t, t));
        }
        while let Some((u, origin)) = q_fwd.pop_front() {
            if u != origin && term_set.contains(&u) {
                continue;
            }
            for e in &folded {
                if e.from != u {
                    continue;
                }
                let changed = match fwd_reach.get_mut(&e.to) {
                    None => {
                        fwd_reach.insert(e.to, (origin, false));
                        true
                    }
                    Some(entry) if !entry.1 && entry.0 != origin => {
                        entry.1 = true;
                        true
                    }
                    _ => false,
                };
                if changed {
                    q_fwd.push_back((e.to, origin));
                }
            }
        }

        let mut rev_reach: HashMap<u64, (u64, bool)> = HashMap::new();
        let mut q_rev: VecDeque<(u64, u64)> = VecDeque::new();
        for &t in &term_set {
            rev_reach.insert(t, (t, false));
            q_rev.push_back((t, t));
        }
        while let Some((v, dest)) = q_rev.pop_front() {
            if v != dest && term_set.contains(&v) {
                continue;
            }
            for e in &folded {
                if e.to != v {
                    continue;
                }
                let changed = match rev_reach.get_mut(&e.from) {
                    None => {
                        rev_reach.insert(e.from, (dest, false));
                        true
                    }
                    Some(entry) if !entry.1 && entry.0 != dest => {
                        entry.1 = true;
                        true
                    }
                    _ => false,
                };
                if changed {
                    q_rev.push_back((e.from, dest));
                }
            }
        }

        folded.retain(|e| {
            let Some(&(src_t, src_multi)) = fwd_reach.get(&e.from) else {
                return false;
            };
            let Some(&(dst_t, dst_multi)) = rev_reach.get(&e.to) else {
                return false;
            };
            if !src_multi && term_set.contains(&e.to) && src_t == e.to {
                return false;
            }
            src_multi || dst_multi || src_t != dst_t
        });
    }

    // Stage 3: Degree-2 chain folding over non-terminal linear interior nodes.
    loop {
        let mut nodes = BTreeSet::new();
        for e in &folded {
            nodes.insert(e.from);
            nodes.insert(e.to);
        }
        let mut merged_any = false;
        for mid in nodes {
            if term_set.contains(&mid) {
                continue;
            }
            let incoming: Vec<usize> = folded
                .iter()
                .enumerate()
                .filter(|(_, e)| e.to == mid)
                .map(|(i, _)| i)
                .collect();
            let outgoing: Vec<usize> = folded
                .iter()
                .enumerate()
                .filter(|(_, e)| e.from == mid)
                .map(|(i, _)| i)
                .collect();
            if incoming.len() == 1 && outgoing.len() == 1 {
                let in_idx = incoming.first().copied().unwrap_or(usize::MAX);
                let out_idx = outgoing.first().copied().unwrap_or(usize::MAX);
                if in_idx != out_idx
                    && let (Some(e_in), Some(e_out)) = (folded.get(in_idx), folded.get(out_idx))
                    && e_in.relation == e_out.relation
                    && e_in.from != e_out.to
                {
                    let new_hops = e_in.hops.saturating_add(e_out.hops);
                    let new_w = e_in.min_weight_q16.min(e_out.min_weight_q16);
                    let merged = FoldedEdge {
                        wire: format_folded_wire(
                            e_in.from,
                            e_out.to,
                            &e_in.relation,
                            new_hops,
                            new_w,
                        ),
                        from: e_in.from,
                        to: e_out.to,
                        relation: e_in.relation.clone(),
                        hops: new_hops,
                        min_weight_q16: new_w,
                    };
                    let hi = in_idx.max(out_idx);
                    let lo = in_idx.min(out_idx);
                    folded.remove(hi);
                    folded.remove(lo);
                    folded.push(merged);
                    merged_any = true;
                    break;
                }
            }
        }
        if !merged_any {
            break;
        }
    }

    folded.sort_by(|a, b| {
        a.from
            .cmp(&b.from)
            .then_with(|| a.to.cmp(&b.to))
            .then_with(|| a.relation.cmp(&b.relation))
            .then_with(|| a.hops.cmp(&b.hops))
            .then_with(|| b.min_weight_q16.cmp(&a.min_weight_q16))
    });
    let mut kept = BTreeSet::new();
    for e in &folded {
        kept.insert(e.from);
        kept.insert(e.to);
    }
    for &t in terminals {
        kept.insert(t);
    }

    CompressedTopology {
        edges: folded,
        kept_nodes: kept.into_iter().collect(),
        original_edge_count: edges.len(),
    }
}

/// Closed-loop `Q16.16` velocity-form PID + AIMD token budget regulator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenBudgetController {
    /// Active token allowance.
    pub budget_tokens: u64,
    /// Minimum safe floor budget.
    pub min_budget: u64,
    /// Maximum ceiling budget.
    pub max_budget: u64,
    /// Desired utilization setpoint in `Q16.16` (`65_536` = 100%).
    pub target_util_q16: u64,
    /// Prior round tracking error (`target - observed`).
    pub prev_error_q16: i64,
    /// Two-rounds-ago tracking error for discrete velocity derivative.
    pub prev2_error_q16: i64,
}

impl TokenBudgetController {
    /// Initializes controller at `initial_budget` bounded within `[min_budget, max_budget]`.
    pub fn new(
        initial_budget: u64,
        min_budget: u64,
        max_budget: u64,
        target_util_q16: u64,
    ) -> Self {
        let clamped_max = max_budget.max(min_budget);
        Self {
            budget_tokens: initial_budget.clamp(min_budget, clamped_max),
            min_budget,
            max_budget: clamped_max,
            target_util_q16: target_util_q16.clamp(1, Q16_ONE),
            prev_error_q16: 0,
            prev2_error_q16: 0,
        }
    }

    /// Updates active token budget via integer velocity PID when uncongested or AIMD multiplicative backoff (`x 0.5`) on overflow.
    pub fn update_budget_q16(&mut self, observed_util_q16: u64, congestion_hit: bool) -> u64 {
        if congestion_hit {
            // AIMD multiplicative decrease by factor 1/2.
            self.budget_tokens = (self.budget_tokens / 2).clamp(self.min_budget, self.max_budget);
            self.prev2_error_q16 = self.prev_error_q16;
            self.prev_error_q16 = 0;
            return self.budget_tokens;
        }
        let target = i64::try_from(self.target_util_q16).unwrap_or(0);
        let obs = i64::try_from(observed_util_q16.min(Q16_ONE)).unwrap_or(0);
        let err = target.saturating_sub(obs);
        // Velocity-form discrete PID step scaled to budget tokens (Kp=1/2, Ki=1/4, Kd=1/8).
        let p_term = (err.saturating_sub(self.prev_error_q16)) / 2;
        let i_term = err / 4;
        let d_term = (err
            .saturating_sub(self.prev_error_q16.saturating_mul(2))
            .saturating_add(self.prev2_error_q16))
            / 8;
        let delta_q16 = p_term.saturating_add(i_term).saturating_add(d_term);

        let cur_i = i64::try_from(self.budget_tokens).unwrap_or(i64::MAX / 2);
        let scaled_step = (cur_i.saturating_mul(delta_q16)) >> 16;
        let next =
            u64::try_from(cur_i.saturating_add(scaled_step).max(1)).unwrap_or(self.min_budget);
        self.prev2_error_q16 = self.prev_error_q16;
        self.prev_error_q16 = err;
        self.budget_tokens = next.clamp(self.min_budget, self.max_budget);
        self.budget_tokens
    }
}

/// Identifies the stop-early knee index where marginal Value-of-Information drops below `min_gain_q16`.
pub fn detect_marginal_knee_q16(marginal_gains_q16: &[u64], min_gain_q16: u64) -> usize {
    marginal_gains_q16
        .iter()
        .position(|&g| g < min_gain_q16)
        .unwrap_or(marginal_gains_q16.len())
}

/// Candidate item packed under cached-prefix discounted Value-of-Information (`Q16.16`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VoiItem {
    /// Item identifier.
    pub id: u64,
    /// Marginal informational value in `Q16.16`.
    pub gain_q16: u64,
    /// Uncached raw token footprint.
    pub raw_tokens: u64,
    /// Cached prefix discount in `Q16.16` (`q * lambda`, where `65_536` = 100% free).
    pub cache_discount_q16: u64,
}

/// Packs highest VoI/effective-cost items within `budget_tokens`, applying exact `Q16.16`
/// cached-prefix cost discounting `raw_tokens * (1 - cache_discount)`.
pub fn pack_voi_knapsack_q16(items: &[VoiItem], budget_tokens: u64) -> Vec<u64> {
    let mut ranked: Vec<(u128, u64, u64, u64)> = items
        .iter()
        .filter(|item| item.gain_q16 > 0)
        .filter_map(|item| {
            let discount = item.cache_discount_q16.min(Q16_ONE);
            let factor = Q16_ONE.saturating_sub(discount);
            let scaled = u128::from(item.raw_tokens).saturating_mul(u128::from(factor));
            let eff_cost = u64::try_from(scaled >> 16).unwrap_or(u64::MAX);
            if eff_cost > budget_tokens {
                return None;
            }
            let density = if eff_cost == 0 {
                u128::MAX
            } else {
                (u128::from(item.gain_q16) << 16) / u128::from(eff_cost)
            };
            Some((density, eff_cost, item.id, item.gain_q16))
        })
        .collect();

    ranked.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.3.cmp(&a.3))
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });

    let mut chosen = Vec::new();
    let mut spent = 0_u64;
    let mut greedy_gain: u128 = 0;
    for &(_, eff_cost, id, gain) in &ranked {
        if spent.saturating_add(eff_cost) <= budget_tokens {
            spent = spent.saturating_add(eff_cost);
            greedy_gain = greedy_gain.saturating_add(u128::from(gain));
            chosen.push(id);
        }
    }

    // 0-1 knapsack 2-approximation guard: never lose to a single feasible high-gain item.
    let best_single = ranked
        .iter()
        .max_by(|a, b| a.3.cmp(&b.3).then_with(|| b.2.cmp(&a.2)));
    if let Some(&(_, _, best_id, best_gain)) = best_single
        && u128::from(best_gain) > greedy_gain
    {
        return vec![best_id];
    }
    chosen
}

/// Helper formatting fold handles using `Write` cleanly without intermediate `String` allocations.
pub fn format_slice_summary(sliced: &SlicedAstOutput) -> String {
    let mut buf = String::new();
    let _ = write!(
        buf,
        "{} ({}/{} lines)",
        sliced.hashline_handle, sliced.kept_lines, sliced.original_lines
    );
    buf
}
