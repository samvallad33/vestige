use super::*;

/// Epistemic Deficit Gate: returns `(deficit_fired, can_override_slot0)`.
pub(in crate::retrieval) fn evaluate_epistemic_deficit_gate(
    inp: &GhostCurrentInput<'_>,
    spec: &QueryAt1Spec,
    t_own_q16: &[u64],
) -> (bool, bool) {
    let Some(&h0) = inp.final_turn_indices.first() else {
        return (false, false);
    };
    let head0_cov =
        (inp.t_exact_mask.get(h0).copied().unwrap_or(0) & inp.q_group_mask).count_ones() as usize;
    let head0_full = inp.q_group_cnt > 0 && head0_cov >= inp.q_group_cnt;
    let head0_sup = turn_is_superseded(inp.ix, h0);
    let head0_meta_echo =
        crate::retrieval::seating::habitus_energy_q16::is_discourse_closure_or_meta_echo(
            inp.ix,
            h0,
            &inp.q.text,
        );
    let head0_only_excl = !inp.plan.excluded_ids.is_empty()
        && inp.ix.turns[h0]
            .content
            .iter()
            .any(|id| inp.plan.excluded_ids.contains(id))
        && head0_cov <= 1;
    let head0_q_or_bc = inp.ix.turns[h0].is_pure_info_question
        || inp.ix.turns[h0].is_backchannel
        || head0_meta_echo
        || head0_only_excl;
    let (lr_h0, dur_h0) = eval_li_roth_turn(inp.ix, spec, h0);
    let head0_type_miss = spec.has_wh_answer_class() && (lr_h0 < 0 || dur_h0 < 0);
    let head0_margin_strong = inp.final_turn_indices.get(1).is_none_or(|&h1| {
        t_own_q16.get(h0).copied().unwrap_or(0).saturating_mul(20)
            >= t_own_q16.get(h1).copied().unwrap_or(0).saturating_mul(23)
    });

    let is_contradiction_q = is_contradiction_or_audit_query(&inp.q.text);
    let sealed = head0_full
        && !head0_sup
        && !head0_q_or_bc
        && !head0_type_miss
        && !inp.eff_it.multi_hop
        && !inp.eff_it.temporal
        && !inp.eff_it.current_state
        && !is_contradiction_q
        && head0_margin_strong;

    if sealed {
        return (false, false);
    }

    let deficit_fired = inp.deficit_a
        || inp.deficit_b
        || head0_sup
        || head0_q_or_bc
        || head0_type_miss
        || inp.eff_it.multi_hop
        || inp.eff_it.current_state
        || is_contradiction_q
        || (inp.q_group_cnt >= 2 && head0_cov < inp.q_group_cnt);

    let can_override_slot0 = deficit_fired
        && (head0_sup
            || head0_q_or_bc
            || head0_type_miss
            || head0_cov == 0
            || inp.deficit_a
            || is_contradiction_q
            || (inp.q_group_cnt >= 2 && head0_cov < inp.q_group_cnt));

    (deficit_fired, can_override_slot0)
}

pub(super) fn reconstruct_path(paths: &[PathNode], idx: usize) -> Vec<usize> {
    let mut rev = Vec::new();
    let mut cur = Some(idx);
    while let Some(i) = cur {
        rev.push(paths[i].turn);
        cur = paths[i].parent;
        if rev.len() > (MAX_HOPS as usize + MAX_SUP_HOPS as usize + 2) {
            break;
        }
    }
    rev.reverse();
    rev
}

pub(super) fn reconstruct_receipt_ids(paths: &[PathNode], idx: usize) -> Vec<String> {
    let mut chain: Vec<usize> = Vec::new();
    let mut cur = Some(idx);
    while let Some(i) = cur {
        chain.push(i);
        cur = paths[i].parent;
        if chain.len() > (MAX_HOPS as usize + MAX_SUP_HOPS as usize + 2) {
            break;
        }
    }
    chain.reverse();
    let mut receipts: Vec<String> = Vec::new();
    for i in chain {
        for r in &paths[i].receipt_ids {
            if !receipts.contains(r) {
                receipts.push(r.clone());
            }
        }
    }
    receipts
}

/// Self-Plasticizing Strata Conductance (`#854`): deterministic `Q16.16` outcome multiplier `M_outcome(u, v)` and exact proof receipt IDs for hop `(u, v)`.
pub(super) fn edge_outcome_plasticity_q16(ix: &Index, u: usize, v: usize) -> (u64, Vec<String>) {
    let edges = &ix.turns[u].outcome_edges;
    if edges.is_empty() {
        return (crate::composition::CONDUCTANCE_Q16_ONE, Vec::new());
    }
    let mut outcomes: Vec<&str> = Vec::new();
    let mut receipts: Vec<String> = Vec::new();
    for (target, otype, rcpt) in edges {
        if *target == v {
            outcomes.push(otype.as_str());
            if !rcpt.is_empty() && !receipts.contains(rcpt) {
                receipts.push(rcpt.clone());
            }
        }
    }
    if outcomes.is_empty() {
        return (crate::composition::CONDUCTANCE_Q16_ONE, Vec::new());
    }
    let mult_q16 = crate::composition::outcome_conductance_multiplier_q16(&outcomes);
    (mult_q16, receipts)
}

pub(super) fn path_contains(paths: &[PathNode], idx: usize, target: usize) -> bool {
    let mut cur = Some(idx);
    let mut guard = 0usize;
    while let Some(i) = cur {
        if paths[i].turn == target {
            return true;
        }
        cur = paths[i].parent;
        guard += 1;
        if guard > 32 {
            break;
        }
    }
    false
}

/// Build forward supersession adjacency `t_old -> Vec<t_new>` from `ix.turns[*].supersedes_turns`.
pub(super) fn build_forward_supersession(ix: &Index) -> BTreeMap<usize, Vec<usize>> {
    let mut fwd: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (new_ti, tr) in ix.turns.iter().enumerate() {
        for &old_ti in &tr.supersedes_turns {
            if old_ti < ix.turns.len() && old_ti != new_ti {
                fwd.entry(old_ti).or_default().push(new_ti);
            }
        }
    }
    fwd
}
