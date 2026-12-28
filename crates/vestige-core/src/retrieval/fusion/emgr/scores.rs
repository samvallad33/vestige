use super::*;

// FIXED-POINT Q16.16 ARITHMETIC HELPERS

#[inline]
pub(super) fn mul_q16(a: i64, b: i64) -> i64 {
    let prod = (a as i128).saturating_mul(b as i128) >> 16;
    prod.clamp(i64::MIN as i128, i64::MAX as i128) as i64
}

#[inline]
pub(super) fn div_q16(num: i64, den: i64) -> i64 {
    if den <= 0 {
        return 0;
    }
    let scaled = (num as i128) << 16;
    (scaled / (den as i128)).clamp(i64::MIN as i128, i64::MAX as i128) as i64
}

#[inline]
pub(super) fn f32_to_q16(v: f32) -> i64 {
    if v <= 0.0 || !v.is_finite() {
        return 0;
    }
    ieee754_bits_to_q16(v.to_bits()).min(i64::MAX as u64) as i64
}

#[inline]
pub(super) fn ilog2_q16(x: u64) -> i64 {
    log2_u64_q16(x).min(i64::MAX as u64) as i64
}

/// Exact integer floor square root `floor(sqrt(x))` over `u128`.
#[inline]
pub(super) fn isqrt_u128(x: u128) -> u64 {
    if x == 0 {
        return 0;
    }
    let mut lo: u128 = 0;
    let mut hi: u128 = 1u128 << 64;
    while lo < hi {
        let mid = lo + ((hi - lo) >> 1) + 1;
        if mid.saturating_mul(mid) <= x {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo.min(u64::MAX as u128) as u64
}

/// Pure-integer fixed-point `exp(x)` in `Q16.16` for `x >= 0` (`e^x = 2^(x * log2(e))`).
#[inline]
pub(super) fn exp_q16(x_q16: i64) -> i64 {
    if x_q16 <= 0 {
        return ONE;
    }
    let y = mul_q16(x_q16.min(8 * ONE), LOG2_E_Q16);
    let int_part = ((y >> 16) as u32).min(10);
    let f = y & (ONE - 1);
    // 4th-order Taylor polynomial of 2^f = exp(f * ln(2)) on f in [0, 1): coefficients in Q16.16: ln(2)=45426, ln(2)^2/2=15743, ln(2)^3/6=3638, ln(2)^4/24=630.
    let poly = 630;
    let poly = 3_638 + mul_q16(f, poly);
    let poly = 15_743 + mul_q16(f, poly);
    let poly = 45_426 + mul_q16(f, poly);
    let pow2_frac = ONE + mul_q16(f, poly);
    pow2_frac.saturating_mul(1i64 << int_part)
}

/// FlowReader moderate-overlap bridge kernel: `p_uv = c_uv * sqrt(1 - c_uv^2)` in `Q16.16`.
#[inline]
pub(super) fn flowreader_bridge_kernel_q16(c_uv_q16: i64) -> i64 {
    let c = c_uv_q16.clamp(0, ONE);
    if c == 0 || c >= ONE {
        return 0;
    }
    let c_sq = mul_q16(c, c);
    let rem = (ONE - c_sq).max(0) as u64;
    let root = isqrt_q16(rem) as i64;
    mul_q16(c, root)
}

/// Closed-class counting / multi-session enumeration detector.
pub(super) fn is_counting_query(query: &str, eff_it: &QueryIntent) -> bool {
    if eff_it.sniper_how_many {
        return true;
    }
    let ql = query.trim().to_ascii_lowercase();
    let padded = format!(" {ql} ");
    for &marker in COUNTING_MARKERS {
        match marker {
            "all" => {
                if padded.contains(" all ") && !padded.contains(" at all ") {
                    return true;
                }
            }
            "both" => {
                if padded.contains(" both ") {
                    return true;
                }
            }
            "list" => {
                if ql.starts_with("list ")
                    || padded.contains(" list all ")
                    || padded.contains(" list the ")
                    || padded.contains(" list my ")
                    || padded.contains(" list every ")
                {
                    return true;
                }
            }
            _ => {
                if ql.contains(marker) {
                    return true;
                }
            }
        }
    }
    false
}

/// Collect vocab IDs (plain token and `\u{1}ent:` form) for a speaker name string.
pub(super) fn speaker_vocab_ids(ix: &Index, speaker: &str) -> Vec<u32> {
    let mut ids = Vec::new();
    for tok in raw_tokens(&speaker.to_ascii_lowercase()) {
        if let Some(id) = ix.vocab.get(&tok)
            && !ids.contains(&id)
        {
            ids.push(id);
        }
        let ent_key = format!("\u{1}ent:{tok}");
        if let Some(eid) = ix.vocab.get(&ent_key)
            && !ids.contains(&eid)
        {
            ids.push(eid);
        }
    }
    ids
}

#[inline]
pub(super) fn is_named_speaker(speaker: &str) -> bool {
    !speaker.is_empty()
        && !speaker.eq_ignore_ascii_case("user")
        && !speaker.eq_ignore_ascii_case("assistant")
}

// 1. EMGR SPEAKER-GATED ATTRIBUTION & 1-HOP CHRONOLOGICAL COUPLING

/// Compute EMGR speaker-gated attribution, adjacency-pair transfer, 1-hop chronological coupling, and `0.30 / 0.70` BM25 blend over all turns in `cand_sessions`.
pub(in crate::retrieval) fn compute_emgr_turn_scores(
    ix: &Index,
    query: &str,
    plan: &QueryPlan,
    t_scene: &[f32],
    cand_sessions: &[usize],
) -> Vec<(usize, i64)> {
    if cand_sessions.is_empty() || ix.turns.is_empty() {
        return Vec::new();
    }

    // Deduplicate candidate sessions deterministically while preserving input order.
    let mut seen_sessions: DetHashSet<usize> = DetHashSet::default();
    let mut ordered_sessions: Vec<usize> = Vec::new();
    for &si in cand_sessions {
        if si < ix.session_turns.len() && seen_sessions.insert(si) {
            ordered_sessions.push(si);
        }
    }

    let mut cand_turns: Vec<usize> = Vec::new();
    let mut turn_to_local: DetHashMap<usize, usize> = DetHashMap::default();
    for &si in &ordered_sessions {
        for &ti in &ix.session_turns[si] {
            if ti < ix.turns.len() && !turn_to_local.contains_key(&ti) {
                let local = cand_turns.len();
                turn_to_local.insert(ti, local);
                cand_turns.push(ti);
            }
        }
    }
    if cand_turns.is_empty() {
        return Vec::new();
    }

    // Discover named speakers present in candidate sessions and identify queried speakers.
    let mut all_named_speakers: DetHashSet<String> = DetHashSet::default();
    let mut speaker_turn_counts: DetHashMap<String, u64> = DetHashMap::default();
    for &ti in &cand_turns {
        let sp = ix.turns[ti].speaker.trim();
        if is_named_speaker(sp) {
            let low = sp.to_ascii_lowercase();
            all_named_speakers.insert(low.clone());
            *speaker_turn_counts.entry(low).or_insert(0) += 1;
        }
    }

    let mut queried_speakers: DetHashSet<String> = DetHashSet::default();
    let mut conjoined_speaker = false;
    for sp in &all_named_speakers {
        if c2_query_mentions_speaker(query, sp) {
            queried_speakers.insert(sp.clone());
            if c2_speaker_conjoined(query, sp) {
                conjoined_speaker = true;
            }
        }
    }
    let single_queried_speaker: Option<String> =
        if queried_speakers.len() == 1 && !conjoined_speaker {
            queried_speakers.iter().next().cloned()
        } else {
            None
        };

    // Collect vocab IDs for all named speakers so vocative address does not spoof content.
    let mut all_speaker_term_ids: DetHashSet<u32> = DetHashSet::default();
    let mut speaker_id_map: DetHashMap<String, Vec<u32>> = DetHashMap::default();
    for sp in &all_named_speakers {
        let ids = speaker_vocab_ids(ix, sp);
        for &id in &ids {
            all_speaker_term_ids.insert(id);
        }
        speaker_id_map.insert(sp.clone(), ids);
    }

    // Build matched query entity set Q_E+ with normalized match rho(e, u) in [TAU, ONE].
    let max_qt_w = plan
        .terms
        .iter()
        .filter(|qt| !plan.excluded_ids.contains(&qt.id))
        .map(|qt| f32_to_q16(qt.weight))
        .max()
        .unwrap_or(ONE)
        .max(1);

    let mut q_entity_rho: BTreeMap<u32, i64> = BTreeMap::new();
    for qt in &plan.terms {
        if plan.excluded_ids.contains(&qt.id) {
            continue;
        }
        let raw_w = f32_to_q16(qt.weight);
        let norm_w = div_q16(raw_w, max_qt_w).clamp(0, ONE);
        let rho = if qt.exact_hit {
            norm_w.max(TAU_ENTITY_Q16)
        } else if norm_w >= TAU_ENTITY_Q16 {
            norm_w
        } else {
            continue;
        };
        let entry = q_entity_rho.entry(qt.id).or_insert(0);
        if rho > *entry {
            *entry = rho;
        }
    }
    for &reid in &plan.rare_entity_ids {
        if !plan.excluded_ids.contains(&reid) {
            q_entity_rho.insert(reid, ONE);
        }
    }
    for sp in &queried_speakers {
        if let Some(ids) = speaker_id_map.get(sp) {
            for &sid in ids {
                q_entity_rho.insert(sid, ONE);
            }
        }
    }

    // Eq. 2: Degree-discounted entity score h(e, q) = (sum rho(e, u)) / (|Q_E+| * log2(1 + deg(e))).
    let q_e_plus_len = (q_entity_rho.len().max(1) as i64) * ONE;
    let mut h_entity_q16: BTreeMap<u32, i64> = BTreeMap::new();
    for (&eid, &rho) in &q_entity_rho {
        let deg = ix.t_own_stats.df.get(&eid).copied().unwrap_or(1).max(1) as u64;
        let log_deg = ilog2_q16(1 + deg).max(ONE);
        let denom = mul_q16(q_e_plus_len, log_deg).max(1);
        let h_val = div_q16(rho, denom);
        h_entity_q16.insert(eid, h_val);
    }

    // Fallback speaker score for queried speakers whose label is absent from ix.vocab.
    let mut h_speaker_fallback: BTreeMap<String, i64> = BTreeMap::new();
    for sp in &queried_speakers {
        let sp_deg = speaker_turn_counts.get(sp).copied().unwrap_or(1).max(1);
        let log_deg = ilog2_q16(1 + sp_deg).max(ONE);
        let denom = mul_q16(q_e_plus_len, log_deg).max(1);
        h_speaker_fallback.insert(sp.clone(), div_q16(ONE, denom));
    }

    // Eq. 3: Speaker-only reaction dampening: s_e0(m) = if c_m > 0 { max(c_m, w_m) } else { w_m >> 2 }
    let n_cand = cand_turns.len();
    let mut s_e0: Vec<i64> = vec![0; n_cand];
    let mut c_score: Vec<i64> = vec![0; n_cand];
    let mut is_reactive_turn: Vec<bool> = vec![false; n_cand];

    for (local, &ti) in cand_turns.iter().enumerate() {
        let tr = &ix.turns[ti];
        let sp_low = tr.speaker.trim().to_ascii_lowercase();
        let reactive = tr.is_question || tr.is_backchannel || tr.content.len() <= 3;
        is_reactive_turn[local] = reactive;

        // Speaker attribution score w_m.
        let mut w_m: i64 = 0;
        if let Some(ids) = speaker_id_map.get(&sp_low) {
            for &sid in ids {
                if let Some(&hv) = h_entity_q16.get(&sid) {
                    w_m = w_m.max(hv);
                }
            }
        }
        if w_m == 0
            && let Some(&fb) = h_speaker_fallback.get(&sp_low)
        {
            w_m = fb;
        }

        // Content entity score c_m (excluding speaker-name tokens and excluded query terms).
        let mut c_m: i64 = 0;
        for &eid in tr
            .entities
            .iter()
            .chain(tr.content.iter())
            .chain(tr.coref_entities.iter())
        {
            if all_speaker_term_ids.contains(&eid) || plan.excluded_ids.contains(&eid) {
                continue;
            }
            if let Some(&hv) = h_entity_q16.get(&eid) {
                c_m = c_m.max(hv);
            }
        }
        c_score[local] = c_m;

        // Zero-content turns take an immediate 4x dampening (`w_m >> 2`).
        s_e0[local] = if c_m > 0 { c_m.max(w_m) } else { w_m >> 2 };
    }

    // Adjacency-Pair Transfer: When m is a reactive turn by Speaker(m) != QueriedSpeaker(q), transfer its attribution mass to adjacent t +/- 1 owned by QueriedSpeaker(q) within the same session.
    let mut s_e0_adj = s_e0.clone();
    let mut transferred_from = vec![false; n_cand];
    if let Some(ref q_sp) = single_queried_speaker {
        for &si in &ordered_sessions {
            let sess_members = &ix.session_turns[si];
            for (pos, &ti) in sess_members.iter().enumerate() {
                let Some(&local) = turn_to_local.get(&ti) else {
                    continue;
                };
                if !is_reactive_turn[local] {
                    continue;
                }
                let tr = &ix.turns[ti];
                let sp_low = tr.speaker.trim().to_ascii_lowercase();
                if !is_named_speaker(&sp_low) || sp_low == *q_sp {
                    continue;
                }
                let mass = s_e0[local].max(c_score[local]);
                if mass <= 0 {
                    continue;
                }
                // Prefer t + 1 (direct reply to a question) over t - 1 (preceding statement).
                let mut target_local: Option<usize> = None;
                for &nbr_pos in &[pos.checked_add(1), pos.checked_sub(1)] {
                    let Some(np) = nbr_pos else {
                        continue;
                    };
                    let Some(&nbr_ti) = sess_members.get(np) else {
                        continue;
                    };
                    let nbr_tr = &ix.turns[nbr_ti];
                    if nbr_tr.speaker.trim().eq_ignore_ascii_case(q_sp)
                        && !nbr_tr.is_backchannel
                        && !nbr_tr.is_question
                        && let Some(&nl) = turn_to_local.get(&nbr_ti)
                    {
                        target_local = Some(nl);
                        break;
                    }
                }
                if let Some(tl) = target_local {
                    if mass > s_e0_adj[tl] {
                        s_e0_adj[tl] = mass;
                    }
                    // Dampen the partner reaction/prompt turn after transferring its mass.
                    s_e0_adj[local] >>= 2;
                    transferred_from[local] = true;
                }
            }
        }
    }

    // Eq. 4: 1-Hop Chronological Coupling within the same session: s_e(m) = max(s_e0(m), max_{m' in {t-1, t+1}} (s_e0(m') >> 1)) Pure backchannel turns, transferred partner prompts, and zero-content partner reactions do not receive 1-hop lift from an adjacent hit.
    let mut s_e = s_e0_adj.clone();
    let mut zero_content_partner_reaction = vec![false; n_cand];
    for (local, &ti) in cand_turns.iter().enumerate() {
        let sp_low = ix.turns[ti].speaker.trim().to_ascii_lowercase();
        if c_score[local] == 0
            && is_reactive_turn[local]
            && single_queried_speaker
                .as_deref()
                .is_some_and(|q_sp| is_named_speaker(&sp_low) && sp_low != q_sp)
        {
            zero_content_partner_reaction[local] = true;
        }
    }
    for &si in &ordered_sessions {
        let sess_members = &ix.session_turns[si];
        for (pos, &ti) in sess_members.iter().enumerate() {
            let Some(&local) = turn_to_local.get(&ti) else {
                continue;
            };
            if ix.turns[ti].is_backchannel
                || transferred_from[local]
                || zero_content_partner_reaction[local]
            {
                continue;
            }
            let mut coupled = s_e0_adj[local];
            if pos > 0
                && let Some(&prev_local) = turn_to_local.get(&sess_members[pos - 1])
            {
                coupled = coupled.max(s_e0_adj[prev_local] >> 1);
            }
            if pos + 1 < sess_members.len()
                && let Some(&next_local) = turn_to_local.get(&sess_members[pos + 1])
            {
                coupled = coupled.max(s_e0_adj[next_local] >> 1);
            }
            s_e[local] = coupled;
        }
    }

    // Normalize both channels to [0, ONE] and apply Eq. 5 blend: score(m) = 0.30 * s_e_norm(m) + 0.70 * bm25_norm(m)
    let max_se = s_e.iter().copied().max().unwrap_or(0);
    let bm25_raw: Vec<i64> = cand_turns
        .iter()
        .map(|&ti| f32_to_q16(t_scene.get(ti).copied().unwrap_or(0.0)))
        .collect();
    let max_bm25 = bm25_raw.iter().copied().max().unwrap_or(0);

    let mut out: Vec<(usize, i64)> = Vec::with_capacity(n_cand);
    for (local, &ti) in cand_turns.iter().enumerate() {
        let se_norm = if max_se > 0 {
            div_q16(s_e[local], max_se).clamp(0, ONE)
        } else {
            0
        };
        let mut bm25_norm = if max_bm25 > 0 {
            div_q16(bm25_raw[local], max_bm25).clamp(0, ONE)
        } else {
            0
        };
        // Dampen BM25 echo on zero-content partner reaction turns and transferred prompts.
        if transferred_from[local]
            || zero_content_partner_reaction[local]
            || (ix.turns[ti].is_backchannel && c_score[local] == 0)
        {
            bm25_norm >>= 2;
        }
        let score = mul_q16(ALPHA_ENTITY_Q16, se_norm)
            .saturating_add(mul_q16(ONE_MINUS_ALPHA_Q16, bm25_norm));
        out.push((ti, score));
    }

    out.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    out
}
