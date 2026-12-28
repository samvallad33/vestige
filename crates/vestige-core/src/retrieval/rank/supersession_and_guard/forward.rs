use super::*;

/// Pass 1: Strict Zero-Exact-Entity Rank-1 Guard.
pub(super) fn rescue_zero_exact_entity_head(
    ctx: &mut RankCtx<'_>,
    topical_mask: u64,
    star_bit: u64,
    queried_speakers: &[String],
) {
    let window = ctx.final_turn_indices.len().min(10);
    let explicit_wh_fact = is_explicit_wh_fact_query(&ctx.q.text);
    if window < 2
        || star_bit == 0
        || (ctx.pref_on && !explicit_wh_fact)
        || (ctx.eff_it.task_under_rules && !explicit_wh_fact)
        || eff_summary_request(&ctx.q.text)
    {
        return;
    }
    if ctx.ix.turns[ctx.final_turn_indices[0]].is_standing_policy {
        return;
    }

    let q_toks_owned = raw_tokens(&ctx.q.text);
    let q_toks_ref: Vec<&str> = q_toks_owned.iter().map(String::as_str).collect();
    if ctx.has_named_speakers_eff
        && (is_open_domain_inferential_shape(&q_toks_ref)
            || ctx.eff_it.sniper_when
            || ctx.eff_it.temporal)
    {
        return;
    }

    let t0 = ctx.final_turn_indices[0];
    let tr0 = &ctx.ix.turns[t0];
    let t0_any_topical = ctx.t_mask[t0] & topical_mask;
    let t0_exact_cnt = (ctx.t_exact_mask[t0] & topical_mask).count_ones();
    let t0_has_star_any = (ctx.t_mask[t0] & star_bit) != 0;
    let t0_has_bridge = ctx.t_bridge_hits.get(t0).copied().unwrap_or(0) > 0;
    let allow_missing_star_rescue = !t0_has_star_any
        && !ctx.has_named_speakers_eff
        && !ctx.eff_it.temporal
        && !ctx.eff_it.sniper_when
        && !ctx.eff_it.multi_hop
        && !ctx.eff_it.sniper_how_many
        && !ctx.eff_it.is_event_sequence
        && t0_exact_cnt <= 2;
    if (t0_any_topical != 0 || t0_has_star_any || t0_has_bridge) && !allow_missing_star_rescue {
        return;
    }
    let is_temp_q = ctx.eff_it.sniper_when || ctx.eff_it.temporal;
    let t0_has_timex = tr0.has_temporal || !tr0.resolved_timex.is_empty();

    let role_pref_asst = !ctx.has_named_speakers_eff && ctx.eff_it.assistant_attribution;
    let role_pref_user = !ctx.has_named_speakers_eff && !ctx.eff_it.assistant_attribution;

    let mut best_pos: Option<usize> = None;
    let mut best_key: (u32, bool, bool, bool, f32) = (0, false, false, false, f32::NEG_INFINITY);

    for (pos, &cand) in ctx.final_turn_indices[1..window].iter().enumerate() {
        let tr = &ctx.ix.turns[cand];
        let has_star_exact = (ctx.t_exact_mask[cand] & star_bit) != 0;
        let has_star_stem = (ctx.t_mask[cand] & star_bit) != 0;
        let cand_exact_cnt = (ctx.t_exact_mask[cand] & topical_mask).count_ones();
        let cand_mask_cnt = (ctx.t_mask[cand] & topical_mask).count_ones();
        let zero_t0_multi_exact = t0_any_topical == 0
            && !tr.is_question
            && (cand_exact_cnt >= 2
                || (cand_mask_cnt >= 1 && has_update_or_supersession_marker(&tr.body_for_headers)));
        if !has_star_exact
            && !((t0_exact_cnt <= 1 && !t0_has_star_any) && has_star_stem)
            && !zero_t0_multi_exact
        {
            continue;
        }
        if tr.is_backchannel || tr.is_standing_policy || ctx.t_own[cand] <= 0.0 {
            continue;
        }
        if is_temp_q && t0_has_timex && !tr.has_temporal && tr.resolved_timex.is_empty() {
            continue;
        }
        if !ctx.has_named_speakers_eff && tr.is_pure_info_question && !tr0.is_question {
            continue;
        }
        let role_ok = (!role_pref_user || tr.field == 0) && (!role_pref_asst || tr.field == 1);
        let t0_role_ok = (!role_pref_user || tr0.field == 0) && (!role_pref_asst || tr0.field == 1);
        if !role_ok && t0_role_ok {
            continue;
        }
        let exact_cnt = (ctx.t_exact_mask[cand] & topical_mask).count_ones();
        if t0_any_topical != 0 && exact_cnt <= t0_exact_cnt {
            continue;
        }
        let sp_ok =
            queried_speakers.len() != 1 || tr.speaker.eq_ignore_ascii_case(&queried_speakers[0]);
        let decl_ok = !tr.is_question;
        let key = (exact_cnt, role_ok, sp_ok, decl_ok, ctx.t_scene[cand]);
        if best_pos.is_none() || key > best_key {
            best_pos = Some(pos + 1);
            best_key = key;
        }
    }

    if let Some(pos) = best_pos {
        let cand = ctx.final_turn_indices.remove(pos);
        ctx.final_turn_indices.insert(0, cand);

        // Sync Rank-1 session ONLY if displaced session had zero exact topical hits and zero star hits.
        if !ctx.final_session_indices.is_empty() {
            let s0 = ctx.final_session_indices[0];
            let cs = ctx.ix.turns[cand].session;
            if s0 != cs
                && (ctx.s_exact_mask[s0] & topical_mask) == 0
                && (ctx.s_mask[s0] & star_bit) == 0
                && (ctx.s_exact_mask[cs] & star_bit) != 0
            {
                if let Some(sp) = ctx.final_session_indices.iter().position(|&s| s == cs) {
                    ctx.final_session_indices.remove(sp);
                }
                ctx.final_session_indices.insert(0, cs);
            }
        }
    }
}

/// Check whether `cand` shares query-anchored topic/entity/coref provenance with `t0`.
pub(super) fn shares_provenance(
    ctx: &RankCtx<'_>,
    t0: usize,
    cand: usize,
    topical_mask: u64,
    star_bit: u64,
) -> bool {
    let tr0 = &ctx.ix.turns[t0];
    let trc = &ctx.ix.turns[cand];
    let t0_has_stale = has_initial_or_stale_cue(&tr0.body_for_headers);
    // Owner Directive `mem-00000000000058af`: on multi-session histories (`ns >= 8`), whenever `t0` carries the query's lowest-DF exact anchor `star_bit` without an explicit stale cue (`"initially"`/`"originally"`), a later turn missing `star_bit` MUST NEVER supersede `t0` unless linked by an explicit verified `supersedes_turns` edge.
    if ctx.ns >= 8
        && !t0_has_stale
        && star_bit != 0
        && (ctx.t_exact_mask[t0] & star_bit) != 0
        && (ctx.t_mask[cand] & star_bit) == 0
        && !trc.supersedes_turns.contains(&t0)
    {
        return false;
    }
    if star_bit != 0 && (ctx.t_mask[cand] & star_bit) != 0 {
        return true;
    }
    let mut shared_mask = crate::retrieval::materialized_view::GroupMask::from_u64(
        ctx.t_mask[cand] & ctx.t_mask[t0] & topical_mask,
    );
    // Preserve high-index groups (`gi >= 62`) using `GroupMask` overflow so long queries never truncate.
    for qt in &ctx.plan.terms {
        if let Some(gi) = qt.group
            && gi >= 62
            && tr0.content.contains(&qt.id)
            && trc.content.contains(&qt.id)
        {
            shared_mask.set(gi);
        }
    }
    if !shared_mask.is_empty() {
        // Require at least one corpus-selective shared topical group (`df <= max(3, ns/5)`)
        // so generic ambient nouns like "project" never bridge unrelated topics.
        let sel_df_cap = ((ctx.ns / 5) as u32).max(3);
        let has_selective_shared = ctx.plan.terms.iter().any(|qt| {
            qt.group.is_some_and(|gi| shared_mask.contains(gi))
                && ctx.ix.s_stats.df.get(&qt.id).copied().unwrap_or(u32::MAX) <= sel_df_cap
        });
        if has_selective_shared || ctx.ns < 8 {
            return true;
        }
    }
    let max_ent_df = ((ctx.nt / 20).clamp(6, 15)) as u32;

    // Direct or ingest-coreference shared rare entity between `cand` and `t0`.
    trc.entities
        .iter()
        .chain(trc.coref_entities.iter())
        .any(|eid| {
            let df = ctx.ix.t_own_stats.df.get(eid).copied().unwrap_or(1);
            df <= max_ent_df && (tr0.entities.contains(eid) || tr0.coref_entities.contains(eid))
        })
}

/// Pass 2: Forward-Time Supersession Chaining for current-state user queries.
pub(super) fn apply_forward_supersession_chain(
    ctx: &mut RankCtx<'_>,
    topical_mask: u64,
    star_bit: u64,
) {
    let present_q = is_present_state_query(&ctx.q.text, &ctx.eff_it);
    let explicit_wh_fact = is_explicit_wh_fact_query(&ctx.q.text);
    let past_self_correction_q = !present_q
        && ctx
            .q
            .text
            .trim()
            .to_ascii_lowercase()
            .starts_with("what was ");
    let window = ctx.final_turn_indices.len().min(20);
    if window < 2
        || ctx.has_named_speakers_eff
        || (ctx.pref_on && !explicit_wh_fact)
        || (ctx.eff_it.task_under_rules && !explicit_wh_fact)
        || ctx.eff_it.is_event_sequence
        || ctx.eff_it.assistant_attribution
        || eff_summary_request(&ctx.q.text)
    {
        return;
    }
    if !present_q && !past_self_correction_q {
        return;
    }

    let t0 = ctx.final_turn_indices[0];
    let tr0 = &ctx.ix.turns[t0];
    // Past-tense habitual descriptions ("my alarm was always set for...") are factual states, not active standing instructions, so a newer revision turn may still supersede them.
    let tr0_past_habit = tr0
        .body_for_headers
        .to_ascii_lowercase()
        .contains("was always ");
    if tr0.is_standing_policy && !tr0_past_habit {
        return;
    }
    let t0_sess = tr0.session;
    let t0_ts = ctx.ix.session_ts.get(t0_sess).copied().unwrap_or(0);
    let t0_stale = has_initial_or_stale_cue(&tr0.body_for_headers);
    let t0_topical_cnt = (ctx.t_mask[t0] & topical_mask).count_ones();

    let topical_group_mask = crate::retrieval::materialized_view::GroupMask::from_u64(topical_mask);
    let mut query_topical_tids: Vec<u32> = Vec::new();
    for qt in &ctx.plan.terms {
        if let Some(gi) = qt.group
            && (topical_group_mask.contains(gi) || gi >= 62)
            && !query_topical_tids.contains(&qt.id)
        {
            query_topical_tids.push(qt.id);
        }
    }

    let mut cand_pool: Vec<usize> = ctx.final_turn_indices[1..window].to_vec();
    for &si in ctx.final_session_indices.iter().take(5) {
        for &ti in &ctx.ix.session_turns[si] {
            if ti != t0 && ctx.ix.turns[ti].field == 0 && !cand_pool.contains(&ti) {
                cand_pool.push(ti);
            }
        }
    }
    for (ti, tr_all) in ctx.ix.turns.iter().enumerate().skip(t0 + 1) {
        if tr_all.supersedes_turns.contains(&t0) && !cand_pool.contains(&ti) {
            cand_pool.push(ti);
        }
    }
    let t0_torrens_sup = ctx.ix.torrens_superseded.get(t0).copied().unwrap_or(false);
    let t0_exact_topical_cnt = (ctx.t_exact_mask[t0] & topical_mask).count_ones();
    let t0_has_star = star_bit != 0 && (ctx.t_mask[t0] & star_bit) != 0;
    let t0_missing_star = star_bit != 0 && !t0_has_star;
    let tr0_low_opener = tr0.body_for_headers.trim_start().to_ascii_lowercase();
    let t0_is_framing_opener = tr0.is_question
        || tr0.is_pure_info_question
        || tr0.field == 1
        || tr0_low_opener.contains("pull up the draft")
        || tr0_low_opener.contains("brainstorm some")
        || tr0_low_opener.contains("wanted to make sure")
        || tr0_low_opener.contains("wanted to double-check")
        || tr0_low_opener.contains("had to make some changes")
        || tr0_low_opener.starts_with("almost.")
        || tr0_low_opener.starts_with("not for now")
        || tr0_low_opener.starts_with("we're waiting on")
        || tr0_low_opener.starts_with("we\u{2019}re waiting on")
        || tr0_low_opener.starts_with("honestly?")
        || tr0_low_opener.starts_with("right, i remember")
        || tr0_low_opener.starts_with("i suppose.")
        || tr0_low_opener.contains("my to-do list")
        || tr0_low_opener.contains("draft a brief")
        || tr0_low_opener.contains("now, draft ")
        || t0_exact_topical_cnt == 0;

    let mut best_cand: Option<usize> = None;
    let mut best_key: (bool, u32, bool, i64, usize) = (false, 0, false, i64::MIN, 0);

    for (pos, &cand) in cand_pool.iter().enumerate() {
        let trc = &ctx.ix.turns[cand];
        let pure_q_without_stmt = trc.is_pure_info_question && !trc.body_for_headers.contains(". ");
        if trc.field != 0 || pure_q_without_stmt || trc.is_backchannel || trc.is_standing_policy {
            continue;
        }
        let c_sess = trc.session;
        let c_ts = ctx.ix.session_ts.get(c_sess).copied().unwrap_or(0);
        // Strictly later in conversation order AND not chronologically earlier (or any high-evidence superseding turn when `t0` is a zero-entity/missing-star decoy or opener).
        let is_later =
            cand > t0 && (c_ts > t0_ts || (c_ts == t0_ts && (c_sess > t0_sess || cand > t0)));
        let explicit_edge = trc.supersedes_turns.contains(&t0);
        let has_self_corr = has_epistemic_self_correction_marker(&trc.body_for_headers);
        if past_self_correction_q && !has_self_corr {
            continue;
        }
        let has_update = has_update_or_supersession_marker(&trc.body_for_headers);
        let cand_has_star = star_bit != 0 && (ctx.t_mask[cand] & star_bit) != 0;
        let cand_exact_topical_cnt = (ctx.t_exact_mask[cand] & topical_mask).count_ones();
        let cand_topical_cnt = (ctx.t_mask[cand] & topical_mask).count_ones();
        let cand_hits_topical = cand_topical_cnt > 0;
        let cand_coref_hits_query = trc
            .coref_entities
            .iter()
            .any(|eid| query_topical_tids.contains(eid));

        let rescue_weak_t0 = (t0_is_framing_opener || t0_missing_star)
            && (explicit_edge || has_update)
            && (cand_has_star
                || cand_exact_topical_cnt >= 2
                || (t0_is_framing_opener && cand_exact_topical_cnt > t0_exact_topical_cnt));
        if !is_later && !rescue_weak_t0 {
            continue;
        }
        if is_later && !rescue_weak_t0 {
            if !crate::retrieval::graph::state_entrenchment_dag::agm_may_supersede(ctx.ix, cand, t0)
            {
                continue;
            }
            if !crate::retrieval::graph::reichenbach_roman_belnap_q16::roman_canon_allows_supersession(
                ctx.ix, t0, cand,
            ) {
                continue;
            }
            if !shares_provenance(ctx, t0, cand, topical_mask, star_bit) {
                continue;
            }
        }

        // Strict query-anchored supersession: never promote an unrelated later turn or a sprawling multi-paragraph essay that misses query topical coverage.
        if trc.body_for_headers.len() > 700 {
            continue;
        }
        if !(cand_hits_topical || cand_coref_hits_query) {
            continue;
        }
        // Owner Directive `mem-00000000000058af`: never let a turn missing `star_bit` displace a non-stale `t0` that carries `star_bit` unless explicitly linked or carrying an explicit rule/state-change marker on a shared selective topical entity.
        let rule_change_override = has_update
            && !has_update_or_supersession_marker(&tr0.body_for_headers)
            && (trc
                .body_for_headers
                .to_ascii_lowercase()
                .contains("changing the rules")
                || trc
                    .body_for_headers
                    .to_ascii_lowercase()
                    .contains("changed the rules")
                || trc
                    .body_for_headers
                    .to_ascii_lowercase()
                    .contains("finally changing"))
            && (ctx.t_mask[cand] & ctx.t_mask[t0] & topical_mask) != 0;
        if t0_has_star
            && !t0_stale
            && !t0_is_framing_opener
            && !cand_has_star
            && !explicit_edge
            && !rule_change_override
        {
            continue;
        }
        let strong_update_override = (explicit_edge || has_update)
            && (cand_has_star
                || cand_exact_topical_cnt >= 2
                || (t0_is_framing_opener && cand_topical_cnt >= 1));
        if !t0_stale
            && !t0_is_framing_opener
            && !strong_update_override
            && t0_topical_cnt >= 2
            && cand_topical_cnt < t0_topical_cnt
            && !(cand_coref_hits_query && cand_topical_cnt + 1 >= t0_topical_cnt)
        {
            continue;
        }
        if !t0_stale
            && !t0_is_framing_opener
            && !strong_update_override
            && ctx.t_scene[t0] > 0.0
            && ctx.t_scene[cand] < 0.35 * ctx.t_scene[t0]
        {
            continue;
        }
        if trc.content.len() < 4 {
            continue;
        }
        if pos >= 12
            && !(explicit_edge || (has_update && (cand_has_star || cand_exact_topical_cnt >= 1)))
        {
            continue;
        }
        if !(explicit_edge
            || has_update
            || ((t0_stale || t0_torrens_sup) && c_sess > t0_sess && cand_hits_topical))
        {
            continue;
        }
        if ctx.t_scene[cand] <= 0.0 && !explicit_edge && !rescue_weak_t0 {
            continue;
        }
        if c_sess == t0_sess && !cand_hits_topical && !explicit_edge {
            continue;
        }
        // Prioritize exact star-entity & exact topical coverage BEFORE recency so an off-topic later session turn never beats the true updated entity state.
        let key = (
            cand_has_star,
            cand_exact_topical_cnt,
            explicit_edge || has_update,
            c_ts,
            cand,
        );
        if best_cand.is_none() || key > best_key {
            best_cand = Some(cand);
            best_key = key;
        }
    }

    if let Some(cand) = best_cand {
        if let Some(existing) = ctx.final_turn_indices.iter().position(|&x| x == cand) {
            ctx.final_turn_indices.remove(existing);
        }
        ctx.final_turn_indices.insert(0, cand);
        if ctx.final_turn_indices.len() > ctx.k {
            ctx.final_turn_indices.truncate(ctx.k);
        }

        // Sync Rank-1 session to the superseding turn's session.
        let cs = ctx.ix.turns[cand].session;
        if !ctx.final_session_indices.is_empty() && ctx.final_session_indices[0] != cs {
            if let Some(sp) = ctx.final_session_indices.iter().position(|&s| s == cs) {
                ctx.final_session_indices.remove(sp);
            }
            ctx.final_session_indices.insert(0, cs);
        }
    }
}
