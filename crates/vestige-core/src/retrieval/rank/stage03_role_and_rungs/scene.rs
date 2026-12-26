use super::*;

pub(super) fn apply_scene_refinements(
    ctx: &RankCtx<'_>,
    policy_boost_ok: bool,
    live_policy_turns: &DetHashSet<usize>,
    t_scene: &mut [f32],
    t_mask: &mut [u64],
    t_exact_mask: &mut [u64],
) {
    let ix = ctx.ix;
    let q = ctx.q;
    let p = ctx.p;
    let plan = &ctx.plan;
    let it = &plan.intent;
    let nt = ctx.nt;
    let smax = ctx.smax;
    let s_score = &ctx.s_score;
    let user_role = ctx.user_role;
    let episodic_user_quote = ctx.episodic_user_quote;

    if user_role {
        for ti in 0..nt {
            if ix.turns[ti].field == 1 {
                let s_idx = ix.turns[ti].session;
                let a_bits = t_exact_mask[ti];
                let user_covers = a_bits == 0
                    || ix.session_turns[s_idx]
                        .iter()
                        .any(|&u| ix.turns[u].field == 0 && (t_exact_mask[u] & a_bits) == a_bits);
                if user_covers {
                    t_scene[ti] *= 0.35;
                } else {
                    t_scene[ti] *= 0.72;
                }
            }
        }
    }

    // Standing policy invariant boost + Torrens functional supersession pruning + Advisory constraint lift:
    let q_toks_local = raw_tokens(&q.text);
    let has_past_comp_cue = q_toks_local.iter().any(|w| {
        matches!(
            w.as_str(),
            "before"
                | "previously"
                | "originally"
                | "earlier"
                | "initial"
                | "initially"
                | "former"
                | "formerly"
                | "changed"
                | "change"
                | "both"
                | "history"
                | "first"
        )
    }) || q_toks_local
        .windows(2)
        .any(|p| p[0] == "used" && p[1] == "to");
    let present_state_local = !has_past_comp_cue && !it.temporal && !it.is_event_sequence;
    let has_named_corpus = ix
        .turns
        .iter()
        .take(16)
        .any(|t| !t.speaker.is_empty() && t.speaker != "user" && t.speaker != "assistant");
    let is_monologue_stream = !ix.turns.iter().any(|t| t.field == 1) && !has_named_corpus;
    let ql_low = q.text.trim_start().to_ascii_lowercase();
    let advisory_modal_local = is_monologue_stream
        && !it.temporal
        && !it.sniper_when
        && !it.sniper_how_many
        && !it.is_event_sequence
        && (!q.text.trim_end().ends_with('?')
            || q_toks_local.windows(2).any(|p| {
                (p[0] == "can" && p[1] == "you")
                    || (p[0] == "could" && p[1] == "you")
                    || (p[0] == "would" && p[1] == "you")
                    || (p[0] == "should" && (p[1] == "i" || p[1] == "we"))
                    || (p[0] == "what" && p[1] == "should")
                    || (p[0] == "how" && (p[1] == "should" || p[1] == "can"))
            })
            || ql_low.starts_with("please "));

    let q_toks_bt = raw_tokens(&q.text);
    let q_refs_bt: Vec<&str> = q_toks_bt.iter().map(String::as_str).collect();
    let hist_override_local =
        crate::retrieval::graph::bitemporal_heideltime::query_has_historical_override(&q_refs_bt);

    for ti in 0..nt {
        let is_sup =
            ix.torrens_superseded.get(ti).copied().unwrap_or(false) || turn_is_superseded(ix, ti);
        if hist_override_local
            && (!ctx.has_named_speakers_eff || it.temporal)
            && is_sup
            && t_scene[ti] > 0.0
        {
            let factor_q16 =
                crate::retrieval::graph::bitemporal_heideltime::bitemporal_validity_factor_q16(
                    true, true,
                );
            t_scene[ti] *= (factor_q16 as f32) / 65_536.0;
        } else if present_state_local && ix.torrens_superseded.get(ti).copied().unwrap_or(false) {
            if is_monologue_stream {
                t_scene[ti] = 0.0;
                continue;
            } else if !has_named_corpus && ix.session_turns.len() >= 16 {
                // Multi-session user/assistant chats evaluate All@5 (both earlier & updated turns required): use a 0.96x tie-break nudge so latest ranks first without evicting precursors from Top-5.
                t_scene[ti] *= 0.96;
            } else {
                t_scene[ti] *= 0.72;
            }
        }
        let t = &ix.turns[ti];
        if t_scene[ti] > 0.0
            && crate::retrieval::seating::habitus_energy_q16::is_discourse_closure_or_meta_echo(
                ix, ti, &q.text,
            )
        {
            t_scene[ti] *= 0.18;
            continue;
        }
        if policy_boost_ok
            && t.is_standing_policy
            && live_policy_turns.contains(&ti)
            && t_scene[ti] > 0.0
        {
            t_scene[ti] *= 2.5;
        }
        if advisory_modal_local
            && t.is_personal_constraint
            && t.field == 0
            && !turn_is_superseded(ix, ti)
            && t_mask[ti] != 0
            && t_scene[ti] > 0.0
        {
            t_scene[ti] *= 1.52;
        }
    }

    let exact_groups = exact_query_group_ids(&plan);
    let q_ids: DetHashSet<u32> = plan.terms.iter().map(|qt| qt.id).collect();

    // Weapon 2: Deterministic Answer-Type Sniper + Query-Local Question-Echo Demotion
    if p.enable_sniper {
        for members in &ix.session_turns {
            let has_named_dialogue = members.iter().any(|&m| {
                let sp = ix.turns[m].speaker.as_str();
                !sp.is_empty() && sp != "user" && sp != "assistant"
            });
            let speaker_names = if has_named_dialogue {
                session_speaker_names(ix, members)
            } else {
                DetHashSet::default()
            };
            let queried_single_sp: Option<String> = if has_named_dialogue {
                let matched_sp: Vec<String> = speaker_names
                    .iter()
                    .filter(|sp| q_toks_bt.iter().any(|qt| qt == *sp))
                    .cloned()
                    .collect();
                if matched_sp.len() == 1 {
                    matched_sp.into_iter().next()
                } else {
                    None
                }
            } else {
                None
            };
            let has_declarative_peer = members
                .iter()
                .any(|&m| !ix.turns[m].is_question && !ix.turns[m].is_backchannel);
            let has_declarative_user_peer = members.iter().any(|&m| {
                ix.turns[m].speaker == "user"
                    && !ix.turns[m].is_question
                    && !ix.turns[m].is_backchannel
            });
            for &ti in members {
                if t_scene[ti] <= 0.0 {
                    continue;
                }
                let t = &ix.turns[ti];
                let novel_entities = t
                    .entities
                    .iter()
                    .filter(|&&eid| !q_ids.contains(&eid))
                    .count();
                let lacks_novel_assertion = !t.has_numeric && !t.form_clock && novel_entities < 2;
                if it.sniper_when {
                    if t.has_temporal {
                        // Phase 4 Step 10B: Guard `sniper_when` so wrong-speaker temporal mentions cannot override the queried single speaker's own event answer.
                        let sp_match = queried_single_sp
                            .as_deref()
                            .is_none_or(|qsp| t.speaker.eq_ignore_ascii_case(qsp));
                        t_scene[ti] *= if sp_match { 1.65 } else { 1.22 };
                    }
                    // Phase 4 Step 12A (T38 Realis/Irrealis Tense Gate): on past-tense "When did/was..." queries, gently demote purely prospective/future-plan mentions that carry NO realized past-deixis marker.
                    let q_past_when = ql_low.starts_with("when did ")
                        || ql_low.starts_with("when was ")
                        || ql_low.starts_with("when were ");
                    if has_named_dialogue && q_past_when && !t.is_question {
                        let body_low = t.body_for_headers.to_ascii_lowercase();
                        let irrealis_plan = [
                            "thinking about ",
                            "going to ",
                            "gonna ",
                            "plan to ",
                            "planning to ",
                            "next month",
                            "next week",
                            "next year",
                        ]
                        .iter()
                        .any(|m| body_low.contains(m));
                        let has_realized_past = [
                            "yesterday",
                            "last week",
                            "last weekend",
                            "last month",
                            "last year",
                            " ago",
                            " went ",
                            " was ",
                            " were ",
                            " had ",
                            " did ",
                        ]
                        .iter()
                        .any(|m| body_low.contains(m));
                        let body_toks: Vec<&str> = t
                            .body_for_headers
                            .split(|c: char| !c.is_ascii_alphanumeric())
                            .filter(|s| !s.is_empty())
                            .collect();
                        let tp =
                            crate::retrieval::event_ordering::inspect_closed_class_tense_tokens(
                                &body_toks,
                            );
                        if (tp.prospective_prolepsis || irrealis_plan)
                            && !tp.pluperfect_analepsis
                            && !has_realized_past
                        {
                            t_scene[ti] *= 0.86;
                        }
                    }
                    if t.is_question {
                        t_scene[ti] *= 0.55;
                    }
                } else if has_named_dialogue
                    && has_declarative_peer
                    && !episodic_user_quote
                    && turn_echoes_query(ix, t, &exact_groups, &speaker_names)
                {
                    t_scene[ti] *= 0.62;
                } else if has_named_dialogue
                    && has_declarative_peer
                    && t.is_question
                    && !it.sniper_when
                {
                    // 0.78 in Q16.16: question-turn demotion multiplier when a declarative peer exists.
                    const NAMED_QUESTION_DEMOTE_Q16: u32 = 51_118;
                    const Q16_SCALE_F32: f32 = 65_536.0;
                    t_scene[ti] *= (NAMED_QUESTION_DEMOTE_Q16 as f32) / Q16_SCALE_F32;
                } else if !has_named_dialogue
                    && !it.assistant_attribution
                    && has_declarative_user_peer
                    && !episodic_user_quote
                    && t.speaker == "user"
                    && (t.is_pure_info_question && !t.is_personal_constraint)
                    && lacks_novel_assertion
                    && turn_echoes_query(ix, t, &exact_groups, &speaker_names)
                {
                    t_scene[ti] *= 0.72;
                }
                if it.sniper_how_many && t.has_numeric {
                    t_scene[ti] *= 1.65;
                }
                if it.sniper_where && t.has_spatial {
                    t_scene[ti] *= 1.60;
                }
                if it.sniper_why && t.has_causal {
                    t_scene[ti] *= 1.55;
                }
                if t.is_short_question {
                    t_scene[ti] *= 0.50;
                }
                if t.is_backchannel {
                    t_scene[ti] *= 0.55;
                }
            }
        }
    }

    // Named-Partner cQA Question-Echo Swap (strictly `named_partner` ONLY — never `user`/`assistant`!):
    let mut q_ents_and_vocatives: DetHashSet<u32> = DetHashSet::default();
    for ent in proper_entity_tokens(&q.text) {
        if let Some(id) = ix.vocab.get(&ent) {
            q_ents_and_vocatives.insert(id);
        }
    }
    for w in raw_tokens(&q.text) {
        if let Some(id) = ix.vocab.get(&format!("\u{1}ent:{w}")) {
            q_ents_and_vocatives.insert(id);
        }
    }
    let query_has_temp = it.temporal || it.sniper_when || !inline_date_tokens(&q.text).is_empty();
    let query_has_num = it.sniper_how_many || q.text.chars().any(|c| c.is_ascii_digit());
    if p.enable_dyad {
        for members in &ix.session_turns {
            let speaker_names = session_speaker_names(ix, members);
            if speaker_names.is_empty() {
                continue;
            }
            let mut sess_speaker_ents: DetHashSet<u32> = DetHashSet::default();
            for sw in &speaker_names {
                if let Some(id) = ix.vocab.get(&format!("\u{1}ent:{sw}")) {
                    sess_speaker_ents.insert(id);
                }
            }
            for pos in 0..members.len() {
                let qi = members[pos];
                let qt = &ix.turns[qi];
                if t_scene[qi] <= 0.0 || !turn_echoes_query(ix, qt, &exact_groups, &speaker_names) {
                    continue;
                }
                let novel_temp = qt.has_temporal && !query_has_temp;
                let novel_num = qt.has_numeric && !query_has_num;
                let novel_ent = qt.entities.iter().any(|eid| {
                    !q_ents_and_vocatives.contains(eid) && !sess_speaker_ents.contains(eid)
                });
                if novel_temp || novel_num || novel_ent {
                    continue;
                }
                if let Some(&ai) = members.get(pos + 1) {
                    let ans = &ix.turns[ai];
                    if named_partner(&qt.speaker, &ans.speaker)
                        && !ans.is_question
                        && !ans.is_backchannel
                    {
                        t_mask[ai] |= t_mask[qi];
                        t_exact_mask[ai] |= t_exact_mask[qi];
                        if t_scene[qi] > t_scene[ai] {
                            t_scene[ai] = t_scene[ai].max(t_scene[qi] * 1.06);
                            t_scene[qi] *= 0.65;
                        }
                    }
                }
            }
        }
    }

    // Weapon 3: Bounded Length-Normalized 2-Iteration Sparse PPR (Turn Level)
    if p.enable_ppr && nt > 5 {
        let turn_ts: Vec<i64> = ix.turns.iter().map(|t| ix.session_ts[t.session]).collect();
        let seed_indices: Vec<usize> = order(&t_scene, &turn_ts)
            .into_iter()
            .take(16)
            .filter(|&i| t_scene[i] > 0.0)
            .collect();

        if let Some(&t0) = seed_indices.first() {
            let t_max = t_scene[t0];
            let t0_mask = t_mask[t0];
            if t_max > 0.0 {
                let mut activation: std::collections::BTreeMap<u32, f32> =
                    std::collections::BTreeMap::new();
                let max_df = ((ix.t_stats.n * 0.12).max(4.0)) as u32;

                // Pass 1: Normalized Seed Turn -> Discriminative Bridge Entities + Rare Exact Symbols
                for &s in &seed_indices {
                    if t_scene[s] < 0.15 * t_max {
                        break;
                    }
                    let seed_norm =
                        (t_scene[s] / t_max) / ((ix.turns[s].content.len() + 4) as f32).sqrt();
                    for &e in &ix.turns[s].entities {
                        if is_technical_handle(&ix.vocab, e) {
                            continue;
                        }
                        if let Some(&df) = ix.t_stats.df.get(&e) {
                            if df >= 2 && df <= max_df {
                                let idf_term = 1.4 / ((df as f32).sqrt() * (df as f32 + 1.1).ln());
                                *activation.entry(e).or_insert(0.0) += 2.0 * seed_norm * idf_term;
                            }
                        }
                    }
                    for &w in &ix.turns[s].content {
                        if plan.group_of.contains_key(&w) {
                            continue;
                        }
                        if let Some(&df) = ix.t_stats.df.get(&w) {
                            if df >= 2 && df <= max_df {
                                let idf_term = 1.2 / ((df as f32).sqrt() * (df as f32 + 1.1).ln());
                                *activation.entry(w).or_insert(0.0) += 0.75 * seed_norm * idf_term;
                            }
                        }
                    }
                }

                // Pass 2: Bridge Entities -> Normalized, Bounded 2nd-Hop Turns
                if !activation.is_empty() {
                    for ti in 0..nt {
                        let mut ent_hit = 0.0f32;
                        for &e in &ix.turns[ti].entities {
                            if let Some(&act) = activation.get(&e) {
                                ent_hit += 2.0 * act;
                            }
                        }
                        let mut ppr_sum = ent_hit;
                        for &w in &ix.turns[ti].content {
                            if let Some(&act) = activation.get(&w) {
                                ppr_sum += 0.75 * act;
                            }
                        }
                        if ppr_sum > 0.0 && (t_scene[ti] > 0.0 || ent_hit > 0.0) {
                            let target_norm =
                                ppr_sum / ((ix.turns[ti].content.len() + 4) as f32).sqrt();
                            let sat = target_norm / (target_norm + 0.45);
                            let mult = if (t_mask[ti] & !t0_mask) != 0 {
                                1.65
                            } else {
                                1.0
                            };
                            let boost = t_max * 0.25 * mult * sat;
                            t_scene[ti] += boost;
                        }
                    }
                }
            }
        }
    }

    // Hierarchical session-to-turn funnel.
    if p.enable_funnel && smax > 0.0 {
        for ti in 0..nt {
            if t_scene[ti] > 0.0 {
                t_scene[ti] *= 1.0 + p.funnel * (s_score[ix.turns[ti].session] / smax);
            }
        }
    }

    // Adjacency-pair dyad coupling: answers to questions AND short commitment/value replies to statements ("Done.", "Last Tuesday.", "Me too!") ride alongside their setup turn.
    if p.enable_dyad {
        let base = t_scene.to_vec();
        for members in &ix.session_turns {
            for pos in 1..members.len() {
                let (a, b) = (members[pos - 1], members[pos]);
                if !ix.turns[b].answers_question && !ix.turns[b].is_short_reply {
                    continue;
                }
                let partner_ratio = if ix.turns[b].answers_question {
                    p.dyad_partner
                } else {
                    0.84
                };
                let (hi, lo) = if base[a] >= base[b] { (a, b) } else { (b, a) };
                if base[hi] <= 0.0 {
                    continue;
                }
                let dyad = base[hi] + p.dyad * base[lo];
                t_scene[hi] = t_scene[hi].max(dyad);
                t_scene[lo] = t_scene[lo].max(dyad * partner_ratio);
                t_mask[lo] |= t_mask[hi];
            }
        }
    }
}
