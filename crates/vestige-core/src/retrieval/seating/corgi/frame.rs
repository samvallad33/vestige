use super::*;

// Score one standing rule against `(query, plan, eff_it)` with full `Subsumption-CORGI`, `I/O-Kratzer Gate`, and `DDL` Concept Abduction / Contraction in `Q16.16`.

// ALGORITHM 4: FRAME-QCL + CP-NET CONDITIONAL PARENT DOMINANCE

/// Closed-class 4-slot Frame-Semantic parser (`FE_Action`, `FE_Target`, `FE_Eval`, `FE_Beneficiary`, plus `has_time_constraint`) driven purely by English preposition/syntactic boundaries and WordNet high-level animate/social-group lineage (zero open-class domain lists).
pub(in crate::retrieval) fn extract_semantic_frame(text: &str) -> SemanticFrame {
    let low = text.to_lowercase();
    let sw = stopwords();
    let mut frame = SemanticFrame::default();

    const POSS_DET: &[&str] = &["my", "our", "his", "her", "their", "your"];
    const TIME_PREP: &[&str] = &[
        "around", "before", "after", "during", "until", "at", "by", "every",
    ];
    const BEN_WN_ROOTS: &[&str] = &["person", "social_group", "relative", "kin", "organization"];
    const TIME_WN_ROOTS: &[&str] = &["time_period", "time_unit", "clock_time", "period"];
    const EVAL_HEADS: &[&str] = &[
        "option", "options", "idea", "ideas", "choice", "choices", "one", "ones",
    ];
    const CLOSED_EVAL_MODS: &[&str] = &[
        "good", "better", "best", "bad", "worse", "worst", "positive", "negative",
    ];

    let mut ben_tokens: BTreeSet<String> = BTreeSet::new();
    let mut time_tokens: BTreeSet<String> = BTreeSet::new();
    let mut eval_tokens: BTreeSet<String> = BTreeSet::new();
    let mut act_tokens: BTreeSet<String> = BTreeSet::new();

    for clause in low.split(['.', '!', '?', ';', '\n']) {
        let toks = raw_tokens(clause);
        let len = toks.len();
        for (i, w_str) in toks.iter().enumerate() {
            let w = w_str.as_str();

            // 1. Detect explicit temporal constraints (`TIME_PREP` + temporal noun/clock/period).
            if TIME_PREP.contains(&w) {
                let win_end = (i + 4).min(len);
                let mut found_time = false;
                for tok in &toks[i + 1..win_end] {
                    let is_time_word = token_is_temporal_word(tok)
                        || matches!(
                            tok.as_str(),
                            "time"
                                | "times"
                                | "hour"
                                | "hours"
                                | "morning"
                                | "afternoon"
                                | "evening"
                                | "night"
                                | "noon"
                                | "midnight"
                                | "bedtime"
                                | "schedule"
                        )
                        || tok.chars().any(|c| c.is_ascii_digit())
                        || has_wn_hypernym_in(tok, TIME_WN_ROOTS, 2);
                    if is_time_word {
                        found_time = true;
                        break;
                    }
                }
                if found_time {
                    frame.has_time_constraint = true;
                    for tok in &toks[i + 1..win_end] {
                        if is_content(tok) {
                            time_tokens.insert(tok.clone());
                        }
                    }
                }
            }
            if w == "schedule" || w == "scheduling" {
                act_tokens.insert(w.to_string());
            } else if w == "when" && i + 1 < len {
                frame.has_time_constraint = true;
            }

            // 2. Beneficiary slot (`for` / `with` + possessive + noun, or animate/social-group NP after `for`).
            if (w == "for" || w == "with") && i + 1 < len {
                let next = toks[i + 1].as_str();
                if POSS_DET.contains(&next) && i + 2 < len {
                    let head = toks[i + 2].as_str();
                    if is_content(head) && has_wn_hypernym_in(head, BEN_WN_ROOTS, 3) {
                        ben_tokens.insert(head.to_string());
                    }
                } else if w == "for"
                    && is_content(next)
                    && has_wn_hypernym_in(next, BEN_WN_ROOTS, 3)
                {
                    ben_tokens.insert(next.to_string());
                }
            }

            // 3. Action slot (preference/advice verb or gerund directly following it).
            if in_closed_toks_6(w) {
                act_tokens.insert(w.to_string());
                if i + 1 < len {
                    let next = toks[i + 1].as_str();
                    if next.len() >= 5 && next.ends_with("ing") && is_content(next) {
                        act_tokens.insert(next.to_string());
                    }
                }
            }

            // 4. Evaluative criteria (`with` / `without` post-modifier NP, or modifier before `options`/`ideas`).
            if matches!(w, "with" | "without") {
                let win_end = (i + 4).min(len);
                for tok in &toks[i + 1..win_end] {
                    if TIME_PREP.contains(&tok.as_str()) {
                        break;
                    }
                    if is_content(tok) {
                        if has_wn_hypernym_in(tok, BEN_WN_ROOTS, 3) {
                            ben_tokens.insert(tok.clone());
                        } else {
                            eval_tokens.insert(tok.clone());
                        }
                    }
                }
            }
            if CLOSED_EVAL_MODS.contains(&w) {
                eval_tokens.insert(w.to_string());
            }
            if i + 1 < len
                && EVAL_HEADS.contains(&toks[i + 1].as_str())
                && !sw.contains(w)
                && !is_pref_framing_word(w)
            {
                eval_tokens.insert(w.to_string());
            }

            // Catch standalone WordNet social-group/beneficiary modifiers inside preference phrases.
            if is_content(w)
                && !act_tokens.contains(w)
                && has_wn_hypernym_in(w, BEN_WN_ROOTS, 2)
                && i + 1 < len
                && is_content(&toks[i + 1])
            {
                ben_tokens.insert(w.to_string());
            }
        }
    }

    // 5. Target slot: substantive content nouns not consumed by actions/evals/beneficiaries/time/framing.
    let all_toks = raw_tokens(&low);
    let mut targets: Vec<String> = Vec::new();
    for tok in &all_toks {
        let is_tod = matches!(
            tok.as_str(),
            "night" | "morning" | "afternoon" | "evening" | "day" | "time" | "times"
        );
        if !is_content(tok)
            || is_pref_framing_word(tok)
            || act_tokens.contains(tok)
            || eval_tokens.contains(tok)
            || ben_tokens.contains(tok)
            || time_tokens.contains(tok)
            || token_is_temporal_word(tok)
            || is_tod
        {
            continue;
        }
        if !targets.contains(tok) {
            targets.push(tok.clone());
        }
    }
    if targets.is_empty() {
        for tok in &all_toks {
            if is_content(tok)
                && !is_pref_framing_word(tok)
                && !ben_tokens.contains(tok)
                && !targets.contains(tok)
            {
                targets.push(tok.clone());
            }
        }
    }

    frame.actions = act_tokens.into_iter().collect();
    frame.targets = targets;
    frame.evals = eval_tokens.into_iter().collect();
    frame.beneficiaries = ben_tokens.into_iter().collect();
    frame
}

/// Best pairwise slot similarity between two Frame Element token lists in `Q16.16`.
pub(super) fn best_slot_bridge_q16(
    q_slot: &[String],
    p_slot: &[String],
    require_specific_target: bool,
) -> i64 {
    if q_slot.is_empty() || p_slot.is_empty() {
        return 0;
    }
    let cache = QueryBridgeCache::from_words(q_slot.to_vec(), false);
    let mut best: i64 = 0;
    for pt in p_slot {
        for qi in 0..cache.q_words.len() {
            let a = cache.pair_alpha_q16(qi, pt, require_specific_target);
            if a > best {
                best = a;
            }
        }
        if !require_specific_target {
            let (g_alpha, _) = cache.dual_witness_gloss_q16(pt);
            if g_alpha > best {
                best = g_alpha;
            }
        }
    }
    best
}

/// Score a candidate preference frame `p_frame` against a query frame `q_frame` using Frame-QCL hard target guard + CP-Net conditional parent dominance in `Q16.16`.
pub(in crate::retrieval) fn score_preference_frame_qcl(
    q_frame: &SemanticFrame,
    p_frame: &SemanticFrame,
) -> FramePrefScore {
    let alpha_target_q16 = best_slot_bridge_q16(&q_frame.targets, &p_frame.targets, true);
    let hard_target_guard_q16 = if alpha_target_q16 >= TAU_TARGET {
        ONE
    } else {
        0
    };
    let alpha_eval_q16 = best_slot_bridge_q16(&q_frame.evals, &p_frame.evals, false);
    let alpha_action_q16 = best_slot_bridge_q16(&q_frame.actions, &p_frame.actions, false);
    let alpha_beneficiary_q16 =
        best_slot_bridge_q16(&q_frame.beneficiaries, &p_frame.beneficiaries, false);
    let beneficiary_contrib_q16 = qmul(W_BENEFICIARY, alpha_beneficiary_q16).min(W_BENEFICIARY);
    let unreq_time_penalty_q16 = if p_frame.has_time_constraint && !q_frame.has_time_constraint {
        LAMBDA_TIME
    } else {
        0
    };

    let linear = qmul(W_TARGET, alpha_target_q16)
        .saturating_add(qmul(W_EVAL, alpha_eval_q16))
        .saturating_add(qmul(W_ACTION, alpha_action_q16))
        .saturating_add(beneficiary_contrib_q16)
        .saturating_sub(unreq_time_penalty_q16);
    let score_pref_q16 = qmul(hard_target_guard_q16, linear.max(0));

    FramePrefScore {
        hard_target_guard_q16,
        alpha_target_q16,
        alpha_eval_q16,
        alpha_action_q16,
        alpha_beneficiary_q16,
        beneficiary_contrib_q16,
        unreq_time_penalty_q16,
        score_pref_q16,
    }
}

// PUBLIC SEATING ENTRY POINT (`apply_corgi_deontic_seating`)

/// Compute the bitmask of the query's rarest exact non-stopword anchor (`star_bit`).
pub(super) fn rarest_query_group_bit(ix: &Index, plan: &QueryPlan) -> u64 {
    let mut best: Option<(u32, usize)> = None;
    for qt in &plan.terms {
        if !qt.exact_hit {
            continue;
        }
        let Some(g) = qt.group else {
            continue;
        };
        if g >= 64 {
            continue;
        }
        let df = ix.t_own_stats.df.get(&qt.id).copied().unwrap_or(0);
        if df == 0 {
            continue;
        }
        if best.is_none_or(|(bdf, bg)| df < bdf || (df == bdf && g < bg)) {
            best = Some((df, g));
        }
    }
    best.map_or(0, |(_, g)| 1u64 << g)
}

/// Seat `item` at `target_slot` (or preserve if already at `<= target_slot`) without duplicates.
pub(super) fn seat_at(list: &mut Vec<usize>, item: usize, target_slot: usize, cap: usize) {
    if let Some(pos) = list.iter().position(|&x| x == item) {
        if pos <= target_slot {
            return;
        }
        list.remove(pos);
    }
    let ins = target_slot.min(list.len());
    list.insert(ins, item);
    if list.len() > cap {
        list.truncate(cap);
    }
}

/// Move `item` out of Top-5 (to index 5 if available, else the tail) to eliminate rule hijacks.
pub(super) fn demote_below_top5(list: &mut Vec<usize>, item: usize) {
    let Some(pos) = list.iter().position(|&x| x == item) else {
        return;
    };
    if pos >= 5 || list.len() <= 1 {
        return;
    }
    list.remove(pos);
    let ins = 5usize.min(list.len());
    list.insert(ins, item);
}
