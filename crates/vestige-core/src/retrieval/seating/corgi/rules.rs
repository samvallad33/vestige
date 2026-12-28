use super::*;

// ALGORITHM 2: KRATZERIAN MODAL-BASE GATE & I/O LOGIC DETACHMENT

/// Classify a query into its closed-class Kratzerian `QueryModalBase` and WH `AnswerFocus`.
pub(in crate::retrieval) fn classify_query_modal_base(
    query: &str,
    eff_it: &QueryIntent,
) -> (QueryModalBase, AnswerFocus) {
    let ql = query.trim().to_lowercase();
    let toks = raw_tokens(&ql);
    let slots = wh_slots(query);

    // 1. Detect event-ordering / comparative timeline queries (answer focus is ORDER/General, not DatePoint).
    const ORDERING_CUES: &[&str] = &[
        "which happened first",
        "which happened last",
        "happened first",
        "happened last",
        "before or after",
        "in what order",
        "order in which",
        "chronological order",
    ];
    let is_ordering_q = eff_it.is_event_sequence || ORDERING_CUES.iter().any(|p| ql.contains(p));

    // 2. Determine WH `AnswerFocus` via closed-class WH phrases + WordNet money-lineage check.
    const CLOCK_TIME_CUES: &[&str] = &[
        "what time",
        "at what time",
        "which hour",
        "what hour",
        "time of day",
        "o'clock",
    ];
    let asks_clock_time = CLOCK_TIME_CUES.iter().any(|p| ql.contains(p));

    let asks_calendar_date = !is_ordering_q
        && !asks_clock_time
        && ((slots & WH_TIME) != 0 || eff_it.sniper_when || has_closed_cue_1(&ql));

    const MONEY_WN_ROOTS: &[&str] = &[
        "money",
        "currency",
        "payment",
        "price",
        "cost",
        "income",
        "sum",
        "monetary_unit",
    ];
    let has_currency_sym =
        query.contains('$') || query.contains('\u{20AC}') || query.contains('\u{00A3}');
    let asks_how_many = ql.starts_with("how many ")
        || ql.contains(" how many ")
        || ql.starts_with("how often ")
        || ql.starts_with("how long ");
    let asks_how_much = ql.starts_with("how much ") || ql.contains(" how much ");
    let has_money_concept = has_currency_sym
        || toks
            .iter()
            .filter(|w| is_content(w))
            .any(|w| has_wn_hypernym_in(w, MONEY_WN_ROOTS, 3));

    let focus = if asks_clock_time {
        AnswerFocus::TimeOfDay
    } else if asks_calendar_date {
        AnswerFocus::DatePoint
    } else if !asks_how_many
        && (has_currency_sym
            || (asks_how_much && has_money_concept)
            || (has_money_concept
                && (ql.starts_with("what is the ") || ql.starts_with("what was the "))))
    {
        AnswerFocus::MoneyAmount
    } else if asks_how_many || (slots & WH_QTY) != 0 || eff_it.sniper_how_many {
        AnswerFocus::Quantity
    } else {
        AnswerFocus::General
    };

    // 3. Determine `QueryModalBase` via closed-class tense, WH, procedural, and choice markers.
    let is_episodic_fact = is_ordering_q
        || asks_calendar_date
        || asks_clock_time
        || asks_how_many
        || eff_it.sniper_how_many
        || has_closed_cue_2(&ql);

    let is_procedural_howto = has_closed_cue_3(&ql)
        || (ql.starts_with("if i ") && (ql.contains(" how ") || ql.contains(", how")));

    let is_choice_pref = step14_is_rec_request(query) || eff_it.preference || has_closed_cue_4(&ql);

    let modal = if is_episodic_fact {
        QueryModalBase::EpisodicFact
    } else if is_choice_pref && !is_procedural_howto {
        QueryModalBase::ChoicePref
    } else if is_procedural_howto || eff_it.task_under_rules {
        QueryModalBase::ProceduralHowTo
    } else if is_choice_pref {
        QueryModalBase::ChoicePref
    } else {
        QueryModalBase::EpisodicFact
    };

    (modal, focus)
}

/// Split a standing rule text into `(action_clause, condition_clause)` at closed-class subordinators.
pub(super) fn split_rule_action_and_condition(text: &str) -> (String, String) {
    let lower = text.trim().to_lowercase();
    const SUBORD: &[&str] = &[
        " when ",
        " whenever ",
        " if ",
        " while ",
        " during ",
        " once ",
        " anytime ",
        " unless ",
    ];
    if let Some((pos, _)) = SUBORD
        .iter()
        .filter_map(|s| lower.find(s).map(|p| (p, s.len())))
        .min_by_key(|&(p, _)| p)
    {
        return (
            lower[..pos].trim().to_string(),
            lower[pos..].trim().to_string(),
        );
    }
    if let Some((lead, rest)) = lower.split_once(',') {
        let lead_toks = raw_tokens(lead);
        const PREP_LEAD: &[&str] = &[
            "for",
            "in",
            "on",
            "during",
            "regarding",
            "about",
            "with",
            "under",
        ];
        if lead_toks
            .first()
            .is_some_and(|w| PREP_LEAD.contains(&w.as_str()))
        {
            return (rest.trim().to_string(), lead.trim().to_string());
        }
    }
    (lower, String::new())
}

/// Classify a standing rule's `DeonticOutputType` and expected `AnswerFocus` from its `[action]` + `[condition]`.
pub(super) fn classify_rule_output_and_focus(rule_text: &str) -> (DeonticOutputType, AnswerFocus) {
    let (action, cond) = split_rule_action_and_condition(rule_text);
    let act_toks = raw_tokens(&action);
    let full_low = rule_text.to_lowercase();

    const REC_RULE_OPS: &[&str] = &[
        "recommend",
        "suggest",
        "propose",
        "advise",
        "prioritize",
        "prefer",
    ];
    const CLOCK_FMT_CUES: &[&str] = &[
        "hh:mm",
        "24-hour",
        "12-hour",
        "timezone",
        "time zone",
        "am/pm",
        "utc",
        "gmt",
    ];
    const MONEY_WN_ROOTS: &[&str] = &[
        "money",
        "currency",
        "payment",
        "price",
        "cost",
        "income",
        "sum",
        "monetary_unit",
    ];
    const QTY_FMT_CUES: &[&str] = &[
        "unit",
        "units",
        "metric",
        "imperial",
        "decimal",
        "percent",
        "percentage",
        "round",
    ];

    let has_iso_date =
        (full_low.contains("mm/") || full_low.contains("/mm") || full_low.contains("mm-"))
            && (full_low.contains("dd") || full_low.contains("yyyy"));
    let has_clock_fmt = CLOCK_FMT_CUES.iter().any(|p| full_low.contains(p));
    let cal_units = ["month", "day", "year"]
        .iter()
        .filter(|&&u| act_toks.iter().any(|t| t == u))
        .count();
    let act_mentions_date = has_iso_date
        || cal_units >= 2
        || act_toks
            .iter()
            .any(|t| matches!(t.as_str(), "date" | "dates" | "calendar"));
    let cond_mentions_clock = raw_tokens(&cond)
        .iter()
        .any(|t| matches!(t.as_str(), "time" | "times" | "hour" | "hours"));
    let act_mentions_clock = has_clock_fmt
        || (!act_mentions_date
            && act_toks
                .iter()
                .any(|t| matches!(t.as_str(), "time" | "times" | "hour" | "hours")));
    let act_mentions_money = action.contains('$')
        || action.contains('\u{20AC}')
        || action.contains('\u{00A3}')
        || act_toks
            .iter()
            .filter(|w| is_content(w))
            .any(|w| has_wn_hypernym_in(w, MONEY_WN_ROOTS, 3));
    let act_mentions_qty = QTY_FMT_CUES.iter().any(|u| act_toks.iter().any(|t| t == u));

    let is_format_verify = has_iso_date
        || has_clock_fmt
        || act_toks.iter().any(|t| in_closed_toks_5(t.as_str()))
        || (act_mentions_date && !act_toks.iter().any(|t| REC_RULE_OPS.contains(&t.as_str())));

    let is_rec_rule = act_toks.iter().any(|t| REC_RULE_OPS.contains(&t.as_str()))
        || raw_tokens(&cond).iter().any(|t| {
            matches!(
                t.as_str(),
                "recommendation" | "recommendations" | "suggestion" | "suggestions"
            )
        });

    let output_type = if is_format_verify {
        DeonticOutputType::FormatVerify
    } else if is_rec_rule {
        DeonticOutputType::RecommendationRule
    } else {
        DeonticOutputType::PedagogicalExplain
    };

    let rule_focus = if act_mentions_date {
        AnswerFocus::DatePoint
    } else if act_mentions_clock || (cond_mentions_clock && !act_mentions_date) {
        AnswerFocus::TimeOfDay
    } else if act_mentions_money {
        AnswerFocus::MoneyAmount
    } else if act_mentions_qty {
        AnswerFocus::Quantity
    } else {
        AnswerFocus::General
    };

    (output_type, rule_focus)
}

/// True when the rule's expected `AnswerFocus` is compatible with the query's WH `AnswerFocus`.
#[inline]
pub(super) fn answer_focus_compatible(q_focus: AnswerFocus, r_focus: AnswerFocus) -> bool {
    matches!(
        (q_focus, r_focus),
        (AnswerFocus::DatePoint, AnswerFocus::DatePoint)
            | (AnswerFocus::TimeOfDay, AnswerFocus::TimeOfDay)
            | (AnswerFocus::MoneyAmount, AnswerFocus::MoneyAmount)
            | (AnswerFocus::Quantity, AnswerFocus::Quantity)
            | (AnswerFocus::General, AnswerFocus::General)
    )
}

/// Compute Kratzerian modal-base detachment gate `K(Q, R)` in `Q16.16`.
#[inline]
pub(super) fn kratzer_gate_q16(
    modal: QueryModalBase,
    q_focus: AnswerFocus,
    output: DeonticOutputType,
    r_focus: AnswerFocus,
) -> i64 {
    match modal {
        QueryModalBase::EpisodicFact => {
            if output != DeonticOutputType::FormatVerify {
                0
            } else if answer_focus_compatible(q_focus, r_focus) {
                ONE
            } else {
                K_FOCUS_MISMATCH
            }
        }
        QueryModalBase::ProceduralHowTo => match output {
            DeonticOutputType::PedagogicalExplain => ONE,
            DeonticOutputType::FormatVerify => {
                if answer_focus_compatible(q_focus, r_focus) {
                    ONE
                } else {
                    K_FOCUS_MISMATCH
                }
            }
            DeonticOutputType::RecommendationRule => K_WEAK_COMPAT,
        },
        QueryModalBase::ChoicePref => match output {
            DeonticOutputType::RecommendationRule => ONE,
            DeonticOutputType::PedagogicalExplain => K_CHOICE_PEDAGOGICAL,
            DeonticOutputType::FormatVerify => {
                if answer_focus_compatible(q_focus, r_focus) {
                    ONE
                } else {
                    K_FOCUS_MISMATCH
                }
            }
        },
    }
}

// ALGORITHM 1 & 3: SUBSUMPTION-CORGI + DDL ABDUCTION/CONTRACTION/POOLE

/// Extract rule scope/condition slots and partition them into `restrictors` vs generic meta-heads purely via WordNet intrinsic IC, syntactic head-noun lineage, and closed-class framing checks.
pub(super) fn extract_rule_slots(
    ix: &Index,
    rule: &StandingRule,
) -> (Vec<String>, Vec<bool>, Vec<i64>) {
    const DEONTIC_HEADS: &[&str] = &[
        "always", "never", "please", "make", "sure", "must", "should", "ask", "asking", "asked",
    ];
    const META_HEAD_WN_ROOTS: &[&str] = &[
        "information",
        "fact",
        "communication",
        "question",
        "difficulty",
        "message",
    ];

    let mut raw_slots: Vec<String> = Vec::new();
    if !rule.condition_words.is_empty() {
        for cw in &rule.condition_words {
            let low = cw.to_lowercase();
            if is_content(&low)
                && !DEONTIC_HEADS.contains(&low.as_str())
                && !raw_slots.contains(&low)
            {
                raw_slots.push(low);
            }
        }
    } else if let Some(tr) = ix.turns.get(rule.turn) {
        for w in raw_tokens(&tr.body_for_headers) {
            if is_content(&w) && !DEONTIC_HEADS.contains(&w.as_str()) && !raw_slots.contains(&w) {
                raw_slots.push(w);
                if raw_slots.len() >= 10 {
                    break;
                }
            }
        }
    }

    let ics: Vec<i64> = raw_slots.iter().map(|s| word_intrinsic_ic_q16(s)).collect();
    let max_ic = ics.iter().copied().max().unwrap_or(0);
    let n_slots = raw_slots.len();
    let mut is_restrictor: Vec<bool> = raw_slots
        .iter()
        .zip(ics.iter())
        .enumerate()
        .map(|(idx, (s, &ic))| {
            let generic_by_ic = ic < GENERIC_HEAD_IC_CUTOFF || is_pref_framing_word(s);
            let is_temporal_head = matches!(
                s.as_str(),
                "time" | "times" | "date" | "dates" | "hour" | "hours"
            );
            let is_final_meta_head = n_slots >= 2
                && idx + 1 == n_slots
                && !is_temporal_head
                && has_wn_hypernym_in(s, META_HEAD_WN_ROOTS, 3);
            !((generic_by_ic || is_final_meta_head) && (ic < max_ic || is_final_meta_head))
        })
        .collect();
    if !raw_slots.is_empty() && !is_restrictor.iter().any(|&r| r) {
        for r in &mut is_restrictor {
            *r = true;
        }
    }
    (raw_slots, is_restrictor, ics)
}
