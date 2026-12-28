use super::*;

/// Closed-class temporal, measure, quantifier, and interrogative framing words excluded from
/// focal entity restriction so generic time/count words (`month`, `year`, `many`, `total`)
/// cannot impersonate domain witnesses.
pub(super) fn is_focal_framing_word(w: &str) -> bool {
    matches!(
        w,
        "how"
            | "many"
            | "much"
            | "what"
            | "which"
            | "when"
            | "where"
            | "who"
            | "total"
            | "combined"
            | "average"
            | "altogether"
            | "overall"
            | "number"
            | "amount"
            | "count"
            | "sum"
            | "different"
            | "distinct"
            | "separate"
            | "various"
            | "types"
            | "type"
            | "kinds"
            | "kind"
            | "times"
            | "time"
            | "day"
            | "days"
            | "week"
            | "weeks"
            | "month"
            | "months"
            | "year"
            | "years"
            | "hour"
            | "hours"
            | "minute"
            | "minutes"
            | "past"
            | "last"
            | "recent"
            | "recently"
            | "current"
            | "typical"
            | "start"
            | "end"
            | "january"
            | "february"
            | "march"
            | "april"
            | "may"
            | "june"
            | "july"
            | "august"
            | "september"
            | "october"
            | "november"
            | "december"
            | "monday"
            | "tuesday"
            | "wednesday"
            | "thursday"
            | "friday"
            | "saturday"
            | "sunday"
            | "related"
            | "across"
            | "between"
            | "before"
            | "after"
            | "since"
            | "during"
            | "have"
            | "has"
            | "had"
            | "did"
            | "does"
            | "been"
            | "were"
            | "was"
            | "are"
    )
}

/// Closed-class check for 1st-person voice in query or turn text.
pub(super) fn has_first_person_pronoun(text: &str) -> bool {
    text.split(|c: char| !c.is_ascii_alphanumeric() && c != '\'' && c != '\u{2019}')
        .any(|w| {
            matches!(
                w.to_ascii_lowercase().as_str(),
                "i" | "my"
                    | "me"
                    | "mine"
                    | "we"
                    | "our"
                    | "ours"
                    | "us"
                    | "i'm"
                    | "i've"
                    | "i'd"
                    | "i'll"
                    | "we're"
                    | "we've"
                    | "i\u{2019}m"
                    | "i\u{2019}ve"
                    | "i\u{2019}d"
                    | "i\u{2019}ll"
                    | "we\u{2019}re"
                    | "we\u{2019}ve"
            )
        })
}

/// Closed-class check for 2nd-person assistant-authored discourse attribution (`"you gave"`,
/// `"you recommended"`, `"you suggested"`), where gold evidence lives in `field == 1`.
pub(super) fn has_second_person_assistant_cue(q_text: &str) -> bool {
    let ql = q_text.to_ascii_lowercase();
    [
        "you gave",
        "you give",
        "you recommended",
        "you recommend",
        "you suggested",
        "you suggest",
        "you provided",
        "you provide",
        "you listed",
        "you mentioned",
        "you created",
        "you wrote",
        "you shared",
        "you explained",
        "you told me",
        "your recommendation",
        "your suggestion",
        "your response",
        "your previous",
    ]
    .iter()
    .any(|p| ql.contains(p))
}

/// Closed-class check for multi-session aggregation, counting, collective, or comparative queries.
pub(in crate::retrieval) fn is_vcg_slate_eligible_query(
    q_text: &str,
    multi_hop: bool,
    how_many: bool,
) -> bool {
    if multi_hop || how_many {
        return true;
    }
    let ql = q_text.trim().to_ascii_lowercase();
    ql.starts_with("how many ")
        || ql.contains(" how many ")
        || ql.starts_with("how much ")
        || ql.contains(" how much ")
        || ql.contains("in total")
        || ql.contains("total ")
        || ql.contains("combined")
        || ql.contains("average ")
        || ql.contains("altogether")
        || ql.starts_with("list all ")
        || ql.contains("contradict")
        || ql.contains("inconsisten")
}

/// Extract up to 8 focal query aspects with their corpus Shannon IC in `Q16.16`.
pub(super) fn extract_focal_aspects(ix: &Index, q_text: &str) -> Vec<FocalAspect> {
    let ns_u32 = (ix.session_turns.len() as u32).max(1);
    let max_df = ((ns_u32 * 3) / 4).max(4);
    let mut out: Vec<FocalAspect> = Vec::new();
    let mut seen_stems: BTreeSet<String> = BTreeSet::new();

    for tok in raw_tokens(q_text) {
        let wl = tok.to_ascii_lowercase();
        if wl.len() < 3 || !is_content(&wl) || is_focal_framing_word(&wl) {
            continue;
        }
        let st = stem(&wl);
        if !seen_stems.insert(st.clone()) {
            continue;
        }
        let st_key = stem_term(&st);
        let mut ids: Vec<u32> = Vec::new();
        let mut min_df = u32::MAX;
        for key in [wl.as_str(), st.as_str(), st_key.as_str()] {
            if let Some(id) = ix.vocab.get(key) {
                let df = ix.s_stats.df.get(&id).copied().unwrap_or(0);
                if df > 0 && df <= max_df {
                    if !ids.contains(&id) {
                        ids.push(id);
                    }
                    if df < min_df {
                        min_df = df;
                    }
                }
            }
        }
        let ic = if min_df < u32::MAX {
            (aspect_ic_q16(min_df, ns_u32) as i64).max(Q16_ONE >> 2)
        } else {
            // Unseen hypernym class word in query (e.g. "plants" when corpus only names "peace lily", "basil"!)
            Q16_ONE.saturating_mul(2)
        };
        out.push(FocalAspect {
            word: wl,
            stem_word: st,
            vocab_ids: ids,
            ic_q16: ic,
        });
        if out.len() >= 8 {
            break;
        }
    }
    out
}

/// Check whether corpus token `u_name` is a specific WordNet taxonomic hyponym of focal word `f`.
pub(super) fn is_taxonomic_hyponym_of(u_name: &str, f: &FocalAspect) -> bool {
    if u_name.len() < 4 || u_name.starts_with('\u{1}') || f.word.len() < 4 {
        return false;
    }
    if crate::wordnet::heyting_implication_ic_q16(u_name, &f.word) >= 54
        || crate::wordnet::heyting_implication_ic_q16(u_name, &f.stem_word) >= 54
    {
        return true;
    }
    crate::wordnet::upward_hypernyms(u_name, 6)
        .iter()
        .any(|&hyp| {
            hyp == f.word
                || hyp == f.stem_word
                || hyp
                    .split('_')
                    .any(|part| part == f.word || part == f.stem_word || stem(part) == f.stem_word)
        })
        || crate::wordnet::gloss_tokens_of(u_name)
            .iter()
            .take(8)
            .any(|&gt| gt == f.word || gt == f.stem_word)
}

/// Evaluate the combinatorial social welfare $W(S)$ of a 5-session slate in `Q16.16`.
pub(super) fn compute_slate_welfare_q16(
    profiles: &[SessionVcgProfile],
    slate_indices: &[usize],
    n_aspects: usize,
) -> i64 {
    let mut welfare: i64 = 0;

    // 1. Submodular maximum coverage over focal query aspects.
    for a in 0..n_aspects {
        let mut best_a: i64 = 0;
        for &pi in slate_indices {
            if let Some(p) = profiles.get(pi)
                && let Some(&g) = p.aspect_gain_q16.get(a)
                && g > best_a
            {
                best_a = g;
            }
        }
        welfare = welfare.saturating_add(best_a);
    }

    // 2. Multi-instance additive coverage strictly over distinct focal/hyponym token IDs
    //    witnessed inside 1SG user turns (zero verbosity bonus for unrelated content words!),
    //    plus diminishing-returns 2nd..5th episode coverage on the queried focal class.
    let mut distinct_instances: BTreeSet<u32> = BTreeSet::new();
    let mut aspect_1sg_witness_count = vec![0u32; n_aspects];
    for &pi in slate_indices {
        let Some(p) = profiles.get(pi) else {
            continue;
        };
        welfare = welfare.saturating_add(p.intrinsic_q16);
        if p.has_user_1sg_focal {
            for &inst in &p.user_instance_ids {
                distinct_instances.insert(inst);
            }
            for (a, &g) in p.aspect_gain_q16.iter().enumerate() {
                if g >= Q16_ONE {
                    aspect_1sg_witness_count[a] = aspect_1sg_witness_count[a].saturating_add(1);
                }
            }
        }
    }
    let inst_bonus =
        (distinct_instances.len().min(10) as i64).saturating_mul(INSTANCE_DIVERSITY_Q16 >> 1);
    welfare = welfare.saturating_add(inst_bonus);

    for &cnt in &aspect_1sg_witness_count {
        if cnt >= 2 {
            let extra = (cnt.min(5).saturating_sub(1)) as i64;
            welfare = welfare.saturating_add(extra.saturating_mul(INSTANCE_DIVERSITY_Q16));
        }
    }

    welfare
}
