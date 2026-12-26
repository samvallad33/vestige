use super::*;

// Canonical byte serialization of the frozen GBDT parameters for cryptographic pinning.

pub(super) fn at1_feat_dump_path() -> Option<&'static str> {
    static PATH: OnceLock<Option<String>> = OnceLock::new();
    PATH.get_or_init(|| {
        std::env::var("VESTIGE_AT1_FEAT_DUMP")
            .ok()
            .filter(|s| !s.trim().is_empty())
    })
    .as_deref()
}

#[inline]
pub(super) fn is_closed_number_word(s: &str) -> bool {
    const S: &[&str] = &[
        "annually", "couple", "daily", "double", "eight", "eighteen", "eighty", "eleven", "few",
        "fifteen", "fifty", "five", "forty", "four", "fourteen", "half", "hundred", "million",
        "monthly", "nine", "nineteen", "ninety", "once", "one", "seven", "seventy", "several",
        "single", "six", "sixteen", "sixty", "ten", "thirteen", "thirty", "thousand", "three",
        "thrice", "triple", "twelve", "twenty", "twice", "two", "weekly", "yearly", "zero",
    ];
    const L: &[&str] = &["seventeen"];
    S.binary_search(&s).is_ok() || L.binary_search(&s).is_ok()
}

#[inline]
pub(super) fn is_closed_duration_unit(s: &str) -> bool {
    const S: &[&str] = &[
        "day", "days", "decade", "decades", "hour", "hours", "minute", "minutes", "month",
        "months", "second", "seconds", "semester", "week", "weeks", "year", "years",
    ];
    const L: &[&str] = &["semesters"];
    S.binary_search(&s).is_ok() || L.binary_search(&s).is_ok()
}

pub(super) const FIRST_PERSON_TOKS: &[&str] = &[
    "i", "i'm", "i've", "i'd", "i'll", "im", "ive", "my", "me", "mine", "myself", "we", "we're",
    "we've", "we'll", "our", "us", "ours",
];

pub(super) const SECOND_PERSON_TOKS: &[&str] = &[
    "you", "your", "yours", "yourself", "you're", "you've", "you'd", "you'll", "youre", "youve",
];

pub(super) fn season_of_month(month: u32) -> &'static str {
    match month {
        3..=5 => "SP",
        6..=8 => "SU",
        9..=11 => "FA",
        _ => "WI",
    }
}

pub(in crate::retrieval) fn build_query_at1_spec(
    ix: &Index,
    plan: &QueryPlan,
    q: &Query,
) -> QueryAt1Spec {
    let mut corpus_speakers: Vec<String> = Vec::new();
    for tr in ix.turns.iter().take(96) {
        let sp = tr.speaker.as_str();
        if !sp.is_empty() && sp != "user" && sp != "assistant" {
            let sl = sp.to_ascii_lowercase();
            if !corpus_speakers.contains(&sl) {
                corpus_speakers.push(sl);
            }
        }
    }
    let has_named_corpus = !corpus_speakers.is_empty();
    let nick_bind = ix.nicks.bindings_in(&q.text);
    let cased_words: Vec<&str> = q.text.split_whitespace().collect();
    let is_surname_collision = |sp_low: &str| -> bool {
        cased_words.windows(2).any(|w2| {
            let first = w2[0].trim_matches(|c: char| !c.is_alphanumeric());
            let second = w2[1].trim_matches(|c: char| !c.is_alphanumeric());
            first.eq_ignore_ascii_case(sp_low)
                && second.len() >= 2
                && second.chars().next().is_some_and(char::is_uppercase)
                && !corpus_speakers
                    .iter()
                    .any(|s| s.eq_ignore_ascii_case(second))
        })
    };

    let mut queried_speakers: Vec<String> = Vec::new();
    let mut conjoined_speakers = false;
    if has_named_corpus {
        for sp in &corpus_speakers {
            let mentioned = c2_query_mentions_speaker(&q.text, sp)
                || nick_bind.values().any(|full| full.eq_ignore_ascii_case(sp));
            if mentioned && !is_surname_collision(sp) {
                if c2_speaker_conjoined(&q.text, sp) {
                    conjoined_speakers = true;
                }
                if !queried_speakers.contains(sp) {
                    queried_speakers.push(sp.clone());
                }
            }
        }
        if queried_speakers.len() >= 2 {
            conjoined_speakers = true;
        }
    }

    let g_cnt = plan.groups.len().min(64);
    let n_turns = (ix.turns.len() as u32).max(1);
    let mut group_ic_q16 = vec![Q16_ONE_I64 as u64; g_cnt];
    for qt in &plan.terms {
        if let Some(g) = qt.group
            && g < g_cnt
        {
            let df = ix.t_own_stats.df.get(&qt.id).copied().unwrap_or(0);
            let ic = shannon_ic_q16(n_turns, df);
            if ic > group_ic_q16[g] {
                group_ic_q16[g] = ic;
            }
        }
    }

    let mut non_sp_mask: u64 = 0;
    let mut wn_bridge_by_group: Vec<(usize, DetHashSet<u32>)> = Vec::new();
    for (gi, g_word) in plan.groups.iter().take(64).enumerate() {
        let is_sp = corpus_speakers
            .iter()
            .any(|sp| sp.eq_ignore_ascii_case(g_word))
            || nick_bind.contains_key(g_word.as_str());
        if !is_sp {
            non_sp_mask |= 1u64 << gi;
            let mut bridge_ids: DetHashSet<u32> = DetHashSet::default();
            for (lem, w_u16) in crate::wordnet::full_lexicon_neighbors(g_word) {
                if w_u16 >= 70 {
                    if let Some(id) = ix.vocab.get(lem) {
                        bridge_ids.insert(id);
                    }
                    if lem.is_ascii() && lem.len() >= 7 {
                        for plen in [3usize, 4] {
                            if let Some(pid) = ix.vocab.get(&lem[..plen]) {
                                let pdf = ix.t_own_stats.df.get(&pid).copied().unwrap_or(0);
                                if (1..=8).contains(&pdf) {
                                    bridge_ids.insert(pid);
                                }
                            }
                        }
                    }
                }
            }
            for (cn_lem, _) in crate::conceptnet::two_hop_neighbors(g_word, 20) {
                if let Some(id) = ix.vocab.get(cn_lem) {
                    bridge_ids.insert(id);
                }
            }
            if (1..=5).contains(&crate::wordnet::senses(g_word).len()) {
                for inst in crate::wordnet::class_to_instances(g_word, 2) {
                    if let Some(id) = ix.vocab.get(inst) {
                        bridge_ids.insert(id);
                    }
                    let st = stem(inst);
                    if let Some(sid) = ix.vocab.get(&stem_term(&st)) {
                        bridge_ids.insert(sid);
                    }
                }
            }
            if g_word.is_ascii() && g_word.len() >= 7 {
                for plen in [3usize, 4] {
                    if let Some(pid) = ix.vocab.get(&g_word[..plen]) {
                        let pdf = ix.t_own_stats.df.get(&pid).copied().unwrap_or(0);
                        if (1..=8).contains(&pdf) {
                            bridge_ids.insert(pid);
                        }
                    }
                }
            }
            if !bridge_ids.is_empty() {
                wn_bridge_by_group.push((gi, bridge_ids));
            }
        }
    }

    let q_toks = raw_tokens(&q.text);
    let slots = wh_slots(&q.text);
    let has_phrase = |a: &str, b: &str| q_toks.windows(2).any(|p| p[0] == a && p[1] == b);

    // Extract WH nominal head ("what/which [kind/type/sort of] [mod] <head>")
    let mut wh_heads: Vec<String> = Vec::new();
    for (idx, tok) in q_toks.iter().enumerate() {
        if matches!(tok.as_str(), "what" | "which") {
            let mut j = idx + 1;
            if j + 1 < q_toks.len()
                && matches!(
                    q_toks[j].as_str(),
                    "kind" | "kinds" | "type" | "types" | "sort" | "sorts"
                )
                && q_toks[j + 1] == "of"
            {
                j += 2;
            }
            for cand in q_toks.iter().skip(j).take(2) {
                if in_closed_set_1(cand.as_str()) {
                    break;
                }
                if !corpus_speakers
                    .iter()
                    .any(|sp| sp.eq_ignore_ascii_case(cand))
                    && is_content(cand)
                {
                    wh_heads.push(cand.clone());
                }
            }
        }
    }

    let mut loc_kind = if (slots & WH_PLACE) != 0 {
        LocKind::AnyPlace
    } else {
        LocKind::None
    };
    let mut geo_class_vocab_ids: DetHashSet<u32> = DetHashSet::default();
    for h in &wh_heads {
        if !crate::geonames::geo_class_instances(h).is_empty() {
            loc_kind = match h.as_str() {
                "country" | "countries" | "nation" | "nations" | "homeland" => LocKind::Country,
                "state" | "states" | "province" | "provinces" | "region" | "regions" => {
                    LocKind::State
                }
                _ => LocKind::City,
            };
            for inst in crate::geonames::geo_class_instances(h) {
                if let Some(id) = ix.vocab.get(inst) {
                    geo_class_vocab_ids.insert(id);
                }
            }
        }
    }

    let time_when = (slots & WH_TIME) != 0
        || wh_heads.iter().any(|h| {
            matches!(
                h.as_str(),
                "date" | "day" | "month" | "year" | "time" | "season" | "weekend"
            )
        });
    let is_how_long = has_phrase("how", "long");
    let num_kind = if is_how_long {
        NumKind::HowLongDuration
    } else if (slots & WH_QTY) != 0
        || has_phrase("how", "old")
        || has_phrase("what", "age")
        || has_phrase("how", "far")
    {
        NumKind::QtyOrFreq
    } else {
        NumKind::None
    };
    let hum_who = (slots & WH_PERSON) != 0;

    let mut enty_vocab_ids: DetHashSet<u32> = DetHashSet::default();
    let mut enty_head_nouns: Vec<String> = Vec::new();
    if loc_kind == LocKind::None && !time_when && num_kind == NumKind::None && !hum_who {
        for h in &wh_heads {
            if h.len() >= 3 && !crate::wordnet::senses(h).is_empty() {
                enty_head_nouns.push(h.clone());
                for inst in crate::wordnet::class_to_instances(h, 2) {
                    if let Some(id) = ix.vocab.get(inst) {
                        enty_vocab_ids.insert(id);
                    }
                }
                for (nbr, w_u16) in crate::wordnet::full_lexicon_neighbors(h) {
                    if w_u16 >= 72
                        && let Some(id) = ix.vocab.get(nbr)
                    {
                        enty_vocab_ids.insert(id);
                    }
                }
            }
        }
    }

    let mut q_years: Vec<i32> = Vec::new();
    let mut q_months: Vec<u32> = Vec::new();
    let mut q_seasons: Vec<&'static str> = Vec::new();
    for (i, tok) in q_toks.iter().enumerate() {
        if tok.len() == 4
            && tok.bytes().all(|b| b.is_ascii_digit())
            && let Ok(y) = tok.parse::<i32>()
            && (1900..=2099).contains(&y)
            && !q_years.contains(&y)
        {
            q_years.push(y);
        }
        if let Some((m, ambig)) = month_index(tok) {
            let prev = i.checked_sub(1).map(|k| q_toks[k].as_str()).unwrap_or("");
            let valid_m = !ambig
                || matches!(
                    prev,
                    "in" | "on"
                        | "of"
                        | "during"
                        | "since"
                        | "before"
                        | "after"
                        | "early"
                        | "late"
                        | "mid"
                        | "last"
                        | "this"
                )
                || q_toks
                    .get(i + 1)
                    .is_some_and(|nx| nx.bytes().all(|b| b.is_ascii_digit()));
            if valid_m && !q_months.contains(&m) {
                q_months.push(m);
            }
        }
        let sc_opt = match tok.as_str() {
            "summer" => Some(("SU", false)),
            "winter" => Some(("WI", false)),
            "autumn" => Some(("FA", false)),
            "spring" => Some(("SP", true)),
            "fall" => Some(("FA", true)),
            _ => None,
        };
        if let Some((sc, ambig_s)) = sc_opt {
            let prev = i.checked_sub(1).map(|k| q_toks[k].as_str()).unwrap_or("");
            let prev2 = i.checked_sub(2).map(|k| q_toks[k].as_str()).unwrap_or("");
            if (!ambig_s
                || matches!(
                    prev,
                    "in" | "during" | "last" | "this" | "every" | "early" | "late"
                )
                || (prev == "the" && matches!(prev2, "in" | "during")))
                && !q_seasons.contains(&sc)
            {
                q_seasons.push(sc);
            }
        }
    }
    let has_bound_temp_prep = q_toks.iter().any(|w| {
        matches!(
            w.as_str(),
            "before" | "after" | "since" | "until" | "prior" | "between"
        )
    });
    let past_override = q_toks.iter().any(|w| {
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
        )
    }) || has_phrase("used", "to");

    let mut q_entity_ids: DetHashSet<u32> = DetHashSet::default();
    for w in &q_toks {
        if let Some(eid) = ix.vocab.get(&format!("\u{1}ent:{w}")) {
            q_entity_ids.insert(eid);
        }
        if let Some(id) = ix.vocab.get(w) {
            q_entity_ids.insert(id);
        }
    }

    QueryAt1Spec {
        has_named_corpus,
        queried_speakers,
        conjoined_speakers,
        non_sp_mask,
        non_sp_cnt: non_sp_mask.count_ones(),
        group_ic_q16,
        wn_bridge_by_group,
        loc_kind,
        time_when: time_when && !is_how_long,
        num_kind,
        hum_who,
        enty_vocab_ids,
        enty_head_nouns,
        geo_class_vocab_ids,
        q_years,
        q_months,
        q_seasons,
        has_bound_temp_prep,
        past_override,
        q_entity_ids,
    }
}
