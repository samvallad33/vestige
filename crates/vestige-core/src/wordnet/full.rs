use super::{
    DATA_ADJ, DATA_ADV, DATA_NOUN, DATA_VERB, FullLexicon, HashMap, Mutex, OnceLock, push_unique,
    slice_of, table,
};

#[inline]
pub(super) fn pos_code(pos: &str) -> Option<u32> {
    match pos {
        "n" => Some(0),
        "v" => Some(1),
        "a" | "s" => Some(2),
        "r" => Some(3),
        _ => None,
    }
}

#[inline]
pub(super) const fn syn_key(pos_id: u32, offset: u32) -> u32 {
    (pos_id << 28) | (offset & 0x0FFF_FFFF)
}

pub(super) fn parse_full_wordnet() -> FullLexicon {
    let mut lex = FullLexicon::default();
    for (src_pos, data) in [(0, DATA_NOUN), (1, DATA_VERB), (2, DATA_ADJ), (3, DATA_ADV)] {
        for line in data.lines() {
            if !line.as_bytes().first().is_some_and(u8::is_ascii_digit) {
                continue;
            }
            let head = line.split(" | ").next().unwrap_or(line);
            let f: Vec<&str> = head.split_ascii_whitespace().collect();
            let Some(off) = f.first().and_then(|s| s.parse::<u32>().ok()) else {
                continue;
            };
            let Some(w_cnt) = f.get(3).and_then(|s| usize::from_str_radix(s, 16).ok()) else {
                continue;
            };
            let p_at = 4 + 2 * w_cnt;
            let Some(p_cnt) = f.get(p_at).and_then(|s| s.parse::<usize>().ok()) else {
                continue;
            };
            let own = syn_key(src_pos, off);

            for i in 0..w_cnt {
                let Some(raw_lemma) = f.get(4 + 2 * i) else {
                    break;
                };
                let cleaned = raw_lemma.split('(').next().unwrap_or(raw_lemma);
                if cleaned.contains('_') {
                    let parts: Vec<String> = cleaned
                        .split('_')
                        .map(|p| p.trim_matches('.').to_ascii_lowercase())
                        .filter(|p| p.len() >= 3 && p.bytes().all(|b| b.is_ascii_alphabetic()))
                        .collect();
                    if (2..=4).contains(&parts.len()) {
                        let lem_vec = lex.lemmas.entry(own).or_default();
                        for part in parts {
                            push_unique(lem_vec, part);
                        }
                    }
                    continue;
                }
                let key = cleaned.to_ascii_lowercase();
                if key.len() >= 2 && key.bytes().all(|b| b.is_ascii_alphabetic() || b == b'-') {
                    push_unique(lex.senses.entry(key.clone()).or_default(), own);
                    push_unique(lex.lemmas.entry(own).or_default(), key);
                }
            }

            for k in 0..p_cnt {
                let b = p_at + 1 + 4 * k;
                let (Some(&sym), Some(&t_off_s), Some(&t_pos_s)) =
                    (f.get(b), f.get(b + 1), f.get(b + 2))
                else {
                    break;
                };
                let (Some(t_pos), Ok(t_off)) = (pos_code(t_pos_s), t_off_s.parse::<u32>()) else {
                    continue;
                };
                let dst = syn_key(t_pos, t_off);
                let rel_w: Option<u16> = match sym {
                    "+" | "\\" => Some(95),
                    "&" | "=" | "@i" | "~i" => Some(85),
                    "@" | "~" | "*" | ">" => Some(72),
                    "#p" | "#m" | "%p" | "%m" => Some(62),
                    _ => None,
                };
                if let Some(w) = rel_w {
                    let e = lex.edges.entry(own).or_default();
                    if !e.iter().any(|&(d, _)| d == dst) {
                        e.push((dst, w));
                    }
                    if matches!(sym, "+" | "\\" | "&" | "=") {
                        let rev = lex.edges.entry(dst).or_default();
                        if !rev.iter().any(|&(d, _)| d == own) {
                            rev.push((own, w));
                        }
                    }
                    if matches!(sym, "~" | "~i" | "%p" | "%m") {
                        push_unique(lex.down_children.entry(own).or_default(), dst);
                    } else if matches!(sym, "@" | "@i") {
                        push_unique(lex.down_children.entry(dst).or_default(), own);
                    }
                }
            }
        }
    }
    lex
}

fn full_table_slot() -> &'static OnceLock<FullLexicon> {
    static FULL: OnceLock<FullLexicon> = OnceLock::new();
    &FULL
}

/// Returns `true` once the 4-POS WordNet 3.1 full lexicon has finished initializing.
#[must_use]
pub fn is_full_lexicon_ready() -> bool {
    full_table_slot().get().is_some()
}

pub(super) fn full_table() -> &'static FullLexicon {
    full_table_slot().get_or_init(parse_full_wordnet)
}

pub(super) const FULL_MORPH_DETACH: &[(&str, &str)] = &[
    ("ies", "y"),
    ("ied", "y"),
    ("ves", "f"),
    ("ches", "ch"),
    ("shes", "sh"),
    ("sses", "ss"),
    ("xes", "x"),
    ("zes", "z"),
    ("ing", ""),
    ("ing", "e"),
    ("ed", ""),
    ("ed", "e"),
    ("er", ""),
    ("est", ""),
    ("ly", ""),
    ("es", ""),
    ("s", ""),
];

pub(super) fn full_senses_of<'a>(lex: &'a FullLexicon, word: &str) -> &'a [u32] {
    if let Some(v) = lex.senses.get(word) {
        return v;
    }
    for &(suf, rep) in FULL_MORPH_DETACH {
        if let Some(base) = word.strip_suffix(suf)
            && base.len() >= 3
            && let Some(v) = lex.senses.get(&format!("{base}{rep}"))
        {
            return v;
        }
    }
    &[]
}

pub(super) fn bump_score(
    scores: &mut HashMap<&'static str, u16>,
    cand: &'static str,
    key: &str,
    w: u16,
) {
    if cand != key {
        let entry = scores.entry(cand).or_insert(0);
        *entry = (*entry).max(w);
    }
}

pub(super) type FullNbrCache = Mutex<HashMap<String, Vec<(&'static str, u16)>>>;

/// Full-WordNet 3.1 (noun + verb + adj + adv) 1-hop relational neighbors `(lemma, weight_u16)`.
pub fn full_lexicon_neighbors(word: &str) -> Vec<(&'static str, u16)> {
    static CACHE: OnceLock<FullNbrCache> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = word.to_ascii_lowercase();
    if let Ok(guard) = cache.lock()
        && let Some(hit) = guard.get(&key)
    {
        return hit.clone();
    }
    let lex = full_table();
    let noun_tbl = table();
    let mut scores: HashMap<&'static str, u16> = HashMap::new();
    let ss: &[u32] = full_senses_of(lex, &key);

    for &s in ss.iter().take(6) {
        for l in slice_of(&lex.lemmas, s) {
            bump_score(&mut scores, l.as_str(), &key, 100);
        }
        for &(dst, w) in slice_of(&lex.edges, s) {
            for l in slice_of(&lex.lemmas, dst) {
                bump_score(&mut scores, l.as_str(), &key, w);
            }
        }
    }

    if let Some(inst_syns) = noun_tbl.instance_surnames.get(&key) {
        for &isyn in inst_syns {
            for g in slice_of(&noun_tbl.gloss_lemmas, isyn) {
                bump_score(&mut scores, g.as_str(), &key, 90);
            }
            for &par in slice_of(&noun_tbl.parents, isyn) {
                for pl in slice_of(&noun_tbl.lemmas, par) {
                    bump_score(&mut scores, pl.as_str(), &key, 95);
                }
                for g in slice_of(&noun_tbl.gloss_lemmas, par) {
                    bump_score(&mut scores, g.as_str(), &key, 80);
                }
                for &sib in slice_of(&noun_tbl.children, par).iter().take(40) {
                    for sl in slice_of(&noun_tbl.lemmas, sib) {
                        bump_score(&mut scores, sl.as_str(), &key, 78);
                    }
                    for ph in slice_of(&noun_tbl.phrases, sib) {
                        if let Some(last) = ph.split_ascii_whitespace().last()
                            && last.len() >= 4
                        {
                            bump_score(&mut scores, last, &key, 78);
                        }
                    }
                }
            }
        }
    }
    let mut out: Vec<(&'static str, u16)> = scores.into_iter().collect();
    out.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    if let Ok(mut guard) = cache.lock() {
        guard.insert(key, out.clone());
    }
    out
}
