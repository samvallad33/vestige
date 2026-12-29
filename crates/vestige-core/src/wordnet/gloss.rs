use super::{
    AllPosGlossTable, DATA_ADJ, DATA_ADV, DATA_NOUN, DATA_VERB, DerivationalTable, HashMap,
    OnceLock, norm_noun, push_unique, slice_of, table,
};

pub(super) fn all_pos_gloss_table() -> &'static AllPosGlossTable {
    static T: OnceLock<AllPosGlossTable> = OnceLock::new();
    T.get_or_init(|| {
        let mut out = AllPosGlossTable::default();
        let mut raw_pairs: Vec<(Vec<String>, Vec<String>)> = Vec::new();
        let mut gloss_df: HashMap<String, u32> = HashMap::new();
        for data in [DATA_VERB, DATA_ADJ, DATA_ADV] {
            for line in data.lines() {
                if !line.as_bytes().first().is_some_and(u8::is_ascii_digit) {
                    continue;
                }
                let (head, gloss_full) = line.split_once(" | ").unwrap_or((line, ""));
                let def_only = gloss_full.split(';').next().unwrap_or(gloss_full);
                let f: Vec<&str> = head.split_ascii_whitespace().collect();
                let Some(w_cnt) = f.get(3).and_then(|s| usize::from_str_radix(s, 16).ok()) else {
                    continue;
                };
                let mut lems: Vec<String> = Vec::new();
                for i in 0..w_cnt {
                    let Some(raw) = f.get(4 + 2 * i) else { break };
                    let clean = raw.split('(').next().unwrap_or(raw).to_ascii_lowercase();
                    if clean.len() >= 4
                        && !clean.contains('_')
                        && clean.bytes().all(|b| b.is_ascii_alphabetic())
                    {
                        lems.push(clean);
                    }
                }
                if lems.is_empty() {
                    continue;
                }
                let mut gtoks: Vec<String> = Vec::new();
                for tok in def_only.split(|c: char| !c.is_ascii_alphabetic()) {
                    let w = tok.to_ascii_lowercase();
                    if w.len() >= 4 && !gtoks.contains(&w) {
                        *gloss_df.entry(w.clone()).or_insert(0) += 1;
                        gtoks.push(w);
                    }
                }
                if !gtoks.is_empty() {
                    raw_pairs.push((lems, gtoks));
                }
            }
        }
        for (lems, gtoks) in raw_pairs {
            let rare_g: Vec<String> = gtoks
                .into_iter()
                .filter(|g| matches!(gloss_df.get(g).copied().unwrap_or(0), 2..=90))
                .take(6)
                .collect();
            if rare_g.is_empty() {
                continue;
            }
            for lem in &lems {
                let entry = out.lemma_to_gloss.entry(lem.clone()).or_default();
                for g in &rare_g {
                    if g != lem && entry.len() < 8 {
                        push_unique(entry, g.clone());
                    }
                }
            }
            for g in &rare_g {
                let rev = out.gloss_to_lemmas.entry(g.clone()).or_default();
                for lem in &lems {
                    if lem != g && rev.len() < 8 {
                        push_unique(rev, lem.clone());
                    }
                }
            }
        }
        out
    })
}

/// Forward + reverse WordNet 3.1 `verb` / `adj` / `adv` gloss concept neighbors (`C-EGOR`).
pub fn all_pos_gloss_concepts(word: &str, max_out: usize) -> Vec<String> {
    if word.len() < 4 || max_out == 0 {
        return Vec::new();
    }
    let tbl = all_pos_gloss_table();
    let mut out: Vec<String> = Vec::new();
    for src in [tbl.lemma_to_gloss.get(word), tbl.gloss_to_lemmas.get(word)]
        .into_iter()
        .flatten()
    {
        for item in src {
            if !out.contains(item) {
                out.push(item.clone());
                if out.len() >= max_out {
                    return out;
                }
            }
        }
    }
    out
}

pub(super) fn pos_tag_byte(pos: &str) -> Option<u8> {
    match pos {
        "n" => Some(b'n'),
        "v" => Some(b'v'),
        "a" | "s" => Some(b'a'),
        "r" => Some(b'r'),
        _ => None,
    }
}

fn derivational_table_slot() -> &'static OnceLock<DerivationalTable> {
    static T: OnceLock<DerivationalTable> = OnceLock::new();
    &T
}

pub(super) fn derivational_table() -> &'static DerivationalTable {
    derivational_table_slot().get_or_init(|| {
        let mut syn_lemmas: HashMap<(u8, u32), Vec<String>> = HashMap::new();
        let mut raw_edges: Vec<((u8, u32), (u8, u32))> = Vec::new();
        for (pos_byte, data) in [
            (b'n', DATA_NOUN),
            (b'v', DATA_VERB),
            (b'a', DATA_ADJ),
            (b'r', DATA_ADV),
        ] {
            for line in data.lines() {
                if !line.as_bytes().first().is_some_and(u8::is_ascii_digit) {
                    continue;
                }
                let head = line.split_once(" | ").map_or(line, |(h, _)| h);
                let f: Vec<&str> = head.split_ascii_whitespace().collect();
                let Some(own) = f.first().and_then(|s| s.parse::<u32>().ok()) else {
                    continue;
                };
                let Some(w_cnt) = f.get(3).and_then(|s| usize::from_str_radix(s, 16).ok()) else {
                    continue;
                };
                let mut lems = Vec::new();
                for i in 0..w_cnt {
                    let Some(raw) = f.get(4 + 2 * i) else { break };
                    let clean = raw.split('(').next().unwrap_or(raw).to_ascii_lowercase();
                    if clean.len() >= 3
                        && !clean.contains('_')
                        && clean.bytes().all(|b| b.is_ascii_alphabetic())
                    {
                        push_unique(&mut lems, clean);
                    }
                }
                if lems.is_empty() {
                    continue;
                }
                syn_lemmas.insert((pos_byte, own), lems);
                let p_at = 4 + 2 * w_cnt;
                let Some(p_cnt) = f.get(p_at).and_then(|s| s.parse::<usize>().ok()) else {
                    continue;
                };
                for k in 0..p_cnt {
                    let b = p_at + 1 + 4 * k;
                    let (Some(&sym), Some(off), Some(&pos)) =
                        (f.get(b), f.get(b + 1), f.get(b + 2))
                    else {
                        break;
                    };
                    if sym == "+"
                        && let Some(tpos) = pos_tag_byte(pos)
                        && let Ok(o) = off.parse::<u32>()
                    {
                        raw_edges.push(((pos_byte, own), (tpos, o)));
                    }
                }
            }
        }
        let mut out = DerivationalTable::default();
        for (src_key, dst_key) in raw_edges {
            let (Some(src_lems), Some(dst_lems)) =
                (syn_lemmas.get(&src_key), syn_lemmas.get(&dst_key))
            else {
                continue;
            };
            for a in src_lems {
                let entry = out.links.entry(a.clone()).or_default();
                for b in dst_lems {
                    if a != b && entry.len() < 8 {
                        push_unique(entry, b.clone());
                    }
                }
            }
            for b in dst_lems {
                let entry = out.links.entry(b.clone()).or_default();
                for a in src_lems {
                    if a != b && entry.len() < 8 {
                        push_unique(entry, a.clone());
                    }
                }
            }
        }
        out
    })
}

fn derivational_lookup(tbl: &DerivationalTable, word: &str, max_out: usize) -> Vec<String> {
    const INFLECT: &[(&str, &str)] = &[
        ("ing", ""),
        ("ing", "e"),
        ("ed", ""),
        ("ed", "e"),
        ("ies", "y"),
        ("es", ""),
        ("s", ""),
    ];
    let lower = word.to_ascii_lowercase();
    if !lower.bytes().all(|b| b.is_ascii_alphabetic()) {
        return Vec::new();
    }
    let mut keys: Vec<String> = Vec::new();
    if tbl.links.contains_key(&lower) {
        keys.push(lower.clone());
    }
    for &(suf, rep) in INFLECT {
        if let Some(base) = lower.strip_suffix(suf)
            && base.len() >= 3
        {
            let cand = format!("{base}{rep}");
            if tbl.links.contains_key(&cand) && !keys.contains(&cand) {
                keys.push(cand);
            }
        }
    }
    let mut out = Vec::new();
    for key in keys {
        if let Some(relatives) = tbl.links.get(&key) {
            for rel in relatives {
                if rel != &lower && !out.contains(rel) {
                    out.push(rel.clone());
                    if out.len() >= max_out {
                        return out;
                    }
                }
            }
        }
    }
    out
}

/// Additive 4-POS WordNet 3.1 `+` derivational morphology relatives (`distribute` <-> `distribution`,
/// `migrate` <-> `migration`, `authenticate` <-> `authentication`), leaving noun `table()` untouched.
pub fn derivational_relatives(word: &str, max_out: usize) -> Vec<String> {
    if word.len() < 3 || max_out == 0 {
        return Vec::new();
    }
    derivational_lookup(derivational_table(), word, max_out)
}

/// Non-blocking variant of [`derivational_relatives`]: returns `None` if the 4-POS table is still cold.
#[must_use]
pub fn derivational_relatives_if_ready(word: &str, max_out: usize) -> Option<Vec<String>> {
    if word.len() < 3 || max_out == 0 {
        return Some(Vec::new());
    }
    derivational_table_slot()
        .get()
        .map(|tbl| derivational_lookup(tbl, word, max_out))
}

/// Official WordNet 3.1 `data.noun` synset offsets for computing / programming taxonomy:
/// `06138021` (`computer_science`), `03086983` (`computer`), `06578068` (`software`),
/// `06911128` (`programming_language`), `05736438` (`data_structure`),
/// `06521201` (`computer_file`), `06597067` (`command`).
pub(super) const COMPUTING_DOMAIN_ROOTS: &[u32] = &[
    6_138_021, 3_086_983, 6_578_068, 6_911_128, 5_736_438, 6_521_201, 6_597_067,
];

/// True when any noun sense of `word` (or its morphological base) sits inside WordNet 3.1's
/// computing/programming taxonomy via hypernym (`@`/`@i`) or topic-domain (`;c`) pointers.
#[must_use]
pub fn is_computing_lexicon_term(word: &str) -> bool {
    let key = word.to_ascii_lowercase();
    let t = table();
    let Some(base) = norm_noun(&key, &t.senses) else {
        return false;
    };
    let Some(seeds) = t.senses.get(&base) else {
        return false;
    };
    let mut visited: Vec<u32> = seeds.clone();
    let mut frontier: Vec<u32> = seeds.clone();
    for _ in 0..=8 {
        for &s in &frontier {
            if COMPUTING_DOMAIN_ROOTS.contains(&s) {
                return true;
            }
            for &td in slice_of(&t.topic_domains, s) {
                if COMPUTING_DOMAIN_ROOTS.contains(&td) {
                    return true;
                }
            }
        }
        let mut next = Vec::new();
        for &s in &frontier {
            for &p in slice_of(&t.parents, s)
                .iter()
                .chain(slice_of(&t.topic_domains, s))
            {
                if !visited.contains(&p) {
                    visited.push(p);
                    next.push(p);
                }
            }
        }
        if next.is_empty() {
            break;
        }
        frontier = next;
    }
    false
}

/// True when `word` is either an out-of-WordNet proper place name or a capitalized WordNet
/// `noun.location` (`lex_filenum == 15`) without any lowercase non-location common-noun sense
/// or computing-taxonomy membership.
#[must_use]
pub fn is_unambiguous_proper_location(word: &str) -> bool {
    let key = word.to_ascii_lowercase();
    if is_computing_lexicon_term(&key) {
        return false;
    }
    let t = table();
    if !t.senses.contains_key(&key) {
        return true;
    }
    t.proper_locations.contains(&key) && !t.lowercase_non_locations.contains(&key)
}
