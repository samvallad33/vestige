use super::*;

pub(in crate::retrieval) fn matched_words(plan: &QueryPlan, mask: u64) -> Vec<String> {
    plan.groups
        .iter()
        .enumerate()
        .filter(|(g, _)| *g < 64 && mask & (1 << g) != 0)
        .map(|(_, w)| w.clone())
        .collect()
}

/// Step 9A: byte-level Damerau-Levenshtein distance exactly 1 (one edit or one adjacent swap).
pub(crate) fn damerau_lev_1(a: &[u8], b: &[u8]) -> bool {
    let la = a.len();
    let lb = b.len();
    if la.abs_diff(lb) > 1 {
        return false;
    }
    if la == lb {
        let mut diffs = Vec::with_capacity(3);
        for i in 0..la {
            if a[i] != b[i] {
                diffs.push(i);
                if diffs.len() > 2 {
                    return false;
                }
            }
        }
        return match diffs.len() {
            1 => true,
            2 => {
                let (i, j) = (diffs[0], diffs[1]);
                j == i + 1 && a[i] == b[j] && a[j] == b[i]
            }
            _ => false,
        };
    }
    let (short, long) = if la < lb { (a, b) } else { (b, a) };
    let mut i = 0;
    let mut j = 0;
    let mut skipped = false;
    while i < short.len() && j < long.len() {
        if short[i] == long[j] {
            i += 1;
            j += 1;
        } else if !skipped {
            skipped = true;
            j += 1;
        } else {
            return false;
        }
    }
    true
}

/// Step 9A: lowercase vocab word within Damerau-Levenshtein 1 of a zero-DF query word (len >= 6, same first byte).
pub(crate) fn find_unique_typo_fallback(vocab_names: &[String], w: &str) -> Option<u32> {
    let wb = w.as_bytes();
    if wb.len() < 6 || !wb.iter().all(|b| b.is_ascii_lowercase()) {
        return None;
    }
    let first = wb[0];
    let allow_edit1 = crate::wordnet::senses(w).is_empty();
    let mut found: Option<(u32, String)> = None;
    for (id, cand) in vocab_names.iter().enumerate() {
        let cb = cand.as_bytes();
        if cb.is_empty() || cb[0] != first || cb.starts_with(b"\x01") {
            continue;
        }
        if !cb.iter().all(|b| b.is_ascii_lowercase()) {
            continue;
        }
        let is_adj_swap = allow_edit1
            && cb.len() == wb.len()
            && damerau_lev_1(wb, cb)
            && wb.iter().zip(cb).filter(|(x, y)| x != y).count() == 2;
        let is_bounded_typo =
            allow_edit1 && wb.len() >= 8 && cb.len() >= 8 && damerau_lev_1(wb, cb);
        if is_adj_swap || is_bounded_typo {
            let cst = stem(cand);
            if let Some((_, ref prev_st)) = found {
                if *prev_st != cst {
                    return None;
                }
            } else {
                found = Some((id as u32, cst));
            }
        }
    }
    if let Some((id, _)) = found {
        return Some(id);
    }
    // Step 9B: Unique orthographic prefix-abbreviation fallback (`"educaton"`/`"education"` -> `"edu"`, `"psychology"` -> `"psych"`, `"department"` -> `"dept"`).
    let mut abbrev_found: Option<u32> = None;
    for (id, cand) in vocab_names.iter().enumerate() {
        let cb = cand.as_bytes();
        if !(3..=5).contains(&cb.len())
            || cb[0] != first
            || cb.starts_with(b"\x01")
            || !cb.iter().all(|b| b.is_ascii_lowercase())
        {
            continue;
        }
        if !w.starts_with(cand.as_str()) || !is_content(cand) {
            continue;
        }
        if !crate::wordnet::senses(cand).is_empty() {
            continue;
        }
        if abbrev_found.is_some() {
            return None;
        }
        abbrev_found = Some(id as u32);
    }
    abbrev_found
}

/// Step 9A wiring in plan_query: casing-stratified Damerau-Levenshtein-1 typo snap (`len >= 4` TitleCase speaker names like `"Andew" -> "Andrew"`, plus `len >= 6` lowercase OOV words / unique prefix-abbreviations / `>= 8x` DF-dominant neighbours at `weight: 0.85, exact_hit: true`).
pub(in crate::retrieval) fn step9_push_typo_fallback(
    ix: &Index,
    tok_meta: (&str, &str, bool, bool, usize),
    groups: &mut [String],
    terms: &mut Vec<QTerm>,
    group_of: &mut DetHashMap<u32, usize>,
    focal_ids: &mut DetHashSet<u32>,
) {
    let (w, st, has_nick, is_cap_in_query, g) = tok_meta;
    if has_nick || ix.vocab.get(w).is_some() || ix.vocab.get(&stem_term(st)).is_some() {
        return;
    }
    // 1. Casing-stratified speaker snap (`len >= 4`, TitleCase in query, e.g. `"Andew"` -> `"Andrew"`):
    if is_cap_in_query && w.len() >= 4 && w.is_ascii() {
        let wb = w.as_bytes();
        let mut sp_cands: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
        for t in ix.turns.iter().take(128) {
            let sp = t.speaker.trim();
            if sp.len() >= 4
                && !sp.eq_ignore_ascii_case("user")
                && !sp.eq_ignore_ascii_case("assistant")
            {
                let sp_low = sp.to_ascii_lowercase();
                if sp_low.is_ascii() && damerau_lev_1(wb, sp_low.as_bytes()) {
                    sp_cands.insert(sp_low);
                }
            }
        }
        if sp_cands.len() == 1
            && let Some(sp_low) = sp_cands.into_iter().next()
            && let Some(sp_id) = ix.vocab.get(&sp_low)
        {
            if let Some(slot) = groups.get_mut(g) {
                *slot = sp_low.clone();
            }
            terms.push(QTerm {
                id: sp_id,
                weight: 0.90,
                group: Some(g),
                exact_hit: true,
            });
            group_of.insert(sp_id, g);
            focal_ids.insert(sp_id);
            if let Some(cs_id) = ix.vocab.get(&stem_term(&stem(&sp_low))) {
                terms.push(QTerm {
                    id: cs_id,
                    weight: 0.72,
                    group: Some(g),
                    exact_hit: true,
                });
                group_of.insert(cs_id, g);
            }
            return;
        }
    }

    // 2. Lowercase `len >= 6` unique DL-1 / prefix-abbrev OR `>= 8x` DF-dominant DL-1 snap:
    let typo_opt = find_unique_typo_fallback(&ix.vocab.names, w).or_else(|| {
        let wb = w.as_bytes();
        if wb.len() < 8 || !wb.iter().all(|b| b.is_ascii_lowercase()) {
            return None;
        }
        if !crate::wordnet::senses(w).is_empty() {
            return None;
        }
        let first = wb[0];
        let mut cands: Vec<(u32, u32)> = Vec::new();
        for (id, cand) in ix.vocab.names.iter().enumerate() {
            let cb = cand.as_bytes();
            if cb.is_empty()
                || cb[0] != first
                || cb.starts_with(b"\x01")
                || !cb.iter().all(|b| b.is_ascii_lowercase())
            {
                continue;
            }
            if damerau_lev_1(wb, cb) {
                let df = ix.t_own_stats.df.get(&(id as u32)).copied().unwrap_or(0);
                if df > 0 {
                    cands.push((df, id as u32));
                }
            }
        }
        cands.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        match cands.as_slice() {
            [(df0, id0)] if *df0 > 0 => Some(*id0),
            [(df0, id0), (df1, _), ..] if *df0 >= df1.saturating_mul(8).max(8) => Some(*id0),
            _ => None,
        }
    });
    let Some(typo_id) = typo_opt else {
        return;
    };
    terms.push(QTerm {
        id: typo_id,
        weight: 0.85,
        group: Some(g),
        exact_hit: true,
    });
    group_of.insert(typo_id, g);
    focal_ids.insert(typo_id);
    if let Some(cand_str) = ix.vocab.names.get(typo_id as usize) {
        if let Some(cs_id) = ix.vocab.get(&stem_term(&stem(cand_str))) {
            terms.push(QTerm {
                id: cs_id,
                weight: 0.72,
                group: Some(g),
                exact_hit: true,
            });
            group_of.insert(cs_id, g);
        }
    }
}

#[inline]
pub(super) fn in_closed_set_1(k: impl AsRef<str>) -> bool {
    const S: &[&str] = &[
        "about", "after", "are", "at", "before", "by", "can", "could", "did", "do", "does",
        "during", "for", "from", "had", "has", "have", "how", "in", "is", "may", "might", "on",
        "should", "that", "to", "was", "were", "what", "when", "where", "which", "while", "who",
        "why", "will", "with", "would",
    ];
    S.binary_search(&k.as_ref()).is_ok()
}

#[inline]
pub(super) fn in_closed_set_2(k: impl AsRef<str>) -> bool {
    const S: &[&str] = &[
        "are", "at", "by", "can", "could", "did", "do", "does", "for", "from", "had", "has",
        "have", "in", "is", "may", "might", "of", "on", "should", "that", "to", "was", "were",
        "will", "with", "would",
    ];
    S.binary_search(&k.as_ref()).is_ok()
}

#[inline]
pub(super) fn in_closed_set_3(k: impl AsRef<str>) -> bool {
    const S: &[&str] = &[
        "across", "aspects", "brought", "give", "items", "order", "overview", "provide", "related",
        "summary", "timeline", "various", "walk",
    ];
    const L: &[&str] = &[
        "comprehensive",
        "conversations",
        "different",
        "including",
        "progressed",
        "summarize",
        "throughout",
        "walkthrough",
    ];
    S.binary_search(&k.as_ref()).is_ok() || L.binary_search(&k.as_ref()).is_ok()
}

#[inline]
pub(super) fn in_closed_set_4(k: impl AsRef<str>) -> bool {
    const S: &[&str] = &[
        "a", "an", "are", "could", "did", "do", "does", "had", "has", "have", "is", "kind", "may",
        "might", "of", "should", "sort", "the", "type", "was", "were", "would",
    ];
    S.binary_search(&k.as_ref()).is_ok()
}
