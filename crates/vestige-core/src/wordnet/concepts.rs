use super::{HashMap, Mutex, OnceLock, bfs_upward, senses, slice_of, table};

/// Primary-sense direct gloss, parent-gloss (when monosemous), and `#p/#m` holonym concepts.
pub fn direct_mono_gloss_concepts(word: &str) -> Vec<&'static str> {
    static CACHE: OnceLock<Mutex<HashMap<String, Vec<&'static str>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock()
        && let Some(hit) = guard.get(word)
    {
        return hit.clone();
    }
    let t = table();
    let ss = senses(word);
    let mut out: Vec<&'static str> = Vec::new();
    let use_ss: &[u32] = if ss.len() <= 2 {
        ss
    } else {
        ss.get(..1).unwrap_or(&[])
    };
    for &s in use_ss {
        out.extend(
            slice_of(&t.gloss_lemmas, s)
                .iter()
                .map(String::as_str)
                .filter(|&g| g != word),
        );
        for &h in slice_of(&t.holonyms, s) {
            out.extend(
                slice_of(&t.lemmas, h)
                    .iter()
                    .chain(slice_of(&t.phrases, h))
                    .map(String::as_str)
                    .filter(|&x| x != word),
            );
        }
        if ss.len() == 1 {
            for &p in slice_of(&t.parents, s) {
                out.extend(
                    slice_of(&t.lemmas, p)
                        .iter()
                        .chain(slice_of(&t.phrases, p))
                        .chain(slice_of(&t.gloss_lemmas, p))
                        .map(String::as_str)
                        .filter(|&x| x != word),
                );
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    if let Ok(mut guard) = cache.lock() {
        guard.insert(word.to_string(), out.clone());
    }
    out
}

/// Multi-word phrases and single-word lemmas across `term`'s synsets and `max_depth` upward ancestors.
pub fn phrase_and_lemma_closure(term: &str, max_depth: usize) -> Vec<&'static str> {
    let t = table();
    let mut out: Vec<&'static str> = bfs_upward(t, senses(term), max_depth, true)
        .iter()
        .flat_map(|&s| slice_of(&t.lemmas, s).iter().chain(slice_of(&t.phrases, s)))
        .map(String::as_str)
        .filter(|&x| x != term)
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// Opposite cardinal compass direction `(deg + 180) % 360` parsed from WordNet 3.1 degree glosses.
pub fn opposite_cardinal_direction(word: &str) -> Option<&'static str> {
    table().cardinal_opposite.get(word).map(String::as_str)
}

pub(super) const ADJ_NOMINAL_DETACH: &[(&str, &str)] =
    &[("ant", "ance"), ("ent", "ence"), ("ic", "ia")];

pub(super) fn normalize_nominal_phrase(term: &str) -> Option<String> {
    let tbl = table();
    if tbl.excludes_edges.contains_key(term)
        || tbl.has_part_edges.contains_key(term)
        || tbl.senses.contains_key(term)
        || tbl.phrase_senses.contains_key(term)
    {
        return Some(term.to_string());
    }
    if term.contains(' ') {
        let parts: Vec<&str> = term.split_ascii_whitespace().collect();
        if let Some(&last) = parts.last() {
            let prefix = parts.get(..parts.len().saturating_sub(1)).unwrap_or(&[]);
            for &(suf, rep) in ADJ_NOMINAL_DETACH {
                if let Some(stem_b) = last.strip_suffix(suf)
                    && stem_b.len() >= 3
                {
                    let rebuilt = format!("{} {stem_b}{rep}", prefix.join(" "));
                    if tbl.phrase_senses.contains_key(&rebuilt)
                        || tbl.excludes_edges.contains_key(&rebuilt)
                    {
                        return Some(rebuilt);
                    }
                }
            }
        }
    } else {
        for &(suf, rep) in ADJ_NOMINAL_DETACH {
            if let Some(stem_b) = term.strip_suffix(suf)
                && stem_b.len() >= 3
            {
                let cand = format!("{stem_b}{rep}");
                if tbl.senses.contains_key(&cand) || tbl.excludes_edges.contains_key(&cand) {
                    return Some(cand);
                }
            }
        }
    }
    None
}

/// Typed `excludes` targets parsed deterministically from WordNet 3.1.
pub fn typed_excludes_targets(term: &str) -> Vec<&'static str> {
    let tbl = table();
    let Some(norm) = normalize_nominal_phrase(term) else {
        return Vec::new();
    };
    let Some(v) = tbl.excludes_edges.get(&norm) else {
        return Vec::new();
    };
    let mut out: Vec<&'static str> = v.iter().map(String::as_str).collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// Typed `has_part` + `is_a` (`@`) 1-step outgoing edges from primary senses (`senses[..2]`).
pub fn typed_part_and_isa_parents(term: &str) -> Vec<&'static str> {
    let tbl = table();
    let mut out: Vec<&'static str> = Vec::new();
    if let Some(hp) = tbl.has_part_edges.get(term) {
        out.extend(hp.iter().map(String::as_str).filter(|&x| x != term));
    }
    let ss = senses(term);
    for &s in ss.get(..ss.len().min(2)).unwrap_or(ss) {
        for &p in slice_of(&tbl.parents, s) {
            out.extend(
                slice_of(&tbl.lemmas, p)
                    .iter()
                    .chain(slice_of(&tbl.phrases, p))
                    .map(String::as_str)
                    .filter(|&x| x != term),
            );
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}
