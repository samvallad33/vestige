use super::{DATA_NOUN, HashMap, Mutex, OnceLock, RefCell, Tables, parse, push_unique, slice_of};

pub(super) fn bfs_upward(
    t: &Tables,
    seeds: &[u32],
    max_hops: usize,
    include_holonyms: bool,
) -> Vec<u32> {
    let mut visited: Vec<u32> = Vec::new();
    let mut frontier: Vec<u32> = Vec::new();
    for &s in seeds {
        push_unique(&mut visited, s);
        push_unique(&mut frontier, s);
    }
    for _ in 0..max_hops {
        let mut next = Vec::new();
        for s in frontier {
            let holos = if include_holonyms {
                slice_of(&t.holonyms, s)
            } else {
                &[]
            };
            for &p in slice_of(&t.parents, s).iter().chain(holos) {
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
    visited
}

/// Resnik IC specific ancestor synsets for `word` (`desc_count <= max_desc`).
pub fn specific_ancestor_synsets(word: &str, max_hops: usize, max_desc: u32) -> Vec<(u32, u32)> {
    type AncestorKey = (String, usize, u32);
    thread_local! {
        static CACHE: RefCell<HashMap<AncestorKey, Vec<(u32, u32)>>> = RefCell::new(HashMap::new());
    }
    let cache_key = (word.to_string(), max_hops, max_desc);
    if let Some(hit) = CACHE.with(|c| c.borrow().get(&cache_key).cloned()) {
        return hit;
    }
    let t = table();
    let mut seeds: Vec<u32> = senses(word).to_vec();
    if seeds.len() <= 2
        && let Some(inst) = t.instance_surnames.get(word)
    {
        for &s in inst {
            push_unique(&mut seeds, s);
        }
    }
    if seeds.is_empty()
        && let Some(sing) = word.strip_suffix("es").or_else(|| word.strip_suffix('s'))
        && sing.len() >= 3
    {
        seeds.extend_from_slice(senses(sing));
    }
    let mut out: Vec<(u32, u32)> = if seeds.is_empty() {
        Vec::new()
    } else {
        bfs_upward(t, &seeds, max_hops, true)
            .into_iter()
            .filter_map(|s| {
                let dc = t.desc_count.get(&s).copied().unwrap_or(1);
                (dc <= max_desc).then_some((s, dc))
            })
            .collect()
    };
    out.sort_unstable_by_key(|&(s, dc)| (dc, s));
    CACHE.with(|c| {
        let mut m = c.borrow_mut();
        if m.len() >= 32_768 {
            m.clear();
        }
        m.insert(cache_key, out.clone());
    });
    out
}

/// Rare WordNet gloss lemmas attached to `word`'s own noun/instance synsets.
pub fn gloss_tokens_of(word: &str) -> Vec<&'static str> {
    let t = table();
    let mut seeds: Vec<u32> = senses(word).to_vec();
    if seeds.len() <= 2
        && let Some(inst) = t.instance_surnames.get(word)
    {
        for &s in inst {
            push_unique(&mut seeds, s);
        }
    }
    let mut out: Vec<&'static str> = Vec::new();
    for s in seeds {
        for g in slice_of(&t.gloss_lemmas, s) {
            if g != word && !out.contains(&g.as_str()) {
                out.push(g.as_str());
            }
        }
    }
    out
}

/// Synsets whose WordNet 3.1 definition contains the rare word `word`.
pub fn synsets_with_gloss(word: &str) -> &'static [u32] {
    table()
        .gloss_to_synsets
        .get(word)
        .map_or(&[], Vec::as_slice)
}

fn noun_table_slot() -> &'static OnceLock<Tables> {
    static T: OnceLock<Tables> = OnceLock::new();
    &T
}

/// Returns `true` once the noun WordNet 3.1 table has finished initializing.
#[must_use]
pub fn is_noun_table_ready() -> bool {
    noun_table_slot().get().is_some()
}

pub(super) fn table() -> &'static Tables {
    noun_table_slot().get_or_init(|| parse(DATA_NOUN))
}

pub(super) const NOUN_DETACH: &[(&str, &str)] = &[
    ("ses", "s"),
    ("xes", "x"),
    ("zes", "z"),
    ("ches", "ch"),
    ("shes", "sh"),
    ("men", "man"),
    ("ies", "y"),
    ("s", ""),
];

/// Bitmask of WordNet 3.1 `lex_filenum` supersenses (`0..=44`) attested by `word`'s noun synsets.
pub fn supersense_mask(word: &str) -> u64 {
    let tbl = table();
    let mut mask = 0u64;
    for &syn in senses(word) {
        if let Some(&lf) = tbl.synset_lex_filenum.get(&syn)
            && lf < 64
        {
            mask |= 1u64 << lf;
        }
    }
    mask
}

/// Noun synsets `word` (or normalized space-separated multi-word phrase) belongs to.
pub fn senses(word: &str) -> &'static [u32] {
    let tbl = table();
    if word.contains(' ') {
        if let Some(v) = tbl.phrase_senses.get(word) {
            return v;
        }
        if let Some(stripped) = word.strip_prefix("the ")
            && let Some(v) = tbl.phrase_senses.get(stripped)
        {
            return v;
        }
        return &[];
    }
    if let Some(v) = tbl.senses.get(word) {
        return v;
    }
    for (suf, rep) in NOUN_DETACH {
        if let Some(base) = word.strip_suffix(suf)
            && !base.is_empty()
            && let Some(v) = tbl.senses.get(&format!("{base}{rep}"))
        {
            return v;
        }
    }
    &[]
}

/// Lemmas one WordNet relation away from `word` (synonyms, direct hypernyms, direct hyponyms).
pub fn expansion_lemmas(word: &str) -> Vec<&'static str> {
    let t = table();
    let mut synsets: Vec<u32> = Vec::new();
    for &s in senses(word) {
        push_unique(&mut synsets, s);
        for &p in slice_of(&t.parents, s)
            .iter()
            .chain(slice_of(&t.children, s))
        {
            push_unique(&mut synsets, p);
        }
    }
    let mut out: Vec<&'static str> = synsets
        .iter()
        .flat_map(|&s| slice_of(&t.lemmas, s))
        .map(String::as_str)
        .filter(|&l| l != word)
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// Upward-only hypernym expansion up to `max_hops`.
pub fn upward_hypernyms(word: &str, max_hops: usize) -> Vec<&'static str> {
    let t = table();
    let mut out: Vec<&'static str> = bfs_upward(t, senses(word), max_hops, false)
        .iter()
        .flat_map(|&s| slice_of(&t.lemmas, s))
        .map(String::as_str)
        .filter(|&l| l != word)
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

pub(super) type HopCache = Mutex<HashMap<(String, usize), Vec<&'static str>>>;

/// Walk `@`/`@i` hypernyms plus `#p`/`#m` part/member holonyms up to `max_hops`.
pub fn holonyms_and_upward(word: &str, max_hops: usize) -> Vec<&'static str> {
    static CACHE: OnceLock<HopCache> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (word.to_string(), max_hops);
    if let Ok(guard) = cache.lock()
        && let Some(hit) = guard.get(&key)
    {
        return hit.clone();
    }
    let t = table();
    let mut out: Vec<&'static str> = bfs_upward(t, senses(word), max_hops, true)
        .iter()
        .flat_map(|&s| slice_of(&t.lemmas, s))
        .map(String::as_str)
        .filter(|&l| l != word)
        .collect();
    if let Some(cl) = t.compound_links.get(word) {
        out.extend(cl.iter().map(String::as_str).filter(|&c| c != word));
    }
    out.sort_unstable();
    out.dedup();
    if let Ok(mut guard) = cache.lock() {
        guard.insert(key, out.clone());
    }
    out
}

/// Unambiguous gloss definition nouns, meronyms, and compound links with 2-hop low-polysemy closure.
pub fn gloss_and_compound_concepts(word: &str) -> Vec<&'static str> {
    static CACHE: OnceLock<Mutex<HashMap<String, Vec<&'static str>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock()
        && let Some(hit) = guard.get(word)
    {
        return hit.clone();
    }
    let t = table();
    let mut hop1: Vec<&'static str> = Vec::new();
    for &s in senses(word) {
        hop1.extend(
            slice_of(&t.gloss_lemmas, s)
                .iter()
                .map(String::as_str)
                .filter(|&g| g != word),
        );
        for &m in slice_of(&t.meronyms, s) {
            hop1.extend(
                slice_of(&t.lemmas, m)
                    .iter()
                    .map(String::as_str)
                    .filter(|&ml| ml != word),
            );
        }
    }
    if let Some(cl) = t.compound_links.get(word) {
        hop1.extend(cl.iter().map(String::as_str).filter(|&c| c != word));
    }
    hop1.sort_unstable();
    hop1.dedup();

    let mut out = hop1.clone();
    for &mid in &hop1 {
        let mid_senses = senses(mid);
        if mid_senses.is_empty() || mid_senses.len() > 4 {
            continue;
        }
        for &ms in mid_senses {
            out.extend(
                slice_of(&t.gloss_lemmas, ms)
                    .iter()
                    .map(String::as_str)
                    .filter(|&g| g != word),
            );
        }
        if let Some(cl) = t.compound_links.get(mid) {
            out.extend(cl.iter().map(String::as_str).filter(|&c| c != word));
        }
    }
    out.sort_unstable();
    out.dedup();
    if let Ok(mut guard) = cache.lock() {
        guard.insert(word.to_string(), out.clone());
    }
    out
}
