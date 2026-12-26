use super::{
    BTreeSet, HashMap, HopCache, Mutex, OnceLock, RefCell, full_senses_of, full_table,
    gloss_tokens_of, push_unique, slice_of, table,
};

/// Class-to-Instance downward expansion across full WordNet 3.1 (`~`, `~i`, `%p`, `%m`).
pub fn class_to_instances(class_word: &str, max_depth: usize) -> Vec<&'static str> {
    static CACHE: OnceLock<HopCache> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (class_word.to_ascii_lowercase(), max_depth);
    if let Ok(guard) = cache.lock()
        && let Some(hit) = guard.get(&key)
    {
        return hit.clone();
    }
    let lex = full_table();
    let mut visited: Vec<u32> = Vec::new();
    let mut frontier: Vec<u32> = Vec::new();
    for &s in full_senses_of(lex, &key.0) {
        if (s >> 28) == 0 && !visited.contains(&s) {
            visited.push(s);
            frontier.push(s);
        }
    }
    for _ in 0..max_depth.min(2) {
        let mut next: Vec<u32> = Vec::new();
        for s in frontier {
            for &ch in slice_of(&lex.down_children, s) {
                if !visited.contains(&ch) && visited.len() < 1500 {
                    visited.push(ch);
                    next.push(ch);
                }
            }
        }
        if next.is_empty() {
            break;
        }
        frontier = next;
    }
    let mut out: Vec<&'static str> = visited
        .into_iter()
        .flat_map(|s| slice_of(&lex.lemmas, s))
        .map(String::as_str)
        .filter(|&l| l != key.0)
        .collect();
    out.sort_unstable();
    out.dedup();
    if let Ok(mut guard) = cache.lock() {
        guard.insert(key, out.clone());
    }
    out
}

/// Strict mutually exclusive WordNet 3.1 co-hyponym siblings and direct noun antonyms.
pub fn strict_co_hyponym_siblings(word: &str) -> Vec<&'static str> {
    let key = word.to_ascii_lowercase();
    if key.len() < 3 {
        return Vec::new();
    }
    let t = table();
    let Some(senses) = t.senses.get(&key) else {
        return Vec::new();
    };
    if senses.is_empty() {
        return Vec::new();
    }
    let mut own_syns: Vec<u32> = senses.clone();
    own_syns.sort_unstable();
    let own_lemmas: Vec<&'static str> = own_syns
        .iter()
        .flat_map(|&s| slice_of(&t.lemmas, s))
        .map(String::as_str)
        .collect();

    let mut out: Vec<&'static str> = Vec::new();
    let mut collect_syn = |syn: u32| {
        if own_syns.binary_search(&syn).is_err() {
            for l in slice_of(&t.lemmas, syn) {
                if l.len() >= 3 && l.as_str() != key && !own_lemmas.contains(&l.as_str()) {
                    out.push(l.as_str());
                }
            }
        }
    };

    for &s in &own_syns {
        for &ant in slice_of(&t.antonyms, s) {
            collect_syn(ant);
        }
    }
    if senses.len() <= 4 {
        for &s in &own_syns {
            for &p in slice_of(&t.parents, s) {
                if t.desc_count.get(&p).copied().unwrap_or(u32::MAX) <= 35 {
                    let children = slice_of(&t.children, p);
                    if (2..=24).contains(&children.len()) {
                        for &sib in children {
                            collect_syn(sib);
                        }
                    }
                }
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Finite Heyting Algebra Asymmetric Subsumption (`turn_word => query_word`).
pub fn heyting_implication_ic_q16(turn_word: &str, query_word: &str) -> u16 {
    if turn_word.len() < 3 || query_word.len() < 3 {
        return 0;
    }
    if turn_word.eq_ignore_ascii_case(query_word) {
        return 100;
    }
    thread_local! {
        static CACHE: RefCell<HashMap<(String, String), u16>> = RefCell::new(HashMap::new());
    }
    let key = (
        turn_word.to_ascii_lowercase(),
        query_word.to_ascii_lowercase(),
    );
    if let Some(hit) = CACHE.with(|c| c.borrow().get(&key).copied()) {
        return hit;
    }
    let t = table();
    let res: u16 = 'eval: {
        let (Some(t_syns), Some(q_syns)) = (t.senses.get(&key.0), t.senses.get(&key.1)) else {
            break 'eval 0;
        };
        if t_syns.iter().any(|s| q_syns.contains(s)) {
            break 'eval 98;
        }
        let mut frontier: Vec<u32> = t_syns.clone();
        for hop in 1..=3usize {
            let mut next: Vec<u32> = Vec::new();
            for s in frontier {
                for &p in slice_of(&t.parents, s) {
                    if q_syns.contains(&p) {
                        let desc = t.desc_count.get(&p).copied().unwrap_or(500);
                        let ic_bonus: u16 = if desc <= 25 {
                            12
                        } else if desc <= 120 {
                            8
                        } else {
                            2
                        };
                        let base: u16 = match hop {
                            1 => 84,
                            2 => 76,
                            _ => 68,
                        };
                        break 'eval (base + ic_bonus).min(96);
                    }
                    push_unique(&mut next, p);
                }
            }
            if next.is_empty() {
                break;
            }
            frontier = next;
        }
        if q_syns
            .iter()
            .any(|&qs| slice_of(&t.parents, qs).iter().any(|p| t_syns.contains(p)))
        {
            break 'eval 38;
        }
        0
    };
    CACHE.with(|c| {
        let mut m = c.borrow_mut();
        if m.len() >= 65_536 {
            m.clear();
        }
        m.insert(key, res);
    });
    res
}

/// Mutual-Hypernym / Co-Instance Sibling Resonance under specific Least Common Subsumers.
pub fn lcs_sibling_resonance(word: &str, max_out: usize) -> Vec<(&'static str, u16)> {
    let w = word.to_ascii_lowercase();
    if w.len() < 3 || max_out == 0 {
        return Vec::new();
    }
    let t = table();
    let Some(syns) = t.senses.get(&w) else {
        return Vec::new();
    };
    let mut out: Vec<(&'static str, u16)> = Vec::new();
    let mut seen: BTreeSet<&'static str> = BTreeSet::new();
    for &s in syns.iter().take(4) {
        for &p in slice_of(&t.parents, s) {
            let desc = t.desc_count.get(&p).copied().unwrap_or(999);
            if desc > 45 {
                continue;
            }
            let w_score: u16 = if desc <= 12 { 82 } else { 70 };
            for pl in slice_of(&t.lemmas, p) {
                let pls = pl.as_str();
                if pls != w && pls.len() >= 3 && seen.insert(pls) {
                    out.push((pls, w_score));
                    if out.len() >= max_out {
                        return out;
                    }
                }
            }
            for &kid in slice_of(&t.children, p).iter().take(12) {
                if kid != s {
                    for kl in slice_of(&t.lemmas, kid).iter().take(2) {
                        let kls = kl.as_str();
                        if kls != w && kls.len() >= 3 && seen.insert(kls) {
                            out.push((kls, w_score.saturating_sub(4)));
                            if out.len() >= max_out {
                                return out;
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

/// Bipartite Gloss-Hypernym Dual-Bridge for abstract query words.
pub fn dual_gloss_hypernym_bridge(q_word: &str, max_out: usize) -> Vec<(&'static str, u16)> {
    let w = q_word.to_ascii_lowercase();
    if w.len() < 4 || max_out == 0 {
        return Vec::new();
    }
    let t = table();
    let g_toks = gloss_tokens_of(&w);
    if g_toks.is_empty() {
        return Vec::new();
    }
    let mut out: Vec<(&'static str, u16)> = Vec::new();
    let mut seen: BTreeSet<&'static str> = BTreeSet::new();
    for gt in g_toks.into_iter().take(8) {
        if gt.len() < 4 || gt == w {
            continue;
        }
        let Some(gsyns) = t.senses.get(gt) else {
            continue;
        };
        if gsyns.len() > 5 {
            continue;
        }
        if seen.insert(gt) {
            out.push((gt, 72));
            if out.len() >= max_out {
                return out;
            }
        }
        for &gs in gsyns.iter().take(2) {
            if t.desc_count.get(&gs).copied().unwrap_or(999) <= 60 {
                for &kid in slice_of(&t.children, gs).iter().take(6) {
                    if let Some(kl) = slice_of(&t.lemmas, kid).first() {
                        let kls = kl.as_str();
                        if kls.len() >= 4 && kls != w && seen.insert(kls) {
                            out.push((kls, 66));
                            if out.len() >= max_out {
                                return out;
                            }
                        }
                    }
                }
            }
        }
    }
    out
}
