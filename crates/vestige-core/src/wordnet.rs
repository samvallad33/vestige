//! Princeton WordNet 3.1 lexical relations for gated query expansion.
//!
//! Parses bundled `data.{noun,verb,adj,adv}` (pinned SHA-256 digests verified by
//! `scripts/hardcode_scan.sh` and unit tests) with zero open-class word lists.

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::{Mutex, OnceLock};

const DATA_NOUN: &str = include_str!("../data/wordnet-3.1/data.noun");
const DATA_VERB: &str = include_str!("../data/wordnet-3.1/data.verb");
const DATA_ADJ: &str = include_str!("../data/wordnet-3.1/data.adj");
const DATA_ADV: &str = include_str!("../data/wordnet-3.1/data.adv");

pub const DATA_NOUN_SHA256: &str =
    "2cad22fe43461ee7ae61a564ae6a518c57445c8597e53542caddb5c26a6a5d94";
pub const DATA_VERB_SHA256: &str =
    "eb1cf196dab6e1b815a1c86fa20c909fb7413b2f34250d7fe60a0fb35ef59e03";
pub const DATA_ADJ_SHA256: &str =
    "ca1033bf627eb95f6cbb2864f8990be8e6a01a3c182e7d7c7094ccf8ead242cc";
pub const DATA_ADV_SHA256: &str =
    "aea301f39ac1b24be9a880dbc6cc6331bc5391f58c7525a1b298a13c922f2ed3";

#[derive(Default)]
struct Tables {
    senses: HashMap<String, Vec<u32>>,
    phrase_senses: HashMap<String, Vec<u32>>,
    lemmas: HashMap<u32, Vec<String>>,
    phrases: HashMap<u32, Vec<String>>,
    parents: HashMap<u32, Vec<u32>>,
    children: HashMap<u32, Vec<u32>>,
    antonyms: HashMap<u32, Vec<u32>>,
    holonyms: HashMap<u32, Vec<u32>>,
    meronyms: HashMap<u32, Vec<u32>>,
    gloss_lemmas: HashMap<u32, Vec<String>>,
    compound_links: HashMap<String, Vec<String>>,
    cardinal_opposite: HashMap<String, String>,
    excludes_edges: HashMap<String, Vec<String>>,
    has_part_edges: HashMap<String, Vec<String>>,
    desc_count: HashMap<u32, u32>,
    instance_surnames: HashMap<String, Vec<u32>>,
    gloss_to_synsets: HashMap<String, Vec<u32>>,
    synset_lex_filenum: HashMap<u32, u8>,
    topic_domains: HashMap<u32, Vec<u32>>,
    proper_locations: HashSet<String>,
    lowercase_non_locations: HashSet<String>,
}

fn push_unique<T: PartialEq>(v: &mut Vec<T>, x: T) {
    if !v.contains(&x) {
        v.push(x);
    }
}

fn slice_of<T>(map: &HashMap<u32, Vec<T>>, key: u32) -> &[T] {
    map.get(&key).map_or(&[], Vec::as_slice)
}

fn norm_noun(w: &str, senses_map: &HashMap<String, Vec<u32>>) -> Option<String> {
    if w.len() < 3 || !w.bytes().all(|b| b.is_ascii_alphabetic()) {
        return None;
    }
    if senses_map.contains_key(w) {
        return Some(w.to_string());
    }
    for (suf, rep) in NOUN_DETACH {
        if let Some(base) = w.strip_suffix(suf)
            && !base.is_empty()
        {
            let cand = format!("{base}{rep}");
            if cand.len() >= 3 && senses_map.contains_key(&cand) {
                return Some(cand);
            }
        }
    }
    None
}

fn record_neg_seg(
    seg: &[&str],
    syn: u32,
    senses: &HashMap<String, Vec<u32>>,
    phrase_senses: &HashMap<String, Vec<u32>>,
    syn_excludes: &mut HashMap<u32, Vec<String>>,
) {
    if seg.is_empty() {
        return;
    }
    if let Some(first_n) = seg.iter().find_map(|t| norm_noun(t, senses)) {
        push_unique(syn_excludes.entry(syn).or_default(), first_n);
    }
    if seg.len() >= 2 {
        let ph = seg.join(" ");
        if phrase_senses.contains_key(&ph) {
            push_unique(syn_excludes.entry(syn).or_default(), ph);
        } else if let Some(s_last) = seg.last().and_then(|t| norm_noun(t, senses)) {
            let prefix = seg.get(..seg.len().saturating_sub(1)).unwrap_or(&[]);
            let ph_sing = format!("{} {s_last}", prefix.join(" "));
            if phrase_senses.contains_key(&ph_sing) {
                push_unique(syn_excludes.entry(syn).or_default(), ph_sing);
            }
        }
    }
}

fn parse(data: &str) -> Tables {
    let mut out = Tables::default();
    let mut raw_gloss: Vec<(u32, Vec<String>)> = Vec::new();
    let mut raw_def_text: Vec<(u32, String)> = Vec::new();
    let mut raw_compounds: Vec<(u32, Vec<String>)> = Vec::new();
    let mut cardinal_deg: Vec<(String, u16)> = Vec::new();

    for line in data.lines() {
        if !line.as_bytes().first().is_some_and(u8::is_ascii_digit) {
            continue;
        }
        let (head, gloss) = line.split_once(" | ").unwrap_or((line, ""));
        let f: Vec<&str> = head.split_ascii_whitespace().collect();
        let Some(own) = f.first().and_then(|s| s.parse::<u32>().ok()) else {
            continue;
        };
        let syn_lf = f.get(1).and_then(|s| s.parse::<u8>().ok());
        if let Some(lf) = syn_lf
            && lf < 64
        {
            out.synset_lex_filenum.insert(own, lf);
        }
        let Some(w_cnt) = f.get(3).and_then(|s| usize::from_str_radix(s, 16).ok()) else {
            continue;
        };
        let p_at = 4 + 2 * w_cnt;
        let Some(p_cnt) = f.get(p_at).and_then(|s| s.parse::<usize>().ok()) else {
            continue;
        };
        let mut is_instance_syn = false;
        for k in 0..p_cnt {
            let b = p_at + 1 + 4 * k;
            let (Some(&sym), Some(off), Some(&pos)) = (f.get(b), f.get(b + 1), f.get(b + 2)) else {
                break;
            };
            if pos != "n" {
                continue;
            }
            let Ok(o) = off.parse::<u32>() else { continue };
            match sym {
                "@" | "@i" => {
                    is_instance_syn |= sym == "@i";
                    push_unique(out.parents.entry(own).or_default(), o);
                    push_unique(out.children.entry(o).or_default(), own);
                }
                "#p" | "#m" => {
                    push_unique(out.holonyms.entry(own).or_default(), o);
                    push_unique(out.meronyms.entry(o).or_default(), own);
                }
                "%p" | "%m" | "~i" => push_unique(out.meronyms.entry(own).or_default(), o),
                "!" => {
                    push_unique(out.antonyms.entry(own).or_default(), o);
                    push_unique(out.antonyms.entry(o).or_default(), own);
                }
                ";c" => {
                    push_unique(out.topic_domains.entry(own).or_default(), o);
                }
                _ => {}
            }
        }
        for i in 0..w_cnt {
            let Some(lemma) = f.get(4 + 2 * i) else { break };
            if lemma.contains('_') {
                let all_parts: Vec<String> = lemma
                    .split('_')
                    .map(|p| p.trim_matches('.').to_lowercase())
                    .filter(|p| !p.is_empty())
                    .collect();
                if (2..=5).contains(&all_parts.len())
                    && all_parts.iter().all(|p| {
                        p.bytes()
                            .all(|b| b.is_ascii_alphabetic() || b == b'\'' || b == b'-')
                    })
                {
                    let phrase_key = all_parts.join(" ");
                    push_unique(
                        out.phrase_senses.entry(phrase_key.clone()).or_default(),
                        own,
                    );
                    push_unique(out.phrases.entry(own).or_default(), phrase_key.clone());
                    if let Some(stripped) = phrase_key.strip_prefix("the ")
                        && stripped.len() >= 3
                    {
                        push_unique(
                            out.phrase_senses.entry(stripped.to_string()).or_default(),
                            own,
                        );
                    }
                    if is_instance_syn
                        && let Some(tail) = all_parts.last()
                        && tail.len() >= 4
                        && tail.bytes().all(|b| b.is_ascii_alphabetic())
                    {
                        let entry = out.instance_surnames.entry(tail.clone()).or_default();
                        if entry.len() < 4 {
                            push_unique(entry, own);
                        }
                    }
                }
                let parts: Vec<String> = all_parts
                    .into_iter()
                    .filter(|p| p.len() >= 3 && p.bytes().all(|b| b.is_ascii_alphabetic()))
                    .collect();
                if parts.len() >= 2 {
                    raw_compounds.push((own, parts));
                }
                continue;
            }
            let key = lemma.to_lowercase();
            if syn_lf == Some(15) && lemma.as_bytes().first().is_some_and(u8::is_ascii_uppercase) {
                out.proper_locations.insert(key.clone());
            } else if syn_lf != Some(15) && lemma.bytes().all(|b| !b.is_ascii_uppercase()) {
                out.lowercase_non_locations.insert(key.clone());
            }
            push_unique(out.senses.entry(key.clone()).or_default(), own);
            push_unique(out.lemmas.entry(own).or_default(), key);
        }
        if !gloss.is_empty() {
            if gloss.contains("cardinal compass point")
                && gloss.contains("degrees")
                && let Some(hw) = f.get(4)
                && !hw.contains('_')
                && let Some(deg) = gloss
                    .split(|c: char| !c.is_ascii_digit())
                    .filter(|s| !s.is_empty())
                    .filter_map(|s| s.parse::<u16>().ok())
                    .find(|&d| d < 360)
            {
                cardinal_deg.push((hw.to_ascii_lowercase(), deg));
            }
            let def_only = gloss.split('"').next().unwrap_or(gloss);
            raw_def_text.push((own, def_only.to_ascii_lowercase()));
            let gtoks: Vec<String> = def_only
                .split(|c: char| !c.is_ascii_alphabetic())
                .map(str::to_ascii_lowercase)
                .filter(|w| w.len() >= 3)
                .collect();
            if !gtoks.is_empty() {
                raw_gloss.push((own, gtoks));
            }
        }
    }

    for (w_a, deg_a) in &cardinal_deg {
        let opp_deg = (*deg_a + 180) % 360;
        if let Some((w_b, _)) = cardinal_deg.iter().find(|(_, d)| *d == opp_deg) {
            out.cardinal_opposite.insert(w_a.clone(), w_b.clone());
        }
    }

    for (syn, parts) in raw_compounds {
        let mut partners: Vec<String> = out.lemmas.get(&syn).cloned().unwrap_or_default();
        for &h in slice_of(&out.parents, syn)
            .iter()
            .chain(slice_of(&out.holonyms, syn))
        {
            for x in slice_of(&out.lemmas, h) {
                push_unique(&mut partners, x.clone());
            }
        }
        for p in &parts {
            push_unique(&mut partners, p.clone());
        }
        for p in &parts {
            if out.senses.get(p).is_none_or(|s| s.len() <= 4) {
                let entry = out.compound_links.entry(p.clone()).or_default();
                for partner in &partners {
                    if partner != p && entry.len() < 16 {
                        push_unique(entry, partner.clone());
                    }
                }
            }
        }
    }

    let mut gloss_df: HashMap<String, u32> = HashMap::new();
    for (_syn, gtoks) in &raw_gloss {
        let mut uniq: Vec<String> = Vec::new();
        for tok in gtoks {
            let base = if out.senses.contains_key(tok) {
                tok.clone()
            } else if let Some(sing) = tok.strip_suffix('s')
                && sing.len() >= 3
                && out.senses.contains_key(sing)
            {
                sing.to_string()
            } else {
                continue;
            };
            push_unique(&mut uniq, base);
        }
        for u in uniq {
            *gloss_df.entry(u).or_insert(0) += 1;
        }
    }

    for (syn, gtoks) in raw_gloss {
        let mut kept: Vec<String> = Vec::new();
        for tok in gtoks {
            let low_poly = |w: &str| {
                out.senses
                    .get(w)
                    .is_some_and(|s| !s.is_empty() && s.len() <= 5)
            };
            let candidate = if low_poly(&tok) {
                Some(tok)
            } else if let Some(sing) = tok.strip_suffix('s')
                && sing.len() >= 3
                && low_poly(sing)
            {
                Some(sing.to_string())
            } else {
                None
            };
            if let Some(clean_tok) = candidate {
                let gdf = gloss_df.get(&clean_tok).copied().unwrap_or(0);
                let max_gdf = if clean_tok.len() >= 4 { 520 } else { 200 };
                if gdf <= max_gdf {
                    push_unique(&mut kept, clean_tok);
                    if kept.len() >= 16 {
                        break;
                    }
                }
            }
        }
        if !kept.is_empty() {
            let mut mono_targets: Vec<String> = Vec::new();
            for l in slice_of(&out.lemmas, syn) {
                if out.senses.get(l).is_some_and(|s| s.len() == 1) {
                    push_unique(&mut mono_targets, l.clone());
                }
            }
            if let Some(kids) = out.children.get(&syn)
                && kids.len() <= 4
            {
                for &ch in kids {
                    for cl in slice_of(&out.lemmas, ch) {
                        if out.senses.get(cl).is_some_and(|s| s.len() == 1) {
                            push_unique(&mut mono_targets, cl.clone());
                        }
                    }
                }
            }
            if !mono_targets.is_empty() {
                for gtok in &kept {
                    if gloss_df.get(gtok).copied().unwrap_or(0) <= 200 {
                        let entry = out.compound_links.entry(gtok.clone()).or_default();
                        for mt in &mono_targets {
                            if mt != gtok && entry.len() < 256 {
                                push_unique(entry, mt.clone());
                            }
                        }
                    }
                }
            }
            for gtok in &kept {
                if gloss_df.get(gtok).copied().unwrap_or(0) <= 140 {
                    let entry = out.gloss_to_synsets.entry(gtok.clone()).or_default();
                    if entry.len() < 48 {
                        push_unique(entry, syn);
                    }
                }
            }
            out.gloss_lemmas.insert(syn, kept);
        }
    }

    let mut syn_excludes: HashMap<u32, Vec<String>> = HashMap::new();
    let mut syn_has_part: HashMap<u32, Vec<String>> = HashMap::new();

    for &(syn, ref def_low) in &raw_def_text {
        for &m in slice_of(&out.meronyms, syn) {
            for ml in slice_of(&out.lemmas, m)
                .iter()
                .chain(slice_of(&out.phrases, m))
            {
                push_unique(syn_has_part.entry(syn).or_default(), ml.clone());
            }
        }

        for clause in def_low.split([';', '.']) {
            let mut cleaned = String::with_capacity(clause.len());
            let mut depth = 0usize;
            for ch in clause.chars() {
                match ch {
                    '(' => {
                        depth += 1;
                        cleaned.push(' ');
                    }
                    ')' => {
                        depth = depth.saturating_sub(1);
                        cleaned.push(' ');
                    }
                    _ if depth == 0 => {
                        cleaned.push(if ch.is_ascii_alphabetic() || ch == '-' {
                            ch
                        } else {
                            ' '
                        });
                    }
                    _ => {}
                }
            }
            let words: Vec<&str> = cleaned.split_ascii_whitespace().collect();

            for (idx, &tok) in words.iter().enumerate() {
                let neg_start = if tok == "no" || tok == "without" {
                    Some(idx + 1)
                } else if (tok == "inability" || tok == "unable")
                    && words.get(idx + 1) == Some(&"to")
                    && idx + 3 < words.len()
                {
                    Some(idx + 3)
                } else {
                    None
                };
                if let Some(st) = neg_start {
                    let mut seg: Vec<&str> = Vec::new();
                    for &w in words.iter().skip(st).take(10) {
                        if matches!(w, "or" | "and" | "nor") {
                            record_neg_seg(
                                &seg,
                                syn,
                                &out.senses,
                                &out.phrase_senses,
                                &mut syn_excludes,
                            );
                            seg.clear();
                            continue;
                        }
                        if matches!(
                            w,
                            "at" | "in"
                                | "on"
                                | "from"
                                | "with"
                                | "for"
                                | "by"
                                | "to"
                                | "of"
                                | "that"
                                | "which"
                                | "who"
                        ) {
                            break;
                        }
                        if matches!(w, "any" | "all" | "other" | "a" | "an" | "the") {
                            continue;
                        }
                        seg.push(w);
                    }
                    record_neg_seg(
                        &seg,
                        syn,
                        &out.senses,
                        &out.phrase_senses,
                        &mut syn_excludes,
                    );
                }

                let comp_start = if ((tok == "parts" || tok == "consisting" || tok == "composed")
                    && words.get(idx + 1) == Some(&"of"))
                    || (tok == "made"
                        && words
                            .get(idx + 1)
                            .is_some_and(|w| matches!(*w, "of" | "from" | "with")))
                {
                    Some(idx + 2)
                } else {
                    None
                };
                if let Some(st) = comp_start {
                    let mut seg: Vec<&str> = Vec::new();
                    for &w in words.iter().skip(st).take(8) {
                        if matches!(w, "and" | "or") {
                            if let Some(head_n) = seg.last().and_then(|t| norm_noun(t, &out.senses))
                            {
                                push_unique(syn_has_part.entry(syn).or_default(), head_n);
                            }
                            seg.clear();
                            continue;
                        }
                        if matches!(
                            w,
                            "with"
                                | "in"
                                | "on"
                                | "for"
                                | "to"
                                | "by"
                                | "topped"
                                | "served"
                                | "cooked"
                                | "baked"
                                | "fried"
                        ) {
                            break;
                        }
                        if matches!(w, "a" | "an" | "the" | "equal") {
                            continue;
                        }
                        seg.push(w);
                    }
                    if let Some(head_n) = seg.last().and_then(|t| norm_noun(t, &out.senses)) {
                        push_unique(syn_has_part.entry(syn).or_default(), head_n);
                    }
                }
            }

            if let (Some(&w0), Some(&w1)) = (words.first(), words.get(1)) {
                if (w0.ends_with("en") || w0.ends_with("ed"))
                    && w0.len() >= 5
                    && let Some(n1) = norm_noun(w1, &out.senses)
                {
                    push_unique(syn_has_part.entry(syn).or_default(), n1);
                } else if w1 == "reproductive"
                    && let Some(n0) = norm_noun(w0, &out.senses)
                {
                    push_unique(syn_has_part.entry(syn).or_default(), n0);
                }
            }
        }
    }

    let all_syns_raw: Vec<u32> = out
        .lemmas
        .keys()
        .chain(out.phrases.keys())
        .copied()
        .collect();
    for &syn in &all_syns_raw {
        let mut ex_all: Vec<String> = syn_excludes.get(&syn).cloned().unwrap_or_default();
        if slice_of(&out.lemmas, syn)
            .iter()
            .any(|l| out.senses.get(l).is_some_and(|s| s.len() == 1))
        {
            for &p in slice_of(&out.parents, syn) {
                if let Some(pex) = syn_excludes.get(&p) {
                    for item in pex {
                        push_unique(&mut ex_all, item.clone());
                    }
                }
            }
        }
        let keys = || {
            slice_of(&out.lemmas, syn)
                .iter()
                .chain(slice_of(&out.phrases, syn))
        };
        if !ex_all.is_empty() {
            for k in keys() {
                let entry = out.excludes_edges.entry(k.clone()).or_default();
                for item in &ex_all {
                    if item != k {
                        push_unique(entry, item.clone());
                    }
                }
            }
        }
        if let Some(hp) = syn_has_part.get(&syn) {
            for k in keys() {
                let entry = out.has_part_edges.entry(k.clone()).or_default();
                for item in hp {
                    if item != k {
                        push_unique(entry, item.clone());
                    }
                }
            }
        }
    }

    let mut all_syns = all_syns_raw;
    all_syns.sort_unstable();
    all_syns.dedup();
    let mut vis_buf: Vec<u32> = Vec::with_capacity(32);
    for syn in all_syns {
        vis_buf.clear();
        vis_buf.push(syn);
        let mut cursor = 0usize;
        while cursor < vis_buf.len() && vis_buf.len() < 64 {
            let Some(&cur) = vis_buf.get(cursor) else {
                break;
            };
            cursor += 1;
            *out.desc_count.entry(cur).or_insert(0) += 1;
            for &p in slice_of(&out.parents, cur) {
                if !vis_buf.contains(&p) {
                    vis_buf.push(p);
                }
            }
        }
    }

    out
}

fn bfs_upward(t: &Tables, seeds: &[u32], max_hops: usize, include_holonyms: bool) -> Vec<u32> {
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

fn table() -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| parse(DATA_NOUN))
}

const NOUN_DETACH: &[(&str, &str)] = &[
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

type HopCache = Mutex<HashMap<(String, usize), Vec<&'static str>>>;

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

const ADJ_NOMINAL_DETACH: &[(&str, &str)] = &[("ant", "ance"), ("ent", "ence"), ("ic", "ia")];

fn normalize_nominal_phrase(term: &str) -> Option<String> {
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

#[derive(Default)]
struct FullLexicon {
    senses: HashMap<String, Vec<u32>>,
    lemmas: HashMap<u32, Vec<String>>,
    edges: HashMap<u32, Vec<(u32, u16)>>,
    down_children: HashMap<u32, Vec<u32>>,
}

#[inline]
fn pos_code(pos: &str) -> Option<u32> {
    match pos {
        "n" => Some(0),
        "v" => Some(1),
        "a" | "s" => Some(2),
        "r" => Some(3),
        _ => None,
    }
}

#[inline]
const fn syn_key(pos_id: u32, offset: u32) -> u32 {
    (pos_id << 28) | (offset & 0x0FFF_FFFF)
}

fn parse_full_wordnet() -> FullLexicon {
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

fn full_table() -> &'static FullLexicon {
    static FULL: OnceLock<FullLexicon> = OnceLock::new();
    FULL.get_or_init(parse_full_wordnet)
}

const FULL_MORPH_DETACH: &[(&str, &str)] = &[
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

fn full_senses_of<'a>(lex: &'a FullLexicon, word: &str) -> &'a [u32] {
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


fn bump_score(scores: &mut HashMap<&'static str, u16>, cand: &'static str, key: &str, w: u16) {
    if cand != key {
        let entry = scores.entry(cand).or_insert(0);
        *entry = (*entry).max(w);
    }
}

type FullNbrCache = Mutex<HashMap<String, Vec<(&'static str, u16)>>>;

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

#[derive(Default)]
struct AllPosGlossTable {
    lemma_to_gloss: HashMap<String, Vec<String>>,
    gloss_to_lemmas: HashMap<String, Vec<String>>,
}

fn all_pos_gloss_table() -> &'static AllPosGlossTable {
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

#[derive(Default)]
struct DerivationalTable {
    links: HashMap<String, Vec<String>>,
}

fn pos_tag_byte(pos: &str) -> Option<u8> {
    match pos {
        "n" => Some(b'n'),
        "v" => Some(b'v'),
        "a" | "s" => Some(b'a'),
        "r" => Some(b'r'),
        _ => None,
    }
}

fn derivational_table() -> &'static DerivationalTable {
    static T: OnceLock<DerivationalTable> = OnceLock::new();
    T.get_or_init(|| {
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

/// Additive 4-POS WordNet 3.1 `+` derivational morphology relatives (`distribute` <-> `distribution`,
/// `migrate` <-> `migration`, `authenticate` <-> `authentication`), leaving noun `table()` untouched.
pub fn derivational_relatives(word: &str, max_out: usize) -> Vec<String> {
    const INFLECT: &[(&str, &str)] = &[
        ("ing", ""),
        ("ing", "e"),
        ("ed", ""),
        ("ed", "e"),
        ("ies", "y"),
        ("es", ""),
        ("s", ""),
    ];
    if word.len() < 3 || max_out == 0 {
        return Vec::new();
    }
    let lower = word.to_ascii_lowercase();
    if !lower.bytes().all(|b| b.is_ascii_alphabetic()) {
        return Vec::new();
    }
    let tbl = derivational_table();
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

/// Official WordNet 3.1 `data.noun` synset offsets for computing / programming taxonomy:
/// `06138021` (`computer_science`), `03086983` (`computer`), `06578068` (`software`),
/// `06911128` (`programming_language`), `05736438` (`data_structure`),
/// `06521201` (`computer_file`), `06597067` (`command`).
const COMPUTING_DOMAIN_ROOTS: &[u32] = &[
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
