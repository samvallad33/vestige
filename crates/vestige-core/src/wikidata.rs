//! Packed Wikidata CC0 1.0 topological containment & composition graph
//! (`P17` country, `P131` admin-unit/location, `P195` collection, `P159` HQ, `P527` part/ingredient).

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

const DATA_TSV: &str = include_str!("../data/wikidata-cc0-4rel.tsv");

pub const DATA_SHA256: &str = "806a5ada7944c2f92fe355b577c1211c9e5b50580dd62b7ceb047e053eba0694";

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum EdgeRel {
    Country,
    LocatedIn,
    Collection,
    Headquarters,
    HasPart,
}

impl EdgeRel {
    fn from_code(code: &str) -> Self {
        match code {
            "P17" => Self::Country,
            "P195" => Self::Collection,
            "P159" => Self::Headquarters,
            "P527" => Self::HasPart,
            _ => Self::LocatedIn,
        }
    }
}

struct TopoGraph {
    fwd: HashMap<&'static str, Vec<(&'static str, EdgeRel, u16)>>,
    rev: HashMap<&'static str, Vec<(&'static str, EdgeRel, u16)>>,
    ambiguous_admin: HashSet<&'static str>,
}

fn graph() -> &'static TopoGraph {
    static G: OnceLock<TopoGraph> = OnceLock::new();
    G.get_or_init(|| {
        let mut fwd: HashMap<&'static str, Vec<(&'static str, EdgeRel, u16)>> = HashMap::new();
        let mut rev: HashMap<&'static str, Vec<(&'static str, EdgeRel, u16)>> = HashMap::new();
        let mut token_owners: HashMap<&'static str, Vec<&'static str>> = HashMap::new();
        let mut p17_countries: HashMap<&'static str, Vec<(&'static str, u16)>> = HashMap::new();
        for line in DATA_TSV.lines() {
            let mut it = line.split('\t');
            let (Some(src), Some(rel_str), Some(dst), Some(w_str)) =
                (it.next(), it.next(), it.next(), it.next())
            else {
                continue;
            };
            let rel = EdgeRel::from_code(rel_str);
            let w: u16 = w_str.parse().unwrap_or(15);
            if rel == EdgeRel::Country {
                let cs = p17_countries.entry(src).or_default();
                if let Some(existing) = cs.iter_mut().find(|(c, _)| *c == dst) {
                    existing.1 = existing.1.max(w);
                } else {
                    cs.push((dst, w));
                }
            }
            fwd.entry(src).or_default().push((dst, rel, w));
            rev.entry(dst).or_default().push((src, rel, w));
            if src.contains(' ') {
                for tok in src.split_ascii_whitespace() {
                    if tok.len() >= 5 && tok.bytes().all(|b| b.is_ascii_alphabetic()) {
                        let owners = token_owners.entry(tok).or_default();
                        if owners.len() <= 3 && !owners.contains(&src) {
                            owners.push(src);
                        }
                    }
                }
            }
        }
        for (tok, owners) in token_owners {
            if owners.len() <= 2 && !fwd.contains_key(tok) && crate::wordnet::senses(tok).is_empty()
            {
                let inherited: Vec<_> = owners
                    .into_iter()
                    .filter_map(|owner| fwd.get(owner))
                    .flatten()
                    .copied()
                    .collect();
                if !inherited.is_empty() {
                    fwd.insert(tok, inherited);
                }
            }
        }
        for list in fwd.values_mut().chain(rev.values_mut()) {
            list.sort_by(|a, b| {
                b.2.cmp(&a.2)
                    .then_with(|| a.0.cmp(b.0))
                    .then_with(|| a.1.cmp(&b.1))
            });
            list.dedup_by(|a, b| a.0 == b.0 && a.1 == b.1);
        }
        let mut ambiguous_admin: HashSet<&'static str> = HashSet::new();
        for (node, mut countries) in p17_countries {
            if countries.len() >= 2 {
                countries.sort_by_key(|a| std::cmp::Reverse(a.1));
                if let (Some(&(_, top_w)), Some(&(_, second_w))) =
                    (countries.first(), countries.get(1))
                    && top_w < second_w.saturating_mul(3)
                {
                    ambiguous_admin.insert(node);
                }
            }
        }
        TopoGraph {
            fwd,
            rev,
            ambiguous_admin,
        }
    })
}

fn resolve_source_key(g: &'static TopoGraph, entity: &str) -> Option<&'static str> {
    if let Some((&seed, _)) = g.fwd.get_key_value(entity) {
        return Some(seed);
    }
    let mut parts = entity.split_ascii_whitespace();
    let (Some(w0), Some(w1)) = (parts.next(), parts.next()) else {
        return None;
    };
    if w0.len() >= 4 && w1.len() >= 4 {
        if let Some((&seed, _)) = g.fwd.get_key_value(format!("{w0}{w1}").as_str()) {
            return Some(seed);
        }
        let mut dedup_w0 = String::with_capacity(w0.len());
        let mut prev_c = '\0';
        for ch in w0.chars() {
            if ch != prev_c || matches!(ch, 'a' | 'e' | 'i' | 'o' | 'u') {
                dedup_w0.push(ch);
            }
            prev_c = ch;
        }
        if dedup_w0 != w0
            && let Some((&seed, _)) = g.fwd.get_key_value(format!("{dedup_w0} {w1}").as_str())
        {
            return Some(seed);
        }
        if w1.chars().count() >= 5
            && let Some(stem) = w1
                .char_indices()
                .next_back()
                .and_then(|(idx, _)| w1.get(..idx))
            && let Some((&seed, _)) = g.fwd.get_key_value(format!("{w0}{stem}").as_str())
        {
            return Some(seed);
        }
    }
    None
}

/// True when `entity` exists as a source entity in the CC0 topological graph.
pub fn has_source(entity: &str) -> bool {
    resolve_source_key(graph(), entity).is_some()
}

/// Direct 1-hop typed outgoing edges (`src -> [(dst, rel)]`).
pub fn direct_typed_edges(entity: &str) -> Vec<(&'static str, EdgeRel)> {
    let g = graph();
    resolve_source_key(g, entity)
        .and_then(|seed| g.fwd.get(seed))
        .map_or_else(Vec::new, |edges| {
            edges
                .iter()
                .take(8)
                .map(|&(dst, rel, _)| (dst, rel))
                .collect()
        })
}

/// True if `node` is an ambiguous cross-country administrative label.
pub fn is_ambiguous_admin(node: &str) -> bool {
    graph().ambiguous_admin.contains(node)
}

/// Forward `1..=max_hops` topological containment closure (`entity -> container -> country`).
pub fn upward_containers(entity: &str, max_hops: usize) -> Vec<&'static str> {
    thread_local! {
        static CACHE: RefCell<HashMap<(String, usize), Vec<&'static str>>> =
            RefCell::new(HashMap::new());
    }
    let cache_key = (entity.to_string(), max_hops);
    if let Some(hit) = CACHE.with(|c| c.borrow().get(&cache_key).cloned()) {
        return hit;
    }
    let g = graph();
    let mut visited: Vec<&'static str> = Vec::new();
    if let Some(seed) = resolve_source_key(g, entity) {
        let mut frontier = vec![seed];
        for hop in 0..max_hops {
            let mut next = Vec::new();
            for &cur in &frontier {
                if hop > 0 && g.ambiguous_admin.contains(cur) {
                    continue;
                }
                if let Some(edges) = g.fwd.get(cur) {
                    for &(dst, _, _) in edges.iter().take(6) {
                        if dst != entity && !visited.contains(&dst) {
                            visited.push(dst);
                            next.push(dst);
                        }
                    }
                }
            }
            if next.is_empty() {
                break;
            }
            frontier = next;
        }
        visited.sort_unstable();
        visited.dedup();
    }
    CACHE.with(|c| {
        let mut m = c.borrow_mut();
        if m.len() >= 32_768 {
            m.clear();
        }
        m.insert(cache_key, visited.clone());
    });
    visited
}

/// Inverse 1-hop contained members capped to `max_out` highest-sitelink entries.
pub fn direct_instances_of(container: &str, max_out: usize) -> Vec<&'static str> {
    graph().rev.get(container).map_or_else(Vec::new, |edges| {
        edges.iter().take(max_out).map(|&(src, _, _)| src).collect()
    })
}
