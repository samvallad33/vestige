use super::*;

impl LocalPprGraph {
    pub(super) fn new(cap: usize) -> Self {
        Self {
            labels: Vec::with_capacity(cap),
            index: BTreeMap::new(),
            global_deg: Vec::with_capacity(cap),
            adj: Vec::with_capacity(cap),
        }
    }

    pub(super) fn intern(&mut self, label: &str, est_deg: u32, max_nodes: usize) -> Option<u32> {
        if let Some(&id) = self.index.get(label) {
            if est_deg > self.global_deg[id as usize] {
                self.global_deg[id as usize] = est_deg;
            }
            return Some(id);
        }
        if self.labels.len() >= max_nodes {
            return None;
        }
        let id = self.labels.len() as u32;
        self.labels.push(label.to_string());
        self.index.insert(label.to_string(), id);
        self.global_deg.push(est_deg.max(1));
        self.adj.push(Vec::new());
        Some(id)
    }

    #[inline]
    pub(super) fn degree(&self, u: u32) -> u32 {
        self.global_deg
            .get(u as usize)
            .copied()
            .unwrap_or(1)
            .max(self.adj.get(u as usize).map_or(1, |v| v.len() as u32))
    }

    /// Normalize raw undirected/directed edge weights by `w_tilde = w / sqrt(deg(u) * deg(v))` and row-normalize each node's outgoing distribution (leaking deficit mass when a node connects only into high-degree hubs).
    pub(super) fn finalize_symmetric_transitions(&mut self, raw_edges: &BTreeMap<(u32, u32), i64>) {
        let n = self.labels.len();
        let mut temp: Vec<Vec<(u32, i64)>> = vec![Vec::new(); n];
        for (&(u, v), &w_raw) in raw_edges {
            if u == v || w_raw <= 0 || (u as usize) >= n || (v as usize) >= n {
                continue;
            }
            let du = self.degree(u) as u64;
            let dv = self.degree(v) as u64;
            let geom = isqrt_u64(du.saturating_mul(dv)).max(1) as i64;
            let w_scaled = ((w_raw as i128 * 8) / (geom as i128)) as i64;
            if w_scaled > 0 {
                temp[u as usize].push((v, w_scaled));
            }
        }
        for (u, edges) in temp.into_iter().enumerate() {
            let row_sum: i64 = edges
                .iter()
                .map(|&(_, w)| w)
                .fold(0i64, i64::saturating_add);
            if row_sum <= 0 {
                continue;
            }
            // Floor denominator at `ONE` so lone transitions into mega-hubs attenuate cleanly.
            let denom = row_sum.max(ONE);
            let mut norm: Vec<(u32, i64)> = edges
                .into_iter()
                .filter_map(|(v, w)| {
                    let wn = q16_div(w, denom);
                    (wn > 0).then_some((v, wn))
                })
                .collect();
            norm.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            self.adj[u] = norm;
        }
    }
}

/// Estimated lexicon degree for a word across WordNet, ConceptNet, Roget, and Wikidata.
pub(super) fn estimate_lexicon_degree(word: &str) -> u32 {
    let wn_senses = crate::wordnet::senses(word).len() as u32;
    let wn_nbrs = crate::wordnet::full_lexicon_neighbors(word).len() as u32;
    let syn_back = crate::wordnet::synsets_with_gloss(word).len() as u32;
    if wn_senses >= 14 {
        return PPR_HUB_SINK_DEG + wn_senses * 32;
    }
    (wn_senses * 8)
        .saturating_add(wn_nbrs)
        .saturating_add(syn_back * 2)
        .max(2)
}

/// Anderson-Chung-Lang sparse residual Push-PPR (`Q16.16`) with `deg > 2048` hub-sink cap.
pub(super) fn sparse_push_ppr_q16(
    graph: &LocalPprGraph,
    seeds: &[(u32, i64)],
    eps_q16: i64,
    max_pushes: usize,
) -> Vec<(u32, i64)> {
    let mut p: BTreeMap<u32, i64> = BTreeMap::new();
    let mut r: BTreeMap<u32, i64> = BTreeMap::new();
    let mut queue: VecDeque<u32> = VecDeque::new();
    let mut in_queue: DetHashSet<u32> = DetHashSet::default();

    for &(u, mass) in seeds {
        if mass <= 0 || (u as usize) >= graph.labels.len() {
            continue;
        }
        *r.entry(u).or_insert(0) += mass;
        if in_queue.insert(u) {
            queue.push_back(u);
        }
    }

    let mut pushes = 0usize;
    while let Some(u) = queue.pop_front() {
        in_queue.remove(&u);
        if pushes >= max_pushes {
            break;
        }
        let ru = r.get(&u).copied().unwrap_or(0);
        if ru < eps_q16 {
            continue;
        }
        pushes += 1;
        *p.entry(u).or_insert(0) += q16_mul(PPR_ONE_MINUS_C_Q16, ru);
        r.insert(u, 0);

        // Hard hub-sink cap: mega-hubs absorb `(1 - c) * ru` and NEVER emit forward.
        if graph.degree(u) > PPR_HUB_SINK_DEG {
            continue;
        }
        let push_mass = q16_mul(PPR_C_Q16, ru);
        if push_mass <= 0 {
            continue;
        }
        for &(v, w_q16) in &graph.adj[u as usize] {
            let delta = q16_mul(push_mass, w_q16);
            if delta <= 0 {
                continue;
            }
            let rv = r.entry(v).or_insert(0);
            *rv += delta;
            if *rv >= eps_q16 && in_queue.insert(v) {
                queue.push_back(v);
            }
        }
    }

    let mut out: Vec<(u32, i64)> = p.into_iter().filter(|&(_, v)| v > 0).collect();
    out.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    out
}

/// Build a query-local multi-relational concept graph (WordNet 3.1 + ConceptNet 5.7 + Roget 1911 + Wikidata CC0, `<= 200` nodes) and run degree-normalized Push-PPR.
pub(super) fn query_local_push_ppr(ix: &Index, q_words: &[String]) -> Vec<(String, i64)> {
    if q_words.is_empty() {
        return Vec::new();
    }
    let mut graph = LocalPprGraph::new(PPR_MAX_NODES);
    let mut raw_edges: BTreeMap<(u32, u32), i64> = BTreeMap::new();
    let mut raw_seeds: Vec<(u32, i64)> = Vec::new();
    let n_docs = (ix.t_own_stats.n as u64).max(ix.turns.len() as u64).max(1);

    let add_undirected = |g: &mut LocalPprGraph,
                          edges: &mut BTreeMap<(u32, u32), i64>,
                          u: u32,
                          nbr: &str,
                          w: i64| {
        let clean = clean_word_lower(nbr);
        if clean.chars().count() < 3 || !is_content(&clean) {
            return;
        }
        let deg = estimate_lexicon_degree(&clean);
        if let Some(v) = g.intern(&clean, deg, PPR_MAX_NODES)
            && v != u
        {
            let e_uv = edges.entry((u, v)).or_insert(0);
            *e_uv = (*e_uv).max(w);
            let e_vu = edges.entry((v, u)).or_insert(0);
            *e_vu = (*e_vu).max(w);
        }
    };

    // Seed nodes with `v_i = IDF(q_k) / max(|senses(q_k)|, 1)`.
    for qw in q_words.iter().take(10) {
        let deg = estimate_lexicon_degree(qw);
        let Some(uid) = graph.intern(qw, deg, PPR_MAX_NODES) else {
            break;
        };
        let idf = ix
            .vocab
            .get(qw)
            .and_then(|vid| ix.t_own_stats.df.get(&vid).copied())
            .map_or(ONE, |df| idf_q16(n_docs, df).max(ONE >> 1));
        let sense_div = (crate::wordnet::senses(qw).len() as i64).clamp(1, 8);
        raw_seeds.push((uid, (idf / sense_div).max(ONE >> 3)));
    }

    // Expand 1-hop multi-relational neighborhood around seeds, then light 2-hop cross-links.
    let seed_ids: Vec<u32> = raw_seeds.iter().map(|&(u, _)| u).collect();
    for &uid in &seed_ids {
        let w = graph.labels[uid as usize].clone();
        if graph.degree(uid) > PPR_HUB_SINK_DEG {
            continue;
        }
        // WordNet 3.1: full 4-POS lexicon neighbors + upward hypernyms + gloss tokens.
        for (nbr, rel_w) in crate::wordnet::full_lexicon_neighbors(&w)
            .into_iter()
            .take(10)
        {
            let w_q16 = (i64::from(rel_w) * ONE) / 100;
            add_undirected(&mut graph, &mut raw_edges, uid, nbr, w_q16);
        }
        for hyp in crate::wordnet::upward_hypernyms(&w, 2).into_iter().take(6) {
            add_undirected(&mut graph, &mut raw_edges, uid, hyp, 49_152);
        }
        if (1..=5).contains(&crate::wordnet::senses(&w).len()) {
            for gt in crate::wordnet::gloss_tokens_of(&w).into_iter().take(6) {
                add_undirected(&mut graph, &mut raw_edges, uid, gt, 40_960);
            }
        }
        // ConceptNet 5.7: reciprocal 2-hop + direct 1-hop assertions.
        for (nbr, sc) in crate::conceptnet::reciprocal_two_hop_neighbors(&w, 8) {
            let w_q16 = ((i64::from(sc) * ONE) / 200).clamp(16_384, ONE);
            add_undirected(&mut graph, &mut raw_edges, uid, nbr, w_q16);
        }
        // Roget 1911: conceptual head/semicolon neighbors.
        for (nbr, sc) in crate::roget::conceptual_neighbors(&w, 6) {
            let w_q16 = ((i64::from(sc) * ONE) / 120).clamp(16_384, 52_428);
            add_undirected(&mut graph, &mut raw_edges, uid, nbr, w_q16);
        }
        // Wikidata CC0: upward containers + direct typed edges.
        for cont in crate::wikidata::upward_containers(&w, 2)
            .into_iter()
            .take(5)
        {
            for part in cont.split_ascii_whitespace() {
                add_undirected(&mut graph, &mut raw_edges, uid, part, 52_428);
            }
        }
        for (dst, _) in crate::wikidata::direct_typed_edges(&w).into_iter().take(5) {
            for part in dst.split_ascii_whitespace() {
                add_undirected(&mut graph, &mut raw_edges, uid, part, 55_706);
            }
        }
    }

    // Light 2-hop bridge closure among existing non-hub frontier nodes (no new node explosion).
    let hop1_end = graph.labels.len().min(64);
    for uid_usize in seed_ids.len()..hop1_end {
        let uid = uid_usize as u32;
        if graph.degree(uid) > PPR_HUB_SINK_DEG {
            continue;
        }
        let w = graph.labels[uid_usize].clone();
        for (nbr, rel_w) in crate::wordnet::full_lexicon_neighbors(&w)
            .into_iter()
            .take(5)
        {
            if let Some(&vid) = graph.index.get(nbr)
                && vid != uid
            {
                let w_q16 = (i64::from(rel_w) * HALF) / 100;
                let e_uv = raw_edges.entry((uid, vid)).or_insert(0);
                *e_uv = (*e_uv).max(w_q16);
                let e_vu = raw_edges.entry((vid, uid)).or_insert(0);
                *e_vu = (*e_vu).max(w_q16);
            }
        }
    }

    graph.finalize_symmetric_transitions(&raw_edges);

    // Normalize seed mass to sum to `ONE`.
    let seed_sum: i64 = raw_seeds
        .iter()
        .map(|&(_, m)| m)
        .fold(0i64, i64::saturating_add)
        .max(1);
    let norm_seeds: Vec<(u32, i64)> = raw_seeds
        .into_iter()
        .map(|(u, m)| (u, q16_div(m, seed_sum).max(1)))
        .collect();

    let ranked = sparse_push_ppr_q16(&graph, &norm_seeds, PPR_EPS_Q16, PPR_MAX_PUSHES);
    let seed_set: DetHashSet<u32> = seed_ids.into_iter().collect();
    ranked
        .into_iter()
        .filter(|&(u, _)| !seed_set.contains(&u))
        .take(20)
        .map(|(u, sc)| (graph.labels[u as usize].clone(), sc))
        .collect()
}
