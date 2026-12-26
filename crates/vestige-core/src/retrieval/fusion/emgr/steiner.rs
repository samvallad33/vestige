use super::*;

// 3. FLOWREADER BRIDGE KERNEL + EXACT BITMASK QUEST DPBF GROUP STEINER TREE

#[derive(Clone, Copy)]
pub(super) enum SteinerParent {
    Empty,
    Terminal,
    Grow { prev_node: u16 },
    Merge { left_mask: u8, right_mask: u8 },
}

/// Extract minimum-cost connected cross-session hop turns using exact bitmask QUEST DPBF Group Steiner Tree (`l <= 5` terminal groups, bounded `<= 2048` pops) enhanced with the FlowReader moderate-overlap bridge kernel `p_uv = c_uv * sqrt(1 - c_uv^2)`.
pub(super) fn extract_quest_steiner_turns(
    ix: &Index,
    plan: &QueryPlan,
    emgr_scores: &[(usize, i64)],
    cand_sessions: &[usize],
) -> Vec<usize> {
    if emgr_scores.is_empty() || cand_sessions.is_empty() {
        return Vec::new();
    }

    // 1. Select up to STEINER_MAX_TURNS declarative turns across Top-10 candidate sessions.
    let score_map: BTreeMap<usize, i64> = emgr_scores.iter().copied().collect();
    let mut sess_list: Vec<usize> = Vec::new();
    let mut sess_set: BTreeSet<usize> = BTreeSet::new();
    for &si in cand_sessions.iter().take(MAX_CAND_SESSIONS) {
        if si < ix.session_turns.len() && sess_set.insert(si) {
            sess_list.push(si);
        }
    }
    if sess_list.is_empty() {
        return Vec::new();
    }

    let mut scored_turns: Vec<(usize, i64)> = Vec::new();
    for &si in &sess_list {
        for &ti in &ix.session_turns[si] {
            let tr = &ix.turns[ti];
            if tr.is_backchannel || turn_is_superseded(ix, ti) {
                continue;
            }
            let sc = score_map.get(&ti).copied().unwrap_or(0);
            scored_turns.push((ti, sc));
        }
    }
    scored_turns.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored_turns.truncate(STEINER_MAX_TURNS);
    if scored_turns.len() < 2 {
        return Vec::new();
    }

    let n_turns_local = scored_turns.len();
    let turn_ids: Vec<usize> = scored_turns.iter().map(|&(ti, _)| ti).collect();
    let mut turn_to_node: DetHashMap<usize, usize> = DetHashMap::default();
    for (idx, &ti) in turn_ids.iter().enumerate() {
        turn_to_node.insert(ti, idx);
    }

    // 2. Build per-turn bridge entity/rare-content sets and select shared Entity nodes V_E.
    let n_corpus_turns = (ix.turns.len() as u32).max(1);
    let max_bridge_df = (n_corpus_turns / 3).max(2);
    let stop = stopwords();

    let mut q_term_ids: DetHashSet<u32> = DetHashSet::default();
    for qt in &plan.terms {
        if !plan.excluded_ids.contains(&qt.id) {
            q_term_ids.insert(qt.id);
        }
    }

    let mut turn_ent_sets: Vec<DetHashSet<u32>> = vec![DetHashSet::default(); n_turns_local];
    let mut ent_postings: DetHashMap<u32, Vec<usize>> = DetHashMap::default();
    for (local, &ti) in turn_ids.iter().enumerate() {
        let tr = &ix.turns[ti];
        for &eid in tr
            .entities
            .iter()
            .chain(tr.coref_entities.iter())
            .chain(tr.content.iter())
        {
            if plan.excluded_ids.contains(&eid) {
                continue;
            }
            let is_q = q_term_ids.contains(&eid);
            let is_ent = tr.entities.contains(&eid) || tr.coref_entities.contains(&eid);
            let df = ix.t_own_stats.df.get(&eid).copied().unwrap_or(1);
            if !is_q && !is_ent && df > max_bridge_df {
                continue;
            }
            if let Some(name) = ix.vocab.names.get(eid as usize) {
                let clean = name.strip_prefix("\u{1}ent:").unwrap_or(name.as_str());
                if clean.len() < 2 || stop.contains(clean) {
                    continue;
                }
            }
            if turn_ent_sets[local].insert(eid) {
                ent_postings.entry(eid).or_default().push(local);
            }
        }
    }

    // Rank shared entities (degree >= 2 or query-matched) by IC and cap at STEINER_MAX_ENTS.
    let mut cand_ents: Vec<(u32, u64)> = ent_postings
        .iter()
        .filter(|&(eid, posts)| posts.len() >= 2 || q_term_ids.contains(eid))
        .map(|(&eid, _)| {
            let df = ix.t_own_stats.df.get(&eid).copied().unwrap_or(1);
            (eid, aspect_ic_q16(df, n_corpus_turns))
        })
        .collect();
    cand_ents.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    cand_ents.truncate(STEINER_MAX_ENTS);

    let ent_offset = n_turns_local;
    let n_ents = cand_ents.len();
    let sess_offset = ent_offset + n_ents;
    let n_sess = sess_list.len();
    let n_total = sess_offset + n_sess;

    let mut ent_to_node: DetHashMap<u32, usize> = DetHashMap::default();
    for (idx, &(eid, _)) in cand_ents.iter().enumerate() {
        ent_to_node.insert(eid, ent_offset + idx);
    }
    let mut sess_to_node: DetHashMap<usize, usize> = DetHashMap::default();
    for (idx, &si) in sess_list.iter().enumerate() {
        sess_to_node.insert(si, sess_offset + idx);
    }

    // 3. Build undirected positive-cost adjacency lists.
    let mut adj: Vec<Vec<(usize, i64)>> = vec![Vec::new(); n_total];
    let mut add_edge = |u: usize, v: usize, cost: i64| {
        if u == v {
            return;
        }
        let c = cost.max(1);
        adj[u].push((v, c));
        adj[v].push((u, c));
    };

    // 3a. Turn <-> Entity edges (`1 / (word_dist + 1)` proximity cost + degree damping).
    for &(eid, _) in &cand_ents {
        let e_node = ent_to_node[&eid];
        let Some(posts) = ent_postings.get(&eid) else {
            continue;
        };
        let local_deg = posts.len() as u64;
        let deg_damp = mul_q16(STEINER_BRIDGE_BASE_Q16, ilog2_q16(1 + local_deg).max(ONE))
            .clamp(STEINER_CHRONO_COST_Q16, 2 * ONE);
        for &local_t in posts {
            let ti = turn_ids[local_t];
            let tr = &ix.turns[ti];
            let mut min_dist: i64 = 8;
            if q_term_ids.contains(&eid) {
                min_dist = 0;
            } else {
                let mut e_pos: Option<usize> = None;
                let mut q_pos: Option<usize> = None;
                for (pos, &(ex_id, st_id)) in tr.seq.iter().enumerate() {
                    if ex_id == eid || st_id == eid {
                        e_pos = Some(pos);
                    }
                    if q_term_ids.contains(&ex_id) || q_term_ids.contains(&st_id) {
                        q_pos = Some(pos);
                    }
                    if let (Some(ep), Some(qp)) = (e_pos, q_pos) {
                        min_dist = min_dist.min(ep.abs_diff(qp) as i64);
                    }
                }
            }
            let prox = ONE / (min_dist + 1);
            let prox_cost = (ONE - prox.min(ONE - 4_096)).max(4_096);
            let edge_cost = (prox_cost + (deg_damp >> 1)).max(4_096);
            add_edge(local_t, e_node, edge_cost);
        }
    }

    // 3b. Chronological t <-> t+1 edges within the same session.
    for &si in &sess_list {
        let members = &ix.session_turns[si];
        for pair in members.windows(2) {
            let (t_a, t_b) = (pair[0], pair[1]);
            if let (Some(&na), Some(&nb)) = (turn_to_node.get(&t_a), turn_to_node.get(&t_b)) {
                let is_qa = ix.turns[t_a].is_question && !ix.turns[t_b].is_question;
                let cost = if is_qa {
                    STEINER_ADJ_PAIR_COST_Q16
                } else {
                    STEINER_CHRONO_COST_Q16
                };
                add_edge(na, nb, cost);
            }
        }
    }

    // 3c. Cross-session Turn <-> Turn bridge edges weighted by FlowReader moderate-overlap kernel.
    let mut bridge_pairs: BTreeSet<(usize, usize)> = BTreeSet::new();
    for &(eid, _) in &cand_ents {
        let Some(posts) = ent_postings.get(&eid) else {
            continue;
        };
        if posts.len() < 2 || posts.len() > 12 {
            continue;
        }
        for i in 0..posts.len() {
            let u = posts[i];
            let su = ix.turns[turn_ids[u]].session;
            for &v in &posts[(i + 1)..] {
                let sv = ix.turns[turn_ids[v]].session;
                if su == sv {
                    continue;
                }
                let pair = if u < v { (u, v) } else { (v, u) };
                if !bridge_pairs.insert(pair) {
                    continue;
                }
                let set_u = &turn_ent_sets[u];
                let set_v = &turn_ent_sets[v];
                let inter = set_u.intersection(set_v).count() as i64;
                let union = (set_u.len() + set_v.len()).saturating_sub(inter as usize) as i64;
                if inter > 0 && union > 0 {
                    let c_uv = div_q16(inter, union).clamp(0, ONE);
                    let p_uv = flowreader_bridge_kernel_q16(c_uv);
                    if p_uv > 0 {
                        let cost =
                            (ONE - p_uv + STEINER_CHRONO_COST_Q16).max(STEINER_CHRONO_COST_Q16);
                        add_edge(u, v, cost);
                    }
                }
            }
        }
    }

    // 3d. Turn <-> Session hub fallback edges.
    for (local, &ti) in turn_ids.iter().enumerate() {
        if let Some(&s_node) = sess_to_node.get(&ix.turns[ti].session) {
            add_edge(local, s_node, STEINER_SESSION_HUB_COST_Q16);
        }
    }

    // Deduplicate & sort adjacency lists for deterministic relaxation order.
    for edges in &mut adj {
        edges.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        edges.dedup_by(|a, b| a.0 == b.0);
    }

    // 4. Partition query aspects into l <= 5 terminal groups T_0..T_{l-1}.
    let mut group_terms: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
    let mut group_ic: BTreeMap<usize, u64> = BTreeMap::new();
    for qt in &plan.terms {
        if plan.excluded_ids.contains(&qt.id) {
            continue;
        }
        let Some(g) = qt.group else {
            continue;
        };
        group_terms.entry(g).or_default().push(qt.id);
        let df = ix.t_own_stats.df.get(&qt.id).copied().unwrap_or(1);
        let ic = aspect_ic_q16(df, n_corpus_turns);
        let entry = group_ic.entry(g).or_insert(0);
        if ic > *entry {
            *entry = ic;
        }
    }

    let mut ranked_groups: Vec<(usize, u64)> = group_ic.into_iter().collect();
    ranked_groups.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut terminal_groups: Vec<Vec<usize>> = Vec::new();
    for (g, _) in ranked_groups {
        if terminal_groups.len() >= STEINER_MAX_GROUPS {
            break;
        }
        let Some(tids) = group_terms.get(&g) else {
            continue;
        };
        let mut nodes: BTreeSet<usize> = BTreeSet::new();
        for (local, &ti) in turn_ids.iter().enumerate() {
            let tr = &ix.turns[ti];
            if tids.iter().any(|id| {
                tr.content.contains(id)
                    || tr.entities.contains(id)
                    || tr.coref_entities.contains(id)
            }) {
                nodes.insert(local);
            }
        }
        if !nodes.is_empty() {
            terminal_groups.push(nodes.into_iter().collect());
        }
    }
    if terminal_groups.len() < 2 {
        return Vec::new();
    }

    // 5. Run exact bitmask DPBF Group Steiner (`BinaryHeap`, bounded <= STEINER_MAX_POPS).
    let l = terminal_groups.len();
    let full_mask: u8 = (1u8 << l) - 1;
    let inf: i64 = i64::MAX / 4;
    let mut best_cost: Vec<[i64; STEINER_MASK_SLOTS]> = vec![[inf; STEINER_MASK_SLOTS]; n_total];
    let mut parent: Vec<[SteinerParent; STEINER_MASK_SLOTS]> =
        vec![[SteinerParent::Empty; STEINER_MASK_SLOTS]; n_total];
    let mut heap: BinaryHeap<Reverse<(i64, u16, u8)>> = BinaryHeap::new();

    for (gi, group_nodes) in terminal_groups.iter().enumerate() {
        let mask: u8 = 1u8 << gi;
        for &v in group_nodes {
            if best_cost[v][mask as usize] > 0 {
                best_cost[v][mask as usize] = 0;
                parent[v][mask as usize] = SteinerParent::Terminal;
                heap.push(Reverse((0, v as u16, mask)));
            }
        }
    }

    let mut pops: usize = 0;
    let mut solution_roots: Vec<usize> = Vec::new();
    let mut best_full_cost: i64 = inf;

    while pops < STEINER_MAX_POPS {
        let Some(Reverse((cost, v_u16, mask))) = heap.pop() else {
            break;
        };
        let v = v_u16 as usize;
        if cost > best_cost[v][mask as usize] {
            continue;
        }
        pops += 1;

        if mask == full_mask {
            if best_full_cost == inf {
                best_full_cost = cost;
            }
            if cost > best_full_cost {
                break;
            }
            if !solution_roots.contains(&v) {
                solution_roots.push(v);
                if solution_roots.len() >= 2 {
                    break;
                }
            }
            continue;
        }

        // Grow along incident edges.
        for &(u, e_cost) in &adj[v] {
            let nc = cost.saturating_add(e_cost);
            if nc < best_cost[u][mask as usize] {
                best_cost[u][mask as usize] = nc;
                parent[u][mask as usize] = SteinerParent::Grow { prev_node: v_u16 };
                heap.push(Reverse((nc, u as u16, mask)));
            }
        }

        // Merge with disjoint masks rooted at the same vertex v.
        for m2 in 1..=full_mask {
            if (mask & m2) != 0 {
                continue;
            }
            let c2 = best_cost[v][m2 as usize];
            if c2 >= inf {
                continue;
            }
            let merged = mask | m2;
            let nc = cost.saturating_add(c2);
            if nc < best_cost[v][merged as usize] {
                best_cost[v][merged as usize] = nc;
                parent[v][merged as usize] = SteinerParent::Merge {
                    left_mask: mask,
                    right_mask: m2,
                };
                heap.push(Reverse((nc, v_u16, merged)));
            }
        }
    }

    if solution_roots.is_empty() {
        return Vec::new();
    }

    // 6. Iteratively unwind parent pointers to extract V* intersect V_T.
    let mut extracted_turns: DetHashSet<usize> = DetHashSet::default();
    for root in solution_roots {
        let mut stack: Vec<(usize, u8)> = vec![(root, full_mask)];
        let mut visited_states: DetHashSet<(usize, u8)> = DetHashSet::default();
        while let Some((node, mask)) = stack.pop() {
            if !visited_states.insert((node, mask)) {
                continue;
            }
            if node < n_turns_local {
                extracted_turns.insert(turn_ids[node]);
            }
            match parent[node][mask as usize] {
                SteinerParent::Empty | SteinerParent::Terminal => {}
                SteinerParent::Grow { prev_node } => {
                    stack.push((prev_node as usize, mask));
                }
                SteinerParent::Merge {
                    left_mask,
                    right_mask,
                } => {
                    stack.push((node, left_mask));
                    stack.push((node, right_mask));
                }
            }
        }
    }

    let mut out: Vec<usize> = extracted_turns.into_iter().collect();
    out.sort_by(|&a, &b| {
        let sa = score_map.get(&a).copied().unwrap_or(0);
        let sb = score_map.get(&b).copied().unwrap_or(0);
        sb.cmp(&sa).then_with(|| a.cmp(&b))
    });
    out
}
