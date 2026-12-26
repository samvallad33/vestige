use super::{
    BTreeSet, CircuitConflict, CircuitHit, CircuitProof, CircuitQuery, CircuitResponse, ENGINE_ID,
    EpistemicDiagnostic, HashSet, KnowledgeNode, PacketAdmission, PoisonError, Q16_ONE,
    Q16_ONE_U32, Storage, Utc, Value, active_simd_isa, cache_registry,
    destructive_interference_admit, dot_i32_postings, empty_circuit_response, intersect_sorted_u32,
    json, mdl_setup_turn_bits, prove_premise_coverage, round_clamped_i64, sync_cache,
    tokenize_query_terms,
};

pub fn query_circuit(storage: &Storage, req: &CircuitQuery<'_>) -> CircuitResponse {
    let terms = tokenize_query_terms(req.query);
    let simd = active_simd_isa().to_string();
    if req.query.trim().is_empty() {
        return empty_circuit_response("empty_query", Vec::new(), simd, 0);
    }

    let dir = storage.data_dir().to_path_buf();
    let mut reg = cache_registry()
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let cache = reg.entry(dir).or_default();
    let cache = sync_cache(cache, storage, req.labile_ids, req.scope);
    let n = cache.nodes.len();
    if n == 0 {
        return empty_circuit_response(
            "abstain_empty_store",
            terms,
            simd,
            cache.zset.weights.len(),
        );
    }

    let now = req.valid_at.unwrap_or_else(Utc::now);
    let scope_set = req.scope.and_then(|sc| cache.scope_ids.get(sc));
    let mut allowed = vec![false; n];
    for node in &cache.nodes {
        if !scope_set.is_none_or(|set| set.contains(&node.id)) {
            continue;
        }
        if !req.include_superseded && node.retired {
            continue;
        }
        if let Some(check_ts) = req.valid_at
            && (node.node.valid_from.is_some_and(|t| t > check_ts)
                || node.node.valid_until.is_some_and(|t| t <= check_ts))
        {
            continue;
        }
        if let Some(slot) = allowed.get_mut(node.idx as usize) {
            *slot = true;
        }
    }

    let mut idf_weights: Vec<i32> = Vec::with_capacity(terms.len());
    let mut term_postings: Vec<&[u32]> = Vec::with_capacity(terms.len());
    let mut matched_terms_global: BTreeSet<String> = BTreeSet::new();
    let mut in_candidate = vec![false; n];
    let mut candidates: Vec<u32> = Vec::new();

    let n_f64 = f64::from(u32::try_from(n).unwrap_or(u32::MAX));
    for t in &terms {
        if let Some(list) = cache.postings.get(t) {
            let df = f64::from(u32::try_from(list.len().max(1)).unwrap_or(u32::MAX));
            let idf = (((n_f64 + 1.0) / df).ln() + 1.0) * 1024.0;
            idf_weights
                .push(i32::try_from(round_clamped_i64(idf, 256.0, 16_384.0)).unwrap_or(16_384));
            term_postings.push(list.as_slice());
            if list
                .iter()
                .any(|&idx| allowed.get(idx as usize).copied().unwrap_or(false))
            {
                matched_terms_global.insert(t.clone());
            }
            for &idx in list {
                if let Some(slot) = in_candidate.get_mut(idx as usize)
                    && !*slot
                {
                    *slot = true;
                    candidates.push(idx);
                }
            }
        } else {
            idf_weights.push(1024);
            term_postings.push(&[]);
        }
    }

    let mut conjunctive_bonus = vec![0i64; n];
    if term_postings.len() >= 2 {
        let mut non_empty: Vec<&[u32]> = term_postings
            .iter()
            .copied()
            .filter(|p| !p.is_empty())
            .collect();
        non_empty.sort_by_key(|p| p.len());
        if let (Some(p0), Some(p1)) = (non_empty.first(), non_empty.get(1)) {
            for idx in intersect_sorted_u32(p0, p1) {
                if let Some(slot) = conjunctive_bonus.get_mut(idx as usize) {
                    *slot = Q16_ONE / 2;
                }
            }
        }
    }

    let mut source_current = vec![0i64; n];
    let mut tf_vec = vec![0i32; terms.len()];
    for &idx in &candidates {
        let Some(node) = cache.nodes.get(idx as usize) else {
            continue;
        };
        for (ti, t) in terms.iter().enumerate() {
            if let Some(slot) = tf_vec.get_mut(ti) {
                *slot = node.tokens.get(t).copied().unwrap_or(0).min(8);
            }
        }
        let dot = dot_i32_postings(&idf_weights, &tf_vec);
        let boost = conjunctive_bonus.get(idx as usize).copied().unwrap_or(0);
        if let Some(slot) = source_current.get_mut(idx as usize) {
            *slot = (dot * 8).saturating_add(boost);
        }
    }

    let stara_pool: Vec<KnowledgeNode> = if n <= 250 {
        cache
            .nodes
            .iter()
            .filter(|nd| allowed.get(nd.idx as usize).copied().unwrap_or(false))
            .map(|nd| nd.node.clone())
            .collect()
    } else {
        let mut ranked_cands: Vec<(usize, i64)> = candidates
            .iter()
            .filter(|&&idx| allowed.get(idx as usize).copied().unwrap_or(false))
            .map(|&idx| {
                (
                    idx as usize,
                    source_current.get(idx as usize).copied().unwrap_or(0),
                )
            })
            .collect();
        let cand_cmp =
            |a: &(usize, i64), b: &(usize, i64)| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0));
        if ranked_cands.len() > 96 {
            ranked_cands.select_nth_unstable_by(96, cand_cmp);
            if let Some(head) = ranked_cands.get_mut(..96) {
                head.sort_by(cand_cmp);
            }
            ranked_cands.truncate(96);
        } else {
            ranked_cands.sort_by(cand_cmp);
        }
        let mut pool_seen = vec![false; n];
        let mut pool_idx: Vec<usize> = Vec::with_capacity(160);
        for &(i, _) in &ranked_cands {
            if let Some(seen) = pool_seen.get_mut(i)
                && !*seen
            {
                *seen = true;
                pool_idx.push(i);
                if pool_idx.len() >= 160 {
                    break;
                }
            }
            if let Some(adj_i) = cache.adj.get(i) {
                for e in adj_i.iter().take(4) {
                    let nbr = e.to as usize;
                    if allowed.get(nbr).copied().unwrap_or(false)
                        && let Some(seen) = pool_seen.get_mut(nbr)
                        && !*seen
                    {
                        *seen = true;
                        pool_idx.push(nbr);
                        if pool_idx.len() >= 160 {
                            break;
                        }
                    }
                }
            }
            if pool_idx.len() >= 160 {
                break;
            }
        }
        pool_idx.sort_unstable();
        pool_idx
            .into_iter()
            .filter_map(|i| cache.nodes.get(i).map(|nd| nd.node.clone()))
            .collect()
    };
    if !stara_pool.is_empty() {
        let stara_hits = crate::tools::recall::rank_loaded_nodes_preloaded(
            &stara_pool,
            Some(&cache.links_by_id),
            &cache.receipts,
            None,
            req.query,
            req.top_k.saturating_mul(4).max(24),
        );
        for (rk, (id, sc)) in stara_hits.into_iter().enumerate() {
            if let Some(&idx) = cache.id_to_idx.get(&id) {
                let rank_i64 = i64::try_from(rk).unwrap_or(i64::MAX - 1);
                let rank_q = ((Q16_ONE * 2) / (1 + rank_i64)).max(4_096);
                let sc_q = round_clamped_i64(
                    f64::from(sc.clamp(0.0, 4.0)) * f64::from(Q16_ONE_U32) * 0.25,
                    0.0,
                    f64::from(i32::MAX),
                );
                if let Some(slot) = source_current.get_mut(idx as usize) {
                    *slot = slot.saturating_add(rank_q).saturating_add(sc_q);
                }
            }
        }
    }

    let mut voltage = vec![0i64; n];
    let mut sink_admittance = vec![0i64; n];
    let mut parent_witness: Vec<Option<(u32, usize)>> = vec![None; n];

    for node in &cache.nodes {
        let i = node.idx as usize;
        let currently_valid = node.node.valid_from.is_none_or(|t| t <= now)
            && node.node.valid_until.is_none_or(|t| t > now);
        let g_sink =
            if !allowed.get(i).copied().unwrap_or(false) || node.retired || !currently_valid {
                0
            } else if node.labile {
                Q16_ONE / 8
            } else {
                let stab_q = round_clamped_i64(
                    node.node.retention_strength.clamp(0.25, 1.0) * f64::from(Q16_ONE_U32),
                    0.0,
                    f64::from(i32::MAX),
                );
                let heb_q = node.hebbian_delta_q.clamp(-Q16_ONE / 4, Q16_ONE / 2) / 2;
                (stab_q + heb_q).max(Q16_ONE / 4)
            };
        if let Some(slot) = sink_admittance.get_mut(i) {
            *slot = g_sink;
        }
    }

    for _sweep in 0..10 {
        for i in 0..n {
            if !allowed.get(i).copied().unwrap_or(false) {
                continue;
            }
            let mut num = source_current.get(i).copied().unwrap_or(0);
            let mut diag = sink_admittance
                .get(i)
                .copied()
                .unwrap_or(0)
                .max(Q16_ONE / 16);
            let mut best_edge_flow = 0i64;
            let mut best_edge: Option<(u32, usize)> = None;

            if let Some(adj_i) = cache.adj.get(i) {
                for (edge_idx, e) in adj_i.iter().enumerate() {
                    if !allowed.get(e.to as usize).copied().unwrap_or(false) {
                        continue;
                    }
                    let nbr_v = voltage.get(e.to as usize).copied().unwrap_or(0);
                    let flow = (e.conductance_q16 * nbr_v) / Q16_ONE;
                    if flow > best_edge_flow {
                        best_edge_flow = flow;
                        best_edge = Some((e.to, edge_idx));
                    }
                    num = num.saturating_add(flow);
                    diag = diag.saturating_add(e.conductance_q16);
                }
            }
            let next_v = if diag > 0 {
                num.saturating_mul(Q16_ONE) / diag
            } else {
                0
            };
            if let Some(slot) = voltage.get_mut(i) {
                *slot = next_v.max(0);
            }
            if best_edge_flow > 0
                && let Some(slot) = parent_witness.get_mut(i)
                && slot.is_none()
            {
                *slot = best_edge;
            }
        }
    }

    let mut scored: Vec<(usize, i64)> = (0..n)
        .filter_map(|i| {
            let is_allowed = allowed.get(i).copied().unwrap_or(false);
            let g_sink = sink_admittance.get(i).copied().unwrap_or(0);
            let v_i = voltage.get(i).copied().unwrap_or(0);
            if !is_allowed || g_sink <= 0 || v_i <= 0 {
                return None;
            }
            let j_sink = g_sink.saturating_mul(v_i) / Q16_ONE;
            (j_sink > 0).then_some((i, j_sink))
        })
        .collect();
    scored.sort_by(|a, b| {
        b.1.cmp(&a.1).then_with(|| {
            let id_a = cache.nodes.get(a.0).map_or("", |nd| nd.id.as_str());
            let id_b = cache.nodes.get(b.0).map_or("", |nd| nd.id.as_str());
            id_a.cmp(id_b)
        })
    });

    let top_indices: HashSet<usize> = scored.iter().take(req.top_k * 2).map(|&(i, _)| i).collect();
    let mut conflicts = Vec::new();
    let mut seen_conflicts: HashSet<(String, String)> = HashSet::new();
    let mut polarity_claims: Vec<(String, bool)> = Vec::new();
    for &i in &top_indices {
        let Some(src_node) = cache.nodes.get(i) else {
            continue;
        };
        let src = &src_node.id;
        polarity_claims.push((src.clone(), true));
        if let Some(adj_i) = cache.adj.get(i) {
            for e in adj_i {
                if e.opposing_polarity
                    && top_indices.contains(&(e.to as usize))
                    && let Some(dst_node) = cache.nodes.get(e.to as usize)
                {
                    let dst = &dst_node.id;
                    let pair = if src < dst {
                        (src.clone(), dst.clone())
                    } else {
                        (dst.clone(), src.clone())
                    };
                    if seen_conflicts.insert(pair.clone()) {
                        conflicts.push(CircuitConflict {
                            source_id: pair.0,
                            target_id: pair.1,
                            kind: e.kind.clone(),
                        });
                        polarity_claims.push((dst.clone(), false));
                    }
                }
            }
        }
    }
    let has_destructive_conflict = matches!(
        destructive_interference_admit(&polarity_claims),
        Some(PacketAdmission::HoldConflict { .. })
    );

    let max_j = scored.first().map_or(0, |&(_, j)| j).max(1);
    let mut hits = Vec::new();
    for (rank, (i, j_sink)) in scored.into_iter().take(req.top_k).enumerate() {
        let Some(node) = cache.nodes.get(i) else {
            continue;
        };
        let mut witness = vec![node.id.clone()];
        if let Some(Some((nbr, edge_idx))) = parent_witness.get(i)
            && let Some(edge) = cache.adj.get(i).and_then(|edges| edges.get(*edge_idx))
            && let Some(nbr_node) = cache.nodes.get(*nbr as usize)
        {
            witness.push(format!("{}:{}", edge.kind, nbr_node.id));
        }
        let raw_overlap = terms
            .iter()
            .filter(|t| node.tokens.contains_key(*t))
            .count();
        if rank >= 3 && j_sink * 50 < max_j && raw_overlap == 0 {
            break;
        }
        let mdl_bits = -i64::try_from(mdl_setup_turn_bits(
            node.tokens.len().max(4),
            raw_overlap.max(1).saturating_mul(2),
            12,
        ))
        .unwrap_or(0);
        let phase = if conflicts
            .iter()
            .any(|c| c.source_id == node.id || c.target_id == node.id)
        {
            "ac_conflict_held"
        } else if node.labile {
            "labile_drifted_shunt"
        } else {
            "coherent_live_leaf"
        };
        #[expect(
            clippy::cast_precision_loss,
            reason = "normalized circuit score ratio j_sink/max_j only requires f32 precision"
        )]
        let norm_score = (j_sink as f32) / (max_j as f32);
        hits.push(CircuitHit {
            id: node.id.clone(),
            score: norm_score,
            proof: CircuitProof {
                current_q16: j_sink,
                voltage_q16: voltage.get(i).copied().unwrap_or(0),
                hebbian_boost_q16: node.hebbian_delta_q,
                mdl_gain_bits: mdl_bits,
                polarity_phase: phase.to_string(),
                path_witness: witness,
                labile_drifted: node.labile,
            },
        });
    }

    let premise_proof = prove_premise_coverage(&terms, &matched_terms_global);
    let back_emf_q16 = if terms.is_empty() {
        0
    } else if hits.is_empty() {
        Q16_ONE
    } else {
        let missing_len = i64::try_from(premise_proof.missing_premises.len()).unwrap_or(i64::MAX);
        let terms_len = i64::try_from(terms.len()).unwrap_or(i64::MAX).max(1);
        missing_len.saturating_mul(Q16_ONE) / terms_len
    };
    let status = if hits.is_empty() {
        "abstain_open_circuit"
    } else if has_destructive_conflict {
        "conflict_detected_hold"
    } else if premise_proof.all_covered {
        "grounded"
    } else {
        "partial_open_circuit"
    };

    CircuitResponse {
        hits,
        conflicts,
        epistemic: EpistemicDiagnostic {
            status: status.to_string(),
            back_emf_q16,
            covered_premises: matched_terms_global.into_iter().collect(),
            missing_premises: premise_proof.missing_premises,
            simd_isa: simd,
        },
        total_indexed_nodes: n,
        zset_delta_count: cache.zset.weights.len(),
        engine: ENGINE_ID.to_string(),
    }
}

pub fn epistemic_json(resp: &CircuitResponse) -> Value {
    json!({
        "engine": resp.engine,
        "status": resp.epistemic.status,
        "backEmfQ16": resp.epistemic.back_emf_q16,
        "coveredPremises": resp.epistemic.covered_premises,
        "missingPremises": resp.epistemic.missing_premises,
        "conflicts": resp.conflicts,
        "indexedNodes": resp.total_indexed_nodes,
        "zsetDeltas": resp.zset_delta_count,
        "simdIsa": resp.epistemic.simd_isa,
    })
}
