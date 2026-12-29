use super::{
    BTreeSet, HOOK_CHAR_BUDGET, HashMap, HashSet, KnowledgeNode, LARGE_STORE_TURN_CHAR_CAP,
    MIN_PACKET_RAW_SCORE, MIN_ZERO_OVERLAP_RAW_SCORE, Query, RerankCandidate, RerankProvider,
    RerankRequest, Storage, Utc, Value, WorkspaceRelation, build_retrieval_engine_subset, compare,
    fast_bridges, index_tags, is_auto_hook_prose, is_commit_receipt_node, is_owner_or_pinned,
    joins_index, json, lexical, load_cached_snapshot, prompt_names_commit_sha,
    resolve_active_workspace, select_prefilter_candidates, tokenize_for_prefilter,
    tokenize_query_with_derivations, workspace_relation,
};

pub(crate) fn packet(storage: &Storage, scope: &str, args: &Value) -> Result<Value, String> {
    let prompt = args
        .get("prompt")
        .and_then(Value::as_str)
        .unwrap_or_default();
    if prompt.len() > 64 * 1024 {
        return Err("hook prompt exceeds 64 KiB".into());
    }
    if prompt.trim().is_empty() {
        let count = crate::strata_memory::read_store(storage, |s| {
            s.node_map()
                .values()
                .filter(|r| r.is_live() && r.scope == scope)
                .count()
        })
        .unwrap_or_else(|| {
            storage
                .get_all_nodes_in_scope(scope, i32::MAX, 0)
                .map_or(0, |v| v.len())
        });
        return Ok(json!({
            "memory_count": count,
            "entities": [],
            "memories": [],
            "bridges": [],
            "backfill_receipts": [],
            "backfill_autofire": super::super::backfill::autofire_enabled(),
            "selection": "none_empty_prompt",
            "token_budget": lexical::HOOK_TOKEN_BUDGET,
            "ranking_signal": "none",
            "circuit": Value::Null,
        }));
    }
    let snapshot = load_cached_snapshot(storage, scope)?;
    let now = Utc::now();
    let nodes: &[KnowledgeNode] = snapshot.nodes.as_ref();
    let is_valid_now = |n: &KnowledgeNode| {
        n.valid_from.is_none_or(|t| t <= now) && n.valid_until.is_none_or(|t| t > now)
    };
    let count = if snapshot.has_temporal_bounds {
        nodes.iter().filter(|n| is_valid_now(n)).count()
    } else {
        nodes.len()
    };
    let scores = snapshot.scores.as_ref();
    let tie = |node: &KnowledgeNode| scores.get(&node.id).copied().unwrap_or_default();
    let requested = usize::try_from(
        args.get("limit")
            .and_then(Value::as_u64)
            .unwrap_or(8)
            .clamp(1, 24),
    )
    .unwrap_or(8);
    let cwd_opt = args.get("cwd").and_then(Value::as_str);
    let prompt_lower = prompt.to_lowercase();
    let active_ws = resolve_active_workspace(cwd_opt, prompt);
    let is_foreign_repo = |node: &KnowledgeNode| {
        workspace_relation(node, &active_ws, &prompt_lower) == WorkspaceRelation::ForeignRepo
    };
    let include_commit_receipts = prompt_names_commit_sha(prompt);
    let node_visible = |node: &KnowledgeNode| {
        is_valid_now(node)
            && !is_auto_hook_prose(node)
            && !is_foreign_repo(node)
            && (include_commit_receipts || !is_commit_receipt_node(node))
    };
    let mut named: BTreeSet<String> = BTreeSet::new();
    let mut entities: BTreeSet<String> = BTreeSet::new();
    if let Some(ac) = snapshot.entity_ac.as_ref() {
        let word = |c: char| c.is_alphanumeric() || c == '_';
        let mut ent_matched = vec![false; snapshot.entity_tags.len()];
        let mut per_matched = vec![false; snapshot.person_tags.len()];
        for m in ac.find_overlapping_iter(&prompt_lower) {
            let before_ok = prompt_lower
                .get(..m.start())
                .and_then(|s| s.chars().next_back())
                .is_none_or(|c| !word(c));
            let after_ok = prompt_lower
                .get(m.end()..)
                .and_then(|s| s.chars().next())
                .is_none_or(|c| !word(c));
            if !(before_ok && after_ok) {
                continue;
            }
            let pid = usize::try_from(m.value()).unwrap_or(usize::MAX);
            if let Some(ei_list) = snapshot.surface_entities.get(pid) {
                for &ei in ei_list {
                    if let Some(seen_ent) = ent_matched.get_mut(ei)
                        && !*seen_ent
                        && let Some(tag) = snapshot.entity_tags.get(ei)
                    {
                        *seen_ent = true;
                        entities.insert(tag.clone());
                    }
                }
            }
            if let Some(pi_list) = snapshot.surface_persons.get(pid) {
                for &pi in pi_list {
                    if let Some(seen_per) = per_matched.get_mut(pi)
                        && !*seen_per
                        && let Some(tag) = snapshot.person_tags.get(pi)
                    {
                        *seen_per = true;
                        named.insert(tag.clone());
                    }
                }
            }
        }
    }

    let mut index_hits = index_tags(prompt);
    index_hits.extend(
        named
            .iter()
            .filter_map(|tag| tag.strip_prefix("person:"))
            .map(|name| format!("facts-of:{name}")),
    );
    let has_day_hits = index_hits
        .iter()
        .any(|t| t.starts_with("day:") || t.starts_with("date:"));

    let q_content_terms: HashSet<String> = tokenize_query_with_derivations(prompt);
    let wordnet_warm = vestige_core::wordnet::is_noun_table_ready()
        && vestige_core::wordnet::is_full_lexicon_ready();
    if !wordnet_warm && std::env::var("VESTIGE_PREWARM").as_deref() != Ok("0") {
        static WARM_STARTED: std::sync::atomic::AtomicBool =
            std::sync::atomic::AtomicBool::new(false);
        if WARM_STARTED
            .compare_exchange(
                false,
                true,
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Acquire,
            )
            .is_ok()
        {
            let _ = std::thread::Builder::new()
                .name("vestige-wn-warm".into())
                .spawn(|| {
                    let _ = vestige_core::wordnet::senses("init");
                    let _ = vestige_core::wordnet::full_lexicon_neighbors("init");
                    let _ = vestige_core::wordnet::derivational_relatives("init", 1);
                });
        }
    }
    let tr_pool = requested.saturating_mul(6).max(32);
    let today = now.format("%Y/%m/%d").to_string();
    let query = Query {
        text: prompt.to_string(),
        date: today.clone(),
    };
    let pos_by_id = snapshot.pos_by_id.as_ref();
    let reranker = vestige_core::active_rerank_provider();
    let mut rerank_latency_us = 0u64;
    let mut rerank_used_reasoning = false;
    let (ranked_turns, turns_indexed, standing_raw_scores, circuit_diag) = if wordnet_warm {
        let (rank_res, turns_indexed) = if let Some(full) = snapshot.full_retrieval.as_ref() {
            (full.query(&query, tr_pool), full.turns_indexed())
        } else {
            let candidate_indices = select_prefilter_candidates(
                &snapshot,
                scope,
                prompt,
                &prompt_lower,
                &active_ws,
                &entities,
                &index_hits,
                include_commit_receipts,
            );
            let subset_engine = build_retrieval_engine_subset(
                nodes,
                &candidate_indices,
                snapshot.links_by_source.as_ref(),
                Some(LARGE_STORE_TURN_CHAR_CAP),
            );
            let turns = subset_engine.turns_indexed();
            (subset_engine.query(&query, tr_pool), turns)
        };
        let ranked_turns: Vec<(String, f64)> = if reranker.provider_id()
            == vestige_core::IdentityRerankProvider.provider_id()
            || rank_res.turns.len() <= 1
        {
            rank_res
                .turns
                .iter()
                .map(|t| (t.id.clone(), f64::from(t.score)))
                .collect()
        } else {
            let candidates: Vec<RerankCandidate> = rank_res
                .turns
                .iter()
                .enumerate()
                .filter_map(|(rank, item)| {
                    let node = nodes.get(*pos_by_id.get(item.id.as_str())?)?;
                    node_visible(node).then(|| RerankCandidate {
                        id: item.id.clone(),
                        text: node.content.clone(),
                        session_id: None,
                        timestamp: Some(node.created_at.to_rfc3339()),
                        base_score: f64::from(item.score),
                        base_rank: rank,
                    })
                })
                .collect();
            let req = RerankRequest {
                query: prompt.to_string(),
                query_date: Some(today),
                candidates,
                top_k: tr_pool,
                lock_slot0: true,
            };
            let mut resp = reranker.rerank(&req);
            vestige_core::enforce_slot0_lock(&req, &mut resp);
            rerank_latency_us = resp.latency_us;
            rerank_used_reasoning = resp.used_reasoning;
            resp.ranked
                .into_iter()
                .map(|r| (r.id, r.calibrated_score))
                .collect()
        };
        let diag = json!({
            "engine": vestige_core::retrieval::ENGINE,
            "turns_indexed": turns_indexed,
            "premise_coverage": rank_res.premise_coverage,
            "standing_rules_count": rank_res.standing_rules.len(),
            "rerank_provider": reranker.provider_id(),
            "rerank_latency_us": rerank_latency_us,
            "rerank_used_reasoning": rerank_used_reasoning,
        });
        let sr_raw: Vec<(String, f64)> = rank_res
            .standing_rules
            .iter()
            .map(|item| (item.id.clone(), f64::from(item.score)))
            .collect();
        (ranked_turns, turns_indexed, sr_raw, diag)
    } else {
        let mut lex_scores: HashMap<usize, u64> = HashMap::new();
        let n_docs_u64 = u64::try_from(nodes.len().max(1)).unwrap_or(1);
        for term in &q_content_terms {
            if let Some(post) = snapshot.postings.get(term.as_str()) {
                let weight =
                    super::super::wire_codec::corpus_shannon_ic_q16(post.len(), nodes.len().max(1))
                        .max(1);
                for &(doc_u32, tf) in post {
                    let doc_idx = usize::try_from(doc_u32).unwrap_or(usize::MAX);
                    if doc_idx < nodes.len() {
                        let tf_boost = u64::from(tf.min(8));
                        *lex_scores.entry(doc_idx).or_insert(0) += weight.saturating_mul(tf_boost);
                    }
                }
            }
        }
        let mut scored: Vec<(usize, u64)> = lex_scores.into_iter().collect();
        scored.sort_by(|a, b| {
            let matches_ent = |idx: usize| {
                !entities.is_empty()
                    && nodes
                        .get(idx)
                        .is_some_and(|n| n.tags.iter().any(|t| entities.contains(t)))
            };
            let ea = matches_ent(a.0);
            let eb = matches_ent(b.0);
            let ta = nodes.get(a.0).map(|n| n.created_at);
            let tb = nodes.get(b.0).map(|n| n.created_at);
            eb.cmp(&ea)
                .then_with(|| {
                    if ea && eb {
                        tb.cmp(&ta)
                    } else {
                        std::cmp::Ordering::Equal
                    }
                })
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| tb.cmp(&ta))
                .then_with(|| a.0.cmp(&b.0))
        });
        scored.truncate(tr_pool);
        let denom = 65_536.0_f64;
        let ranked_turns: Vec<(String, f64)> = scored
            .into_iter()
            .filter_map(|(idx, sc)| {
                let node = nodes.get(idx)?;
                node_visible(node).then(|| {
                    let scaled = u32::try_from(sc.min(u64::from(u32::MAX))).unwrap_or(u32::MAX);
                    (node.id.clone(), f64::from(scaled) / denom)
                })
            })
            .collect();
        let sr_raw: Vec<(String, f64)> = snapshot
            .standing_idx
            .iter()
            .filter_map(|&idx| nodes.get(idx).map(|n| (n.id.clone(), 1.0)))
            .collect();
        let diag = json!({
            "engine": "stara_lexical_cold_fast_path",
            "turns_indexed": usize::try_from(n_docs_u64).unwrap_or(nodes.len()),
            "premise_coverage": Value::Null,
            "standing_rules_count": sr_raw.len(),
            "rerank_provider": reranker.provider_id(),
            "rerank_latency_us": 0u64,
            "rerank_used_reasoning": false,
        });
        (ranked_turns, nodes.len(), sr_raw, diag)
    };
    let _ = turns_indexed;
    let has_topic_terms = !q_content_terms.is_empty();
    let n_docs = nodes.len();
    let informative_q_terms: HashSet<String> = q_content_terms
        .iter()
        .filter(|term| {
            if n_docs < 6 {
                return true;
            }
            snapshot.postings.get(term.as_str()).is_some_and(|post| {
                super::super::wire_codec::corpus_shannon_ic_q16(post.len(), n_docs)
                    >= super::super::wire_codec::PREFILTER_MIN_IC_Q16
            })
        })
        .cloned()
        .collect();
    let active_q_terms: &HashSet<String> = if !informative_q_terms.is_empty() {
        &informative_q_terms
    } else if n_docs <= 32 {
        &q_content_terms
    } else {
        &informative_q_terms
    };
    let node_has_lexical_overlap = |node: &KnowledgeNode| -> bool {
        !active_q_terms.is_empty()
            && (tokenize_for_prefilter(&node.content)
                .into_iter()
                .chain(node.tags.iter().flat_map(|tg| tokenize_for_prefilter(tg)))
                .any(|w| w.len() >= 3 && active_q_terms.contains(&w)))
    };
    let node_has_matched_entity = |node: &KnowledgeNode| -> bool {
        !entities.is_empty() && node.tags.iter().any(|tag| entities.contains(tag))
    };
    let standing_rule_indexes: HashSet<usize> = standing_raw_scores
        .iter()
        .filter_map(|(id, _)| pos_by_id.get(id.as_str()).copied())
        .filter(|&idx| {
            nodes.get(idx).is_some_and(|node| {
                node_visible(node)
                    && (node_has_matched_entity(node) || node_has_lexical_overlap(node))
            })
        })
        .collect();
    let mut hits: Vec<lexical::LexicalHit> = Vec::new();
    let mut seen_idx: HashSet<usize> = HashSet::new();
    let raw_top = ranked_turns
        .iter()
        .filter_map(|(id, s)| {
            let idx = *pos_by_id.get(id.as_str())?;
            let node = nodes.get(idx)?;
            node_visible(node).then_some(*s)
        })
        .fold(0.0_f64, f64::max);
    let min_lex_raw_score = if n_docs > 32 {
        MIN_PACKET_RAW_SCORE
    } else {
        0.01
    };
    for (rk, (id, raw_score)) in ranked_turns.iter().enumerate() {
        let Some(&index) = pos_by_id.get(id.as_str()) else {
            continue;
        };
        let Some(node) = nodes.get(index) else {
            continue;
        };
        if !node_visible(node) || !seen_idx.insert(index) {
            continue;
        }
        // Preserve Wave 5's exact calibrated seating rank `rk` (supersession/temporal slot 0)
        // for admitted hits while gating admission strictly on un-inflated `raw_score`.
        let seated_score = if *raw_score > 0.0 && raw_top > 0.0 {
            raw_top.min(1_000_000.0)
                / (1.0 + 0.05 * f64::from(u32::try_from(rk).unwrap_or(u32::MAX)))
        } else {
            0.0
        };
        #[allow(
            clippy::cast_possible_truncation,
            reason = "score_micro is a bounded non-negative micro-score scaled by 1e6"
        )]
        let score_micro = (seated_score * 1_000_000.0).round() as i64;
        let exact_entity = node_has_matched_entity(node);
        let lex_overlap = node_has_lexical_overlap(node);
        let is_standing = standing_rule_indexes.contains(&index);
        let confident = if exact_entity || is_standing {
            *raw_score > 0.0 || is_standing
        } else if lex_overlap {
            *raw_score >= min_lex_raw_score && (raw_top <= 0.0 || *raw_score >= raw_top * 0.15)
        } else if !has_topic_terms {
            *raw_score >= MIN_ZERO_OVERLAP_RAW_SCORE
        } else {
            false
        };
        if (score_micro > 0 && confident) || is_standing {
            hits.push(lexical::LexicalHit {
                index,
                score_micro: score_micro.max(1),
            });
        }
    }
    for (id, score) in &standing_raw_scores {
        let Some(&index) = pos_by_id.get(id.as_str()) else {
            continue;
        };
        let Some(node) = nodes.get(index) else {
            continue;
        };
        if node_visible(node) && seen_idx.insert(index) && standing_rule_indexes.contains(&index) {
            #[allow(
                clippy::cast_possible_truncation,
                reason = "score_micro is a bounded non-negative micro-score scaled by 1e6"
            )]
            let score_micro = (*score * 1_000_000.0).round() as i64;
            hits.push(lexical::LexicalHit {
                index,
                score_micro: score_micro.max(1),
            });
        }
    }
    hits.sort_by(|a, b| {
        let (node_b, node_a) = (nodes.get(b.index), nodes.get(a.index));
        b.score_micro
            .cmp(&a.score_micro)
            .then_with(|| node_b.map_or(0, tie).cmp(&node_a.map_or(0, tie)))
            .then_with(|| {
                node_b
                    .map(|n| n.id.as_str())
                    .cmp(&node_a.map(|n| n.id.as_str()))
            })
    });
    let score_map: HashMap<&str, i64> = hits
        .iter()
        .filter_map(|h| nodes.get(h.index).map(|n| (n.id.as_str(), h.score_micro)))
        .collect();
    let score_of = |id: &str| score_map.get(id).copied().unwrap_or(0);
    let mut indexes: Vec<usize> = hits
        .iter()
        .map(|hit| hit.index)
        .filter(|index| {
            nodes
                .get(*index)
                .is_some_and(|n| node_visible(n) && lexical::allows_person(n, &named))
        })
        .collect();
    let mut seen_out: HashSet<usize> = indexes.iter().copied().collect();
    for tag in &entities {
        if let Some(idxs) = snapshot.nodes_by_entity.get(tag) {
            for &index in idxs {
                if seen_out.insert(index)
                    && let Some(node) = nodes.get(index)
                    && node_visible(node)
                    && lexical::allows_person(node, &named)
                {
                    indexes.push(index);
                }
            }
        }
    }
    let non_day_index_hits: BTreeSet<String> = index_hits
        .iter()
        .filter(|t| !t.starts_with("day:") && !t.starts_with("date:"))
        .cloned()
        .collect();
    if !index_hits.is_empty() {
        let mut idx_candidates: Vec<usize> = index_hits
            .iter()
            .filter_map(|hit| snapshot.index_tag_postings.get(hit.as_str()))
            .flatten()
            .copied()
            .filter(|index| !seen_out.contains(index))
            .collect();
        idx_candidates.sort_unstable();
        idx_candidates.dedup();
        for index in idx_candidates {
            if let Some(node) = nodes.get(index)
                && !seen_out.contains(&index)
                && node_visible(node)
                && lexical::allows_person(node, &named)
            {
                let strong_index =
                    !non_day_index_hits.is_empty() && joins_index(node, &non_day_index_hits, false);
                let day_index = has_day_hits
                    && joins_index(node, &index_hits, true)
                    && (!has_topic_terms || node_has_lexical_overlap(node));
                if strong_index || day_index {
                    seen_out.insert(index);
                    indexes.push(index);
                }
            }
        }
    }
    let top_score = hits.iter().map(|hit| hit.score_micro).max().unwrap_or(0);
    let on_target = |index: usize| {
        nodes.get(index).is_some_and(|node| {
            (!non_day_index_hits.is_empty() && joins_index(node, &non_day_index_hits, false))
                || node.tags.iter().any(|tag| entities.contains(tag))
                || (top_score > 0 && score_of(&node.id) * 2 >= top_score)
        })
    };
    let guarded = |index: usize| {
        nodes.get(index).is_some_and(|n| {
            n.tags.iter().any(|tag| {
                ["allergy:", "health:", "condition:", "medication:", "avoid:"]
                    .iter()
                    .any(|prefix| tag.starts_with(prefix))
            })
        })
    };
    let mut keyed: Vec<_> = indexes
        .into_iter()
        .map(|idx| {
            let node = nodes.get(idx);
            let id_str = node.map_or("", |n| n.id.as_str());
            let is_guarded = guarded(idx);
            let exact_or_guarded = is_guarded
                || node.is_some_and(|n| {
                    (!non_day_index_hits.is_empty() && joins_index(n, &non_day_index_hits, false))
                        || n.tags.iter().any(|tag| entities.contains(tag))
                });
            let lowered = node.is_some_and(|n| tie(n) < 0);
            let ws_match = node.is_some_and(|n| {
                workspace_relation(n, &active_ws, &prompt_lower) == WorkspaceRelation::SameRepo
            });
            let owner_pin_on_target = node.is_some_and(is_owner_or_pinned) && on_target(idx);
            let raised = node.is_some_and(|n| tie(n) > 0) && on_target(idx);
            let sc = score_of(id_str);
            (
                (
                    is_guarded,
                    owner_pin_on_target,
                    exact_or_guarded,
                    !lowered,
                    ws_match,
                    raised,
                    sc > 0,
                    sc,
                ),
                idx,
            )
        })
        .collect();
    keyed.sort_by(|(ka, ia), (kb, ib)| {
        kb.cmp(ka)
            .then_with(|| match (nodes.get(*ia), nodes.get(*ib)) {
                (Some(a), Some(b)) => compare(a, b, scores),
                (Some(_), None) => std::cmp::Ordering::Less,
                (None, Some(_)) => std::cmp::Ordering::Greater,
                (None, None) => std::cmp::Ordering::Equal,
            })
    });
    // A prompt that names a file gets that file's newest lessons first, after any health guard.
    if entities.iter().any(|tag| tag.starts_with("file:")) {
        let newest = super::super::lessons::newest(
            keyed
                .iter()
                .filter_map(|(_, index)| nodes.get(*index))
                .filter(|node| {
                    node.tags
                        .iter()
                        .any(|tag| tag.starts_with("file:") && entities.contains(tag))
                }),
        );
        keyed.sort_by_key(|(key, index)| {
            let place = nodes
                .get(*index)
                .and_then(|node| newest.iter().position(|id| *id == node.id));
            (!key.0, place.unwrap_or(usize::MAX))
        });
    }
    let packed_hits: Vec<lexical::LexicalHit> = keyed
        .into_iter()
        .map(|(_, index)| lexical::LexicalHit {
            index,
            score_micro: 1,
        })
        .collect();
    let selected = lexical::pack(nodes, &packed_hits, HOOK_CHAR_BUDGET, requested);
    let selection = if !entities.is_empty() {
        "exact_recorded_entities"
    } else if hits.is_empty() {
        "abstained_below_floor"
    } else {
        "stara_total_recall_v2"
    };
    let seed_indexes: Vec<usize> = selected
        .iter()
        .filter_map(|node| pos_by_id.get(&node.id).copied())
        .collect();
    let bridges: Vec<Value> = fast_bridges(
        nodes,
        snapshot.nodes_by_entity.as_ref(),
        &seed_indexes,
        4,
        node_visible,
    )
    .iter()
    .filter_map(|b| {
        nodes
            .get(b.index)
            .filter(|n| node_visible(n))
            .map(|n| json!({ "id": n.id, "content": n.content, "tags": n.tags, "path": b.path }))
    })
    .collect();
    let mut top_receipt_idx: Vec<usize> = Vec::with_capacity(selected.len().saturating_mul(2));
    for node in &selected {
        if let Some(list) = snapshot.receipts_by_memory.get(&node.id) {
            top_receipt_idx.extend(list.iter().copied().take(8));
        }
    }
    top_receipt_idx.sort_unstable_by(|a, b| b.cmp(a));
    top_receipt_idx.dedup();
    top_receipt_idx.truncate(8);
    let receipts: Vec<Value> = top_receipt_idx
        .into_iter()
        .filter_map(|ri| {
            snapshot.receipts.get(ri).map(|r| {
                let g = |k: &str| r.get(k).cloned().unwrap_or(Value::Null);
                json!({
                    "receipt_id": g("receipt_id"),
                    "memory_id": g("memory_id"),
                    "trigger_id": g("trigger_id"),
                    "reason": g("reason"),
                    "direction": raise_direction(r),
                    "old_score": g("old_score"),
                    "new_score": g("new_score"),
                    "old_stability_q": g("old_stability_q"),
                    "new_stability_q": g("new_stability_q"),
                    "timestamp_ms": g("timestamp_ms"),
                })
            })
        })
        .collect();
    let rules_rows = crate::rules_hook::collect_authoritative_rules(storage, cwd_opt);
    Ok(json!({
        "memory_count": count,
        "rules": rules_rows,
        "entities": entities,
        "memories": selected.iter().map(|n| json!({
            "id": n.id,
            "node_type": n.node_type,
            "content": n.content,
            "tags": n.tags,
            "stability": n.stability,
            "salience_delta_q": scores.get(&n.id).copied().unwrap_or_default().to_string(),
        })).collect::<Vec<_>>(),
        "bridges": bridges,
        "backfill_receipts": receipts,
        "backfill_autofire": super::super::backfill::autofire_enabled(),
        "selection": selection,
        "token_budget": lexical::HOOK_TOKEN_BUDGET,
        "ranking_signal": vestige_core::retrieval::ENGINE,
        "circuit": circuit_diag,
    }))
}

pub(super) fn raise_direction(receipt: &Value) -> &'static str {
    let raised = match (
        receipt.get("new_stability_q").and_then(Value::as_i64),
        receipt.get("old_stability_q").and_then(Value::as_i64),
    ) {
        (Some(new), Some(old)) => new > old,
        _ => {
            receipt.get("new_score").and_then(Value::as_f64)
                > receipt.get("old_score").and_then(Value::as_f64)
        }
    };
    if raised { "raise" } else { "lower" }
}
