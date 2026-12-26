use super::{
    Arc, BTreeMap, BTreeSet, CO_TOUCH, HashSet, HeldEdge, Hop, Identity, IdentityKind,
    IdentityRank, MAX_DEPTH, RankedCandidate, Reached, Storage, VecDeque, Walked, auto_connect,
    child_corrections, has_admissible_cause, in_scope, upstream_causal,
};

pub(super) fn walk_from(
    storage: &Storage,
    scope: &str,
    start_id: &str,
    lessons: &[String],
    node_cap: usize,
) -> Result<Walked, String> {
    let mut reached = vec![Reached {
        id: start_id.to_string(),
        depth: 0,
        path: Vec::new(),
        start: start_id.to_string(),
        from: Vec::new(),
    }];
    let mut listed = HashSet::from([start_id.to_string()]);
    let mut expanded = HashSet::from([(start_id.to_string(), false)]);
    let mut queue = VecDeque::from([(start_id.to_string(), 0u32, Vec::new(), false)]);
    let mut held: BTreeSet<HeldEdge> = BTreeSet::new();
    let mut truncated = false;
    // A lesson names its file in a tag, not in an edge. It counts as the path's one touched step.
    for lesson in lessons {
        if reached.len() >= node_cap {
            truncated = true;
            break;
        }
        if !listed.insert(lesson.clone()) {
            continue;
        }
        let path = vec![Hop {
            source_id: lesson.clone(),
            target_id: start_id.to_string(),
            link_type: CO_TOUCH.to_string(),
        }];
        expanded.insert((lesson.clone(), true));
        queue.push_back((lesson.clone(), 1, path.clone(), true));
        reached.push(Reached {
            id: lesson.clone(),
            depth: 1,
            path,
            start: start_id.to_string(),
            from: Vec::new(),
        });
    }

    while let Some((current, depth, path, used_touch)) = queue.pop_front() {
        if depth >= MAX_DEPTH {
            if has_admissible_cause(storage, &current, scope, used_touch, &listed)? {
                truncated = true;
            }
            continue;
        }
        let mut steps = Vec::new();
        for (upstream, edge) in upstream_causal(storage, &current)? {
            let co_touch = edge.link_type == CO_TOUCH;
            if co_touch && used_touch {
                if in_scope(storage, &upstream, scope)? {
                    held.insert(HeldEdge {
                        upstream,
                        from: current.clone(),
                    });
                }
                continue;
            }
            steps.push((
                upstream,
                Hop {
                    source_id: edge.source_id,
                    target_id: edge.target_id,
                    link_type: edge.link_type,
                },
                co_touch,
            ));
        }
        for (upstream, hop) in child_corrections(storage, &current)? {
            steps.push((upstream, hop, false));
        }
        for (upstream, hop, co_touch) in steps {
            let next_used = used_touch || co_touch;
            if expanded.contains(&(upstream.clone(), false))
                || (next_used && expanded.contains(&(upstream.clone(), true)))
                || !in_scope(storage, &upstream, scope)?
            {
                continue;
            }
            let unlisted = !listed.contains(upstream.as_str());
            if unlisted && reached.len() >= node_cap {
                truncated = true;
                break;
            }
            expanded.insert((upstream.clone(), next_used));
            let mut next_path = path.clone();
            next_path.push(hop);
            let next_depth = depth + 1;
            queue.push_back((upstream.clone(), next_depth, next_path.clone(), next_used));
            if unlisted {
                listed.insert(upstream.clone());
                reached.push(Reached {
                    id: upstream,
                    depth: next_depth,
                    path: next_path,
                    start: start_id.to_string(),
                    from: Vec::new(),
                });
            }
        }
        if reached.len() >= node_cap {
            for (pending, _, _, pending_used) in &queue {
                if has_admissible_cause(storage, pending, scope, *pending_used, &listed)? {
                    truncated = true;
                    break;
                }
            }
            break;
        }
    }
    held.retain(|edge| !listed.contains(edge.upstream.as_str()));
    Ok(Walked {
        reached,
        truncated,
        held,
    })
}

pub(crate) fn salience_candidate_ids(
    storage: &Storage,
    scope: &str,
    trigger_id: &str,
    node_cap: usize,
) -> Result<Vec<String>, String> {
    Ok(walk_from(storage, scope, trigger_id, &[], node_cap)?
        .reached
        .into_iter()
        .filter(|node| node.depth > 0)
        .map(|node| node.id)
        .collect())
}

pub(super) fn absorb_walk_node(into: &mut BTreeMap<String, Reached>, start: &str, node: &Reached) {
    match into.get_mut(&node.id) {
        Some(existing) => {
            if !existing.from.iter().any(|from| from == start) {
                existing.from.push(start.to_string());
            }
            if node.depth < existing.depth {
                existing.depth = node.depth;
                existing.path.clone_from(&node.path);
                existing.start.clone_from(&node.start);
            }
        }
        None => {
            into.insert(
                node.id.clone(),
                Reached {
                    id: node.id.clone(),
                    depth: node.depth,
                    path: node.path.clone(),
                    start: node.start.clone(),
                    from: vec![start.to_string()],
                },
            );
        }
    }
}

pub(super) fn merge_walks(walks: &[(String, Vec<Reached>)]) -> (Vec<Reached>, Vec<Reached>) {
    let mut nodes = BTreeMap::new();
    let mut causes = BTreeMap::new();
    for (start, reached) in walks {
        for node in reached {
            absorb_walk_node(&mut nodes, start, node);
            if node.depth > 0 {
                absorb_walk_node(&mut causes, start, node);
            }
        }
    }
    let order = |map: BTreeMap<String, Reached>| {
        let mut rows: Vec<Reached> = map.into_values().collect();
        rows.sort_by(|a, b| a.depth.cmp(&b.depth).then_with(|| a.id.cmp(&b.id)));
        rows
    };
    (order(nodes), order(causes))
}

pub(super) struct Evidence {
    pub(super) shared: Vec<(Identity, usize)>,
    pub(super) count: usize,
    pub(super) hub_tags: Vec<(Identity, usize)>,
}

#[derive(Default)]
pub(super) struct Ranking {
    pub(super) scope_size: usize,
    pub(super) evidence: BTreeMap<String, Evidence>,
    pub(super) carriers: BTreeMap<Identity, usize>,
}

impl Ranking {
    pub(super) fn carried_by(&self, identity: &Identity) -> usize {
        self.carriers.get(identity).copied().unwrap_or(0)
    }

    pub(super) fn is_hub(&self, identity: &Identity) -> bool {
        identity.kind == IdentityKind::Tag
            && auto_connect::is_hub_tag(self.carried_by(identity), self.scope_size)
    }
}

pub(super) fn identities_of(
    storage: &Arc<Storage>,
    id: &str,
) -> Result<BTreeSet<Identity>, String> {
    Ok(storage
        .get_node(id)
        .map_err(|err| err.to_string())?
        .map_or_default(|node| {
            auto_connect::extract_identities(&node.content, &node.tags)
                .into_iter()
                .collect()
        }))
}

pub(super) fn rank_causes(
    storage: &Arc<Storage>,
    scope: &str,
    causes: &mut [Reached],
    also_counted: BTreeSet<Identity>,
    reorder: bool,
) -> Result<Ranking, String> {
    if causes.is_empty() {
        return Ok(Ranking::default());
    }
    let mut of_start: BTreeMap<String, BTreeSet<Identity>> = BTreeMap::new();
    for cause in causes.iter() {
        if !of_start.contains_key(&cause.start) {
            of_start.insert(cause.start.clone(), identities_of(storage, &cause.start)?);
        }
    }
    let mut wanted = also_counted;
    wanted.extend(of_start.values().flatten().cloned());
    let scan = auto_connect::scan_scope(storage.as_ref(), scope, &wanted)?;
    let recorded: BTreeMap<&str, &[Identity]> = scan
        .holders
        .iter()
        .map(|holder| (holder.id.as_str(), holder.identities.as_slice()))
        .collect();
    let mut ranking = Ranking {
        scope_size: scan.scope_size,
        evidence: BTreeMap::new(),
        carriers: scan.carriers(),
    };

    let nothing = BTreeSet::new();
    let mut strength: Option<BTreeMap<String, IdentityRank>> = reorder.then(BTreeMap::new);
    for cause in causes.iter() {
        let start = of_start.get(&cause.start).unwrap_or(&nothing);
        let mut shared: Vec<(Identity, usize)> = Vec::new();
        let mut hub_tags: Vec<(Identity, usize)> = Vec::new();
        for identity in recorded.get(cause.id.as_str()).copied().unwrap_or_default() {
            if !start.contains(identity) {
                continue;
            }
            let carried_by = ranking.carried_by(identity);
            if ranking.is_hub(identity) {
                hub_tags.push((identity.clone(), carried_by));
            } else {
                shared.push((identity.clone(), carried_by));
            }
        }
        let candidate = RankedCandidate {
            id: cause.id.clone(),
            shared,
        };
        let (count, rarity) = candidate.strength();
        ranking.evidence.insert(
            cause.id.clone(),
            Evidence {
                count: count.0,
                shared: candidate.shared,
                hub_tags,
            },
        );
        if let Some(strength) = strength.as_mut() {
            strength.insert(cause.id.clone(), (count, rarity));
        }
    }
    if let Some(strength) = strength.as_ref() {
        causes.sort_by(|a, b| {
            a.depth
                .cmp(&b.depth)
                .then_with(|| strength.get(&a.id).cmp(&strength.get(&b.id)))
                .then_with(|| a.id.cmp(&b.id))
        });
    }
    Ok(ranking)
}
