use super::{
    ActiveWorkspace, BTreeMap, BTreeSet, Datelike, HashMap, HashSet, IDENTITY_PREFIXES,
    KnowledgeNode, PREFILTER_CANDIDATE_CAP, PacketSnapshot, Params, Path, RetrievalEngine, Session,
    Turn, TurnLink, Utc, WorkspaceRelation, extract_path_repo_names, is_auto_hook_prose,
    is_commit_receipt_node, is_generic_path_segment, is_owner_or_pinned, is_prefilter_stopword,
    lexical, normalize_ws_path, parse_iso_or_slash_date, stem, tokenize_for_prefilter,
    truncate_turn_text,
};

pub(super) fn resolve_worktree_parent_repo(cwd: &str, ws: &mut ActiveWorkspace) {
    let dot_git = Path::new(cwd).join(".git");
    let Ok(meta) = std::fs::metadata(&dot_git) else {
        return;
    };
    if !meta.is_file() || meta.len() > 1024 {
        return;
    }
    let Ok(text) = std::fs::read_to_string(&dot_git) else {
        return;
    };
    for line in text.lines() {
        let Some(rest) = line.trim().strip_prefix("gitdir:") else {
            continue;
        };
        let norm = normalize_ws_path(rest);
        if let Some((repo_root, _)) = norm.split_once("/.git/worktrees/") {
            let root = repo_root.trim_end_matches('/');
            if !root.is_empty() {
                ws.norm_paths.insert(root.to_string());
                let mut names = Vec::new();
                extract_path_repo_names(root, &mut names);
                ws.repo_names.extend(names);
            }
        }
    }
}

pub(super) fn resolve_active_workspace(cwd_opt: Option<&str>, prompt: &str) -> ActiveWorkspace {
    let mut ws = ActiveWorkspace::default();
    if let Some(cwd) = cwd_opt {
        let norm = normalize_ws_path(cwd);
        if !norm.is_empty() {
            let mut names = Vec::new();
            extract_path_repo_names(&norm, &mut names);
            if !names.is_empty() {
                ws.norm_paths.insert(norm);
                ws.repo_names.extend(names);
            }
            resolve_worktree_parent_repo(cwd, &mut ws);
        }
    }
    for raw in prompt.split_whitespace() {
        if let Some(repo) = raw.strip_prefix("repo:") {
            let low = repo
                .trim_matches(|c: char| !c.is_alphanumeric() && c != '-' && c != '_')
                .to_ascii_lowercase();
            if low.len() >= 3 && !is_generic_path_segment(&low) {
                ws.repo_names.insert(low);
            }
        }
    }
    ws
}

pub(super) fn node_repo_anchors(node: &KnowledgeNode) -> (Vec<String>, Vec<String>) {
    let mut names = Vec::new();
    let mut paths = Vec::new();
    for tag in &node.tags {
        if let Some(v) = tag
            .strip_prefix("codebase:")
            .or_else(|| tag.strip_prefix("project:"))
        {
            let low = v.trim().to_ascii_lowercase();
            if low.len() >= 2 && !names.iter().any(|x| x == &low) {
                names.push(low);
            }
        } else if let Some(v) = tag
            .strip_prefix("git-root:")
            .or_else(|| tag.strip_prefix("repo:"))
        {
            let norm = normalize_ws_path(v);
            if !norm.is_empty() {
                if !paths.iter().any(|x| x == &norm) {
                    paths.push(norm.clone());
                }
                extract_path_repo_names(&norm, &mut names);
                if !norm.contains('/') && norm.len() >= 2 && !names.iter().any(|x| x == &norm) {
                    names.push(norm);
                }
            }
        }
    }
    (names, paths)
}

pub(super) fn prompt_mentions_word(prompt_lower: &str, needle: &str) -> bool {
    if needle.len() < 3 {
        return false;
    }
    let is_word = |c: char| c.is_alphanumeric() || c == '_' || c == '-';
    let mut start = 0;
    while let Some(rel) = prompt_lower.get(start..).and_then(|s| s.find(needle)) {
        let pos = start + rel;
        let end = pos + needle.len();
        let before_ok = prompt_lower
            .get(..pos)
            .and_then(|s| s.chars().next_back())
            .is_none_or(|c| !is_word(c));
        let after_ok = prompt_lower
            .get(end..)
            .and_then(|s| s.chars().next())
            .is_none_or(|c| !is_word(c));
        if before_ok && after_ok {
            return true;
        }
        start = pos.saturating_add(1);
    }
    false
}

pub(super) fn workspace_relation(
    node: &KnowledgeNode,
    ws: &ActiveWorkspace,
    prompt_lower: &str,
) -> WorkspaceRelation {
    if ws.repo_names.is_empty() && ws.norm_paths.is_empty() {
        return WorkspaceRelation::Global;
    }
    let (anchor_names, anchor_paths) = node_repo_anchors(node);
    if anchor_names.is_empty() && anchor_paths.is_empty() {
        let tag_hit = node.tags.iter().any(|t| {
            let tl = t.to_ascii_lowercase();
            ws.repo_names.contains(&tl)
        });
        return if tag_hit {
            WorkspaceRelation::SameRepo
        } else {
            WorkspaceRelation::Global
        };
    }
    if anchor_paths.iter().any(|p| ws.norm_paths.contains(p))
        || anchor_names.iter().any(|n| ws.repo_names.contains(n))
    {
        return WorkspaceRelation::SameRepo;
    }
    if anchor_names
        .iter()
        .any(|n| prompt_mentions_word(prompt_lower, n))
    {
        return WorkspaceRelation::ExplicitlyRequested;
    }
    WorkspaceRelation::ForeignRepo
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "Turn::stability is f32; finite FSRS stability fits within f32"
)]
pub(super) fn f64_to_f32(v: f64) -> f32 {
    v as f32
}

pub(super) fn build_retrieval_engine_subset(
    nodes: &[KnowledgeNode],
    indices: &[usize],
    links_by_source: &HashMap<String, Vec<TurnLink>>,
    char_cap: Option<usize>,
) -> RetrievalEngine {
    struct DayBucket {
        timestamp: i64,
        turns: Vec<(chrono::DateTime<Utc>, Turn)>,
    }
    let mut by_day: BTreeMap<String, DayBucket> = BTreeMap::new();
    for &idx in indices {
        let Some(node) = nodes.get(idx) else {
            continue;
        };
        let day = node.created_at.format("%Y/%m/%d").to_string();
        let ts = node.created_at.timestamp();
        let role = if node.tags.iter().any(|t| {
            t.eq_ignore_ascii_case("assistant") || t.eq_ignore_ascii_case("role:assistant")
        }) {
            "assistant"
        } else if node
            .tags
            .iter()
            .any(|t| t.eq_ignore_ascii_case("system") || t.eq_ignore_ascii_case("role:system"))
        {
            "system"
        } else {
            "user"
        }
        .to_string();
        let base_text = char_cap.map_or_else(
            || node.content.clone(),
            |cap| truncate_turn_text(&node.content, cap),
        );
        let content = if node.tags.is_empty() {
            base_text
        } else {
            format!("{base_text} [{}]", node.tags.join(" "))
        };
        let entry = by_day.entry(day).or_insert_with(|| DayBucket {
            timestamp: ts,
            turns: Vec::new(),
        });
        entry.timestamp = entry.timestamp.max(ts);
        entry.turns.push((
            node.created_at,
            Turn {
                id: node.id.clone(),
                role,
                content,
                links: links_by_source.get(&node.id).cloned().unwrap_or_default(),
                stability: f64_to_f32(node.stability),
            },
        ));
    }
    let sessions: Vec<Session> = by_day
        .into_iter()
        .map(|(day, mut bucket)| {
            bucket
                .turns
                .sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.id.cmp(&b.1.id)));
            let turns = bucket.turns.into_iter().map(|(_, turn)| turn).collect();
            Session {
                id: format!("day:{day}"),
                date: day,
                timestamp: bucket.timestamp,
                turns,
            }
        })
        .collect();
    RetrievalEngine::new(&sessions, Params::default())
}

pub(super) fn tokenize_query_with_derivations(prompt: &str) -> HashSet<String> {
    let mut terms: HashSet<String> = tokenize_for_prefilter(prompt).into_iter().collect();
    let mut extras = Vec::new();
    for raw in prompt.split(|c: char| !c.is_ascii_alphabetic()) {
        if raw.len() >= 4 {
            let low = raw.to_ascii_lowercase();
            if !is_prefilter_stopword(&low) {
                for rel in vestige_core::wordnet::derivational_relatives_if_ready(&low, 4)
                    .unwrap_or_default()
                {
                    let s = stem(&rel);
                    if s.len() >= 3 && !is_prefilter_stopword(&s) {
                        extras.push(s);
                    }
                }
            }
        }
    }
    terms.extend(extras);
    terms
}

#[allow(
    clippy::too_many_arguments,
    reason = "each argument is an independent filter chosen by the caller"
)]
pub(super) fn select_prefilter_candidates(
    snapshot: &PacketSnapshot,
    scope: &str,
    prompt: &str,
    prompt_lower: &str,
    active_ws: &ActiveWorkspace,
    entities: &BTreeSet<String>,
    index_hits: &BTreeSet<String>,
    include_commit_receipts: bool,
) -> Vec<usize> {
    let n = snapshot.nodes.len();
    let q_terms = tokenize_query_with_derivations(prompt);
    let informative_terms: Vec<String> = q_terms
        .iter()
        .filter(|term| {
            let Some(post) = snapshot.postings.get(term.as_str()) else {
                return false;
            };
            n < 6
                || super::super::wire_codec::corpus_shannon_ic_q16(post.len(), n)
                    >= super::super::wire_codec::PREFILTER_MIN_IC_Q16
        })
        .cloned()
        .collect();
    let node_allowed = |idx: usize| {
        snapshot.nodes.get(idx).is_some_and(|node| {
            !is_auto_hook_prose(node)
                && (include_commit_receipts || !is_commit_receipt_node(node))
                && workspace_relation(node, active_ws, prompt_lower)
                    != WorkspaceRelation::ForeignRepo
        })
    };

    // Execute pure Q16.16 128-doc Block-Max WAND via MaterializedRetrievalView.
    let mut bmw_hits: HashMap<usize, i64> = HashMap::new();
    let mut ranked_bmw: Vec<(usize, i64)> = Vec::new();
    if !informative_terms.is_empty()
        && let Some(view_arc) = snapshot.bmw_view.as_ref()
        && let Ok(mut view) = view_arc.lock()
    {
        let scored = view.search_bmw(scope, &informative_terms, PREFILTER_CANDIDATE_CAP);
        for doc in scored {
            if let Some(&idx) = snapshot.pos_by_id.get(&doc.doc_id)
                && node_allowed(idx)
            {
                bmw_hits.insert(idx, doc.score_q16);
                ranked_bmw.push((idx, doc.score_q16));
            }
        }
    }

    let mut chosen: Vec<usize> = Vec::with_capacity(PREFILTER_CANDIDATE_CAP);
    let mut seen: HashSet<usize> = HashSet::with_capacity(PREFILTER_CANDIDATE_CAP * 2);
    let mut push = |idx: usize| -> bool {
        if node_allowed(idx) && chosen.len() < PREFILTER_CANDIDATE_CAP && seen.insert(idx) {
            chosen.push(idx);
        }
        chosen.len() >= PREFILTER_CANDIDATE_CAP
    };

    for tag in entities {
        if let Some(idxs) = snapshot.nodes_by_entity.get(tag) {
            for &idx in idxs.iter().take(24) {
                push(idx);
            }
        }
    }
    for (idx, _) in ranked_bmw {
        push(idx);
    }
    if !index_hits.is_empty() {
        let mut idx_candidates: Vec<usize> = index_hits
            .iter()
            .filter_map(|hit| snapshot.index_tag_postings.get(hit.as_str()))
            .flatten()
            .copied()
            .collect();
        idx_candidates.sort_unstable();
        idx_candidates.dedup();
        for idx in idx_candidates {
            if push(idx) {
                break;
            }
        }
    }
    // Prioritize active-repo, global owner/pinned, and Q16.16 BMW-matching standing directives.
    let mut prioritized_standing: Vec<((bool, bool, bool, i64), usize)> = snapshot
        .standing_idx
        .iter()
        .copied()
        .filter_map(|idx| {
            let node = snapshot.nodes.get(idx)?;
            if is_auto_hook_prose(node) {
                return None;
            }
            let rel = workspace_relation(node, active_ws, prompt_lower);
            if rel == WorkspaceRelation::ForeignRepo {
                return None;
            }
            let has_bmw = bmw_hits.get(&idx).is_some_and(|&s| s > 0);
            let same_repo = rel == WorkspaceRelation::SameRepo;
            let owner_pin = is_owner_or_pinned(node);
            Some((
                (has_bmw, same_repo, owner_pin, node.created_at.timestamp()),
                idx,
            ))
        })
        .collect();
    prioritized_standing.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    for (_, idx) in prioritized_standing.into_iter().take(32) {
        if push(idx) {
            break;
        }
    }
    chosen
}

pub(super) fn fast_bridges(
    nodes: &[KnowledgeNode],
    by_tag: &HashMap<String, Vec<usize>>,
    seed_indexes: &[usize],
    limit: usize,
    node_allowed: impl Fn(&KnowledgeNode) -> bool,
) -> Vec<lexical::TagBridge> {
    if limit == 0 || seed_indexes.is_empty() {
        return Vec::new();
    }
    let is_id_tag = |tag: &str| IDENTITY_PREFIXES.iter().any(|p| tag.starts_with(p));
    let mut start: BTreeSet<&str> = BTreeSet::new();
    for &idx in seed_indexes {
        if let Some(node) = nodes.get(idx) {
            start.extend(
                node.tags
                    .iter()
                    .map(String::as_str)
                    .filter(|t| is_id_tag(t)),
            );
        }
    }
    if start.is_empty() {
        return Vec::new();
    }
    let seed_set: HashSet<usize> = seed_indexes.iter().copied().collect();
    let mut direct: Vec<(usize, &str)> = Vec::new();
    let mut direct_seen: HashSet<usize> = HashSet::new();
    for &tag in &start {
        if let Some(list) = by_tag.get(tag) {
            for &idx in list {
                if !seed_set.contains(&idx)
                    && nodes.get(idx).is_some_and(&node_allowed)
                    && direct_seen.insert(idx)
                {
                    direct.push((idx, tag));
                    if direct.len() >= 64 {
                        break;
                    }
                }
            }
        }
    }
    let mut found: Vec<lexical::TagBridge> = Vec::new();
    let mut found_seen: HashSet<usize> = HashSet::new();
    for (middle, shared) in direct {
        let Some(mid_node) = nodes.get(middle).filter(|n| node_allowed(n)) else {
            continue;
        };
        for onward in &mid_node.tags {
            if !is_id_tag(onward) || start.contains(onward.as_str()) {
                continue;
            }
            if let Some(fars) = by_tag.get(onward.as_str()) {
                for &far in fars {
                    if far == middle || seed_set.contains(&far) {
                        continue;
                    }
                    let Some(far_node) = nodes.get(far).filter(|n| node_allowed(n)) else {
                        continue;
                    };
                    if far_node.tags.iter().any(|t| start.contains(t.as_str()))
                        || !found_seen.insert(far)
                    {
                        continue;
                    }
                    found.push(lexical::TagBridge {
                        index: far,
                        path: [shared.to_string(), mid_node.id.clone(), onward.clone()],
                    });
                    if found.len() >= limit {
                        return found;
                    }
                }
            }
        }
    }
    found
}

pub(super) fn for_each_day_key(text: &str, mut visit: impl FnMut(String)) {
    for raw in text.split(|c: char| !(c.is_ascii_digit() || c == '-' || c == '/')) {
        if raw.len() == 10
            && let Some(date) = parse_iso_or_slash_date(raw)
        {
            visit(format!(
                "day:{:04}-{:02}-{:02}",
                date.year(),
                date.month(),
                date.day()
            ));
        }
    }
}
