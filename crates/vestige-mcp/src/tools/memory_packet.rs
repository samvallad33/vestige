//! Read-only packets for local lifecycle hooks.

use chrono::{Datelike, Days, NaiveDate, Utc, Weekday};
use daachorse::DoubleArrayAhoCorasick;
use rapidhash::HashMapExt;
use rapidhash::fast::RapidHashMap;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use vestige_core::retrieval::materialized_view::{MaterializedRetrievalView, ViewDelta};
use vestige_core::retrieval::{Params, Query, RetrievalEngine, Session, Turn, TurnLink, stem};
use vestige_core::{KnowledgeNode, RerankCandidate, RerankProvider, RerankRequest, Storage};

use super::lexical::{self, HOOK_CHAR_BUDGET};

const FULL_ENGINE_NODE_CAP: usize = 2048;
const PREFILTER_CANDIDATE_CAP: usize = 512;
const LARGE_STORE_TURN_CHAR_CAP: usize = 1_600;
const MIN_PACKET_RAW_SCORE: f64 = 0.25;
const MIN_ZERO_OVERLAP_RAW_SCORE: f64 = 1.0;
const IDENTITY_PREFIXES: &[&str] = &["person:", "place:", "food:", "file:", "service:", "symbol:"];
const MONTHS: [&str; 12] = [
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
];

type EntitySurface = (String, String, String, Option<String>, Option<String>);

#[derive(Clone)]
struct PacketSnapshot {
    nodes: Arc<Vec<KnowledgeNode>>,
    pos_by_id: Arc<HashMap<String, usize>>,
    scores: Arc<RapidHashMap<String, i128>>,
    receipts: Arc<Vec<Value>>,
    receipts_by_memory: Arc<RapidHashMap<String, Vec<usize>>>,
    has_temporal_bounds: bool,
    links_by_source: Arc<HashMap<String, Vec<TurnLink>>>,
    entity_tags: Arc<Vec<String>>,
    person_tags: Arc<Vec<String>>,
    entity_ac: Option<Arc<DoubleArrayAhoCorasick<u32>>>,
    surface_entities: Arc<Vec<Vec<usize>>>,
    surface_persons: Arc<Vec<Vec<usize>>>,
    nodes_by_entity: Arc<HashMap<String, Vec<usize>>>,
    index_tag_postings: Arc<RapidHashMap<String, Vec<usize>>>,
    postings: Arc<HashMap<String, Vec<(u32, u16)>>>,
    bmw_view: Option<Arc<Mutex<MaterializedRetrievalView>>>,
    standing_idx: Arc<Vec<usize>>,
    full_retrieval: Option<Arc<RetrievalEngine>>,
}

struct CachedPacketSnapshot {
    stamp: (usize, u64, u64),
    snapshot: PacketSnapshot,
}

fn packet_cache() -> &'static Mutex<HashMap<(PathBuf, String), CachedPacketSnapshot>> {
    static CACHE: OnceLock<Mutex<HashMap<(PathBuf, String), CachedPacketSnapshot>>> =
        OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn is_standing_node(node: &KnowledgeNode) -> bool {
    matches!(node.node_type.as_str(), "decision" | "correction" | "rule")
        || node.tags.iter().any(|t| {
            vestige_hook::rules::is_authority_tag(t)
                || t.trim()
                    .get(..7)
                    .is_some_and(|p| p.eq_ignore_ascii_case("forbid:"))
        })
}

fn truncate_turn_text(text: &str, max_chars: usize) -> String {
    if text.len() <= max_chars {
        text.to_string()
    } else {
        text.chars().take(max_chars).collect()
    }
}

fn is_prefilter_stopword(tok: &str) -> bool {
    // Strictly closed-class grammatical function words only; corpus-level filtering
    // uses deterministic Q16.16 Shannon Information Content (`corpus_shannon_ic_q16`).
    super::wire_codec::is_closed_class_pronoun(tok)
        || matches!(
            tok,
            "the"
                | "and"
                | "for"
                | "with"
                | "from"
                | "not"
                | "but"
                | "into"
                | "onto"
                | "over"
                | "under"
                | "about"
                | "then"
                | "than"
                | "have"
                | "has"
                | "had"
                | "are"
                | "was"
                | "were"
                | "will"
                | "would"
                | "could"
                | "should"
                | "can"
                | "been"
                | "being"
                | "did"
                | "does"
                | "doing"
                | "done"
                | "also"
                | "all"
                | "any"
                | "some"
                | "every"
        )
}

fn is_bogus_person_name(name_lower: &str) -> bool {
    // Strictly closed-class grammatical pronoun guard; zero open-domain noun lists.
    super::wire_codec::is_closed_class_pronoun(name_lower)
}

fn is_auto_hook_prose(node: &KnowledgeNode) -> bool {
    node.tags.iter().any(|t| t == "auto-hook")
        && !node
            .tags
            .iter()
            .any(|t| vestige_hook::rules::is_authority_tag(t))
}

fn is_commit_receipt_node(node: &KnowledgeNode) -> bool {
    node.tags
        .iter()
        .any(|t| t == crate::commit_receipt::RECEIPT_TAG || t == crate::commit_receipt::AUTO_TAG)
}

fn prompt_names_commit_sha(prompt: &str) -> bool {
    prompt
        .split(|c: char| !(c.is_ascii_alphanumeric() || c == ':' || c == '-' || c == '_'))
        .any(|tok| {
            let hex = tok.strip_prefix("commit:").unwrap_or(tok);
            (7..=40).contains(&hex.len())
                && hex.bytes().all(|b| b.is_ascii_hexdigit())
                && hex.bytes().any(|b| b.is_ascii_digit())
        })
}

fn push_prefilter_token(cur: &mut String, out: &mut Vec<String>) {
    if cur.len() >= 2 && !is_prefilter_stopword(cur) {
        let raw = std::mem::take(cur);
        let stemmed = stem(&raw);
        if stemmed.len() >= 2 && !is_prefilter_stopword(&stemmed) {
            out.push(stemmed);
        } else {
            out.push(raw);
        }
    } else {
        cur.clear();
    }
}

fn tokenize_for_prefilter(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            cur.extend(ch.to_lowercase());
        } else if !cur.is_empty() {
            push_prefilter_token(&mut cur, &mut out);
        }
    }
    if !cur.is_empty() {
        push_prefilter_token(&mut cur, &mut out);
    }
    out
}

#[derive(Default)]
struct ActiveWorkspace {
    repo_names: BTreeSet<String>,
    norm_paths: BTreeSet<String>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum WorkspaceRelation {
    SameRepo,
    Global,
    ExplicitlyRequested,
    ForeignRepo,
}

fn is_owner_or_pinned(node: &KnowledgeNode) -> bool {
    node.tags.iter().any(|t| {
        vestige_hook::rules::is_authority_tag(t)
            || t.trim()
                .get(..7)
                .is_some_and(|p| p.eq_ignore_ascii_case("forbid:"))
    })
}

fn normalize_ws_path(raw: &str) -> String {
    let mut s = raw.trim().replace('\\', "/");
    while let Some(rest) = s.strip_prefix("//?/") {
        s = rest.to_string();
    }
    while s.len() > 1 && s.ends_with('/') {
        s.pop();
    }
    s.to_ascii_lowercase()
}

fn is_generic_path_segment(seg: &str) -> bool {
    matches!(
        seg,
        "users"
            | "home"
            | "worktrees"
            | "documents"
            | "projects"
            | "repos"
            | "src"
            | "tmp"
            | "temp"
            | "desktop"
            | "downloads"
            | "bridge"
    )
}

fn extract_path_repo_names(norm_path: &str, out: &mut Vec<String>) {
    let segs: Vec<&str> = norm_path.split('/').filter(|s| !s.is_empty()).collect();
    if segs.is_empty() {
        return;
    }
    // User home directories (e.g. /Users/sam, /home/sam, c:/users/sam) are not repo roots.
    if segs.len() >= 2
        && segs
            .get(segs.len() - 2)
            .is_some_and(|p| *p == "users" || *p == "home")
    {
        return;
    }
    if let Some(&leaf) = segs.last()
        && leaf.len() >= 3
        && !is_generic_path_segment(leaf)
        && !out.iter().any(|x| x == leaf)
    {
        out.push(leaf.to_string());
    }
    for (i, &seg) in segs.iter().enumerate() {
        if seg == "worktrees"
            && let Some(&repo_seg) = segs.get(i + 1)
            && repo_seg.len() >= 3
            && !is_generic_path_segment(repo_seg)
            && !out.iter().any(|x| x == repo_seg)
        {
            out.push(repo_seg.to_string());
        }
    }
}

fn resolve_worktree_parent_repo(cwd: &str, ws: &mut ActiveWorkspace) {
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

fn resolve_active_workspace(cwd_opt: Option<&str>, prompt: &str) -> ActiveWorkspace {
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

fn node_repo_anchors(node: &KnowledgeNode) -> (Vec<String>, Vec<String>) {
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

fn prompt_mentions_word(prompt_lower: &str, needle: &str) -> bool {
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

fn workspace_relation(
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
fn f64_to_f32(v: f64) -> f32 {
    v as f32
}

fn build_retrieval_engine_subset(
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

fn tokenize_query_with_derivations(prompt: &str) -> HashSet<String> {
    let mut terms: HashSet<String> = tokenize_for_prefilter(prompt).into_iter().collect();
    let mut extras = Vec::new();
    for raw in prompt.split(|c: char| !c.is_ascii_alphabetic()) {
        if raw.len() >= 4 {
            let low = raw.to_ascii_lowercase();
            if !is_prefilter_stopword(&low) {
                for rel in vestige_core::wordnet::derivational_relatives(&low, 4) {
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
fn select_prefilter_candidates(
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
                || super::wire_codec::corpus_shannon_ic_q16(post.len(), n)
                    >= super::wire_codec::PREFILTER_MIN_IC_Q16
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

fn fast_bridges(
    nodes: &[KnowledgeNode],
    by_tag: &HashMap<String, Vec<usize>>,
    seed_indexes: &[usize],
    limit: usize,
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
                if !seed_set.contains(&idx) && direct_seen.insert(idx) {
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
        let Some(mid_node) = nodes.get(middle) else {
            continue;
        };
        for onward in &mid_node.tags {
            if !is_id_tag(onward) || start.contains(onward.as_str()) {
                continue;
            }
            if let Some(fars) = by_tag.get(onward.as_str()) {
                for &far in fars {
                    if far == middle
                        || seed_set.contains(&far)
                        || !found_seen.insert(far)
                        || nodes
                            .get(far)
                            .is_some_and(|n| n.tags.iter().any(|t| start.contains(t.as_str())))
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

fn for_each_day_key(text: &str, mut visit: impl FnMut(String)) {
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

fn load_cached_snapshot(storage: &Storage, scope: &str) -> Result<PacketSnapshot, String> {
    let stamp = crate::circuit_index::fast_store_stamp(storage);
    let key = (storage.db_path().to_path_buf(), scope.to_string());
    if stamp.0 > 0
        && let Ok(guard) = packet_cache().lock()
        && let Some(hit) = guard.get(&key)
        && hit.stamp == stamp
    {
        return Ok(hit.snapshot.clone());
    }
    let raw_nodes = storage
        .get_all_nodes_in_scope(scope, i32::MAX, 0)
        .map_err(|e| e.to_string())?;
    let retired = storage.superseded_node_ids().map_err(|e| e.to_string())?;
    let live_nodes: Vec<KnowledgeNode> = raw_nodes
        .into_iter()
        .filter(|n| !retired.contains(&n.id))
        .collect();
    let receipts = Arc::new(storage.salience_receipts().map_err(|e| e.to_string())?);
    let score_map = scores_from_receipts(receipts.as_ref());
    let mut receipts_by_memory: RapidHashMap<String, Vec<usize>> =
        RapidHashMap::with_capacity(receipts.len());
    for (ri, row) in receipts.iter().enumerate().rev() {
        if let Some(id) = row.get("memory_id").and_then(Value::as_str) {
            receipts_by_memory
                .entry(id.to_owned())
                .or_default()
                .push(ri);
        }
    }
    let has_temporal_bounds = live_nodes
        .iter()
        .any(|n| n.valid_from.is_some() || n.valid_until.is_some());

    let mut links_by_source: HashMap<String, Vec<TurnLink>> = HashMap::new();
    for edge in storage.get_all_connections().unwrap_or_default() {
        links_by_source
            .entry(edge.source_id)
            .or_default()
            .push(TurnLink {
                kind: edge.link_type,
                to: edge.target_id,
                degree: 0,
            });
    }

    let mut pos_by_id: HashMap<String, usize> = HashMap::with_capacity(live_nodes.len());
    let mut entity_seen: HashSet<String> = HashSet::new();
    let mut entity_surfaces: Vec<EntitySurface> = Vec::new();
    let mut person_seen: HashSet<String> = HashSet::new();
    let mut person_surfaces: Vec<(String, String, String)> = Vec::new();
    let mut nodes_by_entity: HashMap<String, Vec<usize>> = HashMap::new();
    let mut index_tag_postings: RapidHashMap<String, Vec<usize>> = RapidHashMap::new();
    let mut postings: HashMap<String, Vec<(u32, u16)>> = HashMap::new();
    let mut standing_idx: Vec<usize> = Vec::new();
    let use_bmw_view = live_nodes.len() > FULL_ENGINE_NODE_CAP;
    let mut bmw_builder = use_bmw_view.then(MaterializedRetrievalView::new);
    let mut bmw_lsn = 0u64;

    for (idx, node) in live_nodes.iter().enumerate() {
        pos_by_id.insert(node.id.clone(), idx);
        if is_standing_node(node) {
            standing_idx.push(idx);
        }
        let mut push_idx_tag = |k: &str| {
            let list = index_tag_postings.entry(k.to_owned()).or_default();
            if list.last().copied() != Some(idx) {
                list.push(idx);
            }
        };
        for_each_day_key(&node.content, |k| push_idx_tag(&k));
        for tag in &node.tags {
            if ["avoid:", "yearly:", "facts-of:", "day:", "date:"]
                .iter()
                .any(|p| tag.starts_with(p))
            {
                push_idx_tag(tag);
            }
            if tag.starts_with("date:") || tag.starts_with("day:") {
                for_each_day_key(tag, |k| push_idx_tag(&k));
            }
            if let Some(name) = tag.strip_prefix("person:")
                && (name.is_empty() || is_bogus_person_name(&name.to_lowercase()))
            {
                continue;
            }
            if IDENTITY_PREFIXES.iter().any(|p| tag.starts_with(p)) {
                nodes_by_entity.entry(tag.clone()).or_default().push(idx);
                if entity_seen.insert(tag.clone()) {
                    let lower = tag.to_lowercase();
                    let surface_lower =
                        lower.split_once(':').map_or_default(|(_, s)| s.to_string());
                    let (leaf_lower, leaf_spaced_lower) = if lower.starts_with("symbol:")
                        && let Some((_, leaf)) = lower.rsplit_once(':')
                        && !leaf.is_empty()
                    {
                        (
                            Some(leaf.to_string()),
                            leaf.contains('~').then(|| leaf.replace('~', " ")),
                        )
                    } else {
                        (None, None)
                    };
                    entity_surfaces.push((
                        tag.clone(),
                        lower,
                        surface_lower,
                        leaf_lower,
                        leaf_spaced_lower,
                    ));
                }
                if let Some(name) = tag.strip_prefix("person:")
                    && !name.is_empty()
                    && !is_bogus_person_name(&name.to_lowercase())
                    && person_seen.insert(tag.clone())
                {
                    person_surfaces.push((tag.clone(), tag.to_lowercase(), name.to_lowercase()));
                }
            }
        }
        let mut tf: HashMap<String, u16> = HashMap::new();
        let slice = node
            .content
            .get(..node.content.floor_char_boundary(4096))
            .unwrap_or(&node.content);
        let mut bmw_tokens: Vec<String> = Vec::new();
        for tok in tokenize_for_prefilter(slice) {
            if use_bmw_view {
                bmw_tokens.push(tok.clone());
            }
            let e = tf.entry(tok).or_insert(0);
            *e = e.saturating_add(1);
        }
        for tag in &node.tags {
            for tok in tokenize_for_prefilter(tag) {
                if use_bmw_view {
                    bmw_tokens.push(tok.clone());
                    bmw_tokens.push(tok.clone());
                }
                let e = tf.entry(tok).or_insert(0);
                *e = e.saturating_add(2);
            }
        }
        if let Some(view) = bmw_builder.as_mut() {
            bmw_lsn = bmw_lsn.saturating_add(1);
            let _ = view.apply_delta(
                bmw_lsn,
                ViewDelta::Upsert {
                    doc_id: node.id.clone(),
                    scope: scope.to_string(),
                    tokens: bmw_tokens,
                    created_at_ms: node.created_at.timestamp_millis(),
                },
            );
        }
        let idx_u32 = u32::try_from(idx).unwrap_or(u32::MAX);
        for (tok, count) in tf {
            postings.entry(tok).or_default().push((idx_u32, count));
        }
    }

    let (entity_ac, surface_entities, surface_persons) = {
        type PatState<'a> = (
            RapidHashMap<&'a str, u32>,
            Vec<(&'a str, u32)>,
            Vec<Vec<usize>>,
            Vec<Vec<usize>>,
        );
        fn add_pat<'a>(
            pat: &'a str,
            ent_idx: Option<usize>,
            per_idx: Option<usize>,
            state: &mut PatState<'a>,
        ) {
            if pat.is_empty() {
                return;
            }
            let pid = if let Some(&id) = state.0.get(pat) {
                id
            } else {
                let id = u32::try_from(state.1.len()).unwrap_or(u32::MAX);
                state.0.insert(pat, id);
                state.1.push((pat, id));
                state.2.push(Vec::new());
                state.3.push(Vec::new());
                id
            };
            let pid_usize = usize::try_from(pid).unwrap_or(usize::MAX);
            if let Some(ei) = ent_idx
                && let Some(slot) = state.2.get_mut(pid_usize)
            {
                slot.push(ei);
            }
            if let Some(pi) = per_idx
                && let Some(slot) = state.3.get_mut(pid_usize)
            {
                slot.push(pi);
            }
        }
        let mut st: PatState<'_> = (RapidHashMap::new(), Vec::new(), Vec::new(), Vec::new());
        for (ei, (_, lower, surface_lower, leaf_lower, leaf_spaced_lower)) in
            entity_surfaces.iter().enumerate()
        {
            add_pat(lower, Some(ei), None, &mut st);
            add_pat(surface_lower, Some(ei), None, &mut st);
            if let Some(leaf) = leaf_lower.as_deref() {
                add_pat(leaf, Some(ei), None, &mut st);
            }
            if let Some(spaced) = leaf_spaced_lower.as_deref() {
                add_pat(spaced, Some(ei), None, &mut st);
            }
        }
        for (pi, (_, lower, name_lower)) in person_surfaces.iter().enumerate() {
            add_pat(lower, None, Some(pi), &mut st);
            add_pat(name_lower, None, Some(pi), &mut st);
        }
        let ac = if st.1.is_empty() {
            None
        } else {
            match DoubleArrayAhoCorasick::with_values(st.1) {
                Ok(built) => Some(Arc::new(built)),
                Err(err) => {
                    tracing::error!(error = %err, "entity_ac build failed; exact entity matching degraded");
                    None
                }
            }
        };
        (ac, st.2, st.3)
    };
    let entity_tags: Vec<String> = entity_surfaces.into_iter().map(|(raw, ..)| raw).collect();
    let person_tags: Vec<String> = person_surfaces.into_iter().map(|(raw, ..)| raw).collect();

    let full_retrieval = (live_nodes.len() <= FULL_ENGINE_NODE_CAP).then(|| {
        let all_idx: Vec<usize> = (0..live_nodes.len()).collect();
        Arc::new(build_retrieval_engine_subset(
            &live_nodes,
            &all_idx,
            &links_by_source,
            None,
        ))
    });

    let snapshot = PacketSnapshot {
        nodes: Arc::new(live_nodes),
        pos_by_id: Arc::new(pos_by_id),
        scores: Arc::new(score_map),
        receipts,
        receipts_by_memory: Arc::new(receipts_by_memory),
        has_temporal_bounds,
        links_by_source: Arc::new(links_by_source),
        entity_tags: Arc::new(entity_tags),
        person_tags: Arc::new(person_tags),
        entity_ac,
        surface_entities: Arc::new(surface_entities),
        surface_persons: Arc::new(surface_persons),
        nodes_by_entity: Arc::new(nodes_by_entity),
        index_tag_postings: Arc::new(index_tag_postings),
        postings: Arc::new(postings),
        bmw_view: bmw_builder.map(|v| Arc::new(Mutex::new(v))),
        standing_idx: Arc::new(standing_idx),
        full_retrieval,
    };
    if stamp.0 > 0
        && let Ok(mut guard) = packet_cache().lock()
    {
        if guard.len() >= 16 {
            guard.clear();
        }
        guard.insert(
            key,
            CachedPacketSnapshot {
                stamp,
                snapshot: snapshot.clone(),
            },
        );
    }
    Ok(snapshot)
}

pub(crate) fn scores_from_receipts(receipts: &[Value]) -> RapidHashMap<String, i128> {
    let mut scores = RapidHashMap::with_capacity(receipts.len());
    for row in receipts {
        if let (Some(id), Some(old), Some(new)) = (
            row.get("memory_id").and_then(Value::as_str),
            row.get("old_stability_q").and_then(Value::as_i64),
            row.get("new_stability_q").and_then(Value::as_i64),
        ) {
            *scores.entry(id.to_owned()).or_default() += i128::from(new) - i128::from(old);
        }
    }
    scores
}

pub(crate) fn scores(storage: &Storage) -> RapidHashMap<String, i128> {
    scores_from_receipts(&storage.salience_receipts().unwrap_or_default())
}

pub(crate) fn compare(
    a: &KnowledgeNode,
    b: &KnowledgeNode,
    scores: &RapidHashMap<String, i128>,
) -> std::cmp::Ordering {
    scores
        .get(&b.id)
        .copied()
        .unwrap_or_default()
        .cmp(&scores.get(&a.id).copied().unwrap_or_default())
        .then_with(|| b.stability.total_cmp(&a.stability))
        .then_with(|| b.created_at.cmp(&a.created_at))
        .then_with(|| b.id.cmp(&a.id))
}

fn thing_words(raw: &str) -> Vec<String> {
    raw.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(|w| {
            let w = w.to_lowercase();
            let n = w.chars().count();
            if n > 4
                && let Some(stem) = w.strip_suffix("ies")
            {
                format!("{stem}y")
            } else if n > 4
                && let Some(stem) = w.strip_suffix("oes")
            {
                format!("{stem}o")
            } else if n > 3
                && !w.ends_with("ss")
                && !w.ends_with("us")
                && let Some(stem) = w.strip_suffix('s')
            {
                stem.to_string()
            } else {
                w
            }
        })
        .collect()
}

fn thing_keys(raw: &str) -> BTreeSet<String> {
    let words = thing_words(raw);
    let mut keys = BTreeSet::new();
    for len in 1..=3 {
        for run in words.windows(len) {
            let key = run.join("-");
            if key.chars().count() >= 3 {
                keys.insert(key);
            }
        }
    }
    keys
}

fn parse_iso_or_slash_date(word: &str) -> Option<NaiveDate> {
    let sep = if word.contains('-') { '-' } else { '/' };
    let parts: Vec<&str> = word.split(sep).collect();
    let [y, m, d] = parts.as_slice() else {
        return None;
    };
    if y.len() != 4
        || m.len() != 2
        || d.len() != 2
        || ![y, m, d]
            .iter()
            .all(|s| s.bytes().all(|b| b.is_ascii_digit()))
    {
        return None;
    }
    NaiveDate::from_ymd_opt(y.parse().ok()?, m.parse().ok()?, d.parse().ok()?)
}

fn insert_date_keys(tags: &mut BTreeSet<String>, date: NaiveDate) {
    let (y, m, d) = (date.year(), date.month(), date.day());
    tags.insert(format!("day:{y:04}-{m:02}-{d:02}"));
    tags.insert(format!("date:{y:04}-{m:02}-{d:02}"));
    tags.insert(format!("date:{y:04}/{m:02}/{d:02}"));
    tags.insert(format!("yearly:{m:02}-{d:02}"));
}

fn insert_day_window(tags: &mut BTreeSet<String>, center: NaiveDate, tol: u64) {
    for delta in 0..=tol {
        if let Some(d) = center.checked_sub_days(Days::new(delta)) {
            tags.insert(format!("day:{}", d.format("%Y-%m-%d")));
        }
        if let Some(d) = center.checked_add_days(Days::new(delta)) {
            tags.insert(format!("day:{}", d.format("%Y-%m-%d")));
        }
    }
}

fn word_number(token: &str) -> Option<u64> {
    if let Ok(n) = token.parse::<u64>() {
        return (1..=365).contains(&n).then_some(n);
    }
    match token {
        "a" | "an" | "one" => Some(1),
        "couple" | "two" => Some(2),
        "three" => Some(3),
        "four" => Some(4),
        "five" => Some(5),
        "six" => Some(6),
        "seven" => Some(7),
        "eight" => Some(8),
        "nine" => Some(9),
        "ten" => Some(10),
        "eleven" => Some(11),
        "twelve" => Some(12),
        _ => None,
    }
}

fn parse_weekday(token: &str) -> Option<Weekday> {
    match token {
        "monday" => Some(Weekday::Mon),
        "tuesday" => Some(Weekday::Tue),
        "wednesday" => Some(Weekday::Wed),
        "thursday" => Some(Weekday::Thu),
        "friday" => Some(Weekday::Fri),
        "saturday" => Some(Weekday::Sat),
        "sunday" => Some(Weekday::Sun),
        _ => None,
    }
}

fn content_matches_day_hit(content: &str, hits: &BTreeSet<String>) -> bool {
    let mut matched = false;
    for_each_day_key(content, |key| {
        if hits.contains(&key) {
            matched = true;
        }
    });
    matched
}

fn joins_index(node: &KnowledgeNode, hits: &BTreeSet<String>, has_day_hits: bool) -> bool {
    !hits.is_empty()
        && (node.tags.iter().any(|tag| {
            hits.contains(tag)
                || (has_day_hits
                    && (tag.starts_with("date:") || tag.starts_with("day:"))
                    && content_matches_day_hit(tag, hits))
        }) || (has_day_hits && content_matches_day_hit(&node.content, hits)))
}

pub(crate) fn index_tags(prompt: &str) -> BTreeSet<String> {
    let mut tags: BTreeSet<String> = thing_keys(prompt)
        .into_iter()
        .map(|k| format!("avoid:{k}"))
        .collect();
    let lower = prompt.to_lowercase();
    let words: Vec<&str> = lower
        .split(|c: char| !(c.is_alphanumeric() || c == '-' || c == '/'))
        .filter(|w| !w.is_empty())
        .collect();
    let mut explicit_dates = Vec::new();
    for (i, word) in words.iter().enumerate() {
        if let Some(date) = parse_iso_or_slash_date(word) {
            insert_date_keys(&mut tags, date);
            explicit_dates.push(date);
        }
        if let Some(month) = MONTHS.iter().position(|name| name == word)
            && let Some(day @ 1..=31) = words.get(i + 1).map(|w| {
                w.trim_end_matches(char::is_alphabetic)
                    .parse::<u32>()
                    .unwrap_or(0)
            })
        {
            tags.insert(format!("yearly:{:02}-{day:02}", month + 1));
        }
    }

    let asks_how_long_ago = words.windows(4).any(|w| {
        matches!(
            w,
            [
                "how",
                "many" | "long",
                "day" | "days" | "week" | "weeks" | "month" | "months" | "year" | "years",
                "ago" | "passed" | "have" | "had"
            ]
        )
    });
    if !asks_how_long_ago {
        let anchor = explicit_dates
            .first()
            .copied()
            .unwrap_or_else(|| Utc::now().date_naive());
        for (i, word) in words.iter().enumerate() {
            if *word == "yesterday"
                && let Some(d) = anchor.checked_sub_days(Days::new(1))
            {
                tags.insert(format!("day:{}", d.format("%Y-%m-%d")));
            }
            if *word == "ago"
                && i >= 2
                && let Some(&unit) = words.get(i - 1)
            {
                let raw_n = if i >= 4
                    && words.get(i - 3).copied() == Some("couple")
                    && words.get(i - 2).copied() == Some("of")
                {
                    Some(2)
                } else {
                    words.get(i - 2).and_then(|w| word_number(w))
                };
                if let Some(n) = raw_n {
                    let center_tol = if unit.starts_with("day") {
                        Some((n, 1u64))
                    } else if unit.starts_with("week") {
                        Some((7 * n, 3u64))
                    } else if unit.starts_with("month") {
                        Some((30 * n, 5u64))
                    } else {
                        None
                    };
                    if let Some((days_back, tol)) = center_tol
                        && let Some(center) = anchor.checked_sub_days(Days::new(days_back))
                    {
                        insert_day_window(&mut tags, center, tol);
                    }
                }
            }
            if matches!(*word, "last" | "past" | "previous")
                && let Some(&next) = words.get(i + 1)
            {
                if let Some(target_wd) = parse_weekday(next) {
                    let cur = anchor.weekday().num_days_from_monday();
                    let tgt = target_wd.num_days_from_monday();
                    let diff = match (cur + 7 - tgt) % 7 {
                        0 => 7,
                        d => d,
                    };
                    if let Some(center) = anchor.checked_sub_days(Days::new(u64::from(diff))) {
                        insert_day_window(&mut tags, center, 1);
                    }
                } else if next == "weekend" {
                    for back in 1..=7u64 {
                        if let Some(d) = anchor.checked_sub_days(Days::new(back))
                            && matches!(d.weekday(), Weekday::Sat | Weekday::Sun)
                        {
                            tags.insert(format!("day:{}", d.format("%Y-%m-%d")));
                        }
                    }
                }
            }
        }
    }
    tags
}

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
            "backfill_autofire": super::backfill::autofire_enabled(),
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

    let tr_pool = requested.saturating_mul(6).max(32);
    let today = now.format("%Y/%m/%d").to_string();
    let query = Query {
        text: prompt.to_string(),
        date: today.clone(),
    };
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
    let pos_by_id = snapshot.pos_by_id.as_ref();
    let reranker = vestige_core::active_rerank_provider();
    let mut rerank_latency_us = 0u64;
    let mut rerank_used_reasoning = false;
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
                is_valid_now(node).then(|| RerankCandidate {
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
    let circuit_diag = json!({
        "engine": vestige_core::retrieval::ENGINE,
        "turns_indexed": turns_indexed,
        "premise_coverage": rank_res.premise_coverage,
        "standing_rules_count": rank_res.standing_rules.len(),
        "rerank_provider": reranker.provider_id(),
        "rerank_latency_us": rerank_latency_us,
        "rerank_used_reasoning": rerank_used_reasoning,
    });
    let q_content_terms: HashSet<String> = tokenize_query_with_derivations(prompt);
    let has_topic_terms = !q_content_terms.is_empty();
    let n_docs = nodes.len();
    let informative_q_terms: HashSet<String> = q_content_terms
        .iter()
        .filter(|term| {
            if n_docs < 6 {
                return true;
            }
            snapshot.postings.get(term.as_str()).is_some_and(|post| {
                super::wire_codec::corpus_shannon_ic_q16(post.len(), n_docs)
                    >= super::wire_codec::PREFILTER_MIN_IC_Q16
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
    let standing_rule_indexes: HashSet<usize> = rank_res
        .standing_rules
        .iter()
        .filter_map(|item| pos_by_id.get(item.id.as_str()).copied())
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
    for item in &rank_res.standing_rules {
        let Some(&index) = pos_by_id.get(item.id.as_str()) else {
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
            let score_micro = (f64::from(item.score) * 1_000_000.0).round() as i64;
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
        let newest = super::lessons::newest(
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
    let bridges: Vec<Value> =
        fast_bridges(nodes, snapshot.nodes_by_entity.as_ref(), &seed_indexes, 4)
            .iter()
            .filter_map(|b| {
                nodes.get(b.index).filter(|n| node_visible(n)).map(
                    |n| json!({ "id": n.id, "content": n.content, "tags": n.tags, "path": b.path }),
                )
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
        "backfill_autofire": super::backfill::autofire_enabled(),
        "selection": selection,
        "token_budget": lexical::HOOK_TOKEN_BUDGET,
        "ranking_signal": vestige_core::retrieval::ENGINE,
        "circuit": circuit_diag,
    }))
}

fn raise_direction(receipt: &Value) -> &'static str {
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
