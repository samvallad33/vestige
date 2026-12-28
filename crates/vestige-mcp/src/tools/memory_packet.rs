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

#[path = "memory_packet/assemble.rs"]
mod assemble;
#[path = "memory_packet/score_index.rs"]
mod score_index;
#[path = "memory_packet/snapshot.rs"]
mod snapshot;
#[path = "memory_packet/workspace.rs"]
mod workspace;
pub(crate) use assemble::*;
pub(crate) use score_index::*;
use snapshot::load_cached_snapshot;
use workspace::{
    build_retrieval_engine_subset, fast_bridges, for_each_day_key, resolve_active_workspace,
    select_prefilter_candidates, tokenize_query_with_derivations, workspace_relation,
};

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
