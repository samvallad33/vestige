//! Stara Total-Recall Engine: zero-LLM, zero-vector, deterministic lexical retrieval.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_lossless,
    clippy::indexing_slicing,
    clippy::style,
    clippy::complexity,
    clippy::pedantic,
    clippy::nursery,
    reason = "Q16.16 fixed-point retrieval math kernels preserved bit-identical; P0 restriction denies remain active"
)]

mod fusion;
mod graph;
mod index;
mod lexical;
mod query;
mod rank;
mod seating;

// Flatten core pipeline modules into `retrieval::` while preserving exact crate visibility for all 8 stage submodules and their children (`seating::c2`, `rank::stage*`, `index::rsb`, etc.).
pub use self::fusion::adahedge_schulze_q16::{
    AdaHedgeState, SlateCandidate, rank_slate_adahedge_schulze_q16, schulze_beatpath_rank_q16,
};
pub use self::fusion::hogbom_clean_vcg_q16::{div_q16, mul_q16};
pub use self::fusion::hypergraph_mes_q16::{
    hypergraph_s2_centrality_q16, method_of_equal_shares_q16,
};
pub use self::fusion::itcc_zmsam_pid_q16::StemSam;
pub use self::fusion::kemeny_mrf::{
    ieee754_bits_to_q16, log2_u64_q16, nqc_locks_incumbent, shannon_ic_q16,
};
pub use self::fusion::pit_commensuration_q16::{
    channel_nqc_weight_q16, empirical_pit_surprisal_q16, fuse_channels_pit_nqc_q16,
};
use self::fusion::*;
pub use self::graph::eff_resistance_leverage_q16::compute_foster_leverage_q16;
pub use self::graph::ghostcurrent_mdl_q16::query_is_negated;
pub use self::graph::ghostlink_dgs::{integer_sqrt, ochiai_divergence_q16};
pub use self::graph::haar_onset_q16::compute_haar_onset_multipliers_q16;
pub use self::graph::hits_deduction_auth_q16::run_hits_q16;
pub use self::graph::tarski_do_lattice_q16::{DO_INHERIT_Q16, solve_tarski_lfp_q16};
use self::graph::*;
pub use self::lexical::ldpc_minsum_paraphrase_q16::run_normalized_minsum_bp_q16;
pub use self::rank::beam_timeline_fl_q16::matrix_profile_chains_q16;
pub use self::rank::dilworth_poset_q16::{UNMATCHED, chain_maximal_leaf, hopcroft_karp_poset};
pub use self::seating::matroid_ir_q16::{MatroidItem, solve_weighted_matroid_intersection_q16};
pub use self::seating::owen_shapley_attr_q16::{
    OwenPlayer, compute_owen_values_q16, is_vocative_address_to,
};
pub use self::seating::ruzzo_theil_q16::{ruzzo_tompa_mss_q16, theil_concentration_q16};
pub use self::seating::sr_cusum_onset_q16::{
    has_retrospective_recap_frame, page_cusum_onset_mle_q16,
};
pub mod materialized_view;
pub use self::index::*;
use self::lexical::*;
pub use self::query::*;
use self::rank::*;
use self::seating::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};

// Deterministic fixed-seed FxHasher (2 cycles per u32 vs SipHash ~30 cycles; zero external deps).
#[derive(Default)]
pub(in crate::retrieval) struct DetFxHasher(u64);

impl DetFxHasher {
    const K: u64 = 0x517c_c1b7_2722_0a95;

    #[inline]
    fn add_word(&mut self, w: u64) {
        self.0 = (self.0.rotate_left(5) ^ w).wrapping_mul(Self::K);
    }
}

impl std::hash::Hasher for DetFxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            let w = u64::from_le_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]);
            self.add_word(w);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let w = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as u64;
            self.add_word(w);
            bytes = &bytes[4..];
        }
        for &b in bytes {
            self.add_word(b as u64);
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add_word(i as u64);
    }

    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.add_word(i as u64);
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add_word(i as u64);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add_word(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add_word(i as u64);
    }
}

pub(in crate::retrieval) type DetHasher = std::hash::BuildHasherDefault<DetFxHasher>;
pub(in crate::retrieval) type DetHashMap<K, V> = HashMap<K, V, DetHasher>;
pub(in crate::retrieval) type DetHashSet<K> = HashSet<K, DetHasher>;
use std::fs::OpenOptions;
use std::io::Write;
use std::sync::OnceLock;

// INPUT / OUTPUT CONTRACT

/// Exact edge.
#[derive(Debug, Clone, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct TurnLink {
    pub kind: String,
    pub to: String,
    /// Turns that share this identity. `0` means one pair.
    #[serde(default)]
    pub degree: u32,
}

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct Turn {
    #[serde(default)]
    pub id: String,
    /// "user", "assistant", or a speaker name (LoCoMo-style dialogues).
    #[serde(default)]
    pub role: String,
    pub content: String,
    /// Recorded edges.
    #[serde(default)]
    pub links: Vec<TurnLink>,
    /// FSRS stability in days. Zero means unset. Used only to break an exact tie.
    #[serde(default)]
    pub stability: f32,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Session {
    pub id: String,
    /// Free-form session date ("2023/05/20 (Sat) 02:21", "1:56 pm on 8 May, 2023").
    #[serde(default)]
    pub date: String,
    /// Unix seconds. Used when `date` is empty or unparseable.
    #[serde(default)]
    pub timestamp: i64,
    pub turns: Vec<Turn>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Query {
    pub text: String,
    #[serde(default)]
    pub date: String,
}

impl Turn {
    /// Attach an explicit isolation `scope` (`repo-a`, `team-b`, `user`) while keeping struct-literal compatibility.
    #[must_use]
    pub fn with_scope(mut self, scope: impl Into<String>) -> Self {
        let s = scope.into();
        self.links.retain(|l| l.kind != "scope");
        if !s.is_empty() {
            self.links.push(TurnLink {
                kind: "scope".to_string(),
                to: s,
                degree: 0,
            });
        }
        self
    }

    /// Resolve the explicit or inline tag `scope` on this turn, if any.
    #[must_use]
    pub fn scope(&self) -> Option<&str> {
        for l in &self.links {
            if l.kind == "scope" && !l.to.trim().is_empty() {
                return Some(l.to.trim());
            }
        }
        extract_inline_scope_tag(&self.content)
    }
}

impl Session {
    /// Attach an isolation `scope` (`repo-a`, `team-b`, `user`) to all turns in this session that do not already carry one.
    #[must_use]
    pub fn with_scope(mut self, scope: impl Into<String>) -> Self {
        let s = scope.into();
        if !s.is_empty() {
            for t in &mut self.turns {
                if t.scope().is_none() {
                    t.links.push(TurnLink {
                        kind: "scope".to_string(),
                        to: s.clone(),
                        degree: 0,
                    });
                }
            }
        }
        self
    }

    /// Dominant isolation `scope` of this session if uniform/present.
    #[must_use]
    pub fn scope(&self) -> Option<&str> {
        if let Some(rest) = self.id.strip_prefix("scope:")
            && let Some((sc, _)) = rest.split_once(':')
            && !sc.is_empty()
        {
            return Some(sc);
        }
        self.turns.iter().find_map(Turn::scope)
    }
}

impl Query {
    /// Scope this query strictly to `scope` (`repo-a`, `repo-b`, `team-a`, `user`).
    #[must_use]
    pub fn with_scope(mut self, scope: impl Into<String>) -> Self {
        let s = scope.into();
        let base_date = self
            .date
            .split("\u{1}scope:")
            .next()
            .unwrap_or(&self.date)
            .to_string();
        if s.is_empty() {
            self.date = base_date;
        } else {
            self.date = format!("{base_date}\u{1}scope:{s}");
        }
        self
    }

    /// Active isolation `scope` encoded on this query (empty string when unscoped).
    #[must_use]
    pub fn scope(&self) -> &str {
        if let Some((_, sc)) = self.date.split_once("\u{1}scope:") {
            let trimmed = sc.trim();
            if !trimmed.is_empty() {
                return trimmed;
            }
        }
        extract_inline_scope_tag(&self.text).unwrap_or("")
    }

    pub(in crate::retrieval) fn clean_for_scoped_rank(&self, scope: &str) -> Self {
        let base_date = self
            .date
            .split("\u{1}scope:")
            .next()
            .unwrap_or(&self.date)
            .to_string();
        let date = if scope.is_empty() {
            base_date
        } else {
            format!("{base_date}\u{1}scope:{scope}")
        };
        Self {
            text: self.text.clone(),
            date,
        }
    }
}

fn default_top_k() -> usize {
    10
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RankRequest {
    pub sessions: Vec<Session>,
    pub queries: Vec<Query>,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    #[serde(default)]
    pub params: Params,
}

/// Every weapon is individually switchable so ablations are honest and reproducible.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Params {
    pub k1: f32,
    pub b_user: f32,
    pub b_assistant: f32,
    /// Length normalisation on assistant turns when the query attributes content to "you".
    pub b_assistant_attributed: f32,
    pub stem_weight: f32,
    /// Weight of a WordNet expansion term relative to an original query term (1.0).
    pub hypernym_weight: f32,
    pub idf_power: f32,
    pub coverage_floor: f32,
    pub proximity_bonus: f32,
    pub proximity_span: usize,
    pub window: usize,
    /// Share of the max-passage window score in the session score.
    pub window_mix: f32,
    pub assistant_attribution_weight: f32,
    pub user_attribution_weight: f32,
    pub preference_boost: f32,
    pub preference_axis_weight: f32,
    pub recency_boost: f32,
    pub recency_band: f32,
    pub recency_depth: usize,
    pub carry: [f32; 3],
    pub carry_answer: f32,
    pub carry_plain_factor: f32,
    pub answer_boost: f32,
    pub funnel: f32,
    pub dyad: f32,
    pub dyad_partner: f32,
    pub bridge_depth: usize,
    pub date_weight: f32,
    pub enable_stemming: bool,
    pub enable_proximity: bool,
    pub enable_coverage: bool,
    pub enable_roles: bool,
    pub enable_preference: bool,
    pub enable_hypernyms: bool,
    pub enable_recency: bool,
    pub enable_window: bool,
    pub enable_carry: bool,
    pub enable_deictic: bool,
    pub enable_funnel: bool,
    pub enable_dyad: bool,
    pub enable_bridge: bool,
    pub enable_scene: bool,
    pub enable_sniper: bool,
    pub enable_ppr: bool,
    pub enable_submodular: bool,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            k1: 1.2,
            b_user: 0.75,
            b_assistant: 0.75,
            b_assistant_attributed: 0.25,
            stem_weight: 0.70,
            hypernym_weight: 0.5,
            idf_power: 1.5,
            coverage_floor: 0.35,
            proximity_bonus: 0.35,
            proximity_span: 5,
            window: 3,
            window_mix: 0.65,
            assistant_attribution_weight: 1.6,
            user_attribution_weight: 1.5,
            preference_boost: 2.8,
            preference_axis_weight: 1.0,
            recency_boost: 1.30,
            recency_band: 0.70,
            recency_depth: 5,
            carry: [0.65, 0.40, 0.20],
            carry_answer: 0.85,
            carry_plain_factor: 0.5,
            answer_boost: 1.15,
            funnel: 0.65,
            dyad: 0.35,
            dyad_partner: 0.90,
            bridge_depth: 15,
            date_weight: 0.30,
            enable_stemming: true,
            enable_proximity: true,
            enable_coverage: true,
            enable_roles: true,
            enable_preference: true,
            enable_hypernyms: true,
            enable_recency: true,
            enable_window: true,
            enable_carry: true,
            enable_deictic: true,
            enable_funnel: true,
            enable_dyad: true,
            enable_bridge: true,
            enable_scene: true,
            enable_sniper: true,
            enable_ppr: true,
            enable_submodular: true,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, PartialEq, Eq)]
pub struct QueryIntent {
    pub preference: bool,
    pub current_state: bool,
    pub assistant_attribution: bool,
    pub user_attribution: bool,
    pub multi_hop: bool,
    pub inference: bool,
    pub temporal: bool,
    pub sniper_when: bool,
    pub sniper_how_many: bool,
    pub sniper_where: bool,
    pub sniper_why: bool,
    pub is_event_sequence: bool,
    /// The query asks for a task whose answer should obey stored imperative rules, even when those rules share no content words with the question.
    pub task_under_rules: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct RankedItem {
    pub id: String,
    pub session_id: String,
    pub score: f32,
    /// Exact query words that matched this item (the proof of the rank).
    pub matched: Vec<String>,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct PremiseCoverage {
    /// Deterministic premise-coverage verdict (`"COVERED"`, `"PARTIAL_PREMISE"`, or `"ABSTAIN"`).
    pub status: &'static str,
    pub total_groups: usize,
    pub max_episode_groups: usize,
    pub union_groups: usize,
    pub grounded_groups: usize,
    pub grounded_covered: usize,
    /// Open-Circuit Back-EMF (`#855`): true when Kirchhoff current fails to ground on any live sufficient sink (missing final hop or dead-end retracted/superseded chain).
    pub open_circuit: bool,
    /// Exact turn ID of the ungrounded frontier node where current stalled (`#855`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frontier_turn_id: Option<String>,
    /// Uncovered query term groups along the partial chain (`#855`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub missing_query_groups: Vec<String>,
    /// Unresolved WH answer slot type (`"TIME"`, `"NUM"`, `"HUM"`, `"LOC"`, `"CAUSE"`) if any (`#855`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unresolved_slot_type: Option<&'static str>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RankResult {
    pub intent: QueryIntent,
    pub premise_coverage: PremiseCoverage,
    pub sessions: Vec<RankedItem>,
    pub turns: Vec<RankedItem>,
    /// Stratified governing channel: standing imperative policies that apply to the query without consuming episodic `sessions` or `turns` top-k slots.
    pub standing_rules: Vec<RankedItem>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RankResponse {
    pub engine: &'static str,
    pub sessions_indexed: usize,
    pub turns_indexed: usize,
    pub results: Vec<RankResult>,
}

pub const ENGINE: &str = "stara-total-recall/2 (bm25f+idf^p+coverage+proximity+stem+hypernym+pref-axis+carry+deictic+window+scene+sniper+ppr+submodular+funnel+dyad+recency)";

// REPLAY DUMP (off unless VESTIGE_REPLAY_DUMP is set; never changes ranking)

fn replay_dump_path() -> Option<String> {
    match std::env::var("VESTIGE_REPLAY_DUMP") {
        Ok(p) if !p.is_empty() => Some(p),
        _ => None,
    }
}

/// Snapshot only.
struct ReplaySnap {
    query_text: String,
    query_date: String,
    k: usize,
    is_event_sequence: bool,
    temporal: bool,
    preference: bool,
    assistant_attribution: bool,
    seated: Vec<usize>,
    final_session_indices: Vec<usize>,
    t_scene: Vec<f32>,
    // Dump-only copies of scores the seat already computed. Not read by ranking.
    t_own: Vec<f32>,
    t_turn_raw: Vec<f32>,
    t_scene_sess: Vec<f32>,
    s_score: Vec<f32>,
    bridge_boost: Vec<f32>,
}

thread_local! {
    static REPLAY_SNAPS: std::cell::RefCell<Vec<ReplaySnap>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

pub(in crate::retrieval) fn maybe_dump_replay(
    _ix: &Index,
    q: &Query,
    k: usize,
    it: &QueryIntent,
    t_scene: &[f32],
    seated: &[usize],
    final_session_indices: &[usize],
    t_own: &[f32],
    t_turn_raw: &[f32],
    t_scene_sess: &[f32],
    s_score: &[f32],
    bridge_boost: &[f32],
) {
    if replay_dump_path().is_none() {
        return;
    }
    REPLAY_SNAPS.with(|slot| {
        slot.borrow_mut().push(ReplaySnap {
            query_text: q.text.clone(),
            query_date: q.date.clone(),
            k,
            is_event_sequence: it.is_event_sequence,
            temporal: it.temporal,
            preference: it.preference,
            assistant_attribution: it.assistant_attribution,
            seated: seated.to_vec(),
            final_session_indices: final_session_indices.to_vec(),
            t_scene: t_scene.to_vec(),
            t_own: t_own.to_vec(),
            t_turn_raw: t_turn_raw.to_vec(),
            t_scene_sess: t_scene_sess.to_vec(),
            s_score: s_score.to_vec(),
            bridge_boost: bridge_boost.to_vec(),
        });
    });
}

fn flush_replay_dumps(ix: &Index) {
    let Some(path) = replay_dump_path() else {
        return;
    };
    let snaps = REPLAY_SNAPS.with(|slot| std::mem::take(&mut *slot.borrow_mut()));
    if snaps.is_empty() {
        return;
    }
    let mut file = match OpenOptions::new().create(true).append(true).open(&path) {
        Ok(f) => std::io::BufWriter::new(f),
        Err(e) => {
            tracing::warn!(error = %e, "VESTIGE_REPLAY_DUMP open failed");
            return;
        }
    };
    for snap in snaps {
        write_one_replay_dump(ix, &snap, &mut file);
    }
    let _ = file.flush();
}

/// Dump-only.
fn dump_query_tokens(query: &str) -> Vec<String> {
    query
        .to_ascii_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(|w| w.to_string())
        .collect()
}

/// Dump-only information content from the conversation's own counts.
fn dump_token_ic(n: usize, df: usize) -> f64 {
    ((n as f64 + 1.0) / (df as f64 + 1.0)).ln()
}

/// Last non-space character is ASCII '?'. Dump-only. Not wired into ranking.
fn dump_ends_with_question(body: &str) -> bool {
    body.as_bytes()
        .iter()
        .rev()
        .find(|&&b| b != b' ' && b != b'\t' && b != b'\n' && b != b'\r')
        .copied()
        == Some(b'?')
}

/// Direct same-session reply: the next turn in this session whose stored `answers` edge points at `ti`.
fn dump_response_turn_of(ix: &Index, ti: usize) -> Option<usize> {
    let t = ix.turns.get(ti)?;
    let members = ix.session_turns.get(t.session)?;
    let pos = members.iter().position(|&m| m == ti)?;
    let next = *members.get(pos + 1)?;
    if ix.turns.get(next).and_then(|n| n.answers) == Some(ti) {
        Some(next)
    } else {
        None
    }
}

/// `IC_novel(t \ Q)`: sum of dump_token_ic over the turn's distinct raw_tokens that are not in the query token set, using the engine tokenizer and `t_own_stats` df.
fn dump_turn_ic_novel(ix: &Index, ti: usize, qset: &DetHashSet<String>, n_docs: usize) -> f64 {
    let body = ix.turns.get(ti).map(|t| t.body.as_str()).unwrap_or("");
    let mut seen: DetHashSet<String> = DetHashSet::default();
    let mut sum = 0.0;
    for w in raw_tokens(body) {
        if !seen.insert(w.clone()) || qset.contains(&w) {
            continue;
        }
        let Some(id) = ix.vocab.get(&w) else {
            continue;
        };
        let df = ix.t_own_stats.df.get(&id).copied().unwrap_or(0) as usize;
        sum += dump_token_ic(n_docs, df);
    }
    sum
}

fn dump_edge_ids(ix: &Index, targets: impl IntoIterator<Item = usize>) -> Vec<String> {
    targets
        .into_iter()
        .filter_map(|tgt| ix.turns.get(tgt).map(|t| t.id.clone()))
        .collect()
}

/// Dump-only copy of `pool_structural_degree` with an optional antecedent arm.
fn dump_pool_structural_degree(
    ix: &Index,
    pool: &[usize],
    include_rsb_antecedent: bool,
) -> Vec<i64> {
    let mut at = vec![None; ix.turns.len()];
    for (i, &ti) in pool.iter().enumerate() {
        if let Some(slot) = at.get_mut(ti) {
            *slot = Some(i);
        }
    }
    let mut degree = vec![0i64; pool.len()];
    for (src, t) in ix.turns.iter().enumerate() {
        let mut hit = |target: usize| {
            if target == src {
                return;
            }
            if let Some(Some(slot)) = at.get(target) {
                degree[*slot] += 1;
            }
        };
        for &target in &t.policy_backlinks {
            hit(target);
        }
        for &target in &t.supersedes_turns {
            hit(target);
        }
        for &(_, target) in &t.exact_edges {
            hit(target);
        }
        if include_rsb_antecedent {
            if let Some(target) = rsb_antecedent(ix, src) {
                hit(target);
            }
        }
    }
    degree
}

fn write_one_replay_dump(
    ix: &Index,
    snap: &ReplaySnap,
    file: &mut std::io::BufWriter<std::fs::File>,
) {
    let n_docs = ix.turns.len();
    let turn_ts: Vec<i64> = ix.turns.iter().map(|t| ix.session_ts[t.session]).collect();
    let mut pre_pool: Vec<usize> = Vec::with_capacity(50);
    for ti in order(&snap.t_scene, &turn_ts) {
        if pre_pool.len() >= 50 {
            break;
        }
        if snap.t_scene.get(ti).copied().unwrap_or(0.0) <= 0.0 {
            continue;
        }
        pre_pool.push(ti);
    }
    let mut pre_rank: DetHashMap<usize, usize> =
        DetHashMap::with_capacity_and_hasher(pre_pool.len(), Default::default());
    for (i, &ti) in pre_pool.iter().enumerate() {
        pre_rank.insert(ti, i);
    }
    let mut pool: Vec<usize> = pre_pool.clone();
    for &ti in &snap.seated {
        if !pool.contains(&ti) {
            pool.push(ti);
        }
    }
    let mut final_rank: DetHashMap<usize, usize> = DetHashMap::default();
    for (i, &ti) in snap.seated.iter().enumerate() {
        final_rank.insert(ti, i);
    }
    let deg_closed = dump_pool_structural_degree(ix, &pool, true);
    let deg_none = dump_pool_structural_degree(ix, &pool, false);
    let mut degree_closed: DetHashMap<usize, i64> = DetHashMap::default();
    let mut degree_none: DetHashMap<usize, i64> = DetHashMap::default();
    for (i, &ti) in pool.iter().enumerate() {
        degree_closed.insert(ti, deg_closed[i]);
        degree_none.insert(ti, deg_none[i]);
    }

    let qset: DetHashSet<String> = raw_tokens(&snap.query_text).into_iter().collect();
    let mut qtoks: Vec<Value> = Vec::new();
    let mut seen_tok: DetHashSet<String> = DetHashSet::default();
    for tok in dump_query_tokens(&snap.query_text) {
        if !seen_tok.insert(tok.clone()) {
            continue;
        }
        let mut df = 0usize;
        let mut ids: Vec<u32> = Vec::new();
        if let Some(id) = ix.vocab.get(&tok) {
            ids.push(id);
            df = ix.t_own_stats.df.get(&id).copied().unwrap_or(0) as usize;
        }
        let stemmed = stem(&tok);
        if stemmed != tok {
            if let Some(id) = ix.vocab.get(&stemmed) {
                ids.push(id);
                let d2 = ix.t_own_stats.df.get(&id).copied().unwrap_or(0) as usize;
                if d2 > df {
                    df = d2;
                }
            }
        }
        let ic = dump_token_ic(n_docs, df);
        qtoks.push(json!({
            "tok": tok,
            "df": df,
            "ic": ic,
            "ids": ids,
        }));
    }

    let qtok_present = |ti: usize| -> Vec<bool> {
        let body = ix.turns.get(ti).map(|t| t.body.as_str()).unwrap_or("");
        let body_toks: DetHashSet<String> = dump_query_tokens(body).into_iter().collect();
        let content = ix.turns.get(ti).map(|t| &t.content);
        let mut present: Vec<bool> = Vec::with_capacity(qtoks.len());
        for tok in qtoks.iter() {
            let t = tok.get("tok").and_then(|v| v.as_str()).unwrap_or("");
            let mut hit = body_toks.contains(t);
            if !hit {
                if let Some(arr) = tok.get("ids").and_then(|v| v.as_array()) {
                    if let Some(content) = content {
                        for idv in arr {
                            if let Some(id) = idv.as_u64() {
                                if content.contains(&(id as u32)) {
                                    hit = true;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            present.push(hit);
        }
        present
    };

    let emit_turn = |ti: usize, rank_pre: Option<usize>| -> Value {
        let t = &ix.turns[ti];
        let cause = rsb_cause(ix, ti);
        let cause_id = cause.map(|c| ix.turns[c].id.clone());
        let cause_rank = cause.and_then(|c| pre_rank.get(&c).copied());
        let mut symptom_ids: Vec<String> = Vec::new();
        for &s in &snap.seated {
            if rsb_cause(ix, s) == Some(ti) {
                symptom_ids.push(ix.turns[s].id.clone());
            }
        }
        let sess = t.session;
        let session_order = turn_pos(ix, ti).unwrap_or(0);
        let parent_id = t
            .answers
            .and_then(|p| ix.turns.get(p).map(|x| x.id.clone()));
        json!({
            "id": t.id,
            "idx": ti,
            "rank_pre": rank_pre,
            "rank": final_rank.get(&ti).copied(),
            "t_scene": snap.t_scene.get(ti).copied().unwrap_or(0.0),
            "t_scene_bits": snap.t_scene.get(ti).copied().unwrap_or(0.0).to_bits(),
            "t_own": snap.t_own.get(ti).copied().unwrap_or(0.0),
            "t_turn_raw": snap.t_turn_raw.get(ti).copied().unwrap_or(0.0),
            "t_scene_sess": snap.t_scene_sess.get(ti).copied().unwrap_or(0.0),
            "s_score": snap.s_score.get(sess).copied().unwrap_or(0.0),
            "bridge_boost": snap.bridge_boost.get(sess).copied().unwrap_or(0.0),
            "stability": t.stability,
            "stability_bits": t.stability.to_bits(),
            "session": sess,
            "session_id": ix.session_ids.get(sess).cloned().unwrap_or_default(),
            "session_order": session_order,
            "role": t.speaker,
            "ends_with_question": dump_ends_with_question(&t.body),
            "is_question": t.is_question,
            "turn_ic_novel": dump_turn_ic_novel(ix, ti, &qset, n_docs),
            "ts": ix.session_ts.get(sess).copied().unwrap_or(0),
            "superseded": turn_is_superseded(ix, ti),
            "response_turn_id": dump_response_turn_of(ix, ti).map(|r| ix.turns[r].id.clone()),
            "parent_user_turn_id": parent_id,
            "rsb_seated": final_rank.contains_key(&ti),
            "rsb_cause_id": cause_id,
            "rsb_cause_rank": cause_rank,
            "rsb_symptom_ids": symptom_ids,
            "exact_edges": dump_edge_ids(ix, t.exact_edges.iter().map(|&(_, tgt)| tgt)),
            "policy_backlinks": dump_edge_ids(ix, t.policy_backlinks.iter().copied()),
            "degree_closed": degree_closed.get(&ti).copied().unwrap_or(0),
            "degree_none": degree_none.get(&ti).copied().unwrap_or(0),
            "qtok_present": qtok_present(ti),
        })
    };

    let mut cands: Vec<Value> = Vec::with_capacity(pool.len());
    for &ti in &pool {
        cands.push(emit_turn(ti, pre_rank.get(&ti).copied()));
    }

    // Sessions in official turn top-10 or official session top-10: every turn.
    let mut sess_keep: DetHashSet<usize> = DetHashSet::default();
    for &ti in snap.seated.iter().take(10) {
        sess_keep.insert(ix.turns[ti].session);
    }
    for &si in snap.final_session_indices.iter().take(10) {
        sess_keep.insert(si);
    }
    let mut sess_keys: Vec<usize> = sess_keep.into_iter().collect();
    sess_keys.sort_unstable();
    let mut session_turns: Vec<Value> = Vec::new();
    for sess in sess_keys {
        let members = match ix.session_turns.get(sess) {
            Some(m) => m,
            None => continue,
        };
        for &ti in members {
            session_turns.push(emit_turn(ti, pre_rank.get(&ti).copied()));
        }
    }

    // Dump-only compact scores for every turn and session.
    let score_rows: Vec<Value> = (0..ix.turns.len())
        .map(|ti| {
            let t = &ix.turns[ti];
            let mut flags = 0u16;
            if t.is_question {
                flags |= 1;
            }
            if t.form_digit {
                flags |= 1 << 1;
            }
            if t.form_clock {
                flags |= 1 << 2;
            }
            if t.form_midcap {
                flags |= 1 << 3;
            }
            if t.has_numeric {
                flags |= 1 << 4;
            }
            if t.has_temporal {
                flags |= 1 << 5;
            }
            if t.anaphoric {
                flags |= 1 << 6;
            }
            if t.is_short_reply {
                flags |= 1 << 7;
            }
            if t.answers_question {
                flags |= 1 << 8;
            }
            if t.is_backchannel {
                flags |= 1 << 9;
            }
            json!([
                t.id,
                ix.session_ids.get(t.session).cloned().unwrap_or_default(),
                turn_pos(ix, ti).unwrap_or(0),
                snap.t_scene.get(ti).copied().unwrap_or(0.0).to_bits(),
                snap.t_own.get(ti).copied().unwrap_or(0.0).to_bits(),
                snap.t_turn_raw.get(ti).copied().unwrap_or(0.0).to_bits(),
                flags,
            ])
        })
        .collect();
    let session_rows: Vec<Value> = (0..ix.session_ids.len())
        .map(|si| {
            json!([
                ix.session_ids[si],
                snap.s_score.get(si).copied().unwrap_or(0.0).to_bits(),
                snap.bridge_boost.get(si).copied().unwrap_or(0.0).to_bits(),
            ])
        })
        .collect();

    let query_ts = parse_date(&snap.query_date);
    let slots = wh_slots(&snap.query_text);
    let rec = json!({
        "query_text": snap.query_text,
        "query_date": snap.query_date,
        "query_ts": query_ts,
        "first_session_id": ix.session_ids.first().cloned().unwrap_or_default(),
        "n_sessions": ix.session_ids.len(),
        "n_turns": ix.turns.len(),
        "k": snap.k,
        "wh_slots": slots,
        "wh_class": format!("WH_SLOTS_{slots}"),
        "is_event_sequence": snap.is_event_sequence,
        "temporal": snap.temporal,
        "preference": snap.preference,
        "assistant_attribution": snap.assistant_attribution,
        "pool_size": pre_pool.len(),
        "pre_ids": pre_pool.iter().map(|&ti| ix.turns[ti].id.clone()).collect::<Vec<_>>(),
        "seated_ids": snap.seated.iter().map(|&ti| ix.turns[ti].id.clone()).collect::<Vec<_>>(),
        "final_ids": snap.seated.iter().map(|&ti| ix.turns[ti].id.clone()).collect::<Vec<_>>(),
        "final_session_ids": snap.final_session_indices.iter().map(|&si| ix.session_ids[si].clone()).collect::<Vec<_>>(),
        "head_id": snap.seated.first().map(|&ti| ix.turns[ti].id.clone()),
        "query_tokens": qtoks,
        "candidates": cands,
        "session_turns": session_turns,
        // Dump-only.
        "score_rows": score_rows,
        "session_rows": session_rows,
    });
    let _ = writeln!(file, "{rec}");
}

fn empty_abstain_result(q: &Query) -> RankResult {
    RankResult {
        intent: classify(&q.text),
        premise_coverage: PremiseCoverage {
            status: "ABSTAIN",
            total_groups: 0,
            max_episode_groups: 0,
            union_groups: 0,
            grounded_groups: 0,
            grounded_covered: 0,
            open_circuit: true,
            frontier_turn_id: None,
            missing_query_groups: Vec::new(),
            unresolved_slot_type: None,
        },
        sessions: Vec::new(),
        turns: Vec::new(),
        standing_rules: Vec::new(),
    }
}

fn filter_sessions_for_scope(sessions: &[Session], target_scope: &str) -> Vec<Session> {
    let mut out = Vec::new();
    for s in sessions {
        let sess_fallback = s.scope().unwrap_or("");
        let kept_turns: Vec<Turn> = s
            .turns
            .iter()
            .filter(|t| {
                let ts = t.scope().unwrap_or(sess_fallback);
                ts == target_scope
            })
            .cloned()
            .collect();
        if !kept_turns.is_empty() {
            out.push(Session {
                id: s.id.clone(),
                date: s.date.clone(),
                timestamp: s.timestamp,
                turns: kept_turns,
            });
        }
    }
    out
}

fn collect_distinct_scopes(sessions: &[Session]) -> std::collections::BTreeSet<String> {
    let mut scopes = std::collections::BTreeSet::new();
    for s in sessions {
        let sess_sc = s.scope().unwrap_or("");
        for t in &s.turns {
            let sc = t.scope().unwrap_or(sess_sc);
            if !sc.is_empty() {
                scopes.insert(sc.to_string());
            }
        }
    }
    scopes
}

/// Reusable indexed instance of the full Stara Total-Recall/2 retrieval engine so live lifecycle hooks build the index once per store revision and rank every prompt in sub-milliseconds.
pub struct RetrievalEngine {
    ix: Index,
    scoped_indices: std::collections::BTreeMap<String, Index>,
    has_scoped_turns: bool,
    params: Params,
}

impl RetrievalEngine {
    pub fn new(sessions: &[Session], params: Params) -> Self {
        let ix = build_index(sessions, &params);
        let distinct_scopes = collect_distinct_scopes(sessions);
        let has_scoped_turns = !distinct_scopes.is_empty();
        let mut scoped_indices = std::collections::BTreeMap::new();
        for sc in distinct_scopes {
            let sub_sessions = filter_sessions_for_scope(sessions, &sc);
            if !sub_sessions.is_empty() {
                scoped_indices.insert(sc, build_index(&sub_sessions, &params));
            }
        }
        Self {
            ix,
            scoped_indices,
            has_scoped_turns,
            params,
        }
    }

    pub fn query(&self, q: &Query, top_k: usize) -> RankResult {
        let sc = q.scope();
        if !sc.is_empty() {
            return self.query_scoped(q, sc, top_k);
        }
        rank_one(&self.ix, q, &self.params, top_k)
    }

    /// Rank `q` strictly isolated to `scope` (`0` cross-repo standing-rule, RSB, or IDF bleed).
    pub fn query_scoped(&self, q: &Query, scope: &str, top_k: usize) -> RankResult {
        let sc = scope.trim();
        if sc.is_empty() {
            return rank_one(&self.ix, q, &self.params, top_k);
        }
        let scoped_q = q.clean_for_scoped_rank(sc);
        if let Some(sub_ix) = self.scoped_indices.get(sc) {
            return rank_one(sub_ix, &scoped_q, &self.params, top_k);
        }
        if !self.has_scoped_turns && sc.eq_ignore_ascii_case("user") {
            return rank_one(&self.ix, &scoped_q, &self.params, top_k);
        }
        empty_abstain_result(q)
    }

    pub fn turns_indexed(&self) -> usize {
        self.ix.turns.len()
    }
}

pub fn rank(req: &RankRequest) -> RankResponse {
    let any_query_scoped = req.queries.iter().any(|q| !q.scope().is_empty());
    if any_query_scoped {
        let engine = RetrievalEngine::new(&req.sessions, req.params);
        let results = req
            .queries
            .iter()
            .map(|q| engine.query(q, req.top_k))
            .collect();
        flush_replay_dumps(&engine.ix);
        return RankResponse {
            engine: ENGINE,
            sessions_indexed: engine.ix.session_ids.len(),
            turns_indexed: engine.ix.turns.len(),
            results,
        };
    }
    let ix = build_index(&req.sessions, &req.params);
    let results = req
        .queries
        .iter()
        .map(|q| rank_one(&ix, q, &req.params, req.top_k))
        .collect();
    flush_replay_dumps(&ix);
    RankResponse {
        engine: ENGINE,
        sessions_indexed: ix.session_ids.len(),
        turns_indexed: ix.turns.len(),
        results,
    }
}

/// Scope-isolated batch ranker over `req` strictly within `scope`.
pub fn rank_scoped(req: &RankRequest, scope: &str) -> RankResponse {
    let engine = RetrievalEngine::new(&req.sessions, req.params);
    let results = req
        .queries
        .iter()
        .map(|q| engine.query_scoped(q, scope, req.top_k))
        .collect();
    let (sessions_indexed, turns_indexed) = if scope.trim().is_empty() {
        (engine.ix.session_ids.len(), engine.ix.turns.len())
    } else if let Some(sub_ix) = engine.scoped_indices.get(scope.trim()) {
        (sub_ix.session_ids.len(), sub_ix.turns.len())
    } else {
        (0, 0)
    };
    RankResponse {
        engine: ENGINE,
        sessions_indexed,
        turns_indexed,
        results,
    }
}
