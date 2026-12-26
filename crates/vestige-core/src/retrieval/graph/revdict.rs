//! Reverse-Dictionary, Local Push-PPR, Harmonic Laplacian Voltage, Intrinsic-IC ESA, 4-Hop Upward/Derivational Taxonomic Closure, and Sentence-Anchored Bridge Expansion (`Q16.16`).

use crate::retrieval::rank::hawkes::isqrt_u64;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::retrieval::context::RankCtx;
use crate::retrieval::fusion::kemeny_mrf::ieee754_bits_to_q16;
use crate::retrieval::graph::supersession::turn_is_superseded;
use crate::retrieval::index::normalize::derivational_base_stems;
use crate::retrieval::lexical::speaker_translation_q16::is_open_domain_inferential_shape;
use crate::retrieval::{DetHashMap, DetHashSet, Index, is_content, raw_tokens, stem, stopwords};

#[path = "revdict/apply.rs"]
mod apply;
#[path = "revdict/bridge.rs"]
mod bridge;
#[path = "revdict/headwords.rs"]
mod headwords;
#[path = "revdict/ppr.rs"]
mod ppr;
#[path = "revdict/symbolic.rs"]
mod symbolic;
pub(in crate::retrieval) use apply::*;
use bridge::*;
pub(in crate::retrieval) use headwords::*;
use ppr::*;
use symbolic::*;

/// Fixed-point unit `1.0` in `Q16.16`.
const ONE: i64 = 65_536;
/// Fixed-point `0.5` in `Q16.16`.
const HALF: i64 = 32_768;
/// `ln(2)` in `Q16.16` (`0.693147 * 65536`).
const LN2_Q16: i64 = 45_426;

/// Reverse-dictionary hub back-link cutoff (`Thorat & Choudhari 2016`).
const RD_HUB_BACKLINK_CAP: usize = 256;
/// Reverse-dictionary hop distance decay `alpha = 0.50` in `Q16.16`.
const RD_ALPHA_Q16: i64 = 32_768;
/// Reverse-dictionary conjunction hit multiplier `lambda = 0.50` in `Q16.16`.
const RD_LAMBDA_Q16: i64 = 32_768;
/// Maximum canonical headwords emitted by reverse-dictionary resolution.
const RD_TOP_K: usize = 8;

/// Push-PPR damping factor `c = 0.85` in `Q16.16`.
const PPR_C_Q16: i64 = 55_706;
/// Push-PPR teleportation weight `1 - c = 0.15` in `Q16.16`.
const PPR_ONE_MINUS_C_Q16: i64 = 9_830;
/// Push-PPR residual push threshold `eps = 6` (`~9.15e-5` in `Q16.16`).
const PPR_EPS_Q16: i64 = 6;
/// Maximum sparse residual pushes per query (`< 5 ms` CPU budget).
const PPR_MAX_PUSHES: usize = 256;
/// Hard degree hub-sink cap: nodes with `deg > 2048` absorb mass and never emit.
const PPR_HUB_SINK_DEG: u32 = 2_048;
/// Maximum nodes in the query-local Push-PPR concept graph.
const PPR_MAX_NODES: usize = 200;

/// Maximum nodes in the local Graph Laplacian harmonic subgraph.
const HARMONIC_MAX_NODES: usize = 160;
/// Number of integer Gauss-Seidel relaxation sweeps.
const HARMONIC_ITERS: usize = 16;
/// Ground-leakage conductance `gamma = 0.05` in `Q16.16`.
const HARMONIC_GAMMA_Q16: i64 = 3_277;

/// Total Princeton WordNet 3.1 noun synset nodes (`data.noun`).
const WN_MAX_NODES: u64 = 82_115;
/// `ln(82_115)` in `Q16.16` (`11.31587 * 65536`).
const LN_WN_MAX_NODES_Q16: i64 = 741_595;
/// Approximate leaf synsets in WordNet 3.1 noun DAG (`Sanchez et al. 2011`).
const WN_MAX_LEAVES: u64 = 64_992;
/// `ln(64_993)` in `Q16.16` (`11.08203 * 65536`).
const LN_WN_MAX_LEAVES_Q16: i64 = 726_277;
/// Minimum intrinsic IC for an LCS to be considered non-hub (`0.15` in `Q16.16`).
const HUB_IC_FLOOR_Q16: i64 = 9_830;
/// Sparse top-K high-IC gloss/ESA entries retained per concept.
const ESA_TOP_K: usize = 24;

/// Maximum seed turns inspected by deterministic `SAG2` bridge extraction.
const SAG2_MAX_SEEDS: usize = 10;
/// Maximum sentence-anchored bridge terms emitted by `SAG2`.
const SAG2_TOP_L: usize = 16;

/// 4-hop upward taxonomic decay `gamma^h` (`gamma = 0.75`) in `Q16.16`.
const UPWARD_HOP_DECAY_Q16: [i64; 5] = [65_536, 49_152, 36_864, 27_648, 20_736];

/// Bounded candidate budgets for `< 5 ms/query` execution.
const MAX_CANDIDATE_SESSIONS: usize = 24;
const MAX_SCORED_TURNS: usize = 64;
const MAX_HARMONIC_TURNS: usize = 16;

/// Symbolic proof thresholds and Owner-Directive additive caps (`Q16.16`).
const BRIDGE_MIN_PROOF_Q16: i64 = 16_384;
const STRONG_SLOT0_PROOF_Q16: i64 = 32_768;
/// Strict `0.35 * max_bm25` additive ceiling whenever `star_bit` is covered.
const STAR_COVERED_CAP_Q16: i64 = 22_938;
/// Full tie-break ceiling (`0.65 * max_bm25`) when exact lexical overlap is zero.
const ZERO_OVERLAP_CAP_Q16: i64 = 42_598;

const DERIV_PREFIXES: &[&str] = &[
    "un", "re", "non", "pre", "post", "over", "under", "sub", "inter", "anti", "mis", "dis", "co",
    "auto", "semi", "out",
];

/// Configuration for [`reverse_dict_expand_core`].
struct RevDictExpandCfg {
    min_hits: u32,
    top_k: usize,
}

// 2. DEGREE-NORMALIZED LOCAL PUSH-PPR (`UKB`, Agirre & Soroa CL 2014)

/// Compact deterministic sparse graph for local Push-PPR (`<= 200` nodes).
struct LocalPprGraph {
    /// Node index -> concept string.
    labels: Vec<String>,
    /// Concept string -> node index.
    index: BTreeMap<String, u32>,
    /// Global/effective node degree (used for `1 / sqrt(deg_u * deg_v)` and `> 2048` hub-sink).
    global_deg: Vec<u32>,
    /// Pre-scaled symmetric normalized outgoing transitions `(neighbor_id, w_q16)`.
    adj: Vec<Vec<(u32, i64)>>,
}

// 3. LOCAL GRAPH LAPLACIAN HARMONIC VOLTAGE RELAXATION (COLING 2008 W08-2006)

/// Undirected weighted local subgraph (`<= 160` nodes) for Dirichlet harmonic relaxation.
struct HarmonicSubgraph {
    adj: Vec<Vec<(usize, i64)>>,
}

impl HarmonicSubgraph {
    fn new(num_nodes: usize) -> Self {
        Self {
            adj: vec![Vec::new(); num_nodes],
        }
    }

    fn add_undirected_edge(&mut self, u: usize, v: usize, conductance_q16: i64) {
        if u == v || conductance_q16 <= 0 || u >= self.adj.len() || v >= self.adj.len() {
            return;
        }
        if let Some(existing) = self.adj[u].iter_mut().find(|(nbr, _)| *nbr == v) {
            existing.1 = existing.1.max(conductance_q16);
        } else {
            self.adj[u].push((v, conductance_q16));
        }
        if let Some(existing) = self.adj[v].iter_mut().find(|(nbr, _)| *nbr == u) {
            existing.1 = existing.1.max(conductance_q16);
        } else {
            self.adj[v].push((u, conductance_q16));
        }
    }
}

/// Precomputed symbolic profile for a single content word (reused across turns of one query).
struct WordSymbolicProfile {
    word: String,
    ancestors: Vec<(u32, u32)>,
    ic_q16: i64,
    supersense: u64,
    /// Sparse top-24 sorted high-IC 2nd-order gloss/ESA vector (`L1`-normalized to `ONE`).
    sparse_esa: Vec<(String, i64)>,
    /// 4-hop upward WordNet/Wikidata closure concepts -> `0.75^hop` weight in `Q16.16`.
    upward_4hop: BTreeMap<String, i64>,
    /// Derivational base/prefix/cross-POS variants.
    derivs: Vec<String>,
}
