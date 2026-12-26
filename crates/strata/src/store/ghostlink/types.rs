//! GhostLink constants, outcome conductance arithmetic, and public report/cursor types.

use std::cmp::Ordering;

use crate::store::types::{EdgeKind, NodeRecord};

/// `node_type` of a woven composition record.
pub const COMPOSITION_NODE_TYPE: &str = "composition";
/// `node_type` of a hypothesis sealed before any test.
pub const HYPOTHESIS_NODE_TYPE: &str = "hypothesis";
/// Tag every sealed hypothesis carries.
pub const HYPOTHESIS_TAG: &str = "ghostlink-hypothesis";
/// Source-system prefix of a sealed hypothesis: `ghostlink-hypothesis:<sha256>`.
pub const HYPOTHESIS_SOURCE_PREFIX: &str = "ghostlink-hypothesis:";
/// Tag every GhostLink write carries.
pub const GHOSTLINK_TAG: &str = "ghostlink";
/// Tag a composition record carries.
pub const WEAVE_TAG: &str = "ghostlink-weave";
/// Source-system prefix of a composition record: `ghostlink-weave:<a>:<b>`.
pub const WEAVE_SOURCE_PREFIX: &str = "ghostlink-weave:";
/// Tag prefix naming a record's outcome type (`outcome:<type>`).
pub const OUTCOME_TAG_PREFIX: &str = "outcome:";
/// Tag prefix naming the lens a record was woven from (`lens:<lens>`).
pub const LENS_TAG_PREFIX: &str = "lens:";
/// `link_type` stored for inferred v3 edges.
pub const LEGACY_INFERRED: &str = "legacy_inferred";
/// Edge kinds that admit a bridge pair and build a typed profile.
pub const ADMITTING_KINDS: [EdgeKind; 3] =
    [EdgeKind::Touched, EdgeKind::DerivedFrom, EdgeKind::ClosedBy];
/// Bridge admission radius (undirected hops over admitting edges).
pub const BRIDGE_MAX_HOPS: u32 = 3;
/// Divergent `Path_min` radius (undirected hops over every recorded edge).
pub const DIVERGENT_RADIUS: u32 = 6;
/// Distance score assigned to pairs beyond [`DIVERGENT_RADIUS`].
pub const BEYOND_RADIUS: u32 = DIVERGENT_RADIUS + 1;
/// Typed-profile members evaluated exactly per page by the measured lane.
pub const MEASURED_MEMBER_CAP: usize = 2_000;
/// Bridge proof-strength weight of a `closed_by` step.
pub const W_CLOSED_BY: f64 = 1.0;
/// Bridge proof-strength weight of a `derived_from` step.
pub const W_DERIVED_FROM: f64 = 1.0;
/// Bridge proof-strength weight of a `touched` step with an artifact endpoint.
pub const W_TOUCHED_ARTIFACT: f64 = 0.8;
/// Bridge proof-strength weight of a `touched` step between two memories.
pub const W_TOUCHED_ASSOCIATION: f64 = 0.25;
/// Default per-memory cap on a propose page.
pub const DEFAULT_PER_MEMORY_CAP: usize = 1;
/// Fixed-point unit `1.0` in `Q16.16` for outcome conductance.
pub const CONDUCTANCE_Q16_ONE: u64 = 65_536;
/// Lower clamp (`0.20 * Q16`) for outcome conductance multipliers.
pub const OUTCOME_MULTIPLIER_MIN_Q16: u64 = 13_107;
/// Upper clamp (`2.00 * Q16`) for outcome conductance multipliers.
pub const OUTCOME_MULTIPLIER_MAX_Q16: u64 = 131_072;

pub(super) const CURSOR_PREFIX: &str = "gl1";
pub(super) const CURSOR_PREFIX_RANKED: &str = "gl2";
pub(super) const NO_PARENT: u32 = u32::MAX;

/// Pure-integer `Q16.16` conductance delta for one exact recorded outcome type.
pub fn outcome_conductance_delta_q16(outcome: &str) -> i64 {
    match outcome {
        "causal_walk_proved" | "proved" | "bisect_proved" => 26_214,
        "accepted" => 22_938,
        "helpful" => 16_384,
        "user_promoted" => 13_107,
        "submitted" => 9_830,
        "needs_poc" => -3_277,
        "user_demoted" => -13_107,
        "duplicate_risk" => -22_938,
        "closed_by_duplicate" => -26_214,
        "dead_end"
        | "rejected"
        | "bad_severity"
        | "closed_by_scope"
        | "closed_by_false_assumption"
        | "closed_by_user"
        | "expired_lane" => -29_491,
        _ => 0,
    }
}

/// Deterministic `Q16.16` Hebbian conductance multiplier clamped to `[MIN, MAX]`.
pub fn outcome_conductance_multiplier_q16<S: AsRef<str>>(outcomes: &[S]) -> u64 {
    outcomes
        .iter()
        .fold(CONDUCTANCE_Q16_ONE.cast_signed(), |acc, o| {
            acc.saturating_add(outcome_conductance_delta_q16(o.as_ref()))
        })
        .clamp(
            OUTCOME_MULTIPLIER_MIN_Q16.cast_signed(),
            OUTCOME_MULTIPLIER_MAX_Q16.cast_signed(),
        )
        .cast_unsigned()
}

/// Apply `M_outcome` in `Q16.16` to a base conductance (`(base * mult) >> 16`, floored at 1).
pub fn apply_outcome_conductance_q16(base_conductance_q16: u64, multiplier_q16: u64) -> u64 {
    if base_conductance_q16 == 0 {
        return 0;
    }
    u64::try_from(
        (u128::from(base_conductance_q16).saturating_mul(u128::from(multiplier_q16))) >> 16,
    )
    .unwrap_or(u64::MAX)
    .max(1)
}

/// Exact integer series resistance `r = Q16^2 / kappa_eff` in `Q16.16`.
pub fn series_resistance_from_conductance_q16(effective_conductance_q16: u64) -> u64 {
    u64::try_from((1u128 << 32) / u128::from(effective_conductance_q16.max(1))).unwrap_or(u64::MAX)
}

/// Unordered memory pair with outcome-plasticized `Q16.16` conductance and receipt proof ids.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutcomeConductanceEdge {
    /// Lower member memory id.
    pub first_id: String,
    /// Higher member memory id.
    pub second_id: String,
    /// Deterministic `Q16.16` multiplier `M_outcome(first_id, second_id)`.
    pub multiplier_q16: u64,
    /// Relative series resistance `Q16^2 / multiplier_q16` for unit base conductance.
    pub relative_resistance_q16: u64,
    /// Sorted, deduplicated recorded outcome types folded into `multiplier_q16`.
    pub outcomes: Vec<String>,
    /// Composition record ids providing proof for this edge.
    pub receipt_ids: Vec<String>,
    /// Log head (`last_acked_seq`) this reading is pinned to.
    pub head_seq: u64,
}

/// Format `ghostlink-weave:<a>:<b>` with `a <= b`.
pub fn weave_source(first: &str, second: &str) -> String {
    let (a, b) = if first <= second {
        (first, second)
    } else {
        (second, first)
    };
    format!("{WEAVE_SOURCE_PREFIX}{a}:{b}")
}

/// Parse the ordered pair `(a, b)` from a weave source string.
pub fn parse_weave_source(system: &str) -> Option<(String, String)> {
    let (a, b) = system.strip_prefix(WEAVE_SOURCE_PREFIX)?.split_once(':')?;
    (!a.is_empty() && !b.is_empty() && !b.contains(':') && a < b)
        .then(|| (a.to_string(), b.to_string()))
}

/// True when `record` is a sealed GhostLink hypothesis.
pub fn hypothesis_record(record: &NodeRecord) -> bool {
    record.node_type == HYPOTHESIS_NODE_TYPE && record.tags.iter().any(|tag| tag == HYPOTHESIS_TAG)
}

/// Extract the ordered woven pair `(a, b)` when `record` is a valid composition record.
pub fn composition_pair(record: &NodeRecord) -> Option<(String, String)> {
    if record.node_type != COMPOSITION_NODE_TYPE || !record.tags.iter().any(|tag| tag == WEAVE_TAG)
    {
        return None;
    }
    parse_weave_source(&record.source.as_ref()?.system)
}

/// One live woven composition record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompositionRecord {
    /// Record node id.
    pub id: String,
    /// Lower member id.
    pub first_id: String,
    /// Higher member id.
    pub second_id: String,
    /// `outcome:<type>` tag value.
    pub outcome_type: Option<String>,
    /// `lens:<lens>` tag value.
    pub lens: Option<String>,
    /// Scope the record was written in.
    pub scope: String,
    /// Caller clock at weave time (unix ms).
    pub created_at_ms: i64,
    /// Gate-space seq of the admitting effect.
    pub origin_seq: Option<u64>,
    /// Visible `derived_from` edges from the record to its members (`0..=2`).
    pub member_edges: usize,
    /// True when both member edges are recorded and both members are live.
    pub complete: bool,
}

/// Pool selection filter for a GhostLink query.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PoolFilter {
    /// Exact scope (`None` considers every scope).
    pub scope: Option<String>,
    /// Exact tags (a member must carry at least one when non-empty).
    pub tags: Vec<String>,
}

/// One recorded edge on a witness path, in walk order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PathStep {
    /// Node the walk leaves.
    pub from: String,
    /// Recorded `link_type`.
    pub kind: String,
    /// Node the walk reaches.
    pub to: String,
    /// True when the recorded edge points `to -> from`.
    pub reversed: bool,
}

/// One bridge-lens candidate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BridgeCandidate {
    /// Lower member id.
    pub first_id: String,
    /// Higher member id.
    pub second_id: String,
    /// Undirected admitting-edge hops between them (`1..=3`).
    pub hops: u32,
    /// Shortest witness path from `first_id` to `second_id`.
    pub path: Vec<PathStep>,
}

/// Bridge candidates in a pool, plus admission counters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BridgeReport {
    /// Log head (`last_acked_seq`) at query time.
    pub head_seq: u64,
    /// Pool member count.
    pub pool_size: usize,
    /// Pool members with at least one admitting edge.
    pub pool_nodes_with_admitting_edges: usize,
    /// Visible admitting edges touching a pool member.
    pub admitting_edges_touching_pool: usize,
    /// Pairs within reach excluded because already woven.
    pub woven_pairs_excluded: usize,
    /// Ranked or ordered bridge candidates.
    pub candidates: Vec<BridgeCandidate>,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct Kept {
    pub(super) score: f64,
    pub(super) a: u32,
    pub(super) b: u32,
    pub(super) hops: u32,
}

impl PartialEq for Kept {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Kept {}
impl PartialOrd for Kept {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Kept {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .score
            .total_cmp(&self.score)
            .then((self.a, self.b).cmp(&(other.a, other.b)))
    }
}

/// Divergent lane classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lane {
    /// Both typed profiles exist: divergence is measured.
    Measured,
    /// At least one typed profile is empty: forced juxtaposition.
    Juxtaposition,
}

impl Lane {
    /// Canonical wire name.
    pub fn as_str(self) -> &'static str {
        match self {
            Lane::Measured => "measured",
            Lane::Juxtaposition => "juxtaposition",
        }
    }
}

/// Edge provenance of the shortest recorded path between a divergent pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PathVia {
    /// Shortest path exists over typed vocabulary edges alone.
    Typed,
    /// Shortest path requires a `legacy_inferred` or non-vocabulary edge.
    LegacyInferred,
    /// No recorded path within [`DIVERGENT_RADIUS`].
    None,
}

impl PathVia {
    /// Canonical wire name.
    pub fn as_str(self) -> &'static str {
        match self {
            PathVia::Typed => "typed",
            PathVia::LegacyInferred => "legacy_inferred",
            PathVia::None => "none",
        }
    }
}

/// One eligible divergent pair with its structural proof.
#[derive(Debug, Clone, PartialEq)]
pub struct DivergentEval {
    /// Lower member id.
    pub first_id: String,
    /// Higher member id.
    pub second_id: String,
    /// Lane the pair belongs to.
    pub lane: Lane,
    /// Shortest recorded path over every edge kind (`None` beyond radius).
    pub path_min: Option<u32>,
    /// Witness path when within radius.
    pub path: Vec<PathStep>,
    /// Which edges the witness requires.
    pub path_via: PathVia,
    /// `[|Nt(a)|, |Nt(b)|]`.
    pub typed_neighbor_counts: [usize; 2],
    /// `|Nt(a) & Nt(b)|`.
    pub shared_typed_neighbors: usize,
    /// `1 - overlap` (measured lane only).
    pub divergence: Option<f64>,
    /// `min(Path_min, 7) * divergence` (measured lane only).
    pub score: Option<f64>,
}

/// Diagnostic counts explaining a divergent page.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DivergentSummary {
    /// Pool members.
    pub pool_size: usize,
    /// Pool members with a non-empty typed profile.
    pub nodes_with_typed_profile: usize,
    /// Pool members with no visible edge of any kind.
    pub isolated_nodes: usize,
    /// Distinct `legacy_inferred` links between two pool members.
    pub legacy_edges_in_pool: usize,
    /// Pool pairs whose only recorded link is `legacy_inferred`.
    pub legacy_only_pairs_in_pool: usize,
    /// Distinct typed vocabulary links between two pool members.
    pub typed_edges_in_pool: usize,
    /// Eligible pairs in the pool (no edge of any kind, never woven).
    pub eligible_pairs: u64,
    /// Eligible pairs whose members both have a typed profile.
    pub measured_eligible_pairs: u64,
    /// Eligible pairs with at least one empty typed profile.
    pub juxtaposition_eligible_pairs: u64,
    /// Typed-profile members evaluated this page.
    pub measured_members_evaluated: usize,
    /// Typed-profile members past [`MEASURED_MEMBER_CAP`].
    pub measured_members_beyond_cap: usize,
    /// Sampler schedule positions scanned this page.
    pub positions_scanned: u64,
    /// Measured windows walked across pages.
    pub measured_windows: usize,
    /// Window index this page's measured lane started in.
    pub measured_window_index: usize,
}

/// One page of divergent candidates.
#[derive(Debug, Clone, PartialEq)]
pub struct DivergentPage {
    /// Log head (`last_acked_seq`) at query time.
    pub head_seq: u64,
    /// Clock retention was evaluated at ([`crate::store::store::StrataStore::head_clock_ms`]).
    pub retention_as_of_ms: i64,
    /// Measured-lane pairs, best score first.
    pub measured: Vec<DivergentEval>,
    /// Forced juxtapositions, in sampler order.
    pub juxtaposition: Vec<DivergentEval>,
    /// Cursor for the next page (`None` when exhausted).
    pub next_cursor: Option<String>,
    /// Counts behind the page.
    pub summary: DivergentSummary,
}
