//! GhostLink over the recorded graph: bridge and divergent composition lenses.

use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet};

use crate::store::error::StoreError;
use crate::store::store::StrataStore;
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

const CURSOR_PREFIX: &str = "gl1";
const CURSOR_PREFIX_RANKED: &str = "gl2";
const NO_PARENT: u32 = u32::MAX;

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
struct Kept {
    score: f64,
    a: u32,
    b: u32,
    hops: u32,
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
    /// Clock retention was evaluated at ([`StrataStore::head_clock_ms`]).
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

#[derive(Debug, Clone, Copy)]
struct Adj {
    to: u32,
    kind: u16,
    forward: bool,
}

struct Scratch {
    stamp: Vec<u32>,
    current: u32,
    dist: Vec<u32>,
    parent: Vec<(u32, u16, bool)>,
    best: Vec<f64>,
}

impl Scratch {
    fn new(n: usize) -> Self {
        Self {
            stamp: vec![0; n],
            current: 0,
            dist: vec![0; n],
            parent: vec![(NO_PARENT, 0, true); n],
            best: vec![0.0; n],
        }
    }

    fn reset(&mut self) {
        self.current = self.current.wrapping_add(1);
        if self.current == 0 {
            self.stamp.fill(0);
            self.current = 1;
        }
    }

    fn seen(&self, node: u32) -> bool {
        self.stamp
            .get(node as usize)
            .is_some_and(|&stamp| stamp == self.current)
    }

    fn visit(&mut self, node: u32, dist: u32, parent: (u32, u16, bool)) {
        let at = node as usize;
        if let Some(slot) = self.stamp.get_mut(at) {
            *slot = self.current;
        }
        if let Some(slot) = self.dist.get_mut(at) {
            *slot = dist;
        }
        if let Some(slot) = self.parent.get_mut(at) {
            *slot = parent;
        }
    }

    fn distance(&self, node: u32) -> Option<u32> {
        self.seen(node)
            .then(|| self.dist.get(node as usize).copied())
            .flatten()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Slot {
    s: usize,
    p: usize,
    i: usize,
}

impl Slot {
    const START: Slot = Slot { s: 1, p: 0, i: 0 };

    fn normalize(mut self, n: usize) -> Option<Slot> {
        loop {
            if self.s == 0 || self.s >= n {
                return None;
            }
            let block = self.i / self.s;
            if block % 2 != self.p {
                self.i = (block + 1).checked_mul(self.s)?;
                continue;
            }
            if self.i.checked_add(self.s)? >= n {
                if self.p == 0 {
                    self.p = 1;
                    self.i = self.s;
                } else {
                    self.s += 1;
                    self.p = 0;
                    self.i = 0;
                }
                continue;
            }
            return Some(self);
        }
    }

    fn next(self, n: usize) -> Option<Slot> {
        Slot {
            i: self.i + 1,
            ..self
        }
        .normalize(n)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Cursor {
    window: usize,
    measured_offset: usize,
    slot: Option<Slot>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Ranked {
    score: f64,
    support: u32,
    a: u32,
    b: u32,
}

impl Eq for Ranked {}
impl PartialOrd for Ranked {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Ranked {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .score
            .total_cmp(&self.score)
            .then(other.support.cmp(&self.support))
            .then(self.a.cmp(&other.a))
            .then(self.b.cmp(&other.b))
    }
}

trait PagePair: Copy + Ord {
    fn ends(&self) -> (u32, u32);
}

impl PagePair for Kept {
    fn ends(&self) -> (u32, u32) {
        (self.a, self.b)
    }
}

impl PagePair for Ranked {
    fn ends(&self) -> (u32, u32) {
        (self.a, self.b)
    }
}

struct CappedTop<T: PagePair> {
    keep: usize,
    cap: usize,
    plain: BinaryHeap<T>,
    per: HashMap<u32, BinaryHeap<T>>,
}

impl<T: PagePair> CappedTop<T> {
    fn new(picks: usize, cap: usize) -> Self {
        let keep = if cap == usize::MAX {
            picks
        } else {
            cap.saturating_add(2)
                .saturating_mul(picks)
                .saturating_add(1)
        };
        Self {
            keep,
            cap,
            plain: BinaryHeap::new(),
            per: HashMap::new(),
        }
    }

    fn offer(&mut self, item: T) {
        if self.keep == 0 {
            return;
        }
        if self.cap == usize::MAX {
            self.plain.push(item);
            if self.plain.len() > self.keep {
                self.plain.pop();
            }
            return;
        }
        let (a, b) = item.ends();
        for member in [a, b] {
            let heap = self.per.entry(member).or_default();
            heap.push(item);
            if heap.len() > self.keep {
                heap.pop();
            }
        }
    }

    fn candidates(self) -> Vec<T> {
        if self.cap == usize::MAX {
            return self.plain.into_sorted_vec();
        }
        let mut all: Vec<T> = self.per.into_values().flatten().collect();
        all.sort_unstable();
        all.dedup();
        all
    }
}

fn select_with_fill<T: PagePair>(candidates: Vec<T>, k: usize, cap: usize) -> Vec<T> {
    let mut used: HashMap<u32, usize> = HashMap::new();
    let mut picks = Vec::with_capacity(k);
    let mut over = Vec::new();
    for item in candidates {
        if picks.len() >= k {
            break;
        }
        let (a, b) = item.ends();
        if used.get(&a).copied().unwrap_or(0) < cap && used.get(&b).copied().unwrap_or(0) < cap {
            *used.entry(a).or_default() += 1;
            *used.entry(b).or_default() += 1;
            picks.push(item);
        } else {
            over.push(item);
        }
    }
    let room = k - picks.len();
    picks.extend(over.into_iter().take(room));
    picks
}

fn greedy_rounds<T: PagePair>(candidates: Vec<T>, cap: usize, need: usize) -> (Vec<T>, Vec<usize>) {
    let mut sequence = Vec::new();
    let mut round_ends = Vec::new();
    let mut left = candidates;
    while sequence.len() < need && !left.is_empty() {
        let mut used: HashMap<u32, usize> = HashMap::new();
        let mut rest = Vec::with_capacity(left.len());
        for item in left {
            let (a, b) = item.ends();
            if used.get(&a).copied().unwrap_or(0) < cap && used.get(&b).copied().unwrap_or(0) < cap
            {
                *used.entry(a).or_default() += 1;
                *used.entry(b).or_default() += 1;
                sequence.push(item);
            } else {
                rest.push(item);
            }
        }
        round_ends.push(sequence.len());
        left = rest;
    }
    (sequence, round_ends)
}

struct LaneSlice {
    pairs: Vec<Ranked>,
    eligible: u64,
    members: usize,
}

/// Read-only view of the recorded graph for a GhostLink query.
pub struct GhostSnapshot<'s> {
    store: &'s StrataStore,
    filter: PoolFilter,
    head_seq: u64,
    head_clock_ms: i64,
    ids: Vec<&'s str>,
    index: HashMap<&'s str, u32>,
    kinds: Vec<&'s str>,
    kind_admitting: Vec<bool>,
    kind_typed: Vec<bool>,
    kind_legacy: Vec<bool>,
    kind_class: Vec<u8>,
    adj: Vec<Vec<Adj>>,
    typed_profile: Vec<bool>,
    is_memory: Vec<bool>,
    admit_degree: Vec<u32>,
    records: Vec<CompositionRecord>,
    record_nodes: HashSet<u32>,
    woven: HashSet<(u32, u32)>,
    weave_degree: HashMap<u32, usize>,
    outcomes: HashMap<u32, BTreeSet<String>>,
    pool: Vec<u32>,
    measured_window: Vec<bool>,
    measured_cap: usize,
    rotating: bool,
    blocks: Vec<Vec<u32>>,
    windows: Vec<(usize, usize)>,
    in_pool: Vec<bool>,
    scratch: RefCell<Scratch>,
    components: RefCell<Option<(Vec<u32>, Vec<u32>)>>,
}

fn find(parent: &mut [u32], mut node: u32) -> u32 {
    while let Some(&p) = parent.get(node as usize) {
        if p == node {
            break;
        }
        let up = parent.get(p as usize).copied().unwrap_or(p);
        if let Some(slot) = parent.get_mut(node as usize) {
            *slot = up;
        }
        node = up;
    }
    node
}

fn union(parent: &mut [u32], a: u32, b: u32) {
    let (ra, rb) = (find(parent, a), find(parent, b));
    if ra != rb
        && let Some(slot) = parent.get_mut(ra.max(rb) as usize)
    {
        *slot = ra.min(rb);
    }
}

fn intersect_count(a: &[u32], b: &[u32]) -> usize {
    let (mut i, mut j, mut count) = (0, 0, 0);
    while let (Some(av), Some(bv)) = (a.get(i), b.get(j)) {
        match av.cmp(bv) {
            Ordering::Less => i += 1,
            Ordering::Greater => j += 1,
            Ordering::Equal => {
                count += 1;
                i += 1;
                j += 1;
            }
        }
    }
    count
}

fn pairs(n: u64) -> u64 {
    n * n.saturating_sub(1) / 2
}

fn year_month(ms: i64) -> (i64, u32) {
    let z = ms.div_euclid(86_400_000) + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    (year, u32::try_from(month).unwrap_or(1))
}

impl<'s> GhostSnapshot<'s> {
    #[inline]
    fn is_admitting(&self, kind: u16) -> bool {
        self.kind_admitting
            .get(kind as usize)
            .copied()
            .unwrap_or(false)
    }

    #[inline]
    fn is_typed(&self, kind: u16) -> bool {
        self.kind_typed.get(kind as usize).copied().unwrap_or(false)
    }

    #[inline]
    fn is_legacy(&self, kind: u16) -> bool {
        self.kind_legacy
            .get(kind as usize)
            .copied()
            .unwrap_or(false)
    }

    #[inline]
    fn node_in_pool(&self, at: u32) -> bool {
        self.in_pool.get(at as usize).copied().unwrap_or(false)
    }

    #[inline]
    fn has_typed_profile(&self, at: u32) -> bool {
        self.typed_profile
            .get(at as usize)
            .copied()
            .unwrap_or(false)
    }

    #[inline]
    fn edges_of(&self, at: u32) -> &[Adj] {
        self.adj
            .get(at as usize)
            .map_or([].as_slice(), Vec::as_slice)
    }

    /// Snapshot the recorded graph and select the pool matching `filter`.
    pub fn new(store: &'s StrataStore, filter: PoolFilter) -> Self {
        let nodes = store.node_map();
        let edges = store.edge_list();
        let hidden = |id: &str| {
            nodes.get(id).is_some_and(|record| {
                !record.is_live()
                    || filter
                        .scope
                        .as_deref()
                        .is_some_and(|scope| record.scope != scope)
            })
        };

        let mut all: BTreeSet<&'s str> = nodes.keys().map(String::as_str).collect();
        let mut kind_names: BTreeSet<&'s str> = BTreeSet::new();
        for edge in edges {
            all.insert(edge.source_id.as_str());
            all.insert(edge.target_id.as_str());
            kind_names.insert(edge.link_type.as_str());
        }
        let ids: Vec<&'s str> = all.into_iter().collect();
        let index: HashMap<&'s str, u32> = ids
            .iter()
            .enumerate()
            .filter_map(|(at, id)| u32::try_from(at).ok().map(|idx| (*id, idx)))
            .collect();
        let kinds: Vec<&'s str> = kind_names.into_iter().collect();
        let kind_index: HashMap<&'s str, u16> = kinds
            .iter()
            .enumerate()
            .filter_map(|(at, kind)| u16::try_from(at).ok().map(|idx| (*kind, idx)))
            .collect();
        let kind_admitting = kinds
            .iter()
            .map(|kind| ADMITTING_KINDS.iter().any(|admit| admit.as_str() == *kind))
            .collect();
        let kind_typed = kinds
            .iter()
            .map(|kind| EdgeKind::parse(kind).is_some())
            .collect();
        let kind_legacy = kinds.iter().map(|kind| *kind == LEGACY_INFERRED).collect();
        let kind_class = kinds
            .iter()
            .map(|kind| match EdgeKind::parse(kind) {
                Some(EdgeKind::ClosedBy) => 1,
                Some(EdgeKind::DerivedFrom) => 2,
                Some(EdgeKind::Touched) => 3,
                _ => 0,
            })
            .collect();
        let is_memory = ids.iter().map(|id| nodes.contains_key(*id)).collect();

        let mut adj: Vec<Vec<Adj>> = vec![Vec::new(); ids.len()];
        for edge in edges {
            if edge.source_id == edge.target_id
                || hidden(&edge.source_id)
                || hidden(&edge.target_id)
            {
                continue;
            }
            let (Some(&source), Some(&target), Some(&kind)) = (
                index.get(edge.source_id.as_str()),
                index.get(edge.target_id.as_str()),
                kind_index.get(edge.link_type.as_str()),
            ) else {
                continue;
            };
            if let Some(list) = adj.get_mut(source as usize) {
                list.push(Adj {
                    to: target,
                    kind,
                    forward: true,
                });
            }
            if let Some(list) = adj.get_mut(target as usize) {
                list.push(Adj {
                    to: source,
                    kind,
                    forward: false,
                });
            }
        }
        for list in &mut adj {
            list.sort_unstable_by_key(|edge| (edge.to, edge.kind, !edge.forward));
            list.dedup_by_key(|edge| (edge.to, edge.kind, edge.forward));
        }

        let n = ids.len();
        let mut snapshot = Self {
            store,
            filter,
            head_seq: store.log().head().last_acked_seq,
            head_clock_ms: store.head_clock_ms(),
            typed_profile: vec![false; n],
            admit_degree: vec![0; n],
            in_pool: vec![false; n],
            scratch: RefCell::new(Scratch::new(n)),
            ids,
            index,
            kinds,
            kind_admitting,
            kind_typed,
            kind_legacy,
            kind_class,
            is_memory,
            adj,
            records: Vec::new(),
            record_nodes: HashSet::new(),
            woven: HashSet::new(),
            weave_degree: HashMap::new(),
            outcomes: HashMap::new(),
            pool: Vec::new(),
            measured_window: Vec::new(),
            measured_cap: MEASURED_MEMBER_CAP,
            rotating: false,
            blocks: Vec::new(),
            windows: Vec::new(),
            components: RefCell::new(None),
        };
        for at in 0..n {
            let Ok(at_u32) = u32::try_from(at) else {
                continue;
            };
            let has_admit = snapshot
                .edges_of(at_u32)
                .iter()
                .any(|edge| snapshot.is_admitting(edge.kind));
            if let Some(slot) = snapshot.typed_profile.get_mut(at) {
                *slot = has_admit;
            }
            let admit_len = snapshot.typed_set(at_u32).len();
            if let Some(slot) = snapshot.admit_degree.get_mut(at) {
                *slot = u32::try_from(admit_len).unwrap_or(u32::MAX);
            }
        }
        snapshot.load_records(nodes);
        snapshot.select_pool(nodes);
        snapshot.fill_measured_window();
        snapshot
    }

    fn fill_measured_window(&mut self) {
        self.measured_window = vec![false; self.ids.len()];
        let typed: Vec<u32> = self
            .pool
            .iter()
            .copied()
            .filter(|&at| self.has_typed_profile(at))
            .collect();
        let cap = self.measured_cap.max(1);
        if !self.rotating || typed.len() <= cap {
            let window: Vec<u32> = typed.into_iter().take(cap).collect();
            for &at in &window {
                if let Some(slot) = self.measured_window.get_mut(at as usize) {
                    *slot = true;
                }
            }
            self.blocks = vec![window];
            self.windows = vec![(0, 0)];
            return;
        }
        for &at in &typed {
            if let Some(slot) = self.measured_window.get_mut(at as usize) {
                *slot = true;
            }
        }
        let seed = self.head_seq.to_le_bytes();
        let mut keyed: Vec<([u8; 32], u32)> = typed
            .iter()
            .map(|&at| {
                let mut hasher = blake3::Hasher::new();
                hasher.update(&seed);
                if let Some(id) = self.ids.get(at as usize) {
                    hasher.update(id.as_bytes());
                }
                (*hasher.finalize().as_bytes(), at)
            })
            .collect();
        keyed.sort_unstable();
        let half = (cap / 2).max(1);
        self.blocks = keyed
            .chunks(half)
            .map(|chunk| {
                let mut block: Vec<u32> = chunk.iter().map(|(_, at)| *at).collect();
                block.sort_unstable();
                block
            })
            .collect();
        let count = self.blocks.len();
        self.windows = (0..count)
            .flat_map(|gap| (0..count - gap).map(move |i| (i, i + gap)))
            .collect();
    }

    /// Enable rotating measured windows across head-seeded blocks (`gl2` cursors).
    pub fn with_rotating_window(mut self) -> Self {
        self.rotating = true;
        self.fill_measured_window();
        self
    }

    fn load_records(&mut self, nodes: &BTreeMap<String, NodeRecord>) {
        let derived = self
            .kinds
            .iter()
            .position(|kind| *kind == EdgeKind::DerivedFrom.as_str());
        for (id, record) in nodes {
            if !record.is_live() {
                continue;
            }
            let Some((first, second)) = composition_pair(record) else {
                continue;
            };
            let Some(&at) = self.index.get(id.as_str()) else {
                continue;
            };
            self.record_nodes.insert(at);
            let member_edge = |member: &str| -> bool {
                let (Some(kind), Some(&target)) = (derived, self.index.get(member)) else {
                    return false;
                };
                self.edges_of(at)
                    .iter()
                    .any(|edge| edge.to == target && edge.forward && edge.kind as usize == kind)
            };
            let member_edges = usize::from(member_edge(&first)) + usize::from(member_edge(&second));
            let live = |member: &str| nodes.get(member).is_some_and(NodeRecord::is_live);
            let complete = member_edges == 2 && live(&first) && live(&second);
            let tag_value = |prefix: &str| {
                record
                    .tags
                    .iter()
                    .find_map(|tag| tag.strip_prefix(prefix))
                    .map(str::to_string)
            };
            let outcome_type = tag_value(OUTCOME_TAG_PREFIX);
            if complete
                && let (Some(&a), Some(&b)) = (
                    self.index.get(first.as_str()),
                    self.index.get(second.as_str()),
                )
            {
                self.woven.insert((a.min(b), a.max(b)));
                for member in [a, b] {
                    *self.weave_degree.entry(member).or_default() += 1;
                    if let Some(outcome) = &outcome_type {
                        self.outcomes
                            .entry(member)
                            .or_default()
                            .insert(outcome.clone());
                    }
                }
            }
            self.records.push(CompositionRecord {
                id: id.clone(),
                first_id: first,
                second_id: second,
                outcome_type,
                lens: tag_value(LENS_TAG_PREFIX),
                scope: record.scope.clone(),
                created_at_ms: record.created_at_ms,
                origin_seq: self.store.origin_seq(id),
                member_edges,
                complete,
            });
        }
    }

    fn select_pool(&mut self, nodes: &BTreeMap<String, NodeRecord>) {
        for (id, record) in nodes {
            if !record.is_live()
                || composition_pair(record).is_some()
                || hypothesis_record(record)
                || record.valid_from_ms > self.head_clock_ms
                || record.valid_until_ms <= self.head_clock_ms
                || self
                    .filter
                    .scope
                    .as_deref()
                    .is_some_and(|scope| record.scope != scope)
                || (!self.filter.tags.is_empty()
                    && !record.tags.iter().any(|tag| self.filter.tags.contains(tag)))
            {
                continue;
            }
            if let Some(&at) = self.index.get(id.as_str()) {
                if let Some(slot) = self.in_pool.get_mut(at as usize) {
                    *slot = true;
                }
                self.pool.push(at);
            }
        }
    }

    /// Log head (`last_acked_seq`) this snapshot was taken at.
    pub fn head_seq(&self) -> u64 {
        self.head_seq
    }

    /// Selected pool member ids in id order.
    pub fn pool_ids(&self) -> Vec<&'s str> {
        self.pool
            .iter()
            .filter_map(|&at| self.ids.get(at as usize).copied())
            .collect()
    }

    /// True when `id` is a pool member.
    pub fn in_pool(&self, id: &str) -> bool {
        self.index.get(id).is_some_and(|&at| self.node_in_pool(at))
    }

    /// Live composition records in record-id order.
    pub fn records(&self) -> &[CompositionRecord] {
        &self.records
    }

    /// True when `id` is a live composition record.
    pub fn is_record(&self, id: &str) -> bool {
        self.index
            .get(id)
            .is_some_and(|at| self.record_nodes.contains(at))
    }

    /// Count of complete live composition records `id` belongs to.
    pub fn weave_degree(&self, id: &str) -> usize {
        self.index
            .get(id)
            .and_then(|at| self.weave_degree.get(at))
            .copied()
            .unwrap_or(0)
    }

    /// True when a complete live composition record wove `(first, second)`.
    pub fn is_woven(&self, first: &str, second: &str) -> bool {
        match (self.index.get(first), self.index.get(second)) {
            (Some(&a), Some(&b)) => self.woven_idx(a, b),
            _ => false,
        }
    }

    /// Sorted, deduplicated outcome types of every complete live record either member belongs to.
    pub fn prior_outcomes(&self, first: &str, second: &str) -> Vec<String> {
        let mut out = BTreeSet::new();
        for id in [first, second] {
            if let Some(set) = self.index.get(id).and_then(|at| self.outcomes.get(at)) {
                out.extend(set.iter().cloned());
            }
        }
        out.into_iter().collect()
    }

    /// Deterministic `Q16.16` outcome conductance multiplier `M_outcome(first, second)`.
    pub fn outcome_conductance_q16(&self, first: &str, second: &str) -> u64 {
        outcome_conductance_multiplier_q16(&self.prior_outcomes(first, second))
    }

    /// Full proof-carrying outcome conductance reading for unordered pair `(first, second)`.
    pub fn outcome_conductance_for_pair(
        &self,
        first: &str,
        second: &str,
    ) -> OutcomeConductanceEdge {
        let (a, b) = if first <= second {
            (first, second)
        } else {
            (second, first)
        };
        let outcomes = self.prior_outcomes(a, b);
        let multiplier_q16 = outcome_conductance_multiplier_q16(&outcomes);
        let relative_resistance_q16 = series_resistance_from_conductance_q16(multiplier_q16);
        let receipt_ids = self
            .records
            .iter()
            .filter(|rec| {
                rec.complete
                    && rec.outcome_type.is_some()
                    && (rec.first_id == a
                        || rec.second_id == a
                        || rec.first_id == b
                        || rec.second_id == b)
            })
            .map(|rec| rec.id.clone())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        OutcomeConductanceEdge {
            first_id: a.to_string(),
            second_id: b.to_string(),
            multiplier_q16,
            relative_resistance_q16,
            outcomes,
            receipt_ids,
            head_seq: self.head_seq,
        }
    }

    /// Every plasticized unordered pair in this snapshot sorted by `(first_id, second_id)`.
    pub fn outcome_conductance_edges(&self) -> Vec<OutcomeConductanceEdge> {
        let mut pairs: BTreeSet<(&str, &str)> = self
            .records
            .iter()
            .filter(|rec| rec.complete && rec.outcome_type.is_some())
            .map(|rec| (rec.first_id.as_str(), rec.second_id.as_str()))
            .collect();
        for (a_idx, edges) in self.adj.iter().enumerate() {
            let Ok(a_u32) = u32::try_from(a_idx) else {
                continue;
            };
            let a_has = self.outcomes.contains_key(&a_u32);
            for edge in edges {
                if self.is_legacy(edge.kind) || a_u32 >= edge.to {
                    continue;
                }
                if (a_has || self.outcomes.contains_key(&edge.to))
                    && let (Some(&a_id), Some(&b_id)) =
                        (self.ids.get(a_idx), self.ids.get(edge.to as usize))
                {
                    pairs.insert(if a_id <= b_id {
                        (a_id, b_id)
                    } else {
                        (b_id, a_id)
                    });
                }
            }
        }
        pairs
            .into_iter()
            .map(|(a, b)| self.outcome_conductance_for_pair(a, b))
            .filter(|e| !e.outcomes.is_empty())
            .collect()
    }

    /// True when a visible recorded edge of any kind joins `first` and `second`.
    pub fn linked(&self, first: &str, second: &str) -> bool {
        match (self.index.get(first), self.index.get(second)) {
            (Some(&a), Some(&b)) => self.linked_idx(a, b),
            _ => false,
        }
    }

    fn linked_idx(&self, a: u32, b: u32) -> bool {
        self.edges_of(a)
            .binary_search_by_key(&b, |edge| edge.to)
            .is_ok()
    }

    fn woven_idx(&self, a: u32, b: u32) -> bool {
        self.woven.contains(&(a.min(b), a.max(b)))
    }

    fn typed_set(&self, at: u32) -> Vec<u32> {
        let mut out: Vec<u32> = self
            .edges_of(at)
            .iter()
            .filter(|edge| self.is_admitting(edge.kind))
            .map(|edge| edge.to)
            .collect();
        out.dedup();
        out
    }

    /// Visible recorded neighbors `(neighbor, link_type, forward)` of `id`.
    pub fn recorded_neighbors(
        &self,
        id: &str,
        include_legacy: bool,
    ) -> Vec<(String, String, bool)> {
        let Some(&at) = self.index.get(id) else {
            return Vec::new();
        };
        self.edges_of(at)
            .iter()
            .filter(|edge| include_legacy || !self.is_legacy(edge.kind))
            .filter_map(|edge| {
                Some((
                    (*self.ids.get(edge.to as usize)?).to_string(),
                    (*self.kinds.get(edge.kind as usize)?).to_string(),
                    edge.forward,
                ))
            })
            .collect()
    }

    /// Strongest recorded milli-strength per `(other_endpoint, link_type)` touching `id`.
    pub fn recorded_strengths(&self, id: &str) -> HashMap<(String, String), i64> {
        let mut out: HashMap<(String, String), i64> = HashMap::new();
        for edge in self.store.edge_list() {
            let other = if edge.source_id == id {
                &edge.target_id
            } else if edge.target_id == id {
                &edge.source_id
            } else {
                continue;
            };
            let slot = out
                .entry((other.clone(), edge.link_type.clone()))
                .or_insert(edge.strength_milli);
            *slot = (*slot).max(edge.strength_milli);
        }
        out
    }

    fn bfs(
        &self,
        scratch: &mut Scratch,
        from: u32,
        radius: u32,
        edge_ok: &dyn Fn(u16) -> bool,
        target: Option<u32>,
    ) -> Option<u32> {
        scratch.reset();
        scratch.visit(from, 0, (NO_PARENT, 0, true));
        let mut frontier = vec![from];
        for depth in 1..=radius {
            let mut next = Vec::new();
            for &node in &frontier {
                for edge in self.edges_of(node) {
                    if !edge_ok(edge.kind) || scratch.seen(edge.to) {
                        continue;
                    }
                    scratch.visit(edge.to, depth, (node, edge.kind, edge.forward));
                    if Some(edge.to) == target {
                        return Some(depth);
                    }
                    next.push(edge.to);
                }
            }
            if next.is_empty() {
                break;
            }
            next.sort_unstable();
            frontier = next;
        }
        None
    }

    fn path_from(&self, scratch: &Scratch, from: u32, to: u32) -> Vec<PathStep> {
        let mut steps = Vec::new();
        let mut node = to;
        while node != from {
            let Some(&(parent, kind, forward)) = scratch.parent.get(node as usize) else {
                break;
            };
            if parent == NO_PARENT {
                break;
            }
            steps.push(PathStep {
                from: self
                    .ids
                    .get(parent as usize)
                    .copied()
                    .unwrap_or_default()
                    .to_string(),
                kind: self
                    .kinds
                    .get(kind as usize)
                    .copied()
                    .unwrap_or_default()
                    .to_string(),
                to: self
                    .ids
                    .get(node as usize)
                    .copied()
                    .unwrap_or_default()
                    .to_string(),
                reversed: !forward,
            });
            node = parent;
        }
        steps.reverse();
        steps
    }

    fn components(&self) -> std::cell::Ref<'_, Option<(Vec<u32>, Vec<u32>)>> {
        if self.components.borrow().is_none() {
            let n = u32::try_from(self.ids.len()).unwrap_or(u32::MAX);
            let mut all: Vec<u32> = (0..n).collect();
            let mut typed: Vec<u32> = (0..n).collect();
            for (at, list) in self.adj.iter().enumerate() {
                let Ok(at_u32) = u32::try_from(at) else {
                    continue;
                };
                for edge in list {
                    if edge.to as usize > at {
                        union(&mut all, at_u32, edge.to);
                        if self.is_typed(edge.kind) {
                            union(&mut typed, at_u32, edge.to);
                        }
                    }
                }
            }
            for node in 0..n {
                let ra = find(&mut all, node);
                if let Some(slot) = all.get_mut(node as usize) {
                    *slot = ra;
                }
                let rt = find(&mut typed, node);
                if let Some(slot) = typed.get_mut(node as usize) {
                    *slot = rt;
                }
            }
            *self.components.borrow_mut() = Some((all, typed));
        }
        self.components.borrow()
    }

    fn distance(
        &self,
        a: u32,
        b: u32,
        radius: u32,
        typed_only: bool,
    ) -> Option<(u32, Vec<PathStep>)> {
        {
            let comps = self.components();
            let (all, typed) = comps.as_ref()?;
            let comp = if typed_only { typed } else { all };
            if comp.get(a as usize) != comp.get(b as usize) {
                return None;
            }
        }
        let mut scratch = self.scratch.borrow_mut();
        let edge_ok = |kind: u16| !typed_only || self.is_typed(kind);
        let depth = self.bfs(&mut scratch, a, radius, &edge_ok, Some(b))?;
        Some((depth, self.path_from(&scratch, a, b)))
    }

    /// Shortest path over admitting edges within [`BRIDGE_MAX_HOPS`].
    pub fn admitting_path(&self, from: &str, to: &str) -> Option<Vec<PathStep>> {
        let (&a, &b) = (self.index.get(from)?, self.index.get(to)?);
        if a == b {
            return None;
        }
        let mut scratch = self.scratch.borrow_mut();
        self.bfs(
            &mut scratch,
            a,
            BRIDGE_MAX_HOPS,
            &|k| self.is_admitting(k),
            Some(b),
        )?;
        Some(self.path_from(&scratch, a, b))
    }

    /// Shortest recorded path over vocabulary edges within `max_hops`.
    pub fn recorded_path(&self, from: &str, to: &str, max_hops: u32) -> Option<Vec<PathStep>> {
        let (&a, &b) = (self.index.get(from)?, self.index.get(to)?);
        if a == b {
            return Some(Vec::new());
        }
        self.distance(a, b, max_hops, true).map(|(_, path)| path)
    }

    /// Intermediate nodes on shortest vocabulary paths between `from` and `to`.
    pub fn recorded_bridges(&self, from: &str, to: &str, max_hops: u32) -> Vec<(String, u32)> {
        let (Some(&a), Some(&b)) = (self.index.get(from), self.index.get(to)) else {
            return Vec::new();
        };
        if a == b {
            return Vec::new();
        }
        let edge_ok = |k: u16| self.is_typed(k);
        let mut scratch = self.scratch.borrow_mut();
        self.bfs(&mut scratch, a, max_hops, &edge_ok, None);
        let Some(total) = scratch.distance(b) else {
            return Vec::new();
        };
        let n_u32 = u32::try_from(self.ids.len()).unwrap_or(u32::MAX);
        let from_a: HashMap<u32, u32> = (0..n_u32)
            .filter_map(|node| scratch.distance(node).map(|dist| (node, dist)))
            .collect();
        self.bfs(&mut scratch, b, max_hops, &edge_ok, None);
        let mut out: Vec<(String, u32)> = from_a
            .into_iter()
            .filter(|&(node, _)| node != a && node != b)
            .filter_map(|(node, da)| {
                let db = scratch.distance(node)?;
                (da + db == total)
                    .then(|| {
                        self.ids
                            .get(node as usize)
                            .map(|id| ((*id).to_string(), da))
                    })
                    .flatten()
            })
            .collect();
        out.sort_by(|x, y| x.1.cmp(&y.1).then_with(|| x.0.cmp(&y.0)));
        out
    }

    fn record_admitting_touching(&self, a: u32, touching: &mut HashSet<(u32, u32, u16, bool)>) {
        for edge in self.edges_of(a) {
            if self.is_admitting(edge.kind) {
                touching.insert(if edge.forward {
                    (a, edge.to, edge.kind, true)
                } else {
                    (edge.to, a, edge.kind, true)
                });
            }
        }
    }

    fn build_bridge_report(
        &self,
        kept: Vec<Kept>,
        with_edges: usize,
        touching_len: usize,
        woven_pairs_excluded: usize,
        use_evidence_walk: bool,
    ) -> BridgeReport {
        let mut targets: HashMap<u32, Vec<u32>> = HashMap::new();
        for pair in &kept {
            targets.entry(pair.a).or_default().push(pair.b);
        }
        let mut paths: HashMap<(u32, u32), Vec<PathStep>> = HashMap::new();
        {
            let mut scratch = self.scratch.borrow_mut();
            let edge_ok = |k: u16| self.is_admitting(k);
            for (a, bs) in targets {
                if use_evidence_walk {
                    self.evidence_walk(&mut scratch, a);
                } else {
                    self.bfs(&mut scratch, a, BRIDGE_MAX_HOPS, &edge_ok, None);
                }
                for b in bs {
                    paths.insert((a, b), self.path_from(&scratch, a, b));
                }
            }
        }
        let candidates = kept
            .into_iter()
            .filter_map(|pair| {
                Some(BridgeCandidate {
                    first_id: (*self.ids.get(pair.a as usize)?).to_string(),
                    second_id: (*self.ids.get(pair.b as usize)?).to_string(),
                    hops: pair.hops,
                    path: paths.remove(&(pair.a, pair.b)).unwrap_or_default(),
                })
            })
            .collect();
        BridgeReport {
            head_seq: self.head_seq,
            pool_size: self.pool.len(),
            pool_nodes_with_admitting_edges: with_edges,
            admitting_edges_touching_pool: touching_len,
            woven_pairs_excluded,
            candidates,
        }
    }

    /// Every unwoven pool pair within [`BRIDGE_MAX_HOPS`] admitting-edge hops.
    pub fn bridge(&self) -> BridgeReport {
        self.bridge_top(usize::MAX, |_, _, _| 0.0).0
    }

    /// Top `k` bridge pairs scored by `score(first_id, second_id, hops)`, plus total admitted count.
    pub fn bridge_top(
        &self,
        k: usize,
        mut score: impl FnMut(&str, &str, u32) -> f64,
    ) -> (BridgeReport, usize) {
        let mut kept: BinaryHeap<Kept> = BinaryHeap::new();
        let (mut admitted, mut woven_pairs_excluded, mut with_edges) = (0usize, 0usize, 0usize);
        let mut touching: HashSet<(u32, u32, u16, bool)> = HashSet::new();
        {
            let mut scratch = self.scratch.borrow_mut();
            for &a in &self.pool {
                if !self.has_typed_profile(a) {
                    continue;
                }
                with_edges += 1;
                self.record_admitting_touching(a, &mut touching);
                scratch.reset();
                scratch.visit(a, 0, (NO_PARENT, 0, true));
                let mut frontier = vec![a];
                for depth in 1..=BRIDGE_MAX_HOPS {
                    let mut next = Vec::new();
                    for &node in &frontier {
                        for edge in self.edges_of(node) {
                            if !self.is_admitting(edge.kind) || scratch.seen(edge.to) {
                                continue;
                            }
                            scratch.visit(edge.to, depth, (node, edge.kind, edge.forward));
                            next.push(edge.to);
                        }
                    }
                    if next.is_empty() {
                        break;
                    }
                    next.sort_unstable();
                    for &b in &next {
                        if b <= a || !self.node_in_pool(b) {
                            continue;
                        }
                        if self.woven_idx(a, b) {
                            woven_pairs_excluded += 1;
                            continue;
                        }
                        admitted += 1;
                        if k > 0
                            && let (Some(&a_id), Some(&b_id)) =
                                (self.ids.get(a as usize), self.ids.get(b as usize))
                        {
                            kept.push(Kept {
                                score: score(a_id, b_id, depth),
                                a,
                                b,
                                hops: depth,
                            });
                            if kept.len() > k {
                                kept.pop();
                            }
                        }
                    }
                    frontier = next;
                }
            }
        }
        (
            self.build_bridge_report(
                kept.into_sorted_vec(),
                with_edges,
                touching.len(),
                woven_pairs_excluded,
                false,
            ),
            admitted,
        )
    }

    fn step_weight(&self, from: u32, to: u32, kind: u16) -> f64 {
        match self.kind_class.get(kind as usize).copied().unwrap_or(0) {
            1 => W_CLOSED_BY,
            2 => W_DERIVED_FROM,
            3 if self.is_memory.get(from as usize).copied().unwrap_or(false)
                && self.is_memory.get(to as usize).copied().unwrap_or(false) =>
            {
                W_TOUCHED_ASSOCIATION
            }
            3 => W_TOUCHED_ARTIFACT,
            _ => 0.0,
        }
    }

    fn hub_damp(&self, node: u32, own: u32) -> f64 {
        let extra = self
            .admit_degree
            .get(node as usize)
            .copied()
            .unwrap_or(0)
            .saturating_sub(own);
        1.0 / (2.0 + f64::from(extra)).log2()
    }

    fn end_damp(&self, a: u32, b: u32) -> f64 {
        (self.hub_damp(a, 1) * self.hub_damp(b, 1)).sqrt()
    }

    /// Proof strength of a bridge witness path.
    pub fn path_evidence(&self, path: &[PathStep]) -> f64 {
        let (Some(first), Some(last)) = (path.first(), path.last()) else {
            return 0.0;
        };
        let at = |id: &str| self.index.get(id).copied();
        let (Some(a), Some(b)) = (at(&first.from), at(&last.to)) else {
            return 0.0;
        };
        let mut strength = 1.0;
        for (step_at, step) in path.iter().enumerate() {
            let (Some(from), Some(to)) = (at(&step.from), at(&step.to)) else {
                return 0.0;
            };
            let Some(kind) = self
                .kinds
                .iter()
                .position(|k| *k == step.kind)
                .and_then(|k| u16::try_from(k).ok())
            else {
                return 0.0;
            };
            if !self.is_admitting(kind) {
                return 0.0;
            }
            if step_at > 0 {
                strength *= self.hub_damp(from, 2);
            }
            strength *= self.step_weight(from, to, kind);
        }
        strength * self.end_damp(a, b) / f64::from(u32::try_from(path.len()).unwrap_or(u32::MAX))
    }

    fn evidence_walk(&self, scratch: &mut Scratch, from: u32) -> Vec<(u32, u32)> {
        scratch.reset();
        scratch.visit(from, 0, (NO_PARENT, 0, true));
        if let Some(slot) = scratch.best.get_mut(from as usize) {
            *slot = 1.0;
        }
        let mut reached = Vec::new();
        let mut frontier = vec![from];
        for depth in 1..=BRIDGE_MAX_HOPS {
            let mut next = Vec::new();
            for &node in &frontier {
                let carry = if node == from {
                    1.0
                } else {
                    scratch.best.get(node as usize).copied().unwrap_or(0.0) * self.hub_damp(node, 2)
                };
                for edge in self.edges_of(node) {
                    if !self.is_admitting(edge.kind) {
                        continue;
                    }
                    let gain = carry * self.step_weight(node, edge.to, edge.kind);
                    let to = edge.to as usize;
                    if !scratch.seen(edge.to) {
                        scratch.visit(edge.to, depth, (node, edge.kind, edge.forward));
                        if let Some(slot) = scratch.best.get_mut(to) {
                            *slot = gain;
                        }
                        next.push(edge.to);
                    } else if scratch.dist.get(to).copied() == Some(depth)
                        && scratch.best.get(to).is_some_and(|&best| gain > best)
                    {
                        if let Some(slot) = scratch.best.get_mut(to) {
                            *slot = gain;
                        }
                        if let Some(slot) = scratch.parent.get_mut(to) {
                            *slot = (node, edge.kind, edge.forward);
                        }
                    }
                }
            }
            if next.is_empty() {
                break;
            }
            next.sort_unstable();
            reached.extend(next.iter().map(|&node| (node, depth)));
            frontier = next;
        }
        reached
    }

    /// Top `k` bridge pairs scored by `(first_id, second_id, hops, strength)` with per-memory cap.
    pub fn bridge_ranked(
        &self,
        k: usize,
        per_member: usize,
        mut score: impl FnMut(&str, &str, u32, f64) -> f64,
    ) -> (BridgeReport, usize) {
        let mut top: CappedTop<Kept> = CappedTop::new(k, per_member);
        let (mut admitted, mut woven_pairs_excluded, mut with_edges) = (0usize, 0usize, 0usize);
        let mut touching: HashSet<(u32, u32, u16, bool)> = HashSet::new();
        {
            let mut scratch = self.scratch.borrow_mut();
            for &a in &self.pool {
                if !self.has_typed_profile(a) {
                    continue;
                }
                with_edges += 1;
                self.record_admitting_touching(a, &mut touching);
                for (b, hops) in self.evidence_walk(&mut scratch, a) {
                    if b <= a || !self.node_in_pool(b) {
                        continue;
                    }
                    if self.woven_idx(a, b) {
                        woven_pairs_excluded += 1;
                        continue;
                    }
                    admitted += 1;
                    if k > 0
                        && let (Some(&a_id), Some(&b_id)) =
                            (self.ids.get(a as usize), self.ids.get(b as usize))
                    {
                        let strength = scratch.best.get(b as usize).copied().unwrap_or(0.0)
                            * self.end_damp(a, b)
                            / f64::from(hops);
                        top.offer(Kept {
                            score: score(a_id, b_id, hops, strength),
                            a,
                            b,
                            hops,
                        });
                    }
                }
            }
        }
        let kept = if per_member == usize::MAX {
            top.candidates().into_iter().take(k).collect()
        } else {
            select_with_fill(top.candidates(), k, per_member)
        };
        (
            self.build_bridge_report(kept, with_edges, touching.len(), woven_pairs_excluded, true),
            admitted,
        )
    }

    /// Evaluate one pair under the divergent lens, or `None` when ineligible.
    pub fn divergent_eval(&self, first: &str, second: &str) -> Option<DivergentEval> {
        let (&a, &b) = (self.index.get(first)?, self.index.get(second)?);
        self.divergent_eval_idx(a, b)
    }

    fn eligible_idx(&self, a: u32, b: u32) -> bool {
        a != b
            && self.node_in_pool(a)
            && self.node_in_pool(b)
            && !self.linked_idx(a, b)
            && !self.woven_idx(a, b)
    }

    fn divergent_eval_idx(&self, a: u32, b: u32) -> Option<DivergentEval> {
        let (a, b) = (a.min(b), a.max(b));
        if !self.eligible_idx(a, b) {
            return None;
        }
        let (ta, tb) = (self.typed_set(a), self.typed_set(b));
        let shared = intersect_count(&ta, &tb);
        let measured = !ta.is_empty() && !tb.is_empty();
        #[expect(
            clippy::cast_precision_loss,
            reason = "Jaccard/cosine neighborhood cardinality fits well inside 52-bit f64 mantissa"
        )]
        let divergence =
            measured.then(|| 1.0 - shared as f64 / ((ta.len() * tb.len()) as f64).sqrt());
        let (path_min, path, path_via) = match self.distance(a, b, DIVERGENT_RADIUS, false) {
            None => (None, Vec::new(), PathVia::None),
            Some((union_hops, union_path)) => match self.distance(a, b, DIVERGENT_RADIUS, true) {
                Some((typed_hops, typed_path)) if typed_hops == union_hops => {
                    (Some(union_hops), typed_path, PathVia::Typed)
                }
                _ => (Some(union_hops), union_path, PathVia::LegacyInferred),
            },
        };
        let score = divergence
            .map(|value| f64::from(path_min.unwrap_or(BEYOND_RADIUS).min(BEYOND_RADIUS)) * value);
        Some(DivergentEval {
            first_id: (*self.ids.get(a as usize)?).to_string(),
            second_id: (*self.ids.get(b as usize)?).to_string(),
            lane: if measured {
                Lane::Measured
            } else {
                Lane::Juxtaposition
            },
            path_min,
            path,
            path_via,
            typed_neighbor_counts: [ta.len(), tb.len()],
            shared_typed_neighbors: shared,
            divergence,
            score,
        })
    }

    fn filter_fingerprint(&self) -> String {
        let mut body = Vec::from(self.filter.scope.as_deref().unwrap_or("\u{0}*").as_bytes());
        for tag in &self.filter.tags {
            body.push(0x1f);
            body.extend_from_slice(tag.as_bytes());
        }
        blake3::hash(&body)
            .to_hex()
            .as_str()
            .get(..8)
            .unwrap_or_default()
            .to_string()
    }

    fn encode_cursor(&self, cursor: Cursor, ranked: bool) -> String {
        let (s, p, i) = cursor
            .slot
            .map_or((0, 0, 0), |slot| (slot.s, slot.p, slot.i));
        let (head, filter) = (self.head_seq, self.filter_fingerprint());
        if ranked {
            format!(
                "{CURSOR_PREFIX_RANKED}.{head}.{filter}.{}.{}.{s}.{p}.{i}",
                cursor.window, cursor.measured_offset
            )
        } else {
            format!(
                "{CURSOR_PREFIX}.{head}.{filter}.{}.{s}.{p}.{i}",
                cursor.measured_offset
            )
        }
    }

    fn decode_cursor(&self, text: &str, ranked: bool) -> Result<Cursor, StoreError> {
        let bad = || {
            StoreError::InvalidInput(format!(
                "cursor '{text}' is not a GhostLink divergent cursor; omit it to start from the first page"
            ))
        };
        let mut parts: Vec<&str> = text.trim().split('.').collect();
        let (prefix, len) = if ranked {
            (CURSOR_PREFIX_RANKED, 8)
        } else {
            (CURSOR_PREFIX, 7)
        };
        if (ranked && parts.first() == Some(&CURSOR_PREFIX))
            || (!ranked && parts.first() == Some(&CURSOR_PREFIX_RANKED))
        {
            return Err(StoreError::InvalidInput(
                "cursor was issued for a different ranking (per-memory cap or rotating window); omit it to restart".into(),
            ));
        }
        if parts.len() != len || parts.first().copied() != Some(prefix) {
            return Err(bad());
        }
        let window = if ranked {
            let window: usize = parts.remove(3).parse().map_err(|_| bad())?;
            if window > self.windows.len() {
                return Err(bad());
            }
            window
        } else {
            0
        };
        let head: u64 = parts.get(1).ok_or_else(bad)?.parse().map_err(|_| bad())?;
        if head != self.head_seq {
            return Err(StoreError::InvalidInput(format!(
                "stale cursor: it was issued at log seq {head} and the log is now at {}; omit the cursor to restart from the first page",
                self.head_seq
            )));
        }
        if parts.get(2).copied() != Some(self.filter_fingerprint().as_str()) {
            return Err(StoreError::InvalidInput(
                "cursor was issued for a different scope or tag filter; omit it to restart".into(),
            ));
        }
        let number = |at: usize| {
            parts
                .get(at)
                .ok_or_else(bad)?
                .parse::<usize>()
                .map_err(|_| bad())
        };
        let measured_offset = number(3)?;
        let (s, p, i) = (number(4)?, number(5)?, number(6)?);
        let n = self.pool.len();
        if measured_offset as u64 > pairs(n as u64) {
            return Err(bad());
        }
        let slot = if s == 0 {
            None
        } else {
            if p > 1 || i.checked_add(s).is_none_or(|end| end >= n) {
                return Err(bad());
            }
            Some(Slot { s, p, i })
        };
        Ok(Cursor {
            window,
            measured_offset,
            slot,
        })
    }

    fn retention(&self, at: u32) -> f64 {
        self.ids
            .get(at as usize)
            .and_then(|&id| self.store.retrievability_at(id, self.head_clock_ms).ok())
            .flatten()
            .unwrap_or(0.0)
    }

    fn spread_order(&self) -> Vec<u32> {
        let nodes = self.store.node_map();
        let mut members: Vec<(bool, f64, u32)> = self
            .pool
            .iter()
            .map(|&at| {
                (
                    self.weave_degree.get(&at).copied().unwrap_or(0) > 0,
                    self.retention(at),
                    at,
                )
            })
            .collect();
        members.sort_by(|x, y| {
            x.0.cmp(&y.0)
                .then_with(|| y.1.total_cmp(&x.1))
                .then_with(|| x.2.cmp(&y.2))
        });
        let mut bucket_of: HashMap<(&str, &str, (i64, u32)), usize> = HashMap::new();
        let mut buckets: Vec<Vec<u32>> = Vec::new();
        for (_, _, at) in members {
            let Some(record) = self.ids.get(at as usize).and_then(|&id| nodes.get(id)) else {
                continue;
            };
            let key = (
                record.scope.as_str(),
                record.node_type.as_str(),
                year_month(record.created_at_ms),
            );
            let slot = *bucket_of.entry(key).or_insert_with(|| {
                buckets.push(Vec::new());
                buckets.len() - 1
            });
            if let Some(bucket) = buckets.get_mut(slot) {
                bucket.push(at);
            }
        }
        let mut order = Vec::with_capacity(self.pool.len());
        for round in 0.. {
            let before = order.len();
            for bucket in &buckets {
                if let Some(&at) = bucket.get(round) {
                    order.push(at);
                }
            }
            if order.len() == before {
                break;
            }
        }
        order
    }

    fn summary(&self) -> DivergentSummary {
        let mut summary = DivergentSummary {
            pool_size: self.pool.len(),
            ..DivergentSummary::default()
        };
        let mut links: HashMap<(u32, u32), (bool, bool)> = HashMap::new();
        let mut distinct: HashSet<(u32, u32, u16)> = HashSet::new();
        let mut typed_member = 0u64;
        for &a in &self.pool {
            if self.edges_of(a).is_empty() {
                summary.isolated_nodes += 1;
            }
            if self.has_typed_profile(a) {
                typed_member += 1;
            }
            for edge in self.edges_of(a) {
                if edge.to <= a || !self.node_in_pool(edge.to) {
                    continue;
                }
                let entry = links.entry((a, edge.to)).or_insert((false, false));
                if self.is_legacy(edge.kind) {
                    entry.0 = true;
                } else {
                    entry.1 = true;
                }
                if distinct.insert((a, edge.to, edge.kind)) {
                    if self.is_legacy(edge.kind) {
                        summary.legacy_edges_in_pool += 1;
                    }
                    if self.is_typed(edge.kind) {
                        summary.typed_edges_in_pool += 1;
                    }
                }
            }
        }
        summary.nodes_with_typed_profile = usize::try_from(typed_member).unwrap_or(usize::MAX);
        summary.legacy_only_pairs_in_pool = links
            .values()
            .filter(|&&(legacy, other)| legacy && !other)
            .count();
        let mut excluded: HashSet<(u32, u32)> = links.into_keys().collect();
        for &(a, b) in &self.woven {
            if self.node_in_pool(a) && self.node_in_pool(b) {
                excluded.insert((a, b));
            }
        }
        let in_window = |at: u32| {
            self.measured_window
                .get(at as usize)
                .copied()
                .unwrap_or(false)
        };
        let window = self.pool.iter().filter(|&&at| in_window(at)).count() as u64;
        let excluded_measured = excluded
            .iter()
            .filter(|&&(a, b)| in_window(a) && in_window(b))
            .count() as u64;
        summary.measured_members_beyond_cap =
            usize::try_from(typed_member.saturating_sub(window)).unwrap_or(usize::MAX);
        summary.eligible_pairs = pairs(self.pool.len() as u64) - excluded.len() as u64;
        summary.measured_eligible_pairs = pairs(window) - excluded_measured;
        summary.juxtaposition_eligible_pairs =
            summary.eligible_pairs - summary.measured_eligible_pairs;
        summary
    }

    fn scan_window(&self, window: usize, sink: &mut dyn FnMut(Ranked)) -> (u64, usize) {
        let Some(&(i, j)) = self.windows.get(window) else {
            return (0, 0);
        };
        let (Some(left), Some(right)) = (self.blocks.get(i), self.blocks.get(j)) else {
            return (0, 0);
        };
        let sets: HashMap<u32, Vec<u32>> = left
            .iter()
            .chain(if i == j { [].iter() } else { right.iter() })
            .map(|&at| (at, self.typed_set(at)))
            .collect();
        let mut eligible = 0u64;
        let mut scratch = self.scratch.borrow_mut();
        for (at, &a) in left.iter().enumerate() {
            let partners = if i == j {
                left.get(at + 1..).unwrap_or(&[])
            } else {
                right.as_slice()
            };
            if partners.is_empty() {
                continue;
            }
            self.bfs(&mut scratch, a, DIVERGENT_RADIUS, &|_| true, None);
            let mut shared: HashSet<u32> = HashSet::new();
            for &x in sets.get(&a).map_or([].as_slice(), Vec::as_slice) {
                for edge in self.edges_of(x) {
                    if self.is_admitting(edge.kind) && edge.to != a {
                        shared.insert(edge.to);
                    }
                }
            }
            for &b in partners {
                if self.linked_idx(a, b) || self.woven_idx(a, b) {
                    continue;
                }
                eligible += 1;
                let (Some(sa), Some(sb)) = (sets.get(&a), sets.get(&b)) else {
                    continue;
                };
                let common = if shared.contains(&b) {
                    intersect_count(sa, sb)
                } else {
                    0
                };
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "Jaccard/cosine neighborhood cardinality fits well inside 52-bit f64 mantissa"
                )]
                let overlap = common as f64 / ((sa.len() * sb.len()) as f64).sqrt();
                let hops = scratch
                    .distance(b)
                    .unwrap_or(BEYOND_RADIUS)
                    .min(BEYOND_RADIUS);
                sink(Ranked {
                    score: f64::from(hops) * (1.0 - overlap),
                    support: u32::try_from(sa.len().min(sb.len())).unwrap_or(u32::MAX),
                    a: a.min(b),
                    b: a.max(b),
                });
            }
        }
        (eligible, left.len() + if i == j { 0 } else { right.len() })
    }

    fn measured_top(&self, take: usize) -> (Vec<Ranked>, u64, usize) {
        let mut top: CappedTop<Ranked> = CappedTop::new(take, usize::MAX);
        let (eligible, members) = self.scan_window(0, &mut |item| top.offer(item));
        (top.candidates(), eligible, members)
    }

    fn window_slice(&self, window: usize, offset: usize, room: usize, cap: usize) -> LaneSlice {
        let need = offset.saturating_add(room);
        let mut top: CappedTop<Ranked> = CappedTop::new(need, cap);
        let (eligible, members) = self.scan_window(window, &mut |item| top.offer(item));
        let pairs = if cap == usize::MAX {
            top.candidates()
                .into_iter()
                .skip(offset)
                .take(room)
                .collect()
        } else {
            let (sequence, round_ends) = greedy_rounds(top.candidates(), cap, need);
            let stop = round_ends
                .into_iter()
                .find(|&end| end > offset)
                .unwrap_or(sequence.len())
                .min(need);
            sequence
                .get(offset..stop.max(offset))
                .map_or_else(Vec::new, <[Ranked]>::to_vec)
        };
        LaneSlice {
            pairs,
            eligible,
            members,
        }
    }

    fn sample(
        &self,
        order: &[u32],
        start: Option<Slot>,
        need: usize,
        mut used: HashSet<u32>,
    ) -> (Vec<(u32, u32)>, Option<Slot>, u64) {
        let n = order.len();
        let scan_budget = (need as u64 * 64).max(4_096);
        let eval_budget = (need * 16).max(256);
        let mut slot = start.and_then(|slot| slot.normalize(n));
        let mut far: Vec<(u32, u32)> = Vec::new();
        let mut near: Vec<(u32, u64, u32, u32)> = Vec::new();
        let (mut scanned, mut evaluated) = (0u64, 0usize);
        while let Some(at) = slot {
            if far.len() >= need || scanned >= scan_budget || evaluated >= eval_budget {
                break;
            }
            let (Some(&left_at), Some(&right_at)) = (order.get(at.i), order.get(at.i + at.s))
            else {
                break;
            };
            slot = at.next(n);
            scanned += 1;
            if used.contains(&left_at) || used.contains(&right_at) {
                continue;
            }
            let (a, b) = (left_at.min(right_at), left_at.max(right_at));
            if self
                .measured_window
                .get(a as usize)
                .copied()
                .unwrap_or(false)
                && self
                    .measured_window
                    .get(b as usize)
                    .copied()
                    .unwrap_or(false)
            {
                continue;
            }
            if self.linked_idx(a, b) || self.woven_idx(a, b) {
                continue;
            }
            evaluated += 1;
            match self.distance(a, b, DIVERGENT_RADIUS, false) {
                None => {
                    used.insert(a);
                    used.insert(b);
                    far.push((a, b));
                }
                Some((hops, _)) => near.push((hops, scanned, a, b)),
            }
        }
        near.sort_by(|x, y| y.0.cmp(&x.0).then(x.1.cmp(&y.1)));
        let mut chosen = far;
        for (_, _, a, b) in near {
            if chosen.len() >= need {
                break;
            }
            if !used.contains(&a) && !used.contains(&b) {
                used.insert(a);
                used.insert(b);
                chosen.push((a, b));
            }
        }
        (chosen, slot, scanned)
    }

    /// Fetch one divergent page (`measured` lane first, then spread-sampled `juxtaposition` lane).
    pub fn divergent_page(
        &self,
        cursor: Option<&str>,
        limit: usize,
    ) -> Result<DivergentPage, StoreError> {
        self.divergent_page_with(cursor, limit, usize::MAX)
    }

    /// Fetch one divergent page with each memory appearing at most `per_member` times in `measured`.
    pub fn divergent_page_with(
        &self,
        cursor: Option<&str>,
        limit: usize,
        per_member: usize,
    ) -> Result<DivergentPage, StoreError> {
        let limit = limit.max(1);
        let ranked_mode = self.rotating || per_member != usize::MAX;
        let cursor = match cursor.map(str::trim).filter(|text| !text.is_empty()) {
            Some(text) => self.decode_cursor(text, ranked_mode)?,
            None => Cursor {
                window: 0,
                measured_offset: 0,
                slot: Some(Slot::START),
            },
        };
        let mut summary = self.summary();
        summary.measured_windows = self.windows.len();
        summary.measured_window_index = cursor.window;
        let (measured, window, measured_offset, measured_done) = if ranked_mode {
            let (mut window, mut offset) = (cursor.window, cursor.measured_offset);
            let mut measured: Vec<DivergentEval> = Vec::new();
            let mut members = 0;
            while window < self.windows.len() && measured.len() < limit {
                let slice = self.window_slice(window, offset, limit - measured.len(), per_member);
                members += slice.members;
                offset += slice.pairs.len();
                measured.extend(
                    slice
                        .pairs
                        .iter()
                        .filter_map(|item| self.divergent_eval_idx(item.a, item.b)),
                );
                if offset as u64 >= slice.eligible {
                    window += 1;
                    offset = 0;
                    if per_member == usize::MAX || measured.is_empty() {
                        continue;
                    }
                }
                break;
            }
            summary.measured_members_evaluated = members;
            (measured, window, offset, window >= self.windows.len())
        } else {
            let (ranked, measured_total, members) =
                self.measured_top(cursor.measured_offset.saturating_add(limit));
            summary.measured_members_evaluated = members;
            let measured: Vec<DivergentEval> = ranked
                .iter()
                .skip(cursor.measured_offset)
                .take(limit)
                .filter_map(|item| self.divergent_eval_idx(item.a, item.b))
                .collect();
            let offset = cursor.measured_offset + measured.len();
            (measured, 0, offset, offset as u64 >= measured_total)
        };
        let room = limit - measured.len();
        let mut slot = cursor.slot;
        if measured_done && summary.juxtaposition_eligible_pairs == 0 {
            slot = None;
        }
        let mut juxtaposition = Vec::new();
        if measured_done && room > 0 && slot.is_some() {
            let order = self.spread_order();
            let used: HashSet<u32> = if per_member == usize::MAX {
                HashSet::new()
            } else {
                measured
                    .iter()
                    .flat_map(|eval| {
                        [
                            self.index.get(eval.first_id.as_str()).copied(),
                            self.index.get(eval.second_id.as_str()).copied(),
                        ]
                        .into_iter()
                        .flatten()
                    })
                    .collect()
            };
            let (chosen, next, scanned) = self.sample(&order, slot, room, used);
            summary.positions_scanned = scanned;
            slot = next;
            juxtaposition = chosen
                .into_iter()
                .filter_map(|(a, b)| self.divergent_eval_idx(a, b))
                .collect();
        }
        let next_cursor = (!measured_done || slot.is_some()).then(|| {
            self.encode_cursor(
                Cursor {
                    window,
                    measured_offset,
                    slot,
                },
                ranked_mode,
            )
        });
        Ok(DivergentPage {
            head_seq: self.head_seq,
            retention_as_of_ms: self.head_clock_ms,
            measured,
            juxtaposition,
            next_cursor,
            summary,
        })
    }
}

impl StrataStore {
    /// Build a GhostLink snapshot of the recorded graph filtered by `filter`.
    pub fn ghost_snapshot(&self, filter: PoolFilter) -> GhostSnapshot<'_> {
        GhostSnapshot::new(self, filter)
    }
}
