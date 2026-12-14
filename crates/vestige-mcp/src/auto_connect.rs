//! # Auto-Connect (the ingest-time share of `vestige connect`)
//!
//! `vestige connect` bridges ingest isolation after the fact: two memories
//! that record the same `src/path.py` or carry the same tag sit unconnected
//! until someone runs the command. Auto-connect moves the same bridge onto
//! the write path, so `causal-walk --logged-write` works on freshly ingested
//! memories without a second command.
//!
//! ## What joins two memories: exact identities only
//!
//! Vestige 4.x finds, ranks, pairs and explains nothing by embeddings,
//! keyword or shared-word overlap, or free-text search. A `touched` edge
//! written here therefore rests on an **exact identity** both memories
//! record, never on a word they happen to share. [`extract_identities`]
//! defines the whole set:
//!
//! | kind | exact definition |
//! |---|---|
//! | `tag` | a tag of the memory, byte for byte (case-sensitive) |
//! | `path` | a whitespace-delimited token that is file-path shaped ([`is_file_path`]), byte for byte |
//! | `commit` | a token that is entirely a git sha: 40 hex, or 7-39 hex with at least one digit and one letter |
//! | `issue` | a token of the form `owner/repo#123`, or a GitHub issue / pull URL (normalized to that form) |
//! | `url` | a token starting `http://` or `https://`, byte for byte |
//!
//! Prose words are not identities: `euler bends deform` and `euler refactor`
//! share a word and are NOT joined, and neither are two texts that both say
//! `connection_pool`. A tag is also classified as a token, so a tag `path.py`
//! is the same `path` identity as `path.py` in another memory's text.
//!
//! ## Which tags join: the hub rule and the edge budget
//!
//! A path, sha, issue reference or URL names one object, so two memories
//! recording it always join. A tag is a label, and a label can be on
//! everything. Whether a tag still says something about a pair is decided
//! from two counts the log holds: `N`, the memories of the scope carrying
//! the tag, and `M`, the memories of the scope. Nothing about a repository,
//! a tag's spelling or a particular commit enters either rule.
//!
//! 1. **The hub rule.** A tag carried by more than half the scope
//!    (`2 * N > M`) describes the scope rather than a pair: not carrying it
//!    is the rarer fact. It is skipped ([`is_hub_tag`]). "Half" needs a
//!    scope large enough to mean something, so a tag on at most
//!    [`SMALL_TAG_GROUP`] memories is never a hub; that number is not
//!    chosen, it is the largest group whose every pair fits one pass's edge
//!    budget (14 carriers are 91 pairs, 15 are 105, the budget is
//!    [`MAX_AUTO_EDGES`] = 100).
//! 2. **The edge budget.** A tag joins whole or not at all: there is no
//!    principled way to pick some of a tag's carriers, so a tag is never
//!    joined to a subset of them.
//!    - At ingest the new memory may receive at most [`MAX_AUTO_EDGES`]
//!      edges. Every candidate is ranked (next section) and the strongest
//!      are linked. A tag stays in play only if every memory carrying it
//!      makes that cut. While some tag does not, the one with the **most
//!      carriers** (the least specific) is taken out and the rest are
//!      ranked again; a tag taken out is put back when the final cut has
//!      room for all of its carriers ([`plan_edges`]). So a tag on two
//!      memories is never crowded out by a path a hundred memories share,
//!      and a tag that does not fit costs the budget nothing.
//!    - In the full scan (`vestige connect`) a tag on `N` memories joins
//!      `N * (N - 1) / 2` pairs, which is the quadratic blow-up the scan
//!      guards against: a tag on more than [`SMALL_TAG_GROUP`] memories
//!      joins only if those pairs fit the pass's `--max-edges`
//!      ([`scan_skipped_tags`]). With the default budget of 100 that is the
//!      same line as the hub floor.
//!
//! Every tag a pass did not join on is reported with `N`, `M` and the reason
//! ([`SkippedTag`]: `skipped tag X: carried by N of M (...)`). Nothing is
//! skipped silently.
//!
//! This replaces a flat cap of 14 carriers, which hid real joins in any
//! scope larger than a few dozen memories: a component tag on 18 of 79
//! records is specific (under a quarter of the scope) and was dropped. No
//! tag the flat cap let through is a hub under these rules.
//!
//! At ingest both rules read the scope as it is at the time of the write.
//! The log is append-only, so edges written before a tag grew into a hub
//! stay recorded; `vestige connect` applies the rules to the whole scope at
//! once.
//!
//! ## Strongest first, before the budget
//!
//! Candidates are ranked before the cut ([`rank_candidates`]): most distinct
//! shared identities first, then the rarer identities first (fewer carriers
//! in the scope), then id. The same order ranks the candidates of a causal
//! walk, so the edges an ingest writes are the ones the walk would list
//! first. Once the tags are settled only exact references can still overflow
//! the budget; what that cut leaves unlinked is counted in the report, and
//! `vestige connect` writes it.
//!
//! ## What an edge is good for: one step
//!
//! A `touched` edge says two memories record the same exact identity. That
//! is not transitive: a failure that shares `connection` with a commit, and
//! that commit sharing `tests` with another commit, says nothing about the
//! failure and the second commit. In a window of 78 commits the pairs sharing
//! some folder tag are close to half of all pairs, so chaining these edges
//! reaches nearly every commit from anywhere. The causal walk therefore
//! follows at most one `touched` edge on a path (`tools::causal_walk`); the
//! edges written here are leads one step from a memory, not a graph to
//! traverse.
//!
//! ## Explainable edges
//!
//! Every edge is reported with the pair it joined and the exact identities
//! that joined it ([`JoinedPair`]), by `vestige ingest`, `vestige connect`
//! and the `smart_ingest` tool alike.
//!
//! ## How the ingest-time pass works
//!
//! Where `vestige connect` intersects every pair of the scope, auto-connect
//! runs on ONE memory:
//!
//! 1. Extract the new memory's identities once.
//! 2. Read the scope once ([`scan_scope`]) and, for each live memory, keep
//!    the identities it records that the new memory records too. The same
//!    extraction runs on both sides, so a path that appears only in the two
//!    texts joins exactly as one recorded as a tag does. The pass is linear
//!    in the scope and yields `N` for every identity and `M` for the scope.
//!    Texts are tokenized only when the new memory records a reference; a
//!    memory with tags alone is matched on tags alone.
//! 3. Apply the hub rule and the budget, rank ([`plan_edges`]), and write
//!    one `touched` edge per kept candidate, the same edge the connect
//!    command writes. Pairs already joined by a recorded edge (either
//!    direction) are left alone.
//!
//! The edges of one ingest go to the store as ONE write
//! ([`Storage::save_connections`]): one gate decision, one effect and one
//! synced data frame for all of them, so they land together or not at all
//! and the cost of a save does not grow with the number of edges. The
//! receipt of that write lists every edge ([`AutoConnectReport::receipt_id`]).
//!
//! Two invariants are inherited from the connect command: the older memory
//! of a pair is the edge's source (the walk's rule for `touched`), and edges
//! stay within one scope. Idempotency rides the store's per-memory edge
//! index ([`Storage::get_connections_for_memory`]): a pair joined by any
//! recorded edge is left alone, so re-ingesting or re-running never stacks
//! parallel edges.
//!
//! An edge written here records that two memories name the same exact
//! thing. It is not a cause: a causal walk over these edges returns
//! hypotheses, never proven causes.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fmt;

use chrono::{DateTime, Utc};
use vestige_core::ConnectionRecord;
use vestige_core::storage::Storage;

/// The edge budget of one pass. One ingest-time auto-connect writes at most
/// this many `touched` edges, and `vestige connect` ships the same number as
/// its `--max-edges` default.
pub const MAX_AUTO_EDGES: usize = 100;

/// The largest tag group whose every pair fits one pass's edge budget:
/// `k * (k - 1) / 2 <= MAX_AUTO_EDGES` holds up to `k = 14` (91 pairs; 15
/// carriers are 105). A tag on at most this many memories is a small group:
/// it is never a hub, and the full scan always joins it.
pub const SMALL_TAG_GROUP: usize = largest_group_within(MAX_AUTO_EDGES);

/// The pairs among `carriers` memories, each joined to every other.
const fn pairs_among(carriers: usize) -> usize {
    carriers.saturating_mul(carriers.saturating_sub(1)) / 2
}

/// The largest group whose pairs fit `edges`.
const fn largest_group_within(edges: usize) -> usize {
    let mut carriers = 1;
    while pairs_among(carriers + 1) <= edges {
        carriers += 1;
    }
    carriers
}

/// The hub rule: is a tag carried by `carriers` of the `scope_size` memories
/// of a scope a hub? It is when more than half the scope carries it and it
/// is past the small group ([`SMALL_TAG_GROUP`]), below which "half the
/// scope" is a handful of memories and says nothing.
pub fn is_hub_tag(carriers: usize, scope_size: usize) -> bool {
    carriers > SMALL_TAG_GROUP && carriers.saturating_mul(2) > scope_size
}

/// The kind of an exact identity. Order matters: tags sort first, so an
/// identity list always reads tags, then references.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IdentityKind {
    Tag,
    Path,
    Commit,
    Issue,
    Url,
}

impl IdentityKind {
    pub fn as_str(self) -> &'static str {
        match self {
            IdentityKind::Tag => "tag",
            IdentityKind::Path => "path",
            IdentityKind::Commit => "commit",
            IdentityKind::Issue => "issue",
            IdentityKind::Url => "url",
        }
    }
}

/// One exact identity a memory records. Two memories share it only when
/// kind and value are both equal. Rendered `kind:value`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Identity {
    pub kind: IdentityKind,
    pub value: String,
}

impl Identity {
    fn new(kind: IdentityKind, value: impl Into<String>) -> Self {
        Self {
            kind,
            value: value.into(),
        }
    }
}

impl fmt::Display for Identity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.kind.as_str(), self.value)
    }
}

/// One `touched` edge and the exact identities that justify it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JoinedPair {
    pub source_id: String,
    pub target_id: String,
    /// `kind:value`, tags first, then sorted.
    pub identities: Vec<String>,
}

/// Why a pass did not join on a tag. Rendered as the reason in
/// `skipped tag X: carried by N of M (reason)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SkipReason {
    /// The hub rule: more than half the scope carries the tag.
    Hub,
    /// At ingest: `needed` memories carrying the tag are not linked by this
    /// write, and only `left` of the write's `budget` remain once the
    /// stronger candidates are in. Always `needed > left`.
    OverWriteBudget {
        needed: usize,
        left: usize,
        budget: usize,
    },
    /// In the full scan: the tag's `pairs` alone exceed the pass's
    /// `max_edges`.
    OverScanBudget { pairs: usize, max_edges: usize },
}

impl fmt::Display for SkipReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SkipReason::Hub => write!(f, "more than half the scope carries it"),
            SkipReason::OverWriteBudget {
                needed,
                left,
                budget,
            } => write!(
                f,
                "joining it whole needs {needed} more edge(s), {left} left of the {budget}-edge budget of one write"
            ),
            SkipReason::OverScanBudget { pairs, max_edges } => write!(
                f,
                "its {pairs} pairs exceed the {max_edges}-edge budget of this pass"
            ),
        }
    }
}

/// A tag a pass did not join on: how many memories of the scope carry it
/// (the memory being written included), how many memories the scope holds,
/// and why. Rendered `skipped tag X: carried by N of M (reason)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkippedTag {
    pub tag: String,
    pub carriers: usize,
    pub scope_size: usize,
    pub reason: SkipReason,
}

impl fmt::Display for SkippedTag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "skipped tag {}: carried by {} of {} ({})",
            self.tag, self.carriers, self.scope_size, self.reason
        )
    }
}

/// What one auto-connect pass did: the edges it wrote, strongest first, each
/// with the identities that joined it; the union of those identities
/// (sorted, deduplicated); and every tag it did not join on, with the reason.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AutoConnectReport {
    pub edges: usize,
    pub pairs: Vec<JoinedPair>,
    pub shared_identities: Vec<String>,
    /// The names of the tags in `skipped`, sorted.
    pub skipped_common_tags: Vec<String>,
    /// Every tag the pass did not join on, sorted by tag: its carriers, the
    /// scope size and the reason (hub, or over the write's edge budget).
    pub skipped: Vec<SkippedTag>,
    /// Memories that share at least one counted identity with the new memory
    /// and were not already joined to it: the ranked set the budget applied
    /// to.
    pub candidates: usize,
    /// Ranked candidates the [`MAX_AUTO_EDGES`] budget left unlinked (always
    /// the weakest). `vestige connect` writes them.
    pub not_linked: usize,
    /// The receipt of the one write that admitted every edge of this pass,
    /// when the store issues one (`eff-...` on a Strata log). `None` when no
    /// edge was written, or on a store that writes edges one by one.
    pub receipt_id: Option<String>,
}

/// One candidate for a `touched` edge or a walk rank: the memory, and the
/// exact identities it shares with the memory being explained, each with the
/// number of memories of the scope that record it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RankedCandidate {
    pub id: String,
    pub shared: Vec<(Identity, usize)>,
}

impl RankedCandidate {
    /// The carriers of each distinct shared value, fewest first. A tag that
    /// is itself a path is one shared thing recorded under two kinds; it
    /// counts once, at the smaller of its two carrier counts.
    pub fn rarity(&self) -> Vec<usize> {
        let mut by_value: BTreeMap<&str, usize> = BTreeMap::new();
        for (identity, carriers) in &self.shared {
            by_value
                .entry(identity.value.as_str())
                .and_modify(|least| *least = (*least).min(*carriers))
                .or_insert(*carriers);
        }
        let mut rarity: Vec<usize> = by_value.into_values().collect();
        rarity.sort_unstable();
        rarity
    }

    /// The part of the order the identities decide: more distinct shared
    /// values first, then the rarer values first (the fewest-carrier value
    /// of each candidate is compared first, then the next).
    pub fn strength(&self) -> (Reverse<usize>, Vec<usize>) {
        let rarity = self.rarity();
        (Reverse(rarity.len()), rarity)
    }
}

/// Order candidates strongest first: most distinct shared identity values,
/// then rarer identities (fewer carriers), then id. Nothing but the recorded
/// identities, their carrier counts and the id decides the order, so the
/// same store always ranks the same way.
fn rank_candidates(candidates: &mut [RankedCandidate]) {
    candidates.sort_by_cached_key(|candidate| (candidate.strength(), candidate.id.clone()));
}

/// One memory of a scope and the wanted identities it records.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Holder {
    pub id: String,
    pub created_at: DateTime<Utc>,
    /// The wanted identities this memory records; tags first, then sorted.
    pub identities: Vec<Identity>,
}

/// One pass over the live memories of a scope: how many there are, and which
/// of them record which of the wanted identities.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ScopeScan {
    /// `M`: the live memories of the scope.
    pub scope_size: usize,
    /// The memories recording at least one wanted identity, by id.
    pub holders: Vec<Holder>,
}

impl ScopeScan {
    /// `N` for each wanted identity some memory records: how many memories
    /// of the scope record it.
    pub fn carriers(&self) -> BTreeMap<Identity, usize> {
        let mut carriers: BTreeMap<Identity, usize> = BTreeMap::new();
        for holder in &self.holders {
            for identity in &holder.identities {
                *carriers.entry(identity.clone()).or_insert(0) += 1;
            }
        }
        carriers
    }
}

/// Read a scope once and keep, for every live memory, the identities it
/// records that are in `wanted`. The same [`extract_identities`] runs on
/// every memory, so a match is an exact identity both sides record, whether
/// it came from a tag or from the text. Linear in the scope.
pub fn scan_scope(
    storage: &Storage,
    scope: &str,
    wanted: &BTreeSet<Identity>,
) -> Result<ScopeScan, String> {
    // One call: the store sorts and pages the whole scope per call, so
    // paging here would redo that work for every page.
    let nodes = storage
        .get_all_nodes_in_scope(scope, i32::MAX, 0)
        .map_err(|err| format!("could not read scope '{scope}': {err}"))?;
    let mut scan = ScopeScan {
        scope_size: nodes.len(),
        holders: Vec::new(),
    };
    // A text token is never a tag identity, so when no reference is wanted
    // no text can match and only the tags are read.
    let references_wanted = wanted
        .iter()
        .any(|identity| identity.kind != IdentityKind::Tag);
    for node in nodes {
        let content = if references_wanted {
            node.content.as_str()
        } else {
            ""
        };
        let identities: Vec<Identity> = extract_identities(content, &node.tags)
            .into_iter()
            .filter(|identity| wanted.contains(identity))
            .collect();
        if !identities.is_empty() {
            scan.holders.push(Holder {
                id: node.id,
                created_at: node.created_at,
                identities,
            });
        }
    }
    scan.holders.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(scan)
}

/// Join the memory `memory_id` (content `content`, tags `tags`, written in
/// `scope`) to the existing memories it shares an exact identity with,
/// writing at most [`MAX_AUTO_EDGES`] `touched` edges. The memory must
/// already be saved; failures are returned as `Err` for the caller to report
/// without undoing the ingest.
///
/// `content` and `tags` are the saved memory's own values (the caller holds
/// the node the ingest returned); the store is consulted for the node's
/// creation time, which decides edge direction and must be read back rather
/// than trusted from the caller (a backdated write rewrites it).
pub fn auto_connect_new_memory(
    storage: &Storage,
    memory_id: &str,
    scope: &str,
    content: &str,
    tags: &[String],
) -> Result<AutoConnectReport, String> {
    let new_node = storage
        .get_node(memory_id)
        .map_err(|err| format!("auto-connect could not read {memory_id} back: {err}"))?
        .ok_or_else(|| format!("auto-connect could not read {memory_id} back: not found"))?;

    let mine: BTreeSet<Identity> = extract_identities(content, tags).into_iter().collect();
    let mut report = AutoConnectReport::default();
    if mine.is_empty() {
        return Ok(report);
    }

    // Pairs the new memory already shares a recorded edge with (either
    // direction), normalized so id order cannot hide a duplicate. This is
    // the per-memory slice of the connect command's joined-pair set, read
    // from the store's edge index instead of the whole edge list.
    let joined: HashSet<(String, String)> = storage
        .get_connections_for_memory(memory_id)
        .map_err(|err| format!("auto-connect could not read {memory_id}'s edges: {err}"))?
        .into_iter()
        .filter_map(|edge| pair_key(&edge.source_id, &edge.target_id))
        .collect();

    // One pass over the scope. Edges stay within one scope, the invariant
    // the connect command and declared links both keep, so memories of
    // other scopes are neither candidates nor counted.
    let scan = scan_scope(storage, scope, &mine).map_err(|err| format!("auto-connect {err}"))?;
    // `N` and `M` count the new memory too: it is one of the scope's
    // memories and records every one of its own identities, whether or not
    // the scan listed it.
    let listed = scan.holders.iter().any(|holder| holder.id == memory_id);
    let scope_size = scan.scope_size + usize::from(!listed);
    let mut carriers: BTreeMap<Identity, usize> =
        mine.iter().map(|identity| (identity.clone(), 1)).collect();
    for other in scan.holders.iter().filter(|holder| holder.id != memory_id) {
        for identity in &other.identities {
            if let Some(count) = carriers.get_mut(identity) {
                *count += 1;
            }
        }
    }

    // The memories an edge could still be written to, in id order.
    let open: Vec<&Holder> = scan
        .holders
        .iter()
        .filter(|holder| pair_key(memory_id, &holder.id).is_some_and(|key| !joined.contains(&key)))
        .collect();

    let plan = plan_edges(&mine, &carriers, &open, scope_size, MAX_AUTO_EDGES);
    report.skipped = plan.skipped;
    report.skipped_common_tags = report
        .skipped
        .iter()
        .map(|skipped| skipped.tag.clone())
        .collect();
    let ranked = plan.ranked;
    report.candidates = ranked.len();
    report.not_linked = ranked.len().saturating_sub(MAX_AUTO_EDGES);

    let created_at: BTreeMap<&str, DateTime<Utc>> = open
        .iter()
        .map(|holder| (holder.id.as_str(), holder.created_at))
        .collect();
    let now = Utc::now();
    let mut shared_seen: BTreeSet<String> = BTreeSet::new();
    let mut edges: Vec<ConnectionRecord> = Vec::new();
    for candidate in ranked.into_iter().take(MAX_AUTO_EDGES) {
        let Some(candidate_created) = created_at.get(candidate.id.as_str()) else {
            continue;
        };
        let shared: Vec<String> = candidate
            .shared
            .iter()
            .map(|(identity, _)| identity.to_string())
            .collect();
        // Direction follows the walk's rule for `touched`: the source is
        // the earlier record, so from the target the walk goes to the
        // source. Id order breaks creation-time ties, as in the connect
        // command's sort.
        let (source_id, target_id) = earlier_first(
            (memory_id, new_node.created_at),
            (candidate.id.as_str(), *candidate_created),
        );
        // strength 0.5: a co-touch is a moderate link, the same weight the
        // connect command writes.
        edges.push(ConnectionRecord {
            source_id: source_id.clone(),
            target_id: target_id.clone(),
            strength: 0.5,
            link_type: "touched".to_string(),
            created_at: now,
            last_activated: now,
            activation_count: 0,
        });
        shared_seen.extend(shared.iter().cloned());
        report.pairs.push(JoinedPair {
            source_id,
            target_id,
            identities: shared,
        });
    }

    // One write for every edge of this pass: they land together or not at
    // all, behind one gate decision and one synced append.
    if !edges.is_empty() {
        match storage.save_connections(&edges) {
            Ok(receipt_id) => {
                report.receipt_id = receipt_id;
                report.edges = edges.len();
            }
            Err(err) => {
                return Err(format!(
                    "auto-connect: the {} edge(s) of {memory_id} were not admitted: {err}",
                    edges.len()
                ));
            }
        }
    }

    report.shared_identities = shared_seen.into_iter().collect();
    Ok(report)
}

/// What one write joins the new memory on: its candidates, strongest first
/// (the first `budget` of them are linked), and every tag it did not join
/// on, sorted by tag.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct EdgePlan {
    pub ranked: Vec<RankedCandidate>,
    pub skipped: Vec<SkippedTag>,
}

/// Decide what a new memory is joined on, from counts alone.
///
/// - `mine`: the new memory's identities.
/// - `carriers`: for each of them, the memories of the scope recording it
///   (the new memory included).
/// - `open`: the memories an edge could be written to, each with the
///   identities it shares with the new memory, in id order.
/// - `scope_size`: the memories of the scope; `budget`: the edges one write
///   may add.
///
/// Exact references always count. A hub tag never does. Every other tag
/// joins whole or not at all, and the ranking decides which:
///
/// 1. Rank the candidates on everything still in play and cut at `budget`.
/// 2. A tag is whole when every open memory carrying it made the cut. While
///    some tag is not, take out the one with the most carriers (ties: the
///    later name) and rank again. A tag with more open carriers than
///    `budget` can never be whole and is taken out before the first ranking.
/// 3. Put a tag back when the final cut holds all of its carriers: the ones
///    it would add fit what is left, and the ones other identities already
///    brought in were kept. Fewest carriers first.
///
/// What comes out is the same for the same counts: nothing but carrier
/// counts, tag names and memory ids decides it. Every tag left out is
/// reported with the edges it still needed and the budget that was left, and
/// the first is always more than the second.
fn plan_edges(
    mine: &BTreeSet<Identity>,
    carriers: &BTreeMap<Identity, usize>,
    open: &[&Holder],
    scope_size: usize,
    budget: usize,
) -> EdgePlan {
    let carried_by = |identity: &Identity| carriers.get(identity).copied().unwrap_or(0);
    // The open memories carrying each tag, as positions in `open`.
    let mut open_carriers: BTreeMap<&Identity, Vec<usize>> = BTreeMap::new();
    for (position, holder) in open.iter().enumerate() {
        for identity in &holder.identities {
            if identity.kind == IdentityKind::Tag {
                open_carriers.entry(identity).or_default().push(position);
            }
        }
    }
    let carrying =
        |tag: &Identity| -> &[usize] { open_carriers.get(tag).map_or_default(Vec::as_slice) };

    let mut skipped: Vec<SkippedTag> = Vec::new();
    // In play: every reference, and each tag that is neither a hub nor wider
    // than the whole budget.
    let mut in_play: BTreeSet<&Identity> = BTreeSet::new();
    let mut taken_out: Vec<&Identity> = Vec::new();
    for identity in mine {
        if identity.kind != IdentityKind::Tag {
            in_play.insert(identity);
        } else if is_hub_tag(carried_by(identity), scope_size) {
            skipped.push(SkippedTag {
                tag: identity.value.clone(),
                carriers: carried_by(identity),
                scope_size,
                reason: SkipReason::Hub,
            });
        } else if carrying(identity).len() > budget {
            taken_out.push(identity);
        } else {
            in_play.insert(identity);
        }
    }

    let (ranked, kept) = loop {
        let ranked = rank_open(open, &in_play, carriers);
        let kept: BTreeSet<&str> = ranked
            .iter()
            .take(budget)
            .map(|candidate| candidate.id.as_str())
            .collect();
        let all_kept = |tag: &Identity| {
            carrying(tag).iter().all(|position| {
                open.get(*position)
                    .is_some_and(|holder| kept.contains(holder.id.as_str()))
            })
        };

        // 2. The least specific tag some carrier of which missed the cut.
        let split = in_play
            .iter()
            .copied()
            .filter(|identity| identity.kind == IdentityKind::Tag && !all_kept(identity))
            .max_by(|a, b| {
                carried_by(a)
                    .cmp(&carried_by(b))
                    .then_with(|| a.value.cmp(&b.value))
            });
        if let Some(tag) = split {
            in_play.remove(tag);
            taken_out.push(tag);
            continue;
        }

        // 3. The most specific tag taken out that the settled cut can hold
        //    whole: its carriers already ranked were all kept, and the ones
        //    it would add fit what is left.
        let in_ranking: BTreeSet<&str> = ranked
            .iter()
            .map(|candidate| candidate.id.as_str())
            .collect();
        let left = budget.saturating_sub(ranked.len());
        taken_out.sort_by(|a, b| {
            carried_by(a)
                .cmp(&carried_by(b))
                .then_with(|| a.value.cmp(&b.value))
        });
        let fits = taken_out.iter().position(|tag| {
            let mut added = 0usize;
            for position in carrying(tag) {
                let Some(holder) = open.get(*position) else {
                    return false;
                };
                let id = holder.id.as_str();
                if !in_ranking.contains(id) {
                    added += 1;
                } else if !kept.contains(id) {
                    return false;
                }
            }
            added <= left
        });
        if let Some(position) = fits {
            in_play.insert(taken_out.remove(position));
            continue;
        }

        let kept: BTreeSet<String> = kept.into_iter().map(str::to_string).collect();
        break (ranked, kept);
    };

    let left = budget.saturating_sub(ranked.len());
    for tag in taken_out {
        let needed = carrying(tag)
            .iter()
            .filter(|position| {
                open.get(**position)
                    .is_some_and(|holder| !kept.contains(holder.id.as_str()))
            })
            .count();
        skipped.push(SkippedTag {
            tag: tag.value.clone(),
            carriers: carried_by(tag),
            scope_size,
            reason: SkipReason::OverWriteBudget {
                needed,
                left,
                budget,
            },
        });
    }
    skipped.sort_by(|a, b| a.tag.cmp(&b.tag));
    EdgePlan { ranked, skipped }
}

/// The open memories that share an identity in play, each with those
/// identities and their carrier counts, strongest first.
fn rank_open(
    open: &[&Holder],
    in_play: &BTreeSet<&Identity>,
    carriers: &BTreeMap<Identity, usize>,
) -> Vec<RankedCandidate> {
    let mut ranked: Vec<RankedCandidate> = open
        .iter()
        .filter_map(|holder| {
            let shared: Vec<(Identity, usize)> = holder
                .identities
                .iter()
                .filter(|identity| in_play.contains(identity))
                .map(|identity| {
                    (
                        identity.clone(),
                        carriers.get(identity).copied().unwrap_or(0),
                    )
                })
                .collect();
            (!shared.is_empty()).then(|| RankedCandidate {
                id: holder.id.clone(),
                shared,
            })
        })
        .collect();
    rank_candidates(&mut ranked);
    ranked
}

/// A normalized, order-independent pair key, `None` for a self-pair.
fn pair_key(left: &str, right: &str) -> Option<(String, String)> {
    (left != right).then(|| {
        if left < right {
            (left.to_string(), right.to_string())
        } else {
            (right.to_string(), left.to_string())
        }
    })
}

/// A pair of `(id, creation time)` ordered (source, target) with the earlier
/// record first: creation time, then id, the same order the connect command
/// sorts by.
fn earlier_first(left: (&str, DateTime<Utc>), right: (&str, DateTime<Utc>)) -> (String, String) {
    let left_first =
        left.1.cmp(&right.1).then_with(|| left.0.cmp(right.0)) == std::cmp::Ordering::Less;
    if left_first {
        (left.0.to_string(), right.0.to_string())
    } else {
        (right.0.to_string(), left.0.to_string())
    }
}

/// The tags a full scan of a scope (`vestige connect`) does not join on,
/// sorted by tag. Each item of `tag_lists` is one memory's tag list; a tag
/// repeated on one memory counts once.
///
/// A tag on `N` of the scope's `M` memories joins `N * (N - 1) / 2` pairs. A
/// small group (`N <= SMALL_TAG_GROUP`) always joins. Past that the tag is
/// skipped when it is a hub ([`is_hub_tag`]), or when its pairs alone exceed
/// `max_edges`, the edge budget of the pass: the guard against a quadratic
/// blow-up, stated in the caller's own budget.
pub fn scan_skipped_tags<'a>(
    tag_lists: impl IntoIterator<Item = &'a [String]>,
    max_edges: usize,
) -> Vec<SkippedTag> {
    let mut scope_size = 0usize;
    let mut carriers: BTreeMap<&'a str, usize> = BTreeMap::new();
    for tags in tag_lists {
        scope_size += 1;
        let distinct: BTreeSet<&'a str> = tags.iter().map(String::as_str).collect();
        for tag in distinct {
            *carriers.entry(tag).or_insert(0) += 1;
        }
    }
    carriers
        .into_iter()
        .filter(|(_, count)| *count > SMALL_TAG_GROUP)
        .filter_map(|(tag, count)| {
            let reason = if is_hub_tag(count, scope_size) {
                SkipReason::Hub
            } else if pairs_among(count) > max_edges {
                SkipReason::OverScanBudget {
                    pairs: pairs_among(count),
                    max_edges,
                }
            } else {
                return None;
            };
            Some(SkippedTag {
                tag: tag.to_string(),
                carriers: count,
                scope_size,
                reason,
            })
        })
        .collect()
}

// The tags a full scan with the default edge budget ([`MAX_AUTO_EDGES`])
// does not join on, with their carrier counts: [`scan_skipped_tags`]
// reduced to the map [`joining_identities`] takes. With that budget every
// tag on more than [`SMALL_TAG_GROUP`] memories is skipped.

/// The identities that join two memories: the exact intersection of their
/// identity sets, minus tags named in `common_tags`. Sorted.
pub fn joining_identities(
    left: &BTreeSet<Identity>,
    right: &BTreeSet<Identity>,
    common_tags: &BTreeMap<String, usize>,
) -> Vec<Identity> {
    left.intersection(right)
        .filter(|identity| {
            identity.kind != IdentityKind::Tag || !common_tags.contains_key(&identity.value)
        })
        .cloned()
        .collect()
}

/// How many distinct values a set of joining identities names. A tag that is
/// itself a path is one shared thing recorded under two kinds; `--min-shared`
/// counts it once.
pub fn distinct_values(identities: &[Identity]) -> usize {
    identities
        .iter()
        .map(|identity| identity.value.as_str())
        .collect::<BTreeSet<_>>()
        .len()
}

/// The exact identities of one memory, for `vestige connect` and
/// auto-connect: its tags, and the file paths, commit shas, issue references
/// and URLs that appear as whole tokens in its text or as tags. Sorted (tags
/// first) and deduplicated. No ML, no similarity, no words: the same memory
/// always yields the same identities, and a prose word never is one. A
/// sha-shaped token right after the word `session` (or `session_id`, ...)
/// is a session id, not a commit (4.2.1).
pub fn extract_identities(content: &str, tags: &[String]) -> Vec<Identity> {
    let mut identities: BTreeSet<Identity> = BTreeSet::new();
    for tag in tags {
        if tag.is_empty() || tag == "has:research-why" || tag == "has:decision-why" {
            continue;
        }
        // A tag is an identity exactly as recorded, and also whatever exact
        // identity its bytes spell (a tag `path.py` is the path `path.py`).
        identities.insert(Identity::new(IdentityKind::Tag, tag.clone()));
        identities.extend(classify_token(tag));
    }
    let mut previous: Option<&str> = None;
    for token in content.split_whitespace() {
        let found = classify_token(token);
        if previous.is_some_and(names_a_session) {
            // `session 7562c514`: a session id, not a commit.
            identities.extend(
                found
                    .into_iter()
                    .filter(|identity| identity.kind != IdentityKind::Commit),
            );
        } else {
            identities.extend(found);
        }
        previous = Some(token);
    }
    identities.into_iter().collect()
}

/// A token that names the next one as a session id: `session`,
/// `session_id`, `session-id` or `sessionid`, any case, with surrounding
/// quotes, brackets and a trailing `:` or `=` ignored.
fn names_a_session(token: &str) -> bool {
    let word = token
        .trim_start_matches(['"', '\'', '`', '(', '[', '{', '<'])
        .trim_end_matches([':', '=', ',']);
    ["session", "session_id", "session-id", "sessionid"]
        .iter()
        .any(|name| word.eq_ignore_ascii_case(name))
}

/// Could this raw token be an identity at all? A cheap necessary condition
/// that lets [`classify_token`] drop a prose word without classifying it; it
/// decides nothing by itself. Every identity kind leaves a mark in the raw
/// bytes: a URL has the `:` of its scheme, an issue reference its `#`, a
/// file path the `.` before its extension, and a sha at least seven hex
/// digits.
fn may_be_identity(raw: &str) -> bool {
    let bytes = raw.as_bytes();
    bytes.iter().any(|b| matches!(b, b'.' | b'#' | b':'))
        || bytes.iter().filter(|b| b.is_ascii_hexdigit()).count() >= 7
}

/// Classify one whitespace-delimited token. Surrounding quotes, brackets and
/// sentence punctuation are not part of the token. Returns nothing for a
/// prose word.
fn classify_token(raw: &str) -> Vec<Identity> {
    if !may_be_identity(raw) {
        return Vec::new();
    }
    classify_marked_token(raw)
}

/// [`classify_token`] without the cheap first check: the whole definition of
/// what a token is.
fn classify_marked_token(raw: &str) -> Vec<Identity> {
    let token = raw
        .trim_start_matches(['"', '\'', '`', '(', '[', '{', '<'])
        .trim_end_matches([
            '"', '\'', '`', ')', ']', '}', '>', ',', ';', '!', '?', '.', ':',
        ]);
    if token.is_empty() {
        return Vec::new();
    }

    // URL: scheme plus a non-empty remainder, byte for byte. A GitHub issue
    // or pull URL also names the issue it points at.
    for scheme in ["https://", "http://"] {
        if let Some(rest) = token.strip_prefix(scheme) {
            if rest.is_empty() {
                return Vec::new();
            }
            let mut found = vec![Identity::new(IdentityKind::Url, token)];
            if let Some(issue) = github_issue_from_url(rest) {
                found.push(Identity::new(IdentityKind::Issue, issue));
            }
            return found;
        }
    }

    if is_issue_ref(token) {
        return vec![Identity::new(IdentityKind::Issue, token)];
    }
    if is_commit_sha(token) {
        return vec![Identity::new(
            IdentityKind::Commit,
            token.to_ascii_lowercase(),
        )];
    }

    // File path: a `:line` or `:line:col` suffix and a leading `./` are not
    // part of the path.
    let mut path = token;
    for _ in 0..2 {
        if let Some((head, tail)) = path.rsplit_once(':')
            && !tail.is_empty()
            && tail.bytes().all(|b| b.is_ascii_digit())
        {
            path = head;
        }
    }
    while let Some(rest) = path.strip_prefix("./") {
        path = rest;
    }
    if is_file_path(path) {
        return vec![Identity::new(IdentityKind::Path, path)];
    }
    Vec::new()
}

/// `owner/repo#123`: a GitHub owner (alphanumerics and `-`), one `/`, a
/// repository name (alphanumerics, `.`, `_`, `-`), `#`, and a number. A bare
/// `#123` names no repository and is not an identity.
fn is_issue_ref(token: &str) -> bool {
    let Some((repo_path, number)) = token.split_once('#') else {
        return false;
    };
    let Some((owner, repo)) = repo_path.split_once('/') else {
        return false;
    };
    is_github_owner(owner)
        && is_github_repo(repo)
        && !number.is_empty()
        && number.bytes().all(|b| b.is_ascii_digit())
}

fn is_github_owner(owner: &str) -> bool {
    !owner.is_empty()
        && owner
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-')
}

fn is_github_repo(repo: &str) -> bool {
    !repo.is_empty()
        && repo
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

/// `github.com/<owner>/<repo>/issues/<n>` or `.../pull/<n>` (the URL with
/// its scheme already removed), optionally followed by `/...`, `#...` or
/// `?...`, as `owner/repo#n`.
fn github_issue_from_url(rest: &str) -> Option<String> {
    let rest = rest.strip_prefix("github.com/")?;
    let mut parts = rest.splitn(4, '/');
    let owner = parts.next()?;
    let repo = parts.next()?;
    let kind = parts.next()?;
    let tail = parts.next()?;
    if !is_github_owner(owner) || !is_github_repo(repo) || !matches!(kind, "issues" | "pull") {
        return None;
    }
    let digits = tail
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(tail.len());
    let (number, after) = tail.split_at(digits);
    if number.is_empty() || !(after.is_empty() || after.starts_with(['/', '#', '?'])) {
        return None;
    }
    Some(format!("{owner}/{repo}#{number}"))
}

/// A token that is entirely a git sha: 40 hex characters, or an abbreviated
/// 7-39 hex characters with at least one digit and one letter (so neither a
/// number like `1234567` nor a word like `defaced` is one). Abbreviated and
/// full forms are different tokens and do not join each other.
fn is_commit_sha(token: &str) -> bool {
    if !token.bytes().all(|b| b.is_ascii_hexdigit()) {
        return false;
    }
    match token.len() {
        40 => true,
        7..=39 => {
            token.bytes().any(|b| b.is_ascii_digit())
                && token.bytes().any(|b| b.is_ascii_alphabetic())
        }
        _ => false,
    }
}

/// A file-path-shaped token, decided by shape alone:
///
/// - only ASCII letters, digits and `. _ / + @ ~ -`, with no empty segment;
/// - its last segment is `stem.ext`, where `ext` is 1-10 alphanumerics with
///   at least one letter (so `1.2.3` and `v1.4.1` are not paths);
/// - with a `/` (`src/a.c`, `migrations/001.sql`) that is enough;
/// - without one (`path.py`), the stem must be 2+ characters, contain a
///   letter and not be version-shaped (`v1.4.x`), and a one-letter extension
///   must be lowercase, which keeps `e.g`, `i.e`, `U.S.A` and `Ph.D` out.
///
/// Extensionless names (`Makefile`) and bare directories are not matched:
/// by shape they are indistinguishable from words.
fn is_file_path(token: &str) -> bool {
    if token.is_empty()
        || !token.bytes().all(|b| {
            b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'/' | b'+' | b'@' | b'~' | b'-')
        })
    {
        return false;
    }
    let has_separator = token.contains('/');
    let mut segments = token.split('/').peekable();
    // A leading `/` (absolute path) gives one empty first segment; any other
    // empty segment (`a//b`, trailing `/`) is not a file path.
    if token.starts_with('/') {
        segments.next();
    }
    let mut last = "";
    for segment in segments {
        if segment.is_empty() {
            return false;
        }
        last = segment;
    }
    let Some((stem, ext)) = last.rsplit_once('.') else {
        return false;
    };
    if stem.is_empty()
        || ext.is_empty()
        || ext.len() > 10
        || !ext.bytes().all(|b| b.is_ascii_alphanumeric())
        || !ext.bytes().any(|b| b.is_ascii_alphabetic())
    {
        return false;
    }
    if has_separator {
        return true;
    }
    stem.len() >= 2
        && stem.bytes().any(|b| b.is_ascii_alphabetic())
        && !is_version_shaped(stem)
        && (ext.len() >= 2 || ext.bytes().all(|b| b.is_ascii_lowercase()))
}

/// `1.4`, `v1`, `V2.10`: an optional `v` and dot-separated numbers.
fn is_version_shaped(stem: &str) -> bool {
    let digits = stem.strip_prefix(['v', 'V']).unwrap_or(stem);
    !digits.is_empty()
        && digits
            .split('.')
            .all(|part| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()))
}
