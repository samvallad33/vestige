//! Ingest-time exact-identity `touched` edge auto-connection (shared with `vestige connect`).

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fmt;

use chrono::{DateTime, Utc};
use vestige_core::ConnectionRecord;
use vestige_core::storage::Storage;

#[path = "auto_connect/identities.rs"]
mod identities;
pub use identities::*;

pub const MAX_AUTO_EDGES: usize = 100;
pub const SMALL_TAG_GROUP: usize = largest_group_within(MAX_AUTO_EDGES);

const fn pairs_among(carriers: usize) -> usize {
    carriers.saturating_mul(carriers.saturating_sub(1)) / 2
}

const fn largest_group_within(edges: usize) -> usize {
    let mut carriers = 1;
    while pairs_among(carriers + 1) <= edges {
        carriers += 1;
    }
    carriers
}

pub fn is_hub_tag(carriers: usize, scope_size: usize) -> bool {
    carriers > SMALL_TAG_GROUP && carriers.saturating_mul(2) > scope_size
}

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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JoinedPair {
    pub source_id: String,
    pub target_id: String,
    pub identities: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SkipReason {
    Hub,
    OverWriteBudget {
        needed: usize,
        left: usize,
        budget: usize,
    },
    OverScanBudget {
        pairs: usize,
        max_edges: usize,
    },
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

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AutoConnectReport {
    pub edges: usize,
    pub pairs: Vec<JoinedPair>,
    pub shared_identities: Vec<String>,
    pub skipped_common_tags: Vec<String>,
    pub skipped: Vec<SkippedTag>,
    pub candidates: usize,
    pub not_linked: usize,
    pub receipt_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RankedCandidate {
    pub id: String,
    pub shared: Vec<(Identity, usize)>,
}

impl RankedCandidate {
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

    pub fn strength(&self) -> (Reverse<usize>, Vec<usize>) {
        let rarity = self.rarity();
        (Reverse(rarity.len()), rarity)
    }
}

fn rank_candidates(candidates: &mut [RankedCandidate]) {
    candidates.sort_by_cached_key(|candidate| (candidate.strength(), candidate.id.clone()));
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Holder {
    pub id: String,
    pub created_at: DateTime<Utc>,
    pub identities: Vec<Identity>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ScopeScan {
    pub scope_size: usize,
    pub holders: Vec<Holder>,
}

impl ScopeScan {
    pub fn carriers(&self) -> BTreeMap<Identity, usize> {
        let mut carriers = BTreeMap::new();
        for holder in &self.holders {
            for identity in &holder.identities {
                *carriers.entry(identity.clone()).or_insert(0) += 1;
            }
        }
        carriers
    }
}

pub fn scan_scope(
    storage: &Storage,
    scope: &str,
    wanted: &BTreeSet<Identity>,
) -> Result<ScopeScan, String> {
    let references_wanted = wanted.iter().any(|id| id.kind != IdentityKind::Tag);
    if !references_wanted
        && let Some(scan) = crate::strata_memory::read_store(storage, |store| {
            let mut candidate_ids: BTreeSet<String> = BTreeSet::new();
            for ident in wanted {
                for id in store.live_node_ids_with_tag(&ident.value) {
                    candidate_ids.insert(id);
                }
            }
            let mut holders = Vec::new();
            for id in candidate_ids {
                if let Some(rec) = store.node_record(&id)
                    && rec.scope == scope
                    && rec.is_live()
                    && rec.superseded_by.is_none()
                {
                    let identities: Vec<Identity> = extract_identities("", &rec.tags)
                        .into_iter()
                        .filter(|ident| wanted.contains(ident))
                        .collect();
                    if !identities.is_empty() {
                        let created_at = chrono::DateTime::from_timestamp_millis(rec.created_at_ms)
                            .unwrap_or_else(chrono::Utc::now);
                        holders.push(Holder {
                            id: rec.id.clone(),
                            created_at,
                            identities,
                        });
                    }
                }
            }
            holders.sort_by(|a, b| a.id.cmp(&b.id));
            ScopeScan {
                scope_size: store.node_count(),
                holders,
            }
        })
    {
        return Ok(scan);
    }
    let nodes = storage
        .get_all_nodes_in_scope(scope, i32::MAX, 0)
        .map_err(|err| format!("could not read scope '{scope}': {err}"))?;
    let mut scan = ScopeScan {
        scope_size: nodes.len(),
        holders: Vec::new(),
    };
    for node in nodes {
        let content = if references_wanted {
            node.content.as_str()
        } else {
            ""
        };
        let identities: Vec<Identity> = extract_identities(content, &node.tags)
            .into_iter()
            .filter(|id| wanted.contains(id))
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

    let joined: HashSet<(String, String)> = storage
        .get_connections_for_memory(memory_id)
        .map_err(|err| format!("auto-connect could not read {memory_id}'s edges: {err}"))?
        .into_iter()
        .filter_map(|edge| pair_key(&edge.source_id, &edge.target_id))
        .collect();

    let scan = scan_scope(storage, scope, &mine).map_err(|err| format!("auto-connect {err}"))?;
    let listed = scan.holders.iter().any(|h| h.id == memory_id);
    let scope_size = scan.scope_size + usize::from(!listed);
    let mut carriers: BTreeMap<Identity, usize> = mine.iter().map(|id| (id.clone(), 1)).collect();
    for other in scan.holders.iter().filter(|h| h.id != memory_id) {
        for identity in &other.identities {
            if let Some(count) = carriers.get_mut(identity) {
                *count += 1;
            }
        }
    }

    let open: Vec<&Holder> = scan
        .holders
        .iter()
        .filter(|h| pair_key(memory_id, &h.id).is_some_and(|key| !joined.contains(&key)))
        .collect();

    let plan = plan_edges(&mine, &carriers, &open, scope_size, MAX_AUTO_EDGES);
    report.skipped = plan.skipped;
    report.skipped_common_tags = report.skipped.iter().map(|s| s.tag.clone()).collect();
    let ranked = plan.ranked;
    report.candidates = ranked.len();
    report.not_linked = ranked.len().saturating_sub(MAX_AUTO_EDGES);

    let created_at: BTreeMap<&str, DateTime<Utc>> =
        open.iter().map(|h| (h.id.as_str(), h.created_at)).collect();
    let now = Utc::now();
    let mut shared_seen: BTreeSet<String> = BTreeSet::new();
    let mut edges: Vec<ConnectionRecord> = Vec::new();
    for candidate in ranked.into_iter().take(MAX_AUTO_EDGES) {
        let Some(&candidate_created) = created_at.get(candidate.id.as_str()) else {
            continue;
        };
        let shared: Vec<String> = candidate
            .shared
            .iter()
            .map(|(id, _)| id.to_string())
            .collect();
        let (source_id, target_id) = earlier_first(
            (memory_id, new_node.created_at),
            (candidate.id.as_str(), candidate_created),
        );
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

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct EdgePlan {
    pub ranked: Vec<RankedCandidate>,
    pub skipped: Vec<SkippedTag>,
}

fn plan_edges(
    mine: &BTreeSet<Identity>,
    carriers: &BTreeMap<Identity, usize>,
    open: &[&Holder],
    scope_size: usize,
    budget: usize,
) -> EdgePlan {
    let carried_by = |identity: &Identity| carriers.get(identity).copied().unwrap_or(0);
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
        let kept: BTreeSet<&str> = ranked.iter().take(budget).map(|c| c.id.as_str()).collect();
        let all_kept = |tag: &Identity| {
            carrying(tag)
                .iter()
                .all(|&pos| open.get(pos).is_some_and(|h| kept.contains(h.id.as_str())))
        };

        let split = in_play
            .iter()
            .copied()
            .filter(|id| id.kind == IdentityKind::Tag && !all_kept(id))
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

        let in_ranking: BTreeSet<&str> = ranked.iter().map(|c| c.id.as_str()).collect();
        let left = budget.saturating_sub(ranked.len());
        taken_out.sort_by(|a, b| {
            carried_by(a)
                .cmp(&carried_by(b))
                .then_with(|| a.value.cmp(&b.value))
        });
        let fits = taken_out.iter().position(|tag| {
            let mut added = 0usize;
            for &pos in carrying(tag) {
                let Some(holder) = open.get(pos) else {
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
        if let Some(pos) = fits {
            in_play.insert(taken_out.remove(pos));
            continue;
        }

        let kept: BTreeSet<String> = kept.into_iter().map(str::to_string).collect();
        break (ranked, kept);
    };

    let left = budget.saturating_sub(ranked.len());
    for tag in taken_out {
        let needed = carrying(tag)
            .iter()
            .filter(|&&pos| open.get(pos).is_some_and(|h| !kept.contains(h.id.as_str())))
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
