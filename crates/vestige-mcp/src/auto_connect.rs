//! Ingest-time exact-identity `touched` edge auto-connection (shared with `vestige connect`).

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fmt;

use chrono::{DateTime, Utc};
use vestige_core::ConnectionRecord;
use vestige_core::storage::Storage;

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
    let nodes = storage
        .get_all_nodes_in_scope(scope, i32::MAX, 0)
        .map_err(|err| format!("could not read scope '{scope}': {err}"))?;
    let mut scan = ScopeScan {
        scope_size: nodes.len(),
        holders: Vec::new(),
    };
    let references_wanted = wanted.iter().any(|id| id.kind != IdentityKind::Tag);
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
                .filter(|id| in_play.contains(id))
                .map(|id| (id.clone(), carriers.get(id).copied().unwrap_or(0)))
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

fn pair_key(left: &str, right: &str) -> Option<(String, String)> {
    (left != right).then(|| {
        if left < right {
            (left.to_string(), right.to_string())
        } else {
            (right.to_string(), left.to_string())
        }
    })
}

fn earlier_first(left: (&str, DateTime<Utc>), right: (&str, DateTime<Utc>)) -> (String, String) {
    if left.1.cmp(&right.1).then_with(|| left.0.cmp(right.0)) == std::cmp::Ordering::Less {
        (left.0.to_string(), right.0.to_string())
    } else {
        (right.0.to_string(), left.0.to_string())
    }
}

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

pub fn joining_identities(
    left: &BTreeSet<Identity>,
    right: &BTreeSet<Identity>,
    common_tags: &BTreeMap<String, usize>,
) -> Vec<Identity> {
    left.intersection(right)
        .filter(|id| id.kind != IdentityKind::Tag || !common_tags.contains_key(&id.value))
        .cloned()
        .collect()
}

pub fn distinct_values(identities: &[Identity]) -> usize {
    identities
        .iter()
        .map(|id| id.value.as_str())
        .collect::<BTreeSet<_>>()
        .len()
}

pub fn extract_identities(content: &str, tags: &[String]) -> Vec<Identity> {
    let mut identities: BTreeSet<Identity> = BTreeSet::new();
    for tag in tags {
        if tag.is_empty() || tag == "has:research-why" || tag == "has:decision-why" {
            continue;
        }
        identities.insert(Identity::new(IdentityKind::Tag, tag.clone()));
        identities.extend(classify_token(tag));
    }
    let mut previous: Option<&str> = None;
    for token in content.split_whitespace() {
        let found = classify_token(token);
        if previous.is_some_and(names_a_session) {
            identities.extend(
                found
                    .into_iter()
                    .filter(|id| id.kind != IdentityKind::Commit),
            );
        } else {
            identities.extend(found);
        }
        previous = Some(token);
    }
    identities.into_iter().collect()
}

fn names_a_session(token: &str) -> bool {
    let word = token
        .trim_start_matches(['"', '\'', '`', '(', '[', '{', '<'])
        .trim_end_matches([':', '=', ',']);
    ["session", "session_id", "session-id", "sessionid"]
        .iter()
        .any(|name| word.eq_ignore_ascii_case(name))
}

fn may_be_identity(raw: &str) -> bool {
    let bytes = raw.as_bytes();
    bytes.iter().any(|b| matches!(b, b'.' | b'#' | b':'))
        || bytes.iter().filter(|b| b.is_ascii_hexdigit()).count() >= 7
}

fn classify_token(raw: &str) -> Vec<Identity> {
    if !may_be_identity(raw) {
        return Vec::new();
    }
    let token = raw
        .trim_start_matches(['"', '\'', '`', '(', '[', '{', '<'])
        .trim_end_matches([
            '"', '\'', '`', ')', ']', '}', '>', ',', ';', '!', '?', '.', ':',
        ]);
    if token.is_empty() {
        return Vec::new();
    }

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

fn github_issue_from_url(rest: &str) -> Option<String> {
    let rest = rest.strip_prefix("github.com/")?;
    let mut parts = rest.splitn(4, '/');
    let (owner, repo, kind, tail) = (parts.next()?, parts.next()?, parts.next()?, parts.next()?);
    if !is_github_owner(owner) || !is_github_repo(repo) || !matches!(kind, "issues" | "pull") {
        return None;
    }
    let digits = tail
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(tail.len());
    let (number, after) = tail.split_at(digits);
    (!number.is_empty() && (after.is_empty() || after.starts_with(['/', '#', '?'])))
        .then(|| format!("{owner}/{repo}#{number}"))
}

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

fn is_file_path(token: &str) -> bool {
    if token.is_empty()
        || !token.bytes().all(|b| {
            b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'/' | b'+' | b'@' | b'~' | b'-')
        })
    {
        return false;
    }
    let has_separator = token.contains('/');
    let mut segments = token.split('/');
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

fn is_version_shaped(stem: &str) -> bool {
    let digits = stem.strip_prefix(['v', 'V']).unwrap_or(stem);
    !digits.is_empty()
        && digits
            .split('.')
            .all(|part| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()))
}
