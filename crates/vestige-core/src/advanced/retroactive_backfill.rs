//! # Retroactive Salience Backfill
//!
//! Memory with hindsight. When a salient *failure* event lands (a bug, crash,
//! regression — the "aversive event"), this reaches **backward in time** and
//! promotes the quiet earlier memory that secretly caused it — the one a pure
//! semantic search will never surface because it isn't *similar* to the failure,
//! only *causally upstream* of it.
//!
//! ## Scientific basis
//!
//! Faithful port of Zaki, Cai et al. (2024), *Nature* 637:145-155, "Offline
//! ensemble co-reactivation links memories across days." Key findings ported:
//!
//! - A **neutral** memory formed earlier is retroactively promoted to important
//!   only when a **salient** event later co-reactivates the two ensembles
//!   offline. (Here: the dream/consolidation pass is the offline window.)
//! - **The asymmetry is backward-only**: "fear links retrospectively, but not
//!   prospectively." A failure promotes the *past* cause, never a future memory.
//!   This is also exactly correct for software: a root cause is always upstream
//!   in time. The biological directionality earns its keep, it is not decorative.
//! - Linking flows along the **overlap ensemble** — memories that share entities
//!   (same file, env var, service, symbol). That shared-entity edge is the join
//!   key the backward scan follows; semantic similarity is deliberately NOT a
//!   ranking signal IN EITHER DIRECTION (that is the whole point — RAG already
//!   covers similarity, and an inverted-similarity bonus would still make the
//!   ranking a function of the embedding space, i.e. vector search with the
//!   sign flipped). Similarity appears in the OUTPUT only, as the reported
//!   similarity_rank proving the cause is not what a vector search surfaces.
//!
//! Honesty note for callers: this is scoped to *failure → backward causal
//! backfill*, not a universal "all salience flows backward" law. The Cai paper
//! is an aversive→neutral paradigm; we mirror that scope intentionally.

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

// ============================================================================
// CONSTANTS
// ============================================================================

/// A memory must be at least this surprising (prediction error, 0..1) to count
/// as a salient "aversive event" that can trigger a backfill. Mirrors the gate's
/// own surprise scale. Manual triggers bypass this.
pub const DEFAULT_SALIENCE_THRESHOLD: f32 = 0.55;

/// How far back in time the backward reach scans, in days. The Cai paradigm
/// linked across ~2 days; software causes can be older, so we default wider.
pub const DEFAULT_LOOKBACK_DAYS: i64 = 30;

/// A candidate must share at least this many entities with the failure to be
/// considered causally upstream (1 shared file/env-var/service is enough).
pub const MIN_SHARED_ENTITIES: usize = 1;

/// How strongly to promote the backfilled cause: multiply its stability by this
/// (capped). v2.2.1 deliberately reduced the original 2.5 display factor to
/// this bounded write factor, shared by automatic and manual backfill paths.
pub const PROMOTION_STABILITY_FACTOR: f64 = 1.5;

/// The positive floor used when lowering salience. A backfill may make a prior
/// record quieter, but it must never erase the record or make its stability
/// non-positive.
pub const MIN_SALIENCE_STABILITY: f64 = 0.01;

/// Hard work and output limits for the every-save planner. The storage adapter
/// should normally pass a much smaller traversed set; these caps are the final
/// defense against a malformed or adversarial caller turning one save into an
/// unbounded scan or mutation flood.
pub const MAX_SALIENCE_CANDIDATES: usize = 500;
pub const MAX_SALIENCE_TAGS_PER_MEMORY: usize = 64;
pub const MAX_PLANNED_SALIENCE_CHANGES: usize = 16;
pub const MAX_SALIENCE_CONTENT_BYTES: usize = 64 * 1024;
const MAX_SALIENCE_VALUE_BYTES: usize = 512;

/// Typed identities admitted by the personal salience planner. Matching is
/// exact and case-sensitive: `person:Maya` and `person:maya` are different
/// identities. Free text never becomes an identity in this path.
const SALIENCE_IDENTITY_PREFIXES: &[&str] =
    &["person:", "place:", "food:", "file:", "service:", "symbol:"];

/// Attribute namespaces that can make an ordinary save salient without
/// pretending it is a software failure. They remain inert unless an older
/// candidate shares an admitted typed identity.
const PERSONAL_ATTRIBUTE_PREFIXES: &[&str] = &[
    "allergy:",
    "preference:",
    "health:",
    "condition:",
    "medication:",
    "diet:",
];

/// Bonus for candidates that ARE a change record (a commit) rather than a
/// description of one. Real histories are full of reports quoting the same
/// changelog line; when evidence is close, the change outranks the chatter.
/// Small on purpose: shared-entity evidence still dominates.
pub const CHANGE_RECORD_BONUS: f64 = 0.25;

// ============================================================================
// INPUT TYPES
// ============================================================================

/// The minimal view of a memory the backfill needs. Built from a KnowledgeNode
/// by the caller (keeps this module storage-agnostic + trivially testable).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackfillCandidate {
    pub id: String,
    pub content: String,
    /// Entities this memory mentions: files, env vars, services, symbols.
    pub entities: Vec<String>,
    /// Age in days relative to the failure event (older = larger). Negative or
    /// zero means it is NOT in the past relative to the failure → excluded.
    pub age_days_before_failure: f64,
    /// Current FSRS stability (we promote by boosting this).
    pub stability: f64,
    /// Set when this candidate stands in for an older record that was
    /// bitemporally superseded: the trail follows the supersession link to the
    /// current belief, dated by the superseded record (the fact's origin).
    #[serde(default)]
    pub via_supersession_of: Option<String>,
    /// True when this candidate is itself a change (a commit record), not a
    /// report about one. Wins ties against reports.
    #[serde(default)]
    pub is_change_record: bool,
}

/// The salient failure event that triggers the backward reach.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FailureEvent {
    pub id: String,
    pub content: String,
    pub entities: Vec<String>,
    /// The failure's tags — failure markers can live in a tag, so salience
    /// detection must see them too.
    #[serde(default)]
    pub tags: Vec<String>,
    /// Prediction error / surprise of this event (0..1).
    pub prediction_error: f32,
    /// True if a caller explicitly marked this salient (manual override path).
    pub manual: bool,
}

/// Storage-independent input to the personal salience planner. The caller is
/// responsible for supplying an already-bounded, already-walked candidate set;
/// this layer only validates chronology, exact identities and bounded changes.
/// `created_at_ms`, `stability`, and typed tags must come from one trusted store
/// snapshot rather than request JSON. Applying a returned change must compare
/// the stored value with `old_stability` atomically before writing.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SalienceMemory {
    pub id: String,
    pub content: String,
    pub tags: Vec<String>,
    pub created_at_ms: i64,
    pub stability: f64,
}

/// Whether a planned salience mutation raises or lowers an older memory.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SalienceDirection {
    Raise,
    Lower,
}

/// One reviewable, reversible salience mutation. Persistence layers can turn
/// this pure plan into a receipt containing the exact before/after values.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SalienceChange {
    pub memory_id: String,
    pub trigger_id: String,
    pub shared_entity: String,
    pub reason: String,
    pub old_stability: f64,
    pub new_stability: f64,
    pub direction: SalienceDirection,
}

/// Pull shared-entity join keys from content + tags (single source of truth used
/// by the MCP tool, CLI, and offline pass so they never diverge).
/// Does this token look like a real identifier -- an env var, a path, a
/// filename, a dotted symbol -- as opposed to an ordinary English word?
///
/// The backward reach joins a failure to its cause on SHARED ENTITIES. That only
/// works if an "entity" is something specific. Anything that admits common
/// vocabulary turns the causal join into "these two memories used the same
/// word", which is precisely what a vector search already does and what backfill
/// exists to complement. Public so `git_records` emits only tokens that pass
/// this same test (record entities are decided at write time, extracted at
/// query time — both sides must agree).
pub fn is_identifier_shaped(tok: &str) -> bool {
    identifier_tier(tok).is_some()
}

/// How much a shared name of this shape is worth as causal evidence. Tiers,
/// not booleans: a shared file path is strong evidence, a shared English word
/// is almost none (rarity weighting via IDF does the rest).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IdentifierTier {
    /// Dotted/slashed paths and file names: `events/local.py`, `pyvenv.cfg`.
    Path,
    /// Code-shaped names: UPPER_SNAKE env vars, lower_snake identifiers,
    /// camelCase normalized to snake_case: `API_TIMEOUT`, `is_abort_error`.
    Code,
    /// Bare semver-ish versions: `0.8.5`, `1.42`.
    Version,
    /// Bare English words >= 4 chars (`purge`). Cheapest tier: admitted so a
    /// named suspect is never invisible, but rarity weighting plus the 0.3
    /// multiplier keeps vocabulary from out-ranking real anchors.
    Word,
}

impl IdentifierTier {
    pub fn weight(self) -> f64 {
        match self {
            IdentifierTier::Path => 1.0,
            IdentifierTier::Code => 0.9,
            IdentifierTier::Version => 0.6,
            IdentifierTier::Word => 0.3,
        }
    }
}

/// True for `X.Y` / `X.Y.Z` with <=3 digit groups per segment.
fn is_version_token(tok: &str) -> bool {
    let segs: Vec<&str> = tok.split('.').collect();
    segs.len() >= 2
        && segs.len() <= 3
        && segs
            .iter()
            .all(|g| !g.is_empty() && g.len() <= 3 && g.chars().all(|c| c.is_ascii_digit()))
}

/// camelCase / PascalCase with a real case transition, ascii-alphabetic only.
fn is_camel_token(tok: &str) -> bool {
    tok.chars().all(|c| c.is_ascii_alphabetic())
        && tok.chars().any(|c| c.is_ascii_lowercase())
        && tok.chars().any(|c| c.is_ascii_uppercase())
        && tok
            .chars()
            .zip(tok.chars().skip(1))
            .any(|(a, b)| a.is_ascii_lowercase() && b.is_ascii_uppercase())
}

/// camelCase -> snake_case so `isAbortError` joins `is_abort_error`.
fn camel_to_snake(tok: &str) -> String {
    let mut out = String::with_capacity(tok.len() + 4);
    for (i, c) in tok.chars().enumerate() {
        if c.is_ascii_uppercase() {
            if i > 0 {
                out.push('_');
            }
            out.push(c.to_ascii_lowercase());
        } else {
            out.push(c);
        }
    }
    out
}

pub fn identifier_tier(tok: &str) -> Option<IdentifierTier> {
    if tok.len() < 3 {
        return None;
    }
    if !tok.contains('/') && is_version_token(tok) {
        return Some(IdentifierTier::Version);
    }
    if tok.contains('/') || tok.contains('.') {
        let segs: Vec<&str> = tok.split(['/', '.']).filter(|x| !x.is_empty()).collect();
        let is_path = segs.len() >= 2
            && segs.iter().any(|x| x.len() >= 3)
            && tok.chars().any(|c| c.is_ascii_alphabetic());
        return if is_path {
            Some(IdentifierTier::Path)
        } else {
            None
        };
    }
    // UPPER_SNAKE env var: underscore REQUIRED so emphasis (VERIFIED, SHIPPED)
    // is not harvested as an env var.
    let is_env = tok.contains('_')
        && tok
            .chars()
            .all(|c| c.is_ascii_uppercase() || c == '_' || c.is_ascii_digit())
        && tok.chars().any(|c| c.is_ascii_uppercase());
    if is_env {
        return Some(IdentifierTier::Code);
    }
    let is_snake = tok.contains('_')
        && tok
            .chars()
            .all(|c| c.is_ascii_lowercase() || c == '_' || c.is_ascii_digit())
        && tok.chars().any(|c| c.is_ascii_lowercase());
    if is_snake {
        return Some(IdentifierTier::Code);
    }
    if is_camel_token(tok) {
        return Some(IdentifierTier::Code);
    }
    if tok.chars().all(|c| c.is_ascii_alphabetic()) && tok.len() >= 4 {
        return Some(IdentifierTier::Word);
    }
    None
}

/// Tier of an already-normalized (lowercased, snake) entity string.
pub fn normalized_tier(entity: &str) -> IdentifierTier {
    if entity.contains('/') {
        return IdentifierTier::Path;
    }
    if is_version_token(entity) {
        return IdentifierTier::Version;
    }
    if entity.contains('.') {
        return IdentifierTier::Path;
    }
    if entity.contains('_') {
        return IdentifierTier::Code;
    }
    IdentifierTier::Word
}

pub fn extract_entities(content: &str, tags: &[String]) -> Vec<String> {
    use std::collections::HashSet;
    // Tags are NOT trusted verbatim. Ingest guidance encourages a topical tag on
    // every save, so tags are overwhelmingly broad vocabulary ("vestige",
    // "bug", "verified"). Inserting them raw made every memory sharing a topic a
    // "causal" match. Run them through the same shape test as content tokens.
    // Shape-test the tag AS WRITTEN, then lowercase for storage. Testing the
    // lowercased form would reject every uppercase env var (is_env requires an
    // ASCII uppercase char), which is the most valuable join key there is.
    let mut set: HashSet<String> = tags
        .iter()
        .map(|t| t.trim())
        .filter(|t| is_identifier_shaped(t))
        .map(|t| {
            if is_camel_token(t) {
                camel_to_snake(t)
            } else {
                t.to_lowercase()
            }
        })
        .collect();
    for raw in content
        .split(|c: char| !(c.is_alphanumeric() || c == '_' || c == '.' || c == '/' || c == '-'))
    {
        let tok = raw.trim_matches(|c: char| c == '.' || c == '/' || c == '-');
        if is_identifier_shaped(tok) {
            set.insert(if is_camel_token(tok) {
                camel_to_snake(tok)
            } else {
                tok.to_lowercase()
            });
        }
    }
    set.into_iter().collect()
}

/// Does this memory carry a recorded failure label?
///
/// Failure is recorded structure, not a vocabulary guess: the writer tags the
/// memory `failure` (case-insensitive, or a namespaced `failure:<detail>` tag).
/// Content words are never scanned, so a quiet cause that happens to say
/// "timeout" or "error" is not misread as the failure itself. Callers that hold
/// a full node also honour `node_type == "failure"` and recorded
/// `corrects`/`supersedes`/`closes` links.
pub fn looks_like_failure(_content: &str, tags: &[String]) -> bool {
    tags.iter().any(|t| {
        let t = t.trim();
        t.eq_ignore_ascii_case("failure")
            || t.get(..8)
                .is_some_and(|p| p.eq_ignore_ascii_case("failure:"))
    })
}

impl FailureEvent {
    /// Auto-detection: is this memory a salient "aversive event"? True when it
    /// is sufficiently surprising AND carries a failure marker — or when a caller
    /// manually flagged it. (The "both" trigger: auto-detect + manual override.)
    pub fn is_salient(&self, salience_threshold: f32) -> bool {
        if self.manual {
            return true;
        }
        if self.prediction_error < salience_threshold {
            return false;
        }
        looks_like_failure(&self.content, &self.tags)
    }
}

fn typed_tag_value<'a>(tag: &'a str, prefix: &str) -> Option<&'a str> {
    let value = tag.strip_prefix(prefix)?;
    (!value.is_empty()
        && value.len() <= MAX_SALIENCE_VALUE_BYTES
        && value == value.trim()
        && !value.chars().any(char::is_control))
    .then_some(value)
}

fn is_bounded_value(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= MAX_SALIENCE_VALUE_BYTES
        && value == value.trim()
        && !value.chars().any(char::is_control)
}

fn is_salience_identity(tag: &str) -> bool {
    SALIENCE_IDENTITY_PREFIXES
        .iter()
        .any(|prefix| typed_tag_value(tag, prefix).is_some())
}

fn parse_preference(tag: &str) -> Option<(&str, &str)> {
    let value = typed_tag_value(tag, "preference:")?;
    let (key, selected) = value.split_once('=')?;
    if key.is_empty() || selected.is_empty() || key != key.trim() || selected != selected.trim() {
        return None;
    }
    Some((key, selected))
}

fn is_personal_attribute(tag: &str) -> bool {
    PERSONAL_ATTRIBUTE_PREFIXES.iter().any(|prefix| {
        if *prefix == "preference:" {
            parse_preference(tag).is_some()
        } else {
            typed_tag_value(tag, prefix).is_some()
        }
    })
}

fn is_health_attribute(tag: &str) -> bool {
    ["allergy:", "health:", "condition:", "medication:"]
        .iter()
        .any(|prefix| typed_tag_value(tag, prefix).is_some())
}

/// Cheap eligibility check for an every-save caller, before a store scan.
pub fn has_salient_personal_attribute(tags: &[String]) -> bool {
    tags.iter().any(|tag| is_personal_attribute(tag))
}

/// Preserve only metadata this planner interprets. Generic project/topic tags
/// do not consume its per-memory entity budget or become relevance evidence.
pub fn salience_metadata_tags(tags: &[String]) -> Vec<String> {
    tags.iter()
        .filter(|tag| {
            is_salience_identity(tag)
                || is_personal_attribute(tag)
                || typed_tag_value(tag, "contradicts:").is_some()
                || typed_tag_value(tag, "supersedes:").is_some()
        })
        .cloned()
        .collect()
}

fn shared_salience_identities(trigger: &SalienceMemory, candidate: &SalienceMemory) -> Vec<String> {
    let candidate_identities: HashSet<&str> = candidate
        .tags
        .iter()
        .map(String::as_str)
        .filter(|tag| is_salience_identity(tag))
        .collect();
    let mut shared: Vec<String> = trigger
        .tags
        .iter()
        .map(String::as_str)
        .filter(|tag| is_salience_identity(tag) && candidate_identities.contains(tag))
        .map(str::to_owned)
        .collect();
    shared.sort_unstable();
    shared.dedup();
    shared
}

fn explicit_relation(trigger: &SalienceMemory, candidate_id: &str) -> Option<&'static str> {
    if trigger
        .tags
        .iter()
        .any(|tag| typed_tag_value(tag, "contradicts:") == Some(candidate_id))
    {
        return Some("contradicts");
    }
    trigger
        .tags
        .iter()
        .any(|tag| typed_tag_value(tag, "supersedes:") == Some(candidate_id))
        .then_some("supersedes")
}

fn conflicting_preference<'a>(
    trigger: &'a SalienceMemory,
    candidate: &'a SalienceMemory,
) -> Option<(&'a str, &'a str, &'a str)> {
    for trigger_tag in &trigger.tags {
        let Some((trigger_key, trigger_value)) = parse_preference(trigger_tag) else {
            continue;
        };
        for candidate_tag in &candidate.tags {
            let Some((candidate_key, candidate_value)) = parse_preference(candidate_tag) else {
                continue;
            };
            if trigger_key == candidate_key && trigger_value != candidate_value {
                return Some((trigger_key, candidate_value, trigger_value));
            }
        }
    }
    None
}

fn has_ambiguous_preferences(memory: &SalienceMemory) -> bool {
    let mut preferences: HashMap<&str, &str> = HashMap::new();
    for tag in &memory.tags {
        let Some((key, value)) = parse_preference(tag) else {
            continue;
        };
        if matches!(
            preferences.insert(key, value),
            Some(previous) if previous != value
        ) {
            return true;
        }
    }
    false
}

fn attributes_are_unchanged(trigger: &SalienceMemory, candidate: &SalienceMemory) -> bool {
    let trigger_attributes: Vec<&str> = trigger
        .tags
        .iter()
        .map(String::as_str)
        .filter(|tag| is_personal_attribute(tag))
        .collect();
    !trigger_attributes.is_empty()
        && trigger_attributes.iter().all(|tag| {
            candidate
                .tags
                .iter()
                .any(|candidate_tag| candidate_tag == tag)
        })
}

fn raised_stability(stability: f64) -> f64 {
    (stability * PROMOTION_STABILITY_FACTOR).min(stability + 365.0)
}

fn lowered_stability(stability: f64) -> f64 {
    if stability <= MIN_SALIENCE_STABILITY {
        return stability;
    }
    (stability / PROMOTION_STABILITY_FACTOR)
        .max(stability - 365.0)
        .max(MIN_SALIENCE_STABILITY)
        .min(stability)
}

fn personal_health_reason(candidate: &SalienceMemory, shared_person: &str) -> String {
    let person = typed_tag_value(shared_person, "person:").unwrap_or(shared_person);
    let place = candidate
        .tags
        .iter()
        .find_map(|tag| typed_tag_value(tag, "place:"));
    let content: String = candidate
        .content
        .chars()
        .take(512)
        .flat_map(char::to_lowercase)
        .collect();
    let describes_reaction = content.contains("felt off after")
        && !content.contains("never felt off")
        && !content.contains("not felt off");

    if let Some(place) = place.filter(|_| describes_reaction) {
        return format!(
            "A new health fact about {person} makes the earlier bad reaction after {place} relevant. The exact shared identity is {shared_person}; this does not imply anything about ingredients at {place} or prove what caused the reaction."
        );
    }

    format!(
        "A new health fact about {person} makes this older memory about the same person relevant. The exact shared identity is {shared_person}; shared identity supports relevance, not causation."
    )
}

/// Plan bounded, reversible salience changes for a new save.
///
/// The caller supplies older candidate records already selected by a bounded
/// traversal. This function performs no storage reads, text search, embeddings
/// or graph walk. It accepts only exact, case-sensitive typed identity tags and
/// independently enforces backward-only chronology. `manual` bypasses the
/// automatic trigger test, but never the identity or chronology requirements.
/// The adapter must derive tags from the same trusted store scope as the
/// timestamps and stability values; raw request tags are not provenance.
///
/// Automatic triggers are explicit personal attributes such as
/// `allergy:peanut` or `preference:cuisine=Thai`. Software-failure auto-fire
/// on the recovered legacy engine uses [`FailureEvent::is_salient`]. A Strata
/// caller can pass `manual=true` for a recorded coding failure recognized by
/// `looks_like_failure`; it must still supply explicit identities. A personal attribute may link only through
/// exactly one `person:` identity, which prevents a shared venue from
/// transferring one person's health fact to another person. On the reviewed
/// manual path, exact `contradicts:<memory-id>` and
/// `supersedes:<memory-id>` tags can lower a named older record. An explicit
/// conflicting preference for the same person and preference key can lower on
/// either path.
pub fn plan_salience(
    trigger: &SalienceMemory,
    candidates: &[SalienceMemory],
    manual: bool,
) -> Vec<SalienceChange> {
    if !is_bounded_value(&trigger.id)
        || trigger.content.len() > MAX_SALIENCE_CONTENT_BYTES
        || trigger.tags.len() > MAX_SALIENCE_TAGS_PER_MEMORY
        || trigger
            .tags
            .iter()
            .any(|tag| tag.len() > MAX_SALIENCE_VALUE_BYTES)
        || candidates.len() > MAX_SALIENCE_CANDIDATES
        || has_ambiguous_preferences(trigger)
    {
        return Vec::new();
    }
    let has_personal_attribute = trigger.tags.iter().any(|tag| is_personal_attribute(tag));
    if !manual && !has_personal_attribute {
        return Vec::new();
    }

    let trigger_people: HashSet<&str> = trigger
        .tags
        .iter()
        .filter_map(|tag| typed_tag_value(tag, "person:"))
        .collect();
    if has_personal_attribute && trigger_people.len() != 1 {
        return Vec::new();
    }
    let requires_shared_person = !trigger_people.is_empty();
    let health_trigger = trigger.tags.iter().any(|tag| is_health_attribute(tag));
    let mut candidate_ids = HashSet::new();
    if candidates.iter().any(|candidate| {
        !is_bounded_value(&candidate.id)
            || !candidate_ids.insert(candidate.id.as_str())
            || candidate.tags.len() > MAX_SALIENCE_TAGS_PER_MEMORY
            || candidate
                .tags
                .iter()
                .any(|tag| tag.len() > MAX_SALIENCE_VALUE_BYTES)
            || !candidate.stability.is_finite()
            || candidate.stability <= 0.0
            || has_ambiguous_preferences(candidate)
    }) {
        return Vec::new();
    }

    let mut changes: Vec<SalienceChange> = candidates
        .iter()
        .filter_map(|candidate| {
            if candidate.id == trigger.id
                || candidate.created_at_ms >= trigger.created_at_ms
            {
                return None;
            }

            let shared = shared_salience_identities(trigger, candidate);
            if shared.is_empty() {
                return None;
            }
            let shared_person = shared
                .iter()
                .find(|identity| identity.starts_with("person:"));
            if requires_shared_person && shared_person.is_none() {
                return None;
            }

            let relation = manual
                .then(|| explicit_relation(trigger, &candidate.id))
                .flatten();
            let preference_conflict = shared_person
                .is_some()
                .then(|| conflicting_preference(trigger, candidate))
                .flatten();
            if relation.is_none()
                && preference_conflict.is_none()
                && attributes_are_unchanged(trigger, candidate)
            {
                return None;
            }

            let (direction, new_stability, reason, shared_entity) =
                if let Some(relation) = relation {
                    let shared_entity = shared_person
                        .cloned()
                        .or_else(|| shared.first().cloned())
                        .unwrap_or_default();
                    (
                        SalienceDirection::Lower,
                        lowered_stability(candidate.stability),
                        format!(
                            "The trigger explicitly {relation} this older memory and shares the exact identity {shared_entity}; lower its salience while preserving the record."
                        ),
                        shared_entity,
                    )
                } else if let Some((key, previous, current)) = preference_conflict {
                    let shared_entity = shared_person
                        .cloned()
                        .or_else(|| shared.first().cloned())
                        .unwrap_or_default();
                    let person = typed_tag_value(&shared_entity, "person:")
                        .unwrap_or(shared_entity.as_str());
                    (
                        SalienceDirection::Lower,
                        lowered_stability(candidate.stability),
                        format!(
                            "A newer explicit preference for {person} changes {key} from {previous} to {current}; lower the older preference without deleting it."
                        ),
                        shared_entity,
                    )
                } else {
                    let shared_entity = shared_person
                        .cloned()
                        .or_else(|| shared.first().cloned())
                        .unwrap_or_default();
                    let reason = if health_trigger {
                        personal_health_reason(candidate, &shared_entity)
                    } else {
                        format!(
                            "The newer trigger shares the exact identity {shared_entity} with this older memory. Shared identity supports relevance, not causation."
                        )
                    };
                    (
                        SalienceDirection::Raise,
                        raised_stability(candidate.stability),
                        reason,
                        shared_entity,
                    )
                };

            if (new_stability - candidate.stability).abs() <= f64::EPSILON {
                return None;
            }

            Some(SalienceChange {
                memory_id: candidate.id.clone(),
                trigger_id: trigger.id.clone(),
                shared_entity,
                reason,
                old_stability: candidate.stability,
                new_stability,
                direction,
            })
        })
        .collect();
    changes.sort_by(|left, right| left.memory_id.cmp(&right.memory_id));
    changes.truncate(MAX_PLANNED_SALIENCE_CHANGES);
    changes
}

// ============================================================================
// OUTPUT TYPES
// ============================================================================

/// One promoted memory: a quiet earlier cause the failure reached back to.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BackfilledCause {
    pub memory_id: String,
    /// The entities it shares with the failure (the causal join).
    pub shared_entities: Vec<String>,
    /// Days before the failure this memory was formed.
    pub age_days: f64,
    /// Backfill score (higher = stronger candidate cause).
    pub score: f64,
    /// New stability after promotion (= old * factor, capped).
    pub promoted_stability: f64,
    /// Whether the surfaced cause is itself a change record (a commit).
    #[serde(default)]
    pub is_change_record: bool,
    /// Human-readable why.
    pub reason: String,
}

/// One high-ranked record that was rejected, with the rule that excluded it
/// ("why not X?"). Ranked by how many failure entities it shares, so the
/// reported rejections are the ones a skeptic would name.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RejectedCandidate {
    pub memory_id: String,
    pub reason: String,
    /// Shared-entity count at rejection time (0 for no-entity rejections).
    #[serde(default)]
    pub shared_entities: usize,
    /// Age in days vs the failure (negative = newer); 0 for caller exclusions.
    #[serde(default)]
    pub age_days: f64,
}

/// Reported when the trail stops short: which entities nothing in the window
/// shares, and what record would close the chain.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BackfillGap {
    /// Failure entities no in-window candidate carries (empty when matches
    /// existed but were all excluded — see [`BackfillResult::rejected`]).
    pub missing_entities: Vec<String>,
    pub note: String,
}

/// A candidate the caller excluded before the reach (e.g. a commit outside the
/// mapped version range), carried into why-not output.
#[derive(Debug, Clone)]
pub struct ExcludedCandidate {
    pub candidate: BackfillCandidate,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackfillResult {
    pub triggered: bool,
    pub failure_id: String,
    pub causes: Vec<BackfilledCause>,
    /// Strongest rejected records, for "why not X?" questions.
    #[serde(default)]
    pub rejected: Vec<RejectedCandidate>,
    /// Set when the trail broke and nothing was surfaced.
    #[serde(default)]
    pub gap: Option<BackfillGap>,
    pub scanned: usize,
}

// ============================================================================
// THE BACKFILL
// ============================================================================

#[derive(Debug, Clone)]
pub struct RetroactiveBackfill {
    pub salience_threshold: f32,
    pub lookback_days: i64,
    pub min_shared_entities: usize,
    pub max_causes: usize,
    /// How many rejected records to report for why-not questions.
    pub max_rejections: usize,
}

impl Default for RetroactiveBackfill {
    fn default() -> Self {
        Self {
            salience_threshold: DEFAULT_SALIENCE_THRESHOLD,
            lookback_days: DEFAULT_LOOKBACK_DAYS,
            min_shared_entities: MIN_SHARED_ENTITIES,
            max_causes: 3,
            max_rejections: 3,
        }
    }
}

impl RetroactiveBackfill {
    pub fn new() -> Self {
        Self::default()
    }

    /// Run the backward reach. Given a (possibly salient) failure and the pool of
    /// earlier candidate memories, return which past memories to promote and why.
    ///
    /// Backward-only by construction: candidates with `age_days_before_failure`
    /// <= 0 (i.e. concurrent or future) are never considered.
    pub fn run(&self, failure: &FailureEvent, candidates: &[BackfillCandidate]) -> BackfillResult {
        self.run_trail(failure, candidates, &[])
    }

    /// Like [`run`], plus: reports the strongest REJECTED records with the rule
    /// that excluded each (why-not-X), and — when nothing surfaces — where the
    /// trail broke and what record would close it (gap report). `excluded`
    /// carries caller-side exclusions (e.g. a commit outside the mapped version
    /// range) so they appear in the same why-not output.
    pub fn run_trail(
        &self,
        failure: &FailureEvent,
        candidates: &[BackfillCandidate],
        excluded: &[ExcludedCandidate],
    ) -> BackfillResult {
        if !failure.is_salient(self.salience_threshold) {
            return BackfillResult {
                triggered: false,
                failure_id: failure.id.clone(),
                causes: vec![],
                rejected: vec![],
                gap: None,
                scanned: 0,
            };
        }

        let failure_entities: HashSet<&str> = failure.entities.iter().map(String::as_str).collect();
        let lookback_days_f64 = f64::from(
            i32::try_from(self.lookback_days.clamp(0, i64::from(i32::MAX))).unwrap_or(i32::MAX),
        );

        // Inverse document frequency over the IN-WINDOW pool: an entity that
        // nearly every record carries (issue-template paths, the product's own
        // package name) is boilerplate, not a clue. Replaces the raw shared
        // count, which let two boilerplate matches outrank one real one.
        // In-window only: post-failure records are excluded from the reach, so
        // they must not inflate df either — a hot file churned on both sides of
        // the failure would otherwise deflate the very cause being ranked.
        let in_window: Vec<&BackfillCandidate> = candidates
            .iter()
            .filter(|c| {
                c.age_days_before_failure > 0.0 && c.age_days_before_failure <= lookback_days_f64
            })
            .collect();
        let n = in_window.len();
        let mut df: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
        for c in &in_window {
            for e in &c.entities {
                *df.entry(e.as_str()).or_default() += 1;
            }
        }
        // probabilistic IDF * shape tier: a name every in-window record
        // carries weighs ~0, a rare one weighs ln((1+n)/2); a shared file path
        // is worth ~3x a shared English word before rarity is even considered.
        let idf = |e: &str| -> f64 {
            let d = f64::from(u32::try_from(df.get(e).copied().unwrap_or(0)).unwrap_or(u32::MAX));
            let n_f = f64::from(u32::try_from(n).unwrap_or(u32::MAX));
            ((1.0 + n_f) / (1.0 + d)).ln().max(0.0) * normalized_tier(e).weight()
        };

        let mut rejected: Vec<RejectedCandidate> = Vec::new();
        let note_supersession = |c: &BackfillCandidate, reason: String| -> String {
            match &c.via_supersession_of {
                Some(orig) => format!("{reason} Trail followed the supersession of {orig}."),
                None => reason,
            }
        };

        let mut scored: Vec<BackfilledCause> = candidates
            .iter()
            .filter_map(|c| {
                let shared: Vec<String> = c
                    .entities
                    .iter()
                    .filter(|e| failure_entities.contains(e.as_str()))
                    .cloned()
                    .collect();
                let shared_n = shared.len();
                // rejection bookkeeping: keep the rule that excluded the record
                if c.age_days_before_failure <= 0.0 {
                    rejected.push(RejectedCandidate {
                        memory_id: c.id.clone(),
                        reason: "record is newer than the failure".into(),
                        shared_entities: shared_n,
                        age_days: c.age_days_before_failure,
                    });
                    return None;
                }
                if c.age_days_before_failure > lookback_days_f64 {
                    rejected.push(RejectedCandidate {
                        memory_id: c.id.clone(),
                        reason: format!("outside the {}d lookback window", self.lookback_days),
                        shared_entities: shared_n,
                        age_days: c.age_days_before_failure,
                    });
                    return None;
                }
                if shared_n < self.min_shared_entities {
                    rejected.push(RejectedCandidate {
                        memory_id: c.id.clone(),
                        reason: "shares no entity with the failure".into(),
                        shared_entities: shared_n,
                        age_days: c.age_days_before_failure,
                    });
                    return None;
                }
                let score = self.score(c, &shared, &idf);
                let promoted = (c.stability * PROMOTION_STABILITY_FACTOR).min(c.stability + 365.0);
                let reason = note_supersession(
                    c,
                    format!(
                        "Reached back {:.1}d to a quiet memory sharing {} entit{} ({}) with the failure; \
                         Shared entities support an association, not proof of cause.",
                        c.age_days_before_failure,
                        shared_n,
                        if shared_n == 1 { "y" } else { "ies" },
                        shared.join(", "),
                    ),
                );
                Some(BackfilledCause {
                    memory_id: c.id.clone(),
                    shared_entities: shared,
                    age_days: c.age_days_before_failure,
                    score,
                    promoted_stability: promoted,
                    is_change_record: c.is_change_record,
                    reason,
                })
            })
            .collect();

        for ex in excluded {
            let shared_n = ex
                .candidate
                .entities
                .iter()
                .filter(|e| failure_entities.contains(e.as_str()))
                .count();
            rejected.push(RejectedCandidate {
                memory_id: ex.candidate.id.clone(),
                reason: ex.reason.clone(),
                shared_entities: shared_n,
                age_days: 0.0,
            });
        }

        scored.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                // near-ties: the change, not the newest report about it
                .then(b.is_change_record.cmp(&a.is_change_record))
                .then(
                    a.age_days
                        .partial_cmp(&b.age_days)
                        .unwrap_or(std::cmp::Ordering::Equal),
                )
        });
        scored.truncate(self.max_causes);

        // strongest rejections first: most shared entities, then most recent
        rejected.sort_by(|a, b| {
            b.shared_entities.cmp(&a.shared_entities).then(
                a.age_days
                    .partial_cmp(&b.age_days)
                    .unwrap_or(std::cmp::Ordering::Equal),
            )
        });
        rejected.truncate(self.max_rejections);

        // gap report: the trail broke — name the missing link
        let gap = if scored.is_empty() {
            let matched_but_excluded = rejected
                .iter()
                .filter(|r| r.shared_entities >= self.min_shared_entities)
                .count();
            if matched_but_excluded > 0 {
                Some(BackfillGap {
                    missing_entities: vec![],
                    note: format!(
                        "{matched_but_excluded} record(s) share entities with the failure but were all excluded — see rejected. Widen the window/range or ingest the missing link records."
                    ),
                })
            } else {
                let window_entities: HashSet<&str> = candidates
                    .iter()
                    .filter(|c| {
                        c.age_days_before_failure > 0.0
                            && c.age_days_before_failure <= lookback_days_f64
                    })
                    .flat_map(|c| c.entities.iter().map(String::as_str))
                    .collect();
                let missing: Vec<String> = failure
                    .entities
                    .iter()
                    .filter(|e| !window_entities.contains(e.as_str()))
                    .cloned()
                    .collect();
                let shown = missing
                    .iter()
                    .take(5)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(", ");
                Some(BackfillGap {
                    missing_entities: missing,
                    note: format!(
                        "No record within {}d shares any of the failure's entities ({}). A commit or note touching one of those inside the window would close this trail.",
                        self.lookback_days,
                        if shown.is_empty() {
                            "(the failure names no entities)"
                        } else {
                            &shown
                        }
                    ),
                })
            }
        } else {
            None
        };

        BackfillResult {
            triggered: true,
            failure_id: failure.id.clone(),
            causes: scored,
            rejected,
            gap,
            scanned: candidates.len(),
        }
    }

    /// Score a candidate cause. Purely STRUCTURAL: IDF-weighted shared entities
    /// (boilerplate names count for almost nothing, rare identifiers a lot), a
    /// weak recency term, and the change-record bonus. Embedding similarity is
    /// NOT an input — not to pull lookalikes in, and not to push them away: a
    /// dissimilarity bonus would make this vector search with the sign flipped.
    fn score(&self, c: &BackfillCandidate, shared: &[String], idf: &impl Fn(&str) -> f64) -> f64 {
        let entity_term: f64 = shared.iter().map(|e| idf(e)).sum();
        let lookback_days_f64 = f64::from(
            i32::try_from(self.lookback_days.clamp(0, i64::from(i32::MAX))).unwrap_or(i32::MAX),
        );
        // gentle recency-in-the-past: 1.0 at the failure, fading with age
        let recency_term = 0.3 * (1.0 / (1.0 + c.age_days_before_failure / lookback_days_f64));
        let change_term = if c.is_change_record {
            CHANGE_RECORD_BONUS
        } else {
            0.0
        };
        entity_term + recency_term + change_term
    }
}

// ============================================================================
// TESTS — the receipt: plant a cause, inject a failure, assert backfill finds
// the cause that a similarity search ranks near the bottom.
// ============================================================================
