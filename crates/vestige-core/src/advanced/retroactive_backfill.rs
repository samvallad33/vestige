//! Retroactive salience backfill — backward-only causal and typed-identity salience promotion.

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};

pub const DEFAULT_SALIENCE_THRESHOLD: f32 = 0.55;
pub const DEFAULT_LOOKBACK_DAYS: i64 = 30;
pub const MIN_SHARED_ENTITIES: usize = 1;
pub const PROMOTION_STABILITY_FACTOR: f64 = 1.5;
pub const MIN_SALIENCE_STABILITY: f64 = 0.01;
pub const MAX_SALIENCE_CANDIDATES: usize = 500;
pub const MAX_SALIENCE_TAGS_PER_MEMORY: usize = 64;
pub const MAX_PLANNED_SALIENCE_CHANGES: usize = 16;
pub const MAX_SALIENCE_CONTENT_BYTES: usize = 64 * 1024;
const MAX_SALIENCE_VALUE_BYTES: usize = 512;

const SALIENCE_IDENTITY_PREFIXES: &[&str] =
    &["person:", "place:", "food:", "file:", "service:", "symbol:"];

const PERSONAL_ATTRIBUTE_PREFIXES: &[&str] = &[
    "allergy:",
    "preference:",
    "health:",
    "condition:",
    "medication:",
    "diet:",
];

pub const CHANGE_RECORD_BONUS: f64 = 0.25;

/// Storage-agnostic candidate memory for backward causal backfill.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackfillCandidate {
    pub id: String,
    pub content: String,
    pub entities: Vec<String>,
    pub age_days_before_failure: f64,
    pub stability: f64,
    #[serde(default)]
    pub via_supersession_of: Option<String>,
    #[serde(default)]
    pub is_change_record: bool,
}

/// Salient failure event triggering backward reach.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FailureEvent {
    pub id: String,
    pub content: String,
    pub entities: Vec<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    pub prediction_error: f32,
    pub manual: bool,
}

/// Storage-independent input to the personal salience planner.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SalienceMemory {
    pub id: String,
    pub content: String,
    pub tags: Vec<String>,
    pub created_at_ms: i64,
    pub stability: f64,
}

/// Direction of a planned salience mutation.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SalienceDirection {
    Raise,
    Lower,
}

/// Reviewable, reversible salience mutation plan item.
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

/// True when `tok` has an identifier shape usable as a causal join key.
pub fn is_identifier_shaped(tok: &str) -> bool {
    identifier_tier(tok).is_some()
}

/// Structural specificity tier for shared-entity evidence weighting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IdentifierTier {
    Path,
    Code,
    Version,
    Word,
}

impl IdentifierTier {
    pub const fn weight(self) -> f64 {
        match self {
            Self::Path => 1.0,
            Self::Code => 0.9,
            Self::Version => 0.6,
            Self::Word => 0.3,
        }
    }
}

pub(super) fn is_version_token(tok: &str) -> bool {
    let segs: Vec<&str> = tok.split('.').collect();
    (2..=3).contains(&segs.len())
        && segs
            .iter()
            .all(|g| !g.is_empty() && g.len() <= 3 && g.chars().all(|c| c.is_ascii_digit()))
}

fn is_camel_token(tok: &str) -> bool {
    tok.chars().all(|c| c.is_ascii_alphabetic())
        && tok.chars().any(|c| c.is_ascii_lowercase())
        && tok.chars().any(|c| c.is_ascii_uppercase())
        && tok
            .chars()
            .zip(tok.chars().skip(1))
            .any(|(a, b)| a.is_ascii_lowercase() && b.is_ascii_uppercase())
}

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
        return (segs.len() >= 2
            && segs.iter().any(|x| x.len() >= 3)
            && tok.chars().any(|c| c.is_ascii_alphabetic()))
        .then_some(IdentifierTier::Path);
    }
    let is_env = tok.contains('_')
        && tok
            .chars()
            .all(|c| c.is_ascii_uppercase() || c == '_' || c.is_ascii_digit())
        && tok.chars().any(|c| c.is_ascii_uppercase());
    let is_snake = tok.contains('_')
        && tok
            .chars()
            .all(|c| c.is_ascii_lowercase() || c == '_' || c.is_ascii_digit())
        && tok.chars().any(|c| c.is_ascii_lowercase());
    if is_env || is_snake || is_camel_token(tok) {
        return Some(IdentifierTier::Code);
    }
    (tok.chars().all(|c| c.is_ascii_alphabetic())
        && tok.len() >= 4
        && !crate::retrieval::is_closed_class_stopword(tok))
    .then_some(IdentifierTier::Word)
}

/// Tier of an already-normalized (lowercased, snake) entity string.
pub fn normalized_tier(entity: &str) -> IdentifierTier {
    if entity.contains('/') {
        IdentifierTier::Path
    } else if is_version_token(entity) {
        IdentifierTier::Version
    } else if entity.contains('.') {
        IdentifierTier::Path
    } else if entity.contains('_') {
        IdentifierTier::Code
    } else {
        IdentifierTier::Word
    }
}

fn normalize_entity_token(tok: &str) -> Option<String> {
    is_identifier_shaped(tok).then(|| {
        if is_camel_token(tok) {
            camel_to_snake(tok)
        } else {
            tok.to_lowercase()
        }
    })
}

pub fn extract_entities(content: &str, tags: &[String]) -> Vec<String> {
    let mut set: HashSet<String> = tags
        .iter()
        .filter_map(|t| normalize_entity_token(t.trim()))
        .collect();
    for raw in content.split(|c: char| !(c.is_alphanumeric() || matches!(c, '_' | '.' | '/' | '-')))
    {
        if let Some(norm) = normalize_entity_token(raw.trim_matches(['.', '/', '-'])) {
            set.insert(norm);
        }
    }
    set.into_iter().collect()
}

/// True if `tags` carries an explicit `failure` or `failure:<detail>` label.
pub fn looks_like_failure(_content: &str, tags: &[String]) -> bool {
    tags.iter().any(|t| {
        let t = t.trim();
        t.eq_ignore_ascii_case("failure")
            || t.get(..8)
                .is_some_and(|p| p.eq_ignore_ascii_case("failure:"))
    })
}

impl FailureEvent {
    pub fn is_salient(&self, salience_threshold: f32) -> bool {
        self.manual
            || (self.prediction_error >= salience_threshold
                && looks_like_failure(&self.content, &self.tags))
    }
}

fn is_bounded_value(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= MAX_SALIENCE_VALUE_BYTES
        && value == value.trim()
        && !value.chars().any(char::is_control)
}

fn typed_tag_value<'a>(tag: &'a str, prefix: &str) -> Option<&'a str> {
    tag.strip_prefix(prefix).filter(|v| is_bounded_value(v))
}

fn is_salience_identity(tag: &str) -> bool {
    SALIENCE_IDENTITY_PREFIXES
        .iter()
        .any(|p| typed_tag_value(tag, p).is_some())
}

fn parse_preference(tag: &str) -> Option<(&str, &str)> {
    let (key, selected) = typed_tag_value(tag, "preference:")?.split_once('=')?;
    (!key.is_empty() && !selected.is_empty() && key == key.trim() && selected == selected.trim())
        .then_some((key, selected))
}

fn is_personal_attribute(tag: &str) -> bool {
    PERSONAL_ATTRIBUTE_PREFIXES.iter().any(|&prefix| {
        if prefix == "preference:" {
            parse_preference(tag).is_some()
        } else {
            typed_tag_value(tag, prefix).is_some()
        }
    })
}

fn is_health_attribute(tag: &str) -> bool {
    ["allergy:", "health:", "condition:", "medication:"]
        .iter()
        .any(|p| typed_tag_value(tag, p).is_some())
}

/// Cheap eligibility check for an every-save caller before a store scan.
pub fn has_salient_personal_attribute(tags: &[String]) -> bool {
    tags.iter().any(|tag| is_personal_attribute(tag))
}

fn is_symptom_tag(tag: &str) -> bool {
    let lower = tag.trim().to_ascii_lowercase();
    lower.starts_with("symptom:") || lower.starts_with("reaction:") || lower == "health_event"
}

/// Keep only typed tags interpreted by [`plan_salience`].
pub fn salience_metadata_tags(tags: &[String]) -> Vec<String> {
    tags.iter()
        .filter(|tag| {
            is_salience_identity(tag)
                || is_personal_attribute(tag)
                || is_symptom_tag(tag)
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
        Some("contradicts")
    } else if trigger
        .tags
        .iter()
        .any(|tag| typed_tag_value(tag, "supersedes:") == Some(candidate_id))
    {
        Some("supersedes")
    } else {
        None
    }
}

fn conflicting_preference<'a>(
    trigger: &'a SalienceMemory,
    candidate: &'a SalienceMemory,
) -> Option<(&'a str, &'a str, &'a str)> {
    for (t_key, t_val) in trigger.tags.iter().filter_map(|t| parse_preference(t)) {
        for (c_key, c_val) in candidate.tags.iter().filter_map(|t| parse_preference(t)) {
            if t_key == c_key && t_val != c_val {
                return Some((t_key, c_val, t_val));
            }
        }
    }
    None
}

fn has_ambiguous_preferences(memory: &SalienceMemory) -> bool {
    let mut preferences: HashMap<&str, &str> = HashMap::new();
    for (key, value) in memory.tags.iter().filter_map(|t| parse_preference(t)) {
        if preferences
            .insert(key, value)
            .is_some_and(|prev| prev != value)
        {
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
        && trigger_attributes
            .iter()
            .all(|tag| candidate.tags.iter().any(|c_tag| c_tag == tag))
}

fn raised_stability(stability: f64) -> f64 {
    (stability * PROMOTION_STABILITY_FACTOR).min(stability + 365.0)
}

fn lowered_stability(stability: f64) -> f64 {
    if stability <= MIN_SALIENCE_STABILITY {
        stability
    } else {
        (stability / PROMOTION_STABILITY_FACTOR)
            .max(stability - 365.0)
            .max(MIN_SALIENCE_STABILITY)
            .min(stability)
    }
}

fn personal_health_reason(candidate: &SalienceMemory, shared_person: &str) -> String {
    let person = typed_tag_value(shared_person, "person:").unwrap_or(shared_person);
    let place = candidate
        .tags
        .iter()
        .find_map(|tag| typed_tag_value(tag, "place:"));
    let has_symptom_tag = candidate.tags.iter().any(|tag| is_symptom_tag(tag));

    if let Some(place) = place.filter(|_| has_symptom_tag) {
        format!(
            "A new health fact about {person} makes the earlier recorded event at {place} relevant. The exact shared identity is {shared_person}; shared identity supports relevance, not causation."
        )
    } else {
        format!(
            "A new health fact about {person} makes this older memory about the same person relevant. The exact shared identity is {shared_person}; shared identity supports relevance, not causation."
        )
    }
}

/// Plan bounded, reversible salience changes for a new save over already-selected candidates.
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
    if candidates.iter().any(|c| {
        !is_bounded_value(&c.id)
            || !candidate_ids.insert(c.id.as_str())
            || c.tags.len() > MAX_SALIENCE_TAGS_PER_MEMORY
            || c.tags
                .iter()
                .any(|tag| tag.len() > MAX_SALIENCE_VALUE_BYTES)
            || !c.stability.is_finite()
            || c.stability <= 0.0
            || has_ambiguous_preferences(c)
    }) {
        return Vec::new();
    }

    let mut changes: Vec<SalienceChange> = candidates
        .iter()
        .filter_map(|candidate| {
            if candidate.id == trigger.id || candidate.created_at_ms >= trigger.created_at_ms {
                return None;
            }
            let shared = shared_salience_identities(trigger, candidate);
            if shared.is_empty() {
                return None;
            }
            let shared_person = shared.iter().find(|id| id.starts_with("person:"));
            if requires_shared_person && shared_person.is_none() {
                return None;
            }

            let relation = manual.then(|| explicit_relation(trigger, &candidate.id)).flatten();
            let preference_conflict =
                shared_person.is_some().then(|| conflicting_preference(trigger, candidate)).flatten();
            if relation.is_none()
                && preference_conflict.is_none()
                && attributes_are_unchanged(trigger, candidate)
            {
                return None;
            }

            let shared_entity = shared_person
                .cloned()
                .or_else(|| shared.first().cloned())
                .unwrap_or_default();
            let (direction, new_stability, reason) = if let Some(relation) = relation {
                (
                    SalienceDirection::Lower,
                    lowered_stability(candidate.stability),
                    format!(
                        "The trigger explicitly {relation} this older memory and shares the exact identity {shared_entity}; lower its salience while preserving the record."
                    ),
                )
            } else if let Some((key, previous, current)) = preference_conflict {
                let person = typed_tag_value(&shared_entity, "person:")
                    .unwrap_or(shared_entity.as_str());
                (
                    SalienceDirection::Lower,
                    lowered_stability(candidate.stability),
                    format!(
                        "A newer explicit preference for {person} changes {key} from {previous} to {current}; lower the older preference without deleting it."
                    ),
                )
            } else {
                let reason = if health_trigger {
                    personal_health_reason(candidate, &shared_entity)
                } else {
                    format!(
                        "The newer trigger shares the exact identity {shared_entity} with this older memory. Shared identity supports relevance, not causation."
                    )
                };
                (SalienceDirection::Raise, raised_stability(candidate.stability), reason)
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
    changes.sort_by(|l, r| l.memory_id.cmp(&r.memory_id));
    changes.truncate(MAX_PLANNED_SALIENCE_CHANGES);
    changes
}

/// Retroactively promoted quiet upstream candidate.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BackfilledCause {
    pub memory_id: String,
    pub shared_entities: Vec<String>,
    pub age_days: f64,
    pub score: f64,
    pub promoted_stability: f64,
    #[serde(default)]
    pub is_change_record: bool,
    pub reason: String,
}

/// Excluded candidate record with its rejection reason.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RejectedCandidate {
    pub memory_id: String,
    pub reason: String,
    #[serde(default)]
    pub shared_entities: usize,
    #[serde(default)]
    pub age_days: f64,
}

/// Gap report emitted when no upstream cause surfaced.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BackfillGap {
    pub missing_entities: Vec<String>,
    pub note: String,
}

/// Pre-excluded candidate supplied by the caller for why-not reporting.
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
    #[serde(default)]
    pub rejected: Vec<RejectedCandidate>,
    #[serde(default)]
    pub gap: Option<BackfillGap>,
    pub scanned: usize,
}

#[derive(Debug, Clone)]
pub struct RetroactiveBackfill {
    pub salience_threshold: f32,
    pub lookback_days: i64,
    pub min_shared_entities: usize,
    pub max_causes: usize,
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

    pub fn run(&self, failure: &FailureEvent, candidates: &[BackfillCandidate]) -> BackfillResult {
        self.run_trail(failure, candidates, &[])
    }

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
                causes: Vec::new(),
                rejected: Vec::new(),
                gap: None,
                scanned: 0,
            };
        }

        let failure_entities: HashSet<&str> = failure
            .entities
            .iter()
            .map(String::as_str)
            .filter(|e| {
                !(normalized_tier(e) == IdentifierTier::Word
                    && crate::retrieval::is_closed_class_stopword(e))
            })
            .collect();
        let lookback_days_f64 = f64::from(
            i32::try_from(self.lookback_days.clamp(0, i64::from(i32::MAX))).unwrap_or(i32::MAX),
        );

        let in_window: Vec<&BackfillCandidate> = candidates
            .iter()
            .filter(|c| {
                c.age_days_before_failure > 0.0 && c.age_days_before_failure <= lookback_days_f64
            })
            .collect();
        let n_f = f64::from(u32::try_from(in_window.len()).unwrap_or(u32::MAX));
        let mut df: HashMap<&str, usize> = HashMap::new();
        for c in &in_window {
            for e in &c.entities {
                *df.entry(e.as_str()).or_default() += 1;
            }
        }
        let idf = |e: &str| -> f64 {
            let d = f64::from(u32::try_from(df.get(e).copied().unwrap_or(0)).unwrap_or(u32::MAX));
            ((1.0 + n_f) / (1.0 + d)).ln().max(0.0) * normalized_tier(e).weight()
        };

        let mut rejected: Vec<RejectedCandidate> = Vec::new();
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
                let score = self.score(c, &shared, lookback_days_f64, &idf);
                let promoted_stability = raised_stability(c.stability);
                let base_reason = format!(
                    "Reached back {:.1}d to a quiet memory sharing {} entit{} ({}) with the failure; Shared entities support an association, not proof of cause.",
                    c.age_days_before_failure,
                    shared_n,
                    if shared_n == 1 { "y" } else { "ies" },
                    shared.join(", "),
                );
                let reason = match &c.via_supersession_of {
                    Some(orig) => format!("{base_reason} Trail followed the supersession of {orig}."),
                    None => base_reason,
                };
                Some(BackfilledCause {
                    memory_id: c.id.clone(),
                    shared_entities: shared,
                    age_days: c.age_days_before_failure,
                    score,
                    promoted_stability,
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
                .total_cmp(&a.score)
                .then(b.is_change_record.cmp(&a.is_change_record))
                .then(a.age_days.total_cmp(&b.age_days))
        });
        scored.truncate(self.max_causes);

        rejected.sort_by(|a, b| {
            b.shared_entities
                .cmp(&a.shared_entities)
                .then(a.age_days.total_cmp(&b.age_days))
        });
        let matched_but_excluded = rejected
            .iter()
            .filter(|r| r.shared_entities >= self.min_shared_entities)
            .count();
        rejected.truncate(self.max_rejections);

        let gap = if scored.is_empty() {
            if matched_but_excluded > 0 {
                Some(BackfillGap {
                    missing_entities: Vec::new(),
                    note: format!(
                        "{matched_but_excluded} record(s) share entities with the failure but were all excluded — see rejected. Widen the window/range or ingest the missing link records."
                    ),
                })
            } else {
                let window_entities: HashSet<&str> = in_window
                    .iter()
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
                let shown_label = if shown.is_empty() {
                    "(the failure names no entities)"
                } else {
                    &shown
                };
                Some(BackfillGap {
                    missing_entities: missing,
                    note: format!(
                        "No record within {}d shares any of the failure's entities ({shown_label}). A commit or note touching one of those inside the window would close this trail.",
                        self.lookback_days,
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

    fn score(
        &self,
        c: &BackfillCandidate,
        shared: &[String],
        lookback_days_f64: f64,
        idf: &impl Fn(&str) -> f64,
    ) -> f64 {
        let _ = self;
        let entity_term: f64 = shared.iter().map(|e| idf(e)).sum();
        let recency_term = 0.3 * (1.0 / (1.0 + c.age_days_before_failure / lookback_days_f64));
        let change_term = if c.is_change_record {
            CHANGE_RECORD_BONUS
        } else {
            0.0
        };
        entity_term + recency_term + change_term
    }
}
