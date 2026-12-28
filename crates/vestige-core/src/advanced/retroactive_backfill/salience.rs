use super::{
    FailureEvent, HashMap, HashSet, MAX_PLANNED_SALIENCE_CHANGES, MAX_SALIENCE_CANDIDATES,
    MAX_SALIENCE_CONTENT_BYTES, MAX_SALIENCE_TAGS_PER_MEMORY, MAX_SALIENCE_VALUE_BYTES,
    MIN_SALIENCE_STABILITY, PERSONAL_ATTRIBUTE_PREFIXES, PROMOTION_STABILITY_FACTOR,
    SALIENCE_IDENTITY_PREFIXES, SalienceChange, SalienceDirection, SalienceMemory,
    looks_like_failure,
};

impl FailureEvent {
    pub fn is_salient(&self, salience_threshold: f32) -> bool {
        self.manual
            || (self.prediction_error >= salience_threshold
                && looks_like_failure(&self.content, &self.tags))
    }
}

pub(super) fn is_bounded_value(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= MAX_SALIENCE_VALUE_BYTES
        && value == value.trim()
        && !value.chars().any(char::is_control)
}

pub(super) fn typed_tag_value<'a>(tag: &'a str, prefix: &str) -> Option<&'a str> {
    tag.strip_prefix(prefix).filter(|v| is_bounded_value(v))
}

pub(super) fn is_salience_identity(tag: &str) -> bool {
    SALIENCE_IDENTITY_PREFIXES
        .iter()
        .any(|p| typed_tag_value(tag, p).is_some())
}

pub(super) fn parse_preference(tag: &str) -> Option<(&str, &str)> {
    let (key, selected) = typed_tag_value(tag, "preference:")?.split_once('=')?;
    (!key.is_empty() && !selected.is_empty() && key == key.trim() && selected == selected.trim())
        .then_some((key, selected))
}

pub(super) fn is_personal_attribute(tag: &str) -> bool {
    PERSONAL_ATTRIBUTE_PREFIXES.iter().any(|&prefix| {
        if prefix == "preference:" {
            parse_preference(tag).is_some()
        } else {
            typed_tag_value(tag, prefix).is_some()
        }
    })
}

pub(super) fn is_health_attribute(tag: &str) -> bool {
    ["allergy:", "health:", "condition:", "medication:"]
        .iter()
        .any(|p| typed_tag_value(tag, p).is_some())
}

/// Cheap eligibility check for an every-save caller before a store scan.
pub fn has_salient_personal_attribute(tags: &[String]) -> bool {
    tags.iter().any(|tag| is_personal_attribute(tag))
}

pub(super) fn is_symptom_tag(tag: &str) -> bool {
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

pub(super) fn shared_salience_identities(
    trigger: &SalienceMemory,
    candidate: &SalienceMemory,
) -> Vec<String> {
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

pub(super) fn explicit_relation(
    trigger: &SalienceMemory,
    candidate_id: &str,
) -> Option<&'static str> {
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

pub(super) fn conflicting_preference<'a>(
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

pub(super) fn has_ambiguous_preferences(memory: &SalienceMemory) -> bool {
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

pub(super) fn attributes_are_unchanged(
    trigger: &SalienceMemory,
    candidate: &SalienceMemory,
) -> bool {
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

pub(super) fn raised_stability(stability: f64) -> f64 {
    (stability * PROMOTION_STABILITY_FACTOR).min(stability + 365.0)
}

pub(super) fn lowered_stability(stability: f64) -> f64 {
    if stability <= MIN_SALIENCE_STABILITY {
        stability
    } else {
        (stability / PROMOTION_STABILITY_FACTOR)
            .max(stability - 365.0)
            .max(MIN_SALIENCE_STABILITY)
            .min(stability)
    }
}

pub(super) fn personal_health_reason(candidate: &SalienceMemory, shared_person: &str) -> String {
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
