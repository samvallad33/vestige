use super::*;

pub(super) fn validate_plan_fields(
    plan_id: &str,
    requirements: &[Requirement],
    min_attention_interval_seconds: u64,
    conflict_keys: &[String],
) -> Result<(), String> {
    if requirements.len() > MAX_REQUIREMENTS_PER_PLAN {
        return Err(format!(
            "plan '{plan_id}' has {} requirements; maximum is {MAX_REQUIREMENTS_PER_PLAN}",
            requirements.len()
        ));
    }
    if min_attention_interval_seconds > MAX_ATTENTION_INTERVAL_SECONDS {
        return Err(format!(
            "min_attention_interval_seconds exceeds {MAX_ATTENTION_INTERVAL_SECONDS}"
        ));
    }
    if conflict_keys.len() > MAX_CONFLICT_KEYS {
        return Err(format!(
            "plan '{plan_id}' has {} conflict keys; maximum is {MAX_CONFLICT_KEYS}",
            conflict_keys.len()
        ));
    }
    let mut requirement_ids = BTreeSet::new();
    for requirement in requirements {
        validate_requirement(plan_id, requirement)?;
        if !requirement_ids.insert(requirement.id()) {
            return Err(format!(
                "duplicate requirement id '{}' in plan '{plan_id}'",
                requirement.id()
            ));
        }
    }
    validate_unique_strings("conflict_keys", conflict_keys, MAX_ID_BYTES)
}

pub(super) fn validate_requirement(plan_id: &str, requirement: &Requirement) -> Result<(), String> {
    validate_id("requirement id", requirement.id())?;
    match requirement {
        Requirement::Evidence {
            source_key,
            memory_id,
            condition,
            ..
        } => {
            validate_source_key(source_key)?;
            if let Some(memory_id) = memory_id {
                validate_id("memory id", memory_id)?;
            }
            validate_memory_binding(source_key, memory_id.as_deref())?;
            if let EvidenceCondition::Equals { value } | EvidenceCondition::NotEquals { value } =
                condition
            {
                validate_evidence_value(Some(value))?;
            }
        }
        Requirement::Event {
            source_key,
            memory_id,
            event,
            expectation,
            window_start,
            window_end,
            grace_seconds,
            ..
        } => {
            validate_source_key(source_key)?;
            if let Some(memory_id) = memory_id {
                validate_id("memory id", memory_id)?;
            }
            validate_memory_binding(source_key, memory_id.as_deref())?;
            validate_bounded_nonempty("event name", event, MAX_ID_BYTES)?;
            validate_window(*window_start, *window_end, "event requirement")?;
            if *grace_seconds > MAX_ATTENTION_INTERVAL_SECONDS {
                return Err(format!(
                    "event grace_seconds exceeds {MAX_ATTENTION_INTERVAL_SECONDS}"
                ));
            }
            if *expectation == EventExpectation::Absent
                && (window_start.is_none() || window_end.is_none())
            {
                return Err(
                    "an absent event requirement needs window_start and window_end".to_owned(),
                );
            }
        }
        Requirement::PlanFulfilled {
            plan_id: prerequisite_plan_id,
            ..
        } => {
            validate_id("prerequisite plan id", prerequisite_plan_id)?;
            if prerequisite_plan_id == plan_id {
                return Err(format!("plan '{plan_id}' cannot require itself"));
            }
        }
    }
    Ok(())
}

pub(super) fn validate_completion_basis(basis: &CompletionBasis) -> Result<(), String> {
    match basis {
        CompletionBasis::UserReport { report } => {
            validate_bounded_nonempty("completion report", report, MAX_TEXT_BYTES)
        }
        CompletionBasis::Evidence { requirement_ids } => {
            if requirement_ids.is_empty() {
                return Err("evidence completion needs at least one requirement id".to_owned());
            }
            if requirement_ids.len() > MAX_REQUIREMENTS_PER_PLAN {
                return Err(format!(
                    "evidence completion has too many requirement ids; maximum is {MAX_REQUIREMENTS_PER_PLAN}"
                ));
            }
            validate_unique_strings("completion requirement_ids", requirement_ids, MAX_ID_BYTES)
        }
    }
}

pub(super) fn validate_evidence_value(value: Option<&EvidenceValue>) -> Result<(), String> {
    if let Some(EvidenceValue::Text(text)) = value {
        validate_bounded_nonempty("evidence text", text, MAX_TEXT_BYTES)?;
    }
    Ok(())
}

pub(super) fn validate_event_list(label: &str, events: &[String]) -> Result<(), String> {
    if events.len() > MAX_EVENTS_PER_OBSERVATION {
        return Err(format!(
            "{label} has {} entries; maximum is {MAX_EVENTS_PER_OBSERVATION}",
            events.len()
        ));
    }
    validate_unique_strings(label, events, MAX_ID_BYTES)
}

pub(super) fn validate_unique_strings(
    label: &str,
    values: &[String],
    max_bytes: usize,
) -> Result<(), String> {
    let mut unique = BTreeSet::new();
    for value in values {
        validate_bounded_nonempty(label, value, max_bytes)?;
        if !unique.insert(value) {
            return Err(format!("{label} contains duplicate value '{value}'"));
        }
    }
    Ok(())
}

pub(super) fn validate_window(
    start: Option<DateTime<Utc>>,
    end: Option<DateTime<Utc>>,
    label: &str,
) -> Result<(), String> {
    match (start, end) {
        (None, None) => Ok(()),
        (Some(s), Some(e)) if s < e => Ok(()),
        (Some(_), Some(_)) => Err(format!("{label} start must be before end")),
        _ => Err(format!("{label} requires both start and end")),
    }
}

pub(super) fn validate_id(label: &str, value: &str) -> Result<(), String> {
    validate_bounded_nonempty(label, value, MAX_ID_BYTES)
}

pub(super) fn validate_source_key(value: &str) -> Result<(), String> {
    validate_bounded_nonempty("source key", value, MAX_SOURCE_KEY_BYTES)
}

pub(super) fn validate_memory_binding(
    source_key: &str,
    memory_id: Option<&str>,
) -> Result<(), String> {
    if let Some(memory_id) = memory_id {
        let expected = format!("memory:{memory_id}");
        if source_key != expected {
            return Err(format!(
                "memory_id '{memory_id}' must use source_key '{expected}'"
            ));
        }
    }
    Ok(())
}

pub(super) fn validate_description(value: &str) -> Result<(), String> {
    validate_bounded_nonempty("description", value, MAX_DESCRIPTION_BYTES)
}

pub(super) fn validate_bounded_nonempty(
    label: &str,
    value: &str,
    max_bytes: usize,
) -> Result<(), String> {
    if value.trim().is_empty() {
        return Err(format!("{label} must not be empty"));
    }
    if value.len() > max_bytes {
        return Err(format!(
            "{label} is {} bytes; maximum is {max_bytes}",
            value.len()
        ));
    }
    if value.chars().any(char::is_control) {
        return Err(format!("{label} must not contain control characters"));
    }
    Ok(())
}

pub(super) fn normalized_unique(mut values: Vec<String>) -> Vec<String> {
    values.sort();
    values.dedup();
    values
}

pub(super) fn stable_digest<T: Serialize>(value: &T) -> Result<String, String> {
    let bytes = serde_json::to_vec(value)
        .map_err(|e| format!("failed to serialize deterministic digest input: {e}"))?;
    let digest = Sha256::digest(bytes);
    let mut hex = String::with_capacity(digest.len() * 2);
    for b in digest {
        let _ = write!(hex, "{b:02x}");
    }
    Ok(hex)
}

pub(super) fn requirement_signature(requirement: &Requirement) -> Result<String, String> {
    let material = match requirement {
        Requirement::Evidence {
            source_key,
            memory_id,
            condition,
            ..
        } => json!({
            "type": "evidence",
            "source_key": source_key,
            "memory_id": memory_id,
            "condition": condition,
        }),
        Requirement::Event {
            source_key,
            memory_id,
            event,
            expectation,
            window_start,
            window_end,
            grace_seconds,
            ..
        } => json!({
            "type": "event",
            "source_key": source_key,
            "memory_id": memory_id,
            "event": event,
            "expectation": expectation,
            "window_start": window_start,
            "window_end": window_end,
            "grace_seconds": grace_seconds,
        }),
        Requirement::PlanFulfilled { plan_id, .. } => json!({
            "type": "plan_fulfilled",
            "plan_id": plan_id,
        }),
    };
    Ok(format!("req_{}", stable_digest(&material)?))
}

pub(super) fn requirement_evaluation(
    requirement_id: &str,
    state: RequirementState,
    detail: &str,
    source_key: Option<&str>,
    source_revision: Option<u64>,
) -> RequirementEvaluation {
    RequirementEvaluation {
        requirement_id: requirement_id.to_owned(),
        state,
        detail: detail.to_owned(),
        source_key: source_key.map(str::to_owned),
        source_revision,
    }
}

pub(super) fn event_coverage_complete(
    source: &EvidenceSource,
    event: &str,
    window_start: Option<DateTime<Utc>>,
    window_end: Option<DateTime<Utc>>,
    grace_seconds: u64,
    now: DateTime<Utc>,
) -> bool {
    if !source.covered_events.contains(event) {
        return false;
    }
    match (window_start, window_end) {
        (Some(req_start), Some(req_end)) => {
            let grace = Duration::seconds(i64::try_from(grace_seconds).unwrap_or(i64::MAX));
            let grace_elapsed = req_end
                .checked_add_signed(grace)
                .is_some_and(|deadline| now >= deadline);
            let covers_window = source
                .coverage_start
                .zip(source.coverage_end)
                .is_some_and(|(s, e)| s <= req_start && e >= req_end);
            grace_elapsed && covers_window
        }
        (None, None) => true,
        _ => false,
    }
}

pub(super) fn event_occurrence_applies(
    source: &EvidenceSource,
    window_start: Option<DateTime<Utc>>,
    window_end: Option<DateTime<Utc>>,
) -> bool {
    match (window_start, window_end) {
        (Some(req_start), Some(req_end)) => source
            .coverage_start
            .zip(source.coverage_end)
            .is_some_and(|(s, e)| s >= req_start && e <= req_end),
        (None, None) => true,
        _ => false,
    }
}

pub(super) fn update_latest(latest: &mut Option<DateTime<Utc>>, candidate: DateTime<Utc>) {
    if latest.is_none_or(|current| candidate > current) {
        *latest = Some(candidate);
    }
}
