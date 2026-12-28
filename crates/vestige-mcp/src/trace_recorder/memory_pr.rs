use super::{
    BTreeMap, MemoryPrKind, OnceLock, PendingMemoryMutation, REPLAY_SELECTION_BOUNDARY,
    ReplayDecayRisk, RetrievalReplayCapsuleDraft, RetrievalReplayItemDraft, RiskSignal, Value, env,
    private_evidence_digest, replay_evidence_slot, replay_policy_digest,
};

pub(super) fn pending_memory_mutation(
    tool: &str,
    args: Option<&Value>,
) -> Option<PendingMemoryMutation> {
    let args = args?;
    if tool == "curate" && args.get("action").and_then(Value::as_str) == Some("suppress") {
        return pending_memory_mutation("suppress", Some(args));
    }
    let id_and_reason = |include_note: bool| -> Option<(String, Option<String>)> {
        let id = args.get("id")?.as_str()?.to_string();
        let reason = args
            .get("reason")
            .or_else(|| include_note.then(|| args.get("note")).flatten())
            .and_then(Value::as_str)
            .map(str::to_string);
        Some((id, reason))
    };
    let confirmed = || {
        args.get("confirm")
            .and_then(Value::as_bool)
            .unwrap_or(false)
    };
    match tool {
        "memory" => {
            let action = args.get("action")?.as_str()?.to_ascii_lowercase();
            if !matches!(action.as_str(), "purge" | "delete") || !confirmed() {
                return None;
            }
            let (id, reason) = id_and_reason(false)?;
            Some(PendingMemoryMutation { action, id, reason })
        }
        "purge" | "delete_knowledge" => {
            if !confirmed() {
                return None;
            }
            let action = if tool == "purge" { "purge" } else { "delete" }.to_string();
            let (id, reason) = id_and_reason(false)?;
            Some(PendingMemoryMutation { action, id, reason })
        }
        "suppress" => {
            if args
                .get("reverse")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            {
                return None;
            }
            let (id, reason) = id_and_reason(true)?;
            Some(PendingMemoryMutation {
                action: "suppress".to_string(),
                id,
                reason,
            })
        }
        _ => None,
    }
}

pub(super) fn is_sensitive_pr_content(content: &str, signals: &[RiskSignal]) -> bool {
    signals
        .iter()
        .any(|s| s.code == "sensitive_topic" || s.code == "sensitive_node_type")
        || has_blocking_secret(content)
}

pub(super) fn has_blocking_secret(content: &str) -> bool {
    vestige_core::scan_secrets(content)
        .iter()
        .any(vestige_core::SecretFinding::blocks_ingestion)
}

pub(super) fn content_preview(content: &str, sensitive: bool) -> String {
    if content.is_empty() {
        return "(no content)".to_string();
    }
    if sensitive {
        return "[redacted — sensitive content; review via risk signals]".to_string();
    }
    let trimmed: String = content.chars().take(80).collect();
    if content.chars().count() > 80 {
        format!("{trimmed}…")
    } else {
        trimmed
    }
}

pub(super) fn pr_kind_phrase(kind: MemoryPrKind) -> &'static str {
    match kind {
        MemoryPrKind::NewFact => "New fact pending review",
        MemoryPrKind::StrengthenedFact => "Strengthened fact",
        MemoryPrKind::ContradictionDetected => "Contradiction with existing memory",
        MemoryPrKind::MemorySuperseded => "Supersede existing memory",
        MemoryPrKind::EdgeAdded => "New edge",
        MemoryPrKind::NodeDecayed => "Decayed node",
        MemoryPrKind::DreamConsolidation => "Consolidation proposal",
    }
}

pub(super) static REPLAY_DIGEST_KEY: OnceLock<[u8; 32]> = OnceLock::new();

pub(super) fn replay_digest_key() -> &'static [u8; 32] {
    REPLAY_DIGEST_KEY.get_or_init(|| {
        if let Ok(encoded) = env::var("VESTIGE_REPLAY_DIGEST_KEY") {
            if let Some(key) = parse_replay_digest_key(&encoded) {
                return key;
            }
            tracing::warn!(
                "VESTIGE_REPLAY_DIGEST_KEY must be exactly 64 hexadecimal characters; using a process-private replay digest key"
            );
        }
        let mut key = [0_u8; 32];
        let (lo, hi) = key.split_at_mut(16);
        lo.copy_from_slice(uuid::Uuid::new_v4().as_bytes());
        hi.copy_from_slice(uuid::Uuid::new_v4().as_bytes());
        key
    })
}

pub(super) fn parse_replay_digest_key(encoded: &str) -> Option<[u8; 32]> {
    if encoded.len() != 64 || !encoded.is_ascii() {
        return None;
    }
    let mut key = [0_u8; 32];
    let bytes = encoded.as_bytes();
    for (index, byte) in key.iter_mut().enumerate() {
        let high = decode_hex_nibble(*bytes.get(index * 2)?)?;
        let low = decode_hex_nibble(*bytes.get(index * 2 + 1)?)?;
        *byte = (high << 4) | low;
    }
    Some(key)
}

pub(super) fn decode_hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

pub(super) struct ReturnedReplayEvidence<'a> {
    pub(super) memory_id: &'a str,
    pub(super) value: &'a Value,
    pub(super) trust_score: f64,
}

pub(super) fn final_returned_replay_evidence<'a>(
    tool: &str,
    result: &'a Value,
) -> Option<(&'static str, Vec<ReturnedReplayEvidence<'a>>)> {
    let (collection, items) = match tool {
        "recall" => result
            .get("results")
            .and_then(Value::as_array)
            .filter(|items| !items.is_empty())
            .map(|items| ("results", items))
            .or_else(|| {
                result
                    .get("evidence")
                    .and_then(Value::as_array)
                    .filter(|items| !items.is_empty())
                    .map(|items| ("evidence", items))
            })?,
        "search" => ("results", result.get("results").and_then(Value::as_array)?),
        "deep_reference" | "cross_reference" => (
            "evidence",
            result.get("evidence").and_then(Value::as_array)?,
        ),
        _ => return None,
    };

    let parsed: Vec<ReturnedReplayEvidence<'a>> = items
        .iter()
        .filter_map(|value| {
            Some(ReturnedReplayEvidence {
                memory_id: replay_memory_id(value)?,
                value,
                trust_score: replay_trust_score(value),
            })
        })
        .collect();
    (!parsed.is_empty()).then_some((collection, parsed))
}

pub(super) fn replay_memory_id(value: &Value) -> Option<&str> {
    ["id", "memory_id", "memoryId"]
        .into_iter()
        .find_map(|k| value.get(k).and_then(Value::as_str))
        .filter(|id| !id.is_empty())
}

pub(super) fn replay_trust_score(value: &Value) -> f64 {
    [
        "trust",
        "trustScore",
        "trust_score",
        "retentionStrength",
        "retention_strength",
        "activation",
        "score",
        "strength",
        "connectionStrength",
        "connection_strength",
        "combinedScore",
        "combined_score",
    ]
    .into_iter()
    .find_map(|field| value.get(field).and_then(Value::as_f64))
    .filter(|score| score.is_finite())
    .unwrap_or(0.0)
    .clamp(0.0, 1.0)
}

pub(super) fn replay_decay_risk(trust_score: f64) -> ReplayDecayRisk {
    if trust_score >= 0.7 {
        ReplayDecayRisk::Low
    } else if trust_score >= 0.4 {
        ReplayDecayRisk::Medium
    } else {
        ReplayDecayRisk::High
    }
}

pub(super) fn replay_policy_bytes(tool: &str, result: &Value, collection: &str) -> Vec<u8> {
    let mut policy = BTreeMap::from([
        (
            "selectionBoundary".to_string(),
            Value::String(REPLAY_SELECTION_BOUNDARY.to_string()),
        ),
        ("tool".to_string(), Value::String(tool.to_string())),
        (
            "evidenceCollection".to_string(),
            Value::String(collection.to_string()),
        ),
    ]);
    for field in [
        "action",
        "method",
        "retrievalMode",
        "concrete",
        "detailLevel",
        "profile",
        "tokenBudgetLimit",
    ] {
        if let Some(value) = result.get(field)
            && (value.is_string() || value.is_boolean() || value.is_number())
        {
            policy.insert(field.to_string(), value.clone());
        }
    }
    serde_json::to_vec(&policy).unwrap_or_default()
}

pub(super) fn build_replay_capsule_draft(
    receipt_id: &str,
    tool: &str,
    result: &Value,
) -> Option<RetrievalReplayCapsuleDraft> {
    let (collection, evidence) = final_returned_replay_evidence(tool, result)?;
    let items: Vec<RetrievalReplayItemDraft> = evidence
        .into_iter()
        .enumerate()
        .filter_map(|(index, evidence)| {
            let evidence_slot = replay_evidence_slot(index + 1);
            let evidence_bytes = serde_json::to_vec(evidence.value).ok()?;
            let token_estimate = u64::try_from(evidence_bytes.len()).ok()?.div_ceil(4);
            Some(RetrievalReplayItemDraft {
                evidence_slot: evidence_slot.clone(),
                memory_id: evidence.memory_id.to_string(),
                private_digest: private_evidence_digest(
                    replay_digest_key(),
                    &evidence_slot,
                    &evidence_bytes,
                ),
                token_estimate,
                trust_score: evidence.trust_score,
                decay_risk: replay_decay_risk(evidence.trust_score),
            })
        })
        .collect();
    (!items.is_empty()).then(|| {
        RetrievalReplayCapsuleDraft::new(
            receipt_id,
            replay_policy_digest(&replay_policy_bytes(tool, result, collection)),
            items,
        )
    })
}
