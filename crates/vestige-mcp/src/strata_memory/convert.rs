use super::*;

pub(super) fn i64_to_f64(v: i64) -> f64 {
    let hi = i32::try_from(v >> 32).unwrap_or(0);
    let lo = u32::try_from(v & 0xFFFF_FFFF).unwrap_or(0);
    f64::from(hi) * Q32_SCALE + f64::from(lo)
}

pub(super) fn u64_to_f64(v: u64) -> f64 {
    let hi = u32::try_from(v >> 32).unwrap_or(u32::MAX);
    let lo = u32::try_from(v & 0xFFFF_FFFF).unwrap_or(0);
    f64::from(hi) * Q32_SCALE + f64::from(lo)
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "value is finite and clamped inside representable i64 bounds"
)]
pub(super) fn f64_to_i64_clamped(v: f64) -> i64 {
    if !v.is_finite() {
        return 0;
    }
    let rounded = v.round();
    if rounded >= 9_223_372_036_854_774_784.0 {
        i64::MAX
    } else if rounded <= -9_223_372_036_854_775_808.0 {
        i64::MIN
    } else {
        rounded as i64
    }
}

pub(super) fn q32(q: i64) -> f64 {
    let hi = i32::try_from(q >> 32).unwrap_or(0);
    let lo = u32::try_from(q & 0xFFFF_FFFF).unwrap_or(0);
    f64::from(hi) + f64::from(lo) / Q32_SCALE
}

pub(super) fn retrievability_of(store: &StrataStore, id: &str) -> f64 {
    store.retrievability(id).ok().flatten().unwrap_or(0.0)
}

pub(super) fn retrievability_at_of(store: &StrataStore, id: &str, as_of: i64) -> f64 {
    store
        .retrievability_at(id, as_of)
        .ok()
        .flatten()
        .unwrap_or(0.0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeclaredLink {
    DerivedFrom,
    EvidenceOf,
    Closes,
    Supersedes,
    Reopened,
}

impl DeclaredLink {
    pub const NAMES: [&'static str; 5] = [
        "derived_from",
        "evidence_of",
        "closes",
        "supersedes",
        "reopened",
    ];

    pub fn parse(kind: &str) -> Option<Self> {
        match kind {
            "derived_from" => Some(Self::DerivedFrom),
            "evidence_of" => Some(Self::EvidenceOf),
            "closes" => Some(Self::Closes),
            "supersedes" => Some(Self::Supersedes),
            "reopened" => Some(Self::Reopened),
            _ => None,
        }
    }

    pub(super) fn as_str(self) -> &'static str {
        match self {
            Self::DerivedFrom => "derived_from",
            Self::EvidenceOf => "evidence_of",
            Self::Closes => "closes",
            Self::Supersedes => "supersedes",
            Self::Reopened => "reopened",
        }
    }

    pub(super) fn edge(self, new_id: &str, target: &str) -> (EdgeKind, String, String) {
        match self {
            Self::Closes => (EdgeKind::ClosedBy, target.to_string(), new_id.to_string()),
            Self::DerivedFrom => (
                EdgeKind::DerivedFrom,
                new_id.to_string(),
                target.to_string(),
            ),
            Self::EvidenceOf => (EdgeKind::EvidenceOf, new_id.to_string(), target.to_string()),
            Self::Supersedes => (EdgeKind::Supersedes, new_id.to_string(), target.to_string()),
            Self::Reopened => (EdgeKind::Reopened, new_id.to_string(), target.to_string()),
        }
    }
}

pub fn check_links(
    storage: &Storage,
    scope: &str,
    links: &[(DeclaredLink, String)],
) -> Result<(), String> {
    let memory = live_memory(storage)
        .ok_or_else(|| "links need a Strata log open in this process".to_string())?;
    let store = memory.lock();
    let mut seen = BTreeSet::new();
    for (kind, target) in links {
        if !seen.insert((kind.as_str(), target.as_str())) {
            return Err(format!(
                "link {} -> {target} is listed twice",
                kind.as_str()
            ));
        }
        let Some(record) = store.node_record(target) else {
            return Err(format!(
                "link target {target} is not a memory in this store"
            ));
        };
        if !retrievable(record) {
            return Err(format!("link target {target} is retired"));
        }
        if record.scope != scope {
            return Err(format!(
                "link target {target} is in scope '{}', not '{scope}'; links stay within one scope",
                record.scope
            ));
        }
    }
    Ok(())
}

pub fn save_links(
    storage: &Storage,
    new_id: &str,
    links: &[(DeclaredLink, String)],
) -> Result<Vec<Value>, String> {
    let memory = live_memory(storage)
        .ok_or_else(|| "links need a Strata log open in this process".to_string())?;
    let mut store = memory.lock();
    let now = Utc::now().timestamp_millis();
    let mut written = Vec::with_capacity(links.len());
    for (kind, target) in links {
        if target == new_id {
            return Err(format!("{new_id} cannot link to itself"));
        }
        let (edge_kind, source_id, target_id) = kind.edge(new_id, target);
        let edge = ConnectionRecord {
            source_id: source_id.clone(),
            target_id: target_id.clone(),
            strength_milli: 1000,
            link_type: edge_kind.as_str().to_string(),
            meta_sha: None,
            created_at_ms: now,
            activation_count: 0,
        };
        match store.save_connection(&edge) {
            Ok(effect) => written.push(json!({
                "kind": kind.as_str(),
                "edge": edge_kind.as_str(),
                "source": source_id,
                "target": target_id,
                "receiptId": receipt_id_for(effect),
            })),
            Err(err) => {
                return Err(format!(
                    "{new_id} was saved, but its {} link to {target} was not admitted: {}; links written before it: {}",
                    kind.as_str(),
                    map_store(err),
                    Value::Array(written)
                ));
            }
        }
    }
    Ok(written)
}

pub(super) fn receipt_id_for(seq: u64) -> String {
    format!("{RECEIPT_PREFIX}{seq:016x}")
}

pub(super) fn parse_receipt_seq(receipt_id: &str) -> Option<u64> {
    u64::from_str_radix(receipt_id.strip_prefix(RECEIPT_PREFIX)?, 16).ok()
}

pub(super) fn resolve_proof(
    store: &StrataStore,
    receipt_or_node: &str,
) -> Result<Option<EffectProof>, StoreError> {
    if let Some(seq) = parse_receipt_seq(receipt_or_node) {
        store.effect_by_seq(seq)
    } else {
        store.latest_effect(receipt_or_node)
    }
}

pub(super) fn visible_edge_proofs(
    store: &StrataStore,
    receipt_id: &str,
) -> Result<Vec<EffectProof>, StoreError> {
    let Some(seq) = parse_receipt_seq(receipt_id) else {
        return Ok(Vec::new());
    };
    Ok(store
        .effects_by_seq(seq)?
        .into_iter()
        .filter(|p| p.action == EffectAction::Edge && !edge_proof_hidden(store, p))
        .collect())
}

pub(super) fn edge_proof_hidden(store: &StrataStore, proof: &EffectProof) -> bool {
    let Some((target, _)) = &proof.edge else {
        return false;
    };
    [proof.node_id.as_str(), target.as_str()]
        .iter()
        .any(|id| store.node_record(id).is_some_and(|r| !retrievable(r)))
}

pub(super) fn mutation_kind(proof: &EffectProof) -> &'static str {
    match (proof.action, proof.rating) {
        (EffectAction::Create, _) => "created",
        (EffectAction::Rewrite, _) => "rewritten",
        (EffectAction::Edit, _) => "edited",
        (EffectAction::Review, Some(PROMOTE_RATING)) => "promoted",
        (EffectAction::Review, Some(DEMOTE_RATING)) => "demoted",
        (EffectAction::Review, _) => "reviewed",
        (EffectAction::Intention, _) => "intention_upserted",
        (EffectAction::Anchor, _) => "anchor_recorded",
        (EffectAction::AnchorVerdict, _) => "anchor_verified",
        (EffectAction::Edge, _) => "edge_recorded",
        (EffectAction::Backfill, _) => "salience_adjusted",
        (EffectAction::Grant, _) => "writer_granted",
        (EffectAction::Merge, _) => "chain_merged",
        (EffectAction::Conflict, _) => "claim_conflict",
        (EffectAction::Claim, _) => "claim_asserted",
        (EffectAction::Equivocation, _) => "writer_equivocated",
        (EffectAction::PolicyMismatch, _) => "policy_mismatch",
        (EffectAction::IndexMismatch, _) => "index_mismatch",
        (EffectAction::Tombstone, _) => "tombstone",
        (EffectAction::DenyRange, _) => "range_denied",
        (EffectAction::Fork, _) => "identity_forked",
        (EffectAction::Purge, _) => "purged",
    }
}

pub(super) fn receipt_from_proof(proof: &EffectProof, trust: f64) -> Receipt {
    let mut note = format!(
        "digest={} event_seq={} effect_seq={}",
        hex32(&proof.payload_digest),
        proof.data_seq,
        proof.effect_seq
    );
    if let Some(rating) = proof.rating {
        let _ = write!(note, " rating={rating}");
    }
    if proof.action == EffectAction::Edit {
        note.push_str(" rule=edit");
    }
    if let Some((target, kind)) = &proof.edge {
        let _ = write!(note, " edge={kind} target={target}");
    }
    Receipt {
        receipt_id: receipt_id_for(proof.effect_seq),
        retrieved: vec![proof.node_id.clone()],
        suppressed: Vec::new(),
        activation_path: Vec::new(),
        trust_floor: trust,
        decay_risk: DecayRisk::from_trust_floor(trust),
        mutations: vec![ReceiptMutation {
            id: proof.node_id.clone(),
            kind: mutation_kind(proof).to_string(),
            note: Some(note),
        }],
        evidence: None,
        actor: None,
    }
}
