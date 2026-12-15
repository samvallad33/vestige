//! Actor provenance response surfaces (#252 Phase A).

use serde_json::{Value, json};
use std::sync::Arc;
use vestige_core::actor::RoleResolution;
use vestige_core::storage::{ActorMutationOutcome, EndorsementEventRecord, Storage};

pub fn actor_block_from_resolution(did: &str, resolution: &RoleResolution) -> Value {
    json!({
        "id": did,
        "claimedRole": resolution.claimed_role,
        "effectiveRole": resolution.effective_role,
        "resolvedWeight": resolution.resolved_weight,
        "resolutionDisposition": resolution.disposition.as_str(),
        "policyVersion": resolution.policy_version,
    })
}

pub fn attach_actor_block(
    response: &mut Value,
    storage: &Arc<Storage>,
    claimed_role: Option<&str>,
) {
    if let Ok((did, resolution)) = storage.resolve_actor_role(claimed_role)
        && let Some(obj) = response.as_object_mut()
    {
        obj.insert(
            "actor".to_string(),
            actor_block_from_resolution(&did, &resolution),
        );
    }
}

pub fn actor_block(record: &EndorsementEventRecord) -> Value {
    json!({
        "id": record.actor_did,
        "claimedRole": record.claimed_role,
        "effectiveRole": record.effective_role,
        "resolvedWeight": record.resolved_weight,
        "resolutionDisposition": record.resolution_disposition,
        "policyVersion": record.policy_version,
    })
}

pub fn endorsement_block(outcome: &ActorMutationOutcome) -> Value {
    let record = &outcome.endorsement;
    json!({
        "eventId": record.event_id,
        "kind": record.endorsement_kind,
        "revisionDigest": record.revision_digest,
        "independentPrior": record.independent_prior,
        "alreadyRecorded": outcome.already_recorded,
        "receiptId": record.receipt_id,
        "claimBoundary": "Records who endorsed this exact content revision. It never establishes the claim is true, and self-support contributes zero independent prior.",
    })
}
