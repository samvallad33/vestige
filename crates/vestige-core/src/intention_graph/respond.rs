use super::{
    AttentionEvent, BTreeMap, BTreeSet, CancellationRecord, DateTime, EvidenceSource,
    IntentionGraph, MAX_TEXT_BYTES, PlanLifecycle, Priority, Requirement, Utc, Value, json,
    requirement_signature, validate_bounded_nonempty, validate_id,
};

impl IntentionGraph {
    pub(super) fn cancel(
        &mut self,
        id: &str,
        expected_version: u32,
        reason: String,
        now: DateTime<Utc>,
    ) -> Result<Value, String> {
        validate_id("plan id", id)?;
        validate_bounded_nonempty("cancellation reason", &reason, MAX_TEXT_BYTES)?;
        let plan = self
            .plans
            .get(id)
            .ok_or_else(|| format!("unknown plan '{id}'"))?;
        if plan.current().version != expected_version {
            return Err(format!(
                "stale plan version for '{id}': expected {expected_version}, current is {}",
                plan.current().version
            ));
        }
        if let Some(cancellation) = &plan.cancellation {
            if cancellation.reason == reason {
                return Ok(json!({
                    "plan": plan,
                    "idempotent": true,
                    "attention": self.queue_partition(now),
                }));
            }
            return Err(format!(
                "plan '{id}' is already cancelled with a different reason"
            ));
        }
        let plan = self
            .plans
            .get_mut(id)
            .ok_or_else(|| format!("unknown plan '{id}'"))?;
        plan.lifecycle = PlanLifecycle::Cancelled;
        plan.cancellation = Some(CancellationRecord {
            reason,
            plan_version: expected_version,
            cancelled_at: now,
        });

        let affected = self.dependent_closure(BTreeSet::from([id.to_owned()]));
        self.plan_mutation_response(id, &affected, now)
    }

    pub(super) fn plan_mutation_response(
        &mut self,
        id: &str,
        affected: &BTreeSet<String>,
        now: DateTime<Utc>,
    ) -> Result<Value, String> {
        let evaluations = self.evaluate_plan_set(affected, now)?;
        Ok(json!({
            "plan": self.plans.get(id),
            "evaluations": evaluations,
            "attention": self.queue_partition(now),
        }))
    }

    pub(super) fn acknowledge(
        &mut self,
        queue_id: &str,
        now: DateTime<Utc>,
    ) -> Result<Value, String> {
        validate_id("queue id", queue_id)?;
        let event = self
            .attention_queue
            .get_mut(queue_id)
            .ok_or_else(|| format!("unknown attention queue id '{queue_id}'"))?;
        if event.superseded_at.is_some() {
            return Err(format!(
                "attention queue id '{queue_id}' has been superseded"
            ));
        }
        if event.acknowledged_at.is_none() {
            event.acknowledged_at = Some(now);
            if let Some(plan) = self.plans.get_mut(&event.plan_id) {
                plan.last_attention_acknowledged_at = Some(now);
            }
        }
        Ok(json!({
            "attention_event": self.attention_queue.get(queue_id),
            "attention": self.queue_partition(now),
        }))
    }

    pub(super) fn explain(&self, id: &str, now: DateTime<Utc>) -> Result<Value, String> {
        validate_id("plan id", id)?;
        let plan = self
            .plans
            .get(id)
            .ok_or_else(|| format!("unknown plan '{id}'"))?;
        let evaluation = self.evaluate_plan_read_only(id, now)?;
        let source_keys: BTreeSet<String> = plan
            .current()
            .requirements
            .iter()
            .filter_map(|r| r.source_key().map(str::to_owned))
            .collect();
        let sources: Vec<&EvidenceSource> = source_keys
            .iter()
            .filter_map(|k| self.sources.get(k))
            .collect();
        let pending_attention: Vec<&AttentionEvent> = self
            .attention_queue
            .values()
            .filter(|e| e.plan_id == id && e.acknowledged_at.is_none() && e.superseded_at.is_none())
            .collect();

        Ok(json!({
            "plan": plan,
            "current": plan.current(),
            "evaluation": evaluation,
            "sources": sources,
            "pending_attention": pending_attention,
            "evidence_boundary": {
                "provenance": "caller_asserted",
                "cryptographic_proof": false,
                "grants_authority": false,
                "note": "Evaluation records are deterministic labels over caller-supplied evidence, not proof, truth verification, or authorization for an effect."
            }
        }))
    }

    pub(super) fn portfolio(&self, now: DateTime<Utc>) -> Result<Value, String> {
        let mut summaries = Vec::with_capacity(self.plans.len());
        for plan in self.plans.values() {
            let evaluation = self.evaluate_plan_read_only(&plan.id, now)?;
            summaries.push(json!({
                "id": plan.id,
                "version": plan.current().version,
                "description": plan.current().description,
                "priority": plan.current().priority,
                "lifecycle": plan.lifecycle,
                "readiness": evaluation.readiness,
            }));
        }
        summaries.sort_by(|a, b| {
            let a_id = a.get("id").and_then(Value::as_str).unwrap_or_default();
            let b_id = b.get("id").and_then(Value::as_str).unwrap_or_default();
            let prio = |id: &str| {
                self.plans
                    .get(id)
                    .map_or(Priority::Low, |p| p.current().priority)
            };
            prio(b_id).cmp(&prio(a_id)).then_with(|| a_id.cmp(b_id))
        });

        let mut shared_by_signature: BTreeMap<String, Vec<Value>> = BTreeMap::new();
        let mut conflicts_by_key: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let mut unmet_prerequisites = Vec::new();
        for plan in self
            .plans
            .values()
            .filter(|p| p.lifecycle != PlanLifecycle::Cancelled)
        {
            for requirement in &plan.current().requirements {
                shared_by_signature
                    .entry(requirement_signature(requirement)?)
                    .or_default()
                    .push(json!({
                        "plan_id": plan.id,
                        "requirement_id": requirement.id(),
                    }));
                if let Requirement::PlanFulfilled {
                    id: requirement_id,
                    plan_id: prerequisite_plan_id,
                } = requirement
                {
                    let prerequisite_status =
                        self.plans.get(prerequisite_plan_id).map(|p| p.lifecycle);
                    if prerequisite_status != Some(PlanLifecycle::Fulfilled) {
                        unmet_prerequisites.push(json!({
                            "plan_id": plan.id,
                            "requirement_id": requirement_id,
                            "prerequisite_plan_id": prerequisite_plan_id,
                            "prerequisite_status": prerequisite_status,
                        }));
                    }
                }
            }
            if matches!(
                plan.lifecycle,
                PlanLifecycle::Active | PlanLifecycle::Disputed
            ) {
                for conflict_key in &plan.current().conflict_keys {
                    conflicts_by_key
                        .entry(conflict_key.clone())
                        .or_default()
                        .push(plan.id.clone());
                }
            }
        }

        let shared_requirements: Vec<Value> = shared_by_signature
            .into_iter()
            .filter_map(|(sig, uses)| {
                (uses.len() > 1).then(|| json!({ "signature": sig, "uses": uses }))
            })
            .collect();
        let conflicts: Vec<Value> = conflicts_by_key
            .into_iter()
            .filter_map(|(k, ids)| {
                (ids.len() > 1).then(|| json!({ "conflict_key": k, "plan_ids": ids }))
            })
            .collect();

        Ok(json!({
            "plans": summaries,
            "shared_requirements": shared_requirements,
            "conflicts": conflicts,
            "unmet_prerequisites": unmet_prerequisites,
            "attention": self.queue_partition(now),
        }))
    }
}
