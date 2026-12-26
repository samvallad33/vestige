use super::{
    BTreeSet, COMPACTION_HIGH_WATERMARK, CompletionBasis, DateTime, EvaluationRecord,
    EvaluationRecordKind, EvaluationSnapshot, EventExpectation, EvidenceCondition, IntentionGraph,
    PlanLifecycle, Readiness, Requirement, RequirementEvaluation, RequirementState, Utc,
    event_coverage_complete, event_occurrence_applies, json, requirement_evaluation, stable_digest,
};

impl IntentionGraph {
    pub(super) fn evaluate_plan_set(
        &mut self,
        plan_ids: &BTreeSet<String>,
        now: DateTime<Utc>,
    ) -> Result<Vec<EvaluationRecord>, String> {
        self.topological_plan_ids(plan_ids)
            .into_iter()
            .map(|plan_id| self.evaluate_and_record(&plan_id, now))
            .collect()
    }

    pub(super) fn evaluate_and_record(
        &mut self,
        plan_id: &str,
        now: DateTime<Utc>,
    ) -> Result<EvaluationRecord, String> {
        let initial = self.evaluate_plan_read_only(plan_id, now)?;
        let dispute_requirement = {
            let plan = self
                .plans
                .get(plan_id)
                .ok_or_else(|| format!("unknown plan '{plan_id}'"))?;
            if plan.lifecycle == PlanLifecycle::Fulfilled
                && matches!(
                    plan.completion.as_ref().map(|r| &r.basis),
                    Some(CompletionBasis::Evidence { .. })
                )
            {
                initial
                    .requirements
                    .iter()
                    .find(|e| e.state != RequirementState::Satisfied)
                    .map(|e| e.requirement_id.clone())
            } else {
                None
            }
        };
        if let Some(requirement_id) = dispute_requirement {
            let plan = self
                .plans
                .get_mut(plan_id)
                .ok_or_else(|| format!("unknown plan '{plan_id}'"))?;
            plan.lifecycle = PlanLifecycle::Disputed;
            if let Some(completion) = &mut plan.completion {
                completion.disputed_at = Some(now);
                completion.dispute_reason = Some(format!(
                    "completion evidence requirement '{requirement_id}' is no longer satisfied"
                ));
            }
        }

        let snapshot = self.evaluate_plan_read_only(plan_id, now)?;
        let label = format!(
            "eval_{}",
            stable_digest(&json!({
                "plan_id": snapshot.plan_id,
                "plan_version": snapshot.plan_version,
                "lifecycle": snapshot.lifecycle,
                "readiness": snapshot.readiness,
                "requirements": snapshot.requirements,
                "evaluated_at": now,
            }))?
        );
        let record = EvaluationRecord {
            label: label.clone(),
            evaluated_at: now,
            snapshot,
            record_kind: EvaluationRecordKind::DeterministicEvaluation,
            cryptographic_proof: false,
            grants_authority: false,
        };
        if !self.evaluations.contains_key(&label)
            && self.evaluations.len() >= COMPACTION_HIGH_WATERMARK
        {
            self.compact_evaluations();
        }
        self.evaluations.insert(label, record.clone());
        self.maybe_enqueue_attention(&record, now)?;
        Ok(record)
    }

    pub(super) fn evaluate_plan_read_only(
        &self,
        plan_id: &str,
        now: DateTime<Utc>,
    ) -> Result<EvaluationSnapshot, String> {
        let plan = self
            .plans
            .get(plan_id)
            .ok_or_else(|| format!("unknown plan '{plan_id}'"))?;
        let current = plan.current();
        let requirements: Vec<RequirementEvaluation> = current
            .requirements
            .iter()
            .map(|r| self.evaluate_requirement(r, now))
            .collect();
        let readiness = if requirements
            .iter()
            .any(|e| matches!(e.state, RequirementState::Unmet | RequirementState::Missing))
        {
            Readiness::Blocked
        } else if requirements
            .iter()
            .any(|e| e.state == RequirementState::Unknown)
        {
            Readiness::Unknown
        } else {
            Readiness::Ready
        };
        Ok(EvaluationSnapshot {
            plan_id: plan_id.to_owned(),
            plan_version: current.version,
            lifecycle: plan.lifecycle,
            readiness,
            requirements,
        })
    }

    pub(super) fn evaluate_requirement(
        &self,
        requirement: &Requirement,
        now: DateTime<Utc>,
    ) -> RequirementEvaluation {
        match requirement {
            Requirement::Evidence {
                id,
                source_key,
                condition,
                ..
            } => {
                let Some(source) = self.sources.get(source_key) else {
                    return requirement_evaluation(
                        id,
                        RequirementState::Unknown,
                        "source has not been observed",
                        Some(source_key),
                        None,
                    );
                };
                let (state, detail) = match (condition, source.value.as_ref()) {
                    (EvidenceCondition::Exists, Some(_)) => {
                        (RequirementState::Satisfied, "source has a value")
                    }
                    (EvidenceCondition::Exists, None) => (
                        RequirementState::Missing,
                        "source was observed without a value",
                    ),
                    (
                        EvidenceCondition::Equals { .. } | EvidenceCondition::NotEquals { .. },
                        None,
                    ) => (
                        RequirementState::Missing,
                        "source was observed without a comparable value",
                    ),
                    (EvidenceCondition::Equals { value }, Some(actual)) if actual == value => (
                        RequirementState::Satisfied,
                        "source value equals expected value",
                    ),
                    (EvidenceCondition::Equals { .. }, Some(_)) => (
                        RequirementState::Unmet,
                        "source value does not equal expected value",
                    ),
                    (EvidenceCondition::NotEquals { value }, Some(actual)) if actual != value => (
                        RequirementState::Satisfied,
                        "source value differs from excluded value",
                    ),
                    (EvidenceCondition::NotEquals { .. }, Some(_)) => (
                        RequirementState::Unmet,
                        "source value equals excluded value",
                    ),
                };
                requirement_evaluation(id, state, detail, Some(source_key), Some(source.revision))
            }
            Requirement::Event {
                id,
                source_key,
                event,
                expectation,
                window_start,
                window_end,
                grace_seconds,
                ..
            } => {
                let Some(source) = self.sources.get(source_key) else {
                    return requirement_evaluation(
                        id,
                        RequirementState::Unknown,
                        "event source has not been observed",
                        Some(source_key),
                        None,
                    );
                };
                let occurred = source.observed_events.contains(event);
                let applies =
                    occurred && event_occurrence_applies(source, *window_start, *window_end);
                let complete = event_coverage_complete(
                    source,
                    event,
                    *window_start,
                    *window_end,
                    *grace_seconds,
                    now,
                );
                let (state, detail) = match (expectation, occurred, applies, complete) {
                    (EventExpectation::Occurred, true, true, _) => (
                        RequirementState::Satisfied,
                        "required event is present in the supplied snapshot",
                    ),
                    (EventExpectation::Occurred, true, false, _) => (
                        RequirementState::Unknown,
                        "event is present but its observation interval is not inside the required window",
                    ),
                    (EventExpectation::Occurred, false, _, true) => (
                        RequirementState::Missing,
                        "required event is absent from complete observation coverage",
                    ),
                    (EventExpectation::Occurred, false, _, false) => (
                        RequirementState::Unknown,
                        "required event is absent but observation coverage is incomplete",
                    ),
                    (EventExpectation::Absent, true, true, _) => (
                        RequirementState::Unmet,
                        "excluded event is present in the supplied snapshot",
                    ),
                    (EventExpectation::Absent, true, false, _) => (
                        RequirementState::Unknown,
                        "excluded event is present but is not placed inside the required window",
                    ),
                    (EventExpectation::Absent, false, _, true) => (
                        RequirementState::Satisfied,
                        "excluded event is absent after complete window coverage and grace",
                    ),
                    (EventExpectation::Absent, false, _, false) => (
                        RequirementState::Unknown,
                        "event absence is not established by complete elapsed window coverage",
                    ),
                };
                requirement_evaluation(id, state, detail, Some(source_key), Some(source.revision))
            }
            Requirement::PlanFulfilled { id, plan_id } => match self.plans.get(plan_id) {
                Some(plan) if plan.lifecycle == PlanLifecycle::Fulfilled => requirement_evaluation(
                    id,
                    RequirementState::Satisfied,
                    "prerequisite plan is fulfilled",
                    None,
                    None,
                ),
                Some(plan) => requirement_evaluation(
                    id,
                    RequirementState::Unmet,
                    &format!("prerequisite plan is {:?}", plan.lifecycle).to_lowercase(),
                    None,
                    None,
                ),
                None => requirement_evaluation(
                    id,
                    RequirementState::Missing,
                    "prerequisite plan does not exist",
                    None,
                    None,
                ),
            },
        }
    }
}
