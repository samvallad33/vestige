use super::{
    BTreeMap, BTreeSet, COMPACTION_HIGH_WATERMARK, CachedRawJson, Command, CompletionBasis,
    CompletionRecord, DateTime, EvidenceProvenance, EvidenceSource, EvidenceValue, IntentionGraph,
    MAX_PLANS, MAX_RECEIPT_RESPONSE_BYTES, MAX_SOURCES, MAX_VERSIONS_PER_PLAN, ObservationReceipt,
    Plan, PlanLifecycle, PlanVersion, Priority, Requirement, RequirementState, Utc, Value, json,
    normalized_unique, stable_digest, validate_completion_basis, validate_description,
    validate_event_list, validate_evidence_value, validate_id, validate_plan_fields,
    validate_source_key, validate_window,
};

impl IntentionGraph {
    pub(super) fn apply_mutating(
        &mut self,
        command: Command,
        now: DateTime<Utc>,
    ) -> Result<Value, String> {
        match command {
            Command::Plan {
                id,
                description,
                priority,
                requirements,
                min_attention_interval_seconds,
                conflict_keys,
            } => self.plan(
                &id,
                description,
                priority,
                requirements,
                min_attention_interval_seconds,
                conflict_keys,
                now,
            ),
            Command::Revise {
                id,
                expected_version,
                description,
                priority,
                requirements,
                min_attention_interval_seconds,
                conflict_keys,
            } => self.revise(
                &id,
                expected_version,
                description,
                priority,
                requirements,
                min_attention_interval_seconds,
                conflict_keys,
                now,
            ),
            Command::Observe {
                event_id,
                source_key,
                source_revision,
                value,
                observed_events,
                covered_events,
                coverage_start,
                coverage_end,
            } => self.observe(
                event_id,
                source_key,
                source_revision,
                value,
                observed_events,
                covered_events,
                coverage_start,
                coverage_end,
                now,
            ),
            Command::Evaluate { id } => self.evaluate(id.as_deref(), now),
            Command::Complete {
                id,
                expected_version,
                basis,
            } => self.complete(&id, expected_version, basis, now),
            Command::Cancel {
                id,
                expected_version,
                reason,
            } => self.cancel(&id, expected_version, reason, now),
            Command::Acknowledge { queue_id } => self.acknowledge(&queue_id, now),
            Command::Explain { .. } | Command::Portfolio => {
                Err("read-only command reached mutating dispatcher".to_owned())
            }
        }
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "internal intention graph plan command mirrors schema fields directly"
    )]
    pub(super) fn plan(
        &mut self,
        id: &str,
        description: String,
        priority: Priority,
        requirements: Vec<Requirement>,
        min_attention_interval_seconds: u64,
        conflict_keys: Vec<String>,
        now: DateTime<Utc>,
    ) -> Result<Value, String> {
        validate_id("plan id", id)?;
        validate_description(&description)?;
        if self.plans.contains_key(id) {
            return Err(format!("plan '{id}' already exists"));
        }
        if self.plans.len() >= MAX_PLANS {
            return Err(format!("plan limit of {MAX_PLANS} reached"));
        }
        validate_plan_fields(
            id,
            &requirements,
            min_attention_interval_seconds,
            &conflict_keys,
        )?;
        self.validate_dependency_graph(id, &requirements)?;

        let version = PlanVersion {
            version: 1,
            revised_at: now,
            description: description.clone(),
            priority,
            requirements,
            min_attention_interval_seconds,
            conflict_keys: normalized_unique(conflict_keys),
        };
        self.plans.insert(
            id.to_owned(),
            Plan {
                id: id.to_owned(),
                original_description: description,
                versions: vec![version],
                lifecycle: PlanLifecycle::Active,
                completion: None,
                cancellation: None,
                last_attention_acknowledged_at: None,
            },
        );
        self.plan_mutation_response(id, &BTreeSet::from([id.to_owned()]), now)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "internal intention graph revise command mirrors optional update fields"
    )]
    pub(super) fn revise(
        &mut self,
        id: &str,
        expected_version: u32,
        description: Option<String>,
        priority: Option<Priority>,
        requirements: Option<Vec<Requirement>>,
        min_attention_interval_seconds: Option<u64>,
        conflict_keys: Option<Vec<String>>,
        now: DateTime<Utc>,
    ) -> Result<Value, String> {
        validate_id("plan id", id)?;
        let plan = self
            .plans
            .get(id)
            .ok_or_else(|| format!("unknown plan '{id}'"))?;
        if plan.lifecycle == PlanLifecycle::Cancelled {
            return Err(format!("cancelled plan '{id}' cannot be revised"));
        }
        let current = plan.current().clone();
        if current.version != expected_version {
            return Err(format!(
                "stale plan version for '{id}': expected {expected_version}, current is {}",
                current.version
            ));
        }

        let next_description = description.unwrap_or(current.description);
        validate_description(&next_description)?;
        let next_requirements = requirements.unwrap_or(current.requirements);
        let next_interval =
            min_attention_interval_seconds.unwrap_or(current.min_attention_interval_seconds);
        let next_conflicts = conflict_keys.unwrap_or(current.conflict_keys);
        validate_plan_fields(id, &next_requirements, next_interval, &next_conflicts)?;
        self.validate_dependency_graph(id, &next_requirements)?;

        let next_version = current
            .version
            .checked_add(1)
            .ok_or_else(|| format!("version overflow for plan '{id}'"))?;
        if plan.versions.len() >= MAX_VERSIONS_PER_PLAN {
            return Err(format!(
                "plan '{id}' reached version limit of {MAX_VERSIONS_PER_PLAN}; start a new scoped plan and retain this graph for audit"
            ));
        }
        let plan = self
            .plans
            .get_mut(id)
            .ok_or_else(|| format!("unknown plan '{id}'"))?;
        plan.versions.push(PlanVersion {
            version: next_version,
            revised_at: now,
            description: next_description,
            priority: priority.unwrap_or(current.priority),
            requirements: next_requirements,
            min_attention_interval_seconds: next_interval,
            conflict_keys: normalized_unique(next_conflicts),
        });
        if matches!(
            plan.lifecycle,
            PlanLifecycle::Fulfilled | PlanLifecycle::Disputed
        ) {
            plan.lifecycle = PlanLifecycle::Active;
            if let Some(completion) = &mut plan.completion {
                completion.disputed_at = Some(now);
                completion.dispute_reason = Some(format!(
                    "plan revised from version {} to version {next_version}; prior completion requires reconciliation",
                    completion.plan_version
                ));
            }
        }
        let affected = self.dependent_closure(BTreeSet::from([id.to_owned()]));
        self.plan_mutation_response(id, &affected, now)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "internal intention graph observe command mirrors evidence observation fields"
    )]
    pub(super) fn observe(
        &mut self,
        event_id: String,
        source_key: String,
        source_revision: u64,
        value: Option<EvidenceValue>,
        observed_events: Vec<String>,
        covered_events: Vec<String>,
        coverage_start: Option<DateTime<Utc>>,
        coverage_end: Option<DateTime<Utc>>,
        now: DateTime<Utc>,
    ) -> Result<Value, String> {
        validate_id("event id", &event_id)?;
        validate_source_key(&source_key)?;
        validate_evidence_value(value.as_ref())?;
        validate_event_list("observed_events", &observed_events)?;
        validate_event_list("covered_events", &covered_events)?;
        validate_window(coverage_start, coverage_end, "observation coverage")?;
        if source_revision == 0 {
            return Err("source_revision must be greater than zero".to_owned());
        }

        let command_digest = stable_digest(&Command::Observe {
            event_id: event_id.clone(),
            source_key: source_key.clone(),
            source_revision,
            value: value.clone(),
            observed_events: observed_events.clone(),
            covered_events: covered_events.clone(),
            coverage_start,
            coverage_end,
        })?;
        if let Some(prior) = self.observation_receipts.get(&event_id) {
            if prior.command_digest != command_digest {
                return Err(format!(
                    "event id '{event_id}' was already used for a different observation"
                ));
            }
            let mut response = prior.response.to_value()?;
            if let Some(object) = response.as_object_mut() {
                object.insert("idempotent".to_owned(), Value::Bool(true));
            }
            return Ok(response);
        }
        if coverage_end.is_some_and(|end| end > now) {
            return Err("coverage_end cannot be later than the observation time".to_owned());
        }

        if self.observation_receipts.len() >= COMPACTION_HIGH_WATERMARK {
            self.compact_observation_receipts();
        }
        if !self.sources.contains_key(&source_key) && self.sources.len() >= MAX_SOURCES {
            return Err(format!("evidence source limit of {MAX_SOURCES} reached"));
        }
        if let Some(current) = self.sources.get(&source_key)
            && source_revision <= current.revision
        {
            return Err(format!(
                "stale source revision for '{source_key}': got {source_revision}, current is {}",
                current.revision
            ));
        }

        self.sources.insert(
            source_key.clone(),
            EvidenceSource {
                source_key: source_key.clone(),
                revision: source_revision,
                value,
                observed_events: observed_events.into_iter().collect(),
                covered_events: covered_events.into_iter().collect(),
                coverage_start,
                coverage_end,
                observed_at: now,
                provenance: EvidenceProvenance::CallerAsserted,
            },
        );

        let direct: BTreeSet<String> = self
            .plans
            .iter()
            .filter(|(_, p)| {
                p.current()
                    .requirements
                    .iter()
                    .any(|r| r.source_key() == Some(source_key.as_str()))
            })
            .map(|(id, _)| id.clone())
            .collect();
        let affected = self.dependent_closure(direct);
        let affected_plan_ids: Vec<String> = affected.iter().cloned().collect();
        let evaluations = self.evaluate_plan_set(&affected, now)?;

        let response = json!({
            "event_id": event_id,
            "idempotent": false,
            "source_key": source_key,
            "source_revision": source_revision,
            "evidence_provenance": "caller_asserted",
            "affected_plan_ids": affected_plan_ids,
            "evaluations": evaluations,
            "attention": self.queue_partition(now),
        });
        let cached_response = CachedRawJson::from_value(&response)?;
        if cached_response.byte_len() > MAX_RECEIPT_RESPONSE_BYTES {
            return Err(format!(
                "observation receipt '{event_id}' response exceeds {MAX_RECEIPT_RESPONSE_BYTES} bytes"
            ));
        }
        self.observation_receipts.insert(
            event_id.clone(),
            ObservationReceipt {
                event_id,
                command_digest,
                source_key,
                source_revision,
                response: cached_response,
            },
        );
        Ok(response)
    }

    pub(super) fn evaluate(
        &mut self,
        id: Option<&str>,
        now: DateTime<Utc>,
    ) -> Result<Value, String> {
        let roots = if let Some(id) = id {
            validate_id("plan id", id)?;
            if !self.plans.contains_key(id) {
                return Err(format!("unknown plan '{id}'"));
            }
            self.dependent_closure(BTreeSet::from([id.to_owned()]))
        } else {
            self.plans.keys().cloned().collect()
        };
        let evaluations = self.evaluate_plan_set(&roots, now)?;
        Ok(json!({
            "evaluations": evaluations,
            "attention": self.queue_partition(now),
        }))
    }

    pub(super) fn complete(
        &mut self,
        id: &str,
        expected_version: u32,
        basis: CompletionBasis,
        now: DateTime<Utc>,
    ) -> Result<Value, String> {
        validate_id("plan id", id)?;
        let plan = self
            .plans
            .get(id)
            .ok_or_else(|| format!("unknown plan '{id}'"))?;
        if plan.lifecycle == PlanLifecycle::Cancelled {
            return Err(format!("cancelled plan '{id}' cannot be completed"));
        }
        if plan.current().version != expected_version {
            return Err(format!(
                "stale plan version for '{id}': expected {expected_version}, current is {}",
                plan.current().version
            ));
        }
        if let Some(completion) = &plan.completion {
            if plan.lifecycle == PlanLifecycle::Fulfilled && completion.basis == basis {
                return Ok(json!({
                    "plan": plan,
                    "idempotent": true,
                    "attention": self.queue_partition(now),
                }));
            }
            if plan.lifecycle == PlanLifecycle::Fulfilled {
                return Err(format!(
                    "plan '{id}' is already fulfilled with a different completion basis"
                ));
            }
            if plan.lifecycle == PlanLifecycle::Disputed
                && completion.plan_version == expected_version
            {
                return Err(format!(
                    "disputed plan '{id}' must be explicitly revised before recompletion"
                ));
            }
        }
        validate_completion_basis(&basis)?;

        if let CompletionBasis::Evidence { requirement_ids } = &basis {
            let snapshot = self.evaluate_plan_read_only(id, now)?;
            let by_id: BTreeMap<&str, RequirementState> = snapshot
                .requirements
                .iter()
                .map(|e| (e.requirement_id.as_str(), e.state))
                .collect();
            if let Some(unsatisfied) = snapshot
                .requirements
                .iter()
                .find(|e| e.state != RequirementState::Satisfied)
            {
                return Err(format!(
                    "evidence completion rejected: all current requirements must be satisfied; '{}' is {:?}",
                    unsatisfied.requirement_id, unsatisfied.state
                ));
            }
            for requirement_id in requirement_ids {
                match by_id.get(requirement_id.as_str()) {
                    Some(RequirementState::Satisfied) => {}
                    Some(state) => {
                        return Err(format!(
                            "evidence completion rejected: requirement '{requirement_id}' is {state:?}"
                        ));
                    }
                    None => {
                        return Err(format!(
                            "evidence completion rejected: unknown requirement '{requirement_id}'"
                        ));
                    }
                }
            }
        }

        let plan = self
            .plans
            .get_mut(id)
            .ok_or_else(|| format!("unknown plan '{id}'"))?;
        plan.lifecycle = PlanLifecycle::Fulfilled;
        plan.completion = Some(CompletionRecord {
            basis,
            plan_version: expected_version,
            completed_at: now,
            disputed_at: None,
            dispute_reason: None,
        });
        plan.cancellation = None;

        let affected = self.dependent_closure(BTreeSet::from([id.to_owned()]));
        self.plan_mutation_response(id, &affected, now)
    }
}
