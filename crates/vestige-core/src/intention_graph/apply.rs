use super::{
    Command, DateTime, INTENTION_GRAPH_ALGORITHM_VERSION, INTENTION_GRAPH_SCHEMA_VERSION,
    IntentionGraph, MAX_ATTENTION_EVENTS, MAX_EVALUATIONS, MAX_EVENT_RECEIPTS, MAX_PLANS,
    MAX_RECEIPT_RESPONSE_BYTES, MAX_REQUIREMENTS_PER_PLAN, MAX_SOURCES, MAX_TEXT_BYTES,
    MAX_VERSIONS_PER_PLAN, PlanLifecycle, Utc, Value, update_latest, validate_bounded_nonempty,
    validate_completion_basis, validate_description, validate_event_list, validate_evidence_value,
    validate_id, validate_plan_fields, validate_source_key, validate_window,
};

impl IntentionGraph {
    /// Apply one command atomically.
    pub fn apply(&mut self, command: Command, now: DateTime<Utc>) -> Result<Value, String> {
        if self.validated_in_memory {
            self.validate_engine_version()?;
        } else {
            self.validate_state()?;
            self.validated_in_memory = true;
        }
        match &command {
            Command::Explain { id } => {
                self.reject_historical_read(now)?;
                self.explain(id, now)
            }
            Command::Portfolio => {
                self.reject_historical_read(now)?;
                self.portfolio(now)
            }
            _ => {
                let is_noop = match &command {
                    Command::Observe { event_id, .. } => {
                        self.observation_receipts.contains_key(event_id)
                    }
                    Command::Acknowledge { queue_id } => self
                        .attention_queue
                        .get(queue_id)
                        .is_some_and(|e| e.acknowledged_at.is_some()),
                    Command::Complete {
                        id,
                        expected_version,
                        basis,
                    } => self.plans.get(id).is_some_and(|p| {
                        p.lifecycle == PlanLifecycle::Fulfilled
                            && p.current().version == *expected_version
                            && p.completion.as_ref().is_some_and(|c| {
                                c.plan_version == *expected_version && c.basis == *basis
                            })
                    }),
                    Command::Cancel {
                        id,
                        expected_version,
                        reason,
                    } => self.plans.get(id).is_some_and(|p| {
                        p.lifecycle == PlanLifecycle::Cancelled
                            && p.current().version == *expected_version
                            && p.cancellation.as_ref().is_some_and(|c| {
                                c.plan_version == *expected_version && c.reason == *reason
                            })
                    }),
                    _ => false,
                };
                if !is_noop
                    && let Some(last_mutation_at) = self.last_mutation_at
                    && now < last_mutation_at
                {
                    return Err(format!(
                        "out-of-order mutation timestamp {now}; last mutation was {last_mutation_at}"
                    ));
                }
                // O(log N) atomic fast path for high-frequency `Observe` commands when no
                // plans depend on mutation rollback: avoids cloning 12k+ receipts per call.
                if matches!(&command, Command::Observe { .. }) && self.plans.is_empty() {
                    let response = self.apply_mutating(command, now)?;
                    if !is_noop {
                        self.last_mutation_at = Some(now);
                    }
                    return Ok(response);
                }
                let mut next = self.clone();
                let response = next.apply_mutating(command, now)?;
                if !is_noop {
                    next.last_mutation_at = Some(now);
                }
                next.validated_in_memory = true;
                *self = next;
                Ok(response)
            }
        }
    }

    pub(super) fn reject_historical_read(&self, now: DateTime<Utc>) -> Result<(), String> {
        if let Some(last) = self.last_mutation_at
            && now < last
        {
            return Err(format!(
                "historical evaluation is unsupported: requested {now}, current state is from {last}",
            ));
        }
        Ok(())
    }

    /// Validate a deserialized graph before relying on its internal invariants.
    pub(super) fn validate_engine_version(&self) -> Result<(), String> {
        if self.schema_version != INTENTION_GRAPH_SCHEMA_VERSION {
            return Err(format!(
                "unsupported intention graph schema version {}; expected {}",
                self.schema_version, INTENTION_GRAPH_SCHEMA_VERSION
            ));
        }
        if self.algorithm_version != INTENTION_GRAPH_ALGORITHM_VERSION {
            return Err(format!(
                "unsupported intention graph algorithm version '{}'; expected '{}'",
                self.algorithm_version, INTENTION_GRAPH_ALGORITHM_VERSION
            ));
        }
        Ok(())
    }

    pub fn validate_state(&self) -> Result<(), String> {
        self.validate_engine_version()?;
        for (len, max, name) in [
            (self.plans.len(), MAX_PLANS, "plan"),
            (self.sources.len(), MAX_SOURCES, "source"),
            (
                self.observation_receipts.len(),
                MAX_EVENT_RECEIPTS,
                "observation receipt",
            ),
            (self.evaluations.len(), MAX_EVALUATIONS, "evaluation"),
            (
                self.attention_queue.len(),
                MAX_ATTENTION_EVENTS,
                "attention",
            ),
        ] {
            if len > max {
                return Err(format!("serialized graph exceeds {name} limit of {max}"));
            }
        }

        let mut latest_stored_at: Option<DateTime<Utc>> = None;
        for (plan_id, plan) in &self.plans {
            validate_id("serialized plan map key", plan_id)?;
            if plan.id != *plan_id {
                return Err(format!(
                    "serialized plan map key '{plan_id}' does not match embedded id '{}'",
                    plan.id
                ));
            }
            validate_description(&plan.original_description)?;
            if plan.versions.is_empty() {
                return Err(format!("serialized plan '{plan_id}' has no versions"));
            }
            if plan.versions.len() > MAX_VERSIONS_PER_PLAN {
                return Err(format!(
                    "serialized plan '{plan_id}' exceeds version limit of {MAX_VERSIONS_PER_PLAN}"
                ));
            }
            let mut prior_revised_at = None;
            for (index, version) in plan.versions.iter().enumerate() {
                let expected_version = u32::try_from(index + 1)
                    .map_err(|_| format!("serialized plan '{plan_id}' version overflow"))?;
                if version.version != expected_version {
                    return Err(format!(
                        "serialized plan '{plan_id}' has non-contiguous version {}; expected {expected_version}",
                        version.version
                    ));
                }
                if prior_revised_at.is_some_and(|prior| version.revised_at < prior) {
                    return Err(format!(
                        "serialized plan '{plan_id}' has out-of-order revision timestamps"
                    ));
                }
                validate_description(&version.description)?;
                validate_plan_fields(
                    plan_id,
                    &version.requirements,
                    version.min_attention_interval_seconds,
                    &version.conflict_keys,
                )?;
                prior_revised_at = Some(version.revised_at);
                update_latest(&mut latest_stored_at, version.revised_at);
            }
            match plan.lifecycle {
                PlanLifecycle::Fulfilled | PlanLifecycle::Disputed if plan.completion.is_none() => {
                    return Err(format!(
                        "serialized {:?} plan '{plan_id}' has no completion record",
                        plan.lifecycle
                    ));
                }
                PlanLifecycle::Cancelled if plan.cancellation.is_none() => {
                    return Err(format!(
                        "serialized cancelled plan '{plan_id}' has no cancellation record"
                    ));
                }
                _ => {}
            }
            if let Some(completion) = &plan.completion {
                validate_completion_basis(&completion.basis)?;
                if completion.plan_version == 0 || completion.plan_version > plan.current().version
                {
                    return Err(format!(
                        "serialized plan '{plan_id}' has invalid completion plan_version {}",
                        completion.plan_version
                    ));
                }
                if completion.disputed_at.is_some() != completion.dispute_reason.is_some() {
                    return Err(format!(
                        "serialized plan '{plan_id}' has incomplete dispute metadata"
                    ));
                }
                update_latest(&mut latest_stored_at, completion.completed_at);
                if let Some(disputed_at) = completion.disputed_at {
                    if disputed_at < completion.completed_at {
                        return Err(format!(
                            "serialized plan '{plan_id}' dispute predates completion"
                        ));
                    }
                    update_latest(&mut latest_stored_at, disputed_at);
                }
            }
            if let Some(cancellation) = &plan.cancellation {
                validate_bounded_nonempty(
                    "serialized cancellation reason",
                    &cancellation.reason,
                    MAX_TEXT_BYTES,
                )?;
                if cancellation.plan_version == 0
                    || cancellation.plan_version > plan.current().version
                {
                    return Err(format!(
                        "serialized plan '{plan_id}' has invalid cancellation plan_version {}",
                        cancellation.plan_version
                    ));
                }
                update_latest(&mut latest_stored_at, cancellation.cancelled_at);
            }
            if let Some(acknowledged_at) = plan.last_attention_acknowledged_at {
                update_latest(&mut latest_stored_at, acknowledged_at);
            }
        }
        for (plan_id, plan) in &self.plans {
            self.validate_dependency_graph(plan_id, &plan.current().requirements)?;
        }

        for (source_key, source) in &self.sources {
            validate_source_key(source_key)?;
            if source.source_key != *source_key {
                return Err(format!(
                    "serialized source map key '{source_key}' does not match embedded key '{}'",
                    source.source_key
                ));
            }
            if source.revision == 0 {
                return Err(format!(
                    "serialized source '{source_key}' has revision zero"
                ));
            }
            validate_evidence_value(source.value.as_ref())?;
            validate_event_list(
                "serialized observed_events",
                &source.observed_events.iter().cloned().collect::<Vec<_>>(),
            )?;
            validate_event_list(
                "serialized covered_events",
                &source.covered_events.iter().cloned().collect::<Vec<_>>(),
            )?;
            validate_window(
                source.coverage_start,
                source.coverage_end,
                "serialized observation coverage",
            )?;
            if source
                .coverage_end
                .is_some_and(|end| end > source.observed_at)
            {
                return Err(format!(
                    "serialized source '{source_key}' promises coverage after it was observed"
                ));
            }
            update_latest(&mut latest_stored_at, source.observed_at);
        }

        for (event_id, receipt) in &self.observation_receipts {
            validate_id("serialized observation receipt key", event_id)?;
            if receipt.event_id != *event_id {
                return Err(format!(
                    "serialized observation receipt key '{event_id}' does not match embedded id '{}'",
                    receipt.event_id
                ));
            }
            validate_source_key(&receipt.source_key)?;
            let source = self.sources.get(&receipt.source_key).ok_or_else(|| {
                format!(
                    "serialized observation receipt '{event_id}' references missing source '{}'",
                    receipt.source_key
                )
            })?;
            if receipt.source_revision == 0 || receipt.source_revision > source.revision {
                return Err(format!(
                    "serialized observation receipt '{event_id}' has invalid source revision {}",
                    receipt.source_revision
                ));
            }
            if receipt.command_digest.len() != 64
                || !receipt
                    .command_digest
                    .bytes()
                    .all(|b| b.is_ascii_hexdigit())
            {
                return Err(format!(
                    "serialized observation receipt '{event_id}' has invalid command digest"
                ));
            }
            let response_size = receipt.response.byte_len();
            if response_size > MAX_RECEIPT_RESPONSE_BYTES {
                return Err(format!(
                    "serialized observation receipt '{event_id}' response exceeds {MAX_RECEIPT_RESPONSE_BYTES} bytes"
                ));
            }
        }

        for (label, evaluation) in &self.evaluations {
            validate_id("serialized evaluation label", label)?;
            if evaluation.label != *label {
                return Err(format!(
                    "serialized evaluation key '{label}' does not match embedded label '{}'",
                    evaluation.label
                ));
            }
            let plan = self
                .plans
                .get(&evaluation.snapshot.plan_id)
                .ok_or_else(|| {
                    format!(
                        "serialized evaluation '{label}' references missing plan '{}'",
                        evaluation.snapshot.plan_id
                    )
                })?;
            if evaluation.snapshot.plan_version == 0
                || evaluation.snapshot.plan_version > plan.current().version
            {
                return Err(format!(
                    "serialized evaluation '{label}' has invalid plan version {}",
                    evaluation.snapshot.plan_version
                ));
            }
            if evaluation.snapshot.requirements.len() > MAX_REQUIREMENTS_PER_PLAN {
                return Err(format!(
                    "serialized evaluation '{label}' has too many requirement results"
                ));
            }
            if evaluation.cryptographic_proof || evaluation.grants_authority {
                return Err(format!(
                    "serialized evaluation '{label}' illegally claims proof or authority"
                ));
            }
            update_latest(&mut latest_stored_at, evaluation.evaluated_at);
        }

        for (queue_id, event) in &self.attention_queue {
            validate_id("serialized attention key", queue_id)?;
            if event.queue_id != *queue_id {
                return Err(format!(
                    "serialized attention key '{queue_id}' does not match embedded id '{}'",
                    event.queue_id
                ));
            }
            if !self.plans.contains_key(&event.plan_id) {
                return Err(format!(
                    "serialized attention '{queue_id}' references missing plan '{}'",
                    event.plan_id
                ));
            }
            if event.deliver_after < event.created_at {
                return Err(format!(
                    "serialized attention '{queue_id}' is deliverable before creation"
                ));
            }
            if event
                .acknowledged_at
                .is_some_and(|ack| ack < event.created_at)
                || event
                    .superseded_at
                    .is_some_and(|sup| sup < event.created_at)
            {
                return Err(format!(
                    "serialized attention '{queue_id}' has an invalid lifecycle timestamp"
                ));
            }
            update_latest(&mut latest_stored_at, event.created_at);
            if let Some(ack) = event.acknowledged_at {
                update_latest(&mut latest_stored_at, ack);
            }
            if let Some(sup) = event.superseded_at {
                update_latest(&mut latest_stored_at, sup);
            }
        }
        for plan_id in self.attention_sequence_by_plan.keys() {
            if !self.plans.contains_key(plan_id) {
                return Err(format!(
                    "serialized attention sequence references missing plan '{plan_id}'"
                ));
            }
        }
        if self.attention_sequence_by_plan.len() > self.plans.len() {
            return Err("serialized graph has too many attention sequence entries".to_owned());
        }
        match (latest_stored_at, self.last_mutation_at) {
            (Some(_), None) => Err("serialized non-empty graph has no last_mutation_at".to_owned()),
            (Some(latest), Some(last)) if latest > last => Err(format!(
                "serialized state timestamp {latest} is later than last_mutation_at {last}"
            )),
            _ => Ok(()),
        }
    }
}
