use super::{
    AttentionEvent, BTreeSet, COMPACTION_HIGH_WATERMARK, COMPACTION_LOW_WATERMARK, DateTime,
    Duration, EvaluationRecord, IntentionGraph, MAX_ATTENTION_EVENTS, PlanLifecycle, Readiness,
    Requirement, Utc, Value, json, stable_digest,
};

impl IntentionGraph {
    pub(super) fn maybe_enqueue_attention(
        &mut self,
        record: &EvaluationRecord,
        now: DateTime<Utc>,
    ) -> Result<(), String> {
        let plan = self
            .plans
            .get(&record.snapshot.plan_id)
            .ok_or_else(|| format!("unknown plan '{}'", record.snapshot.plan_id))?;
        let requirement_states: Vec<Value> = record
            .snapshot
            .requirements
            .iter()
            .map(|r| json!({ "requirement_id": r.requirement_id, "state": r.state }))
            .collect();
        let fingerprint = stable_digest(&json!({
            "plan_id": record.snapshot.plan_id,
            "plan_version": record.snapshot.plan_version,
            "lifecycle": record.snapshot.lifecycle,
            "readiness": record.snapshot.readiness,
            "requirement_states": requirement_states,
        }))?;
        if self.attention_queue.values().any(|e| {
            e.plan_id == record.snapshot.plan_id
                && e.superseded_at.is_none()
                && e.fingerprint == fingerprint
        }) {
            return Ok(());
        }
        for event in self.attention_queue.values_mut().filter(|e| {
            e.plan_id == record.snapshot.plan_id
                && e.superseded_at.is_none()
                && e.fingerprint != fingerprint
        }) {
            event.superseded_at = Some(now);
        }
        if !matches!(
            record.snapshot.lifecycle,
            PlanLifecycle::Disputed | PlanLifecycle::Active
        ) {
            return Ok(());
        }
        if self.attention_queue.len() >= MAX_ATTENTION_EVENTS {
            return Err(format!(
                "attention event limit of {MAX_ATTENTION_EVENTS} reached"
            ));
        }
        let sequence = self
            .attention_sequence_by_plan
            .get(&record.snapshot.plan_id)
            .copied()
            .unwrap_or(0)
            .checked_add(1)
            .ok_or_else(|| {
                format!(
                    "attention sequence overflow for plan '{}'",
                    record.snapshot.plan_id
                )
            })?;
        let queue_id = format!(
            "attn_{}",
            stable_digest(&json!({
                "plan_id": record.snapshot.plan_id,
                "fingerprint": fingerprint,
                "sequence": sequence,
            }))?
        );
        let interval = Duration::seconds(
            i64::try_from(plan.current().min_attention_interval_seconds).unwrap_or(i64::MAX),
        );
        let deliver_after = match plan.last_attention_acknowledged_at {
            Some(last) => last
                .checked_add_signed(interval)
                .ok_or_else(|| "attention interval exceeds timestamp range".to_owned())?
                .max(now),
            None => now,
        };
        let reason = if record.snapshot.lifecycle == PlanLifecycle::Disputed {
            "previously fulfilled completion evidence is disputed".to_owned()
        } else if record.snapshot.readiness == Readiness::Ready {
            "plan requirements are ready".to_owned()
        } else {
            format!("plan readiness is {:?}", record.snapshot.readiness).to_lowercase()
        };
        let plan_priority = plan.current().priority;
        if self.attention_queue.len() >= COMPACTION_HIGH_WATERMARK {
            self.compact_attention_queue();
        }
        self.attention_queue.insert(
            queue_id.clone(),
            AttentionEvent {
                queue_id,
                fingerprint,
                plan_id: record.snapshot.plan_id.clone(),
                priority: plan_priority,
                created_at: now,
                deliver_after,
                reason,
                acknowledged_at: None,
                superseded_at: None,
            },
        );
        self.attention_sequence_by_plan
            .insert(record.snapshot.plan_id.clone(), sequence);
        Ok(())
    }

    /// 75% high-watermark spillover compaction for `observation_receipts`: evicts oldest
    /// `(source_revision, event_id)` receipts down to `COMPACTION_LOW_WATERMARK` (`8_192`).
    pub(super) fn compact_observation_receipts(&mut self) {
        let excess = self
            .observation_receipts
            .len()
            .saturating_sub(COMPACTION_LOW_WATERMARK);
        if excess == 0 {
            return;
        }
        let mut keys: Vec<(u64, String)> = self
            .observation_receipts
            .iter()
            .map(|(k, v)| (v.source_revision, k.clone()))
            .collect();
        keys.sort();
        for (_, key) in keys.into_iter().take(excess) {
            if self.observation_receipts.remove(&key).is_some() {
                self.archived_receipts_count = self.archived_receipts_count.saturating_add(1);
            }
        }
    }

    /// 75% high-watermark spillover compaction for `evaluations`: evicts oldest
    /// `(evaluated_at, label)` snapshots down to `COMPACTION_LOW_WATERMARK`.
    pub(super) fn compact_evaluations(&mut self) {
        let excess = self
            .evaluations
            .len()
            .saturating_sub(COMPACTION_LOW_WATERMARK);
        if excess == 0 {
            return;
        }
        let mut keys: Vec<(DateTime<Utc>, String)> = self
            .evaluations
            .iter()
            .map(|(k, v)| (v.evaluated_at, k.clone()))
            .collect();
        keys.sort();
        for (_, key) in keys.into_iter().take(excess) {
            if self.evaluations.remove(&key).is_some() {
                self.archived_evaluations_count = self.archived_evaluations_count.saturating_add(1);
            }
        }
    }

    /// 75% high-watermark spillover compaction for `attention_queue`: prefers evicting
    /// acknowledged/superseded events first, then oldest `(created_at, queue_id)`.
    pub(super) fn compact_attention_queue(&mut self) {
        let excess = self
            .attention_queue
            .len()
            .saturating_sub(COMPACTION_LOW_WATERMARK);
        if excess == 0 {
            return;
        }
        let mut keys: Vec<(bool, DateTime<Utc>, String)> = self
            .attention_queue
            .iter()
            .map(|(k, v)| {
                let is_active = v.acknowledged_at.is_none() && v.superseded_at.is_none();
                (is_active, v.created_at, k.clone())
            })
            .collect();
        // `false` (resolved/archived) sorts before `true` (active), so active events stay protected.
        keys.sort();
        for (_, _, key) in keys.into_iter().take(excess) {
            if self.attention_queue.remove(&key).is_some() {
                self.archived_attention_count = self.archived_attention_count.saturating_add(1);
            }
        }
    }

    pub(super) fn dependent_closure(&self, mut affected: BTreeSet<String>) -> BTreeSet<String> {
        loop {
            let mut changed = false;
            for (plan_id, plan) in &self.plans {
                if !affected.contains(plan_id)
                    && plan.current().requirements.iter().any(|r| {
                        r.prerequisite_plan_id()
                            .is_some_and(|p| affected.contains(p))
                    })
                {
                    affected.insert(plan_id.clone());
                    changed = true;
                }
            }
            if !changed {
                return affected;
            }
        }
    }

    pub(super) fn topological_plan_ids(&self, plan_ids: &BTreeSet<String>) -> Vec<String> {
        let mut visited = BTreeSet::new();
        let mut ordered = Vec::with_capacity(plan_ids.len());
        for plan_id in plan_ids {
            self.visit_topological(plan_ids, plan_id, &mut visited, &mut ordered);
        }
        ordered
    }

    pub(super) fn visit_topological(
        &self,
        plan_ids: &BTreeSet<String>,
        plan_id: &str,
        visited: &mut BTreeSet<String>,
        ordered: &mut Vec<String>,
    ) {
        if !visited.insert(plan_id.to_owned()) {
            return;
        }
        if let Some(plan) = self.plans.get(plan_id) {
            for prereq in plan
                .current()
                .requirements
                .iter()
                .filter_map(Requirement::prerequisite_plan_id)
                .filter(|p| plan_ids.contains(*p))
            {
                self.visit_topological(plan_ids, prereq, visited, ordered);
            }
        }
        ordered.push(plan_id.to_owned());
    }

    pub(super) fn validate_dependency_graph(
        &self,
        candidate_id: &str,
        candidate_requirements: &[Requirement],
    ) -> Result<(), String> {
        for prereq in candidate_requirements
            .iter()
            .filter_map(Requirement::prerequisite_plan_id)
        {
            if !self.plans.contains_key(prereq) {
                return Err(format!(
                    "plan '{candidate_id}' references unknown prerequisite plan '{prereq}'"
                ));
            }
        }
        let mut visiting = BTreeSet::new();
        let mut visited = BTreeSet::new();
        if self.has_dependency_cycle(
            candidate_id,
            candidate_requirements,
            candidate_id,
            &mut visiting,
            &mut visited,
        ) {
            return Err(format!(
                "plan '{candidate_id}' would introduce a prerequisite cycle"
            ));
        }
        Ok(())
    }

    pub(super) fn has_dependency_cycle(
        &self,
        candidate_id: &str,
        candidate_requirements: &[Requirement],
        current: &str,
        visiting: &mut BTreeSet<String>,
        visited: &mut BTreeSet<String>,
    ) -> bool {
        if !visiting.insert(current.to_owned()) {
            return true;
        }
        if visited.contains(current) {
            visiting.remove(current);
            return false;
        }
        let requirements: &[Requirement] = if current == candidate_id {
            candidate_requirements
        } else if let Some(plan) = self.plans.get(current) {
            &plan.current().requirements
        } else {
            visiting.remove(current);
            visited.insert(current.to_owned());
            return false;
        };
        for prereq in requirements
            .iter()
            .filter_map(Requirement::prerequisite_plan_id)
        {
            if self.has_dependency_cycle(
                candidate_id,
                candidate_requirements,
                prereq,
                visiting,
                visited,
            ) {
                return true;
            }
        }
        visiting.remove(current);
        visited.insert(current.to_owned());
        false
    }

    pub(super) fn queue_partition(&self, now: DateTime<Utc>) -> Value {
        let mut pending: Vec<&AttentionEvent> = self
            .attention_queue
            .values()
            .filter(|e| e.acknowledged_at.is_none() && e.superseded_at.is_none())
            .collect();
        pending.sort_by(|a, b| {
            b.priority
                .cmp(&a.priority)
                .then_with(|| a.deliver_after.cmp(&b.deliver_after))
                .then_with(|| a.queue_id.cmp(&b.queue_id))
        });
        let (deliverable, withheld): (Vec<_>, Vec<_>) =
            pending.into_iter().partition(|e| e.deliver_after <= now);
        json!({
            "deliverable_queue_ids": deliverable.iter().map(|e| e.queue_id.as_str()).collect::<Vec<_>>(),
            "withheld_queue_ids": withheld.iter().map(|e| e.queue_id.as_str()).collect::<Vec<_>>(),
            "pending_count": deliverable.len() + withheld.len(),
        })
    }
}
