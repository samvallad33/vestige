use super::{
    ContextPattern, DateTime, Duration, EVENT_FIELDS, MAX_DURATION_MINUTES, MAX_TRIGGER_BRANCHES,
    MAX_TRIGGER_DEPTH, MAX_TRIGGER_NODES, ProspectiveTrigger, RecurrencePattern, TriggerPattern,
    TriggerSpec, Utc, Value, json, normalize_text, parse_rfc3339, recurrence_minutes,
};

impl TriggerSpec {
    pub(super) fn inferred_type(&self) -> &str {
        if self.recurrence.is_some() {
            "recurring"
        } else if !self.all_of.is_empty() || !self.any_of.is_empty() {
            "compound"
        } else if self.activity.is_some() {
            "activity"
        } else if self.condition.is_some() {
            "event"
        } else if self.codebase.is_some() || self.file_pattern.is_some() || self.topic.is_some() {
            "context"
        } else {
            "time"
        }
    }

    pub(super) fn normalize(
        &mut self,
        now: DateTime<Utc>,
        depth: usize,
        nodes: &mut usize,
    ) -> Result<(), String> {
        if depth > MAX_TRIGGER_DEPTH {
            return Err(format!(
                "Trigger nesting exceeds maximum depth {MAX_TRIGGER_DEPTH}"
            ));
        }
        *nodes += 1;
        if *nodes > MAX_TRIGGER_NODES {
            return Err(format!(
                "Trigger contains more than {MAX_TRIGGER_NODES} total nodes"
            ));
        }
        for (value, field) in [
            (&mut self.codebase, "codebase"),
            (&mut self.file_pattern, "file_pattern"),
            (&mut self.topic, "topic"),
            (&mut self.condition, "condition"),
            (&mut self.activity, "activity"),
        ] {
            normalize_text(value, field)?;
        }
        let trigger_type = self
            .trigger_type
            .as_deref()
            .unwrap_or_else(|| self.inferred_type())
            .trim()
            .to_ascii_lowercase();
        self.trigger_type = Some(trigger_type.clone());

        match trigger_type.as_str() {
            "time" => {
                if self.at.is_some() == self.in_minutes.is_some() {
                    return Err("Time trigger requires exactly one of 'at' or 'in_minutes'".into());
                }
                if let Some(at) = &self.at {
                    self.at = Some(parse_rfc3339(at, "trigger.at")?.to_rfc3339());
                }
                if self
                    .in_minutes
                    .is_some_and(|m| !(0..=MAX_DURATION_MINUTES).contains(&m))
                {
                    return Err(format!(
                        "'in_minutes' must be between 1 and {MAX_DURATION_MINUTES}"
                    ));
                }
            }
            "context" => {
                if self.codebase.is_none() && self.file_pattern.is_none() && self.topic.is_none() {
                    return Err(
                        "Context trigger requires at least one of 'codebase', 'file_pattern', or 'topic'".into(),
                    );
                }
            }
            "event" if self.condition.is_none() => {
                return Err("Event trigger requires 'condition'".into());
            }
            "activity" if self.activity.is_none() => {
                return Err("Activity trigger requires 'activity'".into());
            }
            "event" | "activity" => {}
            "recurring" => {
                let minutes = recurrence_minutes(
                    self.recurrence
                        .as_ref()
                        .ok_or("Recurring trigger requires 'recurrence'")?,
                )?;
                self.recurrence = Some(json!({ "every_minutes": minutes }));
                let next = if let Some(v) = &self.next_occurrence {
                    parse_rfc3339(v, "trigger.next_occurrence")?
                } else if let Some(v) = &self.at {
                    parse_rfc3339(v, "trigger.at")?
                } else if let Some(delay) = self.in_minutes {
                    if !(1..=MAX_DURATION_MINUTES).contains(&delay) {
                        return Err(format!(
                            "'in_minutes' must be between 1 and {MAX_DURATION_MINUTES}"
                        ));
                    }
                    now + Duration::minutes(delay)
                } else {
                    now + Duration::minutes(minutes)
                };
                self.next_occurrence = Some(next.to_rfc3339());
                if let Some(at) = &self.at {
                    self.at = Some(parse_rfc3339(at, "trigger.at")?.to_rfc3339());
                }
                if let Some(base) = &mut self.base {
                    base.normalize(now, depth + 1, nodes)?;
                } else {
                    *nodes += 1;
                    if *nodes > MAX_TRIGGER_NODES {
                        return Err(format!(
                            "Trigger contains more than {MAX_TRIGGER_NODES} total nodes"
                        ));
                    }
                    self.base = Some(Box::new(Self::time_at(next)));
                }
            }
            "compound" => {
                if self.all_of.is_empty() && self.any_of.is_empty() {
                    return Err("Compound trigger requires non-empty 'all_of' or 'any_of'".into());
                }
                if self.all_of.len() > MAX_TRIGGER_BRANCHES
                    || self.any_of.len() > MAX_TRIGGER_BRANCHES
                {
                    return Err(format!(
                        "Each compound branch list is limited to {MAX_TRIGGER_BRANCHES} triggers"
                    ));
                }
                for child in self.all_of.iter_mut().chain(self.any_of.iter_mut()) {
                    child.normalize(now, depth + 1, nodes)?;
                }
            }
            other => {
                return Err(format!(
                    "Unknown trigger type '{other}'. Valid types: time, context, event, activity, recurring, compound"
                ));
            }
        }
        Ok(())
    }

    pub(super) fn to_prospective(
        &self,
        created_at: DateTime<Utc>,
    ) -> Result<ProspectiveTrigger, String> {
        match self.trigger_type.as_deref().unwrap_or("time") {
            "time" => {
                if let Some(at) = &self.at {
                    Ok(ProspectiveTrigger::TimeBased {
                        at: parse_rfc3339(at, "trigger.at")?,
                    })
                } else if let Some(minutes) = self.in_minutes {
                    Ok(ProspectiveTrigger::DurationBased {
                        after: Duration::minutes(minutes),
                        trigger_at: Some(created_at + Duration::minutes(minutes)),
                    })
                } else {
                    Err("Stored time trigger has no time".into())
                }
            }
            "context" => {
                let mut all = Vec::new();
                if let Some(v) = &self.codebase {
                    all.push(ContextPattern::InCodebase(v.clone()));
                }
                if let Some(v) = &self.file_pattern {
                    all.push(ContextPattern::FilePattern(v.clone()));
                }
                if let Some(v) = &self.topic {
                    all.push(ContextPattern::TopicActive(v.clone()));
                }
                let context_match = if all.len() == 1
                    && let Some(single) = all.pop()
                {
                    single
                } else {
                    ContextPattern::Composite {
                        all,
                        any: Vec::new(),
                    }
                };
                Ok(ProspectiveTrigger::ContextBased { context_match })
            }
            "event" => {
                let condition = self
                    .condition
                    .clone()
                    .ok_or("Stored event has no condition")?;
                Ok(ProspectiveTrigger::EventBased {
                    pattern: TriggerPattern::exact(condition.trim()),
                    condition,
                })
            }
            "activity" => {
                let activity = self
                    .activity
                    .clone()
                    .ok_or("Stored activity has no activity")?;
                let key = self.condition.clone().unwrap_or_else(|| activity.clone());
                Ok(ProspectiveTrigger::ActivityBased {
                    activity,
                    completion_pattern: TriggerPattern::exact(key.trim()),
                })
            }
            "recurring" => {
                let minutes = recurrence_minutes(
                    self.recurrence
                        .as_ref()
                        .ok_or("Stored recurrence has no cadence")?,
                )?;
                let next = self
                    .next_occurrence
                    .as_deref()
                    .ok_or("Stored recurrence has no next occurrence")?;
                Ok(ProspectiveTrigger::Recurring {
                    base: Box::new(
                        self.base
                            .as_ref()
                            .ok_or("Stored recurrence has no base")?
                            .to_prospective(created_at)?,
                    ),
                    recurrence: RecurrencePattern::EveryMinutes(minutes),
                    next_occurrence: Some(parse_rfc3339(next, "trigger.next_occurrence")?),
                })
            }
            "compound" => Ok(ProspectiveTrigger::Compound {
                all_of: self
                    .all_of
                    .iter()
                    .map(|t| t.to_prospective(created_at))
                    .collect::<Result<_, _>>()?,
                any_of: self
                    .any_of
                    .iter()
                    .map(|t| t.to_prospective(created_at))
                    .collect::<Result<_, _>>()?,
            }),
            other => Err(format!("Unsupported stored trigger type '{other}'")),
        }
    }

    pub(super) fn from_prospective(trigger: &ProspectiveTrigger) -> Self {
        match trigger {
            ProspectiveTrigger::TimeBased { at } => Self::time_at(*at),
            ProspectiveTrigger::DurationBased { after, .. } => Self {
                trigger_type: Some("time".into()),
                in_minutes: Some(after.num_minutes().max(1)),
                ..Self::default()
            },
            ProspectiveTrigger::EventBased { condition, .. } => Self {
                trigger_type: Some("event".into()),
                condition: Some(condition.clone()),
                ..Self::default()
            },
            ProspectiveTrigger::ContextBased { context_match } => {
                Self::from_context_pattern(context_match)
            }
            ProspectiveTrigger::ActivityBased {
                activity,
                completion_pattern,
            } => Self {
                trigger_type: Some("activity".into()),
                activity: Some(activity.clone()),
                condition: match completion_pattern {
                    TriggerPattern::Exact(key) if key != activity => Some(key.clone()),
                    _ => None,
                },
                ..Self::default()
            },
            ProspectiveTrigger::Recurring {
                base,
                recurrence,
                next_occurrence,
            } => {
                let minutes = match recurrence {
                    RecurrencePattern::EveryMinutes(v) => *v,
                    RecurrencePattern::EveryHours(v) => v.saturating_mul(60),
                    RecurrencePattern::Daily { .. } => 1_440,
                    RecurrencePattern::Weekly { .. } => 10_080,
                    RecurrencePattern::Monthly { .. } => 43_200,
                    RecurrencePattern::Custom { interval } => interval.num_minutes(),
                };
                Self {
                    trigger_type: Some("recurring".into()),
                    recurrence: Some(json!({ "every_minutes": minutes.max(1) })),
                    base: Some(Box::new(Self::from_prospective(base))),
                    next_occurrence: next_occurrence.map(|v| v.to_rfc3339()),
                    ..Self::default()
                }
            }
            ProspectiveTrigger::Compound { all_of, any_of } => Self {
                trigger_type: Some("compound".into()),
                all_of: all_of.iter().map(Self::from_prospective).collect(),
                any_of: any_of.iter().map(Self::from_prospective).collect(),
                ..Self::default()
            },
        }
    }

    pub(super) fn from_context_pattern(pattern: &ContextPattern) -> Self {
        match pattern {
            ContextPattern::InCodebase(v) => Self {
                trigger_type: Some("context".into()),
                codebase: Some(v.clone()),
                ..Self::default()
            },
            ContextPattern::FilePattern(v) => Self {
                trigger_type: Some("context".into()),
                file_pattern: Some(v.clone()),
                ..Self::default()
            },
            ContextPattern::TopicActive(v) => Self {
                trigger_type: Some("context".into()),
                topic: Some(v.clone()),
                ..Self::default()
            },
            ContextPattern::UserMode(v) => Self {
                trigger_type: Some("event".into()),
                condition: Some(v.clone()),
                ..Self::default()
            },
            ContextPattern::Composite { all, any } => Self {
                trigger_type: Some("compound".into()),
                all_of: all.iter().map(Self::from_context_pattern).collect(),
                any_of: any.iter().map(Self::from_context_pattern).collect(),
                ..Self::default()
            },
        }
    }

    pub(super) fn time_at(at: DateTime<Utc>) -> Self {
        Self {
            trigger_type: Some("time".into()),
            at: Some(at.to_rfc3339()),
            ..Self::default()
        }
    }

    pub(super) fn exact_handles(&self, rows: &mut Vec<Value>) {
        let mut row =
            |field: &str, value: &str| rows.push(json!({ "field": field, "equals": value.trim() }));
        match self
            .trigger_type
            .as_deref()
            .unwrap_or_else(|| self.inferred_type())
        {
            "event" => {
                if let Some(key) = &self.condition {
                    row(EVENT_FIELDS, key);
                }
            }
            "activity" => {
                if let Some(key) = self.condition.as_ref().or(self.activity.as_ref()) {
                    row(EVENT_FIELDS, key);
                }
            }
            "context" => {
                if let Some(name) = &self.codebase {
                    row("context.codebase", name);
                }
                if let Some(path) = &self.file_pattern {
                    row("context.file", path);
                }
                if let Some(topic) = &self.topic {
                    row("context.topics[]", topic);
                }
            }
            "recurring" => {
                if let Some(base) = &self.base {
                    base.exact_handles(rows);
                }
            }
            "compound" => {
                for child in self.all_of.iter().chain(self.any_of.iter()) {
                    child.exact_handles(rows);
                }
            }
            _ => {}
        }
    }
}
