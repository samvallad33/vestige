use super::{
    Arc, Duration, HashSet, IntentionRecord, MAX_CONTEXT_ITEMS, MAX_DURATION_MINUTES,
    MAX_LIST_LIMIT, MAX_ONE_SHOT_REMINDERS, MAX_TRIGGER_TEXT_BYTES,
    MIN_ONE_SHOT_REMINDER_INTERVAL_MINUTES, NO_TRIGGER_NOTE, ProspectiveContext, Storage,
    TriggerSpec, UnifiedIntentionArgs, Utc, Uuid, Value, in_requested_scope, intention_order, json,
    parse_rfc3339, priority_label, requested_scope, timestamp, trigger_matching,
};

pub(super) fn validate_inputs(args: &UnifiedIntentionArgs) -> Result<(), String> {
    if let Some(scope) = args.scope.as_deref() {
        let trimmed = scope.trim();
        if trimmed.is_empty() || trimmed.len() > 200 || trimmed.chars().any(char::is_control) {
            return Err(
                "Invalid scope: expected a non-empty identifier of at most 200 visible characters"
                    .into(),
            );
        }
    }
    if args
        .limit
        .is_some_and(|l| !(1..=MAX_LIST_LIMIT).contains(&l))
    {
        return Err(format!("limit must be between 1 and {MAX_LIST_LIMIT}"));
    }
    if args
        .snooze_minutes
        .is_some_and(|m| !(1..=MAX_DURATION_MINUTES).contains(&m))
    {
        return Err(format!(
            "snooze_minutes must be between 1 and {MAX_DURATION_MINUTES}"
        ));
    }
    if args
        .priority
        .as_deref()
        .is_some_and(|p| !["low", "normal", "high", "critical"].contains(&p))
    {
        return Err("Unknown priority; use low|normal|high|critical".into());
    }
    if args
        .filter_status
        .as_deref()
        .is_some_and(|p| !["active", "fulfilled", "cancelled", "snoozed", "all"].contains(&p))
    {
        return Err("Unknown filter_status; use active|fulfilled|cancelled|snoozed|all".into());
    }
    if let Some(deadline) = &args.deadline {
        timestamp(deadline, "deadline")?;
    }
    if let Some(time) = args
        .context
        .as_ref()
        .and_then(|c| c.current_time.as_deref())
    {
        timestamp(time, "context.current_time")?;
    }
    if let Some(trigger) = &args.trigger {
        if trigger.at.is_some() && trigger.in_minutes.is_some() {
            return Err("Specify only one of trigger.at and trigger.in_minutes".into());
        }
        if let Some(at) = &trigger.at {
            timestamp(at, "trigger.at")?;
        }
        if trigger
            .in_minutes
            .is_some_and(|m| !(0..=MAX_DURATION_MINUTES).contains(&m))
        {
            return Err(format!(
                "trigger.in_minutes must be between 0 and {MAX_DURATION_MINUTES}"
            ));
        }
        for text in [
            &trigger.codebase,
            &trigger.file_pattern,
            &trigger.topic,
            &trigger.condition,
        ]
        .into_iter()
        .flatten()
        {
            if text.trim().is_empty() {
                return Err("Trigger constraints must not be empty".into());
            }
        }
        let mut normalized = trigger.clone();
        let mut nodes = 0;
        normalized.normalize(Utc::now(), 1, &mut nodes)?;
    }
    Ok(())
}

pub(super) fn attach_write_receipt(storage: &Arc<Storage>, body: &mut Value, id: &str) {
    if let Ok(Some(receipt)) = storage.get_receipt(id)
        && let Some(obj) = body.as_object_mut()
    {
        obj.insert(
            "receiptId".into(),
            Value::String(receipt.receipt_id.clone()),
        );
        obj.insert(
            "receipt".into(),
            serde_json::to_value(receipt).unwrap_or(Value::Null),
        );
    }
}

pub(super) fn execute_set(
    storage: &Arc<Storage>,
    args: &UnifiedIntentionArgs,
) -> Result<Value, String> {
    let description = args
        .description
        .as_ref()
        .ok_or("Missing 'description' for set action")?;
    if description.trim().is_empty() {
        return Err("Description cannot be empty".into());
    }
    if description.len() > 100_000 {
        return Err("Description too large (max 100KB)".into());
    }
    if let Some(first) = crate::tools::bot_fleet::scan_concealed_unicode(description).first() {
        return Err(format!(
            "UNICODE_CONCEALMENT_REJECTED: refused invisible {} ({}) in intention description at char offset {}",
            first.kind, first.codepoint, first.char_offset
        ));
    }

    let now = Utc::now();
    let id = Uuid::new_v4().to_string();
    let mut normalized_trigger = args.trigger.clone();
    let (trigger_type, trigger_data, trigger_at, next_occurrence) =
        if let Some(trigger) = &mut normalized_trigger {
            let mut nodes = 0;
            trigger.normalize(now, 1, &mut nodes)?;
            let trigger_type = trigger
                .trigger_type
                .clone()
                .ok_or("normalization did not assign trigger type")?;
            let trigger_at = if trigger_type == "time" {
                if let Some(at) = &trigger.at {
                    Some(parse_rfc3339(at, "trigger.at")?)
                } else {
                    trigger.in_minutes.map(|m| now + Duration::minutes(m))
                }
            } else {
                None
            };
            let next_occurrence = trigger
                .next_occurrence
                .as_deref()
                .map(|v| parse_rfc3339(v, "trigger.next_occurrence"))
                .transpose()?;
            let data = serde_json::to_string(trigger)
                .map_err(|e| format!("Failed to encode trigger: {e}"))?;
            (trigger_type, data, trigger_at, next_occurrence)
        } else {
            ("manual".to_string(), "{}".to_string(), None, None)
        };

    let priority = match args.priority.as_deref() {
        Some("low") => 1,
        Some("high") => 3,
        Some("critical") => 4,
        _ => 2,
    };
    let deadline = args
        .deadline
        .as_deref()
        .map(|v| parse_rfc3339(v, "deadline"))
        .transpose()?;
    let scope = requested_scope(args).map(str::to_string);

    let record = IntentionRecord {
        id: id.clone(),
        content: description.clone(),
        trigger_type,
        trigger_data,
        priority,
        status: "active".to_string(),
        created_at: now,
        deadline,
        fulfilled_at: None,
        reminder_count: 0,
        last_reminded_at: None,
        notes: None,
        tags: Vec::new(),
        related_memories: Vec::new(),
        snoozed_until: None,
        source_type: "mcp".to_string(),
        source_data: None,
        scope,
    };
    storage.save_intention(&record).map_err(|e| e.to_string())?;

    let mut response = json!({
        "success": true,
        "action": "set",
        "intentionId": id,
        "message": format!("Intention created: {description}"),
        "priority": priority,
        "triggerAt": trigger_at.map(|dt| dt.to_rfc3339()),
        "triggerType": record.trigger_type,
        "trigger": serde_json::from_str::<Value>(&record.trigger_data).unwrap_or(Value::Null),
        "nextOccurrence": next_occurrence.map(|dt| dt.to_rfc3339()),
        "deadline": deadline.map(|dt| dt.to_rfc3339()),
        "scope": record.effective_scope(),
    });
    if let Some(obj) = response.as_object_mut() {
        if let Some(matching) = trigger_matching(&record) {
            obj.insert("triggerMatching".into(), matching);
        }
        if record.trigger_type == "manual" && deadline.is_none() {
            obj.insert("note".into(), Value::String(NO_TRIGGER_NOTE.into()));
        }
    }
    attach_write_receipt(storage, &mut response, &id);
    Ok(response)
}

pub(super) fn execute_check(
    storage: &Arc<Storage>,
    args: &UnifiedIntentionArgs,
) -> Result<Value, String> {
    let now = args
        .context
        .as_ref()
        .and_then(|c| c.current_time.as_deref())
        .map(|v| parse_rfc3339(v, "context.current_time"))
        .transpose()?
        .unwrap_or_else(Utc::now);

    let mut prospective_ctx = ProspectiveContext::new();
    prospective_ctx.timestamp = now;
    if let Some(ctx) = &args.context {
        for (value, field) in [(&ctx.codebase, "codebase"), (&ctx.file, "file")] {
            if value
                .as_ref()
                .is_some_and(|v| v.len() > MAX_TRIGGER_TEXT_BYTES)
            {
                return Err(format!(
                    "'context.{field}' is limited to {MAX_TRIGGER_TEXT_BYTES} bytes"
                ));
            }
        }
        if let Some(topics) = &ctx.topics {
            if topics.len() > MAX_CONTEXT_ITEMS {
                return Err(format!(
                    "'context.topics' is limited to {MAX_CONTEXT_ITEMS} items"
                ));
            }
            if topics.iter().any(|t| t.len() > MAX_TRIGGER_TEXT_BYTES) {
                return Err(format!(
                    "Each context topic is limited to {MAX_TRIGGER_TEXT_BYTES} bytes"
                ));
            }
            prospective_ctx.active_topics.clone_from(topics);
        }
        if ctx.events.len() > MAX_CONTEXT_ITEMS {
            return Err(format!(
                "'context.events' is limited to {MAX_CONTEXT_ITEMS} items"
            ));
        }
        if ctx.events.iter().any(|e| e.len() > MAX_TRIGGER_TEXT_BYTES) {
            return Err(format!(
                "Each context event is limited to {MAX_TRIGGER_TEXT_BYTES} bytes"
            ));
        }
        if let Some(codebase) = &ctx.codebase {
            prospective_ctx.project_name = Some(codebase.clone());
        }
        if let Some(file) = &ctx.file {
            prospective_ctx.active_files = vec![file.clone()];
        }
        prospective_ctx.recent_events.clone_from(&ctx.events);
        if let Some(event) = &ctx.event {
            if event.len() > MAX_TRIGGER_TEXT_BYTES {
                return Err("context.event is too long".into());
            }
            prospective_ctx.recent_events.push(event.trim().to_string());
        }
    }

    let scope = requested_scope(args);
    let mut intentions = storage.get_active_intentions().map_err(|e| e.to_string())?;
    intentions.retain(|i| in_requested_scope(i, scope));
    intentions.sort_by(intention_order);
    let mut snoozed = storage
        .get_intentions_by_status("snoozed")
        .map_err(|e| e.to_string())?;
    snoozed.sort_by(intention_order);
    let seen: HashSet<String> = intentions.iter().map(|i| i.id.clone()).collect();
    for intention in snoozed.into_iter().filter(|i| in_requested_scope(i, scope)) {
        let expired = intention.snoozed_until.is_none_or(|until| now >= until);
        if (expired || args.include_snoozed.unwrap_or(false)) && !seen.contains(&intention.id) {
            intentions.push(intention);
        }
    }

    let mut triggered = Vec::new();
    let mut pending = Vec::new();
    let mut changes = Vec::new();

    for mut intention in intentions {
        let original = intention.clone();
        let mut changed = false;
        let snooze_in_force = intention.snoozed_until.is_some_and(|until| now < until)
            && intention.status == "snoozed";
        if intention.status == "snoozed" && !snooze_in_force {
            intention.status = "active".to_string();
            intention.snoozed_until = None;
            changed = true;
        }

        let (mut trigger, prospective_trigger, invalid_trigger) =
            if intention.trigger_type == "manual" && intention.trigger_data.trim() == "{}" {
                (None, None, None)
            } else {
                match serde_json::from_str::<TriggerSpec>(&intention.trigger_data) {
                    Ok(mut spec) => {
                        let mut nodes = 0;
                        match spec
                            .normalize(intention.created_at, 1, &mut nodes)
                            .and_then(|()| spec.to_prospective(intention.created_at))
                        {
                            Ok(prospective) => (Some(spec), Some(prospective), None),
                            Err(err) => (Some(spec), None, Some(err)),
                        }
                    }
                    Err(err) => (
                        None,
                        None,
                        Some(format!("Stored trigger JSON is invalid: {err}")),
                    ),
                }
            };
        let trigger_matched = !snooze_in_force
            && prospective_trigger.as_ref().is_some_and(|v| {
                v.is_triggered_at(&prospective_ctx, &prospective_ctx.recent_events, now)
            });
        let is_overdue = !snooze_in_force && intention.deadline.is_some_and(|d| d < now);
        let mut advanced_trigger = prospective_trigger;
        let scheduled_recurrence = trigger_matched
            && advanced_trigger.as_mut().is_some_and(|v| {
                v.re_arm_triggered(&prospective_ctx, &prospective_ctx.recent_events, now)
            });
        let within_one_shot_limits = intention.reminder_count < MAX_ONE_SHOT_REMINDERS
            && intention.last_reminded_at.is_none_or(|last| {
                now - last >= Duration::minutes(MIN_ONE_SHOT_REMINDER_INTERVAL_MINUTES)
            });
        let should_deliver =
            (trigger_matched || is_overdue) && (scheduled_recurrence || within_one_shot_limits);

        if should_deliver {
            intention.reminder_count = intention.reminder_count.saturating_add(1);
            intention.last_reminded_at = Some(now);
            changed = true;
            if scheduled_recurrence && let Some(value) = &advanced_trigger {
                let advanced = TriggerSpec::from_prospective(value);
                intention.trigger_type = advanced
                    .trigger_type
                    .clone()
                    .unwrap_or_else(|| intention.trigger_type.clone());
                intention.trigger_data = serde_json::to_string(&advanced)
                    .map_err(|e| format!("Failed to persist recurrence: {e}"))?;
                trigger = Some(advanced);
            }
        }

        let mut item = json!({
            "id": intention.id,
            "description": intention.content,
            "status": intention.status,
            "priority": priority_label(intention.priority),
            "createdAt": intention.created_at.to_rfc3339(),
            "deadline": intention.deadline.map(|d| d.to_rfc3339()),
            "snoozedUntil": intention.snoozed_until.map(|d| d.to_rfc3339()),
            "isOverdue": is_overdue,
            "triggerType": intention.trigger_type,
            "trigger": serde_json::from_str::<Value>(&intention.trigger_data).unwrap_or(Value::Null),
            "reminderCount": intention.reminder_count,
            "nextOccurrence": trigger.as_ref().and_then(|v| v.next_occurrence.clone()),
            "invalid_trigger": invalid_trigger,
        });
        if let Some(matching) = trigger_matching(&intention)
            && let Some(obj) = item.as_object_mut()
        {
            obj.insert("triggerMatching".into(), matching);
        }
        if should_deliver {
            triggered.push(item);
        } else {
            pending.push(item);
        }
        if changed {
            changes.push((original, intention));
        }
    }

    if !changes.is_empty() {
        storage.commit_intention_check(&changes)?;
    }

    let mut response = json!({
        "action": "check",
        "triggered": triggered,
        "pending": pending,
        "checkedAt": now.to_rfc3339(),
    });
    if let Some((_, updated)) = changes.first() {
        attach_write_receipt(storage, &mut response, &updated.id);
    }
    Ok(response)
}
