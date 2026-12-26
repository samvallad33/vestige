use super::{
    Arc, Duration, IntentionRecord, MAX_DURATION_MINUTES, MAX_LIST_LIMIT, ProspectiveTrigger,
    Storage, TriggerSpec, UnifiedIntentionArgs, Utc, Value, attach_write_receipt,
    in_requested_scope, json, priority_label, requested_scope, trigger_matching,
};

pub(super) fn execute_update(
    storage: &Arc<Storage>,
    args: &UnifiedIntentionArgs,
) -> Result<Value, String> {
    let intention_id = args.id.as_ref().ok_or("Missing 'id' for update action")?;
    let status = args
        .status
        .as_ref()
        .ok_or("Missing 'status' for update action")?;

    if let Some(req_scope) = requested_scope(args) {
        let Some(current) = storage
            .get_intention(intention_id)
            .map_err(|e| e.to_string())?
        else {
            return Err(format!("Intention not found: {intention_id}"));
        };
        if current.effective_scope() != req_scope {
            return Err(format!(
                "Intention not found in scope '{req_scope}': {intention_id}"
            ));
        }
    }

    match status.as_str() {
        "complete" | "cancel" => {
            let (stored, msg) = if status == "complete" {
                ("fulfilled", "Intention marked as complete")
            } else {
                ("cancelled", "Intention cancelled")
            };
            if !storage
                .update_intention_status(intention_id, stored)
                .map_err(|e| e.to_string())?
            {
                return Err(format!("Intention not found: {intention_id}"));
            }
            let mut response = json!({
                "success": true,
                "action": "update",
                "status": status,
                "message": msg,
                "intentionId": intention_id,
            });
            attach_write_receipt(storage, &mut response, intention_id);
            Ok(response)
        }
        "snooze" => {
            let minutes = args.snooze_minutes.unwrap_or(30);
            if !(1..=MAX_DURATION_MINUTES).contains(&minutes) {
                return Err(format!(
                    "'snooze_minutes' must be between 1 and {MAX_DURATION_MINUTES}"
                ));
            }
            let snooze_until = Utc::now() + Duration::minutes(minutes);
            if let Some(current) = storage
                .get_intention(intention_id)
                .map_err(|e| e.to_string())?
                && matches!(current.status.as_str(), "fulfilled" | "cancelled")
            {
                return Err(format!(
                    "Intention {intention_id} is already {} and cannot be snoozed",
                    current.status
                ));
            }
            if !storage
                .snooze_intention(intention_id, snooze_until)
                .map_err(|e| e.to_string())?
            {
                return Err(format!("Intention not found: {intention_id}"));
            }
            let mut response = json!({
                "success": true,
                "action": "update",
                "status": "snooze",
                "message": format!("Intention snoozed for {minutes} minutes"),
                "intentionId": intention_id,
                "snoozedUntil": snooze_until.to_rfc3339(),
            });
            attach_write_receipt(storage, &mut response, intention_id);
            Ok(response)
        }
        _ => Err(format!(
            "Unknown status: '{status}'. Valid statuses are: complete, snooze, cancel"
        )),
    }
}

pub(super) fn execute_list(
    storage: &Arc<Storage>,
    args: &UnifiedIntentionArgs,
) -> Result<Value, String> {
    let filter_status = args.filter_status.as_deref().unwrap_or("active");
    let group = |status: &str| -> Result<Vec<IntentionRecord>, String> {
        let mut rows = if status == "active" {
            storage.get_active_intentions()
        } else {
            storage.get_intentions_by_status(status)
        }
        .map_err(|e| e.to_string())?;
        rows.sort_by(intention_order);
        Ok(rows)
    };
    let intentions = if filter_status == "all" {
        let mut all = group("active")?;
        for status in ["fulfilled", "cancelled", "snoozed"] {
            all.extend(group(status)?);
        }
        all
    } else {
        group(filter_status)?
    };

    let scope = requested_scope(args);
    let requested_limit = args.limit.unwrap_or(20);
    if !(1..=MAX_LIST_LIMIT).contains(&requested_limit) {
        return Err(format!("'limit' must be between 1 and {MAX_LIST_LIMIT}"));
    }
    let Ok(limit) = usize::try_from(requested_limit) else {
        return Err(format!("'limit' must be between 1 and {MAX_LIST_LIMIT}"));
    };
    let now = Utc::now();

    let items: Vec<Value> = intentions
        .into_iter()
        .filter(|i| in_requested_scope(i, scope))
        .take(limit)
        .map(|i| {
            let mut item = json!({
                "id": i.id,
                "description": i.content,
                "status": i.status,
                "triggerType": i.trigger_type,
                "trigger": serde_json::from_str::<Value>(&i.trigger_data).unwrap_or(Value::Null),
                "priority": priority_label(i.priority),
                "createdAt": i.created_at.to_rfc3339(),
                "deadline": i.deadline.map(|d| d.to_rfc3339()),
                "isOverdue": i.deadline.is_some_and(|d| d < now),
                "snoozedUntil": i.snoozed_until.map(|d| d.to_rfc3339()),
            });
            if let Some(obj) = item.as_object_mut() {
                if let Err(reason) = stored_prospective_trigger(&i) {
                    obj.insert("invalid_trigger".into(), Value::String(reason));
                }
                if let Some(matching) = trigger_matching(&i) {
                    obj.insert("triggerMatching".into(), matching);
                }
            }
            item
        })
        .collect();

    Ok(json!({
        "action": "list",
        "intentions": items,
        "total": items.len(),
        "status": filter_status,
        "order": if filter_status == "all" {
            "status group (active, fulfilled, cancelled, snoozed), then priority desc, createdAt asc, id asc"
        } else {
            "priority desc, createdAt asc, id asc"
        },
    }))
}

pub(super) fn intention_order(a: &IntentionRecord, b: &IntentionRecord) -> std::cmp::Ordering {
    b.priority
        .cmp(&a.priority)
        .then(a.created_at.cmp(&b.created_at))
        .then(a.id.cmp(&b.id))
}

pub(crate) fn stored_prospective_trigger(
    intention: &IntentionRecord,
) -> Result<Option<ProspectiveTrigger>, String> {
    if intention.trigger_type == "manual" && intention.trigger_data.trim() == "{}" {
        return Ok(None);
    }
    let mut spec: TriggerSpec = serde_json::from_str(&intention.trigger_data)
        .map_err(|e| format!("Stored trigger JSON is invalid: {e}"))?;
    let mut nodes = 0;
    spec.normalize(intention.created_at, 1, &mut nodes)?;
    spec.to_prospective(intention.created_at)
        .map(Some)
        .map_err(|e| format!("Stored trigger is not evaluable: {e}"))
}
