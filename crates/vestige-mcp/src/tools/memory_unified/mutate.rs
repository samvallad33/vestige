use super::{
    Arc, CognitiveEngine, Modification, Mutex, OutcomeType, Storage, Value, change_delta,
    change_multiplier, json, strata_receipt_id,
};

pub(super) fn execute_feedback_adjust(
    storage: &Arc<Storage>,
    cognitive: &Arc<Mutex<CognitiveEngine>>,
    id: &str,
    reason: Option<&str>,
    claimed_role: Option<&str>,
    promote: bool,
) -> Result<Value, String> {
    let before = storage
        .get_node(id)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("Node not found: {id}"))?;

    let endorsement = if storage.process_actor_did().is_some() {
        Some(if promote {
            storage
                .promote_memory_as_actor(id, claimed_role, "memory")
                .map_err(|e| e.to_string())?
        } else {
            storage
                .demote_memory_as_actor(id, claimed_role, "memory")
                .map_err(|e| e.to_string())?
        })
    } else {
        None
    };
    let node = match &endorsement {
        Some(outcome) => outcome.node.clone(),
        None => {
            if promote {
                storage.promote_memory(id).map_err(|e| e.to_string())?
            } else {
                storage.demote_memory(id).map_err(|e| e.to_string())?
            }
        }
    };
    if !promote {
        let _ = vestige_hook::rules::remove_memory_rules(storage.data_dir(), id);
    }

    if let Ok(mut cog) = cognitive.try_lock() {
        cog.reward_signal.record_outcome(
            id,
            if promote {
                OutcomeType::Helpful
            } else {
                OutcomeType::NotHelpful
            },
        );
        cog.importance_tracker.on_retrieved(id, promote);
        if cog.reconsolidation.is_labile(id) {
            let modif = if promote {
                Modification::StrengthenConnection {
                    target_memory_id: id.to_string(),
                    boost: 0.2,
                }
            } else {
                Modification::AddContext {
                    context: "User reported this memory was wrong/unhelpful".to_string(),
                }
            };
            cog.reconsolidation.apply_modification(id, modif);
        }
    }

    let strata = crate::strata_memory::is_strata_backend(storage.as_ref());
    let (action_name, ret_leg, rent_leg, mult_leg, message) = if promote {
        let msg = if strata {
            format!(
                "Memory promoted under FSRS-6 (Easy). Stability {:.4} -> {:.4}. Reps {} -> {}. Lapses {} -> {}.",
                before.stability,
                node.stability,
                before.reps,
                node.reps,
                before.lapses,
                node.lapses
            )
        } else {
            format!(
                "Memory promoted. It will now surface more often in searches. Retrieval: {:.2} -> {:.2}",
                before.retrieval_strength, node.retrieval_strength
            )
        };
        ("promoted", "+0.20", "+0.10", "1.5x", msg)
    } else {
        let msg = if strata {
            format!(
                "Memory demoted under FSRS-6 (Again). Stability {:.4} -> {:.4}. Reps {} -> {}. Lapses {} -> {}. Not deleted.",
                before.stability,
                node.stability,
                before.reps,
                node.reps,
                before.lapses,
                node.lapses
            )
        } else {
            format!(
                "Memory demoted. Better alternatives will now surface instead. Retrieval: {:.2} -> {:.2}",
                before.retrieval_strength, node.retrieval_strength
            )
        };
        ("demoted", "-0.30", "-0.15", "0.5x", msg)
    };

    let mut result = json!({
        "success": true,
        "action": action_name,
        "nodeId": node.id,
        "reason": reason,
        "changes": {
            "retrievalStrength": {
                "before": before.retrieval_strength,
                "after": node.retrieval_strength,
                "delta": change_delta(before.retrieval_strength, node.retrieval_strength, ret_leg, strata)
            },
            "retentionStrength": {
                "before": before.retention_strength,
                "after": node.retention_strength,
                "delta": change_delta(before.retention_strength, node.retention_strength, rent_leg, strata)
            },
            "stability": {
                "before": before.stability,
                "after": node.stability,
                "multiplier": change_multiplier(before.stability, node.stability, mult_leg, strata)
            }
        },
        "message": message,
    });
    if !promote && let Some(obj) = result.as_object_mut() {
        obj.insert(
            "note".to_string(),
            json!(if strata {
                "The memory is not deleted and is still found by its id and tags. Retrievability reads 1.0 right after any review; the lower stability makes it fade faster from here."
            } else {
                "Memory is NOT deleted - it remains searchable but ranks lower."
            }),
        );
    }
    if strata {
        let receipt_id = match &endorsement {
            Some(outcome) => outcome.receipt.receipt_id.clone(),
            None => strata_receipt_id(storage, id)?,
        };
        if let Some(obj) = result.as_object_mut() {
            obj.insert("receiptId".to_string(), json!(receipt_id));
            if let Some(changes) = obj.get_mut("changes").and_then(Value::as_object_mut) {
                changes.insert(
                    "reps".to_string(),
                    json!({"before": before.reps, "after": node.reps}),
                );
                changes.insert(
                    "lapses".to_string(),
                    json!({"before": before.lapses, "after": node.lapses}),
                );
                changes.insert(
                    "difficulty".to_string(),
                    json!({"before": before.difficulty, "after": node.difficulty}),
                );
            }
        }
    }
    if let Some(outcome) = &endorsement
        && let Some(obj) = result.as_object_mut()
    {
        obj.insert(
            "actor".to_string(),
            crate::actor_surface::actor_block(&outcome.endorsement),
        );
        obj.insert(
            "endorsement".to_string(),
            crate::actor_surface::endorsement_block(outcome),
        );
    }
    Ok(result)
}

pub(super) fn preview_content(s: String) -> String {
    if s.chars().count() > 200 {
        let truncated: String = s.chars().take(197).collect();
        format!("{truncated}...")
    } else {
        s
    }
}

pub(super) fn execute_edit(
    storage: &Arc<Storage>,
    id: &str,
    content: Option<String>,
) -> Result<Value, String> {
    let new_content = content.ok_or("Missing 'content' field. Required for edit action.")?;
    if new_content.trim().is_empty() {
        return Err("Content cannot be empty".to_string());
    }
    if new_content.len() > 1_000_000 {
        return Err("Content exceeds maximum size of 1000000 bytes".to_string());
    }
    let unicode_hits = crate::tools::bot_fleet::scan_concealed_unicode(&new_content);
    if let Some(first) = unicode_hits.first() {
        return Err(format!(
            "UNICODE_CONCEALMENT_REJECTED: refused invisible {} ({}) at char offset {} — edit aborted.",
            first.kind, first.codepoint, first.char_offset
        ));
    }

    let old_node = storage
        .get_node(id)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("Memory not found: {id}"))?;

    let old_nt = old_node.node_type.trim().to_ascii_lowercase();
    let old_has_dw = old_node
        .tags
        .iter()
        .any(|t| t == vestige_core::codebase::HAS_DECISION_WHY_TAG);
    if matches!(old_nt.as_str(), "decision" | "pattern" | "rule" | "lesson") || old_has_dw {
        vestige_core::codebase::DecisionWhy::validate_required(&json!({}), &new_content).map_err(
            |missing| {
                format!(
                    "CAUSAL_COMPLETENESS_REJECTED: editing '{}' memory '{id}' requires a complete `[DECISION-WHY]` block ({})",
                    old_node.node_type,
                    missing.join(", ")
                )
            },
        )?;
    }

    let prior_anchors = storage.code_anchors_for_node(id).unwrap_or_default();
    storage
        .update_node_content(id, &new_content)
        .map_err(|e| e.to_string())?;

    let old_preview = preview_content(old_node.content);
    let new_preview = preview_content(new_content);

    let strata = crate::strata_memory::is_strata_backend(storage.as_ref());
    let node_id = if strata {
        storage
            .supersession_pairs()
            .map_err(|e| e.to_string())?
            .into_iter()
            .find(|(old, _)| old == id)
            .map(|(_, successor)| successor)
            .ok_or_else(|| format!("edit did not retire {id}"))?
    } else {
        id.to_string()
    };

    if node_id != id
        && !prior_anchors.is_empty()
        && storage
            .code_anchors_for_node(&node_id)
            .unwrap_or_default()
            .is_empty()
    {
        let migrated: Vec<vestige_core::codebase::CodeAnchor> = prior_anchors
            .into_iter()
            .enumerate()
            .map(|(idx, mut a)| {
                a.id = format!("anc-{node_id}-{idx}");
                a.node_id.clone_from(&node_id);
                a
            })
            .collect();
        let _ = storage.record_code_anchors(&migrated);
    }
    let _ = vestige_hook::rules::remove_memory_rules(storage.data_dir(), id);
    if let Ok(Some(updated_node)) = storage.get_node(&node_id) {
        let stored_scope = crate::strata_memory::read_store(storage.as_ref(), |store| {
            store.get_node(&updated_node.id).map(|n| n.scope)
        })
        .flatten();
        let actual_scope = stored_scope
            .as_deref()
            .unwrap_or(vestige_core::DEFAULT_MEMORY_SCOPE);
        let _ = vestige_hook::rules::upsert_memory_rules(
            storage.data_dir(),
            &updated_node.id,
            &updated_node.content,
            &updated_node.node_type,
            &updated_node.tags,
            actual_scope,
            chrono::Utc::now().timestamp_millis(),
        );
    }
    crate::tools::reflex::sync_offline_lessons_snapshot(storage.as_ref());
    let embedding_status = if strata {
        "refused"
    } else if storage
        .get_node(&node_id)
        .map_err(|e| e.to_string())?
        .is_some_and(|node| node.has_embedding == Some(true))
    {
        "available"
    } else {
        "pending"
    };
    let mut result = json!({
        "success": true,
        "action": "edit",
        "nodeId": node_id,
        "oldContentPreview": old_preview,
        "newContentPreview": new_preview,
        "embeddingStatus": embedding_status,
        "note": if strata {
            "Successor admitted under rule edit. The previous node is retired and stays in the log. Its FSRS card is not copied."
        } else {
            "FSRS state preserved (stability, difficulty, reps, lapses unchanged). Embedding state was invalidated with the content update; regeneration may complete now or in maintenance. Inspect embeddingStatus."
        }
    });
    if strata {
        let receipt_id = strata_receipt_id(storage, &node_id)?;
        if let Some(obj) = result.as_object_mut() {
            obj.insert("supersedes".to_string(), json!(id));
            obj.insert("rule".to_string(), json!("edit"));
            obj.insert("receiptId".to_string(), json!(receipt_id));
        }
    }
    Ok(result)
}
