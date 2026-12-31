use super::{
    AnchorDraft, AnchorStatus, Arc, CodeAnchor, DecisionWhy, Path, RememberArgs, Storage, Utc,
    Value, capture_anchor, collect_context_only_lines, fence_projection_target, json, push_unique,
    register_standing_policies, safe_existing_repo_file, tools,
};

pub(super) struct PostIngestCtx<'a> {
    pub(super) raw_args: &'a Value,
    pub(super) parsed: &'a RememberArgs,
    pub(super) repo_dir_opt: Option<&'a str>,
    pub(super) scope: &'a str,
    pub(super) machine_receipt: bool,
    pub(super) is_control_plane: bool,
    pub(super) is_subagent_quarantined: bool,
    pub(super) content_marks_unverified: bool,
    pub(super) has_rule_proposal: bool,
    pub(super) effective_subagent: &'a str,
    pub(super) anchor_drafts: &'a [AnchorDraft],
    pub(super) supersedes_ids: &'a [String],
    pub(super) closes_ids: &'a [String],
    pub(super) explicit_files_for_intake: &'a [String],
    pub(super) explicit_links: &'a [String],
    pub(super) extracted_file_anchors: &'a [String],
    pub(super) extracted_symbol_anchors: &'a [String],
    pub(super) validated_decision_why: Option<&'a DecisionWhy>,
    pub(super) head_lineage: Option<&'a (String, Option<String>)>,
    pub(super) auto_linked_head_receipt: Option<&'a str>,
    pub(super) cert: strata::gate::BirthCertificate,
    pub(super) ingest_res: Value,
}

pub(super) async fn finalize_fossilize(
    storage: &Arc<Storage>,
    ctx: PostIngestCtx<'_>,
) -> Result<Value, String> {
    let prov_admitted = true;
    let mut new_node_ids = Vec::new();
    if let Some(node_id) = ctx.ingest_res.get("nodeId").and_then(Value::as_str) {
        new_node_ids.push(node_id.to_string());
    } else if let Some(results) = ctx.ingest_res.get("results").and_then(Value::as_array) {
        for item in results {
            if let Some(nid) = item.get("nodeId").and_then(Value::as_str) {
                new_node_ids.push(nid.to_string());
            }
        }
    }

    let mut captured_any_anchors = false;
    let mut warnings: Vec<String> = Vec::new();
    if let Some(repo_root) = ctx.repo_dir_opt
        && Path::new(repo_root).is_dir()
        && !ctx.anchor_drafts.is_empty()
    {
        let root_path = Path::new(repo_root);
        let mut captured_anchors = Vec::new();
        for nid in &new_node_ids {
            for draft in ctx.anchor_drafts {
                if safe_existing_repo_file(root_path, &draft.file_path).is_none() {
                    continue;
                }
                let mut anchor = capture_anchor(nid, root_path, draft);
                if anchor.is_verifiable() {
                    if !ctx.is_subagent_quarantined {
                        anchor.last_status = Some(AnchorStatus::Verified);
                        anchor.last_verified_at = Some(anchor.captured_at);
                    }
                    captured_anchors.push(anchor);
                }
            }
        }
        if !captured_anchors.is_empty() {
            match storage.record_code_anchors(&captured_anchors) {
                Ok(_) => {
                    captured_any_anchors = true;
                }
                Err(err) => {
                    tracing::error!(error = %err, "record_code_anchors failed");
                    warnings.push(format!("record_code_anchors failed: {err}"));
                }
            }
        }
    }

    let mut explicitly_superseded_ids: Vec<String> = Vec::new();
    let mut explicitly_closed_ids: Vec<String> = Vec::new();
    if let Some(primary_new_id) = new_node_ids.first() {
        for old_id in ctx.supersedes_ids {
            if old_id == primary_new_id {
                continue;
            }
            if !captured_any_anchors {
                let prior_anchors = storage.code_anchors_for_node(old_id).unwrap_or_default();
                if !prior_anchors.is_empty() {
                    let migrated: Vec<CodeAnchor> = prior_anchors
                        .into_iter()
                        .enumerate()
                        .map(|(idx, mut a)| {
                            a.id = format!("anc-{primary_new_id}-{idx}");
                            a.node_id.clone_from(primary_new_id);
                            a
                        })
                        .collect();
                    if let Err(err) = storage.record_code_anchors(&migrated) {
                        tracing::error!(old_id = %old_id, error = %err, "migrating code anchors failed");
                        warnings.push(format!("migrating code anchors from {old_id} failed: {err}"));
                    }
                }
            }
            let retired_ok = match crate::strata_memory::supersede_with_successor(
                storage.as_ref(),
                old_id,
                primary_new_id,
            ) {
                Ok(true) => true,
                Ok(false) => match storage.suppress_memory(old_id) {
                    Ok(_) => true,
                    Err(err) => {
                        tracing::error!(old_id = %old_id, error = %err, "suppress_memory fallback failed");
                        warnings.push(format!("suppress_memory fallback for {old_id} failed: {err}"));
                        false
                    }
                },
                Err(err) => {
                    tracing::error!(old_id = %old_id, error = %err, "supersede_with_successor failed");
                    warnings.push(format!("supersede_with_successor for {old_id} failed: {err}"));
                    false
                }
            };
            if retired_ok {
                if let Err(err) =
                    vestige_hook::rules::remove_memory_rules(storage.data_dir(), old_id)
                {
                    tracing::error!(old_id = %old_id, error = %err, "remove_memory_rules failed");
                    warnings.push(format!("remove_memory_rules for {old_id} failed: {err}"));
                }
                crate::cognitive_kernel::on_node_suppressed(storage.as_ref(), old_id);
                explicitly_superseded_ids.push(old_id.clone());
            }
        }
        for close_id in ctx.closes_ids {
            if let Ok(Some(_)) = storage.get_intention(close_id)
                && storage
                    .update_intention_status(close_id, "fulfilled")
                    .is_ok()
            {
                crate::cognitive_kernel::on_node_suppressed(storage.as_ref(), close_id);
                explicitly_closed_ids.push(close_id.clone());
            } else if close_id != primary_new_id
                && matches!(storage.get_node(close_id), Ok(Some(_)))
            {
                let closed_ok = match crate::strata_memory::supersede_with_successor(
                    storage.as_ref(),
                    close_id,
                    primary_new_id,
                ) {
                    Ok(true) => true,
                    Ok(false) => storage.suppress_memory(close_id).is_ok(),
                    Err(_) => false,
                };
                if closed_ok {
                    crate::cognitive_kernel::on_node_suppressed(storage.as_ref(), close_id);
                    explicitly_closed_ids.push(close_id.clone());
                }
            }
        }
    }

    let now_ms = Utc::now().timestamp_millis();
    let mut compiled_rule_ids: Vec<String> = Vec::new();
    let mut enforced_rule_entries: Vec<Value> = Vec::new();
    let mut context_only_lines: Vec<String> = Vec::new();
    let mut proposal_ids: Vec<String> = Vec::new();
    let mut intake_reports = Vec::new();
    let mut all_conflict_holds: Vec<String> = Vec::new();
    let mut auto_superseded_links = Vec::new();
    let mut bootstrapped_rules = false;
    for nid in &new_node_ids {
        if !ctx.effective_subagent.is_empty() {
            let staged_entry = if ctx.content_marks_unverified {
                format!("UNVERIFIED:{nid}")
            } else {
                nid.clone()
            };
            crate::cognitive_kernel::stage_subagent_write(
                storage.as_ref(),
                ctx.effective_subagent,
                &staged_entry,
            );
        }
        if let Ok(Some(node)) = storage.get_node(nid) {
            if node.node_type == "intention" && !ctx.is_subagent_quarantined && prov_admitted {
                let intent_rec = vestige_core::storage::IntentionRecord {
                    id: node.id.clone(),
                    content: node.content.clone(),
                    trigger_type: "context".to_string(),
                    trigger_data: json!({ "tags": node.tags }).to_string(),
                    priority: 2,
                    status: "active".to_string(),
                    created_at: Utc::now(),
                    deadline: None,
                    fulfilled_at: None,
                    reminder_count: 0,
                    last_reminded_at: None,
                    notes: None,
                    tags: node.tags.clone(),
                    related_memories: vec![node.id.clone()],
                    snoozed_until: None,
                    source_type: "fossilize".to_string(),
                    source_data: node.source.clone(),
                    scope: Some(ctx.scope.to_string()),
                };
                if let Err(err) = storage.save_intention(&intent_rec) {
                    tracing::error!(node_id = %node.id, error = %err, "save_intention failed");
                    warnings.push(format!("save_intention for {} failed: {err}", node.id));
                }
            }
            if !ctx.machine_receipt && !ctx.is_subagent_quarantined && prov_admitted {
                if !bootstrapped_rules {
                    crate::tools::reflex::ensure_compiled_rules_bootstrapped(storage.as_ref());
                    bootstrapped_rules = true;
                }
                let compiled = vestige_hook::rules::upsert_memory_rules(
                    storage.data_dir(),
                    &node.id,
                    &node.content,
                    &node.node_type,
                    &node.tags,
                    ctx.scope,
                    now_ms,
                )?;
                for rule in compiled {
                    push_unique(&mut compiled_rule_ids, rule.rule_id.clone());
                    enforced_rule_entries.push(json!({
                        "rule_id": rule.rule_id,
                        "source_memory_id": rule.source_memory_id,
                        "summary": rule.summary,
                        "where": format!("{:?}", rule.surface),
                    }));
                }
                if vestige_hook::rules::is_unapproved_proposal(&node.tags) {
                    push_unique(&mut proposal_ids, node.id.clone());
                } else {
                    collect_context_only_lines(
                        &node.id,
                        &node.content,
                        &node.node_type,
                        &node.tags,
                        ctx.scope,
                        now_ms,
                        &mut context_only_lines,
                    );
                }
            }
            if !ctx.is_subagent_quarantined && prov_admitted {
                let report = crate::cognitive_kernel::compile_ingest_write(
                    storage.as_ref(),
                    &crate::cognitive_kernel::IntakeWriteRequest {
                        node_id: nid,
                        content: &node.content,
                        node_type: &node.node_type,
                        tags: &node.tags,
                        scope: ctx.scope,
                        repo_path: ctx.repo_dir_opt,
                        files: ctx.explicit_files_for_intake,
                    },
                );
                for old_id in &report.auto_superseded_ids {
                    auto_superseded_links.push(json!({
                        "kind": "supersedes",
                        "source": nid,
                        "target": old_id,
                    }));
                }
                for hold in &report.conflict_holds {
                    push_unique(&mut all_conflict_holds, hold.clone());
                }
                intake_reports.push(json!({ "nodeId": nid, "report": report }));
            }
        }
    }
    if !new_node_ids.is_empty()
        || !explicitly_superseded_ids.is_empty()
        || !explicitly_closed_ids.is_empty()
    {
        crate::tools::reflex::sync_offline_lessons_snapshot(storage.as_ref());
    }

    let mut backfill_skipped = 0;
    let mut backfill_errors = Vec::new();
    if !ctx.is_subagent_quarantined {
        for nid in &new_node_ids {
            let node = storage.get_node(nid).map_err(|e| e.to_string())?;
            if !node
                .as_ref()
                .is_some_and(tools::backfill::salience_eligible)
            {
                backfill_skipped += 1;
                continue;
            }
            if let Err(error) = tools::backfill::execute(
                storage,
                Some(json!({
                    "action": "run",
                    "trigger_id": nid,
                    "scope": ctx.scope,
                    "manual": true,
                    "scan_limit": 500,
                })),
            )
            .await
            {
                backfill_errors.push(json!({"trigger_id": nid, "error": error}));
            }
        }
    }
    let backfill_receipts: Vec<_> = storage
        .salience_receipts()
        .map_err(|e| e.to_string())?
        .into_iter()
        .filter(|row| {
            row.get("trigger_id")
                .and_then(Value::as_str)
                .is_some_and(|id| new_node_ids.iter().any(|n| n == id))
        })
        .collect();
    let mut backfilled_handles: Vec<_> = backfill_receipts
        .iter()
        .filter_map(|row| {
            row.get("memory_id")
                .and_then(Value::as_str)
                .map(str::to_owned)
        })
        .collect();
    backfilled_handles.sort();
    backfilled_handles.dedup();

    let has_pinned = ctx
        .parsed
        .tags
        .as_ref()
        .is_some_and(|tags| tags.iter().any(|t| t == "pinned"));
    let mut recompiled_fence = false;
    let mut recompiled_fence_error: Option<String> = None;
    if has_pinned && ctx.is_control_plane {
        let (path, root) = fence_projection_target(ctx.raw_args, ctx.parsed);
        let mut request = json!({ "action": "write", "path": path, "confirm": true });
        if let Some(obj) = request.as_object_mut() {
            if let Some(root) = root {
                obj.insert("root".to_string(), json!(root));
            }
            if let Some(s) = ctx
                .parsed
                .scope
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                obj.insert("scope".to_string(), json!(s));
            }
        }
        match tools::project::execute(storage, Some(request)).await {
            Ok(_) => recompiled_fence = true,
            Err(error) => recompiled_fence_error = Some(error),
        }
    }

    let standing_policies = if ctx.is_subagent_quarantined {
        Vec::new()
    } else {
        register_standing_policies(storage, ctx.scope, ctx.raw_args)
    };
    let birth_cert_json = json!({
        "status": "admitted",
        "writer_id": ctx.cert.writer_id,
        "session_id": ctx.cert.session_id,
        "anchors_count": ctx.cert.anchors.len(),
        "auto_bound": ctx.cert.auto_bound,
    });

    let mut response = ctx.ingest_res;
    if let Some(obj) = response.as_object_mut() {
        let primary_id = new_node_ids.first().map_or("batch", String::as_str);
        let op_name = obj
            .get("decision")
            .and_then(Value::as_str)
            .unwrap_or("saved");
        let log_seq = crate::strata_memory::read_store(storage.as_ref(), |store| {
            store.log().head().last_acked_seq
        })
        .unwrap_or(0);
        let compact_ack = tools::wire_codec::format_remember_ack_compact(
            primary_id,
            op_name,
            ctx.explicit_links.len()
                + explicitly_superseded_ids.len()
                + explicitly_closed_ids.len(),
            log_seq,
        );
        obj.insert("compactAck".to_string(), json!(compact_ack));
        obj.insert("birth_certificate".to_string(), birth_cert_json);
        obj.insert("intake_compile".to_string(), json!(intake_reports));
        if !all_conflict_holds.is_empty() {
            obj.insert("conflicts".to_string(), json!(all_conflict_holds));
        }
        if !auto_superseded_links.is_empty() {
            let links = obj.entry("links".to_string()).or_insert_with(|| json!([]));
            if let Some(arr) = links.as_array_mut() {
                arr.extend(auto_superseded_links);
            }
        }
        if !explicitly_superseded_ids.is_empty() {
            obj.insert(
                "superseded_ids".to_string(),
                json!(explicitly_superseded_ids),
            );
        }
        if !explicitly_closed_ids.is_empty() {
            obj.insert("closed_ids".to_string(), json!(explicitly_closed_ids));
        }
        obj.insert("backfilled_handles".to_string(), json!(backfilled_handles));
        obj.insert("backfill_receipts".to_string(), json!(backfill_receipts));
        obj.insert("backfill_skipped".to_string(), json!(backfill_skipped));
        obj.insert("backfill_errors".to_string(), json!(backfill_errors));
        if has_pinned {
            obj.insert("recompiled_fence".to_string(), json!(recompiled_fence));
            if let Some(error) = recompiled_fence_error {
                obj.insert("recompiled_fence_error".to_string(), json!(error));
            }
        }
        obj.insert(
            "compiled_rules_count".to_string(),
            json!(compiled_rule_ids.len()),
        );
        if !compiled_rule_ids.is_empty() {
            obj.insert("compiled_rule_ids".to_string(), json!(compiled_rule_ids));
        }
        let enforced_lessons: Vec<Value> = ctx.validated_decision_why.map_or_else(Vec::new, |dw| {
            dw.rejected_tokens()
                .into_iter()
                .map(|(token, reason)| {
                    json!({
                        "token": token,
                        "why_rejected": reason,
                        "where": "PreToolUse/PostToolUse/Stop (OP-REJECTED-ALT)",
                    })
                })
                .collect()
        });
        if let Some(dw) = ctx.validated_decision_why {
            let enforced_toks: Vec<(String, String)> = dw.rejected_tokens();
            for alt in &dw.rejected_alternatives {
                let has_enforced = enforced_toks
                    .iter()
                    .any(|(_, why)| why == &alt.why_rejected)
                    && alt.alternative.chars().any(|c| {
                        c == '`' || c == '_' || c == '=' || c == '/' || c == ':' || c == '-'
                    });
                if enforced_toks.is_empty() || !has_enforced {
                    push_unique(
                        &mut context_only_lines,
                        format!("{} (no enforceable code token)", alt.alternative),
                    );
                }
            }
        }
        if !enforced_rule_entries.is_empty() || !enforced_lessons.is_empty() {
            obj.insert("enforcement".to_string(), json!("enforced"));
            if !enforced_rule_entries.is_empty() {
                obj.insert("enforced_rules".to_string(), json!(enforced_rule_entries));
            }
            if !enforced_lessons.is_empty() {
                obj.insert("enforced_lessons".to_string(), json!(enforced_lessons));
            }
            if !context_only_lines.is_empty() {
                obj.insert("context_only".to_string(), json!(context_only_lines));
            }
        } else {
            obj.insert("enforcement".to_string(), json!("record_only"));
            obj.insert(
                "enforcement_label".to_string(),
                json!("stored in Strata for exhume only; not enforced as a rule"),
            );
            if !context_only_lines.is_empty() {
                obj.insert("context_only".to_string(), json!(context_only_lines));
            }
        }
        if ctx.has_rule_proposal && !proposal_ids.is_empty() {
            obj.insert(
                "rule_proposals".to_string(),
                json!({
                    "status": "saved, not enforced: only the owner can approve a rule",
                    "owner_runs": proposal_ids
                        .iter()
                        .map(|id| format!("vestige approve-rule {id}"))
                        .collect::<Vec<_>>(),
                }),
            );
        }
        if !standing_policies.is_empty() {
            obj.insert("standing_policies".to_string(), json!(standing_policies));
        }
        if !warnings.is_empty() {
            obj.insert("warnings".to_string(), json!(warnings));
        }
        if let Some(dw) = ctx.validated_decision_why {
            obj.insert("decision_why".to_string(), json!(dw));
        }
        if ctx.head_lineage.is_some()
            || !ctx.extracted_file_anchors.is_empty()
            || !ctx.extracted_symbol_anchors.is_empty()
        {
            let (head_commit, head_receipt_id) = match ctx.head_lineage {
                Some((sha, rid)) => (Some(sha.as_str()), rid.as_deref()),
                None => (None, None),
            };
            obj.insert(
                "causal_lineage".to_string(),
                json!({
                    "head_commit": head_commit,
                    "head_receipt_id": head_receipt_id,
                    "auto_linked": ctx.auto_linked_head_receipt.is_some(),
                    "extracted_file_anchors": ctx.extracted_file_anchors,
                    "extracted_symbol_anchors": ctx.extracted_symbol_anchors,
                }),
            );
        }
    }
    Ok(response)
}
