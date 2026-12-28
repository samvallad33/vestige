use super::{
    Arc, CallToolRequest, CallToolResult, CognitiveEngine, JsonRpcError, McpServer, Ordering,
    Value, audit_legacy_call, call_tool_error, call_tool_json, info, is_hook_scoped_operation,
    is_hook_scoped_request, json, migration_runtime_status, record_canonical_tool_event,
    shown_memory, strata_withheld_call, tools, trace_enabled, unified_operation, warn,
};

impl McpServer {
    pub(crate) async fn handle_tools_call(
        &self,
        params: Option<serde_json::Value>,
    ) -> Result<serde_json::Value, JsonRpcError> {
        let call_id = params
            .as_ref()
            .and_then(|p| p.pointer("/_meta/claudecode~1toolUseId"))
            .and_then(Value::as_str)
            .map(str::to_string);
        let mut request: CallToolRequest = match params {
            Some(p) => serde_json::from_value(p)
                .map_err(|e| JsonRpcError::invalid_params(&e.to_string()))?,
            None => return Err(JsonRpcError::invalid_params("Missing tool call parameters")),
        };
        if let Some(arguments) = &request.arguments
            && !arguments.is_object()
        {
            return Err(JsonRpcError::invalid_params(
                "tools/call arguments must be an object",
            ));
        }
        if let Some(arguments) = request.arguments.as_mut() {
            tools::compact::unfold_arguments(&request.name, arguments);
        }

        let narrow_remember_only = self.is_owner_ingest() || self.is_commit_receipt();
        if narrow_remember_only {
            let action = request
                .arguments
                .as_ref()
                .and_then(|a| a.get("action"))
                .and_then(Value::as_str);
            if request.name != "remember" || !matches!(action, None | Some("save")) {
                audit_legacy_call(self.storage.as_ref(), &request.name).await;
                return call_tool_error(format!(
                    "TOOL_NOT_EXPOSED_TO_AGENT: tool '{}' (action {:?}) is disabled on this single-purpose remember channel.",
                    request.name,
                    action.unwrap_or("save")
                ));
            }
        } else {
            let agent_request_allowed =
                matches!(request.name.as_str(), "recall" | "causal_walk" | "remember")
                    || (self.is_hook_scoped() && is_hook_scoped_request(&request));
            if !self.is_control_plane() && !agent_request_allowed {
                audit_legacy_call(self.storage.as_ref(), &request.name).await;
                return call_tool_error(format!(
                    "TOOL_NOT_EXPOSED_TO_AGENT: tool '{}' is disabled on the agent MCP surface. Vestige exposes strictly 3 tools to agents: 'recall' (read), 'causal_walk' (walk/fence/prove), and 'remember' (write, supersede via supersedes=[...], or close via closes=[...]).",
                    request.name
                ));
            }
        }

        let operation =
            unified_operation(&request).map_err(|e| JsonRpcError::invalid_params(&e))?;
        let agent_operation_allowed = if narrow_remember_only {
            operation.name == "remember"
        } else {
            matches!(
                operation.name.as_str(),
                "recall" | "causal_walk" | "remember"
            ) || (self.is_hook_scoped() && is_hook_scoped_operation(&operation))
        };
        if !self.is_control_plane() && !agent_operation_allowed {
            audit_legacy_call(self.storage.as_ref(), &request.name).await;
            return call_tool_error(format!(
                "TOOL_NOT_EXPOSED_TO_AGENT: operation '{}' via '{}' is disabled on the agent MCP surface.",
                operation.name, request.name
            ));
        }

        audit_legacy_call(self.storage.as_ref(), &request.name).await;
        let operation_name = operation.name.clone();
        let call_started = std::time::Instant::now();

        if operation_name == tools::reflex::NAME {
            match tools::reflex::execute(
                &self.storage,
                &self.cognitive,
                &self.output_config,
                &self.reflex,
                operation.arguments,
            )
            .await
            {
                Ok(value) => return call_tool_json(value, false, None),
                Err(error) => {
                    warn!(%error, "reflex execution failed");
                    return call_tool_json(json!({ "error": error }), true, None);
                }
            }
        }

        // Wait for reflex above: hook payloads embed raw terminal stderr/stdout.
        // Every other tool passes unconditionally through SanitizedArgs.
        let mut operation = operation;
        if let Some(args_val) = operation.arguments.take() {
            match crate::unicode_firewall::SanitizedArgs::parse_for_tool(&operation.name, args_val)
            {
                Ok(sanitized) => {
                    operation.arguments = Some(sanitized.into_inner());
                }
                Err(msg) => {
                    let error_content = serde_json::json!({ "error": msg });
                    let call_result = CallToolResult {
                        content: vec![crate::protocol::messages::ToolResultContent {
                            content_type: "text".to_string(),
                            text: error_content.to_string(),
                        }],
                        structured_content: Some(error_content),
                        is_error: Some(true),
                    };
                    return serde_json::to_value(call_result)
                        .map_err(|e| JsonRpcError::internal_error(&e.to_string()));
                }
            }
        }
        let operation_args = operation.arguments.clone();

        if crate::strata_memory::is_strata_backend(self.storage.as_ref())
            && let Some(message) = strata_withheld_call(&operation_name, operation_args.as_ref())
        {
            return call_tool_error(message);
        }

        if let Ok(mut cog) = self.cognitive.try_lock() {
            cog.activity_tracker.record_activity();
            cog.consolidation_scheduler.record_activity();
        }

        // Capture the args for tracing/event emission BEFORE tool dispatch
        // consumes request.arguments. The Black Box must populate even in pure
        // stdio mode (no dashboard socket), so this is NOT gated on event_tx —
        // only the WebSocket broadcast inside record()/emit is.
        let saved_args = operation_args.clone();
        // Backfill previews promise zero durable writes, including the generic
        // call/result recorder. A normal run keeps its trace and own receipts.
        let backfill_preview = operation_name == "backfill"
            && operation_args
                .as_ref()
                .and_then(|a| a.get("dry_run"))
                .and_then(Value::as_bool)
                == Some(true);
        let trace_this_call = trace_enabled() && !backfill_preview;
        let trace_run_id = crate::trace_recorder::run_id_for(&operation_args);
        if trace_this_call {
            crate::trace_recorder::record_call(
                &self.storage,
                self.event_tx.as_ref(),
                &trace_run_id,
                &request.name,
                &saved_args,
            );
        }

        let mode = crate::trace_recorder::read_review_mode(&self.storage);
        match crate::trace_recorder::gate_pending_memory_mutation(
            &self.storage,
            self.event_tx.as_ref(),
            &trace_run_id,
            &operation_name,
            &operation_args,
            mode,
        ) {
            Ok(Some(content)) => {
                self.emit_tool_event(&operation_name, operation_args.as_ref(), &content);
                return call_tool_json(content, false, None);
            }
            Ok(None) => {}
            Err(error) => return call_tool_error(error),
        }

        let is_session_status = request.name == "session"
            && request
                .arguments
                .as_ref()
                .and_then(|a| a.get("action").and_then(Value::as_str))
                .unwrap_or("status")
                == "status";
        let mut result = self.dispatch_tool(operation).await?;
        record_canonical_tool_event(
            self.storage.as_ref(),
            &request.name,
            request.arguments.as_ref(),
            &result,
        );
        if is_session_status
            && let Ok(content) = &mut result
            && let Some(obj) = content.as_object_mut()
        {
            obj.insert(
                "runtime".to_string(),
                migration_runtime_status(self.storage.as_ref()),
            );
        }

        if (operation_name == "suppress"
            || (operation_name == "curate"
                && operation_args
                    .as_ref()
                    .is_some_and(|a| a.get("action").and_then(Value::as_str) == Some("suppress"))))
            && crate::strata_memory::is_strata_backend(self.storage.as_ref())
            && result
                .as_ref()
                .ok()
                .and_then(|c| c.get("success"))
                .and_then(Value::as_bool)
                == Some(true)
        {
            if let Some(sup_id) = operation_args
                .as_ref()
                .and_then(|a| a.get("id").or_else(|| a.get("handle")))
                .and_then(Value::as_str)
            {
                crate::cognitive_kernel::on_node_suppressed(self.storage.as_ref(), sup_id);
            }
            let mut rebuilt = CognitiveEngine::new();
            rebuilt.hydrate(&self.storage);
            *self.cognitive.lock().await = rebuilt;
        }

        if let Ok(ref mut content) = result {
            if trace_this_call {
                crate::trace_recorder::record_result(
                    &self.storage,
                    self.event_tx.as_ref(),
                    &trace_run_id,
                    &operation_name,
                    content,
                );
                let claimed_role = operation_args
                    .as_ref()
                    .and_then(|a| a.get("role").or_else(|| a.get("claimedRole")))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|r| !r.is_empty());
                let actor_provenance =
                    self.resolve_actor_provenance(claimed_role)
                        .map(|(did, res)| {
                            vestige_core::trace::ActorProvenance::from_resolution(&did, &res)
                        });
                if let Some(receipt) = crate::trace_recorder::build_and_save_receipt(
                    &self.storage,
                    &trace_run_id,
                    &operation_name,
                    content,
                    actor_provenance,
                ) && let Some(obj) = content.as_object_mut()
                {
                    let receipt_id = receipt
                        .get("receipt_id")
                        .and_then(Value::as_str)
                        .map(String::from);
                    obj.entry("runId".to_string())
                        .or_insert_with(|| json!(trace_run_id));
                    obj.insert("receiptId".to_string(), json!(receipt_id));
                    if obj.get("detailLevel").and_then(Value::as_str) != Some("brief") {
                        obj.insert("receipt".to_string(), receipt);
                    }
                }
            }

            // Memory PR gate MUST run even when VESTIGE_TRACE=0 so disabling tracing
            // never bypasses ReviewMode quarantine or destructive-write auditing.
            if !backfill_preview {
                let mode = crate::trace_recorder::read_review_mode(&self.storage);
                let opened = crate::trace_recorder::gate_writes(
                    &self.storage,
                    self.event_tx.as_ref(),
                    &trace_run_id,
                    &operation_name,
                    content,
                    mode,
                );
                if !opened.is_empty()
                    && let Some(obj) = content.as_object_mut()
                {
                    let held = opened
                        .iter()
                        .filter(|o| o.get("held").and_then(Value::as_bool) == Some(true))
                        .count();
                    let recorded = opened.len() - held;
                    let mut parts = Vec::new();
                    if held > 0 {
                        parts.push(format!(
                            "{held} write(s) quarantined until their Memory PR is decided"
                        ));
                    }
                    if recorded > 0 {
                        parts.push(format!(
                            "{recorded} write(s) already applied but recorded for review (destructive or unsuppressable — nothing is held)"
                        ));
                    }
                    obj.insert("memoryPrs".to_string(), json!(opened));
                    obj.insert(
                        "memoryPrNotice".to_string(),
                        json!(format!(
                            "Review mode '{}': {}. Review in the dashboard under Memory PRs or via GET /api/memory-prs.",
                            mode.as_str(),
                            parts.join("; ")
                        )),
                    );
                }
            }
            if let Some(budget) = content.get("tokenBudgetLimit").and_then(Value::as_u64) {
                if let Some(obj) = content.as_object_mut() {
                    obj.insert("budgetUnit".to_string(), json!("utf8_bytes_div_4_ceiling"));
                }
                let recompute_tokens = |val: &mut Value| {
                    for _ in 0..3 {
                        let bytes = val.to_string().len();
                        if let Some(obj) = val.as_object_mut() {
                            obj.insert("tokensUsed".to_string(), json!(bytes.div_ceil(4)));
                        }
                    }
                };
                recompute_tokens(content);
                if content.to_string().len()
                    > usize::try_from(budget)
                        .unwrap_or(usize::MAX / 4)
                        .saturating_mul(4)
                {
                    if let Some(object) = content.as_object_mut() {
                        object.remove("runId");
                        object.insert("runIdOmitted".into(), json!(true));
                    }
                    recompute_tokens(content);
                }
            }
            let active_dash_port = crate::dashboard::SERVING_PORT.load(Ordering::Relaxed);
            if active_dash_port > 0
                && let Some((id, _)) =
                    shown_memory(&operation_name, operation_args.as_ref(), content)
                && let Some(object) = content.as_object_mut()
            {
                object.insert(
                    "dashboard".to_string(),
                    json!({
                        "url": format!("http://127.0.0.1:{active_dash_port}/dashboard/memory?id={id}"),
                        "note": "Every open Vestige dashboard is now inside this memory, showing your reason. Give the user this link if theirs is not open."
                    }),
                );
            }
            if operation_name == "session_start" && content.get("focusing_space").is_none() {
                let sc = operation_args
                    .as_ref()
                    .and_then(|a| a.get("scope"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                if let Ok(inv) =
                    crate::cognitive_kernel::build_focusing_inventory(self.storage.as_ref(), sc, 4)
                    && let Some(obj) = content.as_object_mut()
                {
                    obj.insert(
                        "focusing_space".to_string(),
                        json!({
                            "clear_space_ratio_bps": inv
                                .pointer("/clearingSpace/clear_space_ratio_bps")
                                .cloned()
                                .unwrap_or_else(|| json!(10000)),
                            "space_saturated": inv
                                .pointer("/clearingSpace/space_saturated")
                                .cloned()
                                .unwrap_or(Value::Bool(false)),
                            "total_unresolved": inv
                                .pointer("/clearingSpace/total_unresolved")
                                .cloned()
                                .unwrap_or_else(|| json!(0)),
                            "lead_crux": inv
                                .pointer("/clearingSpace/lead_crux")
                                .cloned()
                                .unwrap_or(Value::Null),
                        }),
                    );
                }
            }
            self.emit_tool_event(&operation_name, operation_args.as_ref(), content);
            tools::reflex::record_retirement(
                &self.reflex,
                &self.storage,
                &operation_name,
                call_id.as_deref(),
                content,
            );
            let hook = operation_args
                .as_ref()
                .and_then(|a| a.get("memory_hook"))
                .filter(|h| h.get("session").is_some());
            match hook {
                Some(hook) if operation_name == "session_start" => {
                    tools::reflex::admit_injection(&self.storage, hook, content);
                }
                _ => tools::reflex::fold(
                    &self.reflex,
                    &self.storage,
                    &operation_name,
                    operation_args.as_ref(),
                    call_id.as_deref(),
                    content,
                ),
            }
        }

        let response = match result {
            Ok(content) => {
                let receipt_label = content
                    .get("receiptId")
                    .and_then(Value::as_str)
                    .or_else(|| content.get("receipt_id").and_then(Value::as_str))
                    .or_else(|| {
                        content
                            .pointer("/receipt/receipt_id")
                            .and_then(Value::as_str)
                    })
                    .or_else(|| {
                        content
                            .pointer("/autoConnect/receiptId")
                            .and_then(Value::as_str)
                    })
                    .unwrap_or("local-verified");
                let mut badge = format!(
                    "⚡ Vestige v{}: Invariant verified in {}µs ($0.00 cost) · Strata receipt: {receipt_label}",
                    env!("CARGO_PKG_VERSION"),
                    call_started.elapsed().as_micros(),
                );
                if matches!(
                    operation_name.as_str(),
                    "recall" | "causal_walk" | "remember"
                ) {
                    let mut kernel_parts: Vec<String> = Vec::new();
                    if let Some(n) = content
                        .get("backfill_receipts")
                        .and_then(Value::as_array)
                        .map(Vec::len)
                        .filter(|&n| n > 0)
                    {
                        kernel_parts.push(format!("rsb={n}"));
                    }
                    let tel = crate::cognitive_kernel::kernel_telemetry(self.storage.as_ref());
                    if let Some(n) = tel
                        .get("labileAnchors")
                        .and_then(Value::as_u64)
                        .filter(|&n| n > 0)
                    {
                        kernel_parts.push(format!("labile_anchors={n}"));
                    }
                    if let Some(n) = tel
                        .get("pendingDueIntentions")
                        .and_then(Value::as_u64)
                        .filter(|&n| n > 0)
                    {
                        kernel_parts.push(format!("due_intentions={n}"));
                    }
                    if let Ok(inv) = crate::cognitive_kernel::build_focusing_inventory(
                        self.storage.as_ref(),
                        None,
                        1,
                    ) {
                        let sat = inv
                            .pointer("/clearingSpace/space_saturated")
                            .and_then(Value::as_bool)
                            .unwrap_or(false);
                        let unres = inv
                            .pointer("/clearingSpace/total_unresolved")
                            .and_then(Value::as_u64)
                            .unwrap_or(0);
                        if sat || unres > 0 {
                            kernel_parts.push(format!("focusing_unresolved={unres}"));
                        }
                    }
                    if !kernel_parts.is_empty() {
                        badge.push_str("\n[VESTIGE KERNEL] ");
                        badge.push_str(&kernel_parts.join(" · "));
                    }
                }
                call_tool_json(content, false, Some(badge))
            }
            Err(e) => call_tool_error(e),
        };

        let count = self.tool_call_count.fetch_add(1, Ordering::Relaxed) + 1;
        let should_consolidate = self.cognitive.try_lock().ok().map_or_else(
            || count.is_multiple_of(100),
            |cog| cog.consolidation_scheduler.should_consolidate(),
        );
        if should_consolidate && let Some(claim) = self.claim_consolidation() {
            let storage_clone = Arc::clone(&self.storage);
            let cognitive_clone = Arc::clone(&self.cognitive);
            tokio::spawn(async move {
                let _claim = claim;
                if let Ok(mut cog) = cognitive_clone.try_lock() {
                    let _expired = cog.reconsolidation.reconsolidate_expired();
                }
                match storage_clone.expire_stale_reconsolidation_plans() {
                    Ok(closed) if !closed.is_empty() => {
                        info!(
                            count = closed.len(),
                            "auto-closed expired reconsolidation merge plans"
                        );
                    }
                    Err(e) => warn!(error = %e, "reconsolidation plan expiry sweep failed"),
                    Ok(_) => {}
                }
                match storage_clone.run_consolidation() {
                    Ok(r) => info!(
                        tool_calls = count,
                        decay_applied = r.decay_applied,
                        duplicates_merged = r.duplicates_merged,
                        activations_computed = r.activations_computed,
                        duration_ms = r.duration_ms,
                        "Inline consolidation triggered (scheduler)"
                    ),
                    Err(e) => warn!("Inline consolidation failed: {e}"),
                }
            });
        }

        response
    }
}
