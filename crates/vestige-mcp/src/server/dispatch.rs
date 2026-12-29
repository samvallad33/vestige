use super::{
    CallToolRequest, JsonRpcError, McpServer, Utc, Value, VestigeEvent, json, tools, warn,
    with_action,
};

impl McpServer {
    pub(super) async fn dispatch_tool(
        &self,
        request: CallToolRequest,
    ) -> Result<Result<Value, String>, JsonRpcError> {
        let args_ref = request.arguments.as_ref();
        let env_pass = std::env::var(vestige_hook::passport::PASSPORT_ENV_VAR)
            .ok()
            .filter(|s| !s.trim().is_empty());
        let arg_pass = args_ref
            .and_then(|a| {
                a.get("vestige_passport")
                    .or_else(|| a.get("passport"))
                    .or_else(|| a.pointer("/_meta/vestigePassport"))
            })
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .map(str::to_string)
            .or(env_pass);
        let arg_agent = args_ref
            .and_then(|a| {
                a.get("agent_id")
                    .or_else(|| a.get("agentId"))
                    .or_else(|| a.get("subagent_id"))
            })
            .and_then(Value::as_str)
            .unwrap_or("");
        if (!arg_agent.is_empty() || arg_pass.is_some()) && request.name != "session" {
            let act_opt = args_ref
                .and_then(|a| a.get("action"))
                .and_then(Value::as_str);
            let is_mut = matches!(
                request.name.as_str(),
                "remember"
                    | "curate"
                    | "smart_ingest"
                    | "ingest"
                    | "session_checkpoint"
                    | "codebase"
                    | "remember_pattern"
                    | "remember_decision"
                    | "suppress"
                    | "dedup"
                    | "project"
                    | "backfill"
            ) || (request.name == "memory"
                && act_opt.is_some_and(|a| {
                    matches!(
                        a,
                        "promote" | "demote" | "edit" | "suppress" | "purge" | "delete"
                    )
                }))
                || (request.name == "intention"
                    && act_opt.is_some_and(|a| !matches!(a, "list" | "check" | "get")));
            let target_path = args_ref
                .and_then(|a| a.get("path").or_else(|| a.get("repo_path")))
                .and_then(Value::as_str);
            let scope_ns = args_ref
                .and_then(|a| a.get("scope"))
                .and_then(Value::as_str);
            let sess_id = args_ref
                .and_then(|a| a.get("session_id").or_else(|| a.get("session")))
                .and_then(Value::as_str)
                .unwrap_or("");
            if let Err(deny_err) = crate::cognitive_kernel::verify_subagent_tool_ext(
                self.storage.as_ref(),
                sess_id,
                arg_agent,
                arg_pass.as_deref(),
                &request.name,
                target_path,
                &[],
                None,
                scope_ns,
                is_mut,
            ) {
                return Ok(Err(deny_err));
            }
        }

        let is_session_view = |target_view: &str| {
            request.arguments.as_ref().is_some_and(|a| {
                a.get("action").is_none_or(|v| v.is_null() || v == "status")
                    && a.get("view").and_then(Value::as_str) == Some(target_view)
            })
        };

        let result = match request.name.as_str() {
            "session" if self.is_control_plane() && is_session_view("tools") => {
                return self.build_tool_guide(request.arguments.as_ref());
            }
            "session" if self.is_control_plane() && is_session_view("memory_prs") => {
                tools::session_unified::memory_prs(
                    &self.storage,
                    request.arguments.as_ref().unwrap_or(&Value::Null),
                )
            }
            "session" if self.is_control_plane() || self.is_hook_scoped() => {
                tools::session_unified::execute(&self.storage, &self.cognitive, request.arguments).await
            }
            "session" => Err(
                "tool 'session' is retired: use 'remember', 'recall', or 'causal_walk' instead.".to_string(),
            ),
            "remember" if self.is_commit_receipt() => {
                tools::remember_unified::execute_commit_receipt(
                    &self.storage,
                    &self.cognitive,
                    request.arguments,
                )
                .await
            }
            "remember" => {
                tools::remember_unified::execute_with_authority(
                    &self.storage,
                    &self.cognitive,
                    request.arguments,
                    self.is_control_plane() || self.is_owner_ingest(),
                )
                .await
            }
            "curate" if self.is_control_plane() => {
                tools::curate_unified::execute(&self.storage, &self.cognitive, request.arguments).await
            }
            "curate" => Err("tool 'curate' is retired: use 'remember' with supersedes=[...] or closes=[...] instead.".to_string()),
            "recall" => {
                tools::recall::execute(&self.storage, &self.cognitive, &self.output_config, request.arguments).await
            }
            "receipt" => tools::receipt::execute(&self.storage, request.arguments).await,
            "search" => Err(
                "tool 'search' is removed: vector search is not part of Vestige; use 'recall' with an exact handle (a full memory id or an exact tag)".to_string(),
            ),
            "memory" => tools::memory_unified::execute(&self.storage, &self.cognitive, request.arguments).await,
            "project" => tools::project::execute(&self.storage, request.arguments).await,
            "codebase" => {
                tools::codebase_unified::execute(&self.storage, &self.cognitive, &self.output_config, request.arguments).await
            }
            "intention" => tools::intention_graph::execute(&self.storage, &self.cognitive, request.arguments).await,
            "smart_ingest" => tools::smart_ingest::execute(&self.storage, &self.cognitive, request.arguments).await,
            #[cfg(feature = "connectors")]
            "source_sync" => tools::source_sync::execute(&self.storage, request.arguments).await,
            "causal_walk" => {
                tools::causal_walk::execute_with_authority(&self.storage, request.arguments, self.is_control_plane()).await
            }
            "gather" => tools::gather::execute(&self.storage, Some(&self.cognitive), request.arguments).await,
            "backfill" => tools::backfill::execute(&self.storage, request.arguments).await,
            "selftest" => tools::selftest::execute(&self.storage, request.arguments).await,
            "forgotten_lesson" => tools::forgotten_lesson::execute(&self.storage, request.arguments).await,
            "precedent" if self.is_control_plane() => {
                tools::precedent::execute(&self.storage, request.arguments).await
            }
            "precedent" => Err("tool 'precedent' is retired: use 'recall' (op-receipt-<digest>) or 'causal_walk' instead.".to_string()),
            "ingest" => {
                warn!("Tool 'ingest' is deprecated in v1.7. Use 'smart_ingest' instead.");
                tools::smart_ingest::execute(&self.storage, &self.cognitive, request.arguments).await
            }
            "session_checkpoint" => {
                warn!("Tool 'session_checkpoint' is deprecated in v1.7. Use 'smart_ingest' with 'items' parameter instead.");
                tools::smart_ingest::execute(&self.storage, &self.cognitive, request.arguments).await
            }
            "promote_memory" => {
                warn!("Tool 'promote_memory' is deprecated in v1.7. Use 'memory' with action='promote' instead.");
                tools::memory_unified::execute(&self.storage, &self.cognitive, with_action(request.arguments, "promote")).await
            }
            "purge" => {
                tools::memory_unified::execute(&self.storage, &self.cognitive, with_action(request.arguments, "purge")).await
            }
            "demote_memory" => {
                warn!("Tool 'demote_memory' is deprecated in v1.7. Use 'memory' with action='demote' instead.");
                tools::memory_unified::execute(&self.storage, &self.cognitive, with_action(request.arguments, "demote")).await
            }
            "health_check" | "stats" => {
                warn!("Tool '{}' is deprecated in v1.7. Use 'system_status' instead.", request.name);
                tools::maintenance::execute_system_status(&self.storage, &self.cognitive, request.arguments).await
            }
            "memory_status"
                if request.arguments.as_ref().and_then(|a| a.get("view")).and_then(Value::as_str) == Some("tools") =>
            {
                return self.build_tool_guide(request.arguments.as_ref());
            }
            "memory_status" => {
                tools::memory_status::execute(&self.storage, &self.cognitive, &self.output_config, request.arguments).await
            }
            "system_status" => {
                warn!("Tool 'system_status' is deprecated in v2.2. Use 'memory_status' (view='health').");
                tools::maintenance::execute_system_status(&self.storage, &self.cognitive, request.arguments).await
            }
            "mark_reviewed" => tools::review::execute(&self.storage, request.arguments).await,
            "semantic_search" | "hybrid_search" => Err(
                "tool 'semantic_search'/'hybrid_search' is removed: vector search is not part of Vestige; use 'recall' with an exact handle (a full memory id or an exact tag)".to_string(),
            ),
            "get_knowledge" => {
                warn!("Tool 'get_knowledge' is deprecated. Use 'memory' with action='get' instead.");
                let unified_args = request.arguments.map(|a| {
                    json!({ "action": "get", "id": a.get("id").cloned().unwrap_or(Value::Null) })
                });
                tools::memory_unified::execute(&self.storage, &self.cognitive, unified_args).await
            }
            "delete_knowledge" => {
                warn!("Tool 'delete_knowledge' is deprecated. Use 'memory' with action='purge', confirm=true instead.");
                let unified_args = request.arguments.map(|a| {
                    json!({
                        "action": "delete",
                        "id": a.get("id").cloned().unwrap_or(Value::Null),
                        "confirm": a.get("confirm").cloned().unwrap_or(Value::Bool(false)),
                    })
                });
                tools::memory_unified::execute(&self.storage, &self.cognitive, unified_args).await
            }
            "get_memory_state" => {
                warn!("Tool 'get_memory_state' is deprecated. Use 'memory' with action='state' instead.");
                let unified_args = request.arguments.map(|a| {
                    json!({ "action": "state", "id": a.get("memory_id").cloned().unwrap_or(Value::Null) })
                });
                tools::memory_unified::execute(&self.storage, &self.cognitive, unified_args).await
            }
            "remember_pattern" | "remember_decision" | "get_codebase_context" => {
                let action = match request.name.as_str() {
                    "remember_pattern" => "remember_pattern",
                    "remember_decision" => "remember_decision",
                    _ => "get_context",
                };
                warn!("Tool '{}' is deprecated. Use 'codebase' with action='{action}' instead.", request.name);
                tools::codebase_unified::execute(
                    &self.storage,
                    &self.cognitive,
                    &self.output_config,
                    with_action(request.arguments, action),
                )
                .await
            }
            "set_intention" => {
                warn!("Tool 'set_intention' is deprecated. Use 'intention' with action='set' instead.");
                tools::intention_unified::execute(&self.storage, &self.cognitive, with_action(request.arguments, "set")).await
            }
            "check_intentions" => {
                warn!("Tool 'check_intentions' is deprecated. Use 'intention' with action='check' instead.");
                tools::intention_unified::execute(&self.storage, &self.cognitive, with_action(request.arguments, "check")).await
            }
            "complete_intention" => {
                warn!("Tool 'complete_intention' is deprecated. Use 'intention' with action='update', status='complete' instead.");
                let unified_args = request.arguments.map(|a| {
                    json!({
                        "action": "update",
                        "id": a.get("intentionId").cloned().unwrap_or(Value::Null),
                        "status": "complete",
                    })
                });
                tools::intention_unified::execute(&self.storage, &self.cognitive, unified_args).await
            }
            "snooze_intention" => {
                warn!("Tool 'snooze_intention' is deprecated. Use 'intention' with action='update', status='snooze' instead.");
                let unified_args = request.arguments.map(|a| {
                    json!({
                        "action": "update",
                        "id": a.get("intentionId").cloned().unwrap_or(Value::Null),
                        "status": "snooze",
                        "snooze_minutes": a.get("minutes").cloned().unwrap_or_else(|| json!(30)),
                    })
                });
                tools::intention_unified::execute(&self.storage, &self.cognitive, unified_args).await
            }
            "list_intentions" => {
                warn!("Tool 'list_intentions' is deprecated. Use 'intention' with action='list' instead.");
                let mut unified_args = with_action(request.arguments, "list");
                if let Some(obj) = unified_args.as_mut().and_then(Value::as_object_mut)
                    && let Some(status) = obj.remove("status")
                {
                    obj.insert("filter_status".to_string(), status);
                }
                tools::intention_unified::execute(&self.storage, &self.cognitive, unified_args).await
            }
            "list_by_state" => tools::memory_states::execute_list(&self.storage, request.arguments).await,
            "state_stats" => tools::memory_states::execute_stats(&self.storage).await,
            "trigger_importance" => tools::tagging::execute_trigger(&self.storage, request.arguments).await,
            "find_tagged" => tools::tagging::execute_find(&self.storage, request.arguments).await,
            "tagging_stats" => tools::tagging::execute_stats(&self.storage).await,
            "request_feedback" => tools::feedback::execute_request_feedback(&self.storage, request.arguments).await,
            "memory_timeline" => {
                warn!("Tool 'memory_timeline' is deprecated in v2.2. Use 'memory_status' (view='timeline').");
                tools::timeline::execute(&self.storage, &self.output_config, request.arguments).await
            }
            "memory_changelog" => {
                warn!("Tool 'memory_changelog' is deprecated in v2.2. Use 'memory_status' (view='changelog').");
                tools::changelog::execute(&self.storage, request.arguments).await
            }
            "maintain" => {
                match request.arguments.as_ref().and_then(|a| a.get("action")).and_then(Value::as_str) {
                    Some("consolidate") => self.emit(VestigeEvent::ConsolidationStarted { timestamp: Utc::now() }),
                    Some("dream") => self.emit(VestigeEvent::DreamStarted {
                        memory_count: self
                            .storage
                            .get_stats()
                            .map_or(0, |s| usize::try_from(s.total_nodes.max(0)).unwrap_or(0)),
                        timestamp: Utc::now(),
                    }),
                    _ => {}
                }
                tools::maintain::execute(&self.storage, &self.cognitive, request.arguments).await
            }
            "consolidate" => {
                warn!("Tool 'consolidate' is deprecated in v2.2. Use 'maintain' (action='consolidate').");
                self.emit(VestigeEvent::ConsolidationStarted { timestamp: Utc::now() });
                tools::maintenance::execute_consolidate(&self.storage, request.arguments).await
            }
            "backup" => {
                warn!("Tool 'backup' is deprecated in v2.2. Use 'maintain' (action='backup').");
                tools::maintenance::execute_backup(&self.storage, request.arguments).await
            }
            "export" => {
                warn!("Tool 'export' is deprecated in v2.2. Use 'maintain' (action='export').");
                tools::maintenance::execute_export(&self.storage, request.arguments).await
            }
            "gc" => {
                warn!("Tool 'gc' is deprecated in v2.2. Use 'maintain' (action='gc').");
                tools::maintenance::execute_gc(&self.storage, request.arguments).await
            }
            "importance_score" => {
                warn!("Tool 'importance_score' is deprecated in v2.2. Use 'maintain' (action='importance_score').");
                tools::importance::execute(&self.storage, &self.cognitive, request.arguments).await
            }
            "dedup" => tools::dedup::execute_unified(&self.storage, Some(&self.cognitive), request.arguments).await,
            "find_duplicates" => {
                warn!("Tool 'find_duplicates' is deprecated in v2.2. Use 'dedup' with action='scan'.");
                tools::dedup::execute(&self.storage, request.arguments).await
            }
            "merge_candidates" | "plan_merge" | "plan_supersede" | "apply_plan" | "merge_undo"
            | "protect" | "merge_policy" => {
                warn!(
                    "Tool '{}' is deprecated in v2.2. Use 'dedup' (action={}).",
                    request.name,
                    match request.name.as_str() {
                        "merge_candidates" => "scan",
                        "apply_plan" => "apply",
                        "merge_undo" => "undo",
                        "merge_policy" => "policy",
                        other => other,
                    }
                );
                tools::merge::execute(&self.storage, request.name.as_str(), request.arguments).await
            }
            "dream" => {
                warn!("Tool 'dream' is deprecated in v2.2. Use 'maintain' (action='dream').");
                self.emit(VestigeEvent::DreamStarted {
                    memory_count: self
                        .storage
                        .get_stats()
                        .map_or(0, |s| usize::try_from(s.total_nodes.max(0)).unwrap_or(0)),
                    timestamp: Utc::now(),
                });
                tools::dream::execute(&self.storage, &self.cognitive, request.arguments).await
            }
            "ghostlink" => tools::ghostlink::execute(&self.storage, &self.cognitive, request.arguments).await,
            "graph" => {
                warn!(
                    "Tool 'graph' is deprecated in 4.0. Use 'ghostlink' (modes: propose|bounty|weave|map|inspect|explore|predict|harden)."
                );
                tools::graph_unified::execute(&self.storage, &self.cognitive, request.arguments).await
            }
            "predict" => {
                warn!("Tool 'predict' is deprecated in v2.2. Use 'graph' (action='predict').");
                tools::predict::execute(&self.storage, &self.cognitive, request.arguments).await
            }
            "restore" => {
                warn!("Tool 'restore' is deprecated in v2.2. Use 'maintain' (action='restore').");
                tools::restore::execute(&self.storage, request.arguments).await
            }
            "session_start" => {
                tools::session_context::execute(&self.storage, &self.cognitive, &self.output_config, request.arguments).await
            }
            "session_context" => {
                warn!("Tool 'session_context' is deprecated in v2.2. Use 'session_start'.");
                tools::session_context::execute(&self.storage, &self.cognitive, &self.output_config, request.arguments).await
            }
            "memory_health" => {
                warn!("Tool 'memory_health' is deprecated in v2.2. Use 'memory_status' (view='retention').");
                tools::health::execute(&self.storage, request.arguments).await
            }
            "memory_graph" => {
                warn!("Tool 'memory_graph' is deprecated in v2.2. Use 'graph' (action='memory_graph').");
                tools::graph::execute(&self.storage, request.arguments).await
            }
            "composed_graph" => {
                warn!(
                    "Tool 'composed_graph' is deprecated in v2.2. Use 'graph' (action='recent'|'get'|'memory'|'neighbors'|'never_composed'|'bounty_mode'|'label')."
                );
                tools::composed_graph::execute(&self.storage, request.arguments).await
            }
            "deep_reference" | "cross_reference" => {
                warn!("Tool '{}' is deprecated in v2.2. Use 'recall' (mode='reason').", request.name);
                tools::cross_reference::execute(&self.storage, &self.cognitive, request.arguments).await
            }
            "contradictions" => {
                warn!("Tool 'contradictions' is deprecated in v2.2. Use 'recall' (mode='contradictions').");
                tools::contradictions::execute(&self.storage, request.arguments).await
            }
            "suppress" => tools::suppress::execute(&self.storage, request.arguments).await,
            "blast_radius" => tools::blast_radius::execute(&self.storage, request.arguments).await,
            name => return Err(JsonRpcError::invalid_params(&format!("Unknown tool: {name}"))),
        };
        Ok(result)
    }
}
