use super::{
    DISCOVER_TTL_MS, Era, JsonRpcError, ListResourcesResult, McpServer, ReadResourceRequest,
    ReadResourceResult, ResourceContent, ResourceDescription, Utc, Value, VestigeEvent,
    attach_cache_hints, json, reject_unknown_cursor, resources, shown_memory,
};

impl McpServer {
    pub(super) fn handle_resources_list(
        params: Option<&Value>,
        era: Era,
    ) -> Result<Value, JsonRpcError> {
        const RESOURCES: &[(&str, &str, &str, &str)] = &[
            (
                "memory://stats",
                "Memory Statistics",
                "Memory counts, average retention and health status of the log",
                "application/json",
            ),
            (
                "memory://recent",
                "Recent Memories",
                "Recently added memories (last 10)",
                "application/json",
            ),
            (
                "memory://decaying",
                "Decaying Memories",
                "Memories with FSRS retention below 0.5, lowest first (20 shown from the first 100 read)",
                "application/json",
            ),
            (
                "memory://due",
                "Due for Review",
                "Memories due for FSRS review today. Legacy engine only: Strata returns an error.",
                "application/json",
            ),
            (
                "codebase://structure",
                "Codebase Structure",
                "Remembered project structure and organization",
                "application/json",
            ),
            (
                "codebase://patterns",
                "Code Patterns",
                "Remembered code patterns and conventions",
                "application/json",
            ),
            (
                "codebase://decisions",
                "Architectural Decisions",
                "Remembered architectural and design decisions",
                "application/json",
            ),
            (
                "memory://insights",
                "Consolidation Insights",
                "Insights recorded by consolidation runs. Legacy engine only: Strata returns an error.",
                "application/json",
            ),
            (
                "memory://consolidation-log",
                "Consolidation Log",
                "History of consolidation runs. Legacy engine only: empty on Strata, where consolidate is withheld.",
                "application/json",
            ),
            (
                "memory://intentions",
                "Active Intentions",
                "Open intentions waiting to be triggered",
                "application/json",
            ),
            (
                "memory://intentions/due",
                "Triggered Intentions",
                "Intentions that have been triggered or are overdue",
                "application/json",
            ),
            (
                "memory://proof-header",
                "Proof header",
                "The per-connect Strata head token, due count and verbatim-handle instruction. Same bytes as the initialize proof header.",
                "text/plain",
            ),
        ];
        reject_unknown_cursor(params)?;
        let resources = RESOURCES
            .iter()
            .map(|(uri, name, desc, mime)| ResourceDescription {
                uri: (*uri).to_string(),
                name: (*name).to_string(),
                description: Some((*desc).to_string()),
                mime_type: Some((*mime).to_string()),
            })
            .collect();
        let mut value = serde_json::to_value(ListResourcesResult { resources })
            .map_err(|e| JsonRpcError::internal_error(&e.to_string()))?;
        attach_cache_hints(&mut value, era, DISCOVER_TTL_MS);
        Ok(value)
    }

    pub(super) fn handle_resources_templates_list(
        params: Option<&Value>,
        era: Era,
    ) -> Result<Value, JsonRpcError> {
        reject_unknown_cursor(params)?;
        let mut result = json!({
            "resourceTemplates": [{
                "uriTemplate": resources::receipt_card::URI_TEMPLATE,
                "name": "Retrieval Receipt Card",
                "description": "MCP App rendering one receipt as server-side HTML: the ids it \
                 covers, suppressed entries with reasons, the recorded path, any mutation, \
                 and the FSRS retention floor. \
                 Read with resources/read using a receipt id from a tool result. \
                 No network; no memory content beyond the receipt.",
                "mimeType": resources::receipt_card::MIME_TYPE,
            }]
        });
        attach_cache_hints(&mut result, era, DISCOVER_TTL_MS);
        Ok(result)
    }

    pub(super) async fn handle_resources_read(
        &self,
        params: Option<Value>,
        era: Era,
    ) -> Result<Value, JsonRpcError> {
        let request: ReadResourceRequest = match params {
            Some(p) => serde_json::from_value(p)
                .map_err(|e| JsonRpcError::invalid_params(&e.to_string()))?,
            None => return Err(JsonRpcError::invalid_params("Missing resource URI")),
        };
        let uri = &request.uri;
        let normalized_uri = uri.strip_prefix("vestige/").unwrap_or(uri);
        let is_receipt_card = resources::receipt_card::parse_uri(normalized_uri).is_some();
        let content = if is_receipt_card {
            resources::receipt_card::read(&self.storage, normalized_uri).await
        } else if normalized_uri.starts_with("memory://") {
            resources::memory::read(&self.storage, normalized_uri).await
        } else if normalized_uri.starts_with("codebase://") {
            resources::codebase::read(&self.storage, normalized_uri).await
        } else {
            Err(format!("Unknown resource scheme: {uri}"))
        };

        match content {
            Ok(text) => {
                let mime_type = if is_receipt_card {
                    resources::receipt_card::MIME_TYPE.to_string()
                } else {
                    "application/json".to_string()
                };
                let mut value = serde_json::to_value(ReadResourceResult {
                    contents: vec![ResourceContent {
                        uri: uri.clone(),
                        mime_type: Some(mime_type),
                        text: Some(text),
                        blob: None,
                    }],
                })
                .map_err(|e| JsonRpcError::internal_error(&e.to_string()))?;
                attach_cache_hints(&mut value, era, 1_000);
                Ok(value)
            }
            Err(e) => {
                let lower = e.to_ascii_lowercase();
                if lower.contains("unknown") || lower.contains("not found") {
                    if era == Era::Modern {
                        Err(JsonRpcError::invalid_params(&format!(
                            "Resource not found: {uri}"
                        )))
                    } else {
                        Err(JsonRpcError::resource_not_found(uri))
                    }
                } else {
                    Err(JsonRpcError::internal_error(&e))
                }
            }
        }
    }

    pub(super) fn emit_tool_event(&self, tool_name: &str, args: Option<&Value>, result: &Value) {
        if self.event_tx.is_none() {
            return;
        }
        let now = Utc::now();
        let tool_name = match tool_name {
            "maintain" => args
                .and_then(|a| a.get("action"))
                .and_then(Value::as_str)
                .unwrap_or("maintain"),
            "exhume" => match args.and_then(|a| a.get("mode")).and_then(Value::as_str) {
                Some("reason" | "contradictions") => "recall_noemit",
                _ => "search",
            },
            other => other,
        };

        let u64_usize = |a: &str, b: &str| -> usize {
            result
                .get(a)
                .or_else(|| result.get(b))
                .and_then(Value::as_u64)
                .and_then(|v| usize::try_from(v).ok())
                .unwrap_or(0)
        };
        let duration_ms = || -> u64 {
            result
                .get("durationMs")
                .or_else(|| result.get("duration_ms"))
                .and_then(Value::as_u64)
                .unwrap_or(0)
        };

        match tool_name {
            "fossilize" | "smart_ingest" | "ingest" | "session_checkpoint" => {
                if let Some(decision) = result.get("decision").and_then(Value::as_str) {
                    let id = result
                        .get("nodeId")
                        .or_else(|| result.get("id"))
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    let preview = result
                        .get("contentPreview")
                        .or_else(|| result.get("content"))
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    match decision {
                        "create" => {
                            let node_type = result
                                .get("nodeType")
                                .and_then(Value::as_str)
                                .unwrap_or("fact")
                                .to_string();
                            let tags = result.get("tags").and_then(Value::as_array).map_or_default(
                                |arr| {
                                    arr.iter()
                                        .filter_map(|t| t.as_str().map(String::from))
                                        .collect()
                                },
                            );
                            self.emit(VestigeEvent::MemoryCreated {
                                id,
                                content_preview: preview,
                                node_type,
                                tags,
                                timestamp: now,
                            });
                        }
                        "update" | "supersede" | "reinforce" | "merge" | "replace"
                        | "add_context" => {
                            self.emit(VestigeEvent::MemoryUpdated {
                                id,
                                content_preview: preview,
                                field: decision.to_string(),
                                timestamp: now,
                            });
                        }
                        _ => {}
                    }
                }
                if let Some(results) = result.get("results").and_then(Value::as_array) {
                    for item in results {
                        let decision = item.get("decision").and_then(Value::as_str).unwrap_or("");
                        let id = item
                            .get("nodeId")
                            .or_else(|| item.get("id"))
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        let preview = item
                            .get("contentPreview")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        if decision == "create" {
                            self.emit(VestigeEvent::MemoryCreated {
                                id,
                                content_preview: preview,
                                node_type: "fact".to_string(),
                                tags: vec![],
                                timestamp: now,
                            });
                        } else if !decision.is_empty() {
                            self.emit(VestigeEvent::MemoryUpdated {
                                id,
                                content_preview: preview,
                                field: decision.to_string(),
                                timestamp: now,
                            });
                        }
                    }
                }
            }
            "memory" | "promote_memory" | "demote_memory" | "delete_knowledge"
            | "get_memory_state" => {
                let fallback_action = match tool_name {
                    "promote_memory" => "promote",
                    "demote_memory" => "demote",
                    "delete_knowledge" => "delete",
                    _ => "",
                };
                let action = args
                    .and_then(|a| a.get("action"))
                    .and_then(Value::as_str)
                    .unwrap_or(fallback_action);
                let id = args
                    .and_then(|a| a.get("id"))
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let retention = || {
                    result
                        .get("newRetention")
                        .or_else(|| result.get("retrievalStrength"))
                        .and_then(Value::as_f64)
                        .unwrap_or(0.0)
                };
                match action {
                    "delete" | "purge"
                        if result
                            .get("success")
                            .and_then(Value::as_bool)
                            .unwrap_or(false) =>
                    {
                        let node_id = result
                            .get("nodeId")
                            .and_then(Value::as_str)
                            .unwrap_or(&id)
                            .to_string();
                        self.emit(VestigeEvent::MemoryDeleted {
                            id: node_id,
                            timestamp: now,
                        });
                    }
                    "promote" => self.emit(VestigeEvent::MemoryPromoted {
                        id,
                        new_retention: retention(),
                        timestamp: now,
                    }),
                    "demote" => self.emit(VestigeEvent::MemoryDemoted {
                        id,
                        new_retention: retention(),
                        timestamp: now,
                    }),
                    "get" => {
                        if let Some((shown_id, reason)) = shown_memory(tool_name, args, result) {
                            self.emit(VestigeEvent::MemoryShown {
                                id: shown_id,
                                by: self
                                    .client_name
                                    .get()
                                    .cloned()
                                    .unwrap_or_else(|| "Your agent".to_string()),
                                reason,
                                timestamp: now,
                            });
                        }
                    }
                    _ => {}
                }
            }
            "search" | "exhume" | "semantic_search" | "hybrid_search" => {
                let query = args
                    .and_then(|a| a.get("query").or_else(|| a.get("handle")))
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let results = result
                    .get("results")
                    .or_else(|| result.get("nodes"))
                    .and_then(Value::as_array);
                self.emit(VestigeEvent::SearchPerformed {
                    query,
                    result_count: results.map_or(0, Vec::len),
                    result_ids: results.map_or_default(|r| {
                        r.iter()
                            .filter_map(|item| {
                                item.get("id").and_then(Value::as_str).map(String::from)
                            })
                            .collect()
                    }),
                    duration_ms: duration_ms(),
                    timestamp: now,
                });
            }
            "dream" => {
                let connections = result
                    .get("stats")
                    .and_then(|s| s.get("new_connections_found"))
                    .or_else(|| result.get("connectionsFound"))
                    .or_else(|| result.get("connections_found"))
                    .and_then(Value::as_u64)
                    .and_then(|v| usize::try_from(v).ok())
                    .unwrap_or(0);
                let insights = result
                    .get("insightsGenerated")
                    .or_else(|| result.get("insights"))
                    .and_then(Value::as_array)
                    .map_or(0, Vec::len);
                self.emit(VestigeEvent::DreamCompleted {
                    memories_replayed: u64_usize("memoriesReplayed", "memories_replayed"),
                    connections_found: connections,
                    insights_generated: insights,
                    duration_ms: duration_ms(),
                    timestamp: now,
                });
            }
            "consolidate" => {
                self.emit(VestigeEvent::ConsolidationCompleted {
                    nodes_processed: u64_usize("nodesProcessed", "nodes_processed"),
                    decay_applied: u64_usize("decayApplied", "decay_applied"),
                    embeddings_generated: u64_usize("embeddingsGenerated", "embeddings_generated"),
                    duration_ms: duration_ms(),
                    timestamp: now,
                });
            }
            "importance_score" => {
                let preview = args
                    .and_then(|a| a.get("content"))
                    .and_then(Value::as_str)
                    .map_or_default(|s| {
                        if s.len() > 100 {
                            format!("{}...", s.get(..s.floor_char_boundary(100)).unwrap_or(s))
                        } else {
                            s.to_string()
                        }
                    });
                let channels = result.get("channels").or_else(|| result.get("breakdown"));
                let ch = |k: &str| {
                    channels
                        .and_then(|c| c.get(k))
                        .and_then(Value::as_f64)
                        .unwrap_or(0.0)
                };
                self.emit(VestigeEvent::ImportanceScored {
                    memory_id: None,
                    content_preview: preview,
                    composite_score: result
                        .get("compositeScore")
                        .or_else(|| result.get("composite_score"))
                        .and_then(Value::as_f64)
                        .unwrap_or(0.0),
                    novelty: ch("novelty"),
                    arousal: ch("arousal"),
                    reward: ch("reward"),
                    attention: ch("attention"),
                    timestamp: now,
                });
            }
            _ => {}
        }
    }
}
