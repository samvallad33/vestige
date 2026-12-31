use super::{
    Arc, AtomicBool, AtomicU64, AtomicUsize, CognitiveEngine, ConsolidationClaim, DISCOVER_TTL_MS,
    Era, HashMap, InitializeRequest, InitializeResult, JsonRpcError, JsonRpcRequest,
    JsonRpcResponse, LEGACY_PROTOCOL_VERSIONS, ListToolsResult, MCP_VERSION, McpServer, Mutex,
    Ordering, SUPPORTED_PROTOCOL_VERSIONS, ServerCapabilities, ServerInfo, SessionAuthority,
    Storage, ToolDescription, ToolSurface, Value, VestigeConfig, VestigeEvent, attach_cache_hints,
    broadcast, build_tool, debug, decorate_modern_result, describe_full_schema_for_strata, info,
    json, load_process_actor, log_level_rank, reject_unknown_cursor, request_era,
    static_instructions, strip_withheld_actions, tools, validate_modern_meta, warn,
    withhold_on_strata,
};

impl McpServer {
    pub(super) fn new_inner(
        storage: Arc<Storage>,
        cognitive: Arc<Mutex<CognitiveEngine>>,
        event_tx: Option<broadcast::Sender<VestigeEvent>>,
    ) -> Self {
        let output_config =
            Arc::new(VestigeConfig::load_from_data_dir(storage.data_dir()).output());
        let actor = load_process_actor(&storage);
        tools::reflex::ensure_compiled_rules_bootstrapped(storage.as_ref());
        Self {
            storage,
            cognitive,
            actor,
            initialized: AtomicBool::new(false),
            logging_level: AtomicUsize::new(1),
            tool_call_count: AtomicU64::new(0),
            consolidating: Arc::new(AtomicBool::new(false)),
            event_tx,
            output_config,
            client_name: std::sync::OnceLock::new(),
            reflex: tools::reflex::new_connection(),
            authority: SessionAuthority::Agent,
        }
    }

    pub fn new(storage: Arc<Storage>, cognitive: Arc<Mutex<CognitiveEngine>>) -> Self {
        Self::new_inner(storage, cognitive, None)
    }

    pub fn new_with_events(
        storage: Arc<Storage>,
        cognitive: Arc<Mutex<CognitiveEngine>>,
        event_tx: broadcast::Sender<VestigeEvent>,
    ) -> Self {
        Self::new_inner(storage, cognitive, Some(event_tx))
    }

    pub fn with_hook_scoped_authority(mut self) -> Self {
        self.authority = SessionAuthority::HookScoped;
        self
    }

    pub fn with_owner_ingest_authority(mut self) -> Self {
        self.authority = SessionAuthority::OwnerIngest;
        self
    }

    pub fn with_commit_receipt_authority(mut self) -> Self {
        self.authority = SessionAuthority::CommitReceipt;
        self
    }

    pub fn with_control_plane_authority(mut self) -> Self {
        self.authority = SessionAuthority::ControlPlane;
        self
    }

    pub fn is_control_plane(&self) -> bool {
        self.authority == SessionAuthority::ControlPlane
    }

    pub fn is_hook_scoped(&self) -> bool {
        self.authority == SessionAuthority::HookScoped
    }

    pub fn is_owner_ingest(&self) -> bool {
        self.authority == SessionAuthority::OwnerIngest
    }

    pub fn is_commit_receipt(&self) -> bool {
        self.authority == SessionAuthority::CommitReceipt
    }

    pub fn tool_surface(&self) -> ToolSurface {
        match self.authority {
            SessionAuthority::Agent
            | SessionAuthority::HookScoped
            | SessionAuthority::OwnerIngest
            | SessionAuthority::CommitReceipt => ToolSurface::Agent3Tool,
            SessionAuthority::ControlPlane => ToolSurface::ControlPlane,
        }
    }

    /// The process actor did:key, ONLY when it is actually bound to the
    /// store. An unbound identity (key-file failure at startup) never
    /// claims provenance.
    pub(super) fn bound_actor_did(&self) -> Option<String> {
        let did = self.actor.did();
        (self.storage.process_actor_did().as_deref() == Some(did)).then(|| did.to_string())
    }

    pub fn resolve_actor_provenance(
        &self,
        claimed_role: Option<&str>,
    ) -> Option<(String, vestige_core::actor::RoleResolution)> {
        let did = self.bound_actor_did()?;
        let resolution = self
            .storage
            .actor_policy_snapshot()
            .ok()?
            .resolve(&did, claimed_role);
        Some((did, resolution))
    }

    pub fn actor_response_block(&self, claimed_role: Option<&str>) -> Option<serde_json::Value> {
        let (did, resolution) = self.resolve_actor_provenance(claimed_role)?;
        Some(json!({
            "id": did,
            "claimedRole": resolution.claimed_role,
            "effectiveRole": resolution.effective_role,
            "resolvedWeight": resolution.resolved_weight,
            "resolutionDisposition": resolution.disposition.as_str(),
            "policyVersion": resolution.policy_version,
        }))
    }

    pub(super) fn claim_consolidation(&self) -> Option<ConsolidationClaim> {
        self.consolidating
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .ok()
            .map(|_| ConsolidationClaim(Arc::clone(&self.consolidating)))
    }

    pub(super) fn emit(&self, event: VestigeEvent) {
        if let Some(ref tx) = self.event_tx {
            let _ = tx.send(event);
        }
    }

    pub async fn handle_request(&self, request: JsonRpcRequest) -> Option<JsonRpcResponse> {
        debug!("Handling request: {}", request.method);
        if request.id.is_none() {
            if request.method != "notifications/initialized" {
                debug!("Dropping JSON-RPC notification '{}'", request.method);
            }
            return None;
        }

        let era = request_era(&request);
        if era == Era::Modern
            && let Err(error) = validate_modern_meta(&request)
        {
            return Some(JsonRpcResponse::error(request.id, error));
        }

        if matches!(era, Era::LegacyHandshake | Era::LegacyDeclared)
            && !self.initialized.load(Ordering::Acquire)
            && !matches!(
                request.method.as_str(),
                "initialize" | "notifications/initialized" | "server/discover"
            )
        {
            warn!(
                "Rejecting request '{}': server not initialized",
                request.method
            );
            return Some(JsonRpcResponse::error(
                request.id,
                JsonRpcError::server_not_initialized(),
            ));
        }

        let mut result = match request.method.as_str() {
            "initialize" => self.handle_initialize(request.params),
            "notifications/initialized" => Err(JsonRpcError::invalid_request(
                "notifications/initialized must be sent without an id",
            )),
            "tools/list" => self.handle_tools_list(request.params.as_ref(), era),
            "tools/call" => self.handle_tools_call(request.params).await,
            "resources/list" => Self::handle_resources_list(request.params.as_ref(), era),
            "resources/templates/list" => {
                Self::handle_resources_templates_list(request.params.as_ref(), era)
            }
            "resources/read" => self.handle_resources_read(request.params, era).await,
            "server/discover" => Ok(Self::handle_server_discover()),
            "ping" => Ok(json!({})),
            "logging/setLevel" => match request
                .params
                .as_ref()
                .and_then(|p| p.get("level"))
                .and_then(Value::as_str)
                .and_then(log_level_rank)
            {
                Some(level) => {
                    self.logging_level.store(level, Ordering::Release);
                    Ok(json!({}))
                }
                None => Err(JsonRpcError::invalid_params(
                    "level must be debug, info, notice, warning, error, critical, alert, or emergency",
                )),
            },
            method => {
                warn!("Unknown method: {method}");
                Err(JsonRpcError::method_not_found())
            }
        };

        if era == Era::Modern
            && let Ok(value) = result.as_mut()
        {
            decorate_modern_result(value);
        }

        Some(match result {
            Ok(result) => JsonRpcResponse::success(request.id, result),
            Err(error) => JsonRpcResponse::error(request.id, error),
        })
    }

    pub(super) fn handle_server_discover() -> Value {
        json!({
            "resultType": "complete",
            "supportedVersions": SUPPORTED_PROTOCOL_VERSIONS,
            "capabilities": {
                "tools": { "listChanged": false },
                "resources": { "listChanged": false },
                "logging": {},
            },
            "instructions": static_instructions(),
            "ttlMs": DISCOVER_TTL_MS,
            "cacheScope": "public",
            "_meta": {
                "io.modelcontextprotocol/serverInfo": {
                    "name": "vestige",
                    "version": env!("CARGO_PKG_VERSION"),
                }
            },
        })
    }

    pub(super) fn handle_initialize(&self, params: Option<Value>) -> Result<Value, JsonRpcError> {
        let request: InitializeRequest = match params {
            Some(p) => serde_json::from_value(p)
                .map_err(|e| JsonRpcError::invalid_params(&e.to_string()))?,
            None => {
                return Err(JsonRpcError::invalid_params(
                    "initialize params are required",
                ));
            }
        };

        let negotiated_version =
            if LEGACY_PROTOCOL_VERSIONS.contains(&request.protocol_version.as_str()) {
                info!(
                    "Client requested supported protocol version {}, using it",
                    request.protocol_version
                );
                request.protocol_version
            } else {
                info!(
                    "Client requested unsupported protocol version {}, using {}",
                    request.protocol_version, MCP_VERSION
                );
                MCP_VERSION.to_string()
            };

        self.initialized.store(true, Ordering::Release);
        let _ = self.client_name.set(request.client_info.name);
        info!("MCP session initialized with protocol version {negotiated_version}");

        let list_changed = || HashMap::from([("listChanged".to_string(), json!(false))]);
        let result = InitializeResult {
            protocol_version: negotiated_version,
            server_info: ServerInfo {
                name: "vestige".to_string(),
                version: env!("CARGO_PKG_VERSION").to_string(),
            },
            capabilities: ServerCapabilities {
                tools: Some(list_changed()),
                resources: Some(list_changed()),
                prompts: None,
                logging: Some(HashMap::new()),
            },
            instructions: Some(
                crate::resources::proof_header::connect_instructions_for_surface(
                    self.storage.as_ref(),
                    self.tool_surface(),
                ),
            ),
        };
        serde_json::to_value(result).map_err(|e| JsonRpcError::internal_error(&e.to_string()))
    }

    pub fn logging_allows(&self, notification: &serde_json::Value) -> bool {
        notification
            .pointer("/params/level")
            .and_then(Value::as_str)
            .and_then(log_level_rank)
            .is_some_and(|level| level >= self.logging_level.load(Ordering::Acquire))
    }

    pub fn is_initialized(&self) -> bool {
        self.initialized.load(Ordering::Acquire)
    }

    pub(super) fn tool_catalog() -> Vec<ToolDescription> {
        vec![
            build_tool(
                "fossilize",
                "Fossilize",
                (false, false, false, false),
                "Single gated write for code-anchored decisions, research findings, supersessions (supersedes=[...]), and closures (closes=[...]).",
                &tools::fossilize::schema(),
            ),
            build_tool(
                "exhume",
                "Exhume",
                (true, false, true, false),
                "Deterministic memory exhume by exact id, handle, batch handles[] (up to 16), file path, tag_prefix, or recent=true. Zero vectors. Returns discovered_handles if an unindexed identifier is passed.",
                &tools::exhume::schema(),
            ),
            build_tool(
                "retrotrace",
                "Retrotrace",
                (false, false, false, false),
                "Recorded causal proof engine: action='walk' traces backward lineage with zero-friction file/symbol/raw_trace intake; action='blast' (or direction='forward') projects downstream incidents, directives, and contracts; action='fence' runs pre-edit Chesterton's Fence checks; action='why_not' explains graph obstructions; action='prove' bundles Reflex test witnesses.",
                &tools::retrotrace::schema(),
            ),
        ]
    }

    pub(super) fn control_plane_tool_catalog() -> Vec<ToolDescription> {
        vec![
            build_tool(
                "session",
                "Session",
                (false, false, false, false),
                "Session lifecycle, memory hooks, Reflex, intentions, codebase context and rule projection. Use params for action=reflex/intention/codebase; other actions use root fields.",
                &tools::session_unified::schema(),
            ),
            build_tool(
                "fossilize",
                "Fossilize",
                (false, false, false, false),
                "Single gated write and inline backfill. Save uses root fields; action=backfill takes its native payload in params. Anchors codebase records and recompiles fences on 'pinned'.",
                &tools::fossilize::schema(),
            ),
            build_tool(
                "exhume",
                "Exhume",
                (true, false, true, false),
                "Deterministic memory exhume by exact id, handle, batch handles[] (up to 16), file path, tag_prefix, or recent=true. Zero vectors. Parameters must be flat JSON keys; returns discovered_handles on refusal if an unindexed identifier is passed.",
                &tools::exhume::schema(),
            ),
            build_tool(
                "retrotrace",
                "Retrotrace",
                (false, false, false, false),
                "Recorded causal proof engine: action='walk' runs backward BFS with zero-friction intake enriched with diverse_causes, interaction_pairs, zombie_oscillations, trust_audit & env_drift; action='blast' (or direction='forward') projects downstream incidents, directives, and contracts; action='fence' runs forward Chesterton's Fence blame+Strata guard & zombie patch-id checks; action='why_not' proves minimal graph obstructions; action='ablate' runs isolated-worktree Halpern-Pearl hunk ablation + tautology check; action='prove' bundles Reflex test witnesses.",
                &tools::retrotrace::schema(),
            ),
            build_tool(
                "curate",
                "Curate",
                (false, true, false, false),
                "Graph and state operations: promote, demote, edit, native typed link, bridge and suppress. Complete memory/graph/ghostlink/dream/maintain operations use action plus params.",
                &tools::curate_unified::schema(),
            ),
            build_tool(
                "precedent",
                "Precedent",
                (false, false, false, false),
                "Guard stops, receipts, replay, commit proof, forgotten lessons, BLAKE3/Ed25519 verify_log, scan_secrets, and selftest. Proof may write artifacts when explicitly requested.",
                &tools::precedent::schema(),
            ),
        ]
    }

    pub(super) fn handle_tools_list(
        &self,
        params: Option<&Value>,
        era: Era,
    ) -> Result<Value, JsonRpcError> {
        reject_unknown_cursor(params)?;
        let mut tools = if self.is_control_plane() {
            Self::control_plane_tool_catalog()
        } else {
            Self::tool_catalog()
        };
        if crate::strata_memory::is_strata_backend(self.storage.as_ref()) {
            withhold_on_strata(&mut tools);
        }
        for tool in &mut tools {
            if tool.name == "exhume" {
                let mut meta = match tool.meta.take() {
                    Some(Value::Object(existing)) => existing,
                    _ => serde_json::Map::new(),
                };
                meta.insert(
                    "anthropic/maxResultSizeChars".to_string(),
                    Value::from(300_000_u64),
                );
                tool.meta = Some(Value::Object(meta));
            }
        }
        tools.sort_by(|a, b| a.name.cmp(&b.name));
        let mut result = serde_json::to_value(ListToolsResult { tools })
            .map_err(|e| JsonRpcError::internal_error(&e.to_string()))?;
        attach_cache_hints(&mut result, era, DISCOVER_TTL_MS);
        Ok(result)
    }

    pub(super) fn build_tool_guide(
        &self,
        arguments: Option<&Value>,
    ) -> Result<Result<Value, String>, JsonRpcError> {
        let catalog = self.handle_tools_list(None, Era::LegacyHandshake)?;
        let mut guide =
            tools::memory_status::tool_guide(&catalog, arguments.unwrap_or(&Value::Null));
        if crate::strata_memory::is_strata_backend(self.storage.as_ref())
            && let Ok(guide_val) = guide.as_mut()
            && let Some(entries) = guide_val.get_mut("tools").and_then(Value::as_array_mut)
        {
            for entry in entries.iter_mut() {
                let name = entry
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                if let Some(schema) = entry.get_mut("inputSchema") {
                    strip_withheld_actions(&name, schema);
                    describe_full_schema_for_strata(&name, schema);
                }
            }
        }
        Ok(guide)
    }
}
