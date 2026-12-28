//! MCP Server Core — routes JSON-RPC requests to tool and resource handlers.

use chrono::Utc;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
use std::io::{BufRead, BufReader, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use tokio::sync::{Mutex, broadcast};
use tracing::{debug, info, warn};

use crate::cognitive::CognitiveEngine;
use crate::dashboard::events::VestigeEvent;
use crate::protocol::messages::{
    CallToolRequest, CallToolResult, InitializeRequest, InitializeResult, ListResourcesResult,
    ListToolsResult, ReadResourceRequest, ReadResourceResult, ResourceContent, ResourceDescription,
    ServerCapabilities, ServerInfo, ToolAnnotations, ToolDescription, ToolResultContent,
};
use crate::protocol::types::{
    JsonRpcError, JsonRpcRequest, JsonRpcResponse, LEGACY_PROTOCOL_VERSIONS, MCP_VERSION,
    SUPPORTED_PROTOCOL_VERSIONS,
};
use crate::{resources, tools};
use vestige_core::{OutputConfig, Storage, VestigeConfig};

#[path = "server/dispatch.rs"]
mod dispatch;
#[path = "server/events.rs"]
mod events;
#[path = "server/modern.rs"]
mod modern;
#[path = "server/resource_rpc.rs"]
mod resource_rpc;
#[path = "server/session.rs"]
mod session;
#[path = "server/tools_call.rs"]
mod tools_call;
#[path = "server/withhold.rs"]
mod withhold;
pub(crate) use events::*;
use modern::{
    DISCOVER_TTL_MS, Era, STRATA_WITHHELD_ACTIONS, STRATA_WITHHELD_TOOLS, attach_cache_hints,
    call_tool_error, call_tool_json, decorate_modern_result, request_era, strata_withheld_call,
    unified_operation, validate_modern_meta, with_action,
};
use withhold::{
    build_tool, describe_full_schema_for_strata, is_hook_scoped_operation, is_hook_scoped_request,
    log_level_rank, reject_unknown_cursor, strip_withheld_actions, trace_enabled, withheld_call_in,
    withhold_on_strata,
};

const CANONICAL_TOOLS: [&str; 6] = [
    "session",
    "remember",
    "recall",
    "causal_walk",
    "curate",
    "precedent",
];
static ALIAS_AUDIT_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
static TOOL_EVENT_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn open_append_private(path: &std::path::Path) -> std::io::Result<std::fs::File> {
    let mut opts = std::fs::OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    opts.open(path)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionAuthority {
    Agent,
    HookScoped,
    OwnerIngest,
    CommitReceipt,
    ControlPlane,
}

/// Wire tool surface exposed to a connected client.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolSurface {
    Agent3Tool,
    ControlPlane,
}

/// MCP Server implementation
pub struct McpServer {
    storage: Arc<Storage>,
    cognitive: Arc<Mutex<CognitiveEngine>>,
    actor: Arc<vestige_core::actor::ProcessActor>,
    initialized: AtomicBool,
    logging_level: AtomicUsize,
    tool_call_count: AtomicU64,
    consolidating: Arc<AtomicBool>,
    event_tx: Option<broadcast::Sender<VestigeEvent>>,
    output_config: Arc<OutputConfig>,
    client_name: std::sync::OnceLock<String>,
    reflex: tools::reflex::ConnectionState,
    authority: SessionAuthority,
}

fn load_process_actor(storage: &Arc<Storage>) -> Arc<vestige_core::actor::ProcessActor> {
    let key_path = vestige_core::actor::actor_key_path_for_data_dir(storage.data_dir());
    match vestige_core::actor::ProcessActor::load_or_mint(&key_path) {
        Ok(actor) => {
            if let Err(error) = storage.set_process_actor(actor.did()) {
                warn!(%error, "could not bind the process actor; endorsements stay disabled");
            }
            Arc::new(actor)
        }
        Err(error) => {
            warn!(%error, path = %key_path.display(), "could not load or mint the actor key; endorsements stay disabled");
            Arc::new(vestige_core::actor::ProcessActor::mint())
        }
    }
}

struct ConsolidationClaim(Arc<AtomicBool>);

impl Drop for ConsolidationClaim {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

impl McpServer {}
