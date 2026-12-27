#![allow(
    clippy::pedantic,
    clippy::redundant_clone,
    clippy::nonminimal_bool,
    clippy::large_stack_arrays,
    clippy::format_collect,
    clippy::format_push_string,
    clippy::unused_async,
    clippy::unused_self,
    clippy::used_underscore_binding,
    clippy::case_sensitive_file_extension_comparisons,
    clippy::map_unwrap_or,
    clippy::redundant_closure,
    clippy::manual_assert,
    clippy::unnecessary_debug_formatting,
    clippy::unreadable_literal,
    clippy::needless_continue,
    clippy::indexing_slicing,
    clippy::const_is_empty,
    clippy::overly_complex_bool_expr,
    dead_code,
    reason = "integration test suite style allowances"
)]
#![allow(
    unsafe_code,
    reason = "Rust 2024 std::env::set_var in isolated Sanhedrin symlink E2E test"
)]
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    reason = "integration test assertions"
)]
//! The dashboard's HTTP surface, driven through the real router over a
//! Strata log (the store every 4.0 install runs on).
//!
//! These tests send requests the way a browser or a local script does,
//! including the Host, Origin and Sec-Fetch headers a hostile page would
//! send, and check what comes back.

use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::Value;
use tower::ServiceExt;
use vestige_core::Storage;
use vestige_core::memory::IngestInput;

#[path = "dashboard_http_e2e/origin_and_reads.rs"]
mod origin_and_reads;
#[path = "dashboard_http_e2e/record_views.rs"]
mod record_views;
#[path = "dashboard_http_e2e/leases_and_streams.rs"]
mod leases_and_streams;
#[path = "dashboard_http_e2e/telemetry_views.rs"]
mod telemetry_views;
#[path = "dashboard_http_e2e/mutation_hardening.rs"]
mod mutation_hardening;
use leases_and_streams::*;

const PORT: u16 = 47512;
const HOST: &str = "127.0.0.1:47512";
const OWN_ORIGIN: &str = "http://127.0.0.1:47512";
const TEST_DASHBOARD_TOKEN: &str = "vestige-dashboard-e2e-token-0123456789abcdef";
const TEST_DASHBOARD_AUTH: &str = "Bearer vestige-dashboard-e2e-token-0123456789abcdef";

fn strata() -> (tempfile::TempDir, Arc<Storage>) {
    let dir = tempfile::tempdir().unwrap();
    let storage = vestige_mcp::strata_memory::open(dir.path()).unwrap();
    (dir, storage)
}

fn remember(storage: &Arc<Storage>, content: &str, tags: &[&str]) -> String {
    storage
        .ingest(IngestInput {
            content: content.to_string(),
            node_type: "fact".to_string(),
            tags: tags.iter().map(|tag| tag.to_string()).collect(),
            ..Default::default()
        })
        .unwrap()
        .id
}

fn link(storage: &Arc<Storage>, source: &str, target: &str) {
    let now = chrono::Utc::now();
    storage
        .save_connection(&vestige_core::ConnectionRecord {
            source_id: source.to_string(),
            target_id: target.to_string(),
            strength: 1.0,
            link_type: "derived_from".to_string(),
            created_at: now,
            last_activated: now,
            activation_count: 1,
        })
        .unwrap();
}

fn router(storage: &Arc<Storage>) -> Router {
    let state = vestige_mcp::dashboard::state::AppState::new(Arc::clone(storage), None);
    vestige_mcp::dashboard::build_guarded_router(
        state,
        vestige_mcp::dashboard::AccessGuard::with_token(PORT, Some(TEST_DASHBOARD_TOKEN)),
    )
    .0
}

fn router_with_engine(storage: &Arc<Storage>) -> Router {
    let cognitive = Arc::new(tokio::sync::Mutex::new(
        vestige_mcp::cognitive::CognitiveEngine::new(),
    ));
    let state = vestige_mcp::dashboard::state::AppState::new(Arc::clone(storage), Some(cognitive));
    vestige_mcp::dashboard::build_guarded_router(
        state,
        vestige_mcp::dashboard::AccessGuard::with_token(PORT, Some(TEST_DASHBOARD_TOKEN)),
    )
    .0
}

struct Reply {
    status: StatusCode,
    body: String,
}

impl Reply {
    fn json(&self) -> Value {
        serde_json::from_str(&self.body)
            .unwrap_or_else(|err| panic!("not JSON ({err}): {:?}", self.body))
    }
}

async fn send(
    app: &Router,
    method: &str,
    uri: &str,
    headers: &[(&str, &str)],
    body: Option<&str>,
) -> Reply {
    let mut request = Request::builder().method(method).uri(uri);
    for (name, value) in headers {
        request = request.header(*name, *value);
    }
    let request = request
        .body(body.map_or_else(Body::empty, |text| Body::from(text.to_string())))
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    Reply {
        status,
        body: String::from_utf8_lossy(&bytes).into_owned(),
    }
}

/// A same-origin authenticated request from the dashboard's own page.
async fn own(app: &Router, method: &str, uri: &str, body: Option<&str>) -> Reply {
    let mut headers = vec![("host", HOST), ("origin", OWN_ORIGIN)];
    if !matches!(method, "GET" | "HEAD" | "OPTIONS") {
        headers.push(("authorization", TEST_DASHBOARD_AUTH));
    }
    if body.is_some() {
        headers.push(("content-type", "application/json"));
    }
    send(app, method, uri, &headers, body).await
}

fn visible(storage: &Arc<Storage>, id: &str) -> bool {
    storage.get_node(id).unwrap().is_some()
}
