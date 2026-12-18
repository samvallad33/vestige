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

// ---------------------------------------------------------------------------
// B1: a third-party page or a rebound hostname must not reach the store.
// ---------------------------------------------------------------------------

#[tokio::test]
async fn a_cross_site_post_cannot_suppress_a_memory() {
    let (_dir, storage) = strata();
    let _first = remember(&storage, "the first memory", &[]);
    let target = remember(&storage, "a memory an attacker wants gone", &[]);
    let app = router(&storage);

    // No body: a CORS "simple request" that a browser sends without asking.
    let reply = send(
        &app,
        "POST",
        &format!("/api/memories/{target}/suppress"),
        &[("host", HOST), ("origin", "https://attacker.example")],
        None,
    )
    .await;
    assert_eq!(reply.status, StatusCode::FORBIDDEN, "{}", reply.body);
    assert!(visible(&storage, &target), "a cross-site POST retired it");
}

#[tokio::test]
async fn a_cross_site_form_post_cannot_demote() {
    let (_dir, storage) = strata();
    let target = remember(&storage, "demote me from a form", &[]);
    let before = storage.get_node(&target).unwrap().unwrap().reps;
    let app = router(&storage);

    let reply = send(
        &app,
        "POST",
        &format!("/api/memories/{target}/demote"),
        &[
            ("host", HOST),
            ("origin", "http://evil.example"),
            ("content-type", "application/x-www-form-urlencoded"),
        ],
        Some("a=b"),
    )
    .await;
    assert_eq!(reply.status, StatusCode::FORBIDDEN, "{}", reply.body);
    assert_eq!(storage.get_node(&target).unwrap().unwrap().reps, before);
}

#[tokio::test]
async fn cross_site_dream_and_consolidate_are_refused() {
    let (_dir, storage) = strata();
    remember(&storage, "one", &[]);
    let app = router_with_engine(&storage);
    for path in ["/api/dream", "/api/consolidate"] {
        let reply = send(
            &app,
            "POST",
            path,
            &[("host", HOST), ("origin", "http://evil.example")],
            None,
        )
        .await;
        assert_eq!(
            reply.status,
            StatusCode::FORBIDDEN,
            "{path}: {}",
            reply.body
        );
    }
}

#[tokio::test]
async fn a_rebound_hostname_reads_nothing() {
    let (_dir, storage) = strata();
    remember(&storage, "private note: rebinding must not read this", &[]);
    let app = router(&storage);

    for host in [
        "rebind.attacker.example:47512",
        "rebind.attacker.example",
        "127.0.0.1:1",
        "localhost.attacker.example:47512",
    ] {
        let reply = send(&app, "GET", "/api/memories", &[("host", host)], None).await;
        assert_eq!(
            reply.status,
            StatusCode::FORBIDDEN,
            "Host {host}: {}",
            reply.body
        );
        assert!(
            !reply.body.contains("private note"),
            "Host {host} read content"
        );
    }
    for host in [HOST, "localhost:47512", "LOCALHOST:47512"] {
        let reply = send(&app, "GET", "/api/memories", &[("host", host)], None).await;
        assert_eq!(reply.status, StatusCode::OK, "Host {host}: {}", reply.body);
    }
}

#[tokio::test]
async fn a_write_with_no_origin_needs_the_bearer_token() {
    let (_dir, storage) = strata();
    let target = remember(&storage, "promote me from a script", &[]);
    let before = storage.get_node(&target).unwrap().unwrap().reps;
    let app = router(&storage);

    let reply = send(
        &app,
        "POST",
        &format!("/api/memories/{target}/promote"),
        &[("host", HOST)],
        None,
    )
    .await;
    assert_eq!(reply.status, StatusCode::UNAUTHORIZED, "{}", reply.body);
    assert_eq!(storage.get_node(&target).unwrap().unwrap().reps, before);
}

#[tokio::test]
async fn a_cross_site_subresource_cannot_read_the_api() {
    let (_dir, storage) = strata();
    remember(&storage, "loaded by an img tag", &[]);
    let app = router(&storage);

    let reply = send(
        &app,
        "GET",
        "/api/memories",
        &[
            ("host", HOST),
            ("sec-fetch-site", "cross-site"),
            ("sec-fetch-mode", "no-cors"),
        ],
        None,
    )
    .await;
    assert_eq!(reply.status, StatusCode::FORBIDDEN, "{}", reply.body);

    // A link from another site still opens the dashboard itself.
    let reply = send(
        &app,
        "GET",
        "/dashboard",
        &[
            ("host", HOST),
            ("sec-fetch-site", "cross-site"),
            ("sec-fetch-mode", "navigate"),
        ],
        None,
    )
    .await;
    assert_ne!(reply.status, StatusCode::FORBIDDEN, "{}", reply.body);
}

#[tokio::test]
async fn the_dashboards_own_origin_still_writes() {
    let (_dir, storage) = strata();
    let target = remember(&storage, "promote me from the dashboard", &[]);
    let before = storage.get_node(&target).unwrap().unwrap().reps;
    let app = router(&storage);

    // Forged or bare Origin WITHOUT Authorization: Bearer must be rejected 401 (zero Origin bypass).
    for origin in [OWN_ORIGIN, "http://localhost:47512"] {
        let unauth = send(
            &app,
            "POST",
            &format!("/api/memories/{target}/promote"),
            &[("host", HOST), ("origin", origin)],
            None,
        )
        .await;
        assert_eq!(
            unauth.status,
            StatusCode::UNAUTHORIZED,
            "bare Origin without Bearer token must be rejected ({origin}): {}",
            unauth.body
        );
        assert_eq!(unauth.json()["code"], "auth_required");
    }
    assert_eq!(storage.get_node(&target).unwrap().unwrap().reps, before);

    // Same-origin dashboard write WITH Authorization: Bearer succeeds.
    for origin in [OWN_ORIGIN, "http://localhost:47512"] {
        let reply = send(
            &app,
            "POST",
            &format!("/api/memories/{target}/promote"),
            &[
                ("host", HOST),
                ("origin", origin),
                ("authorization", TEST_DASHBOARD_AUTH),
            ],
            None,
        )
        .await;
        assert_eq!(reply.status, StatusCode::OK, "{origin}: {}", reply.body);
    }
    assert_eq!(storage.get_node(&target).unwrap().unwrap().reps, before + 2);
}

// ---------------------------------------------------------------------------
// C22: /api/graph?sort=connected on a Strata log.
// ---------------------------------------------------------------------------

#[tokio::test]
async fn graph_sorted_by_connections_centers_on_the_hub() {
    let (_dir, storage) = strata();
    let hub = remember(&storage, "hub memory", &[]);
    let a = remember(&storage, "spoke a", &[]);
    let b = remember(&storage, "spoke b", &[]);
    let _newest = remember(&storage, "newest, isolated", &[]);
    link(&storage, &a, &hub);
    link(&storage, &b, &hub);
    let app = router(&storage);

    let reply = own(
        &app,
        "GET",
        "/api/graph?max_nodes=200&depth=3&sort=connected",
        None,
    )
    .await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
    let graph = reply.json();
    assert_eq!(graph["center_id"], hub, "{graph}");
    assert_eq!(graph["nodeCount"], 3, "{graph}");
    assert_eq!(graph["edgeCount"], 2, "{graph}");

    // The default (recent) view of a lonely newest memory falls back to the
    // densest cluster instead of one orb.
    let reply = own(&app, "GET", "/api/graph?max_nodes=200&depth=3", None).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
    assert_eq!(reply.json()["center_id"], hub);
}

#[tokio::test]
async fn graph_sorted_by_connections_falls_back_to_the_newest_memory() {
    let (_dir, storage) = strata();
    remember(&storage, "older", &[]);
    let newest = remember(&storage, "newest", &[]);
    let app = router(&storage);

    let reply = own(&app, "GET", "/api/graph?sort=connected", None).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
    assert_eq!(reply.json()["center_id"], newest);
}

// ---------------------------------------------------------------------------
// C23: the Memories search resolves exact handles across the whole store.
// ---------------------------------------------------------------------------

#[tokio::test]
async fn memory_search_finds_an_exact_id_or_tag_beyond_the_newest_page() {
    let (_dir, storage) = strata();
    let oldest = remember(&storage, "the oldest memory, tagged", &["ethena"]);
    for i in 0..45 {
        remember(&storage, &format!("filler memory {i}"), &[]);
    }
    let app = router(&storage);

    let reply = own(&app, "GET", &format!("/api/memories?handle={oldest}"), None).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
    let found = reply.json();
    assert_eq!(found["memories"][0]["id"], oldest, "{found}");
    assert_eq!(found["total"], 1, "{found}");
    assert_eq!(found["resolution"]["kind"], "memory", "{found}");

    let reply = own(&app, "GET", "/api/memories?handle=ethena", None).await;
    let found = reply.json();
    assert_eq!(found["memories"][0]["id"], oldest, "{found}");
    assert_eq!(found["resolution"]["kind"], "tag", "{found}");
}

#[tokio::test]
async fn memory_search_never_matches_free_text() {
    let (_dir, storage) = strata();
    remember(&storage, "refund policy for the ethena project", &[]);
    let app = router(&storage);

    let reply = own(&app, "GET", "/api/memories?handle=refund%20policy", None).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
    let found = reply.json();
    assert_eq!(found["total"], 0, "{found}");
    assert_eq!(found["memories"].as_array().unwrap().len(), 0, "{found}");
    assert!(
        found["resolution"]["handleRequired"].is_string(),
        "an unresolved search must say it needs a handle: {found}"
    );
}

// ---------------------------------------------------------------------------
// C24: totals cover the whole store, not the page that was returned.
// ---------------------------------------------------------------------------

#[tokio::test]
async fn memory_list_total_counts_the_whole_store() {
    let (_dir, storage) = strata();
    for i in 0..45 {
        remember(&storage, &format!("memory {i}"), &[]);
    }
    let app = router(&storage);

    let reply = own(&app, "GET", "/api/memories?limit=10", None).await;
    let page = reply.json();
    assert_eq!(page["memories"].as_array().unwrap().len(), 10, "{page}");
    assert_eq!(page["total"], 45, "{page}");
}

#[tokio::test]
async fn timeline_reports_the_window_total_and_rewrite_times() {
    let (_dir, storage) = strata();
    for i in 0..12 {
        remember(&storage, &format!("timeline memory {i}"), &[]);
    }
    let app = router(&storage);

    let reply = own(&app, "GET", "/api/timeline?days=365&limit=5", None).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
    let timeline = reply.json();
    assert_eq!(
        timeline["days"], 365,
        "the 365-day view was cut: {timeline}"
    );
    assert_eq!(timeline["totalMemories"], 12, "{timeline}");
    assert_eq!(timeline["returned"], 5, "{timeline}");
    assert_eq!(timeline["truncated"], true, "{timeline}");
    let first = &timeline["timeline"][0]["memories"][0];
    assert!(first["updatedAt"].is_string(), "{first}");
}

#[tokio::test]
async fn retention_distribution_measures_every_memory() {
    let (_dir, storage) = strata();
    // One past the 1,000-row sample the endpoint used to take.
    for i in 0..1001 {
        remember(&storage, &format!("retention memory {i}"), &[]);
    }
    let app = router(&storage);

    let reply = own(&app, "GET", "/api/retention-distribution", None).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
    let distribution = reply.json();
    assert_eq!(distribution["total"], 1001, "{distribution}");
    let bucketed: u64 = distribution["distribution"]
        .as_array()
        .unwrap()
        .iter()
        .map(|bucket| bucket["count"].as_u64().unwrap())
        .sum();
    assert_eq!(bucketed, 1001);
}

// ---------------------------------------------------------------------------
// C26: a feature 4.0 withholds answers with the reason, never a bare 500.
// ---------------------------------------------------------------------------

#[tokio::test]
async fn withheld_features_answer_with_a_structured_reason() {
    let (_dir, storage) = strata();
    let id = remember(&storage, "a memory behind the withheld routes", &[]);
    let app = router_with_engine(&storage);

    // The per-memory audit trail is not withheld: on Strata it answers with
    // the memory's own recorded write.
    let audit = own(&app, "GET", &format!("/api/memories/{id}/audit"), None).await;
    assert_eq!(audit.status, StatusCode::OK, "{}", audit.body);
    let events = audit.json()["events"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    assert!(
        events.iter().any(|event| event["action"] == "created"),
        "{}",
        audit.body
    );

    let explore = format!(r#"{{"action":"associations","from_id":"{id}"}}"#);
    let calls: Vec<(&str, String, Option<&str>)> = vec![
        ("GET", "/api/changelog?limit=100".into(), None),
        ("GET", "/api/search?q=x".into(), None),
        ("GET", "/api/memories?q=x".into(), None),
        (
            "POST",
            "/api/deep_reference".into(),
            Some(r#"{"query":"x"}"#),
        ),
        ("POST", "/api/explore".into(), Some(explore.as_str())),
        ("POST", format!("/api/memories/{id}/unsuppress"), None),
    ];
    for (method, uri, body) in calls {
        let reply = own(&app, method, &uri, body).await;
        assert_eq!(
            reply.status,
            StatusCode::NOT_IMPLEMENTED,
            "{method} {uri}: {}",
            reply.body
        );
        let error = reply.json()["error"]
            .as_str()
            .unwrap_or_default()
            .to_string();
        assert!(
            [
                "unavailable_in_4_0",
                "similarity_disabled",
                "pending_strata"
            ]
            .iter()
            .any(|code| error.starts_with(code)),
            "{method} {uri}: {error:?}"
        );
    }
}

#[tokio::test]
async fn backfill_is_available_and_http_preview_writes_nothing() {
    fn snapshot(dir: &std::path::Path) -> Vec<(std::path::PathBuf, Vec<u8>)> {
        let mut rows = Vec::new();
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                rows.extend(snapshot(&path));
            } else if matches!(
                path.file_name().and_then(|n| n.to_str()),
                Some("strata.lock" | ".serve.lock")
            ) {
                // Live store holds mandatory exclusive LockFileEx on Windows; skip lock files before reading.
                continue;
            } else {
                rows.push((path.clone(), std::fs::read(path).unwrap()));
            }
        }
        rows.sort_by(|a, b| a.0.cmp(&b.0));
        rows
    }
    let (dir, storage) = strata();
    let target = remember(
        &storage,
        "Maya felt off after dinner at Bangkok Garden",
        &["person:Maya", "place:Bangkok Garden"],
    );
    std::thread::sleep(std::time::Duration::from_millis(2));
    let trigger = remember(&storage, "Review Maya's older memories", &["person:Maya"]);
    let app = router_with_engine(&storage);
    let before = snapshot(dir.path());
    let missing = own(&app, "POST", "/api/backfill", Some("{}")).await;
    assert_eq!(missing.status, StatusCode::BAD_REQUEST, "{}", missing.body);
    let body = serde_json::json!({"trigger_id":trigger,"manual":true}).to_string();
    let preview = own(&app, "POST", "/api/backfill", Some(&body)).await;
    assert_eq!(preview.status, StatusCode::OK, "{}", preview.body);
    assert_eq!(preview.json()["would_change"], 1);
    assert_eq!(
        snapshot(dir.path()),
        before,
        "HTTP preview or invalid input wrote to Strata"
    );
    let body = serde_json::json!({"trigger_id":trigger,"manual":true,"dry_run":false}).to_string();
    let applied = own(&app, "POST", "/api/backfill", Some(&body)).await;
    assert_eq!(applied.status, StatusCode::OK, "{}", applied.body);
    assert_eq!(applied.json()["changes"][0]["memory_id"], target);
    assert!(
        applied.json()["changes"][0]["receipt_id"]
            .as_str()
            .is_some()
    );
}

// ---------------------------------------------------------------------------
// Receipts and runs on a Strata log: Field's receipt list and the Witness.
// ---------------------------------------------------------------------------

fn mutation_kinds(receipts: &Value) -> Vec<String> {
    receipts
        .as_array()
        .unwrap()
        .iter()
        .map(|receipt| {
            receipt["mutations"][0]["kind"]
                .as_str()
                .unwrap()
                .to_string()
        })
        .collect()
}

#[tokio::test]
async fn receipts_list_the_logs_write_effects_newest_first() {
    let (_dir, storage) = strata();
    let first = remember(&storage, "the first memory written", &[]);
    let second = remember(&storage, "the second memory written", &[]);
    link(&storage, &first, &second);
    storage.promote_memory(&first).unwrap();
    let hidden = remember(&storage, "a memory suppressed later", &[]);
    storage.suppress_memory(&hidden).unwrap();
    let app = router(&storage);

    let reply = own(&app, "GET", "/api/receipts?limit=60", None).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
    let answer = reply.json();
    let receipts = &answer["receipts"];
    assert_eq!(answer["total"], 4, "{answer}");
    assert_eq!(
        mutation_kinds(receipts),
        ["promoted", "edge_recorded", "created", "created"],
        "{answer}"
    );
    let named: Vec<&str> = receipts
        .as_array()
        .unwrap()
        .iter()
        .map(|receipt| receipt["retrieved"][0].as_str().unwrap())
        .collect();
    assert_eq!(named, [&first, &first, &second, &first], "{answer}");
    assert!(
        !answer.to_string().contains(&hidden),
        "a suppressed memory's receipts stay hidden: {answer}"
    );

    // Each listed receipt is exactly the one its `eff-` id resolves to.
    for receipt in receipts.as_array().unwrap() {
        let id = receipt["receipt_id"].as_str().unwrap();
        assert!(id.starts_with("eff-"), "{id}");
        let one = own(&app, "GET", &format!("/api/receipts/{id}"), None).await;
        assert_eq!(one.status, StatusCode::OK, "{}", one.body);
        assert_eq!(&one.json(), receipt);
    }

    let reply = own(&app, "GET", "/api/receipts?limit=2", None).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
    assert_eq!(
        mutation_kinds(&reply.json()["receipts"]),
        ["promoted", "edge_recorded"]
    );
}

#[tokio::test]
async fn traces_list_each_memorys_recorded_history_as_a_run() {
    let (_dir, storage) = strata();
    let first = remember(&storage, "the memory a run is keyed by", &[]);
    let second = remember(&storage, "the memory it was derived from", &[]);
    link(&storage, &first, &second);
    storage.promote_memory(&first).unwrap();
    let hidden = remember(&storage, "a memory suppressed later", &[]);
    storage.suppress_memory(&hidden).unwrap();
    let app = router(&storage);

    let reply = own(&app, "GET", "/api/traces?limit=48", None).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
    let answer = reply.json();
    assert_eq!(answer["total"], 2, "{answer}");
    let runs = answer["runs"].as_array().unwrap();
    // Newest activity first: the promote names `first`, the edge `second`.
    assert_eq!(runs[0]["runId"], first.as_str(), "{answer}");
    assert_eq!(runs[0]["firstTool"], "created", "{answer}");
    assert_eq!(runs[0]["eventCount"], 3, "{answer}");
    assert_eq!(runs[0]["writeCount"], 3, "{answer}");
    assert_eq!(runs[0]["retrievedCount"], 0, "{answer}");
    assert_eq!(runs[1]["runId"], second.as_str(), "{answer}");
    assert_eq!(runs[1]["eventCount"], 2, "{answer}");
    assert!(runs[0]["startedAt"].as_i64().unwrap() > 0, "{answer}");
    assert!(
        runs[0]["lastAt"].as_i64().unwrap() >= runs[0]["startedAt"].as_i64().unwrap(),
        "{answer}"
    );

    // The run's timeline, oldest first, one write per admitted effect.
    let reply = own(&app, "GET", &format!("/api/traces/{first}"), None).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
    let trace = reply.json();
    assert_eq!(trace["runId"], first.as_str(), "{trace}");
    assert_eq!(trace["summary"]["eventCount"], 3, "{trace}");
    let events = trace["events"].as_array().unwrap();
    let kinds: Vec<&str> = events
        .iter()
        .map(|event| {
            assert_eq!(event["type"], "memory.write", "{event}");
            assert_eq!(event["runId"], first.as_str(), "{event}");
            event["diff"]["kind"].as_str().unwrap()
        })
        .collect();
    assert_eq!(kinds, ["created", "edge_recorded", "promoted"], "{trace}");
    assert_eq!(
        events[1]["diff"]["edge"]["target"],
        second.as_str(),
        "{trace}"
    );
    assert_eq!(
        events[1]["diff"]["edge"]["linkType"], "derived_from",
        "{trace}"
    );

    // The run's receipts are exactly the ones its events cite, newest first.
    let reply = own(
        &app,
        "GET",
        &format!("/api/receipts?run={first}&limit=24"),
        None,
    )
    .await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
    let run_receipts: Vec<Value> = reply.json()["receipts"].as_array().unwrap().clone();
    let cited: Vec<&Value> = events
        .iter()
        .rev()
        .map(|event| &event["diff"]["receiptId"])
        .collect();
    let listed: Vec<&Value> = run_receipts
        .iter()
        .map(|receipt| &receipt["receipt_id"])
        .collect();
    assert_eq!(listed, cited);

    // The edge is part of the target's run too, named by its writer.
    let reply = own(&app, "GET", &format!("/api/receipts?run={second}"), None).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
    let receipts = reply.json()["receipts"].clone();
    assert_eq!(mutation_kinds(&receipts), ["edge_recorded", "created"]);
    assert_eq!(receipts[0]["retrieved"][0], first.as_str());

    let reply = own(&app, "GET", &format!("/api/traces/{first}/export"), None).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
    assert_eq!(reply.json()["events"].as_array().unwrap().len(), 3);

    // A suppressed memory, or an id no memory has, is no run.
    for missing in [hidden.as_str(), "mem-ffffffffffffffff"] {
        let reply = own(&app, "GET", &format!("/api/traces/{missing}"), None).await;
        assert_eq!(
            reply.status,
            StatusCode::NOT_FOUND,
            "{missing}: {}",
            reply.body
        );
        let reply = own(&app, "GET", &format!("/api/receipts?run={missing}"), None).await;
        assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
        assert_eq!(reply.json()["total"], 0, "{missing}");
    }
}

/// The Stats page's "Consolidate memory" button. On a Strata log every phase
/// is a no-op, so an all-zero reply would show as a completed pass. It is
/// refused with the reason, and no consolidation is announced.
#[tokio::test]
async fn consolidate_on_a_strata_log_is_refused_not_reported_as_a_zero_pass() {
    let (_dir, storage) = strata();
    remember(&storage, "a memory consolidation would not touch", &[]);
    let (app, state) = vestige_mcp::dashboard::build_guarded_router(
        vestige_mcp::dashboard::state::AppState::new(Arc::clone(&storage), None),
        vestige_mcp::dashboard::AccessGuard::with_token(PORT, Some(TEST_DASHBOARD_TOKEN)),
    );
    let mut events = state.subscribe();

    let reply = own(&app, "POST", "/api/consolidate", None).await;
    assert_eq!(reply.status, StatusCode::NOT_IMPLEMENTED, "{}", reply.body);
    let answer = reply.json();
    assert_eq!(answer["code"], "unavailable_in_4_0", "{answer}");
    let error = answer["error"].as_str().unwrap_or_default();
    assert!(error.starts_with("unavailable_in_4_0"), "{error}");
    assert!(error.contains("no-op on a Strata log"), "{error}");
    assert!(answer.get("nodesProcessed").is_none(), "{answer}");
    while let Ok(event) = events.try_recv() {
        assert!(
            !matches!(
                event,
                vestige_mcp::dashboard::events::VestigeEvent::ConsolidationStarted { .. }
                    | vestige_mcp::dashboard::events::VestigeEvent::ConsolidationCompleted { .. }
            ),
            "a refused consolidation was announced"
        );
    }
}

#[tokio::test]
async fn a_script_with_the_bearer_token_can_write() {
    let (_dir, storage) = strata();
    let target = remember(&storage, "promote me with the token", &[]);
    let before = storage.get_node(&target).unwrap().unwrap().reps;
    let token = "test-token-0123456789abcdef0123456789abcdef";
    let state = vestige_mcp::dashboard::state::AppState::new(Arc::clone(&storage), None);
    let (app, _) = vestige_mcp::dashboard::build_guarded_router(
        state,
        vestige_mcp::dashboard::AccessGuard::with_token(PORT, (!token.is_empty()).then_some(token)),
    );
    let uri = format!("/api/memories/{target}/promote");

    let wrong = send(
        &app,
        "POST",
        &uri,
        &[("host", HOST), ("authorization", "Bearer not-the-token")],
        None,
    )
    .await;
    assert_eq!(wrong.status, StatusCode::FORBIDDEN, "{}", wrong.body);
    assert_eq!(wrong.json()["code"], "auth_invalid");

    for scheme in ["Bearer", "bearer"] {
        let bearer = format!("{scheme} {token}");
        let reply = send(
            &app,
            "POST",
            &uri,
            &[("host", HOST), ("authorization", bearer.as_str())],
            None,
        )
        .await;
        assert_eq!(reply.status, StatusCode::OK, "{scheme}: {}", reply.body);
    }
    assert_eq!(storage.get_node(&target).unwrap().unwrap().reps, before + 2);

    // The token does not excuse a foreign page: a browser sends its Origin.
    let bearer_token = format!("Bearer {token}");
    let reply = send(
        &app,
        "POST",
        &uri,
        &[
            ("host", HOST),
            ("origin", "https://attacker.example"),
            ("authorization", bearer_token.as_str()),
        ],
        None,
    )
    .await;
    assert_eq!(reply.status, StatusCode::FORBIDDEN, "{}", reply.body);
}

/// #370 B31. The token file follows the data directory (#442). The refusal
/// must not send a script looking in the platform default.
#[tokio::test]
async fn a_script_is_told_the_token_lives_beside_the_data_directory() {
    let (_dir, storage) = strata();
    let target = remember(&storage, "needs a token", &[]);
    let app = router(&storage);
    let reply = send(
        &app,
        "POST",
        &format!("/api/memories/{target}/promote"),
        &[("host", HOST)],
        None,
    )
    .await;
    assert_eq!(reply.status, StatusCode::UNAUTHORIZED, "{}", reply.body);
    let message = reply.json()["error"].as_str().unwrap_or("").to_string();
    assert!(
        message.contains("beside this process's data directory"),
        "{message}"
    );
    assert!(
        !message.contains("default Vestige data directory"),
        "{message}"
    );
}

#[tokio::test]
async fn a_strata_suppression_does_not_claim_it_can_be_undone() {
    let (_dir, storage) = strata();
    let target = remember(&storage, "suppressed from the dashboard", &[]);
    let app = router(&storage);

    let reply = own(
        &app,
        "POST",
        &format!("/api/memories/{target}/suppress"),
        None,
    )
    .await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
    let answer = reply.json();
    assert_eq!(answer["suppressed"], true, "{answer}");
    assert_eq!(answer["reversible"], false, "{answer}");
    assert!(answer["reversibleUntil"].is_null(), "{answer}");
    assert!(!visible(&storage, &target));

    let reply = own(
        &app,
        "POST",
        &format!("/api/memories/{target}/unsuppress"),
        None,
    )
    .await;
    assert_eq!(reply.status, StatusCode::NOT_IMPLEMENTED, "{}", reply.body);
}

// ---------------------------------------------------------------------------
// B29: a dashboard only `vestige dashboard` runs asked for stops with the last.
// ---------------------------------------------------------------------------

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

async fn answers(port: u16) -> bool {
    tokio::net::TcpStream::connect(("127.0.0.1", port))
        .await
        .is_ok()
}

fn on_demand(storage: &Arc<Storage>) -> vestige_mcp::dashboard::DashboardOnDemand {
    let cognitive = Arc::new(tokio::sync::Mutex::new(
        vestige_mcp::cognitive::CognitiveEngine::new(),
    ));
    let (event_tx, _) = tokio::sync::broadcast::channel(16);
    vestige_mcp::dashboard::DashboardOnDemand::new(Arc::clone(storage), cognitive, event_tx)
}

#[tokio::test]
async fn a_leased_dashboard_stops_with_its_last_lease() {
    let (_dir, storage) = strata();
    let dashboard = on_demand(&storage);
    let port = free_port();

    let first = dashboard.lease(port).await.unwrap();
    let second = dashboard.lease(free_port()).await.unwrap();
    assert_eq!(first.port, port);
    assert_eq!(second.port, port, "a second lease shares the running port");
    assert!(answers(port).await);

    second.release().await;
    assert!(answers(port).await, "one lease still holds it");
    first.release().await;
    let release_deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while answers(port).await {
        assert!(
            std::time::Instant::now() < release_deadline,
            "the listener outlived its last lease"
        );
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }

    // Dropping a lease (the attach connection closing) releases it too, and
    // the port serves again on the next request.
    let again = dashboard.lease(port).await.unwrap();
    assert!(answers(port).await);
    drop(again);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while answers(port).await {
        assert!(
            std::time::Instant::now() < deadline,
            "a dropped lease kept it serving"
        );
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
}

#[tokio::test]
async fn a_dashboard_this_process_asked_for_outlives_leases() {
    let (_dir, storage) = strata();
    let dashboard = on_demand(&storage);
    let port = free_port();

    assert_eq!(dashboard.ensure(port).await.unwrap(), port);
    let lease = dashboard.lease(free_port()).await.unwrap();
    assert_eq!(lease.port, port);
    lease.release().await;
    assert!(
        answers(port).await,
        "VESTIGE_DASHBOARD_ENABLED's dashboard stopped"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn sanhedrin_symlinked_latest_json_returns_forbidden() {
    let (_dir, storage) = strata();
    let app = router(&storage);
    // 6. Symlinked `latest.json` in `VESTIGE_SANHEDRIN_STATE_DIR` returns 403 FORBIDDEN!
    {
        let sanh_dir = tempfile::tempdir().expect("sanh tempdir");
        let target_secret = sanh_dir.path().join("outside.json");
        std::fs::write(&target_secret, r#"{"receiptId":"stolen"}"#).unwrap();
        std::os::unix::fs::symlink(&target_secret, sanh_dir.path().join("latest.json")).unwrap();
        // SAFETY: isolated test directory override for Sanhedrin latest.json symlink check.
        unsafe {
            std::env::set_var("VESTIGE_SANHEDRIN_STATE_DIR", sanh_dir.path());
        }
        let latest_res = own(&app, "GET", "/api/sanhedrin/latest", None).await;
        let appeal_res = own(
            &app,
            "POST",
            "/api/sanhedrin/appeal",
            Some(r#"{"reason":"stale","note":"test"}"#),
        )
        .await;
        // SAFETY: restoring env immediately after handler check.
        unsafe {
            std::env::remove_var("VESTIGE_SANHEDRIN_STATE_DIR");
        }
        assert_eq!(latest_res.status, StatusCode::FORBIDDEN);
        assert_eq!(appeal_res.status, StatusCode::FORBIDDEN);
    }
}

#[tokio::test]
async fn observatory_coop_coep_cinema_proof_frame_and_precedent_execution_fields() {
    let (_dir, storage) = strata();
    let app = router(&storage);

    // 1. Observatory bootstrap endpoint carries COOP + COEP isolation headers.
    let req = Request::builder()
        .method("GET")
        .uri("/api/observatory/bootstrap")
        .header("host", HOST)
        .header("origin", OWN_ORIGIN)
        .body(Body::empty())
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers()
            .get("cross-origin-opener-policy")
            .and_then(|v| v.to_str().ok()),
        Some("same-origin")
    );
    assert_eq!(
        resp.headers()
            .get("cross-origin-embedder-policy")
            .and_then(|v| v.to_str().ok()),
        Some("require-corp")
    );
    let csp_hdr = resp
        .headers()
        .get("content-security-policy")
        .and_then(|v| v.to_str().ok())
        .expect("content-security-policy header must be present");
    assert!(
        csp_hdr.contains("'wasm-unsafe-eval'"),
        "CSP must allow WebAssembly instantiation ('wasm-unsafe-eval'): {csp_hdr}"
    );
    assert!(
        csp_hdr.contains("worker-src 'self' blob:"),
        "CSP must allow WebAssembly worker blobs (worker-src 'self' blob:): {csp_hdr}"
    );

    // Missing static `.js` and `.wasm` assets MUST return 404 Not Found (never 200 SPA HTML).
    for missing_asset in [
        "/dashboard/_app/immutable/chunks/nonexistent_missing_chunk.js",
        "/dashboard/wasm/nonexistent_missing_module.wasm",
    ] {
        let asset_res = own(&app, "GET", missing_asset, None).await;
        assert_eq!(
            asset_res.status,
            StatusCode::NOT_FOUND,
            "missing static asset `{missing_asset}` must return 404, got {}: {}",
            asset_res.status,
            asset_res.body
        );
    }

    // Intact populated Strata store must report `status: "healthy"` on `/api/health`.
    let _health_mem = remember(
        &storage,
        "Intact Strata log health check record",
        &["health-probe"],
    );
    let health_res = own(&app, "GET", "/api/health", None).await;
    assert_eq!(health_res.status, StatusCode::OK, "{}", health_res.body);
    let health_json = health_res.json();
    assert_eq!(
        health_json["status"],
        serde_json::json!("healthy"),
        "intact Strata store must report healthy status: {health_json}"
    );

    // 2. cinema_proof_frame shapes ALLOW vs STOP frames strictly without spawning external processes.
    let allow_frame = vestige_mcp::dashboard::handlers::cinema_proof_frame(&serde_json::json!({
        "decision": "ALLOW",
    }));
    assert_eq!(allow_frame["stop"], serde_json::json!(false));
    assert_eq!(allow_frame["kind"], serde_json::json!("not-stop"));

    let digest_hex = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let stop_frame = vestige_mcp::dashboard::handlers::cinema_proof_frame(&serde_json::json!({
        "decision": "STOP",
        "digest": digest_hex,
        "commitment": "OP-006",
        "chain_break": false,
    }));
    assert_eq!(stop_frame["stop"], serde_json::json!(true));
    assert_eq!(stop_frame["kind"], serde_json::json!("stop"));
    assert_eq!(
        stop_frame["proof_handle"],
        serde_json::json!("op-receipt-0123456789abcdef")
    );
    assert_eq!(stop_frame["tool_process_created"], serde_json::json!(false));

    // 3. precedent::execute_wide_in_home preserves execution fields, derives runtime, and masks secrets.
    let op_home = tempfile::tempdir().unwrap();
    let receipts_dir = op_home.path().join("receipts");
    std::fs::create_dir_all(&receipts_dir).unwrap();
    let today_file = receipts_dir.join(format!("{}.jsonl", chrono::Utc::now().format("%Y-%m-%d")));
    let rec = serde_json::json!({
        "ts": chrono::Utc::now().to_rfc3339(),
        "decision": "STOP",
        "source": "vestige-hook:cursor",
        "session": "sess-exec-fields",
        "cwd": op_home.path().to_string_lossy(),
        "tool": "Bash",
        "action_preview": "curl api",
        "rule": "OP-006",
        "commitment": "OP-006",
        "why": "blocked command",
        "owasp_asi": "ASI01",
        "latency_us": 142,
        "event": "PreToolUse",
        "target": "deploy token=testval123",
        "command": "curl api_key=testval123 https://example.com",
        "call": "Bash(deploy)",
        "provider_id": "anthropic",
        "prev": "0".repeat(64),
        "digest": digest_hex,
    });
    std::fs::write(
        &today_file,
        format!("{}\n", serde_json::to_string(&rec).unwrap()),
    )
    .unwrap();

    let wide = vestige_mcp::tools::precedent::execute_wide_in_home(
        op_home.path(),
        Some(serde_json::json!({ "since": "24h", "limit": 10 })),
        100,
    )
    .unwrap();
    let items = wide["items"].as_array().unwrap();
    assert_eq!(items.len(), 1, "expected 1 wide precedent item: {wide}");
    let item = &items[0];
    assert_eq!(item["owasp_asi"], serde_json::json!("ASI01"));
    assert_eq!(item["latency_us"], serde_json::json!(142));
    assert_eq!(item["event"], serde_json::json!("PreToolUse"));
    assert_eq!(item["call"], serde_json::json!("Bash(deploy)"));
    assert_eq!(item["provider_id"], serde_json::json!("anthropic"));
    assert_eq!(item["runtime"], serde_json::json!("cursor"));
    assert_eq!(item["target"], serde_json::json!("deploy [REDACTED]"));
    assert_eq!(
        item["command"],
        serde_json::json!("curl [REDACTED] https://example.com")
    );
}

// ---------------------------------------------------------------------------
// Gate 6: End-to-End UDP -> /ws binary TelemetryFrame burst + latency check.
// ---------------------------------------------------------------------------

async fn read_ws_frame(stream: &mut tokio::net::TcpStream) -> (u8, Vec<u8>) {
    use tokio::io::AsyncReadExt;
    let mut hdr = [0u8; 2];
    stream.read_exact(&mut hdr).await.unwrap();
    let opcode = hdr[0] & 0x0f;
    let masked = (hdr[1] & 0x80) != 0;
    let len_byte = hdr[1] & 0x7f;
    let payload_len: usize = match len_byte {
        126 => {
            let mut ext = [0u8; 2];
            stream.read_exact(&mut ext).await.unwrap();
            u16::from_be_bytes(ext) as usize
        }
        127 => {
            let mut ext = [0u8; 8];
            stream.read_exact(&mut ext).await.unwrap();
            u64::from_be_bytes(ext) as usize
        }
        n => n as usize,
    };
    let mask = if masked {
        let mut m = [0u8; 4];
        stream.read_exact(&mut m).await.unwrap();
        Some(m)
    } else {
        None
    };
    let mut payload = vec![0u8; payload_len];
    stream.read_exact(&mut payload).await.unwrap();
    if let Some(m) = mask {
        for (i, b) in payload.iter_mut().enumerate() {
            *b ^= m[i & 3];
        }
    }
    (opcode, payload)
}

#[tokio::test]
async fn telemetry_spine_udp_to_ws_e2e_burst_and_latency() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use vestige_telemetry::{
        BlockReason, EventKind, GateVerdict, PassportEventKind, PassportLifecyclePayload,
        RsbHydrationPayload, RuntimeKind, StrataCommitPayload, TELEMETRY_FRAME_BYTES,
        TelemetryFrame, fnv1a_64, q16_from_int,
    };

    let (_dir, storage) = strata();
    let port = free_port();
    let (app, state) = vestige_mcp::dashboard::build_router(Arc::clone(&storage), None, port);
    let udp_addr = vestige_mcp::dashboard::bind_test_udp_listener(state.clone()).await;

    let listener = tokio::net::TcpListener::bind(("127.0.0.1", port))
        .await
        .unwrap();
    let stop_state = state.clone();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app)
            .with_graceful_shutdown(async move { stop_state.stopped().await })
            .await;
    });

    // Perform RFC 6455 WebSocket upgrade on /ws with matching localhost Host/Origin.
    let mut ws = tokio::net::TcpStream::connect(("127.0.0.1", port))
        .await
        .unwrap();
    let req = format!(
        "GET /ws HTTP/1.1\r\n\
         Host: 127.0.0.1:{port}\r\n\
         Origin: http://127.0.0.1:{port}\r\n\
         Upgrade: websocket\r\n\
         Connection: Upgrade\r\n\
         Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
         Sec-WebSocket-Version: 13\r\n\r\n"
    );
    ws.write_all(req.as_bytes()).await.unwrap();

    // Read HTTP 101 response headers.
    let mut header_buf = Vec::new();
    let mut byte = [0u8; 1];
    while !header_buf.ends_with(b"\r\n\r\n") {
        ws.read_exact(&mut byte).await.unwrap();
        header_buf.push(byte[0]);
    }
    let header_str = String::from_utf8_lossy(&header_buf);
    assert!(
        header_str.starts_with("HTTP/1.1 101"),
        "expected 101 Switching Protocols, got: {header_str}"
    );

    // Build the 6-frame burst covering every Observatory telemetry event type.
    let mut tool_label = [0u8; 32];
    tool_label[..4].copy_from_slice(b"Bash");
    let mut stdout_slice = [0u8; 128];
    let pty_msg = b"\x1b]133;A\x07$ cargo test\n\x1b]133;C\x07ok\n\x1b]133;D;0\x07";
    stdout_slice[..pty_msg.len()].copy_from_slice(pty_msg);

    let mut pre_pass = vestige_mcp::dashboard::state::zeroed_pre_tool_use_payload();
    pre_pass.runtime_id = RuntimeKind::ClaudeCode as u8;
    pre_pass.verdict = GateVerdict::Pass as u8;
    pre_pass.block_reason = BlockReason::None as u8;
    pre_pass.tool_label_len = 4;
    pre_pass.latency_us = 320;
    pre_pass.tool_name_hash = fnv1a_64(b"Bash");
    pre_pass.target_resource_id = fnv1a_64(b"crates/vestige-observatory");
    pre_pass.tool_label = tool_label;
    pre_pass.session_hash = fnv1a_64(b"sess-e2e-1");
    pre_pass.set_target_preview(b"crates/vestige-observatory");

    let mut pre_block = vestige_mcp::dashboard::state::zeroed_pre_tool_use_payload();
    pre_block.runtime_id = RuntimeKind::Codex as u8;
    pre_block.verdict = GateVerdict::Block as u8;
    pre_block.block_reason = BlockReason::VestigeRules as u8;
    pre_block.tool_label_len = 4;
    pre_block.latency_us = 410;
    pre_block.tool_name_hash = fnv1a_64(b"Bash");
    pre_block.target_resource_id = fnv1a_64(b"rm -rf /");
    pre_block.tool_label = tool_label;
    pre_block.session_hash = fnv1a_64(b"sess-e2e-1");
    pre_block.set_rule_id("OP-001");
    pre_block.set_owasp_asi("ASI01");
    pre_block.set_target_preview(b"rm -rf /");

    let mut post_ok = vestige_mcp::dashboard::state::zeroed_post_tool_use_payload();
    post_ok.runtime_id = RuntimeKind::ClaudeCode as u8;
    post_ok.touched_count = 2;
    post_ok.slice_len = u16::try_from(pty_msg.len()).unwrap_or(128);
    post_ok.exit_code = 0;
    post_ok.tool_name_hash = fnv1a_64(b"Bash");
    post_ok.target_resource_id = fnv1a_64(b"crates/vestige-observatory");
    post_ok.touched_node_ids = [101, 102, 0, 0];
    post_ok.stdout_diff_slice = stdout_slice;
    post_ok.session_hash = fnv1a_64(b"sess-e2e-1");
    post_ok.tool_label = tool_label;
    post_ok.tool_label_len = 4;

    let burst = [
        TelemetryFrame::from_rsb_hydration(
            1,
            1_000,
            &RsbHydrationPayload {
                query_anchor: [q16_from_int(1), q16_from_int(2), 0, 0],
                candidate_count: 24,
                winning_count: 3,
                winning_node_ids: [101, 102, 103, 0],
                fsrs_stability_deltas: [q16_from_int(4), q16_from_int(2), q16_from_int(1), 0],
                retroactive_salience_boost: q16_from_int(3),
                _pad: 0,
                query_hash: fnv1a_64(b"observatory"),
            },
        ),
        TelemetryFrame::from_pre_tool_use(2, 2_000, &pre_pass),
        TelemetryFrame::from_pre_tool_use(3, 3_000, &pre_block),
        TelemetryFrame::from_post_tool_use(4, 4_000, &post_ok),
        TelemetryFrame::from_strata_commit(
            5,
            5_000,
            &StrataCommitPayload {
                merkle_tip: [0xAB; 32],
                receipt_id: [0xCD; 32],
                parent_edge_ids: [101, 102, 0, 0],
                parent_count: 2,
                crypto_suite: 1,
            },
        ),
        TelemetryFrame::from_passport_lifecycle(
            6,
            6_000,
            &PassportLifecyclePayload {
                lifecycle_kind: PassportEventKind::Fork as u8,
                _pad: [0; 3],
                status_code: 0,
                branch_id: 77,
                parent_branch_id: 1,
                itc_pair_bytes: [0x55; 32],
            },
        ),
    ];

    // Emit over non-blocking local UDP socket and measure per-frame latency.
    let sender = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
    sender.set_nonblocking(true).unwrap();
    // Warm up socket send path once.
    let _ = sender.send_to(b"warm", udp_addr);

    let t0 = std::time::Instant::now();
    for frame in &burst {
        let sent = sender.send_to(frame.as_bytes(), udp_addr).unwrap();
        assert_eq!(sent, TELEMETRY_FRAME_BYTES);
    }
    let avg_udp_us = t0.elapsed().as_micros() / burst.len() as u128;
    assert!(
        avg_udp_us < 50,
        "non-blocking UDP emission exceeded 50 us budget: avg {avg_udp_us} us"
    );

    // Receive all 6 binary frames from /ws (ignoring any text/ping control frames).
    let mut received = Vec::with_capacity(burst.len());
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(3);
    while received.len() < burst.len() {
        let (opcode, payload) = tokio::time::timeout_at(deadline, read_ws_frame(&mut ws))
            .await
            .expect("timed out waiting for binary TelemetryFrame on /ws");
        if opcode == 0x2 && payload.len() == TELEMETRY_FRAME_BYTES {
            let frame = *TelemetryFrame::from_bytes(&payload).expect("valid TelemetryFrame");
            assert_ne!(
                frame.kind(),
                EventKind::EventsDropped,
                "unexpected EventsDropped backpressure marker"
            );
            received.push(frame);
        }
    }

    let kinds: Vec<EventKind> = received.iter().map(TelemetryFrame::kind).collect();
    assert_eq!(
        kinds,
        vec![
            EventKind::RsbHydration,
            EventKind::OperatorPreToolUse,
            EventKind::OperatorPreToolUse,
            EventKind::OperatorPostToolUse,
            EventKind::StrataCommit,
            EventKind::PassportLifecycle,
        ]
    );
    assert_eq!(
        received[1].as_pre_tool_use().unwrap().verdict,
        GateVerdict::Pass as u8
    );
    assert_eq!(
        received[2].as_pre_tool_use().unwrap().verdict,
        GateVerdict::Block as u8
    );

    state.stop();
    let _ = server.await;
}

#[tokio::test]
async fn observatory_bootstrap_and_strata_verify_serve_real_empty_and_live_strata_state() {
    use vestige_telemetry::fnv1a_64;

    let (_dir, storage) = strata();
    let app = router(&storage);

    // 1. Empty Strata store MUST answer 200 OK with nodes: [], edges: [], never 404.
    let empty_reply = own(&app, "GET", "/api/observatory/bootstrap", None).await;
    assert_eq!(empty_reply.status, StatusCode::OK, "{}", empty_reply.body);
    let empty_json = empty_reply.json();
    assert_eq!(empty_json["isStrata"], true, "{empty_json}");
    assert_eq!(empty_json["nodes"].as_array().unwrap().len(), 0);
    assert_eq!(empty_json["edges"].as_array().unwrap().len(), 0);
    assert_eq!(empty_json["mode"], "fast");

    // 2. Populate two linked memories and re-fetch bootstrap + verify endpoints.
    let first = remember(&storage, "Strata causal anchor alpha", &["observatory"]);
    let second = remember(&storage, "Strata derived invariant beta", &["observatory"]);
    link(&storage, &second, &first);

    let live_reply = own(&app, "GET", "/api/observatory/bootstrap", None).await;
    assert_eq!(live_reply.status, StatusCode::OK, "{}", live_reply.body);
    let live = live_reply.json();
    assert_eq!(live["nodes"].as_array().unwrap().len(), 2, "{live}");
    assert_eq!(live["edges"].as_array().unwrap().len(), 1, "{live}");
    assert!(live["headSeq"].as_u64().unwrap() > 0, "{live}");
    assert_eq!(live["headFrameHash"].as_str().unwrap().len(), 64);
    assert_eq!(live["meshDigest"].as_str().unwrap().len(), 64);
    assert_ne!(live["headFrameHash"].as_str().unwrap(), "0".repeat(64));

    let node0 = &live["nodes"][0];
    let id0 = node0["id"].as_str().unwrap();
    let expected_uid = fnv1a_64(id0.as_bytes());
    assert_eq!(node0["uidLo"].as_u64().unwrap(), expected_uid & 0xFFFF_FFFF);
    assert_eq!(node0["uidHi"].as_u64().unwrap(), expected_uid >> 32);
    assert_eq!(node0["sealed"], true);

    let edge0 = &live["edges"][0];
    assert_eq!(edge0["source"], second);
    assert_eq!(edge0["target"], first);
    assert_eq!(edge0["edgeType"], "derived_from");

    // 3. Cryptographic log verification endpoint.
    let verify_reply = own(&app, "GET", "/api/strata/verify", None).await;
    assert_eq!(verify_reply.status, StatusCode::OK, "{}", verify_reply.body);
    let verified = verify_reply.json();
    assert_eq!(verified["verified"], true, "{verified}");
    assert!(verified["error"].is_null(), "{verified}");
    assert!(verified["segments"].as_u64().unwrap() >= 1, "{verified}");
    assert!(verified["frames"].as_u64().unwrap() > 0, "{verified}");
    assert_eq!(
        verified["headFrameHash"], live["headFrameHash"],
        "{verified}"
    );
    assert_eq!(verified["meshDigest"], live["meshDigest"], "{verified}");
    assert!(
        verified["proofHeader"]
            .as_str()
            .unwrap_or("")
            .starts_with("PROOF "),
        "{verified}"
    );
}

#[tokio::test]
async fn event_tx_bridges_real_strata_commits_and_early_udp_without_duplicates() {
    use vestige_telemetry::{EventKind, RuntimeKind, fnv1a_64};

    let (dir, storage) = strata();
    let mem_id = remember(&storage, "real strata commit frame", &["strata"]);
    let (expected_tip, expected_mesh, expected_seq) =
        vestige_mcp::strata_memory::read_store(storage.as_ref(), |store| {
            let h = store.log().head();
            (h.last_frame_hash, store.mesh_digest(), h.last_acked_seq)
        })
        .expect("open strata store");

    let cognitive = Arc::new(tokio::sync::Mutex::new(
        vestige_mcp::cognitive::CognitiveEngine::new(),
    ));
    let (event_tx, _) = tokio::sync::broadcast::channel(32);
    let on_demand = vestige_mcp::dashboard::DashboardOnDemand::new(
        Arc::clone(&storage),
        cognitive,
        event_tx.clone(),
    );

    // Wait briefly for early `.telemetry.udp` socket binding in `DashboardOnDemand::new`.
    let udp_file = dir.path().join(".telemetry.udp");
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(2);
    while !udp_file.is_file() && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert!(
        udp_file.is_file(),
        "DashboardOnDemand::new must bind .telemetry.udp before HTTP starts"
    );

    // Emit live McpServer-style events over `event_tx` BEFORE HTTP server starts.
    let _ = event_tx.send(
        vestige_mcp::dashboard::events::VestigeEvent::MemoryCreated {
            id: mem_id.clone(),
            content_preview: "real strata commit frame".into(),
            node_type: "fact".into(),
            tags: vec!["strata".into()],
            timestamp: chrono::Utc::now(),
        },
    );
    let _ = event_tx.send(
        vestige_mcp::dashboard::events::VestigeEvent::HookVerdictRecorded {
            hook: "cursor-pre-tool".into(),
            verdict: "deny".into(),
            phase: "PreToolUse".into(),
            reason: "git push --force origin main".into(),
            receipt_id: None,
            timestamp: chrono::Utc::now(),
        },
    );

    // Emit a native UDP frame using the early-bound `.telemetry.udp` file.
    let mut pre = vestige_mcp::dashboard::state::zeroed_pre_tool_use_payload();
    pre.runtime_id = RuntimeKind::Antigravity as u8;
    pre.latency_us = 17;
    pre.set_rule_id("OP-004");
    pre.set_target_preview(b"git reset --hard");
    let udp_frame = vestige_telemetry::TelemetryFrame::from_pre_tool_use(0, 0, &pre);
    vestige_mcp::dashboard::state::emit_udp_telemetry_nonblocking(dir.path(), &udp_frame);

    let wait_deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(2);
    while on_demand.replay_telemetry().len() < 3 && tokio::time::Instant::now() < wait_deadline {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }

    let frames = on_demand.replay_telemetry();
    assert_eq!(
        frames.len(),
        3,
        "each event must be converted once with zero duplicate loops"
    );

    let commit_frame = frames
        .iter()
        .find(|f| f.kind() == EventKind::StrataCommit)
        .expect("StrataCommit frame");
    let commit = commit_frame.as_strata_commit().unwrap();
    assert_eq!(commit.merkle_tip, expected_tip);
    assert_eq!(commit.receipt_id, expected_mesh);
    assert_eq!(
        commit.parent_edge_ids,
        [fnv1a_64(mem_id.as_bytes()), expected_seq, 0, 0]
    );
    assert_eq!(commit.crypto_suite, 1);

    let hook_frame = frames
        .iter()
        .filter_map(|f| f.as_pre_tool_use())
        .find(|p| p.runtime_id == RuntimeKind::Cursor as u8)
        .expect("Cursor HookVerdictRecorded frame");
    assert_eq!(hook_frame.latency_us, 0, "must never fake 1_000 us");
    assert_eq!(
        &hook_frame.rule_id[..usize::from(hook_frame.rule_id_len)],
        b"cursor-pre-tool"
    );
    let (preview, plen) = hook_frame.target_preview_flat();
    assert_eq!(&preview[..plen], b"git push --force origin main");
}

#[tokio::test]
async fn native_gate_and_reflex_post_tool_use_emit_real_udp_telemetry_frames() {
    use vestige_telemetry::{EventKind, GateVerdict, RuntimeKind, decode_hex_32, fnv1a_64};

    let (dir, storage) = strata();
    let (_app, state) = vestige_mcp::dashboard::build_router(Arc::clone(&storage), None, PORT);
    let udp_addr = vestige_mcp::dashboard::bind_test_udp_listener(state.clone()).await;
    std::fs::write(dir.path().join(".telemetry.udp"), udp_addr.to_string()).unwrap();

    // 1. Native pre-tool gate evaluation -> receipt + UDP OperatorPreToolUse frame.
    let req = vestige_core::GuardEvalRequest {
        event: "PreToolUse".into(),
        runtime: "codex".into(),
        tool_name: "Bash".into(),
        command: Some("git push --force origin main".into()),
        cwd: Some("/workspace".into()),
        authority: vestige_core::GuardAuthority::Agent,
        session_id: "sess-gate-live-9".into(),
        deterministic_rule_hit: None,
        file_path: None,
        payload_json: String::new(),
        ..Default::default()
    };
    let verdict = vestige_mcp::native_gate::evaluate_gate_request(req.clone());
    assert!(
        verdict.latency_us >= 1,
        "expected real measured latency >= 1 us"
    );
    let op_home = tempfile::tempdir().unwrap();
    let receipt_path = vestige_mcp::native_gate::today_receipts_path(op_home.path());
    let receipt =
        vestige_mcp::native_gate::append_receipt_o1(&receipt_path, &req, &verdict).unwrap();
    vestige_mcp::native_gate::emit_pre_tool_telemetry_to_dir(
        dir.path(),
        &req,
        &verdict,
        Some(&receipt),
    );

    // 2. Reflex PostToolUse -> UDP OperatorPostToolUse frame.
    let conn = vestige_mcp::tools::reflex::new_connection();
    let cog = Arc::new(tokio::sync::Mutex::new(
        vestige_mcp::cognitive::CognitiveEngine::new(),
    ));
    let out_cfg = Arc::new(vestige_core::OutputConfig::default());
    let _ = vestige_mcp::tools::reflex::execute_with(
        &storage,
        &cog,
        &out_cfg,
        &conn,
        Some(serde_json::json!({
            "action": "hook",
            "event": "PostToolUse",
            "host": "cursor",
            "session": "sess-reflex-77",
            "tool": "Bash",
            "command": "cargo test -p vestige-mcp",
            "file": "crates/vestige-mcp/src/dashboard/state.rs",
            "stdout": "test result: ok. 29 passed; 0 failed",
            "tool_response": { "exitCode": 0 }
        })),
        op_home.path(),
    )
    .await
    .unwrap();

    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(2);
    while state.replay_telemetry().len() < 2 && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    let frames = state.replay_telemetry();

    let pre_frame = frames
        .iter()
        .find(|f| {
            f.kind() == EventKind::OperatorPreToolUse
                && f.as_pre_tool_use()
                    .is_some_and(|p| p.session_hash == fnv1a_64(b"sess-gate-live-9"))
        })
        .expect("native_gate PreToolUse UDP frame");
    let pre = pre_frame.as_pre_tool_use().unwrap();
    assert_eq!(pre.runtime_id, RuntimeKind::Codex as u8);
    assert_eq!(pre.verdict, GateVerdict::Block as u8);
    assert!(pre.latency_us >= 1);
    assert_eq!(&pre.rule_id[..usize::from(pre.rule_id_len)], b"OP-004");
    assert_eq!(&pre.owasp_asi[..usize::from(pre.owasp_asi_len)], b"ASI04");
    assert_eq!(pre.receipt_digest, decode_hex_32(&receipt.digest));
    let (tprev, tlen) = pre.target_preview_flat();
    assert_eq!(&tprev[..tlen], b"git push --force origin main");

    let post_frame = frames
        .iter()
        .find(|f| f.kind() == EventKind::OperatorPostToolUse)
        .expect("reflex PostToolUse UDP frame");
    let post = post_frame.as_post_tool_use().unwrap();
    assert_eq!(post.runtime_id, RuntimeKind::Cursor as u8);
    assert_eq!(post.exit_code, 0);
    assert_eq!(post.session_hash, fnv1a_64(b"sess-reflex-77"));
    assert_eq!(
        &post.tool_label[..usize::from(post.tool_label_len)],
        b"Bash"
    );
    assert_eq!(
        &post.stdout_diff_slice[..usize::from(post.slice_len)],
        b"test result: ok. 29 passed; 0 failed"
    );
    assert!(post.touched_count >= 1);

    state.stop();
}

#[tokio::test]
async fn observatory_bootstrap_enriches_anchors_sessions_contradictions_and_verify_commands() {
    let (dir, storage) = strata();

    let upstream = storage
        .ingest(IngestInput {
            content: "Enforce deterministic gate receipts\nFull body for `crates/vestige-mcp/src/tools/precedent.rs`".to_string(),
            node_type: "rule".to_string(),
            tags: vec![
                "symbol:build_item".to_string(),
                "commit:a35ab7d".to_string(),
                "project:vestige".to_string(),
            ],
            ..Default::default()
        })
        .unwrap()
        .id;

    let tagged = storage
        .ingest(IngestInput {
            content: "Keep Observatory bootstrap single-round-trip".to_string(),
            node_type: "decision".to_string(),
            tags: vec![
                "file:crates/vestige-mcp/src/dashboard/handlers.rs".to_string(),
                "symbol:get_observatory_bootstrap".to_string(),
                "project:vestige".to_string(),
            ],
            ..Default::default()
        })
        .unwrap()
        .id;

    let now = chrono::Utc::now();
    storage
        .save_connection(&vestige_core::ConnectionRecord {
            source_id: tagged.clone(),
            target_id: upstream.clone(),
            strength: 0.95,
            link_type: "corrects".to_string(),
            created_at: now,
            last_activated: now,
            activation_count: 1,
        })
        .unwrap();

    let reflex_dir = dir.path().join("reflex");
    std::fs::create_dir_all(&reflex_dir).unwrap();
    let sessions_payload = serde_json::json!({
        "sess-wave2a-1": {
            "turn": 4,
            "touched": 1_797_120_000_i64,
            "contexts": {
                "": {
                    "held": [
                        [upstream, { "turn": 1, "via": "hook", "chars": 80, "hashes": [] }],
                        [tagged, { "turn": 2, "via": "recall", "chars": 64, "hashes": [] }]
                    ],
                    "touched": 1_797_120_000_i64
                }
            }
        }
    });
    std::fs::write(
        reflex_dir.join("sessions.json"),
        serde_json::to_string(&sessions_payload).unwrap(),
    )
    .unwrap();

    let app = router(&storage);
    let reply = own(&app, "GET", "/api/observatory/bootstrap", None).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
    let body = reply.json();

    assert_eq!(
        body["verifyCommands"]["commitProofCli"],
        "vestige verify-proof --repo . --commit HEAD"
    );
    assert_eq!(
        body["verifyCommands"]["strataVerifyEndpoint"],
        "/api/strata/verify"
    );

    let nodes = body["nodes"].as_array().unwrap();
    assert_eq!(nodes.len(), 2);
    let up_node = nodes.iter().find(|n| n["id"] == upstream).unwrap();
    assert_eq!(up_node["headline"], "Enforce deterministic gate receipts");
    assert_eq!(
        up_node["fileAnchor"],
        "crates/vestige-mcp/src/tools/precedent.rs"
    );
    assert_eq!(up_node["symbolAnchor"], "build_item");
    assert_eq!(up_node["commitAnchor"], "a35ab7d");
    assert_eq!(up_node["projectAnchor"], "vestige");
    assert_eq!(up_node["isSuppressed"], false);

    let tag_node = nodes.iter().find(|n| n["id"] == tagged).unwrap();
    assert_eq!(
        tag_node["fileAnchor"],
        "crates/vestige-mcp/src/dashboard/handlers.rs"
    );
    assert_eq!(tag_node["symbolAnchor"], "get_observatory_bootstrap");

    let sessions = body["activeSessions"].as_array().unwrap();
    assert_eq!(sessions.len(), 1, "{body}");
    assert_eq!(sessions[0]["sessionId"], "sess-wave2a-1");
    assert_eq!(sessions[0]["lastActiveMs"], 1_797_120_000_000_i64);
    let injected = sessions[0]["injectedMemoryIds"].as_array().unwrap();
    assert_eq!(injected.len(), 2);

    let contradictions = body["contradictions"].as_array().unwrap();
    assert_eq!(contradictions.len(), 1, "{body}");
    assert_eq!(contradictions[0]["relation"], "corrects");
}

#[tokio::test]
async fn observatory_why_explains_stops_memories_and_files_with_causal_lineage() {
    use vestige_telemetry::fnv1a_64;

    let (dir, storage) = strata();
    let root_cause = storage
        .ingest(IngestInput {
            content: "Root Strata invariant on precedent fields".to_string(),
            node_type: "rule".to_string(),
            tags: vec!["file:crates/vestige-mcp/src/tools/precedent.rs".to_string()],
            ..Default::default()
        })
        .unwrap()
        .id;
    let mid_anchor = storage
        .ingest(IngestInput {
            content: "Mid causal node wiring Observatory bootstrap".to_string(),
            node_type: "decision".to_string(),
            tags: vec!["file:crates/vestige-mcp/src/dashboard/handlers.rs".to_string()],
            ..Default::default()
        })
        .unwrap()
        .id;
    let leaf_dep = storage
        .ingest(IngestInput {
            content:
                "Downstream HTTP router registration in `crates/vestige-mcp/src/dashboard/mod.rs`"
                    .to_string(),
            node_type: "fact".to_string(),
            tags: vec![],
            ..Default::default()
        })
        .unwrap()
        .id;

    // Causal chain: root_cause -> mid_anchor -> leaf_dep
    link(&storage, &root_cause, &mid_anchor);
    link(&storage, &mid_anchor, &leaf_dep);

    let reflex_dir = dir.path().join("reflex");
    std::fs::create_dir_all(&reflex_dir).unwrap();
    std::fs::write(
        reflex_dir.join("sessions.json"),
        serde_json::json!({
            "sess-why-9": {
                "touched": 1_797_120_500_i64,
                "injectedMemoryIds": [root_cause]
            }
        })
        .to_string(),
    )
    .unwrap();

    let app = router(&storage);

    // Case A: Agent tool call / STOP verdict explanation (synthesized live frame before disk flush)
    let stop_reply = own(
        &app,
        "GET",
        "/api/observatory/why?rule=OP-006&target=crates/vestige-mcp/src/dashboard/handlers.rs&session=sess-why-9",
        None,
    )
    .await;
    assert_eq!(stop_reply.status, StatusCode::OK, "{}", stop_reply.body);
    let stop_why = stop_reply.json();
    assert_eq!(stop_why["focusKind"], "stop");
    assert_eq!(stop_why["verdict"]["decision"], "STOP");
    assert_eq!(stop_why["verdict"]["processSpawned"], false);
    assert_eq!(stop_why["verdict"]["ruleId"], "OP-006");
    let stop_inputs = stop_why["inputs"].as_array().unwrap();
    let firing_rule = stop_inputs
        .iter()
        .find(|i| i["kind"] == "rule" && i["relation"] == "firing_rule")
        .expect("firing_rule input");
    let expected_rule_uid = fnv1a_64(b"OP-006");
    assert_eq!(
        firing_rule["uidLo"].as_u64().unwrap(),
        expected_rule_uid & 0xFFFF_FFFF
    );
    assert_eq!(
        firing_rule["uidHi"].as_u64().unwrap(),
        expected_rule_uid >> 32
    );
    assert!(
        stop_inputs.iter().any(|i| i["kind"] == "memory"
            && i["id"] == root_cause
            && i["relation"] == "hydrated_in_session"),
        "expected session-hydrated memory in inputs: {stop_why}"
    );
    assert!(
        stop_inputs.iter().any(|i| i["kind"] == "memory"
            && i["id"] == mid_anchor
            && i["relation"] == "file_context"),
        "expected file-anchored memory in inputs: {stop_why}"
    );
    assert!(
        stop_why["blastRadius"]["affectedFiles"]
            .as_array()
            .unwrap()
            .contains(&serde_json::json!(
                "crates/vestige-mcp/src/dashboard/handlers.rs"
            ))
    );

    // Case B1: Strata memory slab causal lineage (upstream cause + downstream blast radius)
    let mem_reply = own(
        &app,
        "GET",
        &format!("/api/observatory/why?memory_id={mid_anchor}"),
        None,
    )
    .await;
    assert_eq!(mem_reply.status, StatusCode::OK, "{}", mem_reply.body);
    let mem_why = mem_reply.json();
    assert_eq!(mem_why["focusKind"], "memory");
    assert_eq!(mem_why["verdict"]["decision"], "COMMITTED");
    assert_eq!(mem_why["verdict"]["processSpawned"], false);
    assert_eq!(
        mem_why["verdict"]["detail"],
        "Persisted in Strata append-only causal log"
    );
    let mem_inputs = mem_why["inputs"].as_array().unwrap();
    assert!(
        mem_inputs
            .iter()
            .any(|i| i["id"] == root_cause && i["relation"] == "upstream_cause"),
        "expected upstream cause in inputs: {mem_why}"
    );
    let deps = mem_why["blastRadius"]["dependentMemories"]
        .as_array()
        .unwrap();
    assert!(
        deps.iter().any(|d| d["id"] == leaf_dep),
        "expected downstream dependent memory in blastRadius: {mem_why}"
    );
    let files = mem_why["blastRadius"]["affectedFiles"].as_array().unwrap();
    assert!(files.contains(&serde_json::json!(
        "crates/vestige-mcp/src/dashboard/handlers.rs"
    )));
    assert!(files.contains(&serde_json::json!(
        "crates/vestige-mcp/src/dashboard/mod.rs"
    )));

    // Case A2: Allowed command explanation returns emerald `focusKind: "allow"` (never crimson `"stop"`!)
    let allow_reply = own(
        &app,
        "GET",
        "/api/observatory/why?decision=ALLOW&target=crates/vestige-mcp/src/dashboard/handlers.rs&session=sess-why-9",
        None,
    )
    .await;
    assert_eq!(allow_reply.status, StatusCode::OK, "{}", allow_reply.body);
    let allow_why = allow_reply.json();
    assert_eq!(
        allow_why["focusKind"],
        serde_json::json!("allow"),
        "allowed command must return focusKind='allow', got: {allow_why}"
    );
    assert_ne!(
        allow_why["verdict"]["decision"],
        serde_json::json!("STOP"),
        "allowed command must never synthesize STOP verdict: {allow_why}"
    );

    // Case B2: File filter focus
    let file_reply = own(
        &app,
        "GET",
        "/api/observatory/why?file=crates/vestige-mcp/src/dashboard/handlers.rs",
        None,
    )
    .await;
    assert_eq!(file_reply.status, StatusCode::OK, "{}", file_reply.body);
    assert_eq!(file_reply.json()["focusKind"], "file");
}

#[tokio::test]
async fn suppress_memory_http_endpoint_evicts_compiled_mem_rules() {
    let (_dir, storage) = strata();
    let rule_mem = storage
        .ingest(IngestInput {
            content: r#"RULE: forbid-command "git push --force""#.to_string(),
            node_type: "rule".to_string(),
            tags: vec!["owner-directive".to_string()],
            ..Default::default()
        })
        .unwrap()
        .id;

    let compiled = vestige_hook::rules::upsert_memory_rules(
        storage.data_dir(),
        &rule_mem,
        r#"RULE: forbid-command "git push --force""#,
        "rule",
        &["owner-directive".to_string()],
        "user",
        1_797_120_000_000,
    )
    .unwrap();
    assert!(
        !compiled.is_empty(),
        "expected compiled MEM-RULE before suppression"
    );
    assert!(
        vestige_hook::rules::load_snapshot(storage.data_dir())
            .rules
            .iter()
            .any(|r| r.source_memory_id == rule_mem)
    );

    let app = router(&storage);
    let reply = own(
        &app,
        "POST",
        &format!("/api/memories/{rule_mem}/suppress"),
        Some(r#"{"reason":"superseded rule"}"#),
    )
    .await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);

    let remaining = vestige_hook::rules::load_snapshot(storage.data_dir());
    assert!(
        remaining
            .rules
            .iter()
            .all(|r| r.source_memory_id != rule_mem),
        "HTTP suppress_memory left orphaned compiled MEM-RULEs: {:?}",
        remaining.rules
    );
}

#[tokio::test]
async fn strata_delete_endpoint_is_withheld_409_and_sec_fetch_site_cross_site_blocked() {
    let (_dir, storage) = strata();
    let target = remember(&storage, "append-only Strata record", &[]);
    let app = router(&storage);

    let del_reply = own(&app, "DELETE", &format!("/api/memories/{target}"), None).await;
    assert_eq!(del_reply.status, StatusCode::CONFLICT, "{}", del_reply.body);
    assert!(
        del_reply.body.contains("unavailable_in_4_0"),
        "expected unavailable_in_4_0 error code: {}",
        del_reply.body
    );
    assert!(
        visible(&storage, &target),
        "Strata node must remain visible after refused DELETE"
    );

    let spoofed = send(
        &app,
        "POST",
        &format!("/api/memories/{target}/suppress"),
        &[
            ("host", HOST),
            ("origin", OWN_ORIGIN),
            ("sec-fetch-site", "cross-site"),
        ],
        None,
    )
    .await;
    assert_eq!(spoofed.status, StatusCode::FORBIDDEN, "{}", spoofed.body);
    assert!(visible(&storage, &target));
}

#[tokio::test]
async fn dashboard_blocks_get_cross_site_spoofed_origin_symlinks_ws_hijack_and_emits_structured_contracts()
 {
    let (_dir, storage) = strata();
    let _m1 = remember(&storage, "first dashboard contract record", &["contract"]);
    let _m2 = remember(&storage, "second dashboard contract record", &["contract"]);
    let app = router(&storage);

    // 1. GET /api/memories with `Sec-Fetch-Site: cross-site` MUST fail 403 even if `Origin` is spoofed to OWN_ORIGIN!
    let cross_get = send(
        &app,
        "GET",
        "/api/memories",
        &[
            ("host", HOST),
            ("origin", OWN_ORIGIN),
            ("sec-fetch-site", "cross-site"),
        ],
        None,
    )
    .await;
    assert_eq!(
        cross_get.status,
        StatusCode::FORBIDDEN,
        "cross-site GET with spoofed Origin must fail closed: {}",
        cross_get.body
    );

    // 2. POST /api/predict emits finite numeric `urgency` on every item.
    let pred = own(&app, "POST", "/api/predict", Some("{}")).await;
    assert_eq!(pred.status, StatusCode::OK, "{}", pred.body);
    let pred_json: serde_json::Value = serde_json::from_str(&pred.body).expect("predict json");
    let preds = pred_json["predictions"]
        .as_array()
        .expect("predictions array");
    assert!(!preds.is_empty());
    for item in preds {
        let u = item["urgency"]
            .as_f64()
            .expect("urgency must be finite f64");
        assert!((0.0..=1.0).contains(&u), "urgency out of [0,1]: {u}");
    }

    // 3. POST /api/memory-prs/mode (`paranoid`) on Strata returns structured JSON 409 with `code: "pending_strata"`.
    let mode_res = own(
        &app,
        "POST",
        "/api/memory-prs/mode",
        Some(r#"{"mode":"paranoid"}"#),
    )
    .await;
    assert_eq!(mode_res.status, StatusCode::CONFLICT, "{}", mode_res.body);
    let mode_json: serde_json::Value =
        serde_json::from_str(&mode_res.body).expect("409 body must be valid JSON");
    assert_eq!(mode_json["code"], serde_json::json!("pending_strata"));

    // 4. POST /api/duplicates/plan on Strata returns 501 with structured `code`.
    let dup_res = own(
        &app,
        "POST",
        "/api/duplicates/plan",
        Some(r#"{"memberIds":["mem-1","mem-2"]}"#),
    )
    .await;
    assert_eq!(
        dup_res.status,
        StatusCode::NOT_IMPLEMENTED,
        "{}",
        dup_res.body
    );
    let dup_json: serde_json::Value = serde_json::from_str(&dup_res.body).expect("501 json");
    assert!(
        dup_json.get("code").and_then(|v| v.as_str()).is_some(),
        "{dup_json}"
    );

    // 5. Foreign Origin on `/ws` upgrade returns 403 FORBIDDEN.
    let ws_foreign = send(
        &app,
        "GET",
        "/ws",
        &[
            ("host", HOST),
            ("origin", "https://evil.example"),
            ("connection", "upgrade"),
            ("upgrade", "websocket"),
            ("sec-websocket-version", "13"),
            ("sec-websocket-key", "dGhlIHNhbXBsZSBub25jZQ=="),
        ],
        None,
    )
    .await;
    assert_eq!(ws_foreign.status, StatusCode::FORBIDDEN);

    // 6. Symlinked `latest.json` in `VESTIGE_SANHEDRIN_STATE_DIR` returns 403 FORBIDDEN!
    #[cfg(unix)]
    {
        let sanh_dir = tempfile::tempdir().expect("sanh tempdir");
        let target_secret = sanh_dir.path().join("outside.json");
        std::fs::write(&target_secret, r#"{"receiptId":"stolen"}"#).unwrap();
        std::os::unix::fs::symlink(&target_secret, sanh_dir.path().join("latest.json")).unwrap();
        // SAFETY: isolated test directory override for Sanhedrin latest.json symlink check.
        unsafe {
            std::env::set_var("VESTIGE_SANHEDRIN_STATE_DIR", sanh_dir.path());
        }
        let latest_res = own(&app, "GET", "/api/sanhedrin/latest", None).await;
        let appeal_res = own(
            &app,
            "POST",
            "/api/sanhedrin/appeal",
            Some(r#"{"reason":"stale","note":"test"}"#),
        )
        .await;
        // SAFETY: restoring env immediately after handler check.
        unsafe {
            std::env::remove_var("VESTIGE_SANHEDRIN_STATE_DIR");
        }
        assert_eq!(latest_res.status, StatusCode::FORBIDDEN);
        assert_eq!(appeal_res.status, StatusCode::FORBIDDEN);
    }
}
