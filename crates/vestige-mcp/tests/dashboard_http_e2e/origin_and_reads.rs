use super::*;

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
