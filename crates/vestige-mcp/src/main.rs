//! Vestige MCP Server — Strata-backed Causal Proof Engine served over MCP.

#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "CLI/MCP binary entrypoint intentionally writes user-facing output to stdout/stderr"
)]

#[cfg(all(target_os = "linux", target_env = "gnu"))]
#[path = "glibc_compat.rs"]
mod glibc_compat;

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use directories::BaseDirs;
use std::ffi::OsString;
use std::fs;
use std::io;
use std::path::{Component, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Mutex;
use tracing::{Level, debug, error, info, warn};
use tracing_subscriber::EnvFilter;
use vestige_mcp::protocol::stdio::StdioTransport;
use vestige_mcp::server::McpServer;
use vestige_mcp::{attach, cognitive, protocol, store_registry};

#[path = "main/config.rs"]
mod config;
use config::{
    DATABASE_FILE, RUNTIME_SHUTDOWN_TIMEOUT, default_strata_dir, expand_tilde,
    leave_without_running_exit_handlers, parse_args, prepare_storage_path,
    spawn_wal_checkpoint_loop, stop_runtime,
};

fn spawn_consolidation_loop(storage: Arc<vestige_core::Storage>) {
    tokio::spawn(async move {
        let interval_hours: u64 = std::env::var("VESTIGE_CONSOLIDATION_INTERVAL_HOURS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        tokio::time::sleep(Duration::from_secs(90)).await;

        loop {
            let should_run = match storage.get_last_consolidation() {
                Ok(Some(last)) => {
                    let stale = chrono::Utc::now() - last
                        > chrono::Duration::hours(
                            i64::try_from(interval_hours).unwrap_or(i64::MAX),
                        );
                    if !stale {
                        info!(
                            last_consolidation = %last,
                            "Skipping auto-consolidation (last run was < {interval_hours} hours ago)"
                        );
                    }
                    stale
                }
                Ok(None) => {
                    info!("No previous consolidation found — running first auto-consolidation");
                    true
                }
                Err(e) => {
                    warn!("Could not read consolidation history: {e} — running anyway");
                    true
                }
            };

            if should_run {
                let s_consol = Arc::clone(&storage);
                match tokio::task::spawn_blocking(move || s_consol.run_consolidation()).await {
                    Ok(Ok(result)) => info!(
                        nodes_processed = result.nodes_processed,
                        decay_applied = result.decay_applied,
                        embeddings_generated = result.embeddings_generated,
                        duplicates_merged = result.duplicates_merged,
                        activations_computed = result.activations_computed,
                        duration_ms = result.duration_ms,
                        "Periodic auto-consolidation complete"
                    ),
                    Ok(Err(e)) => warn!("Periodic auto-consolidation failed: {e}"),
                    Err(e) => warn!("Periodic auto-consolidation join error: {e}"),
                }

                let s_rac1 = Arc::clone(&storage);
                match tokio::task::spawn_blocking(move || s_rac1.run_rac1_cascade_sweep()).await {
                    Ok(Ok((seeds, affected))) if seeds > 0 || affected > 0 => info!(
                        suppressed_seeds = seeds,
                        neighbors_affected = affected,
                        "Rac1 cascade sweep complete"
                    ),
                    Ok(Ok(_)) => {}
                    Ok(Err(e)) => warn!("Rac1 cascade sweep failed: {e}"),
                    Err(e) => warn!("Rac1 cascade sweep join error: {e}"),
                }
            }

            if std::env::var("VESTIGE_DREAM_COMPILE_AUTOFIRE").is_ok_and(|v| {
                let v = v.trim();
                v.eq_ignore_ascii_case("1")
                    || v.eq_ignore_ascii_case("true")
                    || v.eq_ignore_ascii_case("on")
            }) {
                let cfg = vestige_core::DreamCompileConfig::default();
                match vestige_mcp::tools::dream_compile::run_strata_dream_compile(
                    storage.as_ref(),
                    &cfg,
                ) {
                    Ok(report) if report.status == "compiled" => info!(
                        memories_replayed = report.memories_replayed,
                        edges_strengthened = report.edges_strengthened,
                        edges_downscaled = report.edges_downscaled,
                        contradictions_found = report.contradictions_found,
                        prs_filed = report.prs_filed.len(),
                        "Auto dream compile complete (all changes held as review PRs)"
                    ),
                    Ok(_) => {}
                    Err(e) => warn!("Auto dream compile failed: {e}"),
                }
            }

            tokio::time::sleep(Duration::from_secs(interval_hours * 3600)).await;
        }
    });
}

fn main() {
    if std::env::args().any(|a| a == vestige_mcp::watchdog::WATCHDOG_FLAG) {
        if let Err(e) = vestige_mcp::watchdog::run_watchdog_child_loop() {
            eprintln!("Watchdog loop error: {e}");
            std::process::exit(1);
        }
        return;
    }
    let _ = vestige_mcp::watchdog::harden_process();

    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(e) => {
            eprintln!("Failed to start the tokio runtime: {e}");
            std::process::exit(1);
        }
    };

    runtime.block_on(serve());
    stop_runtime(
        runtime,
        RUNTIME_SHUTDOWN_TIMEOUT,
        leave_without_running_exit_handlers,
    );
}

async fn serve() {
    let config = parse_args();

    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::from_default_env().add_directive(Level::INFO.into()))
        .with_writer(io::stderr)
        .with_target(false)
        .with_ansi(false)
        .log_internal_errors(false)
        .init();

    info!(
        "Vestige MCP Server v{} starting...",
        env!("CARGO_PKG_VERSION")
    );

    if let Some(data_dir) = &config.data_dir {
        protocol::auth::set_data_dir(expand_tilde(data_dir.clone()));
    }

    let storage_path = match prepare_storage_path(config.data_dir) {
        Ok(path) => path,
        Err(e) => {
            error!("Failed to prepare storage data directory: {e}");
            std::process::exit(1);
        }
    };

    let (strata_dir, db_path) = match storage_path.as_deref() {
        Some(db_path) => {
            let dir = db_path
                .parent()
                .map_or_else(|| db_path.to_path_buf(), std::path::Path::to_path_buf);
            (dir, db_path.to_path_buf())
        }
        None => match default_strata_dir() {
            Ok(dir) => {
                let db_path = dir.join(DATABASE_FILE);
                (dir, db_path)
            }
            Err(e) => {
                error!("Failed to resolve the Strata data directory: {e}");
                std::process::exit(1);
            }
        },
    };

    if let Err(err) = store_registry::register_store(&strata_dir) {
        tracing::warn!(error = %err, "could not add this store to the store registry");
    }

    if let Err(err) = vestige_mcp::v3_launch::upgrade_or_refuse(&db_path) {
        if !err.to_string().is_empty() {
            eprintln!("{err}");
            let _ = std::io::Write::flush(&mut io::stderr());
        }
        std::process::exit(err.code());
    }

    let wait = attach::election_wait();
    let (serve_lock, promoted) =
        match attach::elect_with_mode(&strata_dir, wait, config.control_plane).await {
            Ok(attach::Role::Owner(lock)) => (lock, None),
            Ok(attach::Role::Attached(attachment)) => {
                if config.daemon {
                    info!(
                        owner_pid = attachment.owner_pid,
                        "{} is already served by another vestige-mcp; daemon exiting",
                        strata_dir.display()
                    );
                    return;
                }
                info!(
                    owner_pid = attachment.owner_pid,
                    "{} is served by another vestige-mcp; relaying this client to it",
                    strata_dir.display()
                );
                match attach::proxy_stdio_with_mode(
                    attachment,
                    &strata_dir,
                    wait,
                    config.control_plane,
                )
                .await
                {
                    Ok(attach::ProxyEnd::Closed) => {
                        info!("attached client closed");
                        return;
                    }
                    Ok(attach::ProxyEnd::Promoted { lock, client }) => {
                        info!(
                            "the owner went away; this process now serves {}",
                            strata_dir.display()
                        );
                        (lock, Some(client))
                    }
                    Err(e) => {
                        error!("Lost the Vestige server and could not elect another: {e}");
                        std::process::exit(1);
                    }
                }
            }
            Err(e) => {
                error!("Could not serve or attach to {}: {e}", strata_dir.display());
                std::process::exit(1);
            }
        };
    let serve_lock = Arc::new(serve_lock);
    let _serve_lock = Arc::clone(&serve_lock);

    let storage = match vestige_mcp::strata_memory::open_with_serve_lock(&strata_dir, serve_lock) {
        Ok(s) => {
            info!("Strata log initialized at {}", strata_dir.display());
            s
        }
        Err(e) => {
            error!("Failed to initialize storage: {e}");
            std::process::exit(1);
        }
    };

    let (transport, notifier) = StdioTransport::with_notifications();
    drop(notifier);

    match storage.prune_agent_traces() {
        Ok(deleted) if deleted > 0 => {
            info!(deleted, "Pruned expired agent trace events at startup");
        }
        Ok(_) => {}
        Err(e) => warn!("Startup trace retention sweep failed: {e}"),
    }

    spawn_wal_checkpoint_loop(Arc::clone(&storage));
    spawn_consolidation_loop(Arc::clone(&storage));

    let cognitive = Arc::new(Mutex::new(cognitive::CognitiveEngine::new()));
    cognitive.lock().await.hydrate(&storage);
    info!("CognitiveEngine initialized and hydrated");

    let (event_tx, _) = tokio::sync::broadcast::channel::<
        vestige_mcp::dashboard::events::VestigeEvent,
    >(vestige_mcp::dashboard::state::EVENT_CHANNEL_CAPACITY);

    vestige_mcp::cognitive_kernel::spawn_autopilot(
        Arc::clone(&cognitive),
        Arc::clone(&storage),
        event_tx.clone(),
    );

    let dashboard = vestige_mcp::dashboard::DashboardOnDemand::new_with_early_udp(
        Arc::clone(&storage),
        Arc::clone(&cognitive),
        event_tx.clone(),
        config.dashboard_enabled || std::env::var_os("VESTIGE_TELEMETRY_UDP").is_some(),
    );
    if config.dashboard_enabled {
        let dashboard_port = std::env::var("VESTIGE_DASHBOARD_PORT")
            .ok()
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(3927);
        let dash = dashboard.clone();
        tokio::spawn(async move {
            match dash.ensure(dashboard_port).await {
                Ok(_) => {
                    info!("Dashboard started with WebSocket + CognitiveEngine + shared event bus");
                }
                Err(e) => warn!("Dashboard failed to start: {e}"),
            }
        });
    } else {
        info!(
            "Dashboard not started (VESTIGE_DASHBOARD_ENABLED is off); `vestige dashboard` starts it on request"
        );
    }

    // Hook daemons serve sub-second Reflex RPCs and never query static lexicons on boot;
    // lazy-load lexicons on first semantic recall instead of competing for the store mutex at startup.
    if !config.daemon && std::env::var("VESTIGE_PREWARM").as_deref() != Ok("0") {
        let warm_storage = Arc::clone(&storage);
        tokio::task::spawn_blocking(move || {
            let _ = vestige_core::wordnet::senses("init");
            let _ = vestige_core::roget::conceptual_neighbors("init", 1);
            let _ = vestige_core::conceptnet::two_hop_neighbors("init", 1);
            let _ = vestige_core::wikidata::upward_containers("init", 1);
            vestige_mcp::circuit_index::prewarm(
                warm_storage.as_ref(),
                vestige_core::DEFAULT_MEMORY_SCOPE,
            );
            let _ =
                vestige_mcp::strata_memory::ghostlink::reflex_line(warm_storage.as_ref(), "Stop");
            info!("Background prewarm complete (lexicons, CircuitIndex, GhostLink reflex)");
        });
    }

    if config.http_enabled {
        let http_storage = Arc::clone(&storage);
        let http_cognitive = Arc::clone(&cognitive);
        let http_event_tx = event_tx.clone();
        let http_port = config.http_port;

        match protocol::auth::get_or_create_auth_token() {
            Ok(token) => {
                let bind =
                    std::env::var("VESTIGE_HTTP_BIND").unwrap_or_else(|_| "127.0.0.1".to_string());
                eprintln!("Vestige HTTP transport: http://{bind}:{http_port}/mcp");
                if let Ok(path) = protocol::auth::token_path() {
                    eprintln!("Auth token file: {}", path.display());
                }
                tokio::spawn(async move {
                    if let Err(e) = protocol::http::start_http_transport(
                        http_storage,
                        http_cognitive,
                        http_event_tx,
                        token,
                        http_port,
                    )
                    .await
                    {
                        warn!("HTTP transport failed to start: {e}");
                    }
                });
            }
            Err(e) => warn!("Could not create auth token, HTTP transport disabled: {e}"),
        }
    } else {
        info!("HTTP MCP transport disabled; set VESTIGE_HTTP_ENABLED=1 or pass --http to enable");
    }

    let attach_point = {
        let storage = Arc::clone(&storage);
        let cognitive = Arc::clone(&cognitive);
        let event_tx = event_tx.clone();
        let attach_role = if config.control_plane {
            attach::EndpointRole::Admin
        } else {
            attach::EndpointRole::Agent
        };
        match attach::AttachPoint::open_with_role(
            &strata_dir,
            move || {
                McpServer::new_with_events(
                    Arc::clone(&storage),
                    Arc::clone(&cognitive),
                    event_tx.clone(),
                )
            },
            Some(dashboard.starter()),
            attach_role,
        )
        .await
        {
            Ok(point) => Some(point),
            Err(e) => {
                warn!(
                    "Other Vestige clients cannot attach to this server ({e}); they will wait for it to exit"
                );
                None
            }
        }
    };

    let mut server = McpServer::new_with_events(storage, cognitive, event_tx);
    if config.control_plane {
        server = server.with_control_plane_authority();
    }

    let result = if config.daemon {
        info!("Running Vestige MCP server in daemon mode...");
        #[cfg(unix)]
        {
            match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
                Ok(mut sigterm) => {
                    tokio::select! {
                        _ = tokio::signal::ctrl_c() => {}
                        _ = sigterm.recv() => {}
                    }
                }
                Err(e) => {
                    warn!("Failed to register SIGTERM handler ({e}); awaiting Ctrl-C only");
                    if let Err(ctrl_err) = tokio::signal::ctrl_c().await {
                        warn!("Ctrl-C handler failed: {ctrl_err}");
                    }
                }
            }
        }
        #[cfg(not(unix))]
        {
            let _ = tokio::signal::ctrl_c().await;
        }
        Ok(())
    } else {
        info!("Starting MCP server on stdio...");
        match promoted {
            None => transport.run(server).await,
            Some(client) => client.serve(server).await,
        }
    };

    if let Some(point) = attach_point {
        point.close().await;
    }
    if let Err(e) = result {
        error!("Server error: {e}");
        leave_without_running_exit_handlers(1);
    }

    info!("Vestige MCP Server shutting down");
}
