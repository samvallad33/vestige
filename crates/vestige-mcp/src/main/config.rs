use super::{Arc, BaseDirs, Component, Duration, OsString, PathBuf, debug, fs, io, warn};

pub(super) const DATA_DIR_ENV: &str = "VESTIGE_DATA_DIR";

pub(super) const DATABASE_FILE: &str = "vestige.db";

pub(super) const RUNTIME_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(1);

pub(super) const HELP_BODY: &str = "\
The Causal Proof Engine and operating system for AI agents, served over the Model Context Protocol.
Storage is Strata, an append-only, hash-chained, signed log in log/ inside the data directory.

USAGE:
    vestige-mcp [OPTIONS]

OPTIONS:
    -h, --help              Print help information
    -V, --version           Print version information
    --data-dir <PATH>       Custom data directory (overrides VESTIGE_DATA_DIR)
    --http                  Enable Streamable HTTP transport
    --no-http               Disable Streamable HTTP transport
    --http-port <PORT>      HTTP transport port (also enables HTTP)

ENVIRONMENT:
    VESTIGE_DATA_DIR          Data directory fallback (the Strata log lives in log/ inside it)
    RUST_LOG                  Log level filter (e.g., debug, info, warn, error)
    VESTIGE_AUTH_TOKEN       Override the bearer token for HTTP transport
    VESTIGE_HTTP_ENABLED     Enable HTTP transport (default: false)
    VESTIGE_HTTP_PORT        HTTP transport port (default: 3928)
    VESTIGE_HTTP_ALLOWED_ORIGINS  Comma-separated browser origins allowed for HTTP
    VESTIGE_DASHBOARD_ENABLED Enable dashboard (default: disabled)
    VESTIGE_DASHBOARD_PORT     Dashboard port (default: 3927)
    VESTIGE_BACKFILL_AUTOFIRE  Backfill each new memory (default: on; 0/false/off/no disables)
    VESTIGE_SYSTEM_PROMPT_MODE Inject the full composition mandate into every MCP session (minimal|full, default: minimal)

EXAMPLES:
    vestige-mcp
    vestige-mcp --data-dir /custom/path
    VESTIGE_DATA_DIR=~/.vestige vestige-mcp
    vestige-mcp --http --http-port 8080
    RUST_LOG=debug vestige-mcp";

pub(super) struct Config {
    pub(super) data_dir: Option<PathBuf>,
    pub(super) http_port: u16,
    pub(super) http_enabled: bool,
    pub(super) dashboard_enabled: bool,
    pub(super) control_plane: bool,
    pub(super) daemon: bool,
}

pub(super) fn data_dir_from_env() -> Option<PathBuf> {
    std::env::var_os(DATA_DIR_ENV)
        .filter(|v| !v.as_os_str().is_empty())
        .map(PathBuf::from)
}

pub(super) fn env_flag(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v.eq_ignore_ascii_case("true") || v == "1")
}

pub(super) fn parse_port_or_exit(raw: &str) -> u16 {
    if let Ok(p) = raw.parse() {
        p
    } else {
        eprintln!("error: invalid port number '{raw}'");
        std::process::exit(1);
    }
}

pub(super) fn parse_args() -> Config {
    parse_args_from(std::env::args_os().collect(), data_dir_from_env())
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "main and unit tests pass owned Vec<OsString>"
)]
pub(super) fn parse_args_from(args: Vec<OsString>, env_data_dir: Option<PathBuf>) -> Config {
    let mut data_dir = env_data_dir;
    let mut http_port: u16 = std::env::var("VESTIGE_HTTP_PORT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(3928);
    let mut http_enabled = env_flag("VESTIGE_HTTP_ENABLED");
    let dashboard_enabled = env_flag("VESTIGE_DASHBOARD_ENABLED");
    let mut control_plane = false;
    let mut daemon = false;
    let mut i = 1;

    while let Some(raw_arg) = args.get(i) {
        let arg = raw_arg.to_string_lossy();
        match arg.as_ref() {
            "--help" | "-h" => {
                println!(
                    "Vestige MCP Server v{}\n\n{HELP_BODY}",
                    env!("CARGO_PKG_VERSION")
                );
                std::process::exit(0);
            }
            "--version" | "-V" => {
                println!(
                    "vestige-mcp {} ({})",
                    env!("CARGO_PKG_VERSION"),
                    env!("VESTIGE_GIT_SHA")
                );
                std::process::exit(0);
            }
            "--data-dir" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!(
                        "error: --data-dir requires a path argument\nUsage: vestige-mcp --data-dir <PATH>"
                    );
                    std::process::exit(1);
                };
                if val.as_os_str().is_empty() {
                    eprintln!(
                        "error: --data-dir requires a non-empty path argument\nUsage: vestige-mcp --data-dir <PATH>"
                    );
                    std::process::exit(1);
                }
                data_dir = Some(PathBuf::from(val));
            }
            s if s.starts_with("--data-dir=") => {
                let path = s.strip_prefix("--data-dir=").unwrap_or("");
                if path.is_empty() {
                    eprintln!(
                        "error: --data-dir requires a path argument\nUsage: vestige-mcp --data-dir <PATH>"
                    );
                    std::process::exit(1);
                }
                data_dir = Some(PathBuf::from(path));
            }
            "--http" => http_enabled = true,
            "--no-http" => http_enabled = false,
            "--control-plane" => control_plane = true,
            "--daemon" => daemon = true,
            "--http-port" => {
                http_enabled = true;
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!(
                        "error: --http-port requires a port number\nUsage: vestige-mcp --http-port <PORT>"
                    );
                    std::process::exit(1);
                };
                http_port = parse_port_or_exit(&val.to_string_lossy());
            }
            s if s.starts_with("--http-port=") => {
                http_enabled = true;
                http_port = parse_port_or_exit(s.strip_prefix("--http-port=").unwrap_or(""));
            }
            other => {
                eprintln!(
                    "error: unknown argument '{other}'\nUsage: vestige-mcp [OPTIONS]\nTry 'vestige-mcp --help' for more information."
                );
                std::process::exit(1);
            }
        }
        i += 1;
    }

    Config {
        data_dir,
        http_port,
        http_enabled,
        dashboard_enabled,
        control_plane,
        daemon,
    }
}

pub(super) fn expand_tilde(path: PathBuf) -> PathBuf {
    let rest = {
        let mut components = path.components();
        match components.next() {
            Some(Component::Normal(first)) if first == "~" => {
                Some(components.as_path().to_path_buf())
            }
            _ => None,
        }
    };
    match rest {
        Some(rest) => BaseDirs::new()
            .map(|dirs| dirs.home_dir().join(rest))
            .unwrap_or(path),
        None => path,
    }
}

pub(super) fn default_strata_dir() -> io::Result<PathBuf> {
    let dir = if let Some(data_dir) = data_dir_from_env() {
        expand_tilde(data_dir)
    } else {
        vestige_core::data_dir::default_data_dir().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                "Could not determine project directories",
            )
        })?
    };
    fs::create_dir_all(&dir)?;
    Ok(dir)
}

pub(super) fn prepare_storage_path(data_dir: Option<PathBuf>) -> io::Result<Option<PathBuf>> {
    let Some(data_dir) = data_dir else {
        return Ok(None);
    };
    let data_dir = expand_tilde(data_dir);
    if data_dir.exists() && !data_dir.is_dir() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "Data directory path exists but is not a directory: {}",
                data_dir.display()
            ),
        ));
    }
    let created = !data_dir.exists();
    if created {
        fs::create_dir_all(&data_dir)?;
    }
    #[cfg(unix)]
    if created {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&data_dir, fs::Permissions::from_mode(0o700));
    }
    Ok(Some(data_dir.join(DATABASE_FILE)))
}

/// Drop the runtime on a helper thread so blocked workers cannot stall exit indefinitely.
pub(super) fn join_runtime(runtime: tokio::runtime::Runtime, timeout: Duration) -> bool {
    let (joined_tx, joined_rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        drop(runtime);
        let _ = joined_tx.send(());
    });
    joined_rx.recv_timeout(timeout).is_ok()
}

/// Exit immediately via `_exit(2)` on Unix to avoid static-destructor teardown races
/// when a background worker thread is still running inside native C++ libraries.
pub(super) fn leave_without_running_exit_handlers(code: i32) -> ! {
    use std::io::Write;
    let _ = io::stdout().flush();
    let _ = io::stderr().flush();

    #[cfg(unix)]
    #[allow(
        unsafe_code,
        reason = "POSIX _exit(2) FFI avoids CRT teardown races on immediate process exit"
    )]
    // SAFETY: POSIX _exit(2) terminates immediately with an integer code and dereferences no pointers.
    unsafe {
        unsafe extern "C" {
            fn _exit(code: i32) -> !;
        }
        _exit(code)
    }

    #[cfg(not(unix))]
    std::process::exit(code)
}

pub(super) fn stop_runtime(
    runtime: tokio::runtime::Runtime,
    timeout: Duration,
    leave_without_teardown: fn(i32) -> !,
) {
    if join_runtime(runtime, timeout) {
        return;
    }
    warn!(
        "A runtime thread was still running {timeout:?} after shutdown began, \
         so this process is leaving without exit-time teardown"
    );
    leave_without_teardown(0);
}

pub(super) fn spawn_wal_checkpoint_loop(storage: Arc<vestige_core::Storage>) {
    tokio::spawn(async move {
        const WAL_WARN_FRAMES: i64 = 10_000;
        let mut ticker = tokio::time::interval(Duration::from_secs(60));
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        ticker.tick().await;
        loop {
            ticker.tick().await;
            let s = Arc::clone(&storage);
            let result = tokio::task::spawn_blocking(move || {
                s.checkpoint_wal(vestige_core::storage::WalCheckpointMode::Passive)
            })
            .await;
            match result {
                Ok(Ok(status)) if status.log_frames > WAL_WARN_FRAMES => warn!(
                    log_frames = status.log_frames,
                    checkpointed_frames = status.checkpointed_frames,
                    busy = status.busy,
                    "WAL is large after a passive checkpoint; a long-running reader may be pinning it"
                ),
                Ok(Ok(status)) => debug!(
                    log_frames = status.log_frames,
                    checkpointed_frames = status.checkpointed_frames,
                    "Periodic WAL checkpoint"
                ),
                Ok(Err(e)) => warn!("Periodic WAL checkpoint failed: {e}"),
                Err(e) => warn!("Periodic WAL checkpoint task failed to run: {e}"),
            }
        }
    });
}
