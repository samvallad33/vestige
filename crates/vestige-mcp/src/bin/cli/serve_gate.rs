use super::{
    Arc, CLI_DATA_DIR, Command, Path, PathBuf, Storage, TtyColorize, Write, cli_data_dir, env,
    json, open_storage, print_json, store_holder, take_cli_lock,
};

pub(super) fn run_dashboard(port: u16, mut open_browser: bool) -> anyhow::Result<()> {
    use vestige_mcp::cognitive::CognitiveEngine;

    println!("{}\n", "=== Vestige Dashboard ===".cyan().bold());
    let dir = cli_data_dir()?;
    vestige_mcp::v3_launch::upgrade_or_refuse(&dir.join("vestige.db"))?;
    let rt = tokio::runtime::Runtime::new()?;
    let wait = vestige_mcp::attach::election_wait();
    let mut deadline = std::time::Instant::now() + wait;
    while !take_cli_lock(&dir)? {
        match rt.block_on(vestige_mcp::attach::request_dashboard(&dir, port)) {
            Ok(lease) => {
                println!("Dashboard: {}", lease.url.cyan());
                println!(
                    "  {} served by vestige-mcp (pid {}), the Vestige server your agents use",
                    ">".cyan(),
                    lease.owner_pid
                );
                if let Some(serving) = lease
                    .url
                    .rsplit_once(':')
                    .and_then(|(_, p)| p.trim_end_matches('/').parse::<u16>().ok())
                    && serving != port
                {
                    println!(
                        "  {} --port {port} was not used: that server already serves the dashboard on port {serving}",
                        "!".yellow()
                    );
                }
                if open_browser {
                    let _ = open::that(&lease.url);
                    open_browser = false;
                }
                println!("{}", "Press Ctrl+C to stop.".dimmed());
                rt.block_on(lease.closed());
                println!("That Vestige server exited; moving the dashboard here...");
                deadline = std::time::Instant::now() + wait;
            }
            Err(err) => {
                if err.kind() == std::io::ErrorKind::ConnectionRefused {
                    anyhow::bail!(
                        "the Vestige server holding {} could not start the dashboard: {err}",
                        dir.display()
                    );
                }
                if std::time::Instant::now() >= deadline {
                    anyhow::bail!(
                        "{} holds {} and did not start the dashboard: {err}",
                        store_holder(&dir),
                        dir.display()
                    );
                }
                std::thread::sleep(std::time::Duration::from_millis(200));
            }
        }
    }

    println!(
        "Starting dashboard at {}...",
        format!("http://127.0.0.1:{port}").cyan()
    );
    let storage = open_storage()?;
    rt.block_on(async move {
        let cognitive = Arc::new(tokio::sync::Mutex::new(CognitiveEngine::new()));
        cognitive.lock().await.hydrate(&storage);
        let (event_tx, _) = tokio::sync::broadcast::channel::<
            vestige_mcp::dashboard::events::VestigeEvent,
        >(vestige_mcp::dashboard::state::EVENT_CHANNEL_CAPACITY);
        let dashboard = vestige_mcp::dashboard::DashboardOnDemand::new(
            Arc::clone(&storage),
            Arc::clone(&cognitive),
            event_tx.clone(),
        );
        let running = dashboard
            .ensure(port)
            .await
            .map_err(|e| anyhow::anyhow!("Dashboard error: {e}"))?;
        let _attach_point =
            open_cli_attach_point(&storage, &cognitive, &event_tx, Some(dashboard.starter())).await;
        let url = format!("http://127.0.0.1:{running}");
        println!("Dashboard: {}", url.cyan());
        if open_browser {
            let _ = open::that(&url);
        }
        println!("{}", "Press Ctrl+C to stop.".dimmed());
        tokio::signal::ctrl_c().await.ok();
        Ok(())
    })
}

pub(super) fn run_serve(
    port: u16,
    with_dashboard: bool,
    dashboard_port: u16,
) -> anyhow::Result<()> {
    use vestige_mcp::cognitive::CognitiveEngine;

    println!("{}\n", "=== Vestige HTTP Server ===".cyan().bold());
    let storage = open_storage()?;
    tokio::runtime::Runtime::new()?.block_on(async move {
        let cognitive = Arc::new(tokio::sync::Mutex::new(CognitiveEngine::new()));
        cognitive.lock().await.hydrate(&storage);
        let (event_tx, _) = tokio::sync::broadcast::channel::<
            vestige_mcp::dashboard::events::VestigeEvent,
        >(vestige_mcp::dashboard::state::EVENT_CHANNEL_CAPACITY);
        let dashboard = vestige_mcp::dashboard::DashboardOnDemand::new(
            Arc::clone(&storage),
            Arc::clone(&cognitive),
            event_tx.clone(),
        );
        if with_dashboard {
            let dashboard = dashboard.clone();
            tokio::spawn(async move {
                match dashboard.ensure(dashboard_port).await {
                    Ok(p) => println!("  {} Dashboard: http://127.0.0.1:{p}", ">".cyan()),
                    Err(e) => eprintln!("  {} Dashboard failed: {e}", "!".yellow()),
                }
            });
        }
        let _attach_point =
            open_cli_attach_point(&storage, &cognitive, &event_tx, Some(dashboard.starter())).await;
        let token = vestige_mcp::protocol::auth::get_or_create_auth_token()
            .map_err(|e| anyhow::anyhow!("Failed to create auth token: {e}"))?;
        let bind = env::var("VESTIGE_HTTP_BIND").unwrap_or_else(|_| "127.0.0.1".to_string());
        println!("  {} HTTP transport: http://{bind}:{port}/mcp", ">".cyan());
        if let Ok(path) = vestige_mcp::protocol::auth::token_path() {
            println!("  {} Auth token file: {}", ">".cyan(), path.display());
        }
        println!("\n{}", "Press Ctrl+C to stop.".dimmed());

        vestige_mcp::protocol::http::start_http_transport(
            Arc::clone(&storage),
            Arc::clone(&cognitive),
            event_tx,
            token,
            port,
        )
        .await
        .map_err(|e| anyhow::anyhow!("HTTP transport failed: {e}"))?;

        tokio::signal::ctrl_c().await.ok();
        println!("\n{}", "Shutting down...".dimmed());
        Ok(())
    })
}

pub(super) async fn open_cli_attach_point(
    storage: &Arc<Storage>,
    cognitive: &Arc<tokio::sync::Mutex<vestige_mcp::cognitive::CognitiveEngine>>,
    event_tx: &tokio::sync::broadcast::Sender<vestige_mcp::dashboard::events::VestigeEvent>,
    dashboard: Option<vestige_mcp::attach::DashboardStarter>,
) -> Option<vestige_mcp::attach::AttachPoint> {
    let dir = cli_data_dir().ok()?;
    let (storage, cognitive, event_tx) =
        (Arc::clone(storage), Arc::clone(cognitive), event_tx.clone());
    match vestige_mcp::attach::AttachPoint::open(
        &dir,
        move || {
            vestige_mcp::server::McpServer::new_with_events(
                Arc::clone(&storage),
                Arc::clone(&cognitive),
                event_tx.clone(),
            )
        },
        dashboard,
    )
    .await
    {
        Ok(point) => Some(point),
        Err(err) => {
            eprintln!(
                "  {} MCP clients cannot attach while this runs: {err}",
                "!".yellow()
            );
            None
        }
    }
}

const MAX_HOOK_STDIN_BYTES: u64 = 16 * 1024 * 1024;

/// Ends a hook entry point that reached no verdict. Hosts run the action on any
/// exit code but 2. Antigravity runs it on any non-zero code, so it gets a JSON
/// answer instead.
fn exit_blocked(runtime: &str, event: &str, reason: &str) -> ! {
    let msg = format!("Vestige gate (OP-HOOK-ENTRY): {reason}; blocked fail-closed.");
    if runtime.eq_ignore_ascii_case("antigravity") {
        let is_stop = event.to_ascii_lowercase().ends_with("stop");
        let decision = if is_stop { "continue" } else { "deny" };
        let out = json!({ "decision": decision, "reason": msg });
        let _ = writeln!(std::io::stdout(), "{out}");
        let _ = std::io::stdout().flush();
        std::process::exit(0);
    }
    let _ = writeln!(std::io::stderr(), "{msg}");
    std::process::exit(2);
}

/// A panic would exit with a code the host ignores. Release builds abort on
/// panic, so the hook is the only place left to choose the code.
fn block_on_panic(runtime: String, event: String) {
    std::panic::set_hook(Box::new(move |info| {
        exit_blocked(&runtime, &event, &format!("hook panicked: {info}"));
    }));
}

pub(super) fn run_gate_hook(source: &str, write_receipt: bool) {
    // `gate hook` answers with exit codes for every source, errors included.
    block_on_panic(String::new(), String::new());
    if let Err(err) = gate_hook(source, write_receipt) {
        exit_blocked("", "", &err.to_string());
    }
}

fn gate_hook(source: &str, write_receipt: bool) -> anyhow::Result<()> {
    use std::io::Read;
    let mut raw = String::new();
    let n = std::io::stdin()
        .take(MAX_HOOK_STDIN_BYTES + 1)
        .read_to_string(&mut raw)?;
    if n as u64 > MAX_HOOK_STDIN_BYTES {
        anyhow::bail!("stdin payload exceeds {MAX_HOOK_STDIN_BYTES} byte cap");
    }
    let mut req = vestige_mcp::native_gate::request_from_hook_stdin(source, &raw);
    if req.runtime == "self-test" {
        req.runtime = "external".to_string();
    }
    let mut verdict = vestige_mcp::native_gate::evaluate_gate_request(req.clone());
    let mut decision_override = None;
    if verdict.decision == vestige_core::GuardDecision::Deny {
        let op_home = vestige_mcp::native_gate::operator_home_dir();
        let ad = vestige_mcp::native_gate::compute_action_digest(&req);
        if vestige_mcp::native_gate::try_consume_single_use_permit(&op_home, &ad) {
            verdict.decision = vestige_core::GuardDecision::Allow;
            verdict.reason = "Authorized by single-use owner permit.".into();
            decision_override = Some("ALLOW");
        }
    }
    let receipt = if write_receipt {
        match vestige_mcp::native_gate::append_receipt_with_decision(
            &vestige_mcp::native_gate::default_receipts_path(),
            &req,
            &verdict,
            decision_override,
        ) {
            Ok(r) => Some(r),
            Err(err) => {
                eprintln!(
                    "OPERATOR: STOPPED (OP-RECEIPT-WRITE-FAILED): failed to persist audit receipt: {err}"
                );
                std::process::exit(2);
            }
        }
    } else {
        None
    };
    if verdict.decision == vestige_core::GuardDecision::Deny {
        eprintln!(
            "{}",
            vestige_mcp::native_gate::format_stop_stderr(&verdict, receipt.as_ref(), &req)
        );
        std::process::exit(2);
    }
    Ok(())
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
pub(super) fn run_gate_check(
    tool: String,
    command: Option<String>,
    file: Option<String>,
    cwd: Option<String>,
    runtime: String,
    authority: String,
) -> anyhow::Result<()> {
    let req = vestige_core::GuardEvalRequest {
        event: "PreToolUse".into(),
        runtime: if runtime == "self-test" {
            "external".into()
        } else {
            runtime
        },
        tool_name: tool,
        command,
        file_path: file,
        cwd,
        authority: vestige_mcp::native_gate::parse_authority(&authority),
        ..Default::default()
    };
    let verdict = vestige_mcp::native_gate::evaluate_gate_request(req);
    print_json(&verdict)?;
    if verdict.decision == vestige_core::GuardDecision::Deny {
        std::process::exit(2);
    }
    Ok(())
}

#[allow(
    clippy::unnecessary_wraps,
    reason = "matches Result<()> CLI subcommand dispatch contract"
)]
pub(super) fn run_gate_verify(data_dir: Option<PathBuf>) -> anyhow::Result<()> {
    let verify_root = data_dir
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(vestige_mcp::native_gate::operator_home_dir);
    let (count, breaks) = vestige_mcp::native_gate::verify_receipts_chain(&verify_root);
    if breaks.is_empty() {
        println!("root={} receipts={count} chain=OK", verify_root.display());
        Ok(())
    } else {
        eprintln!(
            "root={} receipts={count} chain=BROKEN breaks={}",
            verify_root.display(),
            breaks.len()
        );
        for b in breaks.iter().take(10) {
            eprintln!("  {b}");
        }
        std::process::exit(1);
    }
}

#[allow(
    clippy::unnecessary_wraps,
    reason = "matches Result<()> CLI subcommand dispatch contract"
)]
pub(super) fn run_gate_test() -> anyhow::Result<()> {
    let (cases, passed) = vestige_mcp::native_gate::run_self_test();
    let failed = cases.saturating_sub(passed);
    println!("corpus=native-rust cases={cases} passed={passed} failed={failed}");
    if failed > 0 {
        std::process::exit(1);
    }
    Ok(())
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
pub(super) fn run_gate_approve(action_digest: String) -> anyhow::Result<()> {
    use std::io::{BufRead, IsTerminal};
    if !std::io::stdin().is_terminal() {
        eprintln!("Owner terminal required to grant ALLOW ONCE permit.");
        std::process::exit(3);
    }
    print!("Type ALLOW ONCE to grant a single-use permit for {action_digest}: ");
    let _ = std::io::stdout().flush();
    let mut line = String::new();
    let _ = std::io::stdin().lock().read_line(&mut line);
    if line.trim() != "ALLOW ONCE" {
        eprintln!("Permit not granted (expected exact 'ALLOW ONCE' confirmation).");
        std::process::exit(3);
    }
    vestige_mcp::native_gate::grant_single_use_permit(
        &vestige_mcp::native_gate::operator_home_dir(),
        action_digest.trim(),
        "owner-tty",
    )?;
    println!("Permit granted for one use.");
    Ok(())
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "CLI subcommand handler receives owned clap arguments"
)]
pub(super) fn run_gate_verify_gpu(script: PathBuf, summary: Option<String>) -> anyhow::Result<()> {
    let summary_text = summary.unwrap_or_else(|| "verified local dry-run".to_string());
    let (sha, out_path) =
        vestige_mcp::native_gate::record_gpu_dryrun_receipt(&script, &summary_text)?;
    print_json(&json!({
        "status": "FULL-DRY-RUN PASS",
        "script": script.display().to_string(),
        "sha256": sha,
        "receipt": out_path.display().to_string(),
        "summary": summary_text,
    }))
}

pub(super) fn resolve_vestige_hook_binary() -> PathBuf {
    let bin_name = if cfg!(windows) {
        "vestige-hook.exe"
    } else {
        "vestige-hook"
    };
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let sibling = dir.join(bin_name);
        if sibling.is_file() {
            return sibling;
        }
    }
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            if dir.as_os_str().is_empty() || dir == Path::new(".") {
                continue;
            }
            let cand = dir.join(bin_name);
            if cand.is_file() {
                return cand;
            }
        }
    }
    PathBuf::from(bin_name)
}

/// The child's answer stands only when the host acts on its exit code.
fn child_answer_stands(code: Option<i32>, runtime: &str) -> bool {
    code == Some(0) || (code == Some(2) && !runtime.eq_ignore_ascii_case("antigravity"))
}

pub(super) fn run_hook_dispatch(
    runtime: &str,
    event: &str,
    data_dir: Option<PathBuf>,
    mode: Option<String>,
    no_enforce: bool,
    write_receipt: bool,
) {
    block_on_panic(runtime.to_string(), event.to_string());
    if let Err(err) = dispatch_hook(runtime, event, data_dir, mode, no_enforce, write_receipt) {
        exit_blocked(runtime, event, &err.to_string());
    }
}

fn dispatch_hook(
    runtime: &str,
    event: &str,
    data_dir: Option<PathBuf>,
    mode: Option<String>,
    no_enforce: bool,
    write_receipt: bool,
) -> anyhow::Result<()> {
    use std::io::Read;
    use std::process::Stdio;
    let mut raw = Vec::new();
    let n = std::io::stdin()
        .take(MAX_HOOK_STDIN_BYTES + 1)
        .read_to_end(&mut raw)?;
    if n as u64 > MAX_HOOK_STDIN_BYTES {
        anyhow::bail!("stdin payload exceeds {MAX_HOOK_STDIN_BYTES} byte cap");
    }

    let hook_bin = resolve_vestige_hook_binary();
    let mut cmd = Command::new(&hook_bin);
    cmd.arg("dispatch")
        .arg(runtime)
        .arg(event)
        .arg("--with-reflex");
    if let Some(dir) = data_dir
        .filter(|p| !p.as_os_str().is_empty())
        .or_else(|| CLI_DATA_DIR.get().cloned())
    {
        cmd.arg("--data-dir").arg(dir);
    }
    if let Some(m) = mode.filter(|s| !s.trim().is_empty()) {
        cmd.arg("--mode").arg(m);
    }
    if no_enforce {
        cmd.arg("--no-enforce");
    }
    if !write_receipt {
        cmd.arg("--no-receipt");
    }
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd.spawn().map_err(|err| {
        anyhow::anyhow!(
            "OP-HOOK-BIN-MISSING: failed to spawn canonical `{}` ({err}); refusing split-brain fallback",
            hook_bin.display()
        )
    })?;
    let mut stdin_pipe = child
        .stdin
        .take()
        .ok_or_else(|| anyhow::anyhow!("failed to open stdin pipe to vestige-hook"))?;
    let write_res = std::thread::scope(|s| {
        let writer = s.spawn(move || stdin_pipe.write_all(&raw));
        let output = child.wait_with_output();
        let wrote = writer
            .join()
            .map_err(|_| anyhow::anyhow!("vestige-hook stdin writer thread panicked"))?;
        Ok::<_, anyhow::Error>((output, wrote))
    })?;
    let (output_res, wrote_res) = write_res;
    if let Err(err) = wrote_res
        && err.kind() != std::io::ErrorKind::BrokenPipe
    {
        return Err(err.into());
    }
    let output = output_res?;
    if !output.stderr.is_empty() {
        std::io::stderr().write_all(&output.stderr)?;
    }
    let code = output.status.code();
    if !child_answer_stands(code, runtime) {
        anyhow::bail!("vestige-hook ended without a verdict ({})", output.status);
    }
    if !output.stdout.is_empty() {
        std::io::stdout().write_all(&output.stdout)?;
    }
    if code == Some(2) {
        std::process::exit(2);
    }
    Ok(())
}

#[cfg(test)]
#[path = "serve_gate/tests.rs"]
mod tests;

pub(super) fn truncate(s: &str, max_chars: usize) -> String {
    let s = s.replace('\n', " ");
    if s.chars().count() <= max_chars {
        s
    } else {
        format!("{}...", s.chars().take(max_chars).collect::<String>())
    }
}
