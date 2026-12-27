use super::*;

pub(super) fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

/// Status line of a plain HTTP GET, or `None` when nothing answers.
pub(super) fn http_status(port: u16, path: &str) -> Option<String> {
    use std::io::Read;
    let mut stream = std::net::TcpStream::connect(("127.0.0.1", port)).ok()?;
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .ok()?;
    write!(
        stream,
        "GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
    )
    .ok()?;
    let mut response = String::new();
    stream.read_to_string(&mut response).ok()?;
    response.lines().next().map(str::to_string)
}

#[test]
fn dashboard_command_is_served_by_the_running_server() {
    let dir = tempfile::tempdir().unwrap();
    let mut server = Client::spawn("server", dir.path());
    server.initialize();
    let id = server.remember("attach test: visible while the dashboard runs");

    let port = free_port();
    let mut dashboard = Command::new(env!("CARGO_BIN_EXE_vestige"))
        .arg("--data-dir")
        .arg(dir.path())
        .args(["dashboard", "--port", &port.to_string(), "--no-open"])
        .env_remove("VESTIGE_DATA_DIR")
        .env("NO_COLOR", "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("run vestige dashboard");
    let (tx, lines) = channel();
    let stdout = dashboard.stdout.take().unwrap();
    std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            let _ = tx.send(line);
        }
    });
    let deadline = Instant::now() + RPC_TIMEOUT;
    let mut seen = Vec::new();
    loop {
        let line = lines
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            .unwrap_or_else(|_| panic!("vestige dashboard printed no URL:\n{}", seen.join("\n")));
        seen.push(line.clone());
        if line.contains("served by vestige-mcp") {
            break;
        }
    }
    assert!(
        seen.iter()
            .any(|line| line.contains(&format!("127.0.0.1:{port}"))),
        "{}",
        seen.join("\n")
    );
    let status = http_status(port, "/api/health").expect("the dashboard answers");
    assert!(status.contains(" 200"), "GET /api/health: {status}");

    // MCP keeps working beside the dashboard.
    assert!(server.sees(&id));

    // The agent's client leaves; the dashboard's lease keeps the store served.
    server.close_stdin();
    std::thread::sleep(Duration::from_millis(1500));
    assert!(server.running(), "the owner exited under an open dashboard");
    let status = http_status(port, "/api/health").expect("still answering");
    assert!(status.contains(" 200"), "GET /api/health: {status}");

    // Closing the dashboard releases the owner.
    dashboard.kill().unwrap();
    dashboard.wait().unwrap();
    assert!(server.wait_exit(Duration::from_secs(30)).success());
}

/// `vestige dashboard --port <port>` against a store `vestige-mcp` holds, read
/// up to the line naming the process that serves it. Returns the child and
/// every stdout line seen so far.
pub(super) fn leased_dashboard(dir: &Path, port: u16) -> (Child, Vec<String>) {
    let mut dashboard = Command::new(env!("CARGO_BIN_EXE_vestige"))
        .arg("--data-dir")
        .arg(dir)
        .args(["dashboard", "--port", &port.to_string(), "--no-open"])
        .env_remove("VESTIGE_DATA_DIR")
        .env("NO_COLOR", "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("run vestige dashboard");
    let (tx, lines) = channel();
    let stdout = dashboard.stdout.take().unwrap();
    std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            let _ = tx.send(line);
        }
    });
    let deadline = Instant::now() + RPC_TIMEOUT;
    let mut seen = Vec::new();
    loop {
        let Ok(line) = lines.recv_timeout(deadline.saturating_duration_since(Instant::now()))
        else {
            let _ = dashboard.kill();
            let _ = dashboard.wait();
            panic!("vestige dashboard printed no URL:\n{}", seen.join("\n"));
        };
        seen.push(line.clone());
        if line.contains("Press Ctrl+C") {
            return (dashboard, seen);
        }
    }
}

/// Wait until nothing answers on `port`, or panic after `within`.
pub(super) fn wait_until_closed(port: u16, within: Duration) {
    let deadline = Instant::now() + within;
    while http_status(port, "/api/health").is_some() {
        assert!(
            Instant::now() < deadline,
            "the dashboard still answers on {port} {within:?} after its last lease closed"
        );
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// README: the shared server serves the dashboard "until you press Ctrl+C".
/// The agent's own session keeps the server running, so the dashboard must
/// stop with the last `vestige dashboard` rather than with the agent. A later
/// `--port` that the running dashboard cannot honour is reported.
#[test]
fn the_dashboard_stops_when_the_last_vestige_dashboard_exits() {
    let dir = tempfile::tempdir().unwrap();
    let mut server = Client::spawn("server", dir.path());
    server.initialize();
    let id = server.remember("attach test: the agent outlives the dashboard");

    let port = free_port();
    let (mut first, seen) = leased_dashboard(dir.path(), port);
    assert!(
        seen.iter()
            .any(|line| line.contains("served by vestige-mcp")),
        "{}",
        seen.join("\n")
    );
    let status = http_status(port, "/api/health").expect("the dashboard answers");
    assert!(status.contains(" 200"), "GET /api/health: {status}");

    // A second `vestige dashboard` asking for another port shares the
    // running one and says so.
    let other = free_port();
    let (mut second, seen) = leased_dashboard(dir.path(), other);
    let said = seen.join("\n");
    assert!(said.contains(&format!("127.0.0.1:{port}")), "{said}");
    assert!(
        said.contains(&format!("--port {other}")),
        "a second dashboard's --port was ignored silently:\n{said}"
    );
    assert!(http_status(other, "/api/health").is_none());

    // One lease left: still served.
    second.kill().unwrap();
    second.wait().unwrap();
    std::thread::sleep(Duration::from_millis(500));
    let status = http_status(port, "/api/health").expect("one lease still holds it");
    assert!(status.contains(" 200"), "GET /api/health: {status}");

    // The last lease closes: the listener goes away, the agent stays.
    first.kill().unwrap();
    first.wait().unwrap();
    wait_until_closed(port, Duration::from_secs(10));
    assert!(
        server.running(),
        "closing the dashboard ended the agent's server"
    );
    assert!(server.sees(&id));

    // The same port serves again on the next request.
    let (mut again, _) = leased_dashboard(dir.path(), port);
    let status = http_status(port, "/api/health").expect("the dashboard answers again");
    assert!(status.contains(" 200"), "GET /api/health: {status}");
    again.kill().unwrap();
    again.wait().unwrap();
    wait_until_closed(port, Duration::from_secs(10));

    server.close_stdin();
    assert!(server.wait_exit(Duration::from_secs(30)).success());
}
