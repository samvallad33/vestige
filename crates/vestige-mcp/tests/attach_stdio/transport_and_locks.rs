use super::*;

#[test]
fn a_data_dir_too_long_for_a_socket_attaches_over_loopback_tcp() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("a".repeat(60)).join("b".repeat(60));
    std::fs::create_dir_all(&dir).unwrap();
    let tcp_env = [("VESTIGE_ATTACH_TCP", "1")];
    let mut owner = Client::spawn_with_env("owner", &dir, &tcp_env);
    owner.initialize();
    let mut second = Client::spawn_with_env("second", &dir, &tcp_env);
    second.initialize();

    let endpoint = std::fs::read_to_string(dir.join(".serve.endpoint")).unwrap();
    let port = endpoint.split(' ').next().unwrap();
    assert!(
        port.parse::<u16>().is_ok(),
        "expected a TCP port: {endpoint}"
    );
    assert!(!dir.join(".serve.sock").exists());

    let id = second.remember("attach test: over loopback TCP");
    assert!(owner.sees(&id));
    second.close_stdin();
    owner.close_stdin();
    assert!(second.wait_exit(Duration::from_secs(30)).success());
    assert!(owner.wait_exit(Duration::from_secs(30)).success());
}

/// A request the relay had half read when its owner died reaches the server
/// the relay turns into, and is answered.
#[test]
fn promotion_keeps_a_half_read_request() {
    let dir = tempfile::tempdir().unwrap();
    let mut owner = Client::spawn("owner", dir.path());
    owner.initialize();
    let mut proxy = Client::spawn("proxy", dir.path());
    proxy.initialize();

    let request = json!({"jsonrpc": "2.0", "id": 99, "method": "tools/call",
        "params": {"name": "recall", "arguments": {"handle": "attach-test"}}})
    .to_string();
    let (head, tail) = request.split_at(request.len() / 2);
    proxy.send_raw(head.as_bytes());
    std::thread::sleep(Duration::from_millis(500));

    owner.child.kill().unwrap();
    owner.child.wait().unwrap();
    assert!(
        proxy.wait_stderr("now serves", Duration::from_secs(30)),
        "{}",
        proxy.stderr()
    );
    proxy.send_raw(format!("{tail}\n").as_bytes());
    let seen = proxy.drain(Duration::from_secs(10));
    assert!(
        seen.iter()
            .any(|m| m["id"] == json!(99) && m.get("result").is_some()),
        "request 99 was never answered; got {seen:?}"
    );
}

/// One line of invalid UTF-8 does not end a relayed session.
#[test]
fn a_relayed_session_survives_an_invalid_utf8_line() {
    let dir = tempfile::tempdir().unwrap();
    let mut owner = Client::spawn("owner", dir.path());
    owner.initialize();
    let mut proxy = Client::spawn("proxy", dir.path());
    proxy.initialize();

    proxy.send_raw(b"\xff\xfe garbage\n");
    std::thread::sleep(Duration::from_millis(500));
    assert!(proxy.running(), "the relayed session ended on one bad line");
    let answer = proxy.request("ping", json!({}));
    assert!(answer.get("result").is_some(), "proxy: {answer}");
}

/// A definite refusal from the serving process (its dashboard port is taken)
/// is reported at once, not retried for the whole election wait.
#[test]
fn a_dashboard_refusal_is_reported_promptly() {
    let dir = tempfile::tempdir().unwrap();
    let mut server = Client::spawn("server", dir.path());
    server.initialize();
    let busy = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = busy.local_addr().unwrap().port();
    let started = Instant::now();
    let out = Command::new(env!("CARGO_BIN_EXE_vestige"))
        .arg("--data-dir")
        .arg(dir.path())
        .args(["dashboard", "--port", &port.to_string(), "--no-open"])
        .env_remove("VESTIGE_DATA_DIR")
        .env("VESTIGE_ATTACH_WAIT_SECS", "15")
        .env("NO_COLOR", "1")
        .output()
        .unwrap();
    let took = started.elapsed();
    assert!(!out.status.success(), "{}", text(&out));
    assert!(
        took < Duration::from_secs(5),
        "a refusal took {took:?} to report"
    );
    assert!(
        text(&out).contains("could not start the dashboard"),
        "{}",
        text(&out)
    );
    drop(busy);
}

/// vestige-restore writes to the log directly, so it refuses a served store
/// instead of becoming a second writer.
#[test]
fn restore_refuses_a_store_a_server_holds() {
    let dir = tempfile::tempdir().unwrap();
    let mut server = Client::spawn("server", dir.path());
    server.initialize();
    let backup = dir.path().join("backup.json");
    let inner = json!({"results": [{"content": "restored while served"}]}).to_string();
    std::fs::write(
        &backup,
        json!([{"type": "text", "text": inner}]).to_string(),
    )
    .unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_vestige-restore"))
        .arg(&backup)
        .env("VESTIGE_DATA_DIR", dir.path())
        .output()
        .unwrap();
    assert!(
        !out.status.success(),
        "restore ran beside a server:\n{}",
        text(&out)
    );
    assert!(text(&out).contains("is serving"), "{}", text(&out));

    server.close_stdin();
    assert!(server.wait_exit(Duration::from_secs(30)).success());
    let out = Command::new(env!("CARGO_BIN_EXE_vestige-restore"))
        .arg(&backup)
        .env("VESTIGE_DATA_DIR", dir.path())
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "restore failed with no server:\n{}",
        text(&out)
    );
}

/// The lock file and the data directory are owner-only: another user who
/// could read the lock could hold it and lock the owner out.
#[cfg(unix)]
#[test]
fn the_lock_file_and_data_dir_are_owner_only() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o755)).unwrap();
    let mut server = Client::spawn("server", dir.path());
    server.initialize();
    let mode = |path: &Path| std::fs::metadata(path).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode(&dir.path().join(".serve.lock")), 0o600);
    assert_eq!(mode(&dir.path().join(".serve.sock")), 0o600);
    assert_eq!(mode(&dir.path().join(".serve.endpoint")), 0o600);
    assert_eq!(mode(dir.path()), 0o700);
}

/// Leave `log/strata.lock` the way a writer that died mid-open, or one whose
/// pid has since been reused, would. Nothing holds it.
pub(super) fn leave_log_lock(data_dir: &Path, bytes: &[u8]) {
    let log = data_dir.join("log");
    std::fs::create_dir_all(&log).unwrap();
    std::fs::write(log.join("strata.lock"), bytes).unwrap();
}

#[test]
fn a_leftover_log_lock_file_does_not_lock_the_store_against_its_server() {
    let dir = tempfile::tempdir().unwrap();
    // A writer killed between creating the lock file and recording its pid.
    leave_log_lock(dir.path(), &[]);
    let mut first = Client::spawn("after-a-kill-during-open", dir.path());
    first.initialize();
    let id = first.remember("lock test: written after an empty leftover lock file");
    first.close_stdin();
    assert!(first.wait_exit(Duration::from_secs(30)).success());

    // A crashed owner whose pid now belongs to some other live process.
    leave_log_lock(dir.path(), &u64::from(std::process::id()).to_le_bytes());
    let mut second = Client::spawn("after-pid-reuse", dir.path());
    second.initialize();
    assert!(second.sees(&id));
    second.close_stdin();
    assert!(second.wait_exit(Duration::from_secs(30)).success());

    // The same holds for a command that opens the log itself.
    leave_log_lock(dir.path(), &u64::from(std::process::id()).to_le_bytes());
    let stats = cli(dir.path(), &["stats"]);
    assert!(
        stats.status.success(),
        "stats was refused by a leftover lock file:\n{}",
        text(&stats)
    );
}

#[test]
fn a_served_log_stays_locked_against_any_second_opener() {
    let dir = tempfile::tempdir().unwrap();
    let mut server = Client::spawn("server", dir.path());
    server.initialize();
    let id = server.remember("lock test: acknowledged before a second open is attempted");

    let lock = dir.path().join("log").join("strata.lock");
    assert!(lock.exists(), "the log lock file was removed while served");
    // Another process opening the log directly must be refused for as long
    // as the server has it open.
    match vestige_mcp::strata_memory::open(dir.path()) {
        Ok(_) => panic!("a second writer opened a log a server holds"),
        Err(error) => assert!(
            error.to_string().to_lowercase().contains("lock"),
            "unexpected refusal: {error}"
        ),
    }
    assert!(lock.exists());
    assert!(server.sees(&id));

    server.close_stdin();
    assert!(server.wait_exit(Duration::from_secs(30)).success());
    let log = dir.path().join("log");
    let verify = cli(dir.path(), &["strata-verify", &log.to_string_lossy()]);
    assert!(verify.status.success(), "{}", text(&verify));
}
