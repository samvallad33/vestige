//! A hook that has to start the server waits for it, and gives its caller's output pipe back when it exits.
//!
//! A harness reads the hook's output to its end. When the server the hook started kept a copy of the
//! pipe, that end never came, and the harness waited for as long as the server ran (Windows, found by
//! `live_real.py` on 2026-12-25). The real hook starts the real server here.

#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test asserts fail loudly"
)]

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::mpsc;
use std::time::Duration;

/// Longer than a slow first start, far shorter than the server's life.
const RELEASE_LIMIT: Duration = Duration::from_secs(45);

fn hook_bin() -> PathBuf {
    let dir = Path::new(env!("CARGO_BIN_EXE_vestige-mcp"))
        .parent()
        .expect("target bin dir");
    dir.join(format!("vestige-hook{}", std::env::consts::EXE_SUFFIX))
}

/// Runs one `PreToolUse` as a harness does: input written and closed, output read to its end.
fn run_hook(server_bin: &Path, store: &Path, home: &Path, call: &str) -> Output {
    let mut child = Command::new(hook_bin())
        .args(["dispatch", "claude", "PreToolUse", "--data-dir"])
        .arg(store)
        .arg("--with-reflex")
        .current_dir(home)
        .env("HOME", home)
        .env("USERPROFILE", home)
        .env("OPERATOR_HOME", home)
        .env("VESTIGE_MCP_BIN", server_bin)
        .env("VESTIGE_DASHBOARD_ENABLED", "false")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("start vestige-hook");
    let payload = serde_json::json!({
        "hook_event_name": "PreToolUse",
        "session_id": "autostart",
        "tool_use_id": call,
        "cwd": home,
        "tool_name": "Bash",
        "tool_input": { "command": "npm run build" },
    });
    child
        .stdin
        .take()
        .expect("hook stdin")
        .write_all(payload.to_string().as_bytes())
        .expect("write hook input");
    child.wait_with_output().expect("read hook output")
}

/// Stops the server the hook started, by the process id its endpoint file ends with.
struct Server(PathBuf);

impl Server {
    fn pid(&self) -> Option<String> {
        let endpoint = std::fs::read_to_string(self.0.join(".serve.endpoint")).ok()?;
        endpoint.split_whitespace().last().map(str::to_string)
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        if let Some(pid) = self.pid() {
            let _ = if cfg!(windows) {
                Command::new("taskkill").args(["/F", "/PID", &pid]).output()
            } else {
                Command::new("kill").args(["-9", &pid]).output()
            };
        }
    }
}

#[test]
fn a_hook_that_starts_the_server_releases_its_callers_output() {
    let dir = tempfile::tempdir().expect("tempdir");
    // The spaces must not split the store into two arguments
    let (home, store) = (dir.path().join("my home"), dir.path().join("my store"));
    std::fs::create_dir_all(&home).expect("home");
    let server = Server(store.clone());

    let (sent, done) = mpsc::channel();
    let (run_store, run_home) = (store, home);
    std::thread::spawn(move || {
        let bin = Path::new(env!("CARGO_BIN_EXE_vestige-mcp"));
        let first = run_hook(bin, &run_store, &run_home, "first");
        let second = run_hook(bin, &run_store, &run_home, "second");
        let _ = sent.send((first, second));
    });
    let (first, second) = done
        .recv_timeout(RELEASE_LIMIT)
        .expect("the hook's output never ended: the server it started holds the caller's pipe");

    for out in [&first, &second] {
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert_eq!(out.status.code(), Some(0), "{stdout}");
        assert!(!stdout.contains("\"deny\""), "{stdout}");
    }
    let pid = server.pid().expect("the hook started no server");
    assert!(pid.parse::<u32>().is_ok_and(|id| id > 0), "{pid}");
}

/// A large store on a slow disk takes seconds to open. Giving up on it blocked calls no rule is about
/// (Windows, a 47 MB store, 2026-12-25). The real server starts here, three seconds late.
#[cfg(unix)]
#[test]
fn a_call_no_rule_is_about_waits_for_a_server_that_is_slow_to_open() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().expect("tempdir");
    let (home, store) = (dir.path().join("home"), dir.path().join("store"));
    std::fs::create_dir_all(&home).expect("home");
    let late = dir.path().join("late-vestige-mcp");
    let script = format!(
        "#!/bin/sh\nsleep 3\nexec '{}' \"$@\"\n",
        env!("CARGO_BIN_EXE_vestige-mcp")
    );
    std::fs::write(&late, script).expect("write the late server");
    std::fs::set_permissions(&late, std::fs::Permissions::from_mode(0o755)).expect("chmod");
    let server = Server(store.clone());

    let out = run_hook(&late, &store, &home, "cold");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "{stdout}{stderr}");
    assert!(!stdout.contains("\"deny\""), "{stdout}");
    assert!(server.pid().is_some(), "no server started");
}
