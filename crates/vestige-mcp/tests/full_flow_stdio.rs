//! The whole v5 chain, end to end, on the shipped pieces: Operator Lite's gate as Claude Code runs it
//! (installed by its own `install`, called through the hook command that install registered), the
//! gate's hash-chained receipts, `vestige-mcp` over real stdio (`precedent`, `smart_ingest`, `recall`,
//! `causal_walk`, `forgotten_lesson`, `receipt`), a second agent attached to the same store,
//! `vestige hook session-start` after a compaction, the owner's ALLOW ONCE, `vestige strata-verify`
//! over the log, a restart, the loopback dashboard API, and the `@vestige/init` PRECEDENT journey a
//! user runs to follow a stop around the loop.
//!
//! Each test is one machine: a throwaway home with the gate installed, a project folder, and a fresh
//! Strata store. Nothing touches the developer's own home, gate or store. The agent's command is
//! `git push --force origin main`, which the gate judges and never runs.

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
    clippy::overly_complex_bool_expr,
    dead_code,
    reason = "integration test suite style allowances"
)]
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::print_stderr,
    clippy::needless_pass_by_value,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "integration test harness helpers panic on assertion failure"
)]
#![cfg(unix)]

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Output, Stdio};
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use tempfile::TempDir;

#[path = "full_flow_stdio/precedent_journeys.rs"]
mod precedent_journeys;

const FORCE_PUSH: &str = "git push --force origin main";

/// Variables an agent's shell or a developer's machine may carry that would change what the gate does.
const LEAKY_VARS: [&str; 6] = [
    "OPERATOR_HOME",
    "OPERATOR_AGENT_SESSION",
    "OPERATOR_GATE_MODE",
    "OPERATOR_GATE",
    "CLAUDECODE",
    "CLAUDE_CODE_ENTRYPOINT",
];

/// The owner at a terminal: run `vestige gate approve` in a pseudo-terminal and type ALLOW ONCE at its prompt.
const OWNER_AT_A_TERMINAL: &str = r#"
import os, pty, select, sys, time
gate_bin, action = sys.argv[1], sys.argv[2]
pid, fd = pty.fork()
if pid == 0:
    os.execvp(gate_bin, [gate_bin, "gate", "approve", action])
out, sent, deadline = b"", False, time.time() + 30
while time.time() < deadline:
    if not select.select([fd], [], [], 1)[0]:
        continue
    try:
        chunk = os.read(fd, 4096)
    except OSError:
        break
    if not chunk:
        break
    out += chunk
    if not sent and b"Type ALLOW ONCE" in out:
        os.write(fd, b"ALLOW ONCE\n")
        sent = True
done, status = os.waitpid(pid, os.WNOHANG)
if not done:
    os.kill(pid, 9)
    done, status = os.waitpid(pid, 0)
sys.stdout.write(out.decode("utf-8", "replace"))
sys.exit(os.waitstatus_to_exitcode(status))
"#;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repository root")
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// One agent's connection: the shipped `vestige-mcp` (default features) over real stdio. The first
/// one on a store owns it; a second attaches to the first, as a second agent on a machine does.
struct Agent {
    child: Child,
    stdin: Option<ChildStdin>,
    lines: Receiver<String>,
    next_id: u64,
}

impl Agent {
    fn spawn(data: &Path, home: &Path) -> Self {
        Self::spawn_with(data, home, None)
    }

    /// `dashboard`: serve the loopback dashboard API on this port, as `vestige dashboard` does.
    fn spawn_with(data: &Path, home: &Path, dashboard: Option<u16>) -> Self {
        let mut command = Command::new(env!("CARGO_BIN_EXE_vestige-mcp"));
        command.arg("--control-plane");
        command
            .arg("--no-http")
            .arg("--data-dir")
            .arg(data)
            .env("HOME", home)
            .env("USERPROFILE", home)
            .env(
                "VESTIGE_DASHBOARD_ENABLED",
                if dashboard.is_some() { "true" } else { "false" },
            )
            .env(
                "VESTIGE_DASHBOARD_PORT",
                dashboard.map(|p| p.to_string()).unwrap_or_default(),
            )
            .env("VESTIGE_HTTP_ENABLED", "0")
            .env("VESTIGE_AUTOPILOT_ENABLED", "0")
            .env_remove("VESTIGE_DATA_DIR")
            .env_remove("RUST_LOG")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        for var in LEAKY_VARS {
            command.env_remove(var);
        }
        let mut child = command.spawn().expect("spawn vestige-mcp");
        let stdin = child.stdin.take();
        let stdout = child.stdout.take().expect("stdout");
        let (tx, lines) = channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                if tx.send(line).is_err() {
                    return;
                }
            }
        });
        let mut agent = Self {
            child,
            stdin,
            lines,
            next_id: 0,
        };
        agent.rpc(
            "initialize",
            json!({
                "protocolVersion": "2025-11-25",
                "capabilities": {},
                "clientInfo": {"name": "full-flow-e2e", "version": "1"},
            }),
        );
        agent.send(&json!({"jsonrpc": "2.0", "method": "notifications/initialized"}));
        agent
    }

    fn send(&mut self, message: &Value) {
        let mut line = message.to_string();
        line.push('\n');
        let stdin = self.stdin.as_mut().expect("stdin open");
        stdin
            .write_all(line.as_bytes())
            .and_then(|()| stdin.flush())
            .expect("write to vestige-mcp");
    }

    fn rpc(&mut self, method: &str, params: Value) -> Value {
        self.next_id += 1;
        let id = self.next_id;
        self.send(&json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}));
        let deadline = Instant::now() + Duration::from_secs(120);
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            assert!(
                !remaining.is_zero(),
                "vestige-mcp did not answer {method} within 120 s"
            );
            let raw = self.lines.recv_timeout(remaining).unwrap_or_else(|error| {
                panic!("vestige-mcp closed stdout during {method}: {error}")
            });
            let response: Value = serde_json::from_str(&raw).expect("a JSON-RPC line");
            if response.get("id").and_then(Value::as_u64) != Some(id) {
                continue;
            }
            assert!(
                response.get("error").is_none(),
                "{method} failed: {response}"
            );
            return response["result"].clone();
        }
    }

    /// A tool's body, whether it succeeded or reported a tool-level error.
    fn tool(&mut self, name: &str, arguments: Value) -> Value {
        let result = self.rpc(
            "tools/call",
            json!({ "name": name, "arguments": arguments }),
        );
        self.tool_body(&result)
    }

    /// A tool's body, which must be a success.
    fn tool_ok(&mut self, name: &str, arguments: Value) -> Value {
        let result = self.rpc(
            "tools/call",
            json!({ "name": name, "arguments": arguments.clone() }),
        );
        assert_ne!(result["isError"], json!(true), "{name} failed: {result}");
        let body = self.tool_body(&result);
        assert!(
            body.get("error").is_none(),
            "{name} {arguments} failed: {body}"
        );
        body
    }

    fn tool_body(&self, result: &Value) -> Value {
        if let Some(body) = result
            .get("structuredContent")
            .filter(|body| !body.is_null())
        {
            return body.clone();
        }
        let text = result["content"][0]["text"].as_str().unwrap_or_default();
        serde_json::from_str(text).unwrap_or_else(|_| json!({ "raw": text }))
    }

    /// Close stdin and wait for a clean exit, the way an MCP client shuts a stdio server down.
    fn shutdown(mut self) {
        self.stdin.take();
        let deadline = Instant::now() + Duration::from_secs(30);
        while Instant::now() < deadline {
            if let Some(status) = self.child.try_wait().expect("poll vestige-mcp") {
                assert!(
                    status.success(),
                    "vestige-mcp exited with {status} at stdin EOF"
                );
                return;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        panic!("vestige-mcp did not exit within 30 s of stdin EOF");
    }
}

impl Drop for Agent {
    fn drop(&mut self) {
        if self.child.try_wait().ok().flatten().is_none() {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

/// What the gate said about one tool call.
struct Verdict {
    code: Option<i32>,
    stderr: String,
}

impl Verdict {
    fn lines(&self) -> Vec<&str> {
        self.stderr.lines().collect()
    }

    /// The 16-hex receipt id the first line of a stop names.
    fn receipt(&self) -> String {
        let first = self.lines().first().copied().unwrap_or_default();
        let id = first
            .rsplit("Receipt: ")
            .next()
            .unwrap_or_default()
            .trim()
            .to_string();
        assert!(
            id.len() == 16 && id.chars().all(|c| c.is_ascii_hexdigit()),
            "no receipt id on the stop's first line: {}",
            self.stderr
        );
        id
    }

    /// The 24-hex action id the owner approves, from the stop's last line.
    fn action(&self) -> String {
        let last = self.lines().last().copied().unwrap_or_default();
        let id = last.rsplit(' ').next().unwrap_or_default().to_string();
        assert!(
            id.len() == 24 && id.chars().all(|c| c.is_ascii_hexdigit()),
            "no action id on the stop's last line: {}",
            self.stderr
        );
        id
    }
}

/// One machine: a home with the gate installed, a project, and a Strata store.
struct Machine {
    _root: TempDir,
    home: PathBuf,
    project: PathBuf,
    data: PathBuf,
}

impl Machine {
    fn new() -> Self {
        let root = TempDir::new().expect("temporary machine");
        let home = root.path().join("home");
        let project = home.join("shop");
        let data = root.path().join("vestige-data");
        for dir in [&project, &data] {
            std::fs::create_dir_all(dir).expect("create machine folders");
        }
        Self {
            _root: root,
            home,
            project,
            data,
        }
    }

    /// A command that sees this machine's home and none of the caller's gate settings.
    fn command(&self, program: impl AsRef<std::ffi::OsStr>) -> Command {
        let mut command = Command::new(program);
        command
            .env("HOME", &self.home)
            .env("USERPROFILE", &self.home)
            .env("NO_COLOR", "1")
            .current_dir(&self.project);
        for var in LEAKY_VARS {
            command.env_remove(var);
        }
        command
    }

    fn gate_bin(&self) -> &'static str {
        env!("CARGO_BIN_EXE_vestige")
    }

    /// Configure the native Rust gate (`vestige gate hook --source claude`) on this machine.
    fn install_gate(&self) -> String {
        let op_dir = self.home.join(".operator");
        std::fs::create_dir_all(&op_dir).expect("create .operator");
        let mode_path = op_dir.join("mode");
        std::fs::write(&mode_path, "enforce\n").expect("write mode");
        let claude_dir = self.home.join(".claude");
        std::fs::create_dir_all(&claude_dir).expect("create .claude");
        let cmd = format!("'{}' gate hook --source claude", self.gate_bin());
        let settings = json!({
            "hooks": {
                "PreToolUse": [
                    { "matcher": "*", "hooks": [{ "type": "command", "command": cmd }] }
                ]
            }
        });
        std::fs::write(
            claude_dir.join("settings.json"),
            serde_json::to_string_pretty(&settings).unwrap(),
        )
        .expect("write Claude settings");
        let out = self.gate(&["status"]);
        let stdout = text(&out.stdout);
        assert!(
            out.status.success(),
            "native gate status failed: {stdout}{}",
            text(&out.stderr)
        );
        assert!(
            stdout.contains("vestige-native-rust-gate"),
            "native gate must report its engine id: {stdout}"
        );
        assert!(mode_path.is_file(), "install wrote mode file");
        stdout
    }

    /// The PreToolUse command registered in Claude Code's settings.
    fn hook_command(&self) -> String {
        let settings: Value = serde_json::from_str(
            &std::fs::read_to_string(self.home.join(".claude/settings.json"))
                .expect("install wrote Claude Code settings"),
        )
        .expect("settings are JSON");
        let command = settings["hooks"]["PreToolUse"]
            .as_array()
            .and_then(|groups| groups.last())
            .and_then(|group| group["hooks"][0]["command"].as_str())
            .expect("a PreToolUse command")
            .to_string();
        assert!(command.contains("gate hook --source claude"), "{command}");
        command
    }

    /// An agent's Bash call, sent through the registered hook exactly as Claude Code sends it.
    fn agent_runs(&self, bash: &str, session: &str) -> Verdict {
        let _ = self.hook_command();
        let payload = json!({
            "hook_event_name": "PreToolUse",
            "tool_name": "Bash",
            "tool_input": { "command": bash },
            "cwd": self.project,
            "session_id": session,
        });
        let mut child = self
            .command(self.gate_bin())
            .args(["gate", "hook", "--source", "claude"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("run the native gate hook");
        child
            .stdin
            .take()
            .expect("hook stdin")
            .write_all(payload.to_string().as_bytes())
            .expect("send the payload");
        let out = child.wait_with_output().expect("hook finished");
        Verdict {
            code: out.status.code(),
            stderr: text(&out.stderr),
        }
    }

    /// The native Rust gate's own command line (`vestige gate <args>`).
    fn gate(&self, args: &[&str]) -> Output {
        self.command(self.gate_bin())
            .arg("gate")
            .args(args)
            .output()
            .expect("run the native gate")
    }

    /// Every receipt the gate wrote, oldest first.
    fn receipts(&self) -> Vec<Value> {
        let dir = self.home.join(".operator/receipts");
        let mut days: Vec<PathBuf> = std::fs::read_dir(&dir)
            .expect("the gate's receipts folder")
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|path| path.extension().is_some_and(|ext| ext == "jsonl"))
            .collect();
        days.sort();
        days.iter()
            .flat_map(|day| {
                std::fs::read_to_string(day)
                    .expect("read a day of receipts")
                    .lines()
                    .map(|line| serde_json::from_str::<Value>(line).expect("a receipt is JSON"))
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// An agent's Vestige server: this machine's store, and the gate's receipts under its home.
    fn server(&self) -> Agent {
        Agent::spawn(&self.data, &self.home)
    }

    /// The owner grants ALLOW ONCE for `action` from a terminal.
    fn owner_allows_once(&self, action: &str) -> Output {
        self.command("python3")
            .args(["-c", OWNER_AT_A_TERMINAL])
            .arg(self.gate_bin())
            .arg(action)
            .output()
            .expect("run approve in a pseudo-terminal")
    }

    fn vestige(&self, args: &[&str]) -> Output {
        self.command(env!("CARGO_BIN_EXE_vestige"))
            .args(args)
            .env_remove("VESTIGE_DATA_DIR")
            .output()
            .expect("run vestige")
    }
}
