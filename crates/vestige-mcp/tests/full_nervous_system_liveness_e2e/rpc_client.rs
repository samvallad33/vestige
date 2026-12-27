use super::*;

pub(super) struct StdioMcpClient {
    pub(super) child: Child,
    pub(super) stdin: Option<ChildStdin>,
    pub(super) stdout: Receiver<String>,
    pub(super) stderr_log: Arc<Mutex<String>>,
    pub(super) next_id: u64,
}

impl StdioMcpClient {
    pub(super) fn spawn(bin: &Path, args: &[&str], data_dir: &Path, home: &Path) -> Self {
        let mut cmd = Command::new(bin);
        cmd.args(args)
            .env("HOME", home)
            .env("USERPROFILE", home)
            .env("VESTIGE_DATA_DIR", data_dir)
            .env("VESTIGE_STORES_REGISTRY", home.join(".vestige/stores.json"))
            .env("VESTIGE_DASHBOARD_ENABLED", "false")
            .env("VESTIGE_HTTP_ENABLED", "0")
            .env("VESTIGE_AUTOPILOT_ENABLED", "0")
            .env("NO_COLOR", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = cmd.spawn().expect("spawn stdio MCP process");
        let stdin = child.stdin.take().expect("stdin");
        let raw_stdout = child.stdout.take().expect("stdout");
        let raw_stderr = child.stderr.take().expect("stderr");
        let (tx, stdout) = channel();
        let stderr_log = Arc::new(Mutex::new(String::new()));
        let stderr_buf = Arc::clone(&stderr_log);
        std::thread::spawn(move || {
            for line in BufReader::new(raw_stderr).lines().map_while(Result::ok) {
                if let Ok(mut guard) = stderr_buf.lock()
                    && guard.len() < 16_384
                {
                    guard.push_str(&line);
                    guard.push('\n');
                }
            }
        });
        std::thread::spawn(move || {
            for line in BufReader::new(raw_stdout).lines().map_while(Result::ok) {
                if tx.send(line).is_err() {
                    return;
                }
            }
        });
        Self {
            child,
            stdin: Some(stdin),
            stdout,
            stderr_log,
            next_id: 0,
        }
    }

    pub(super) fn send(&mut self, msg: &Value) {
        let line = serde_json::to_string(msg).expect("serialize JSON-RPC");
        let stdin = self.stdin.as_mut().expect("stdin open");
        writeln!(stdin, "{line}").expect("write JSON-RPC line");
        stdin.flush().expect("flush stdin");
    }

    pub(super) fn call(&mut self, method: &str, params: &Value) -> Value {
        self.next_id += 1;
        let id = self.next_id;
        self.send(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        }));
        let deadline = Instant::now() + RPC_TIMEOUT;
        loop {
            let remaining = deadline
                .checked_duration_since(Instant::now())
                .unwrap_or_default();
            assert!(
                !remaining.is_zero(),
                "timed out waiting for JSON-RPC response id={id} method={method}"
            );
            match self.stdout.recv_timeout(remaining) {
                Ok(line) => {
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let Ok(parsed) = serde_json::from_str::<Value>(trimmed) else {
                        continue;
                    };
                    if parsed.get("id").and_then(Value::as_u64) == Some(id) {
                        return parsed;
                    }
                }
                Err(RecvTimeoutError::Timeout) => {
                    let err_txt = self.stderr_log.lock().map_or_default(|g| g.clone());
                    panic!(
                        "timed out waiting for JSON-RPC response id={id} method={method}; stderr={err_txt}"
                    );
                }
                Err(RecvTimeoutError::Disconnected) => {
                    let err_txt = self.stderr_log.lock().map_or_default(|g| g.clone());
                    panic!(
                        "stdout disconnected before JSON-RPC response id={id} method={method}; stderr={err_txt}"
                    );
                }
            }
        }
    }

    pub(super) fn initialize(&mut self) -> Value {
        let resp = self.call(
            "initialize",
            &json!({
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": { "name": "full-nervous-system-e2e", "version": "7.2.1" }
            }),
        );
        self.send(&json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized"
        }));
        resp
    }

    pub(super) fn call_tool(&mut self, name: &str, arguments: &Value) -> Value {
        self.call(
            "tools/call",
            &json!({
                "name": name,
                "arguments": arguments,
            }),
        )
    }
}

impl Drop for StdioMcpClient {
    fn drop(&mut self) {
        self.stdin.take();
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

pub(super) fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

pub(super) fn sibling_bin(name: &str) -> PathBuf {
    let vestige_bin = Path::new(env!("CARGO_BIN_EXE_vestige"));
    let dir = vestige_bin.parent().expect("bin dir");
    let exe_name = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    dir.join(exe_name)
}

pub(super) fn run_cmd(
    bin: &Path,
    args: &[&str],
    stdin_data: Option<&str>,
    envs: &[(&str, &str)],
) -> (i32, String, String) {
    let mut cmd = Command::new(bin);
    cmd.args(args)
        .env("NO_COLOR", "1")
        .stdin(if stdin_data.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (k, v) in envs {
        cmd.env(k, v);
    }
    let mut child = cmd
        .spawn()
        .unwrap_or_else(|e| panic!("spawn {}: {e}", bin.display()));
    if let Some(input) = stdin_data {
        let mut stdin = child.stdin.take().expect("stdin");
        stdin.write_all(input.as_bytes()).expect("write stdin");
    }
    let out = child.wait_with_output().expect("wait output");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}
