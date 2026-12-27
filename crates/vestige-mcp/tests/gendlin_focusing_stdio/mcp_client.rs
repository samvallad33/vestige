use super::*;

pub(super) struct McpServer {
    pub(super) child: Child,
    pub(super) input: ChildStdin,
    pub(super) output: BufReader<ChildStdout>,
    pub(super) seq: u64,
}

impl McpServer {
    pub(super) fn open(data_dir: &Path) -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_vestige-mcp"))
            .arg("--control-plane")
            .args(["--no-http", "--data-dir"])
            .arg(data_dir)
            .env("OPERATOR_HOME", data_dir.join("operator"))
            .env("VESTIGE_DASHBOARD_ENABLED", "false")
            .env("VESTIGE_HTTP_ENABLED", "0")
            .env("VESTIGE_AUTOPILOT_ENABLED", "0")
            .env("VESTIGE_TRACE_ENABLED", "1")
            .env("VESTIGE_BACKFILL_AUTOFIRE", "off")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn vestige-mcp");
        let input = child.stdin.take().expect("stdin");
        let output = BufReader::new(child.stdout.take().expect("stdout"));
        let mut server = Self {
            child,
            input,
            output,
            seq: 0,
        };
        server.rpc(
            "initialize",
            json!({
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": { "name": "gendlin-focusing-test", "version": "1.0" }
            }),
        );
        server
    }

    pub(super) fn rpc(&mut self, method: &str, params: Value) -> Value {
        self.seq += 1;
        writeln!(
            self.input,
            "{}",
            json!({ "jsonrpc": "2.0", "id": self.seq, "method": method, "params": params })
        )
        .expect("write rpc request");
        self.input.flush().expect("flush rpc request");
        loop {
            let mut line = String::new();
            assert!(
                self.output.read_line(&mut line).expect("read rpc line") > 0,
                "vestige-mcp closed stdout unexpectedly"
            );
            let response: Value = serde_json::from_str(&line).expect("parse rpc json");
            if response["id"] == self.seq {
                assert!(response.get("error").is_none(), "{response}");
                return response["result"].clone();
            }
        }
    }

    pub(super) fn call_tool(&mut self, name: &str, args: Value) -> Value {
        let result = self.rpc("tools/call", json!({ "name": name, "arguments": args }));
        assert_ne!(result["isError"], true, "{name}: {result}");
        result.get("structuredContent").cloned().unwrap_or_else(|| {
            serde_json::from_str(
                result["content"][0]["text"]
                    .as_str()
                    .expect("text fallback content"),
            )
            .expect("parse content json")
        })
    }
}

impl Drop for McpServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
