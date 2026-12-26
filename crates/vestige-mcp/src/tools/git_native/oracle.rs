use super::*;

// ============================================================================
// 4. OS-SANDBOXED `Vec<String>` ARGV ORACLE RUNNER + 4KB HEAD/TAIL RING BUFFER
// ============================================================================

/// Bounded 4KB head + 4KB tail output capture preventing unbounded RAM exhaustion.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RingCapture {
    pub(super) head: Vec<u8>,
    pub(super) tail: Vec<u8>,
    pub(super) total_bytes: usize,
    pub(super) truncated: bool,
}

impl RingCapture {
    pub fn push_chunk(&mut self, chunk: &[u8]) {
        self.total_bytes = self.total_bytes.saturating_add(chunk.len());
        if self.truncated {
            self.push_tail(chunk);
        } else {
            let remaining = RING_CAPTURE_HALF_BYTES.saturating_sub(self.head.len());
            if chunk.len() <= remaining {
                self.head.extend_from_slice(chunk);
                return;
            }
            if remaining > 0 {
                self.head
                    .extend_from_slice(chunk.get(..remaining).unwrap_or(&[]));
            }
            self.truncated = true;
            let overflow = chunk.get(remaining..).unwrap_or(&[]);
            self.push_tail(overflow);
        }
    }

    pub(super) fn push_tail(&mut self, bytes: &[u8]) {
        if bytes.len() >= RING_CAPTURE_HALF_BYTES {
            self.tail.clear();
            let start = bytes.len() - RING_CAPTURE_HALF_BYTES;
            self.tail
                .extend_from_slice(bytes.get(start..).unwrap_or(&[]));
            return;
        }
        self.tail.extend_from_slice(bytes);
        if self.tail.len() > RING_CAPTURE_HALF_BYTES {
            let excess = self.tail.len() - RING_CAPTURE_HALF_BYTES;
            self.tail.drain(..excess);
        }
    }

    #[must_use]
    pub fn render(&self) -> String {
        if !self.truncated {
            return String::from_utf8_lossy(&self.head).into_owned();
        }
        let omitted = self
            .total_bytes
            .saturating_sub(self.head.len().saturating_add(self.tail.len()));
        format!(
            "{}\n... [{} bytes truncated] ...\n{}",
            String::from_utf8_lossy(&self.head),
            omitted,
            String::from_utf8_lossy(&self.tail)
        )
    }

    #[must_use]
    pub const fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    #[must_use]
    pub const fn is_truncated(&self) -> bool {
        self.truncated
    }
}

/// Strictly tokenize an oracle command into `Vec<String>` argv WITHOUT invoking a shell.
/// Refuses all shell metacharacters (`|`, `;`, `&`, `` ` ``, `$(`, `>`, `<`, `\n`, `\r`)
/// so shell injection is structurally impossible.
pub fn parse_oracle_argv(oracle_cmd: &str) -> Result<Vec<String>, String> {
    let trimmed = oracle_cmd.trim();
    if trimmed.is_empty() {
        return Err("oracle_cmd must not be empty".to_string());
    }
    let mut argv: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut chars = trimmed.chars().peekable();

    while let Some(c) = chars.next() {
        if in_single {
            if c == '\'' {
                in_single = false;
            } else {
                current.push(c);
            }
            continue;
        }
        if in_double {
            match c {
                '"' => in_double = false,
                '\\' => {
                    if let Some(next) = chars.next() {
                        current.push(next);
                    }
                }
                '$' | '`' => {
                    return Err(
                        "shell expansion (`$` / `` ` ``) is forbidden in sandboxed oracle argv; pass explicit oracle_argv".to_string(),
                    );
                }
                other => current.push(other),
            }
            continue;
        }
        match c {
            '\'' => in_single = true,
            '"' => in_double = true,
            '|' | ';' | '&' | '`' | '>' | '<' | '\n' | '\r' => {
                return Err(format!(
                    "shell metacharacter `{c}` is forbidden in sandboxed oracle execution; pass a direct executable + arguments"
                ));
            }
            '$' if chars.peek() == Some(&'(') => {
                return Err(
                    "command substitution `$(...)` is forbidden in sandboxed oracle execution"
                        .to_string(),
                );
            }
            ch if ch.is_ascii_whitespace() => {
                if !current.is_empty() {
                    argv.push(std::mem::take(&mut current));
                }
            }
            other => current.push(other),
        }
    }
    if in_single || in_double {
        return Err("unterminated quote in oracle command".to_string());
    }
    if !current.is_empty() {
        argv.push(current);
    }
    if argv.is_empty() {
        return Err("oracle argv must contain an executable".to_string());
    }
    Ok(argv)
}

/// Output of one sandboxed oracle invocation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OracleRunResult {
    pub passed: bool,
    pub exit_code: Option<i32>,
    pub timed_out: bool,
    pub elapsed_ms: u64,
    pub stdout_excerpt: String,
    pub stderr_excerpt: String,
    pub stdout_truncated: bool,
    pub stderr_truncated: bool,
}

/// Execute `argv` directly (NO `cmd /C` or `sh -c`) inside `worktree` with:
/// - Operator `native_gate` pre-check,
/// - `env_clear()` + strict allowlist (zero leaked secrets),
/// - `process-wrap` (`JobObject` on Windows / `ProcessGroup` on Unix) for atomic process-tree kill,
/// - bounded 4KB head + 4KB tail stdout/stderr ring capture,
/// - strict `min(per_run_timeout, global_deadline)` timeout enforcement.
pub fn run_sandboxed_oracle(
    worktree: &Path,
    argv: &[String],
    per_run_timeout: Duration,
    global_deadline: Instant,
) -> Result<OracleRunResult, String> {
    let Some(program) = argv.first() else {
        return Err("oracle argv must not be empty".to_string());
    };
    let joined_for_gate = argv.join(" ");
    let gate_verdict = crate::native_gate::evaluate_gate_request(vestige_core::GuardEvalRequest {
        event: "PreToolUse".into(),
        runtime: "vestige-mcp-ablate".into(),
        tool_name: "Bash".into(),
        command: Some(joined_for_gate),
        cwd: Some(worktree.display().to_string()),
        authority: vestige_core::GuardAuthority::Agent,
        ..Default::default()
    });
    if gate_verdict.decision != vestige_core::GuardDecision::Allow {
        let rule = gate_verdict.rule_id.unwrap_or_else(|| "OPERATOR".into());
        return Err(format!(
            "oracle blocked by Operator gate ({rule}): {}",
            gate_verdict.reason
        ));
    }

    let now = Instant::now();
    if now >= global_deadline {
        return Err("global ablation time budget (60s) exhausted".to_string());
    }
    let effective_timeout = per_run_timeout
        .min(Duration::from_secs(MAX_ORACLE_TIMEOUT_SECS))
        .min(global_deadline.saturating_duration_since(now));

    let mut wrap = process_wrap::std::CommandWrap::with_new(program, |cmd| {
        if let Some(rest) = argv.get(1..) {
            cmd.args(rest);
        }
        cmd.current_dir(worktree)
            .env_clear()
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        for &key in ORACLE_ENV_ALLOWLIST {
            if let Ok(val) = std::env::var(key) {
                cmd.env(key, val);
            }
        }
    });

    #[cfg(windows)]
    {
        wrap.wrap(process_wrap::std::JobObject);
    }
    #[cfg(unix)]
    {
        wrap.wrap(process_wrap::std::ProcessGroup::leader());
    }

    let started = Instant::now();
    let mut child = wrap
        .spawn()
        .map_err(|e| format!("failed to spawn sandboxed oracle '{program}': {e}"))?;

    let stdout_handle = child.stdout().take().map(|mut pipe| {
        std::thread::spawn(move || {
            let mut cap = RingCapture::default();
            let mut buf = [0u8; 1_024];
            loop {
                match pipe.read(&mut buf) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => cap.push_chunk(buf.get(..n).unwrap_or(&[])),
                }
            }
            cap
        })
    });
    let stderr_handle = child.stderr().take().map(|mut pipe| {
        std::thread::spawn(move || {
            let mut cap = RingCapture::default();
            let mut buf = [0u8; 1_024];
            loop {
                match pipe.read(&mut buf) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => cap.push_chunk(buf.get(..n).unwrap_or(&[])),
                }
            }
            cap
        })
    });

    let deadline = started + effective_timeout;
    let mut timed_out = false;
    let mut exit_code: Option<i32> = None;

    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                exit_code = status.code();
                break;
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    timed_out = true;
                    let _ = child.kill();
                    let _ = child.wait();
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            Err(e) => {
                let _ = child.kill();
                return Err(format!(
                    "failed waiting on sandboxed oracle '{program}': {e}"
                ));
            }
        }
    }

    let stdout_cap = stdout_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    let stderr_cap = stderr_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();

    Ok(OracleRunResult {
        passed: !timed_out && exit_code == Some(0),
        exit_code,
        timed_out,
        elapsed_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
        stdout_excerpt: stdout_cap.render(),
        stderr_excerpt: stderr_cap.render(),
        stdout_truncated: stdout_cap.is_truncated(),
        stderr_truncated: stderr_cap.is_truncated(),
    })
}
