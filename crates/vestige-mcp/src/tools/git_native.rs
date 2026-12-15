//! Pure-Rust Git engine (`gix`), RFC C-path unquoting, pure-Rust `patch-id --stable`,
//! OS-sandboxed `Vec<String>` argv oracle runner (`process-wrap` `JobObject`/`ProcessGroup`
//! with `env_clear()` and 4KB head/tail ring capture), pure in-memory hunk patching, and
//! two-stage deterministic `ddmin` + `ProbDD` counterfactual minimizer (Phase P3 / Module 3A).

use std::collections::BTreeMap;
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

/// Default per-oracle-invocation wall-clock timeout (15s; configurable up to 30s).
pub const DEFAULT_ORACLE_TIMEOUT_SECS: u64 = 15;
/// Hard ceiling for per-oracle-invocation wall-clock timeout (30s).
pub const MAX_ORACLE_TIMEOUT_SECS: u64 = 30;
/// Hard global wall-clock budget for an entire `ablate` run (60s).
pub const GLOBAL_ABLATE_BUDGET_SECS: u64 = 60;
/// Bounded ring-buffer head/tail capture size (4 KiB each).
pub const RING_CAPTURE_HALF_BYTES: usize = 4_096;

/// Strict environment variable allowlist preserved after `env_clear()` when executing
/// sandboxed ablation oracles (never leaks API keys, tokens, or SSH agent sockets).
const ORACLE_ENV_ALLOWLIST: &[&str] = &[
    "PATH",
    "HOME",
    "USERPROFILE",
    "TEMP",
    "TMP",
    "TMPDIR",
    "SystemRoot",
    "WINDIR",
    "PATHEXT",
    "CARGO_HOME",
    "RUSTUP_HOME",
    "CARGO_TARGET_DIR",
    "LANG",
    "LC_ALL",
];

/// Canonicalize a repository path without Windows `\\?\` UNC prefixes via `dunce`.
pub fn canonical_repo_path(path: &Path) -> Result<PathBuf, String> {
    dunce::canonicalize(path)
        .map_err(|e| format!("cannot canonicalize repository path {}: {e}", path.display()))
}

// ============================================================================
// 1. COMPLETE GIT C-QUOTED PATH UNESCAPER
// ============================================================================

/// Unquote a Git C-escaped filename (handles surrounding `"..."`, octal UTF-8 byte
/// sequences like `\303\251` -> `é`, and standard C escapes `\t`, `\n`, `\r`, `\\`, `\"`).
#[must_use]
pub fn unquote_git_c_path(raw: &str) -> String {
    let trimmed = raw.trim();
    let Some(inner) = trimmed
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
    else {
        return trimmed.to_string();
    };
    let bytes = inner.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0usize;

    while i < bytes.len() {
        let Some(&b) = bytes.get(i) else {
            break;
        };
        if b != b'\\' {
            out.push(b);
            i += 1;
            continue;
        }
        let Some(&esc) = bytes.get(i + 1) else {
            out.push(b'\\');
            break;
        };
        match esc {
            b'a' => {
                out.push(0x07);
                i += 2;
            }
            b'b' => {
                out.push(0x08);
                i += 2;
            }
            b't' => {
                out.push(b'\t');
                i += 2;
            }
            b'n' => {
                out.push(b'\n');
                i += 2;
            }
            b'v' => {
                out.push(0x0B);
                i += 2;
            }
            b'f' => {
                out.push(0x0C);
                i += 2;
            }
            b'r' => {
                out.push(b'\r');
                i += 2;
            }
            b'"' => {
                out.push(b'"');
                i += 2;
            }
            b'\\' => {
                out.push(b'\\');
                i += 2;
            }
            b'0'..=b'3' => {
                if let (Some(&d1), Some(&d2)) = (bytes.get(i + 2), bytes.get(i + 3))
                    && (b'0'..=b'7').contains(&d1)
                    && (b'0'..=b'7').contains(&d2)
                {
                    let val = ((esc - b'0') << 6) | ((d1 - b'0') << 3) | (d2 - b'0');
                    out.push(val);
                    i += 4;
                } else {
                    out.push(esc);
                    i += 2;
                }
            }
            other => {
                out.push(other);
                i += 2;
            }
        }
    }

    String::from_utf8_lossy(&out).into_owned()
}

// ============================================================================
// 2. PURE-RUST ORDER-INDEPENDENT `git patch-id --stable`
// ============================================================================

/// Compute an order-independent stable patch ID for a unified diff in pure Rust
/// (zero `git patch-id` subprocess!).
///
/// Mirrors `git patch-id --stable` semantics:
/// - Strips volatile commit headers, `index ...`, line-number `@@ ... @@` ranges,
///   and ASCII whitespace inside diff lines so line-shift or whitespace changes keep
///   the same fingerprint.
/// - Hashes each file's canonical diff body separately and combines per-file digests
///   via wrapping little-endian 256-bit addition (strictly commutative & associative,
///   so file reordering yields the exact same stable patch ID!).
#[must_use]
pub fn stable_patch_id_native(diff_text: &str) -> Option<String> {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    if diff_text.trim().is_empty() {
        return None;
    }

    let mut file_digests: Vec<[u8; 32]> = Vec::new();
    let mut cur_hasher = blake3::Hasher::new();
    let mut cur_has_body = false;

    let flush_file = |hasher: &mut blake3::Hasher, has_body: &mut bool, out: &mut Vec<[u8; 32]>| {
        if *has_body {
            let digest = *hasher.finalize().as_bytes();
            out.push(digest);
            *hasher = blake3::Hasher::new();
            *has_body = false;
        }
    };

    for raw_line in diff_text.lines() {
        let line = raw_line.trim_end_matches('\r');
        if line.starts_with("diff --git ") {
            flush_file(&mut cur_hasher, &mut cur_has_body, &mut file_digests);
            cur_hasher.update(b"vestige:patch-id:v1\0");
            for b in line.bytes().filter(|b| !b.is_ascii_whitespace()) {
                cur_hasher.update(&[b]);
            }
            cur_hasher.update(b"\n");
            continue;
        }
        // Skip volatile headers (`index`, `old mode`, `new mode`, `@@ ... @@`).
        if line.starts_with("index ")
            || line.starts_with("@@ ")
            || line.starts_with("--- ")
            || line.starts_with("+++ ")
            || line.starts_with("old mode ")
            || line.starts_with("new mode ")
            || line.starts_with("similarity index ")
            || line.starts_with("deleted file mode ")
            || line.starts_with("new file mode ")
        {
            continue;
        }
        if line.starts_with('+') || line.starts_with('-') || line.starts_with(' ') {
            // Strip ASCII whitespace inside hunk lines (exact `git patch-id` invariant).
            let stripped: Vec<u8> = line
                .bytes()
                .filter(|b| !b.is_ascii_whitespace())
                .collect();
            if stripped.len() > 1 {
                cur_hasher.update(&stripped);
                cur_hasher.update(b"\n");
                cur_has_body = true;
            }
        }
    }
    flush_file(&mut cur_hasher, &mut cur_has_body, &mut file_digests);

    if file_digests.is_empty() {
        return None;
    }

    // Commutative wrapping addition over 4 x u64 lanes (exact order-independent combiner).
    let mut acc = [0u64; 4];
    for digest in &file_digests {
        let (chunks, _) = digest.as_chunks::<8>();
        for (lane, chunk) in acc.iter_mut().zip(chunks) {
            *lane = lane.wrapping_add(u64::from_le_bytes(*chunk));
        }
    }
    let mut combined = [0u8; 32];
    for (i, lane) in acc.iter().enumerate() {
        if let Some(slot) = combined.get_mut(i * 8..(i + 1) * 8) {
            slot.copy_from_slice(&lane.to_le_bytes());
        }
    }
    // Emit 40-char lowercase hex prefix (matching git patch-id digest width).
    let mut hex = String::with_capacity(40);
    for &b in combined.get(..20).unwrap_or(&[]) {
        hex.push(char::from(
            HEX.get(usize::from(b >> 4)).copied().unwrap_or(b'0'),
        ));
        hex.push(char::from(
            HEX.get(usize::from(b & 0x0F)).copied().unwrap_or(b'0'),
        ));
    }
    Some(hex)
}

// ============================================================================
// 3. PURE-RUST `gix` IN-PROCESS BLAME WITH EXPLICIT-EXIT-CODE FALLBACK
// ============================================================================

/// Aggregated blame summary for one commit touching the target line range.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeBlameCommit {
    pub sha: String,
    pub author: String,
    pub lines_blamed: usize,
    /// `"gix"` when served in-process via pure-Rust gitoxide, `"git-fallback"` if
    /// repository uses an unsupported format (e.g. SHA-256 / reftable).
    pub engine: String,
}

/// Blame `rel_path` (optional 1-based inclusive `[start_line, end_line]`) at `rev_spec`
/// using pure-Rust `gix` in-process first, falling back to `git blame --porcelain`
/// with explicit `ExitStatus::code()` checking only if `gix` cannot open/blame the repo.
pub fn blame_lines_native(
    repo_root: &Path,
    rev_spec: &str,
    rel_path: &str,
    start_line: Option<u32>,
    end_line: Option<u32>,
) -> Result<Vec<NativeBlameCommit>, String> {
    let clean_root = canonical_repo_path(repo_root)?;
    let norm_path = unquote_git_c_path(rel_path).replace('\\', "/");
    let clean_rel = norm_path.strip_prefix("./").unwrap_or(&norm_path);

    if let Ok(result) = blame_via_gix(&clean_root, rev_spec, clean_rel, start_line, end_line) {
        return Ok(result);
    }

    blame_via_git_fallback(&clean_root, rev_spec, clean_rel, start_line, end_line)
}

fn blame_via_gix(
    repo_root: &Path,
    rev_spec: &str,
    rel_path: &str,
    start_line: Option<u32>,
    end_line: Option<u32>,
) -> Result<Vec<NativeBlameCommit>, String> {
    let repo = gix::open(repo_root).map_err(|e| format!("gix open failed: {e}"))?;
    let spec = repo
        .rev_parse_single(rev_spec)
        .map_err(|e| format!("gix rev_parse failed: {e}"))?;
    let commit = spec
        .object()
        .map_err(|e| format!("gix object lookup failed: {e}"))?
        .peel_to_commit()
        .map_err(|e| format!("gix peel_to_commit failed: {e}"))?;
    let commit_id = commit.id;

    let ranges = match (start_line, end_line) {
        (Some(s), Some(e)) if s >= 1 && e >= s => {
            gix::blame::BlameRanges::from_one_based_inclusive_range(s..=e)
                .map_err(|err| format!("invalid blame range: {err}"))?
        }
        (Some(s), None) if s >= 1 => {
            gix::blame::BlameRanges::from_one_based_inclusive_range(s..=s)
                .map_err(|err| format!("invalid blame range: {err}"))?
        }
        _ => gix::blame::BlameRanges::default(),
    };
    let opts = gix::repository::blame_file::Options {
        ranges,
        ..Default::default()
    };

    let outcome = repo
        .blame_file(rel_path.into(), commit_id, opts)
        .map_err(|e| format!("gix blame_file failed: {e}"))?;

    let mut counts: BTreeMap<String, (String, usize)> = BTreeMap::new();
    for entry in &outcome.entries {
        let sha = entry.commit_id.to_hex().to_string();
        let line_count = usize::try_from(entry.len.get()).unwrap_or(1);
        let author = if let Some((existing_author, _)) = counts.get(&sha) {
            existing_author.clone()
        } else {
            repo.find_commit(entry.commit_id)
                .ok()
                .and_then(|c| c.author().ok().map(|sig| sig.name.to_string()))
                .unwrap_or_default()
        };
        let slot = counts.entry(sha).or_insert((author, 0));
        slot.1 = slot.1.saturating_add(line_count);
    }

    let mut out: Vec<NativeBlameCommit> = counts
        .into_iter()
        .map(|(sha, (author, lines_blamed))| NativeBlameCommit {
            sha,
            author,
            lines_blamed,
            engine: "gix".to_string(),
        })
        .collect();
    out.sort_by(|a, b| {
        b.lines_blamed
            .cmp(&a.lines_blamed)
            .then_with(|| a.sha.cmp(&b.sha))
    });
    Ok(out)
}

fn blame_via_git_fallback(
    repo_root: &Path,
    rev_spec: &str,
    rel_path: &str,
    start_line: Option<u32>,
    end_line: Option<u32>,
) -> Result<Vec<NativeBlameCommit>, String> {
    let mut cmd = Command::new("git");
    cmd.arg("-C")
        .arg(repo_root)
        .args(["-c", "core.fsmonitor=false", "-c", "color.ui=false"])
        .args(["blame", "--porcelain"]);
    if let Some(s) = start_line {
        let e = end_line.unwrap_or(s).max(s);
        cmd.args(["-L", &format!("{s},{e}")]);
    }
    cmd.arg(rev_spec).arg("--").arg(rel_path);
    cmd.stdin(Stdio::null());

    let output = cmd
        .output()
        .map_err(|e| format!("git blame fallback spawn failed: {e}"))?;
    match output.status.code() {
        Some(0) => {}
        Some(code) => {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(format!(
                "git blame fallback exited with code {code}: {}",
                stderr.trim()
            ));
        }
        None => {
            return Err("git blame fallback terminated by signal".to_string());
        }
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut counts: BTreeMap<String, (String, usize)> = BTreeMap::new();
    let mut cur_sha: Option<String> = None;

    for line in stdout.lines() {
        if let Some(first) = line.split_whitespace().next()
            && first.len() >= 40
            && first.bytes().all(|b| b.is_ascii_hexdigit())
            && !first.bytes().all(|b| b == b'0')
        {
            cur_sha = Some(first.to_ascii_lowercase());
            let entry = counts
                .entry(first.to_ascii_lowercase())
                .or_insert_with(|| (String::new(), 0));
            entry.1 = entry.1.saturating_add(1);
        } else if let Some(author) = line.strip_prefix("author ")
            && let Some(sha) = cur_sha.as_ref()
            && let Some(entry) = counts.get_mut(sha)
            && entry.0.is_empty()
        {
            entry.0 = author.trim().to_string();
        }
    }

    let mut out: Vec<NativeBlameCommit> = counts
        .into_iter()
        .map(|(sha, (author, lines_blamed))| NativeBlameCommit {
            sha,
            author,
            lines_blamed,
            engine: "git-fallback".to_string(),
        })
        .collect();
    out.sort_by(|a, b| {
        b.lines_blamed
            .cmp(&a.lines_blamed)
            .then_with(|| a.sha.cmp(&b.sha))
    });
    Ok(out)
}

// ============================================================================
// 4. OS-SANDBOXED `Vec<String>` ARGV ORACLE RUNNER + 4KB HEAD/TAIL RING BUFFER
// ============================================================================

/// Bounded 4KB head + 4KB tail output capture preventing unbounded RAM exhaustion.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RingCapture {
    head: Vec<u8>,
    tail: Vec<u8>,
    total_bytes: usize,
    truncated: bool,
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

    fn push_tail(&mut self, bytes: &[u8]) {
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
                return Err(format!("failed waiting on sandboxed oracle '{program}': {e}"));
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

// ============================================================================
// 5. PURE IN-MEMORY BYTE-SLICE HUNK PATCHING (ZERO `git apply` SUBPROCESS)
// ============================================================================

/// Parsed unified diff hunk ready for pure in-memory forward or reverse patching.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedHunk {
    pub old_start: usize,
    pub old_count: usize,
    pub new_start: usize,
    pub new_count: usize,
    pub lines: Vec<HunkLine>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HunkLine {
    Context(String),
    Added(String),
    Removed(String),
}

/// Parse a unified diff patch string into structured hunks.
pub fn parse_unified_hunks(patch: &str) -> Result<Vec<ParsedHunk>, String> {
    let mut out = Vec::new();
    let mut cur: Option<ParsedHunk> = None;

    for raw in patch.lines() {
        let line = raw.strip_suffix('\r').unwrap_or(raw);
        if let Some(rest) = line.strip_prefix("@@ ") {
            if let Some(h) = cur.take() {
                out.push(h);
            }
            let header_body = rest
                .split_once(" @@")
                .map_or(rest, |(head, _)| head)
                .trim();
            let mut parts = header_body.split_whitespace();
            let old_spec = parts
                .next()
                .and_then(|s| s.strip_prefix('-'))
                .ok_or_else(|| format!("malformed hunk header: {line}"))?;
            let new_spec = parts
                .next()
                .and_then(|s| s.strip_prefix('+'))
                .ok_or_else(|| format!("malformed hunk header: {line}"))?;
            let (old_start, old_count) = parse_range_spec(old_spec)?;
            let (new_start, new_count) = parse_range_spec(new_spec)?;
            cur = Some(ParsedHunk {
                old_start,
                old_count,
                new_start,
                new_count,
                lines: Vec::new(),
            });
            continue;
        }
        if let Some(hunk) = cur.as_mut() {
            if let Some(body) = line.strip_prefix(' ') {
                hunk.lines.push(HunkLine::Context(body.to_string()));
            } else if let Some(body) = line.strip_prefix('+') {
                hunk.lines.push(HunkLine::Added(body.to_string()));
            } else if let Some(body) = line.strip_prefix('-') {
                hunk.lines.push(HunkLine::Removed(body.to_string()));
            } else if line.starts_with("\\ No newline at end of file") {
                // Ignore trailing-newline marker cleanly.
            }
        }
    }
    if let Some(h) = cur {
        out.push(h);
    }
    Ok(out)
}

fn parse_range_spec(spec: &str) -> Result<(usize, usize), String> {
    match spec.split_once(',') {
        Some((s, c)) => Ok((
            s.parse::<usize>()
                .map_err(|_| format!("invalid hunk start '{s}'"))?,
            c.parse::<usize>()
                .map_err(|_| format!("invalid hunk count '{c}'"))?,
        )),
        None => Ok((
            spec.parse::<usize>()
                .map_err(|_| format!("invalid hunk start '{spec}'"))?,
            1,
        )),
    }
}

/// Apply one or more unified hunks purely in memory (forward when `reverse == false`,
/// reverse when `reverse == true`), returning the patched UTF-8 text without spawning `git apply`.
pub fn apply_hunks_in_memory(
    content: &str,
    hunks: &[ParsedHunk],
    reverse: bool,
) -> Result<String, String> {
    let had_trailing_nl = content.ends_with('\n');
    let src_lines: Vec<String> = content.lines().map(str::to_string).collect();
    let mut out: Vec<String> = Vec::with_capacity(src_lines.len());
    let mut cursor: usize = 0;

    let mut ordered: Vec<&ParsedHunk> = hunks.iter().collect();
    ordered.sort_by_key(|h| if reverse { h.new_start } else { h.old_start });

    for hunk in ordered {
        let target_start_1based = if reverse {
            hunk.new_start
        } else {
            hunk.old_start
        };
        let start_idx = target_start_1based.saturating_sub(1);
        if start_idx < cursor || start_idx > src_lines.len() {
            return Err(format!(
                "hunk start line {} out of bounds (cursor={cursor}, total={})",
                target_start_1based,
                src_lines.len()
            ));
        }
        if let Some(prefix) = src_lines.get(cursor..start_idx) {
            out.extend_from_slice(prefix);
        }
        let mut src_pos = start_idx;

        for hl in &hunk.lines {
            match (hl, reverse) {
                (HunkLine::Context(expected), _) => {
                    let actual = src_lines
                        .get(src_pos)
                        .ok_or_else(|| "context line past EOF during in-memory patch".to_string())?;
                    if actual != expected {
                        return Err(format!(
                            "context mismatch at line {}: expected {expected:?}, got {actual:?}",
                            src_pos + 1
                        ));
                    }
                    out.push(actual.clone());
                    src_pos += 1;
                }
                (HunkLine::Removed(expected), false) | (HunkLine::Added(expected), true) => {
                    let actual = src_lines
                        .get(src_pos)
                        .ok_or_else(|| "removed line past EOF during in-memory patch".to_string())?;
                    if actual != expected {
                        return Err(format!(
                            "line mismatch at line {}: expected {expected:?}, got {actual:?}",
                            src_pos + 1
                        ));
                    }
                    src_pos += 1;
                }
                (HunkLine::Added(inserted), false) | (HunkLine::Removed(inserted), true) => {
                    out.push(inserted.clone());
                }
            }
        }
        cursor = src_pos;
    }

    if let Some(tail) = src_lines.get(cursor..) {
        out.extend_from_slice(tail);
    }

    let mut rendered = out.join("\n");
    if had_trailing_nl && !rendered.is_empty() {
        rendered.push('\n');
    }
    Ok(rendered)
}

// ============================================================================
// 6. 2-STAGE DETERMINISTIC `ddmin` + `ProbDD` COUNTERFACTUAL MINIMIZER
// ============================================================================

/// Result of 2-stage deterministic `ddmin` + `ProbDD` minimization.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MinimizedSubset {
    /// 1-minimal subset of hunk indices whose presence causes the oracle to pass (fix property).
    pub minimal_indices: Vec<usize>,
    pub oracle_calls: usize,
    pub stage_used: String,
}

/// Two-stage deterministic counterfactual minimizer:
/// - `oracle(subset)` returns `Ok(true)` iff applying ONLY `subset` satisfies the target
///   property (e.g., fixes the failing test).
/// - Stage 1 (ProbDD — Wang et al. ESEC/FSE 2021 in deterministic Q16.16): assigns uniform
///   initial inclusion probabilities `p_i`, selects the prefix `R` of lowest-probability
///   candidates maximizing expected reduction `|R| * prod_{j in R} (1 - p_j)`, and tests
///   `current \ R`. On pass, deletes `R` in one jump; on fail, applies exact Bayesian
///   posterior update `p_j <- p_j / (1 - prod_{k in R} (1 - p_k))` (pinning singletons to `1.0`).
/// - Stage 2 (memoized `ddmin` check): guarantees strict 1-minimality with zero duplicate probes.
pub fn minimize_causal_hunks_ddmin_probdd<F>(
    hunk_count: usize,
    mut oracle: F,
) -> Result<MinimizedSubset, String>
where
    F: FnMut(&[usize]) -> Result<bool, String>,
{
    const Q16_ONE: u64 = 65_536;
    if hunk_count == 0 {
        return Ok(MinimizedSubset {
            minimal_indices: Vec::new(),
            oracle_calls: 0,
            stage_used: "empty".to_string(),
        });
    }

    let mut current: Vec<usize> = (0..hunk_count).collect();
    let mut memo: BTreeMap<Vec<usize>, bool> = BTreeMap::new();
    let mut calls: usize = 0;

    let mut probe = |subset: &[usize]| -> Result<bool, String> {
        let key = subset.to_vec();
        if let Some(&cached) = memo.get(&key) {
            return Ok(cached);
        }
        calls += 1;
        let res = oracle(&key)?;
        memo.insert(key, res);
        Ok(res)
    };

    // Stage 1: Deterministic Q16.16 ProbDD batch gain maximization (`p0 = 0.10 = 6554 / 65536`).
    let mut probs: BTreeMap<usize, u64> = current.iter().map(|&idx| (idx, 6_554u64)).collect();

    while current.len() >= 2 {
        let mut removable: Vec<(u64, usize)> = current
            .iter()
            .copied()
            .filter_map(|id| {
                let p = probs.get(&id).copied().unwrap_or(Q16_ONE);
                (p < Q16_ONE).then_some((p, id))
            })
            .collect();
        if removable.is_empty() {
            break;
        }
        removable.sort_unstable();

        // Pick prefix length `k` (1..=removable.len() - keep_at_least_1) maximizing
        // `gain(k) = k * prod_{j=0..k} (1 - p_j)` in deterministic Q16.16.
        let max_k = removable.len().min(current.len().saturating_sub(1));
        if max_k == 0 {
            break;
        }
        let mut best_k = 1usize;
        let mut best_gain: u128 = 0;
        let mut best_prod_q16: u64 = Q16_ONE;
        let mut running_prod_q16: u64 = Q16_ONE;

        for (i, &(p_q16, _)) in removable.iter().take(max_k).enumerate() {
            let one_minus_p = Q16_ONE.saturating_sub(p_q16);
            running_prod_q16 = u64::try_from(
                (u128::from(running_prod_q16) * u128::from(one_minus_p)) >> 16,
            )
            .unwrap_or(0);
            let k = i + 1;
            let gain = (k as u128).saturating_mul(u128::from(running_prod_q16));
            if gain > best_gain {
                best_gain = gain;
                best_k = k;
                best_prod_q16 = running_prod_q16;
            }
        }

        let remove_ids: Vec<usize> = removable
            .iter()
            .take(best_k)
            .map(|&(_, id)| id)
            .collect();
        let candidate: Vec<usize> = current
            .iter()
            .copied()
            .filter(|id| !remove_ids.contains(id))
            .collect();

        if probe(&candidate)? {
            current = candidate;
            for id in remove_ids {
                probs.remove(&id);
            }
        } else if remove_ids.len() == 1 {
            // Single element removal failed -> proven essential in current subset!
            if let Some(&only) = remove_ids.first() {
                probs.insert(only, Q16_ONE);
            }
        } else {
            // Exact Bayesian posterior update: `p_j <- min(1, p_j / (1 - prod(1 - p)))`.
            let denom_q16 = Q16_ONE.saturating_sub(best_prod_q16).max(1);
            for id in remove_ids {
                let p_old = probs.get(&id).copied().unwrap_or(Q16_ONE);
                let p_new = u64::try_from(
                    ((u128::from(p_old) << 16) / u128::from(denom_q16))
                        .min(u128::from(Q16_ONE - 1)),
                )
                .unwrap_or(Q16_ONE - 1);
                probs.insert(id, p_new.max(p_old.saturating_add(1)));
            }
        }
    }

    // Stage 2: Memoized 1-minimal ddmin verification (zero redundant calls).
    let mut changed = true;
    while changed && current.len() >= 2 {
        changed = false;
        for pos in 0..current.len() {
            let mut without = Vec::with_capacity(current.len() - 1);
            if let Some(left) = current.get(..pos) {
                without.extend_from_slice(left);
            }
            if let Some(right) = current.get(pos + 1..) {
                without.extend_from_slice(right);
            }
            if probe(&without)? {
                current = without;
                changed = true;
                break;
            }
        }
    }

    current.sort_unstable();
    Ok(MinimizedSubset {
        minimal_indices: current,
        oracle_calls: calls,
        stage_used: "probdd+ddmin".to_string(),
    })
}
