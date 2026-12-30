//! Tier 1 diff-scoped fast linter autofix (<1.5 s hard sync cap).
//! Invokes installed linters strictly in read-only JSON mode, filters fixes to
//! `(applicability == safe)` AND spans overlapping `touched_ranges`, and applies
//! non-overlapping byte-offset replacements in reverse order inside Rust.

use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::Value;

use crate::tier0::line_in_ranges;

pub const TIER1_SYNC_BUDGET_MS: u64 = 1_500;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ByteEdit {
    pub start: usize,
    pub end: usize,
    pub replacement: String,
    pub rule: String,
}

fn line_byte_offsets(source: &str) -> Vec<usize> {
    let mut offsets = vec![0usize];
    for (idx, b) in source.bytes().enumerate() {
        if b == b'\n' {
            offsets.push(idx + 1);
        }
    }
    offsets
}

fn line_col_to_byte(offsets: &[usize], source: &str, line: usize, col: usize) -> Option<usize> {
    let line_start = *offsets.get(line.checked_sub(1)?)?;
    let tail = source.get(line_start..)?;
    for (cur_col, (rel, ch)) in (1usize..).zip(tail.char_indices()) {
        if cur_col >= col || ch == '\n' {
            return Some(line_start + rel);
        }
    }
    Some(source.len())
}

fn run_cmd_with_timeout(
    prog: &str,
    args: &[String],
    cwd: &Path,
    timeout_ms: u64,
) -> Option<Vec<u8>> {
    let mut child = Command::new(prog)
        .args(args)
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?; // SILENT-OK: optional external linter may not be installed on PATH
    let mut stdout = child.stdout.take();
    let stdout_thread = std::thread::spawn(move || {
        use std::io::Read;
        let mut buf = Vec::new();
        if let Some(ref mut s) = stdout {
            let _ = s.read_to_end(&mut buf); // SILENT-OK: capture linter stdout on background reader
        }
        buf
    });
    let deadline = Instant::now() + Duration::from_millis(timeout_ms);
    loop {
        match child.try_wait() {
            Ok(Some(_status)) => {
                // Linters commonly exit 1 when findings exist; JSON is still on stdout.
                let bytes = stdout_thread.join().unwrap_or_default(); // SILENT-OK: reader panic treated as no output
                return Some(bytes);
            }
            Ok(None) if Instant::now() >= deadline => {
                let _ = child.kill(); // SILENT-OK: best-effort kill on Tier 1 sync cap
                let _ = child.wait(); // SILENT-OK: reap killed child
                let _ = stdout_thread.join(); // SILENT-OK: join drained stdout thread
                return None;
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(15)),
            Err(_) => {
                let _ = child.kill(); // SILENT-OK: best-effort kill on wait error
                let _ = stdout_thread.join(); // SILENT-OK: join drained stdout thread
                return None;
            }
        }
    }
}

pub fn apply_reverse_byte_edits(source: &str, mut edits: Vec<ByteEdit>) -> (String, usize) {
    if edits.is_empty() {
        return (source.to_string(), 0);
    }
    edits.sort_by(|a, b| b.start.cmp(&a.start).then_with(|| b.end.cmp(&a.end)));
    let mut out = source.to_string();
    let mut applied = 0usize;
    let mut last_start = out.len();
    for edit in edits {
        if edit.start > edit.end || edit.end > last_start || edit.end > out.len() {
            continue;
        }
        if !out.is_char_boundary(edit.start) || !out.is_char_boundary(edit.end) {
            continue;
        }
        out.replace_range(edit.start..edit.end, &edit.replacement);
        last_start = edit.start;
        applied += 1;
    }
    (out, applied)
}

pub fn collect_ruff_safe_edits(
    repo_root: &Path,
    rel_path: &str,
    source: &str,
    touched_ranges: &[(usize, usize)],
    budget_ms: u64,
) -> Vec<ByteEdit> {
    let args = vec![
        "check".to_string(),
        "--output-format=json".to_string(),
        rel_path.to_string(),
    ];
    let Some(stdout) = run_cmd_with_timeout("ruff", &args, repo_root, budget_ms) else {
        return Vec::new();
    };
    parse_ruff_json_edits(&stdout, source, touched_ranges)
}

pub fn parse_ruff_json_edits(
    json_bytes: &[u8],
    source: &str,
    touched_ranges: &[(usize, usize)],
) -> Vec<ByteEdit> {
    let Ok(items) = serde_json::from_slice::<Vec<Value>>(json_bytes) else {
        return Vec::new();
    };
    let offsets = line_byte_offsets(source);
    let mut out = Vec::new();
    for item in items {
        let Some(fix) = item.get("fix") else {
            continue;
        };
        if fix.get("applicability").and_then(Value::as_str) != Some("safe") {
            continue;
        }
        let rule = item
            .get("code")
            .and_then(Value::as_str)
            .unwrap_or("ruff")
            .to_string();
        let Some(edits) = fix.get("edits").and_then(Value::as_array) else {
            continue;
        };
        for e in edits {
            let s_row = e
                .pointer("/location/row")
                .and_then(Value::as_u64)
                .and_then(|v| usize::try_from(v).ok()) // SILENT-OK: skip out-of-range row on 32-bit
                .unwrap_or(0);
            let s_col = e
                .pointer("/location/column")
                .and_then(Value::as_u64)
                .and_then(|v| usize::try_from(v).ok()) // SILENT-OK: skip out-of-range column on 32-bit
                .unwrap_or(1);
            let e_row = e
                .pointer("/end_location/row")
                .and_then(Value::as_u64)
                .and_then(|v| usize::try_from(v).ok()) // SILENT-OK: fallback to start row
                .unwrap_or(s_row);
            let e_col = e
                .pointer("/end_location/column")
                .and_then(Value::as_u64)
                .and_then(|v| usize::try_from(v).ok()) // SILENT-OK: fallback to start col
                .unwrap_or(s_col);
            if s_row == 0 || !line_in_ranges(s_row, touched_ranges) {
                continue;
            }
            if let (Some(start), Some(end)) = (
                line_col_to_byte(&offsets, source, s_row, s_col),
                line_col_to_byte(&offsets, source, e_row, e_col),
            ) {
                let replacement = e
                    .get("content")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                out.push(ByteEdit {
                    start,
                    end,
                    replacement,
                    rule: rule.clone(),
                });
            }
        }
    }
    out
}

pub fn run_tier1_on_file(
    repo_root: &Path,
    rel_path: &str,
    source: &str,
    touched_ranges: &[(usize, usize)],
) -> (String, usize) {
    let t0 = Instant::now();
    let ext = Path::new(rel_path).extension().and_then(|e| e.to_str());
    let edits = if ext.is_some_and(|e| e.eq_ignore_ascii_case("py")) {
        collect_ruff_safe_edits(
            repo_root,
            rel_path,
            source,
            touched_ranges,
            TIER1_SYNC_BUDGET_MS,
        )
    } else if ext.is_some_and(|e| {
        e.eq_ignore_ascii_case("ts")
            || e.eq_ignore_ascii_case("tsx")
            || e.eq_ignore_ascii_case("js")
            || e.eq_ignore_ascii_case("jsx")
    }) {
        let left = TIER1_SYNC_BUDGET_MS.saturating_sub(
            u64::try_from(t0.elapsed().as_millis()).unwrap_or(TIER1_SYNC_BUDGET_MS),
        );
        if left < 100 {
            return (source.to_string(), 0);
        }
        let args = vec!["-f".to_string(), "json".to_string(), rel_path.to_string()];
        // Read-only probe only for oxlint JSON schema compatibility.
        let _ = run_cmd_with_timeout("oxlint", &args, repo_root, left);
        Vec::new()
    } else {
        Vec::new()
    };
    apply_reverse_byte_edits(source, edits)
}
