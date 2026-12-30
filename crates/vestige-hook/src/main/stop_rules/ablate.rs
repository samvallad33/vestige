use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use chrono::Utc;
use serde_json::{Value, json};

use super::is_write_tool;

fn ablate_session_path(cwd: &str, session_id: &str) -> PathBuf {
    let clean: String = session_id
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .take(64)
        .collect();
    let sid = if clean.is_empty() { "default" } else { &clean };
    Path::new(cwd)
        .join(".vestige")
        .join("ablate")
        .join("sessions")
        .join(format!("{sid}.jsonl"))
}

fn compute_touched_ranges(
    text: &str,
    tool_input: Option<&Value>,
    tool: &str,
) -> Vec<(usize, usize)> {
    let total = text.lines().count().max(1);
    if let Some(inp) = tool_input {
        let new_s = inp
            .get("new_string")
            .or_else(|| inp.get("newText"))
            .or_else(|| inp.get("Replacement"))
            .and_then(Value::as_str);
        if let Some(needle) = new_s
            && !needle.is_empty()
            && let Some(pos) = text.find(needle)
        {
            let start_line = text.get(..pos).map_or(1, |prefix| {
                prefix.lines().count() + usize::from(prefix.ends_with('\n'))
            });
            let span = needle.lines().count().max(1);
            let end_line = start_line.saturating_add(span.saturating_sub(1)).min(total);
            return vec![(start_line.max(1), end_line.max(start_line.max(1)))];
        }
        let lower = tool.to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "edit" | "edit_file" | "replace_file_content" | "str_replace"
        ) {
            return Vec::new();
        }
    }
    vec![(1usize, total)]
}

pub(crate) fn record_ablate_post_tool_use_with_input(
    cwd: &str,
    session_id: &str,
    tool: &str,
    file: &str,
    tool_input: Option<&Value>,
) {
    if cwd.trim().is_empty() || file.trim().is_empty() || !is_write_tool(tool) {
        return;
    }
    let root = Path::new(cwd);
    let full = if Path::new(file).is_absolute() {
        PathBuf::from(file)
    } else {
        root.join(file)
    };
    let Ok(bytes) = fs::read(&full) else {
        return;
    };
    let Ok(text) = std::str::from_utf8(&bytes) else {
        return;
    };
    let touched = compute_touched_ranges(text, tool_input, tool);
    if touched.is_empty() {
        return;
    }
    let rel = full
        .strip_prefix(root)
        .unwrap_or(&full)
        .to_string_lossy()
        .replace('\\', "/");
    let hash = blake3::hash(&bytes).to_hex().to_string();
    let ts_ms = u64::try_from(Utc::now().timestamp_millis().max(0)).unwrap_or(0);
    let entry = json!({
        "path": rel,
        "touched_line_ranges": touched,
        "post_write_blake3": hash,
        "created_symbols": [],
        "timestamp_ms": ts_ms,
    });
    let path = ablate_session_path(cwd, session_id);
    if let Some(parent) = path.parent()
        && fs::create_dir_all(parent).is_err()
    {
        return;
    }
    if let Ok(line) = serde_json::to_string(&entry)
        && let Ok(mut fh) = fs::OpenOptions::new().create(true).append(true).open(&path)
    {
        let _ = writeln!(fh, "{line}"); // SILENT-OK: fail-open non-security ablation attribution ledger
    }
}

pub(crate) fn maybe_run_stop_ablate(
    cwd: &str,
    session_id: &str,
    rt_lower: &str,
    parsed: &Value,
    budget_ms: u64,
) -> Option<Value> {
    if std::env::var("VESTIGE_ABLATE").as_deref() == Ok("0")
        || std::env::var("VESTIGE_ABLATE_DISABLE").as_deref() == Ok("1")
    {
        return None;
    }
    if parsed.get("stop_hook_active").and_then(Value::as_bool) == Some(true)
        || parsed
            .get("loop_count")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            > 0
    {
        return None;
    }
    if let Some(st) = parsed.get("status").and_then(Value::as_str)
        && st != "completed"
    {
        return None;
    }
    if !ablate_session_path(cwd, session_id).is_file() {
        return None;
    }
    let exe_name = if cfg!(windows) {
        "vestige.exe"
    } else {
        "vestige"
    };
    let bin = std::env::current_exe()
        .ok() // SILENT-OK: fallback to PATH if current_exe unavailable
        .and_then(|p| p.parent().map(|d| d.join(exe_name)))
        .filter(|p| p.is_file())
        .unwrap_or_else(|| PathBuf::from(exe_name));
    let mode = std::env::var("VESTIGE_ABLATE_MODE")
        .ok() // SILENT-OK: default mode is propose
        .filter(|m| m.eq_ignore_ascii_case("auto"))
        .unwrap_or_else(|| "propose".to_string());
    let mut child = Command::new(bin)
        .args([
            "ablate",
            "--stop-hook",
            "--repo",
            cwd,
            "--session",
            session_id,
            "--harness",
            rt_lower,
            "--mode",
            &mode,
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?; // SILENT-OK: vestige ablate is strictly fail-open on Stop
    let mut stdout = child.stdout.take();
    let reader = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut s) = stdout {
            let _ = s.read_to_end(&mut buf); // SILENT-OK: capture optional ablate stdout
        }
        buf
    });
    let deadline = Instant::now() + Duration::from_millis(budget_ms.clamp(150, 1_500));
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) if Instant::now() >= deadline => {
                let _ = child.kill(); // SILENT-OK: bounded Stop ablate timeout
                let _ = child.wait(); // SILENT-OK: reap killed child
                // Do NOT join `reader`: a grandchild holding stdout open would stall into the 12s watchdog.
                drop(reader);
                return None;
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(10)),
            Err(_) => {
                let _ = child.kill(); // SILENT-OK: abort on wait error
                drop(reader);
                return None;
            }
        }
    };
    let out_bytes = reader.join().ok()?; // SILENT-OK: ignore panicked reader thread
    if !status.success() {
        return None;
    }
    let stdout_text = String::from_utf8_lossy(&out_bytes);
    let val: Value = serde_json::from_str(stdout_text.trim()).ok()?; // SILENT-OK: ignore malformed optional feedback
    if val.as_object().is_some_and(serde_json::Map::is_empty) {
        None
    } else {
        Some(val)
    }
}
