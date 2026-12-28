//! Live terminal monitor showing both Vestige layers side by side:
//! - Layer 1: proactive `REFLEX INJECT` warnings from `<data_dir>/reflex/ledger.jsonl`
//! - Layer 2: reactive `OPERATOR STOP` blocks from `.operator/receipts/<UTC-date>.jsonl`

use std::collections::VecDeque;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::Duration;

use chrono::Utc;
use serde_json::Value;

use super::stdout_supports_color;

const POLL_INTERVAL_MS: u64 = 150;
const MAX_WHY_CHARS: usize = 320;
const MAX_DEDUP_KEYS: usize = 128;

fn operator_receipts_path_today() -> PathBuf {
    let base = std::env::var_os("OPERATOR_HOME")
        .filter(|v| !v.is_empty())
        .map_or_else(
            || {
                directories::BaseDirs::new()
                    .map_or_else(|| PathBuf::from("."), |d| d.home_dir().to_path_buf())
                    .join(".operator")
            },
            PathBuf::from,
        );
    base.join("receipts")
        .join(format!("{}.jsonl", Utc::now().format("%Y-%m-%d")))
}

fn trim_reason(raw: &str) -> String {
    let single = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut chars = single.chars();
    let head: String = chars.by_ref().take(MAX_WHY_CHARS).collect();
    if chars.next().is_some() {
        format!("{head}...")
    } else {
        head
    }
}

fn short_sha(digest: &str) -> &str {
    digest.get(..10).unwrap_or(digest)
}

fn ts_second(ts: &str) -> &str {
    ts.get(..19).unwrap_or(ts)
}

struct OperatorLine<'a> {
    label: &'a str,
    ms_text: &'a str,
    rule: &'a str,
    tool: &'a str,
    digest: &'a str,
    why: &'a str,
    is_block: bool,
}

fn format_operator_output(line: &OperatorLine<'_>, color: bool) -> String {
    let sha = short_sha(line.digest);
    let badge = if color {
        if line.is_block {
            format!("\x1b[1;31m{:<14}\x1b[0m", line.label)
        } else {
            format!("\x1b[90m{:<14}\x1b[0m", line.label)
        }
    } else {
        format!("{:<14}", line.label)
    };
    let header = format!(
        "{badge}  [{:>6}]  {:<16}  {:<14}  sha:{sha}",
        line.ms_text, line.rule, line.tool
    );
    if line.is_block && !line.why.trim().is_empty() {
        format!("{header}\n  -> {}", trim_reason(line.why))
    } else {
        header
    }
}

fn format_receipt_line(row: &Value, show_all: bool, color: bool) -> Option<String> {
    let decision = row
        .get("decision")
        .and_then(Value::as_str)
        .unwrap_or("PASS");
    let is_stop = decision.eq_ignore_ascii_case("STOP");
    if !show_all && !is_stop {
        return None;
    }
    let rule = row
        .get("rule")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("OPERATOR");
    let tool = row.get("tool").and_then(Value::as_str).unwrap_or("-");
    let latency_us = row.get("latency_us").and_then(Value::as_u64).unwrap_or(0);
    let ms = f64::from(u32::try_from(latency_us).unwrap_or(u32::MAX)) / 1000.0;
    let ms_text = format!("{ms:.1}ms");
    let digest = row.get("digest").and_then(Value::as_str).unwrap_or("");
    let why = row
        .get("why")
        .or_else(|| row.get("detail"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let label = if is_stop {
        "OPERATOR STOP"
    } else {
        "OPERATOR PASS"
    };
    Some(format_operator_output(
        &OperatorLine {
            label,
            ms_text: &ms_text,
            rule,
            tool,
            digest,
            why,
            is_block: is_stop,
        },
        color,
    ))
}

fn format_proactive_injections(row: &Value, color: bool) -> Vec<String> {
    let Some(items) = row.get("reflexInjections").and_then(Value::as_array) else {
        return Vec::new();
    };
    let ms = row.get("ms").and_then(Value::as_u64).unwrap_or(0);
    let ms_text = format!("{ms}.0ms");
    let sha = short_sha(row.get("digest").and_then(Value::as_str).unwrap_or(""));
    let badge = if color {
        "\x1b[1;36mREFLEX INJECT \x1b[0m"
    } else {
        "REFLEX INJECT "
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let handle = item.get("handle").and_then(Value::as_str).unwrap_or("-");
        let mem_id = item.get("memoryId").and_then(Value::as_str).unwrap_or("-");
        let invariant = item.get("invariant").and_then(Value::as_str).unwrap_or("");
        let summary = item.get("summary").and_then(Value::as_str).unwrap_or("");
        let mut line = format!("{badge}  [{ms_text:>6}]  {mem_id:<20}  {handle}  sha:{sha}");
        if !invariant.trim().is_empty() {
            let _ = write!(line, "\n  -> Invariant: {}", trim_reason(invariant));
            if let Some(rejs) = item.get("rejectedAlternatives").and_then(Value::as_array) {
                let joined: Vec<&str> = rejs.iter().filter_map(Value::as_str).collect();
                if !joined.is_empty() {
                    let _ = write!(
                        line,
                        "\n  -> Rejected:  {}",
                        trim_reason(&joined.join("; "))
                    );
                }
            }
        } else if !summary.trim().is_empty() {
            let _ = write!(line, "\n  -> {}", trim_reason(summary));
        }
        out.push(line);
    }
    out
}

fn format_ledger_block(row: &Value, color: bool) -> Option<String> {
    let decision = row.pointer("/enforce/decision").and_then(Value::as_str)?;
    if !matches!(decision, "deny" | "block") {
        return None;
    }
    let event = row.get("event").and_then(Value::as_str).unwrap_or("");
    let rule = row
        .pointer("/enforce/rule")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("OPERATOR");
    let tool = row
        .get("tool")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(event);
    let ms = row.get("ms").and_then(Value::as_u64).unwrap_or(0);
    let ms_text = format!("{ms}.0ms");
    let digest = row.get("digest").and_then(Value::as_str).unwrap_or("");
    let why = row
        .pointer("/enforce/reason")
        .and_then(Value::as_str)
        .unwrap_or("");
    let label = if decision == "block" {
        "OPERATOR BLOCK"
    } else {
        "OPERATOR STOP"
    };
    Some(format_operator_output(
        &OperatorLine {
            label,
            ms_text: &ms_text,
            rule,
            tool,
            digest,
            why,
            is_block: true,
        },
        color,
    ))
}

fn dedup_key(row: &Value, is_ledger: bool) -> Option<String> {
    let ts = row.get("ts").and_then(Value::as_str).unwrap_or("");
    let tool = row.get("tool").and_then(Value::as_str).unwrap_or("");
    let rule = if is_ledger {
        row.pointer("/enforce/rule").and_then(Value::as_str)
    } else {
        row.get("rule").and_then(Value::as_str)
    }
    .unwrap_or("");
    if ts.is_empty() || rule.is_empty() {
        return None;
    }
    Some(format!("{}|{tool}|{rule}", ts_second(ts)))
}

fn remember_key(seen: &mut VecDeque<String>, key: String) -> bool {
    if seen.iter().any(|k| k == &key) {
        return false;
    }
    seen.push_back(key);
    if seen.len() > MAX_DEDUP_KEYS {
        seen.pop_front();
    }
    true
}

fn read_appended_lines(path: &Path, offset: &mut u64, partial: &mut String) -> Vec<String> {
    let Ok(meta) = fs::metadata(path) else {
        *offset = 0;
        partial.clear();
        return Vec::new();
    };
    let len = meta.len();
    if len < *offset {
        *offset = 0;
        partial.clear();
    }
    if len == *offset {
        return Vec::new();
    }
    let Ok(mut file) = File::open(path) else {
        return Vec::new();
    };
    if file.seek(SeekFrom::Start(*offset)).is_err() {
        return Vec::new();
    }
    let mut chunk = String::new();
    let Ok(bytes) = file.read_to_string(&mut chunk) else {
        return Vec::new();
    };
    *offset = offset.saturating_add(u64::try_from(bytes).unwrap_or(0));
    partial.push_str(&chunk);
    let mut lines = Vec::new();
    while let Some(pos) = partial.find('\n') {
        let line = partial
            .get(..pos)
            .unwrap_or("")
            .trim_end_matches('\r')
            .to_string();
        partial.drain(..=pos);
        if !line.trim().is_empty() {
            lines.push(line);
        }
    }
    lines
}

fn emit_events(
    raw: &str,
    is_ledger: bool,
    show_all: bool,
    json_out: bool,
    color: bool,
    seen: &mut VecDeque<String>,
) -> Vec<String> {
    let Ok(row) = serde_json::from_str::<Value>(raw) else {
        return Vec::new();
    };
    if !is_ledger {
        let Some(formatted) = format_receipt_line(&row, show_all, color) else {
            return Vec::new();
        };
        if let Some(key) = dedup_key(&row, false)
            && !remember_key(seen, key)
        {
            return Vec::new();
        }
        return vec![if json_out { raw.to_string() } else { formatted }];
    }

    let mut out = Vec::new();
    let proactive = format_proactive_injections(&row, color);
    if !proactive.is_empty() {
        if json_out {
            out.push(raw.to_string());
        } else {
            out.extend(proactive);
        }
    }
    if let Some(block_line) = format_ledger_block(&row, color) {
        let fresh = dedup_key(&row, true).is_none_or(|k| remember_key(seen, k));
        if fresh {
            out.push(if json_out {
                raw.to_string()
            } else {
                block_line
            });
        }
    }
    out
}

pub(super) fn run_reflex_watch(
    data_dir: &Path,
    last: usize,
    show_all: bool,
    json_out: bool,
) -> anyhow::Result<()> {
    let mut receipts_path = operator_receipts_path_today();
    let ledger_path = data_dir.join("reflex").join("ledger.jsonl");
    let color = stdout_supports_color() && !json_out;
    let (mut r_off, mut l_off) = (0u64, 0u64);
    let (mut r_part, mut l_part) = (String::new(), String::new());
    let mut seen: VecDeque<String> = VecDeque::new();

    if !json_out {
        println!("=== VESTIGE LIVE MONITOR (REFLEX + OPERATOR) ===");
        println!("Reflex ledger:     {}", ledger_path.display());
        println!("Operator receipts: {}", receipts_path.display());
        println!("Showing last {last} events, streaming live (Ctrl+C to stop)...");
    }

    let mut initial: VecDeque<String> = VecDeque::new();
    for raw in read_appended_lines(&receipts_path, &mut r_off, &mut r_part) {
        for out in emit_events(&raw, false, show_all, json_out, color, &mut seen) {
            initial.push_back(out);
            if initial.len() > last {
                initial.pop_front();
            }
        }
    }
    for raw in read_appended_lines(&ledger_path, &mut l_off, &mut l_part) {
        for out in emit_events(&raw, true, show_all, json_out, color, &mut seen) {
            initial.push_back(out);
            if initial.len() > last {
                initial.pop_front();
            }
        }
    }
    for out in initial {
        println!("{out}");
    }

    loop {
        let today = operator_receipts_path_today();
        if today != receipts_path {
            receipts_path = today;
            r_off = 0;
            r_part.clear();
        }
        for raw in read_appended_lines(&receipts_path, &mut r_off, &mut r_part) {
            for out in emit_events(&raw, false, show_all, json_out, color, &mut seen) {
                println!("{out}");
            }
        }
        for raw in read_appended_lines(&ledger_path, &mut l_off, &mut l_part) {
            for out in emit_events(&raw, true, show_all, json_out, color, &mut seen) {
                println!("{out}");
            }
        }
        std::thread::sleep(Duration::from_millis(POLL_INTERVAL_MS));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn format_proactive_injections_renders_reflex_inject() {
        let row = json!({
            "ms": 5,
            "digest": "abcdef1234567890",
            "reflexInjections": [{
                "handle": "file:crates/strata/src/store/mesh.rs",
                "memoryId": "mem-000000000001e7fc",
                "kind": "decision_why",
                "invariant": "Keep explicit #[path] attributes on mesh submodules.",
                "rejectedAlternatives": ["`mod fold;`: triggers duplicate_mod"],
                "summary": "Vestige Reflex: keep #[path]"
            }]
        });
        let lines = format_proactive_injections(&row, false);
        assert_eq!(lines.len(), 1);
        let first = lines.first().map_or("", String::as_str);
        assert!(first.contains("REFLEX INJECT"));
        assert!(first.contains("file:crates/strata/src/store/mesh.rs"));
        assert!(first.contains("mem-000000000001e7fc"));
        assert!(first.contains("Keep explicit #[path] attributes"));
        assert!(first.contains("mod fold;"));
    }

    #[test]
    fn format_receipt_line_renders_operator_stop_and_filters_pass() {
        let stop = json!({
            "decision": "STOP",
            "rule": "OP-REJECTED-ALT",
            "tool": "edit_file",
            "latency_us": 19_000,
            "digest": "20e3760bc42567abf277fd6b4a95c025b421d4658487d31efd44ef577d50e3e2",
            "why": "Vestige Counterfactual Gate [OP-REJECTED-ALT]: blocked parsed_count.max(1)"
        });
        let rendered = format_receipt_line(&stop, false, false).unwrap_or_default();
        assert!(rendered.contains("OPERATOR STOP"));
        assert!(rendered.contains("OP-REJECTED-ALT"));
        assert!(rendered.contains("edit_file"));
        assert!(rendered.contains("19.0ms"));
        assert!(rendered.contains("sha:20e3760bc4"));
        assert!(rendered.contains("parsed_count.max(1)"));

        let pass = json!({
            "decision": "PASS",
            "rule": null,
            "tool": "read_file",
            "latency_us": 1200,
            "digest": "abcdef1234567890"
        });
        assert!(format_receipt_line(&pass, false, false).is_none());
        assert!(format_receipt_line(&pass, true, false).is_some());
    }

    #[test]
    fn format_ledger_block_renders_stop_block() {
        let row = json!({
            "ts": "2026-12-27T08:15:00Z",
            "event": "Stop",
            "tool": "",
            "ms": 42,
            "digest": "991e1d56074817445304eb55947636e774d76e30736785e50fd43d6b37c550c7",
            "enforce": {
                "decision": "block",
                "rule": "UNSAVED-EDITS",
                "reason": "Turn blocked [UNSAVED-EDITS]: edited src/main.rs"
            }
        });
        let rendered = format_ledger_block(&row, false).unwrap_or_default();
        assert!(rendered.contains("OPERATOR BLOCK"));
        assert!(rendered.contains("UNSAVED-EDITS"));
        assert!(rendered.contains("sha:991e1d5607"));
    }
}
