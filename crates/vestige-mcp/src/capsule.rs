//! Deterministic Strata session capsule (#395).
//!
//! Pure projection by exact handle, scope, node type, tag, anchor path, and deadline.
//! `vestige capsule` fails open: missing/legacy stores or malformed input exit 0 with empty stdout.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use serde_json::{Value, json};
use strata::store::effect_receipt_id;

use crate::rulebook;
use crate::strata_memory::{self, read_store};

#[path = "capsule/execute.rs"]
mod execute;
#[path = "capsule/render.rs"]
mod render;
pub use execute::*;
pub use render::*;

pub const CONTEXT_CAP: usize = 9_000;
pub const COMMAND: &str = "vestige capsule --harness claude-code --event session-start";
pub const SOURCES: [&str; 5] = ["startup", "resume", "clear", "compact", "fork"];
pub const MATCHER: &str = "startup|resume|clear|compact|fork";

const ATTACH_BUDGET: Duration = Duration::from_secs(8);
const HEX_DIGITS: &[u8; 16] = b"0123456789abcdef";

pub fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        if let Some(&hi) = HEX_DIGITS.get(usize::from(byte >> 4)) {
            out.push(hi as char);
        }
        if let Some(&lo) = HEX_DIGITS.get(usize::from(byte & 0xf)) {
            out.push(lo as char);
        }
    }
    out
}

pub fn head_token(
    seq: u64,
    frame_hash: &[u8; 32],
    prev_segment: &[u8; 32],
    checkpoint: Option<[u8; 32]>,
) -> String {
    let segment = if *prev_segment == strata::GENESIS_PREV_SEGMENT_HASH {
        "unsealed".to_string()
    } else {
        hex(prev_segment)
    };
    let ckpt = checkpoint.map_or_else(|| "none".into(), |hash| hex(&hash));
    format!("vst:head:{seq:016x}:{}:{segment}:{ckpt}", hex(frame_hash))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Request {
    pub source: String,
    pub mode: String,
    pub scope: String,
    pub codebase: Option<String>,
    pub cwd: Option<String>,
    pub branch: Option<String>,
    pub head_commit: Option<String>,
    pub changed_files: Vec<String>,
    pub since: Option<u64>,
}

impl Request {
    pub fn from_value(value: &Value) -> Self {
        let trim_nonempty = |v: Option<&Value>| {
            v.and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
        };
        let text = |key: &str| trim_nonempty(value.get(key));
        let codebase =
            text("codebase").or_else(|| trim_nonempty(value.pointer("/context/codebase")));
        let mut changed_files: Vec<String> = value
            .get("changed_files")
            .or_else(|| value.get("changedFiles"))
            .and_then(Value::as_array)
            .map_or_else(Vec::new, |rows| {
                rows.iter()
                    .filter_map(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .collect()
            });
        changed_files.sort();
        changed_files.dedup();
        Self {
            source: text("source").unwrap_or_default(),
            mode: text("mode").unwrap_or_else(|| "normal".into()),
            scope: text("scope").unwrap_or_else(|| "user".into()),
            codebase,
            cwd: text("cwd"),
            branch: text("branch"),
            head_commit: text("head_commit").or_else(|| text("headCommit")),
            changed_files,
            since: value.get("since").and_then(Value::as_u64),
        }
    }

    fn full(&self) -> bool {
        matches!(self.source.as_str(), "startup" | "clear") || self.since.is_none()
    }
}

pub fn accepted_source(source: &str) -> bool {
    SOURCES.contains(&source)
}

fn skipped_capsule(reason: &str) -> Value {
    json!({
        "format": "capsule",
        "body": "",
        "handles": [],
        "skipped": reason,
        "appended": false,
    })
}

pub fn session_tool(
    storage: &vestige_core::Storage,
    args: Option<&Value>,
) -> Result<Value, String> {
    if !strata_memory::is_strata_backend(storage) {
        return Ok(skipped_capsule("legacy_store"));
    }
    let request = Request::from_value(args.unwrap_or(&Value::Null));
    if !accepted_source(&request.source) {
        return Ok(skipped_capsule("refused_source"));
    }
    let compiled_ids = crate::rules_hook::collect_compiled_source_ids(storage.data_dir());
    let before = read_store(storage, |store| store.log().head());
    let (body, omitted_rules) = read_store(storage, |store| render(store, &request, &compiled_ids))
        .unwrap_or_else(|| (String::new(), Vec::new()));
    let after = read_store(storage, |store| store.log().head());
    if before != after {
        return Err("capsule render appended a frame".into());
    }
    let handles = handles_in(&body);
    let mut out = json!({
        "format": "capsule",
        "body": body,
        "handles": handles,
        "appended": false,
    });
    if !omitted_rules.is_empty()
        && let Some(obj) = out.as_object_mut()
    {
        obj.insert("omitted_rules".into(), json!(omitted_rules));
    }
    Ok(out)
}

fn origin_receipt(store: &strata::store::StrataStore, id: &str) -> String {
    store
        .origin_seq(id)
        .map(effect_receipt_id)
        .map_or_else(String::new, |rid| format!(" receipt `vst:{rid}`"))
}

fn opening_line(content: &str) -> String {
    content.chars().filter(|c| *c != '\n').take(80).collect()
}

fn fit(harness: &str, body: &str) -> (String, Vec<String>) {
    let cap = match harness {
        "claude-code" | "codex" => CONTEXT_CAP,
        "plain" => usize::MAX,
        _ => 0,
    };
    if body.len() <= cap {
        return (body.to_string(), Vec::new());
    }
    let (preamble, mut sections) = extract_capsule_sections(body);
    let compact_rulebook = |secs: &mut Vec<(&str, Vec<&str>)>| {
        if let Some((_, rows)) = secs.iter_mut().find(|(h, _)| *h == "rulebook") {
            let mut compacted = Vec::new();
            for line in rows.iter().copied() {
                if !line.starts_with("## ") && !line.starts_with("- ") {
                    compacted.push(line);
                }
            }
            if compacted.is_empty() {
                compacted.push("omitted (`vst:rulebook:1`)");
            } else {
                compacted.push("... (`vst:rulebook:1` shortened to fit owner rules)");
            }
            *rows = compacted;
        }
    };
    compact_rulebook(&mut sections);
    let mut candidate = rebuild_capsule_sections(&preamble, &sections);
    if candidate.len() <= cap {
        return (candidate, Vec::new());
    }
    // Strip the built-in rulebook body completely before touching any owner rule or decision.
    if let Some((_, rows)) = sections.iter_mut().find(|(h, _)| *h == "rulebook") {
        *rows = vec!["omitted (`vst:rulebook:1`)"];
    }
    candidate = rebuild_capsule_sections(&preamble, &sections);
    if candidate.len() <= cap {
        return (candidate, Vec::new());
    }
    for drop_name in [
        "dropped",
        "retired",
        "due obligations",
        "changed files",
        "pinned decisions",
        "rulebook",
    ] {
        sections.retain(|(h, _)| *h != drop_name);
        candidate = rebuild_capsule_sections(&preamble, &sections);
        if candidate.len() <= cap {
            return (candidate, Vec::new());
        }
    }
    let owner_rows: Vec<&str> = sections
        .iter()
        .find(|(h, _)| *h == "owner rules")
        .map_or_default(|(_, rows)| rows.clone());
    let base = if preamble.is_empty() {
        String::from("## owner rules")
    } else {
        format!("{}\n## owner rules", preamble.join("\n"))
    };
    let mut kept: Vec<&str> = Vec::new();
    let mut omitted: Vec<String> = Vec::new();
    let mut used = base.len();
    for line in &owner_rows {
        let extra = 1 + line.len();
        let footer_est = 32 + (owner_rows.len() - kept.len()) * 24;
        if used + extra + footer_est <= cap {
            kept.push(line);
            used += extra;
        } else {
            let id_tok = line
                .strip_prefix("- `vst:")
                .and_then(|s| s.split('`').next())
                .unwrap_or("rule");
            omitted.push(id_tok.to_string());
        }
    }
    let mut final_text = if kept.is_empty() {
        base.clone()
    } else {
        format!("{base}\n{}", kept.join("\n"))
    };
    while !omitted.is_empty() {
        let footer = format!("\nOmitted rules (budget cap): {}", omitted.join(", "));
        if final_text.len() + footer.len() <= cap {
            final_text.push_str(&footer);
            break;
        }
        let Some(popped) = kept.pop() else {
            final_text = final_text.chars().take(cap).collect();
            break;
        };
        let id_tok = popped
            .strip_prefix("- `vst:")
            .and_then(|s| s.split('`').next())
            .unwrap_or("rule");
        omitted.insert(0, id_tok.to_string());
        final_text = if kept.is_empty() {
            base.clone()
        } else {
            format!("{base}\n{}", kept.join("\n"))
        };
    }
    (final_text, omitted)
}
