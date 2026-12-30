//! `precedent` MCP tool — Operator gate rulings, receipt replay, log verification, and rule linting.

use std::collections::HashSet;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use chrono::{DateTime, Days, Local, NaiveDate, Utc};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::Digest;
use vestige_core::Storage;

#[path = "precedent/receipts_read.rs"]
mod receipts_read;
#[path = "precedent/secrets.rs"]
mod secrets;
use receipts_read::{build_item, keep, load_permits, read_receipts};
pub(crate) use secrets::*;

const PERMIT_NOTE: &str = "history, not permission. Permits are single-use and cannot be reused or issued through this tool.";
const AGENT_LIMIT: usize = 50;

pub fn schema() -> Value {
    let mut schema = json!({
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "enum": ["stops", "receipt", "replay", "prove", "forgotten_lesson", "verify_log", "scan_secrets", "selftest", "reopen_triangle", "rules", "lint_text"],
                "default": "stops",
                "description": "'stops': Operator gate history; 'receipt'/'replay': inspect or re-derive a write receipt; 'verify_log': run live cryptographic log verification; 'scan_secrets': scan memories for secret patterns; 'selftest': run planted-cause self-calibration; 'reopen_triangle': chain-ladder reopen triangle; 'rules': list active O(1) compiled enforcement rules; 'lint_text': validate text against compiled Strata rules."
            },
            "text": {"type": "string", "description": "For 'lint_text': outbound draft or reply text to check against compiled Strata rules."},
            "surface": {"type": "string", "enum": ["all_output", "public_copy", "tool_shell", "tool_file_write"], "default": "all_output", "description": "For 'lint_text': enforcement surface to check."},
            "receipt_id": {"type": "string", "description": "For 'receipt' or 'replay': receipt ID."},
            "since": {"type": "string", "default": "24h", "description": "Window, e.g. 30m, 24h, 7d."},
            "cwd": {"type": "string", "description": "Only receipts whose cwd starts with this path."},
            "source": {"type": "string", "description": "Exact source, e.g. claude, zcode."},
            "session": {"type": "string", "description": "Exact session id."},
            "rule": {"type": "string", "description": "Commitment or rule id/name, e.g. OP-011."},
            "decision": {"type": "string", "description": "STOP, ALLOW, SHADOW_STOP, PASS, another recorded decision, or all. Default: STOP plus ALLOW."},
            "limit": {"type": "integer", "default": 10, "description": "1 to 50, newest records first."},
            "repository": {"type": "string", "description": "For 'reopen_triangle': git root, path prefix, or repo: tag of the repository to render."},
            "agent": {"type": "string", "description": "For 'reopen_triangle': optional agent: tag. When set, only that agent's closes and reopens are counted."}
        }
    });
    for native in [
        crate::tools::receipt::schema(),
        crate::tools::forgotten_lesson::schema(),
    ] {
        if let Some(properties) = native.get("properties").and_then(Value::as_object)
            && let Some(target_props) = schema.get_mut("properties").and_then(Value::as_object_mut)
        {
            for (name, value) in properties {
                if name != "action" && !target_props.contains_key(name) {
                    target_props.insert(name.clone(), value.clone());
                }
            }
        }
    }
    schema
}

#[derive(Deserialize, Default)]
struct Args {
    since: Option<String>,
    cwd: Option<String>,
    source: Option<String>,
    session: Option<String>,
    rule: Option<String>,
    decision: Option<String>,
    limit: Option<i64>,
}

struct Query {
    cutoff: i64,
    cwd: Option<String>,
    source: Option<String>,
    session: Option<String>,
    rule: Option<String>,
    decisions: Option<Vec<String>>,
    limit: usize,
    label: String,
}

fn nonempty(s: Option<String>) -> Option<String> {
    s.map(|x| x.trim().to_string()).filter(|x| !x.is_empty())
}

fn bad_since(s: &str) -> String {
    format!("invalid since {s:?}: use forms like 30m, 24h, 7d")
}

fn parse_since(s: &str) -> Result<i64, String> {
    let mut chars = s.trim().chars();
    let mult: u64 = match chars.next_back().ok_or_else(|| bad_since(s))? {
        's' => 1,
        'm' => 60,
        'h' => 3600,
        'd' => 86_400,
        'w' => 604_800,
        _ => return Err(bad_since(s)),
    };
    let num_str = chars.as_str().trim();
    if num_str.is_empty() || !num_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(bad_since(s));
    }
    let n = num_str.parse::<u64>().map_err(|_| bad_since(s))?;
    if n == 0 {
        return Err(bad_since(s));
    }
    n.checked_mul(mult)
        .and_then(|secs| i64::try_from(secs).ok())
        .ok_or_else(|| bad_since(s))
}

fn parse_decision(v: Option<&str>) -> Result<Option<Vec<String>>, String> {
    match v
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_uppercase)
    {
        None => Ok(Some(vec!["STOP".into(), "ALLOW".into()])),
        Some(x) if x == "ALL" => Ok(None),
        Some(x)
            if matches!(
                x.as_str(),
                "STOP"
                    | "ALLOW"
                    | "SHADOW_STOP"
                    | "AUDIT_STOP"
                    | "SHADOW_TASTE"
                    | "SHADOW_TASTE_MULTI"
                    | "PASS"
                    | "PERMIT_GRANTED"
                    | "GATE_ERROR"
            ) =>
        {
            Ok(Some(vec![x]))
        }
        Some(other) => Err(format!(
            "unknown decision {other:?}: use STOP, ALLOW, SHADOW_STOP, PASS, or all"
        )),
    }
}

fn parse_query_capped(args: Option<Value>, max_limit: usize) -> Result<Query, String> {
    let a: Args = match args {
        Some(v) => serde_json::from_value(v).map_err(|e| e.to_string())?,
        None => Args::default(),
    };
    let label = nonempty(a.since).unwrap_or_else(|| "24h".into());
    let max_lim = i64::try_from(max_limit.max(1)).unwrap_or(i64::MAX);
    let clamped = a.limit.unwrap_or(10).clamp(1, max_lim);
    let limit = usize::try_from(clamped).unwrap_or_else(|_| max_limit.max(1));
    Ok(Query {
        cutoff: Utc::now().timestamp().saturating_sub(parse_since(&label)?),
        cwd: nonempty(a.cwd),
        source: nonempty(a.source),
        session: nonempty(a.session),
        rule: nonempty(a.rule),
        decisions: parse_decision(a.decision.as_deref())?,
        limit,
        label,
    })
}

pub(crate) fn operator_home() -> PathBuf {
    if let Ok(h) = std::env::var("OPERATOR_HOME") {
        let p = PathBuf::from(h);
        if !p.as_os_str().is_empty() {
            return p;
        }
    }
    if let Some(h) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(h).join(".operator");
    }
    let mut p = directories::BaseDirs::new().map_or_default(|d| d.home_dir().to_path_buf());
    p.push(".operator");
    p
}

fn ts_unix(ts: &str) -> Option<i64> {
    if let Ok(t) = DateTime::parse_from_rfc3339(ts) {
        return Some(t.timestamp());
    }
    chrono::NaiveDateTime::parse_from_str(ts.get(..19)?, "%Y-%m-%dT%H:%M:%S")
        .ok()
        .map(|t| t.and_utc().timestamp())
}

pub(crate) fn gate_digest(rec: &Value) -> Option<String> {
    fn canonical(v: &Value, out: &mut String, top: bool) -> bool {
        match v {
            Value::Null => out.push_str("null"),
            Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Value::Number(n) if n.is_f64() => return false,
            Value::Number(n) => out.push_str(&n.to_string()),
            Value::String(s) => out.push_str(&serde_json::to_string(s).unwrap_or_default()),
            Value::Array(a) => {
                out.push('[');
                for (i, x) in a.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    if !canonical(x, out, false) {
                        return false;
                    }
                }
                out.push(']');
            }
            Value::Object(o) => {
                let mut keys: Vec<&String> =
                    o.keys().filter(|k| !(top && *k == "digest")).collect();
                keys.sort();
                out.push('{');
                for (i, k) in keys.into_iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(&serde_json::to_string(k).unwrap_or_default());
                    out.push(':');
                    let Some(val) = o.get(k) else {
                        return false;
                    };
                    if !canonical(val, out, false) {
                        return false;
                    }
                }
                out.push('}');
            }
        }
        true
    }

    let mut text = String::new();
    if !canonical(rec, &mut text, true) {
        return None;
    }
    let mut hex = String::with_capacity(64);
    for byte in sha2::Sha256::digest(text.as_bytes()) {
        let _ = write!(hex, "{byte:02x}");
    }
    Some(hex)
}

#[derive(Default)]
struct ChainCheck {
    checked: usize,
    breaks: Vec<String>,
    not_recomputed: usize,
    first_file: Option<String>,
    anchor: String,
}

impl ChainCheck {
    fn to_json(&self) -> Value {
        json!({
            "status": if self.checked == 0 { "empty" } else if self.breaks.is_empty() { "ok" } else { "broken" },
            "receipts_checked": self.checked,
            "breaks": self.breaks.iter().take(5).collect::<Vec<_>>(),
            "breaks_total": self.breaks.len(),
            "digests_not_recomputed": self.not_recomputed,
            "from_file": self.first_file,
            "anchored_to": self.anchor,
            "integrity": "reference_digest_not_signature",
            "note": "Each receipt must name the digest of the line before it and match its own digest. A digest chain detects accidental edits; it is not a signature and proves no authorship."
        })
    }
}

fn file_name(p: &Path) -> String {
    p.file_name()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_string()
}

pub(crate) fn last_digest(path: &Path) -> Option<String> {
    let text = std::fs::read_to_string(path).ok()?;
    let line = text.lines().rev().find(|l| !l.trim().is_empty())?;
    serde_json::from_str::<Value>(line.trim())
        .ok()?
        .get("digest")?
        .as_str()
        .map(str::to_string)
}

pub async fn execute(storage: &Arc<Storage>, args: Option<Value>) -> Result<Value, String> {
    let raw = args.unwrap_or_else(|| json!({}));
    let query_type = raw
        .get("query")
        .or_else(|| raw.get("action"))
        .and_then(Value::as_str)
        .unwrap_or("stops");

    match query_type {
        "receipt" | "replay" | "prove" => {
            let r_action = match query_type {
                "receipt" => "get",
                "replay" => "replay",
                _ => "prove",
            };
            let mut r_args = raw;
            if let Some(obj) = r_args.as_object_mut() {
                obj.remove("query");
                obj.insert("action".to_string(), json!(r_action));
            }
            crate::tools::receipt::execute(storage, Some(r_args)).await
        }
        "forgotten_lesson" => {
            let mut f_args = raw;
            if let Some(obj) = f_args.as_object_mut() {
                obj.remove("query");
                obj.remove("action");
            }
            crate::tools::forgotten_lesson::execute(storage, Some(f_args)).await
        }
        "verify_log" => {
            let path = storage.data_dir().to_path_buf();
            let report = tokio::task::spawn_blocking(move || strata::verify::verify_path(&path))
                .await
                .map_err(|e| format!("Join error: {e}"))?;
            serde_json::from_str(&report.json)
                .map_err(|e| format!("Invalid verify report JSON: {e}"))
        }
        "scan_secrets" => {
            let storage_guard = Arc::clone(storage);
            let findings = tokio::task::spawn_blocking(move || {
                let mut results = Vec::new();
                let mut seen = HashSet::new();
                if let Some(audit_rows) =
                    crate::strata_memory::secret_audit_records(storage_guard.as_ref())
                {
                    for row in audit_rows {
                        let kind = match row.kind {
                            crate::strata_memory::AuditKind::Memory => "memory",
                            crate::strata_memory::AuditKind::Intention => "intention",
                        };
                        push_secret_findings(
                            &mut results,
                            &mut seen,
                            &row.id,
                            kind,
                            row.retired,
                            &row.texts,
                        );
                    }
                } else if let Ok(nodes) = storage_guard.get_all_nodes(i32::MAX, 0) {
                    for node in nodes {
                        push_secret_findings(
                            &mut results,
                            &mut seen,
                            &node.id,
                            "memory",
                            false,
                            std::iter::once(&node.content).chain(node.tags.iter()),
                        );
                    }
                }
                results
            })
            .await
            .map_err(|e| format!("Join error: {e}"))?;
            Ok(json!({
                "action": "scan_secrets",
                "findings_count": findings.len(),
                "findings": findings,
            }))
        }
        "selftest" => crate::tools::selftest::execute(storage, Some(raw)).await,
        "rules" => {
            crate::tools::reflex::ensure_compiled_rules_bootstrapped(storage.as_ref());
            let snap = vestige_hook::rules::try_load_snapshot(storage.data_dir())
                .map_err(|e| e.to_string())?
                .unwrap_or_default();
            Ok(json!({
                "query": "rules",
                "schema_version": snap.schema_version,
                "revision": snap.revision,
                "updated_at_ms": snap.updated_at_ms,
                "sha256": snap.sha256,
                "count": snap.rules.len(),
                "rules": snap.rules,
            }))
        }
        "lint_text" => {
            crate::tools::reflex::ensure_compiled_rules_bootstrapped(storage.as_ref());
            let text = raw
                .get("text")
                .and_then(Value::as_str)
                .ok_or_else(|| "lint_text requires 'text'".to_string())?;
            let surface = match raw
                .get("surface")
                .and_then(Value::as_str)
                .unwrap_or("all_output")
                .trim()
                .to_ascii_lowercase()
                .as_str()
            {
                "public_copy" => vestige_hook::rules::RuleSurface::PublicCopy,
                "tool_shell" => vestige_hook::rules::RuleSurface::ToolShell,
                "tool_file_write" => vestige_hook::rules::RuleSurface::ToolFileWrite,
                _ => vestige_hook::rules::RuleSurface::AllOutput,
            };
            let snap = vestige_hook::rules::try_load_snapshot(storage.data_dir())
                .map_err(|e| e.to_string())?
                .unwrap_or_default();
            let violations =
                vestige_hook::rules::RuleEngine::new(&snap).evaluate_text(text, surface);
            Ok(json!({
                "query": "lint_text",
                "surface": surface,
                "rules_revision": snap.revision,
                "pass": violations.is_empty(),
                "violation_count": violations.len(),
                "violations": violations,
            }))
        }
        "stops" => {
            let q = parse_query_capped(Some(raw), AGENT_LIMIT)?;
            Ok(run(&operator_home(), &q))
        }
        "reopen_triangle" => crate::tools::reopen_triangle::execute(storage, Some(raw)),
        other => Err(format!("unknown precedent query '{other}'")),
    }
}

pub fn execute_wide(args: Option<Value>, max_limit: usize) -> Result<Value, String> {
    let q = parse_query_capped(args, max_limit)?;
    Ok(run(&operator_home(), &q))
}

/// Same wider dashboard reader parameterized over an explicit `OPERATOR_HOME` directory.
pub fn execute_wide_in_home(
    home: &Path,
    args: Option<Value>,
    max_limit: usize,
) -> Result<Value, String> {
    let q = parse_query_capped(args, max_limit)?;
    Ok(run(home, &q))
}
