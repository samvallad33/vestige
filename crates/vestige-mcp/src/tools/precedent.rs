//! `precedent` MCP tool — what the Operator gate ruled, and why. Read-only.
//!
//! Reads the Operator gate's own record at `$OPERATOR_HOME` or `~/.operator`:
//! `receipts/YYYY-MM-DD.jsonl` (one JSON object per line, UTC `ts`, hash-chained
//! `digest`) and `permits/<action_digest>.json[.used|.expired]`. A receipt links
//! to the permit whose `stop_receipt` names it, or else to a permit for the same
//! `action_digest` paired by grant time (older permits carry no `stop_receipt`).
//! Day files that end before the window are not read. Before answering, the
//! digest chain of the day files it reads is verified the way `operator-gate
//! verify` does it, anchored to the last line of the newest file before them.
//! History queries never approve, issue, or reuse permits. The explicit
//! `prove` query may write the same proof artifacts as the native proof handler.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use chrono::{DateTime, Days, Local, NaiveDate, Utc};
use serde::Deserialize;
use serde_json::{Value, json};
use vestige_core::Storage;

const PERMIT_NOTE: &str = "history, not permission. Permits are single-use and cannot be reused or issued through this tool.";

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

fn parse_since(s: &str) -> Result<i64, String> {
    let t = s.trim();
    let mut chars = t.chars();
    let unit = chars.next_back().ok_or_else(|| bad_since(s))?;
    let mult: u64 = match unit {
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
    let secs = n.checked_mul(mult).ok_or_else(|| bad_since(s))?;
    i64::try_from(secs).map_err(|_| bad_since(s))
}

fn bad_since(s: &str) -> String {
    format!("invalid since {s:?}: use forms like 30m, 24h, 7d")
}

fn parse_decision(v: Option<&str>) -> Result<Option<Vec<String>>, String> {
    let d = v.map(str::trim).filter(|s| !s.is_empty());
    match d.map(str::to_uppercase) {
        None => Ok(Some(vec!["STOP".into(), "ALLOW".into()])),
        Some(x) if x == "ALL" => Ok(None),
        Some(x)
            if matches!(
                x.as_str(),
                "STOP"
                    | "ALLOW"
                    | "SHADOW_STOP"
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

/// Records an agent gets per call: a page that fits in a context.
const AGENT_LIMIT: usize = 50;

fn parse_query(args: Option<Value>) -> Result<Query, String> {
    parse_query_capped(args, AGENT_LIMIT)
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

/// The gate's `digest_of`: SHA-256 of the record without its `digest`, spelled
/// as Python's `json.dumps(sort_keys=True, separators=(",", ":"),
/// ensure_ascii=False)`. None when the record holds a non-integer number, whose
/// Python spelling this cannot reproduce byte for byte.
pub(crate) fn gate_digest(rec: &Value) -> Option<String> {
    fn canonical(v: &Value, out: &mut String, top: bool) -> bool {
        match v {
            Value::Null => out.push_str("null"),
            Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Value::Number(n) if n.is_f64() => return false,
            Value::Number(n) => out.push_str(&n.to_string()),
            // serde_json escapes `"`, `\` and controls below 0x20 as Python does.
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
                // UTF-8 byte order is code point order, Python's sort_keys order.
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
                    if !canonical(&o[k], out, false) {
                        return false;
                    }
                }
                out.push('}');
            }
        }
        true
    }
    use sha2::Digest;
    use std::fmt::Write as _;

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

/// What the digest chain of the day files a call read shows.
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

/// The stored digest on the last non-empty line of a day file, if it parses.
pub(crate) fn last_digest(path: &Path) -> Option<String> {
    let text = std::fs::read_to_string(path).ok()?;
    let line = text.lines().rev().find(|l| !l.trim().is_empty())?;
    serde_json::from_str::<Value>(line.trim())
        .ok()?
        .get("digest")?
        .as_str()
        .map(str::to_string)
}

/// (ts, scan order, record) for every receipt in the window, oldest scan first.
/// Lines that do not parse, or carry no readable ts, count in the second slot.
/// The third slot is the digest chain of every line in the files read.
fn read_receipts(home: &Path, cutoff: i64) -> (Vec<(i64, usize, Value)>, usize, ChainCheck) {
    let rdir = home.join("receipts");
    let mut files: Vec<PathBuf> = match std::fs::read_dir(&rdir) {
        Ok(rd) => rd
            .filter_map(std::result::Result::ok)
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "jsonl"))
            .collect(),
        Err(_) => return (Vec::new(), 0, ChainCheck::default()),
    };
    files.sort();
    let all = files.clone();
    // A day file holds that UTC day's receipts. Skip days that end before the
    // cutoff, keeping one spare day in case a file was named by local date.
    if let Some(first) = DateTime::from_timestamp(cutoff, 0).map(|t| t.date_naive() - Days::new(1))
    {
        files.retain(|p| {
            p.file_stem()
                .and_then(|s| s.to_str())
                .and_then(|s| NaiveDate::parse_from_str(s, "%Y-%m-%d").ok())
                .is_none_or(|day| day >= first)
        });
    }
    // The first file read chains to the last line of the newest file before it.
    let mut chain = ChainCheck {
        first_file: files.first().map(|p| file_name(p)),
        ..ChainCheck::default()
    };
    let before = files
        .first()
        .and_then(|f| all.iter().take_while(|p| *p != f).last());
    let mut expected: Option<String> = match before {
        None => {
            chain.anchor = "the start of the chain".into();
            Some("0".repeat(64))
        }
        Some(p) => {
            if let Some(d) = last_digest(p) {
                chain.anchor = format!("the last line of {}", file_name(p));
                Some(d)
            } else {
                chain.anchor = format!("unreadable: the last line of {}", file_name(p));
                None
            }
        }
    };
    let mut out = Vec::new();
    let mut skipped = 0usize;
    for f in files {
        let Ok(text) = std::fs::read_to_string(&f) else {
            continue;
        };
        let name = file_name(&f);
        for (n, line) in text.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let at = format!("{name}:{}", n + 1);
            let parsed = serde_json::from_str::<Value>(line.trim()).ok();
            let stored = parsed
                .as_ref()
                .and_then(|r| r.get("digest"))
                .and_then(Value::as_str)
                .map(str::to_string);
            chain.checked += 1;
            let broke = if let (Some(r), Some(d)) = (&parsed, &stored) {
                let linked = expected
                    .as_deref()
                    .is_none_or(|e| r.get("prev").and_then(Value::as_str) == Some(e));
                let own = if let Some(g) = gate_digest(r) {
                    g == *d
                } else {
                    chain.not_recomputed += 1;
                    true
                };
                expected = Some(d.clone());
                !linked || !own
            } else {
                expected = None;
                true
            };
            if broke {
                chain.breaks.push(at);
            }
            let Some(mut rec) = parsed else {
                skipped += 1;
                continue;
            };
            let Some(ts) = rec.get("ts").and_then(Value::as_str).and_then(ts_unix) else {
                skipped += 1;
                continue;
            };
            if ts >= cutoff {
                if broke && let Some(obj) = rec.as_object_mut() {
                    obj.insert("chain_break".to_string(), json!(true));
                }
                let seq = out.len();
                out.push((ts, seq, rec));
            }
        }
    }
    (out, skipped, chain)
}

/// Every permit file in name order, each carrying its suffix status and the note.
fn load_permits(home: &Path) -> Vec<Value> {
    let pdir = home.join("permits");
    let Ok(rd) = std::fs::read_dir(&pdir) else {
        return Vec::new();
    };
    let mut entries: Vec<_> = rd.filter_map(std::result::Result::ok).collect();
    entries.sort_by_key(std::fs::DirEntry::file_name);
    let mut out = Vec::new();
    for e in entries {
        let Some(name) = e.file_name().to_str().map(str::to_string) else {
            continue;
        };
        let (status, digest) = if let Some(s) = name.strip_suffix(".json.used") {
            ("used", s)
        } else if let Some(s) = name.strip_suffix(".json.expired") {
            ("expired", s)
        } else if let Some(s) = name.strip_suffix(".json") {
            ("active", s)
        } else {
            continue;
        };
        let Ok(text) = std::fs::read_to_string(e.path()) else {
            continue;
        };
        let Ok(v) = serde_json::from_str::<Value>(&text) else {
            continue;
        };
        let mut p = json!({
            "action_digest": v.get("action_digest").cloned().unwrap_or_else(|| json!(digest)),
            "status": status,
            "granted": v.get("granted").cloned().unwrap_or(Value::Null),
            "expires": v.get("expires").cloned().unwrap_or(Value::Null),
            "single_use": v.get("single_use").cloned().unwrap_or(Value::Null),
            "by": v.get("by").cloned().unwrap_or(Value::Null),
            "note": PERMIT_NOTE,
        });
        if let Some(obj) = p.as_object_mut() {
            for k in ["stop_receipt", "session", "origin_source"] {
                if let Some(x) = v.get(k).filter(|x| !x.is_null()) {
                    obj.insert(k.to_string(), x.clone());
                }
            }
        }
        out.push(p);
    }
    out
}

/// The permit that answers this receipt. A permit for the same action naming
/// the receipt as its `stop_receipt` is that receipt's. Otherwise permits for
/// the same action are paired by grant time, in whole seconds: an ALLOW or
/// PERMIT_GRANTED takes the latest granted at or before it, any other record
/// the earliest granted at or after it that names no other stop. Ties go to
/// the first file by name.
fn find_permit<'a>(permits: &'a [Value], rec: &Value) -> Option<&'a Value> {
    fn field<'v>(v: &'v Value, k: &str) -> Option<&'v str> {
        v.get(k).and_then(Value::as_str)
    }
    let ad = field(rec, "action_digest")?;
    let same_action = permits
        .iter()
        .filter(|p| field(p, "action_digest") == Some(ad));
    if let Some(dg) = field(rec, "digest")
        && let Some(p) = same_action
            .clone()
            .find(|p| field(p, "stop_receipt") == Some(dg))
    {
        return Some(p);
    }
    let ts = field(rec, "ts").and_then(ts_unix)?;
    let timed = same_action.filter_map(|p| {
        let g = p.get("granted")?;
        let secs = g.as_i64().or_else(|| {
            let f = g.as_f64()?;
            f.is_finite()
                .then(|| format!("{:.0}", f.floor()).parse::<i64>().ok())
                .flatten()
        })?;
        Some((secs, p))
    });
    if matches!(field(rec, "decision"), Some("ALLOW" | "PERMIT_GRANTED")) {
        timed
            .filter(|(g, _)| *g <= ts)
            .fold(None, |best, (g, p)| match best {
                Some((b, _)) if b >= g => best,
                _ => Some((g, p)),
            })
    } else {
        timed
            .filter(|(g, p)| *g >= ts && p.get("stop_receipt").is_none())
            .fold(None, |best, (g, p)| match best {
                Some((b, _)) if b <= g => best,
                _ => Some((g, p)),
            })
    }
    .map(|(_, p)| p)
}

fn normalize_cwd_for_match(raw: &str) -> String {
    let trimmed = raw.trim();
    let stripped = trimmed
        .strip_prefix(r"\\?\")
        .or_else(|| trimmed.strip_prefix("//?/"))
        .unwrap_or(trimmed);
    let mut norm = stripped.replace('\\', "/");
    while norm.len() > 1 && norm.ends_with('/') {
        if norm.len() == 3 && norm.as_bytes().get(1) == Some(&b':') {
            break;
        }
        norm.pop();
    }
    if norm.as_bytes().get(1) == Some(&b':')
        && let Some(first) = norm.get_mut(..1)
        && first.is_ascii()
    {
        first.make_ascii_lowercase();
    }
    norm
}

fn cwd_matches_prefix(candidate: &str, want: &str) -> bool {
    let c_norm = normalize_cwd_for_match(candidate);
    let w_norm = normalize_cwd_for_match(want);
    if w_norm.is_empty() {
        return true;
    }
    if c_norm == w_norm {
        return true;
    }
    let prefix = if w_norm.ends_with('/') {
        w_norm
    } else {
        format!("{w_norm}/")
    };
    c_norm.starts_with(&prefix)
}

fn keep(rec: &Value, q: &Query) -> bool {
    let d = rec.get("decision").and_then(Value::as_str).unwrap_or("");
    if !match &q.decisions {
        Some(set) => set.iter().any(|x| x == d),
        None => !d.is_empty(),
    } {
        return false;
    }
    for (filter, field) in [(&q.source, "source"), (&q.session, "session")] {
        if let Some(want) = filter
            && rec.get(field).and_then(Value::as_str) != Some(want.as_str())
        {
            return false;
        }
    }
    if let Some(want) = &q.cwd
        && !rec
            .get("cwd")
            .and_then(Value::as_str)
            .is_some_and(|c| cwd_matches_prefix(c, want))
    {
        return false;
    }
    if let Some(needle) = &q.rule {
        let low = needle.to_lowercase();
        let hit = |s: &str| s.to_lowercase().contains(&low);
        let in_commitments = rec
            .get("commitments")
            .and_then(Value::as_array)
            .is_some_and(|a| a.iter().any(|v| v.as_str().is_some_and(&hit)));
        if !rec.get("rule").and_then(Value::as_str).is_some_and(&hit)
            && !rec
                .get("commitment")
                .and_then(Value::as_str)
                .is_some_and(hit)
            && !in_commitments
        {
            return false;
        }
    }
    true
}

fn build_item(rec: &Value, permits: &[Value]) -> Value {
    let local = rec
        .get("ts")
        .and_then(Value::as_str)
        .and_then(ts_unix)
        .and_then(|t| DateTime::from_timestamp(t, 0))
        .map_or_default(|t| {
            t.with_timezone(&Local)
                .format("%Y-%m-%d %H:%M:%S")
                .to_string()
        });
    let mut item = json!({
        "ts_utc": rec.get("ts").cloned().unwrap_or(Value::Null),
        "ts_local": local,
        "decision": rec.get("decision").cloned().unwrap_or(Value::Null),
        "source": rec.get("source").cloned().unwrap_or(Value::Null),
        "session": rec.get("session").cloned().unwrap_or(Value::Null),
        "cwd": rec.get("cwd").cloned().unwrap_or(Value::Null),
        "tool": rec.get("tool").cloned().unwrap_or(Value::Null),
        "action_preview": rec.get("action_preview").cloned().unwrap_or(Value::Null),
        "rule": rec.get("rule").or_else(|| rec.get("commitment")).cloned().unwrap_or(Value::Null),
        "detail": rec.get("detail").or_else(|| rec.get("why")).cloned().unwrap_or(Value::Null),
        "digest": rec.get("digest").cloned().unwrap_or(Value::Null),
    });
    // `prev` is the digest this receipt chains to; `normalized` and
    // `transforms` are what the gate saw through before it judged the call.
    if let Some(obj) = item.as_object_mut() {
        for k in [
            "via",
            "action_digest",
            "commitment",
            "prev",
            "normalized",
            "transforms",
            "gate_version",
            "chain_break",
        ] {
            if let Some(v) = rec.get(k) {
                obj.insert(k.to_string(), v.clone());
            }
        }
        for k in [
            "owasp_asi",
            "latency_us",
            "event",
            "target",
            "command",
            "call",
            "provider_id",
            "runtime",
        ] {
            if let Some(v) = rec.get(k) {
                obj.insert(k.to_string(), v.clone());
            }
        }
        let has_runtime = obj
            .get("runtime")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.trim().is_empty())
            || obj
                .get("runtime")
                .is_some_and(|v| !v.is_null() && !v.is_string());
        if !has_runtime
            && let Some(rt) = derive_runtime(rec)
        {
            obj.insert("runtime".to_string(), json!(rt));
        }
        if let Some(p) = find_permit(permits, rec) {
            obj.insert("permit".to_string(), p.clone());
        }
    }
    mask_value(&mut item);
    item
}

fn derive_runtime(rec: &Value) -> Option<String> {
    for key in ["source", "via"] {
        if let Some(raw) = rec.get(key).and_then(Value::as_str).map(str::trim)
            && !raw.is_empty()
        {
            if key == "via" && raw.eq_ignore_ascii_case("permit") {
                continue;
            }
            let cleaned = raw
                .strip_prefix("vestige-hook:")
                .or_else(|| raw.strip_prefix("hook:"))
                .unwrap_or(raw)
                .trim();
            if !cleaned.is_empty() {
                return Some(cleaned.to_string());
            }
        }
    }
    if let Some(via) = rec.get("via").and_then(Value::as_str).map(str::trim)
        && !via.is_empty()
    {
        return Some(via.to_string());
    }
    None
}

pub(crate) fn mask_secrets(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;
    while i < s.len() {
        if let Some(next) = secret_at(s, i) {
            out.push_str("[REDACTED]");
            i = next;
        } else {
            let ch = s[i..].chars().next().unwrap_or('?');
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn boundary_before(s: &str, i: usize) -> bool {
    s[..i]
        .chars()
        .next_back()
        .is_none_or(|c| !(c.is_ascii_alphanumeric() || c == '_'))
}

/// One secret-shaped run starting exactly at `i`, as the end offset of the
/// whole match, or None. Mirrors the gate's own redact() backstop.
fn secret_at(text: &str, start: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    let tail = text.get(start..)?;
    for pat in ["sk_live_", "rk_live_", "ghp_", "sk-"] {
        if tail.starts_with(pat) && boundary_before(text, start) {
            let mut pos = start + pat.len();
            while bytes
                .get(pos)
                .is_some_and(|ch| ch.is_ascii_alphanumeric() || *ch == b'_' || *ch == b'-')
            {
                pos += 1;
            }
            if pat == "sk_live_" || pat == "rk_live_" || pos - start - pat.len() >= 8 {
                return Some(pos);
            }
        }
    }
    if tail.starts_with("AKIA") && boundary_before(text, start) {
        let mut pos = start + 4;
        while bytes
            .get(pos)
            .is_some_and(|ch| ch.is_ascii_uppercase() || ch.is_ascii_digit())
        {
            pos += 1;
        }
        if pos - start >= 8 {
            return Some(pos);
        }
    }
    if !boundary_before(text, start) {
        return None;
    }
    for name in [
        "api_key", "api-key", "apikey", "token", "secret", "password",
    ] {
        let name_bytes = name.as_bytes();
        if bytes
            .get(start..start + name_bytes.len())
            .is_none_or(|slice| {
                !slice
                    .iter()
                    .zip(name_bytes)
                    .all(|(lhs, rhs)| lhs.eq_ignore_ascii_case(rhs))
            })
        {
            continue;
        }
        let mut pos = start + name_bytes.len();
        while bytes.get(pos).is_some_and(|ch| *ch == b' ' || *ch == b'\t') {
            pos += 1;
        }
        if !matches!(bytes.get(pos), Some(b'=' | b':')) {
            continue;
        }
        pos += 1;
        while bytes.get(pos).is_some_and(|ch| *ch == b' ' || *ch == b'\t') {
            pos += 1;
        }
        let mut end = pos;
        while let Some(ch) = text
            .get(end..)
            .and_then(|rest| rest.chars().next())
            .filter(|ch| !ch.is_whitespace())
        {
            end += ch.len_utf8();
        }
        if end > pos {
            return Some(end);
        }
    }
    if bytes.get(start..start + 7).is_some_and(|slice| {
        slice
            .iter()
            .zip(b"bearer ")
            .all(|(lhs, rhs)| lhs.eq_ignore_ascii_case(rhs))
    }) {
        let mut end = start + 7;
        while let Some(ch) = text
            .get(end..)
            .and_then(|rest| rest.chars().next())
            .filter(|ch| !ch.is_whitespace())
        {
            end += ch.len_utf8();
        }
        if end > start + 7 {
            return Some(end);
        }
    }
    None
}

fn mask_value(v: &mut Value) {
    match v {
        Value::String(s) => *s = mask_secrets(s),
        Value::Array(a) => a.iter_mut().for_each(mask_value),
        Value::Object(o) => o.values_mut().for_each(mask_value),
        _ => {}
    }
}

fn run(home: &Path, q: &Query) -> Value {
    use std::fmt::Write as _;

    let rdir = home.join("receipts");
    if !rdir.is_dir() {
        return json!({
            "tool": "precedent",
            "summary": format!("Operator receipts not found at {}", rdir.display()),
            "items": [],
            "skipped_lines": 0
        });
    }
    let (recs, skipped, chain) = read_receipts(home, q.cutoff);
    let permits = load_permits(home);
    let mut hits: Vec<(i64, usize, Value)> = recs
        .into_iter()
        .filter(|(_, _, rec)| keep(rec, q))
        .map(|(ts, seq, rec)| (ts, seq, build_item(&rec, &permits)))
        .collect();
    let stops = hits
        .iter()
        .filter(|(_, _, i)| i["decision"] == "STOP")
        .count();
    let allowed = hits
        .iter()
        .filter(|(_, _, i)| i["decision"] == "ALLOW" && i["via"] == "permit")
        .count();
    hits.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)));
    let mut summary = format!(
        "{} stop{} in the last {}",
        stops,
        if stops == 1 { "" } else { "s" },
        q.label
    );
    if allowed > 0 {
        let _ = write!(
            summary,
            ", {} permit{} used",
            allowed,
            if allowed == 1 { "" } else { "s" }
        );
    }
    let mut out = json!({
        "tool": "precedent",
        "summary": summary,
        "items": hits.into_iter().map(|(_, _, i)| i).take(q.limit).collect::<Vec<_>>(),
        "skipped_lines": skipped,
        "chain": chain.to_json(),
    });
    if let Some(first) = chain.breaks.first()
        && let Some(obj) = out.as_object_mut()
    {
        obj.insert(
            "warning".to_string(),
            json!(format!(
            "The receipt chain is broken at {first} ({} break{} in the files read): a receipt was edited, removed or reordered after the gate wrote it, or another writer forked the chain. Treat these records as unverified and run `operator-gate verify`.",
            chain.breaks.len(),
            if chain.breaks.len() == 1 { "" } else { "s" }
            )),
        );
    }
    out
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
            let mut r_args = raw.clone();
            if let Some(obj) = r_args.as_object_mut() {
                obj.remove("query");
                obj.insert(
                    "action".to_string(),
                    json!(if query_type == "receipt" {
                        "get"
                    } else {
                        query_type
                    }),
                );
            }
            crate::tools::receipt::execute(storage, Some(r_args)).await
        }
        "forgotten_lesson" => {
            let mut f_args = raw.clone();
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
            let storage_guard = storage.clone();
            let findings = tokio::task::spawn_blocking(move || {
                let mut results = Vec::new();
                let mut seen = std::collections::HashSet::new();
                if let Some(audit_rows) =
                    crate::strata_memory::secret_audit_records(storage_guard.as_ref())
                {
                    for row in audit_rows {
                        let record_kind = match row.kind {
                            crate::strata_memory::AuditKind::Memory => "memory",
                            crate::strata_memory::AuditKind::Intention => "intention",
                        };
                        for text in &row.texts {
                            for finding in vestige_core::scan_secrets(text) {
                                let key = format!("{}:{}", row.id, finding.fingerprint);
                                if seen.insert(key) {
                                    results.push(json!({
                                        "node_id": row.id,
                                        "record_kind": record_kind,
                                        "retired": row.retired,
                                        "kind": format!("{:?}", finding.kind),
                                        "confidence": format!("{:?}", finding.confidence),
                                        "fingerprint": finding.fingerprint,
                                    }));
                                }
                            }
                        }
                    }
                } else if let Ok(nodes) = storage_guard.get_all_nodes(i32::MAX, 0) {
                    for node in nodes {
                        for text in std::iter::once(&node.content).chain(node.tags.iter()) {
                            for finding in vestige_core::scan_secrets(text) {
                                let key = format!("{}:{}", node.id, finding.fingerprint);
                                if seen.insert(key) {
                                    results.push(json!({
                                        "node_id": node.id,
                                        "record_kind": "memory",
                                        "retired": false,
                                        "kind": format!("{:?}", finding.kind),
                                        "confidence": format!("{:?}", finding.confidence),
                                        "fingerprint": finding.fingerprint,
                                    }));
                                }
                            }
                        }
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
            let snap = vestige_hook::rules::load_snapshot(storage.data_dir());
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
            let snap = vestige_hook::rules::load_snapshot(storage.data_dir());
            let engine = vestige_hook::rules::RuleEngine::new(&snap);
            let violations = engine.evaluate_text(text, surface);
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
            let q = parse_query(Some(raw))?;
            Ok(run(&operator_home(), &q))
        }
        "reopen_triangle" => crate::tools::reopen_triangle::execute(storage, Some(raw)),
        other => Err(format!("unknown precedent query '{other}'")),
    }
}

/// The same reader with a wider cap, for the dashboard: it draws every stop
/// in a window, not one page of them. Agents keep the 50-record page.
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
