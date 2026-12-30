use super::*;

pub(super) fn stub(body: &str, id: &str, held: &Held) -> String {
    let opening = trim_chars(body, FOLD_OPENING);
    format!(
        "{}… [held since turn {} via {}; recall(id='{id}', detail_level='full') unfolds it]",
        opening.trim_end(),
        held.turn,
        held.via
    )
}

pub(in crate::tools) fn sha256_hex(s: &str) -> String {
    let digest = sha2::Sha256::digest(s.as_bytes());
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest {
        let _ = write!(out, "{b:02x}");
    }
    out
}

pub(in crate::tools) fn sha256_prefix(s: &str, len: usize) -> String {
    trim_chars(&sha256_hex(s), len)
}

pub(in crate::tools) fn trim_chars(s: &str, max: usize) -> String {
    s.chars().take(max).collect()
}

pub(in crate::tools) fn now_rfc3339_secs() -> String {
    Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true)
}

pub(in crate::tools) fn usize_to_u64(n: usize) -> u64 {
    u64::try_from(n).unwrap_or(u64::MAX)
}

pub(in crate::tools) fn cap_vec_tail<T>(list: &mut Vec<T>, cap: usize) {
    if list.len() > cap {
        list.drain(..list.len() - cap);
    }
}

pub(in crate::tools) fn v_str<'a>(v: &'a Value, keys: &[&str]) -> Option<&'a str> {
    keys.iter().find_map(|k| v.get(*k).and_then(Value::as_str))
}

pub(super) fn fingerprint(body: &str) -> String {
    sha256_prefix(body, 16)
}

pub(in crate::tools) fn is_hex(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_hexdigit())
}

pub(in crate::tools) fn is_memory_id(s: &str) -> bool {
    if let Some(rest) = s.strip_prefix("mem-") {
        return rest.len() == 16 && is_hex(rest);
    }
    s.len() == 36
        && s.char_indices().all(|(i, c)| {
            if matches!(i, 8 | 13 | 18 | 23) {
                c == '-'
            } else {
                c.is_ascii_hexdigit()
            }
        })
}

pub(super) fn is_digest(s: &str) -> bool {
    s.len() == 64 && is_hex(s)
}

pub(in crate::tools) fn is_rule(s: &str) -> bool {
    let mut chars = s.chars();
    matches!(chars.next(), Some(c) if c.is_ascii_alphanumeric())
        && s.len() <= 64
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'))
}

// ---------------------------------------------------------------------------
// Input
// ---------------------------------------------------------------------------

#[derive(Default, Debug, Clone)]
pub(super) struct Input {
    pub(super) action: String,
    pub(super) event: String,
    pub(super) session: String,
    pub(super) host: String,
    pub(super) tool: String,
    pub(super) call: String,
    pub(super) agent: String,
    pub(super) command: String,
    pub(super) source: String,
    pub(super) format: String,
    pub(super) since: String,
    pub(super) error: String,
    pub(super) exit_code: Option<i64>,
    pub(super) interrupt: bool,
    pub(super) file: String,
    pub(super) cwd: String,
    pub(super) summary: String,
    pub(super) trigger: String,
    pub(super) stdout: String,
    pub(super) stderr: String,
    pub(super) error_raw: String,
    pub(super) background: bool,
    pub(super) prompt: String,
    pub(super) last_assistant_message: String,
    pub(super) stop_hook_active: bool,
    #[allow(
        clippy::struct_field_names,
        reason = "matches Claude Code hook JSON field names"
    )]
    pub(super) tool_input: Value,
    pub(super) tool_response: Value,
    pub(super) tool_calls: Value,
    #[expect(dead_code, reason = "deserialized from IDE hook JSON payload")]
    pub(super) from_model: String,
    pub(super) to_model: String,
    pub(super) worktree_path: String,
    pub(super) open_intentions: Value,
    pub(super) no_enforce: bool,
    pub(super) completed_tools: Vec<String>,
    pub(super) command_unreadable: bool,
    pub(super) strict_workflow_override: Option<bool>,
    pub(super) synthetic_probe: bool,
}

pub(super) fn is_unfilled_placeholder(t: &str) -> bool {
    t.starts_with("${")
        && t.ends_with('}')
        && t.len() > 3
        && t[2..t.len() - 1]
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
}

pub(super) fn json_field(args: &Value, key: &str) -> Value {
    args.get(key).map_or(Value::Null, |v| decode_json(v, 0))
}

pub(super) fn decode_json(v: &Value, depth: u8) -> Value {
    if depth > 2 {
        return v.clone();
    }
    match v {
        Value::String(s) => {
            let t = s.trim();
            if is_unfilled_placeholder(t) {
                return Value::Null;
            }
            if (t.starts_with('{') || t.starts_with('['))
                && t.len() <= 1 << 20
                && let Ok(parsed) = serde_json::from_str::<Value>(t)
            {
                return decode_json(&parsed, depth + 1);
            }
            v.clone()
        }
        Value::Array(rows) => {
            let texts: Vec<&str> = rows
                .iter()
                .filter(|r| v_str(r, &["type"]) == Some("text"))
                .filter_map(|r| v_str(r, &["text"]))
                .collect();
            if texts.len() == 1
                && texts.len() == rows.len()
                && let Some(&first_text) = texts.first()
            {
                let parsed = decode_json(&Value::String(first_text.to_string()), depth + 1);
                if parsed.is_object() {
                    return parsed;
                }
            }
            v.clone()
        }
        Value::Object(map) => {
            if let Some(inner) = map.get("structuredContent").filter(|x| x.is_object()) {
                return inner.clone();
            }
            if let Some(content) = map.get("content").filter(|x| x.is_array()) {
                let parsed = decode_json(content, depth + 1);
                if map.len() == 1 && parsed.is_object() {
                    return parsed;
                }
                if let Value::Object(mut inner) = parsed {
                    for (k, val) in map {
                        if k != "content" {
                            inner.entry(k.clone()).or_insert_with(|| val.clone());
                        }
                    }
                    return Value::Object(inner);
                }
            }
            v.clone()
        }
        _ => v.clone(),
    }
}

pub(super) fn raw(args: &Value, keys: &[&str]) -> String {
    for k in keys {
        if let Some(s) = args.pointer(k).and_then(Value::as_str) {
            let t = s.trim();
            if t.is_empty() || is_unfilled_placeholder(t) {
                continue;
            }
            return s.to_string();
        }
    }
    String::new()
}

pub(super) fn field(args: &Value, keys: &[&str]) -> String {
    for k in keys {
        if let Some(s) = args.get(*k).and_then(Value::as_str) {
            let t = s.trim();
            if !t.is_empty() && !is_unfilled_placeholder(t) {
                return t.to_string();
            }
        }
    }
    String::new()
}

pub(super) fn clipped_text(args: &Value, keys: &[&str], max_chars: usize) -> String {
    for k in keys {
        if let Some(s) = args.get(*k).and_then(Value::as_str) {
            let t = s.trim();
            if !t.is_empty() && !is_unfilled_placeholder(t) {
                return trim_chars(s, max_chars);
            }
        }
    }
    String::new()
}

pub(super) fn is_true(a: &Value, bool_keys: &[&str], str_keys: &[&str]) -> bool {
    bool_keys
        .iter()
        .any(|k| a.get(*k).and_then(Value::as_bool) == Some(true))
        || str_keys.iter().any(|k| {
            a.get(*k).and_then(Value::as_str).is_some_and(|s| {
                let t = s.trim();
                t.eq_ignore_ascii_case("true") || t == "1"
            })
        })
}

pub(super) fn command_from_val(v: &Value) -> (String, bool) {
    match v {
        Value::String(s) => {
            let t = s.trim();
            if !t.is_empty() && !is_unfilled_placeholder(t) {
                (t.to_string(), false)
            } else {
                (String::new(), false)
            }
        }
        Value::Array(items) => {
            if items.is_empty() {
                return (String::new(), true);
            }
            let mut parts = Vec::with_capacity(items.len());
            for item in items {
                let Some(s) = item.as_str() else {
                    return (String::new(), true);
                };
                parts.push(s);
            }
            if parts.len() == 3 {
                let exe = parts.first().map_or_default(|p| {
                    p.rsplit(['/', '\\'])
                        .next()
                        .unwrap_or(p)
                        .to_ascii_lowercase()
                });
                let flag = parts.get(1).copied().unwrap_or("");
                if (matches!(exe.as_str(), "bash" | "sh" | "zsh" | "dash" | "bash.exe")
                    && matches!(flag, "-lc" | "-c" | "-cl"))
                    || (matches!(
                        exe.as_str(),
                        "pwsh" | "powershell" | "pwsh.exe" | "powershell.exe"
                    ) && flag.eq_ignore_ascii_case("-command"))
                    || (matches!(exe.as_str(), "cmd" | "cmd.exe")
                        && flag.eq_ignore_ascii_case("/c"))
                {
                    let inner = parts.get(2).copied().unwrap_or("").trim();
                    return if inner.is_empty() {
                        (String::new(), true)
                    } else {
                        (inner.to_string(), false)
                    };
                }
            }
            let joined = parts.join(" ").trim().to_string();
            if joined.is_empty() {
                (String::new(), true)
            } else {
                (joined, false)
            }
        }
        Value::Null => (String::new(), false),
        _ => (String::new(), true),
    }
}

pub(super) fn parse_i64_val(v: &Value) -> Option<i64> {
    v.as_i64()
        .or_else(|| v.as_str().and_then(|s| s.trim().parse::<i64>().ok()))
}

pub(super) fn error_text_from_obj(obj: &Value) -> String {
    for k in ["error", "error_message", "errorMessage"] {
        if let Some(v) = obj.get(k) {
            if let Some(s) = v.as_str() {
                let t = s.trim();
                if !t.is_empty() && !is_unfilled_placeholder(t) {
                    return t.to_string();
                }
            } else if let Some(msg) = v.get("message").and_then(Value::as_str) {
                let t = msg.trim();
                if !t.is_empty() && !is_unfilled_placeholder(t) {
                    return t.to_string();
                }
            }
        }
    }
    String::new()
}
