use super::*;

pub(super) fn derive_runtime(rec: &Value) -> Option<String> {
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
            let ch = s
                .get(i..)
                .and_then(|rest| rest.chars().next())
                .unwrap_or('?');
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

pub(super) fn boundary_before(s: &str, i: usize) -> bool {
    s.get(..i)
        .unwrap_or("")
        .chars()
        .next_back()
        .is_none_or(|c| !(c.is_ascii_alphanumeric() || c == '_'))
}

pub(super) fn secret_at(text: &str, start: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    let tail = text.get(start..)?;
    if !boundary_before(text, start) {
        return None;
    }
    for pat in ["sk_live_", "rk_live_", "ghp_", "sk-"] {
        if tail.starts_with(pat) {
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
    if tail.starts_with("AKIA") {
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
    for name in [
        "api_key", "api-key", "apikey", "token", "secret", "password",
    ] {
        let nb = name.as_bytes();
        if !bytes
            .get(start..start + nb.len())
            .is_some_and(|s| s.eq_ignore_ascii_case(nb))
        {
            continue;
        }
        let mut pos = start + nb.len();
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
            .and_then(|r| r.chars().next())
            .filter(|ch| !ch.is_whitespace())
        {
            end += ch.len_utf8();
        }
        if end > pos {
            return Some(end);
        }
    }
    if bytes
        .get(start..start + 7)
        .is_some_and(|s| s.eq_ignore_ascii_case(b"bearer "))
    {
        let mut end = start + 7;
        while let Some(ch) = text
            .get(end..)
            .and_then(|r| r.chars().next())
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

pub(super) fn mask_value(v: &mut Value) {
    match v {
        Value::String(s) => *s = mask_secrets(s),
        Value::Array(a) => a.iter_mut().for_each(mask_value),
        Value::Object(o) => o.values_mut().for_each(mask_value),
        _ => {}
    }
}

pub(super) fn run(home: &Path, q: &Query) -> Value {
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
        .filter(|(_, _, i)| i.get("decision").and_then(Value::as_str) == Some("STOP"))
        .count();
    let allowed = hits
        .iter()
        .filter(|(_, _, i)| {
            i.get("decision").and_then(Value::as_str) == Some("ALLOW")
                && i.get("via").and_then(Value::as_str) == Some("permit")
        })
        .count();
    hits.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)));
    let mut summary = format!(
        "{stops} stop{} in the last {}",
        if stops == 1 { "" } else { "s" },
        q.label
    );
    if allowed > 0 {
        let _ = write!(
            summary,
            ", {allowed} permit{} used",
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

pub(super) fn push_secret_findings<'a>(
    results: &mut Vec<Value>,
    seen: &mut HashSet<String>,
    node_id: &str,
    record_kind: &str,
    retired: bool,
    texts: impl IntoIterator<Item = &'a String>,
) {
    for text in texts {
        for finding in vestige_core::scan_secrets(text) {
            if seen.insert(format!("{node_id}:{}", finding.fingerprint)) {
                results.push(json!({
                    "node_id": node_id,
                    "record_kind": record_kind,
                    "retired": retired,
                    "kind": format!("{:?}", finding.kind),
                    "confidence": format!("{:?}", finding.confidence),
                    "fingerprint": finding.fingerprint,
                }));
            }
        }
    }
}
