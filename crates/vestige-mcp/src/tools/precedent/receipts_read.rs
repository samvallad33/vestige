use super::{
    ChainCheck, DateTime, Days, Local, NaiveDate, PERMIT_NOTE, Path, PathBuf, Query, Value,
    derive_runtime, file_name, gate_digest, json, last_digest, mask_value, ts_unix,
};

pub(super) fn read_receipts(
    home: &Path,
    cutoff: i64,
) -> (Vec<(i64, usize, Value)>, usize, ChainCheck) {
    let Ok(rd) = std::fs::read_dir(home.join("receipts")) else {
        return (Vec::new(), 0, ChainCheck::default());
    };
    let mut files: Vec<PathBuf> = rd
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "jsonl"))
        .collect();
    files.sort();
    let all = files.clone();
    if let Some(first) = DateTime::from_timestamp(cutoff, 0).map(|t| t.date_naive() - Days::new(1))
    {
        files.retain(|p| {
            p.file_stem()
                .and_then(|s| s.to_str())
                .and_then(|s| NaiveDate::parse_from_str(s, "%Y-%m-%d").ok())
                .is_none_or(|day| day >= first)
        });
    }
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

pub(super) fn load_permits(home: &Path) -> Vec<Value> {
    let Ok(rd) = std::fs::read_dir(home.join("permits")) else {
        return Vec::new();
    };
    let mut entries: Vec<_> = rd.filter_map(Result::ok).collect();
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

pub(super) fn find_permit<'a>(permits: &'a [Value], rec: &Value) -> Option<&'a Value> {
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

pub(super) fn normalize_cwd_for_match(raw: &str) -> String {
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

pub(super) fn cwd_matches_prefix(candidate: &str, want: &str) -> bool {
    let c_norm = normalize_cwd_for_match(candidate);
    let w_norm = normalize_cwd_for_match(want);
    if w_norm.is_empty() || c_norm == w_norm {
        return true;
    }
    let prefix = if w_norm.ends_with('/') {
        w_norm
    } else {
        format!("{w_norm}/")
    };
    c_norm.starts_with(&prefix)
}

pub(super) fn keep(rec: &Value, q: &Query) -> bool {
    let d = rec.get("decision").and_then(Value::as_str).unwrap_or("");
    let decision_ok = match &q.decisions {
        Some(set) => set.iter().any(|x| x == d),
        None => !d.is_empty(),
    };
    if !decision_ok {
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

pub(super) fn build_item(rec: &Value, permits: &[Value]) -> Value {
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
        if !has_runtime && let Some(rt) = derive_runtime(rec) {
            obj.insert("runtime".to_string(), json!(rt));
        }
        if let Some(p) = find_permit(permits, rec) {
            obj.insert("permit".to_string(), p.clone());
        }
    }
    mask_value(&mut item);
    item
}
