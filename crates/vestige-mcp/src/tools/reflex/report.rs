use super::*;

// ---------------------------------------------------------------------------
// The Hook Ledger
// ---------------------------------------------------------------------------

pub(super) fn ledger_digest(row: &Value) -> String {
    let mut body = row.clone();
    if let Some(o) = body.as_object_mut() {
        o.remove("digest");
    }
    sha256_hex(&body.to_string())
}

pub(super) fn last_ledger_digest(path: &Path) -> Option<String> {
    let text = std::fs::read_to_string(path).ok()?;
    let line = text.lines().rev().find(|l| !l.trim().is_empty())?;
    v_str(&serde_json::from_str::<Value>(line).ok()?, &["digest"]).map(str::to_string)
}

pub(super) struct PendingLedgerWrite {
    pub(super) dir: PathBuf,
    pub(super) line: String,
}

pub(super) fn prepare_ledger_write(
    g: &mut Global,
    inp: &Input,
    chars: usize,
    told: &[String],
    wrote: &[Value],
    ms: u128,
    extra: Value,
) -> PendingLedgerWrite {
    let mut row = json!({
        "v": 1,
        "ts": now_rfc3339_secs(),
        "event": inp.event,
        "session": inp.session,
        "host": inp.host,
        "tool": inp.tool,
        "call": inp.call,
        "chars": chars,
        "told": told,
        "wrote": wrote,
        "pending": g.p.pending.len(),
        "chainBreaks": g.p.chain_breaks,
        "ms": u64::try_from(ms).unwrap_or(u64::MAX),
        "prev": g.p.ledger_tip.clone().unwrap_or_else(|| "0".repeat(64)),
    });
    if !inp.agent.is_empty()
        && let Some(o) = row.as_object_mut()
    {
        o.insert("agent".to_string(), json!(inp.agent));
    }
    if let (Some(o), Value::Object(more)) = (row.as_object_mut(), extra) {
        for (k, v) in more {
            o.insert(k, v);
        }
    }
    let digest = ledger_digest(&row);
    if let Some(o) = row.as_object_mut() {
        o.insert("digest".to_string(), json!(digest));
    }
    g.p.ledger_tip = Some(digest);
    PendingLedgerWrite {
        dir: g.dir.clone(),
        line: format!("{row}\n"),
    }
}

pub(super) fn flush_ledger_write(pending: &PendingLedgerWrite) -> std::io::Result<()> {
    std::fs::create_dir_all(&pending.dir)?;
    let path = pending.dir.join("ledger.jsonl");
    if std::fs::metadata(&path).is_ok_and(|m| m.len() > LEDGER_ROTATE_BYTES) {
        std::fs::rename(&path, pending.dir.join("ledger.jsonl.1"))?;
    }
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)?;
    f.write_all(pending.line.as_bytes())?;
    Ok(())
}

pub(super) fn parse_since(s: &str) -> Option<i64> {
    let t = s.trim();
    if t.is_empty() {
        return Some(86_400);
    }
    let unit = t.chars().last()?;
    let num = t.strip_suffix(unit)?;
    let mult = match unit {
        'm' => 60,
        'h' => 3600,
        'd' => 86_400,
        'w' => 604_800,
        _ => return None,
    };
    num.trim().parse::<i64>().ok().map(|n| n * mult)
}

pub(super) fn ledger_view(storage: &Arc<Storage>, inp: &Input) -> Value {
    ledger_at(&storage.data_dir().join("reflex"), &inp.since)
}

pub fn report(data_dir: &Path, since: &str) -> Value {
    let dir = data_dir.join("reflex");
    let mut view = ledger_at(&dir, since);
    let state_res = load_enveloped_state::<Persisted>(&dir.join("state.json"));
    let state_err = state_res.as_ref().err().cloned();
    let state = state_res.ok().flatten();
    let heartbeat = match std::fs::read_to_string(dir.join("heartbeat")) {
        Ok(t) => t.trim().parse::<i64>().ok(),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
        Err(err) => {
            tracing::warn!(error = %err, "reflex report could not read heartbeat");
            None
        }
    };
    if let Some(o) = view.as_object_mut() {
        o.insert(
            "receipts".into(),
            match (state, state_err) {
                (Some(p), _) => json!({
                    "linesRead": p.lines_read,
                    "chainBreaks": p.chain_breaks,
                    "filesTracked": p.files.len(),
                    "stopsRecorded": p.done.len(),
                    "rules": p.rules.len(),
                    "openStops": p.open.len(),
                    "pending": p.pending.len(),
                }),
                (None, Some(err)) => json!({"error": err}),
                (None, None) => json!({"note": "reflex has not run against this store yet"}),
            },
        );
        o.insert(
            "lastFiringSecondsAgo".into(),
            json!(heartbeat.map(|h| Utc::now().timestamp() - h)),
        );
    }
    view
}

pub(super) fn ledger_at(dir: &Path, since: &str) -> Value {
    let path = dir.join("ledger.jsonl");
    let since_label = if since.is_empty() { "24h" } else { since };
    let Some(window) = parse_since(since) else {
        return json!({"error": "invalid since: use forms like 30m, 24h, 7d"});
    };
    let cutoff = Utc::now().timestamp() - window;
    let text = std::fs::read_to_string(&path).unwrap_or_default();
    let mut prev: Option<String> = None;
    let (mut checked, mut breaks, mut firings) = (0usize, 0usize, 0usize);
    let (mut chars, mut stops, mut resolutions, mut told, mut folds, mut saved) =
        (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut injected, mut skipped, mut dropped, mut duplicates) = (0u64, 0u64, 0u64, 0u64);
    let mut by_event: BTreeMap<String, u64> = BTreeMap::new();
    let mut saved_by_tool: BTreeMap<String, u64> = BTreeMap::new();
    let mut sessions: Vec<String> = Vec::new();
    let mut last: VecDeque<Value> = VecDeque::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let Ok(row) = serde_json::from_str::<Value>(line) else {
            breaks += 1;
            prev = None;
            continue;
        };
        checked += 1;
        let stored = v_str(&row, &["digest"]).unwrap_or_default().to_string();
        let linked = prev
            .as_deref()
            .is_none_or(|p| v_str(&row, &["prev"]) == Some(p));
        if !linked || ledger_digest(&row) != stored {
            breaks += 1;
        }
        prev = Some(stored);
        let ts = v_str(&row, &["ts"])
            .and_then(|t| DateTime::parse_from_rfc3339(t).ok())
            .map_or(0, |t| t.timestamp());
        if ts < cutoff {
            continue;
        }
        firings += 1;
        chars += row.get("chars").and_then(Value::as_u64).unwrap_or(0);
        *by_event
            .entry(v_str(&row, &["event"]).unwrap_or("").to_string())
            .or_default() += 1;
        let count = |k: &str| {
            row.get(k)
                .and_then(Value::as_array)
                .map_or(0, |a| usize_to_u64(a.len()))
        };
        told += count("told");
        for w in row
            .get("wrote")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default()
        {
            if w.get("new").and_then(Value::as_bool) == Some(true) {
                match v_str(&w, &["kind"]) {
                    Some("stop") => stops += 1,
                    Some("resolution") => resolutions += 1,
                    _ => {}
                }
            }
        }
        if let Some(f) = row.get("fold") {
            folds += 1;
            let before = f.get("originalChars").and_then(Value::as_u64).unwrap_or(0);
            let after = row
                .get("sentChars")
                .and_then(Value::as_u64)
                .unwrap_or(before);
            let cut = before.saturating_sub(after);
            saved += cut;
            *saved_by_tool
                .entry(v_str(&row, &["tool"]).unwrap_or("").to_string())
                .or_default() += cut;
        }
        injected += count("injected");
        skipped += count("skipped");
        dropped += count("dropped");
        if row.get("duplicate").and_then(Value::as_bool) == Some(true) {
            duplicates += 1;
        }
        if let Some(s) = v_str(&row, &["session"]).filter(|s| !s.is_empty())
            && !sessions.iter().any(|x| x == s)
        {
            sessions.push(s.to_string());
        }
        last.push_back(row);
        if last.len() > 10 {
            last.pop_front();
        }
    }
    json!({
        "ledger": path.display().to_string(),
        "since": since_label,
        "firings": firings,
        "byEvent": by_event,
        "charsTold": chars,
        "stopsTold": told,
        "stopsRecorded": stops,
        "resolutionsRecorded": resolutions,
        "context": {
            "folds": folds,
            "charsSaved": saved,
            "charsSavedByTool": saved_by_tool,
            "injected": injected,
            "skippedAlreadyHeld": skipped,
            "droppedForTurnBudget": dropped,
            "duplicateFiringsDropped": duplicates,
        },
        "sessions": sessions.len(),
        "chain": {
            "status": if checked == 0 { "empty" } else if breaks == 0 { "ok" } else { "broken" },
            "linesChecked": checked,
            "breaks": breaks,
            "integrity": "reference_digest_not_signature",
        },
        "recent": last,
    })
}
