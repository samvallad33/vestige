use super::*;

pub(super) fn build_sanhedrin_telemetry(state_dir: &FsPath, days: i64) -> Value {
    let cutoff = Utc::now() - Duration::days(days);
    let mut by_verdict = Map::new();
    for verdict in ["PASS", "NOTE", "CAUTION", "VETO", "APPEALED"] {
        by_verdict.insert(verdict.to_string(), Value::from(0));
    }
    let mut by_class: BTreeMap<String, i64> = BTreeMap::new();
    let mut daily: BTreeMap<String, Map<String, Value>> = BTreeMap::new();
    let mut total_runs = 0i64;
    let mut last_run_at: Option<DateTime<Utc>> = None;

    for path in bounded_receipt_entries(&state_dir.join("receipts"), cutoff) {
        let Ok(raw) = fs::read_to_string(&path) else {
            continue;
        };
        let Ok(receipt) = serde_json::from_str::<Value>(&raw) else {
            continue;
        };
        let Some(created_at) = parse_sanhedrin_timestamp(receipt.get("createdAt")) else {
            continue;
        };
        if created_at < cutoff {
            continue;
        }
        total_runs += 1;
        if last_run_at.is_none_or(|last| created_at > last) {
            last_run_at = Some(created_at);
        }
        let verdict = receipt
            .get("verdictBar")
            .and_then(Value::as_str)
            .unwrap_or("NOTE")
            .to_ascii_uppercase();
        increment_json_counter(&mut by_verdict, &verdict);

        let day = created_at.date_naive().to_string();
        let bucket = daily.entry(day.clone()).or_insert_with(|| {
            let mut map = Map::new();
            map.insert("date".to_string(), Value::String(day));
            for key in [
                "total", "pass", "note", "caution", "veto", "appealed", "failOpen",
            ] {
                map.insert(key.to_string(), Value::from(0));
            }
            map
        });
        increment_json_counter(bucket, "total");
        let bucket_key = match verdict.as_str() {
            "PASS" => "pass",
            "CAUTION" => "caution",
            "VETO" => "veto",
            "APPEALED" => "appealed",
            _ => "note",
        };
        increment_json_counter(bucket, bucket_key);

        if let Some(claims) = receipt.get("claims").and_then(Value::as_array) {
            for claim in claims {
                let class = known_sanhedrin_class(
                    claim
                        .get("class")
                        .and_then(Value::as_str)
                        .unwrap_or("UNKNOWN"),
                );
                *by_class.entry(class).or_insert(0) += 1;
            }
        }
    }

    json!({
        "days": days,
        "stateDir": state_dir,
        "totalRuns": total_runs,
        "byVerdict": by_verdict,
        "byClass": by_class,
        "appeals": count_jsonl_since(&state_dir.join("appeals.jsonl"), cutoff, false),
        "failOpen": count_jsonl_since(&state_dir.join("fail-open.jsonl"), cutoff, true),
        "truncated": total_runs >= 5_000,
        "lastRunAt": opt_rfc3339(last_run_at.as_ref()),
        "daily": daily.into_values().map(Value::Object).collect::<Vec<_>>(),
    })
}

pub async fn appeal_sanhedrin(
    State(state): State<AppState>,
    Json(req): Json<SanhedrinAppealRequest>,
) -> Result<Json<Value>, ApiError> {
    let reason = req.reason.trim().to_ascii_lowercase();
    if !matches!(reason.as_str(), "stale" | "wrong" | "too_strict") {
        return Err(StatusCode::BAD_REQUEST.into());
    }

    let state_dir = sanhedrin_state_dir();
    let latest_path = state_dir.join("latest.json");
    if let Ok(meta) = fs::symlink_metadata(&latest_path)
        && meta.file_type().is_symlink()
    {
        return Err(StatusCode::FORBIDDEN.into());
    }
    let raw = match fs::read_to_string(&latest_path) {
        Ok(raw) => raw,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Err(StatusCode::NOT_FOUND.into());
        }
        Err(_) => return Err(StatusCode::INTERNAL_SERVER_ERROR.into()),
    };

    let mut receipt: Value = serde_json::from_str(&raw).map_err(|_| StatusCode::BAD_REQUEST)?;
    let original_receipt = receipt.clone();
    let note = req.note.unwrap_or_default();
    let receipt_id = receipt
        .get("id")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    let receipt_id_ref = receipt_id.as_deref().ok_or(StatusCode::BAD_REQUEST)?;
    let _ = sanitize_receipt_id(receipt_id_ref)?;
    if req.receipt_id.as_deref().ok_or(StatusCode::BAD_REQUEST)? != receipt_id_ref
        || receipt.get("verdictBar").and_then(Value::as_str) != Some("VETO")
    {
        return Err(StatusCode::CONFLICT.into());
    }
    let claim = mark_sanhedrin_claim(&mut receipt, &reason, &note, req.claim_id.as_deref())?;

    let appeal = json!({
        "timestamp": Utc::now().to_rfc3339(),
        "receiptId": receipt_id.as_deref(),
        "claimId": claim.get("id").and_then(Value::as_str),
        "claimFingerprint": claim.get("fingerprint").and_then(Value::as_str),
        "claim": claim.get("text").and_then(Value::as_str),
        "reason": &reason,
        "note": &note,
        "status": "active",
    });

    if let Some(obj) = receipt.as_object_mut() {
        obj.insert("overall".to_string(), json!("appealed"));
        obj.insert("verdictBar".to_string(), json!("APPEALED"));
        obj.insert(
            "summary".to_string(),
            json!(format!("Appealed as {reason}.")),
        );
    }
    save_sanhedrin_receipt(&state_dir, &receipt)?;
    if let Err(err) = append_sanhedrin_appeal(&state_dir, &appeal) {
        let _ = save_sanhedrin_receipt(&state_dir, &original_receipt);
        return Err(err.into());
    }

    state.emit(VestigeEvent::HookVerdictRecorded {
        hook: "sanhedrin".to_string(),
        verdict: "APPEALED".to_string(),
        phase: "appeal".to_string(),
        reason,
        receipt_id,
        timestamp: Utc::now(),
    });

    Ok(Json(json!({ "appeal": appeal, "receipt": receipt })))
}

pub(super) fn sanhedrin_state_dir() -> PathBuf {
    std::env::var_os("VESTIGE_SANHEDRIN_STATE_DIR")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".vestige/sanhedrin"))
        })
        .unwrap_or_else(|| PathBuf::from(".vestige/sanhedrin"))
}

pub(super) fn parse_sanhedrin_timestamp(value: Option<&Value>) -> Option<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(value?.as_str()?)
        .map(|dt| dt.with_timezone(&Utc))
        .ok()
}

pub(super) fn bounded_receipt_entries(
    receipts_dir: &FsPath,
    cutoff: DateTime<Utc>,
) -> Vec<PathBuf> {
    let Ok(read_dir) = fs::read_dir(receipts_dir) else {
        return Vec::new();
    };
    let mut entries: Vec<(Option<DateTime<Utc>>, PathBuf)> = read_dir
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                return None;
            }
            let meta = fs::symlink_metadata(&path).ok()?;
            if meta.file_type().is_symlink() || !meta.is_file() || meta.len() > 256 * 1024 {
                return None;
            }
            let modified = meta.modified().ok().map(DateTime::<Utc>::from);
            if modified.is_some_and(|mtime| mtime < cutoff) {
                return None;
            }
            Some((modified, path))
        })
        .collect();
    entries.sort_by(|(l, _), (r, _)| r.cmp(l));
    entries.into_iter().take(5_000).map(|(_, p)| p).collect()
}

pub(super) fn increment_json_counter(map: &mut Map<String, Value>, key: &str) {
    let current = map.get(key).and_then(Value::as_i64).unwrap_or(0);
    map.insert(key.to_string(), Value::from(current + 1));
}

pub(super) fn count_jsonl_since(path: &FsPath, cutoff: DateTime<Utc>, distinct_run: bool) -> i64 {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return 0;
    };
    if meta.file_type().is_symlink() || !meta.is_file() || meta.len() > 2 * 1024 * 1024 {
        return 0;
    }
    let Ok(file) = fs::File::open(path) else {
        return 0;
    };
    let mut seen_runs = HashSet::new();
    let mut count = 0i64;
    for line in BufReader::new(file).lines().map_while(Result::ok) {
        let Ok(item) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        let Some(ts) = parse_sanhedrin_timestamp(item.get("timestamp")) else {
            continue;
        };
        if ts < cutoff {
            continue;
        }
        if distinct_run
            && let Some(run_id) = item.get("runId").and_then(Value::as_str)
            && !seen_runs.insert(run_id.to_string())
        {
            continue;
        }
        count += 1;
    }
    count
}

pub(super) fn known_sanhedrin_class(class: &str) -> String {
    match class {
        "receipt_lock"
        | "TECHNICAL"
        | "BIOGRAPHICAL"
        | "FINANCIAL"
        | "ACHIEVEMENT"
        | "TIMELINE"
        | "QUANTITATIVE"
        | "ATTRIBUTION"
        | "CAUSAL"
        | "COMPARATIVE"
        | "EXISTENTIAL"
        | "VAGUE-QUANTIFIER"
        | "UNVERIFIED-POSITIVE" => class.to_string(),
        _ => "OTHER".to_string(),
    }
}

pub(super) fn mark_sanhedrin_claim(
    receipt: &mut Value,
    reason: &str,
    note: &str,
    claim_id: Option<&str>,
) -> Result<Value, StatusCode> {
    let claim_id = claim_id.ok_or(StatusCode::BAD_REQUEST)?;
    let claims = receipt
        .get_mut("claims")
        .and_then(Value::as_array_mut)
        .filter(|c| !c.is_empty())
        .ok_or(StatusCode::BAD_REQUEST)?;
    let selected = claims
        .iter()
        .position(|c| c.get("id").and_then(Value::as_str) == Some(claim_id))
        .ok_or(StatusCode::NOT_FOUND)?;
    if claims
        .get(selected)
        .and_then(|c| c.get("decision"))
        .and_then(Value::as_str)
        != Some("veto")
    {
        return Err(StatusCode::CONFLICT);
    }
    let claim = claims
        .get_mut(selected)
        .and_then(Value::as_object_mut)
        .ok_or(StatusCode::BAD_REQUEST)?;
    claim.insert("decision".to_string(), json!("appealed"));
    claim.insert("evidence_state".to_string(), json!("appealed"));
    claim.insert(
        "appeal".to_string(),
        json!({
            "status": "appealed",
            "lastReason": reason,
            "note": note,
            "actions": ["stale", "wrong", "too_strict"],
        }),
    );
    Ok(Value::Object(claim.clone()))
}

pub(super) fn save_sanhedrin_receipt(
    state_dir: &FsPath,
    receipt: &Value,
) -> Result<(), StatusCode> {
    let receipts_dir = state_dir.join("receipts");
    fs::create_dir_all(&receipts_dir).map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    let rendered = render_sanhedrin_receipt_html(receipt);
    let pretty = serde_json::to_string_pretty(receipt).map_err(|_| StatusCode::BAD_REQUEST)?;
    if let Some(safe_id) = receipt
        .get("id")
        .and_then(Value::as_str)
        .map(sanitize_receipt_id)
        .transpose()?
    {
        write_atomic(
            &receipts_dir.join(format!("{safe_id}.json")),
            pretty.as_bytes(),
        )?;
        write_atomic(
            &receipts_dir.join(format!("{safe_id}.html")),
            rendered.as_bytes(),
        )?;
    }
    write_atomic(&state_dir.join("latest.json"), pretty.as_bytes())?;
    write_atomic(&state_dir.join("latest.html"), rendered.as_bytes())
}

pub(super) fn append_sanhedrin_appeal(
    state_dir: &FsPath,
    appeal: &Value,
) -> Result<(), StatusCode> {
    fs::create_dir_all(state_dir.join("receipts"))
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    let mut appeals = OpenOptions::new()
        .create(true)
        .append(true)
        .open(state_dir.join("appeals.jsonl"))
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    writeln!(appeals, "{appeal}").map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)
}

pub(super) fn sanitize_receipt_id(id: &str) -> Result<&str, StatusCode> {
    if id.is_empty()
        || !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
    {
        Err(StatusCode::BAD_REQUEST)
    } else {
        Ok(id)
    }
}

pub(super) fn write_atomic(path: &FsPath, bytes: &[u8]) -> Result<(), StatusCode> {
    let parent = path.parent().ok_or(StatusCode::INTERNAL_SERVER_ERROR)?;
    fs::create_dir_all(parent).map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    let tmp = path.with_extension(format!(
        "{}.tmp",
        Utc::now().timestamp_nanos_opt().unwrap_or_default()
    ));
    fs::write(&tmp, bytes).map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    fs::rename(&tmp, path).map_err(|_| {
        let _ = fs::remove_file(&tmp);
        StatusCode::INTERNAL_SERVER_ERROR
    })
}

pub(super) fn render_sanhedrin_receipt_html(receipt: &Value) -> String {
    let str_or = |v: &Value, k: &str, d: &'static str| {
        escape_html(v.get(k).and_then(Value::as_str).unwrap_or(d))
    };
    let verdict = str_or(receipt, "verdictBar", "PASS");
    let summary = str_or(receipt, "summary", "");
    let mut claims_html = String::new();
    if let Some(claims) = receipt.get("claims").and_then(Value::as_array) {
        for claim in claims {
            let text = str_or(claim, "text", "");
            let decision = str_or(claim, "decision", "");
            let evidence_state = str_or(claim, "evidence_state", "");
            let fix = escape_html(
                claim
                    .get("fix")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("No change required."),
            );
            let mut precedents = String::new();
            if let Some(items) = claim.get("precedent").and_then(Value::as_array) {
                for item in items {
                    let s = str_or(item, "summary", "Precedent recorded.");
                    let _ = write!(&mut precedents, "<li>{s}</li>");
                }
            }
            let _ = write!(
                &mut claims_html,
                "<section class='claim'><div class='meta'>{decision} / {evidence_state}</div><h2>{text}</h2><p><strong>Fix:</strong> {fix}</p><p><strong>Appeal:</strong> stale | wrong | too_strict</p><ul>{precedents}</ul></section>"
            );
        }
    }
    format!(
        "<!doctype html>\n<html><head><meta charset=\"utf-8\"><title>Vestige Veto Receipt</title>\n<style>\nbody{{margin:0;background:#050509;color:#e7e7f4;font-family:Inter,ui-sans-serif,system-ui;padding:32px}}\n.bar{{display:inline-flex;gap:10px;align-items:center;border:1px solid #6d5dfc66;border-radius:8px;padding:10px 14px;background:#171528}}\n.status{{font-weight:800;color:#fff;letter-spacing:.08em}}\n.claim{{margin-top:18px;border:1px solid #ffffff1a;border-radius:8px;padding:16px;background:#0e0f18}}\n.meta{{font-size:12px;color:#a8a8c8;text-transform:uppercase;letter-spacing:.08em}}\nh1{{font-size:24px;margin:18px 0 4px}} h2{{font-size:16px;line-height:1.4}} p,li{{color:#c7c7dd}}\n</style></head><body>\n<div class=\"bar\"><span>Verdict</span><span class=\"status\">{verdict}</span></div>\n<h1>Veto Receipt</h1><p>{summary}</p>{claims_html}\n</body></html>"
    )
}

pub(super) fn escape_html(value: &str) -> String {
    value
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}

#[allow(
    clippy::cast_precision_loss,
    reason = "node counts for percentage telemetry fit comfortably within f64 52-bit mantissa"
)]
pub(super) fn count_pct(part: i64, total: i64) -> f64 {
    if total > 0 {
        (part as f64 / total as f64) * 100.0
    } else {
        0.0
    }
}
