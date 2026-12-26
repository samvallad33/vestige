use super::{
    File, GENESIS_PREV, GateReceipt, GuardDecision, GuardEvalRequest, GuardEvalVerdict,
    OpenOptions, Path, PathBuf, Read, Seek, SeekFrom, TAIL_READ_BYTES, Utc, Value, Write,
    emit_pre_tool_telemetry, extract_request_candidate_paths, fs, json, resolve_home_subdir,
    sha256_hex_bytes,
};

pub fn operator_home_dir() -> PathBuf {
    resolve_home_subdir("OPERATOR_HOME", &[".operator"])
}

pub fn today_receipts_path(operator_home: &Path) -> PathBuf {
    operator_home
        .join("receipts")
        .join(format!("{}.jsonl", Utc::now().format("%Y-%m-%d")))
}

pub fn default_receipts_path() -> PathBuf {
    today_receipts_path(&operator_home_dir())
}

pub fn canonical_sha256_without_digest(val: &Value) -> String {
    fn write_canonical(v: &Value, out: &mut String, top: bool) {
        match v {
            Value::Null => out.push_str("null"),
            Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Value::Number(n) => out.push_str(&n.to_string()),
            Value::String(s) => out.push_str(&serde_json::to_string(s).unwrap_or_default()),
            Value::Array(a) => {
                out.push('[');
                for (i, x) in a.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_canonical(x, out, false);
                }
                out.push(']');
            }
            Value::Object(o) => {
                let mut keys: Vec<&String> =
                    o.keys().filter(|k| !(top && *k == "digest")).collect();
                keys.sort();
                out.push('{');
                for (i, k) in keys.into_iter().enumerate() {
                    if let Some(child) = o.get(k) {
                        if i > 0 {
                            out.push(',');
                        }
                        out.push_str(&serde_json::to_string(k).unwrap_or_default());
                        out.push(':');
                        write_canonical(child, out, false);
                    }
                }
                out.push('}');
            }
        }
    }
    let mut text = String::new();
    write_canonical(val, &mut text, true);
    sha256_hex_bytes(text.as_bytes())
}

pub fn compute_action_digest(req: &GuardEvalRequest) -> String {
    let cwd = req.cwd.as_deref().unwrap_or("").replace('\\', "/");
    let cmd = req.command.as_deref().unwrap_or("");
    let file = req.file_path.as_deref().unwrap_or("").replace('\\', "/");
    let mut extras: Vec<String> = extract_request_candidate_paths(req)
        .into_iter()
        .map(|p| p.replace('\\', "/"))
        .filter(|p| p != &file)
        .collect();
    extras.sort();
    extras.dedup();
    let preimage = if extras.is_empty() {
        format!("{}|{cwd}|{cmd}|{file}", req.tool_name)
    } else {
        format!("{}|{cwd}|{cmd}|{file}|{}", req.tool_name, extras.join(","))
    };
    let hex = sha256_hex_bytes(preimage.as_bytes());
    hex.get(..24).unwrap_or(&hex).to_string()
}

pub fn read_last_receipt_digest(path: &Path) -> String {
    let mut file = match File::open(path) {
        Ok(f) => f,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return GENESIS_PREV.to_string(),
        Err(err) => {
            tracing::error!(error = %err, path = %path.display(), "vestige-gate: unreadable receipt file (refusing silent genesis reset)");
            return format!("ERR_UNREADABLE_RECEIPT:{err}");
        }
    };
    let meta = match file.metadata() {
        Ok(m) => m,
        Err(err) => {
            tracing::error!(error = %err, path = %path.display(), "vestige-gate: receipt metadata error");
            return format!("ERR_UNREADABLE_RECEIPT:{err}");
        }
    };
    let len = meta.len();
    if len == 0 {
        return GENESIS_PREV.to_string();
    }
    let mut window = TAIL_READ_BYTES;
    loop {
        let start = len.saturating_sub(window);
        let mut raw_bytes = Vec::new();
        if let Err(err) = file
            .seek(SeekFrom::Start(start))
            .and_then(|_| file.read_to_end(&mut raw_bytes))
        {
            tracing::error!(error = %err, path = %path.display(), "vestige-gate: receipt tail read error");
            return format!("ERR_UNREADABLE_RECEIPT:{err}");
        }
        let tail_slice = if start > 0 {
            raw_bytes
                .iter()
                .position(|&b| b == b'\n')
                .and_then(|idx| raw_bytes.get(idx + 1..))
                .unwrap_or_default()
        } else {
            raw_bytes.as_slice()
        };
        for line in String::from_utf8_lossy(tail_slice).lines().rev() {
            let trimmed = line.trim();
            if !trimmed.is_empty()
                && let Ok(v) = serde_json::from_str::<Value>(trimmed)
                && let Some(d) = v
                    .get("digest")
                    .and_then(Value::as_str)
                    .filter(|d| !d.is_empty())
            {
                return d.to_string();
            }
        }
        if start == 0 {
            return GENESIS_PREV.to_string();
        }
        window = window.saturating_mul(4);
    }
}

pub(super) struct ReceiptLockGuard {
    pub(super) file: File,
}

impl Drop for ReceiptLockGuard {
    fn drop(&mut self) {
        let _ = self.file.unlock();
    }
}

pub(super) fn acquire_receipt_lock(lock_path: &Path) -> Option<ReceiptLockGuard> {
    let file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(lock_path)
        .ok()?;
    for _ in 0..400 {
        match file.try_lock() {
            Ok(()) => return Some(ReceiptLockGuard { file }),
            Err(fs::TryLockError::WouldBlock) => {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            Err(fs::TryLockError::Error(_)) => return None,
        }
    }
    None
}

pub(super) fn sorted_jsonl_files_checked(
    dir: &Path,
) -> Result<Option<Vec<PathBuf>>, std::io::Error> {
    let entries = match fs::read_dir(dir) {
        Ok(e) => e,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(err),
    };
    let mut files = Vec::new();
    for entry in entries {
        let path = entry?.path();
        if path.extension().is_some_and(|ext| ext == "jsonl") {
            files.push(path);
        }
    }
    files.sort();
    Ok(Some(files))
}

pub fn read_last_chain_digest_in_dir(receipts_dir: &Path) -> String {
    match sorted_jsonl_files_checked(receipts_dir) {
        Ok(Some(files)) => files
            .into_iter()
            .rev()
            .map(|p| read_last_receipt_digest(&p))
            .find(|d| d != GENESIS_PREV)
            .unwrap_or_else(|| GENESIS_PREV.to_string()),
        Ok(None) => GENESIS_PREV.to_string(),
        Err(err) => {
            tracing::error!(error = %err, dir = %receipts_dir.display(), "vestige-gate: unreadable receipts dir");
            format!("ERR_UNREADABLE_RECEIPTS_DIR:{err}")
        }
    }
}

pub(super) fn parse_permit_expiry_epoch(val: &Value) -> Option<i64> {
    if let Some(exp) = val
        .get("expires")
        .and_then(Value::as_f64)
        .filter(|e| e.is_finite())
    {
        #[allow(
            clippy::cast_possible_truncation,
            reason = "Unix epoch seconds fit cleanly in i64"
        )]
        return Some(exp as i64);
    }
    val.get("expires_at")
        .and_then(Value::as_str)
        .and_then(|s| chrono::DateTime::parse_from_rfc3339(s.trim()).ok())
        .map(|dt| dt.timestamp())
}

pub fn try_consume_single_use_permit(operator_home: &Path, action_digest: &str) -> bool {
    if action_digest.is_empty() || !action_digest.bytes().all(|b| b.is_ascii_hexdigit()) {
        return false;
    }
    let permits = operator_home.join("permits");
    let permit_path = permits.join(format!("{action_digest}.json"));
    let Ok(raw) = fs::read_to_string(&permit_path) else {
        return false;
    };
    let Ok(val) = serde_json::from_str::<Value>(&raw) else {
        return false;
    };
    if val
        .get("action_digest")
        .and_then(Value::as_str)
        .is_some_and(|ad| ad != action_digest)
    {
        return false;
    }
    let Some(exp_ts) = parse_permit_expiry_epoch(&val) else {
        return false;
    };
    if exp_ts <= Utc::now().timestamp() {
        let _ = fs::rename(
            &permit_path,
            permits.join(format!("{action_digest}.json.expired")),
        );
        return false;
    }
    fs::rename(
        &permit_path,
        permits.join(format!("{action_digest}.json.used")),
    )
    .is_ok()
}

pub fn append_receipt_o1(
    path: &Path,
    req: &GuardEvalRequest,
    verdict: &GuardEvalVerdict,
) -> std::io::Result<GateReceipt> {
    append_receipt_with_decision(path, req, verdict, None)
}

pub fn grant_single_use_permit(
    operator_home: &Path,
    action_digest: &str,
    by: &str,
) -> std::io::Result<PathBuf> {
    let permits = operator_home.join("permits");
    fs::create_dir_all(&permits)?;
    let now = Utc::now().timestamp();
    let permit_path = permits.join(format!("{action_digest}.json"));
    let body = json!({
        "action_digest": action_digest,
        "granted": now,
        "expires": now + 300,
        "single_use": true,
        "by": by,
    });
    fs::write(
        &permit_path,
        serde_json::to_string_pretty(&body).unwrap_or_default(),
    )?;
    let req = GuardEvalRequest {
        event: "Approve".into(),
        runtime: "cli".into(),
        tool_name: "approve".into(),
        ..Default::default()
    };
    let mut verdict = GuardEvalVerdict::allow("owner-tty", 0);
    verdict.reason = format!("Owner granted single-use permit for {action_digest}.");
    let receipts_path = today_receipts_path(operator_home);
    let stop_receipt = find_latest_stop_digest_for_action(&receipts_path, action_digest);
    let _ = append_receipt_with_decision_and_action(
        &receipts_path,
        &req,
        &verdict,
        Some("PERMIT_GRANTED"),
        Some(action_digest.to_string()),
        stop_receipt,
    )?;
    Ok(permit_path)
}

pub(super) fn find_latest_stop_digest_for_action(
    receipts_path: &Path,
    action_digest: &str,
) -> Option<String> {
    let raw = fs::read_to_string(receipts_path).ok()?;
    for line in raw.lines().rev() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        if val.get("decision").and_then(Value::as_str) == Some("STOP")
            && val.get("action_digest").and_then(Value::as_str) == Some(action_digest)
            && let Some(digest) = val.get("digest").and_then(Value::as_str)
            && !digest.trim().is_empty()
        {
            return Some(digest.to_string());
        }
    }
    None
}

pub fn append_receipt_with_decision(
    path: &Path,
    req: &GuardEvalRequest,
    verdict: &GuardEvalVerdict,
    decision_override: Option<&str>,
) -> std::io::Result<GateReceipt> {
    append_receipt_with_decision_and_action(path, req, verdict, decision_override, None, None)
}

pub(super) fn append_receipt_with_decision_and_action(
    path: &Path,
    req: &GuardEvalRequest,
    verdict: &GuardEvalVerdict,
    decision_override: Option<&str>,
    action_override: Option<String>,
    stop_receipt: Option<String>,
) -> std::io::Result<GateReceipt> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let lock_path = path.parent().map_or_else(
        || path.with_extension("jsonl.lock"),
        |p| p.join(".chain.lock"),
    );
    let _lock = acquire_receipt_lock(&lock_path).ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::WouldBlock,
            "timed out acquiring receipt chain lock",
        )
    })?;
    let today_last = read_last_receipt_digest(path);
    let today_empty = fs::metadata(path).map_or(true, |m| m.len() == 0);
    let prev = if today_last != GENESIS_PREV || !today_empty {
        today_last
    } else if let Some(parent) = path.parent() {
        read_last_chain_digest_in_dir(parent)
    } else {
        GENESIS_PREV.to_string()
    };
    let decision = decision_override.map_or_else(
        || match verdict.decision {
            GuardDecision::Allow => "PASS".to_string(),
            GuardDecision::Deny => "STOP".to_string(),
            GuardDecision::Ask => "SHADOW_STOP".to_string(),
        },
        str::to_string,
    );
    let target = req.command.clone().or_else(|| req.file_path.clone());
    let mut receipt = GateReceipt {
        ts: Utc::now().to_rfc3339(),
        prev,
        digest: String::new(),
        via: (decision == "ALLOW").then(|| "permit".to_string()),
        decision,
        commitment: verdict.rule_id.clone(),
        rule: verdict.rule_id.clone(),
        owasp_asi: verdict.owasp_asi.clone(),
        source: req.runtime.clone(),
        event: req.event.clone(),
        session: req.session_id.clone(),
        cwd: req.cwd.clone(),
        tool: req.tool_name.clone(),
        action_preview: target.clone(),
        target,
        command: req.command.clone(),
        why: verdict.reason.clone(),
        detail: Some(verdict.reason.clone()),
        gate_version: Some(format!("vestige-gate-{}", env!("CARGO_PKG_VERSION"))),
        stop_receipt,
        action_digest: action_override.unwrap_or_else(|| compute_action_digest(req)),
        provider_id: verdict.provider_id.clone(),
        latency_us: verdict.latency_us,
    };
    receipt.digest = canonical_sha256_without_digest(
        &serde_json::to_value(&receipt).unwrap_or_else(|_| json!({})),
    );
    let mut f = OpenOptions::new().create(true).append(true).open(path)?;
    writeln!(f, "{}", serde_json::to_string(&receipt).unwrap_or_default())?;
    emit_pre_tool_telemetry(req, verdict, Some(&receipt));
    Ok(receipt)
}
