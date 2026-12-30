use super::*;
use vestige_hook::permit;

pub(super) fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .fold(String::with_capacity(64), |mut out, b| {
            let _ = write!(out, "{b:02x}");
            out
        })
}

fn push_json_string(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32); // SILENT-OK: fmt::Write to String cannot fail
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

pub(super) fn write_canonical_json(v: &Value, out: &mut String, skip_top_digest: bool) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => push_json_string(s, out),
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical_json(x, out, false);
            }
            out.push(']');
        }
        Value::Object(o) => {
            let mut keys: Vec<&String> = o
                .keys()
                .filter(|k| !(skip_top_digest && *k == "digest"))
                .collect();
            keys.sort();
            out.push('{');
            for (i, k) in keys.into_iter().enumerate() {
                if let Some(child) = o.get(k) {
                    if i > 0 {
                        out.push(',');
                    }
                    push_json_string(k, out);
                    out.push(':');
                    write_canonical_json(child, out, false);
                }
            }
            out.push('}');
        }
    }
}

pub(super) fn canonical_sha256_without_digest(val: &Value) -> String {
    let mut text = String::new();
    write_canonical_json(val, &mut text, true);
    sha256_hex(text.as_bytes())
}

/// P0 Full-Payload Permit SHA-256 Binding:
/// Binds `tool_name`, `cwd`, `command`, `file_path`, sorted `extra_paths`, `old_text`, `new_text`,
/// AND canonical serialized `tool_input` SHA-256 into every single-use permit so payload-swap forgery fails 100%!
pub(super) fn compute_action_digest(req: &EvalReq) -> String {
    permit::compute_action_digest_v2(
        &req.tool_name,
        req.cwd.as_deref(),
        req.command.as_deref(),
        req.file_path.as_deref(),
        &req.extra_paths,
        req.old_text.as_deref(),
        req.new_text.as_deref(),
        &req.tool_input,
    )
}

pub(super) fn read_tail_window(
    path: &Path,
    max_bytes: u64,
    keep_partial_if_no_nl: bool,
) -> Option<(String, bool)> {
    let mut file = File::open(path).ok()?;
    let len = file.metadata().ok()?.len();
    if len == 0 {
        return Some((String::new(), true));
    }
    let start = len.saturating_sub(max_bytes);
    file.seek(SeekFrom::Start(start)).ok()?;
    let mut raw = Vec::new();
    file.read_to_end(&mut raw).ok()?;
    let slice = if start > 0 {
        raw.iter()
            .position(|&b| b == b'\n')
            .and_then(|idx| raw.get(idx + 1..))
            .unwrap_or(if keep_partial_if_no_nl {
                raw.as_slice()
            } else {
                &[]
            })
    } else {
        raw.as_slice()
    };
    Some((String::from_utf8_lossy(slice).into_owned(), start == 0))
}

pub(super) fn read_last_receipt_digest(path: &Path) -> String {
    let mut window = TAIL_READ_BYTES;
    loop {
        let Some((buf, reached_start)) = read_tail_window(path, window, false) else {
            return GENESIS_PREV.to_string();
        };
        for line in buf.lines().rev() {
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
        let next = window.saturating_mul(4);
        if reached_start || next == window {
            return GENESIS_PREV.to_string();
        }
        window = next;
    }
}

pub(super) fn read_last_chain_digest_in_dir(receipts_dir: &Path) -> String {
    let Ok(rd) = fs::read_dir(receipts_dir) else {
        return GENESIS_PREV.to_string();
    };
    let mut files: Vec<PathBuf> = rd
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|ext| ext == "jsonl"))
        .collect();
    files.sort();
    files
        .into_iter()
        .rev()
        .map(|p| read_last_receipt_digest(&p))
        .find(|d| d != GENESIS_PREV)
        .unwrap_or_else(|| GENESIS_PREV.to_string())
}

pub(super) fn today_receipts_path(op_home: &Path) -> PathBuf {
    op_home
        .join("receipts")
        .join(format!("{}.jsonl", Utc::now().format("%Y-%m-%d")))
}

pub(super) fn parse_permit_expiry_epoch(val: &Value) -> Option<i64> {
    if let Some(exp) = val.get("expires").and_then(Value::as_i64) {
        return Some(exp);
    }
    if let Some(exp) = val
        .get("expires")
        .and_then(Value::as_f64)
        .filter(|f| f.is_finite())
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

pub(super) const MAX_PERMIT_TTL_SECS: i64 = 86_400;

pub(super) fn ct_eq_hex_digest(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

pub(super) fn try_consume_permit_in_dir(
    permits: &Path,
    key_path: &Path,
    action_digest: &str,
) -> bool {
    use std::sync::atomic::{AtomicU64, Ordering};
    static CLAIM_NONCE: AtomicU64 = AtomicU64::new(1);

    if action_digest.is_empty() || !action_digest.bytes().all(|b| b.is_ascii_hexdigit()) {
        return false;
    }
    let permit_path = permits.join(format!("{action_digest}.json"));
    let claim_pid = std::process::id();
    let claim_nonce = CLAIM_NONCE.fetch_add(1, Ordering::Relaxed);
    let claimed_path = permits.join(format!(
        "{action_digest}.json.claim.{claim_pid}.{claim_nonce}"
    ));
    // Atomically claim the permit file before reading/verifying so concurrent callers cannot both consume it.
    if fs::rename(&permit_path, &claimed_path).is_err() {
        return false;
    }
    let restore = |claimed: &Path, orig: &Path| {
        if let Err(err) = fs::rename(claimed, orig) {
            eprintln!(
                "vestige-hook: failed restoring unconsumed permit {} -> {}: {err}",
                claimed.display(),
                orig.display()
            );
        }
    };
    let Ok(raw) = fs::read_to_string(&claimed_path) else {
        restore(&claimed_path, &permit_path);
        return false;
    };
    let Ok(val) = serde_json::from_str::<Value>(&raw) else {
        restore(&claimed_path, &permit_path);
        return false;
    };
    let Some(recorded_ad) = val.get("action_digest").and_then(Value::as_str) else {
        restore(&claimed_path, &permit_path);
        return false;
    };
    if recorded_ad != action_digest {
        restore(&claimed_path, &permit_path);
        return false;
    }
    let Some(exp_ts) = parse_permit_expiry_epoch(&val) else {
        restore(&claimed_path, &permit_path);
        return false;
    };
    let now = Utc::now().timestamp();
    if exp_ts <= now {
        let expired_path = permits.join(format!("{action_digest}.json.expired"));
        if expired_path.exists() {
            let _ = fs::remove_file(&expired_path); // SILENT-OK: replace prior .expired marker on Windows
        }
        if fs::rename(&claimed_path, &expired_path).is_err() {
            let fallback = permits.join(format!(
                "{action_digest}.json.expired.{claim_pid}.{claim_nonce}"
            ));
            if let Err(err) = fs::rename(&claimed_path, &fallback) {
                eprintln!(
                    "vestige-hook: failed archiving expired permit {} -> {}: {err}",
                    claimed_path.display(),
                    fallback.display()
                );
            }
        }
        return false;
    }
    if exp_ts.saturating_sub(now) > MAX_PERMIT_TTL_SECS {
        restore(&claimed_path, &permit_path);
        return false;
    }
    if !permit::verify(key_path, action_digest, exp_ts, &val) {
        restore(&claimed_path, &permit_path);
        return false;
    }
    let used_path = permits.join(format!("{action_digest}.json.used"));
    if used_path.exists() {
        let _ = fs::remove_file(&used_path); // SILENT-OK: replace prior .used marker on Windows repeat approval
    }
    if fs::rename(&claimed_path, &used_path).is_err()
        && fs::rename(
            &claimed_path,
            permits.join(format!(
                "{action_digest}.json.used.{claim_pid}.{claim_nonce}"
            )),
        )
        .is_err()
    {
        let _ = fs::remove_file(&claimed_path); // SILENT-OK: remove claimed file when finalizing .used fails
        return false;
    }
    true
}

pub(super) fn try_consume_single_use_permit(
    op_home: &Path,
    data_dir: Option<&Path>,
    action_digest: &str,
) -> bool {
    // The one signing key is the Operator home's: write access to a data dir mints nothing.
    let key = op_home.join(permit::KEY_FILE);
    try_consume_permit_in_dir(&op_home.join("permits"), &key, action_digest)
        || data_dir
            .is_some_and(|dir| try_consume_permit_in_dir(&dir.join("permits"), &key, action_digest))
}

pub(super) struct ReceiptLockGuard {
    pub(super) _file: File,
}

pub(super) fn acquire_receipt_lock(lock_path: &Path) -> Option<ReceiptLockGuard> {
    let file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(lock_path)
        .ok()?;
    for _ in 0..RECEIPT_LOCK_ATTEMPTS {
        match file.try_lock() {
            Ok(()) => return Some(ReceiptLockGuard { _file: file }),
            Err(std::fs::TryLockError::WouldBlock) => std::thread::sleep(Duration::from_millis(5)),
            Err(std::fs::TryLockError::Error(_)) => return None,
        }
    }
    None
}

pub(super) fn append_receipt_logged(
    path: &Path,
    req: &EvalReq,
    verdict: &EvalVerdict,
    decision_override: Option<&str>,
    via_override: Option<&str>,
) -> Option<GateReceipt> {
    match append_receipt(path, req, verdict, decision_override, via_override) {
        Ok(receipt) => Some(receipt),
        Err(err) => {
            eprintln!(
                "vestige-hook: audit receipt write failed ({}): {err}",
                path.display()
            );
            None
        }
    }
}

pub(super) fn append_receipt(
    path: &Path,
    req: &EvalReq,
    verdict: &EvalVerdict,
    decision_override: Option<&str>,
    via_override: Option<&str>,
) -> Result<GateReceipt, String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("create receipt dir {} failed: {e}", parent.display()))?;
    }
    let lock_path = path.parent().map_or_else(
        || path.with_extension("jsonl.lock"),
        |p| p.join(".chain.lock"),
    );
    let lock_guard = acquire_receipt_lock(&lock_path)
        .ok_or_else(|| format!("receipt lock timed out for {}", lock_path.display()))?;
    let today_last = read_last_receipt_digest(path);
    let today_empty = match fs::metadata(path) {
        Ok(m) => m.len() == 0,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => true,
        Err(err) => {
            return Err(format!(
                "stat receipt file {} failed: {err}",
                path.display()
            ));
        }
    };
    if today_last == GENESIS_PREV && !today_empty {
        return Err(format!(
            "receipt chain genesis mismatch on non-empty {}",
            path.display()
        ));
    }
    let prev = if today_last == GENESIS_PREV {
        path.parent()
            .map_or_else(|| GENESIS_PREV.to_string(), read_last_chain_digest_in_dir)
    } else {
        today_last
    };
    let decision = decision_override.map_or_else(
        || if verdict.deny { "STOP" } else { "PASS" }.to_string(),
        str::to_string,
    );
    let via = via_override
        .map(str::to_string)
        .or_else(|| (decision == "ALLOW").then(|| "permit".to_string()));
    let call_preview = req.command.clone().or_else(|| req.file_path.clone());
    let mut receipt = GateReceipt {
        ts: Utc::now().to_rfc3339(),
        prev,
        digest: String::new(),
        decision,
        commitment: verdict.rule_id.clone(),
        rule: verdict.rule_id.clone(),
        owasp_asi: verdict.owasp_asi.clone(),
        source: req.runtime.clone(),
        event: req.event.clone(),
        session: req.session_id.clone(),
        cwd: req.cwd.clone(),
        tool: req.tool_name.clone(),
        action_preview: call_preview.clone(),
        target: call_preview.clone(),
        command: req.command.clone(),
        via,
        why: verdict.reason.clone(),
        detail: verdict.reason.clone(),
        call: call_preview,
        gate_version: format!("vestige-hook-{VERSION}"),
        action_digest: compute_action_digest(req),
        provider_id: "vestige-hook-native".into(),
        latency_us: verdict.latency_us,
    };
    let receipt_val = serde_json::to_value(&receipt)
        .map_err(|e| format!("serialize receipt value failed: {e}"))?;
    receipt.digest = canonical_sha256_without_digest(&receipt_val);
    let receipt_line = serde_json::to_string(&receipt)
        .map_err(|e| format!("serialize receipt line failed: {e}"))?;
    let write_res = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .and_then(|mut f| writeln!(f, "{receipt_line}"));
    drop(lock_guard);
    write_res.map_err(|e| format!("append receipt {} failed: {e}", path.display()))?;
    Ok(receipt)
}

#[cfg(test)]
mod permit_tests {
    use super::*;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    const AD: &str = "0123456789abcdef";
    const KEY: [u8; 32] = [7; 32];

    fn soon() -> i64 {
        Utc::now().timestamp() + 120
    }

    /// Writes `body` as the permit for `AD`, then offers it to the gate.
    fn consume(home: &Path, body: &Value) -> Result<bool, std::io::Error> {
        let permits = home.join("permits");
        fs::create_dir_all(&permits)?;
        fs::write(permits.join(format!("{AD}.json")), body.to_string())?;
        Ok(try_consume_single_use_permit(home, None, AD))
    }

    #[test]
    fn unsigned_permit_is_refused_when_no_key_exists() -> TestResult {
        let home = tempfile::tempdir()?;
        let exp = soon();
        let body = json!({ "action_digest": AD, "expires": exp });
        assert!(!consume(home.path(), &body)?);
        assert!(home.path().join(format!("permits/{AD}.json")).is_file());
        let sig = permit::sign(&KEY, AD, exp);
        let body = json!({ "action_digest": AD, "expires": exp, "sig": sig });
        assert!(!consume(home.path(), &body)?);
        Ok(())
    }

    #[test]
    fn only_the_operator_home_key_authorizes_a_permit() -> TestResult {
        let home = tempfile::tempdir()?;
        let data = tempfile::tempdir()?;
        fs::write(data.path().join(permit::KEY_FILE), KEY)?;
        let exp = soon();
        let signed = |key: &[u8; 32]| json!({ "action_digest": AD, "expires": exp, "sig": permit::sign(key, AD, exp) });
        let data_permit = data.path().join(format!("permits/{AD}.json"));
        fs::create_dir_all(data.path().join("permits"))?;
        fs::write(&data_permit, signed(&KEY).to_string())?;
        let offer = || try_consume_single_use_permit(home.path(), Some(data.path()), AD);

        // Signed with the data dir's key: refused with no operator key, and with one.
        assert!(!offer());
        assert!(!consume(home.path(), &signed(&KEY))?);
        let operator_key = [9; 32];
        fs::write(home.path().join(permit::KEY_FILE), operator_key)?;
        assert!(!offer());
        assert!(data_permit.is_file());

        for sig in [
            Value::Null,
            json!("0".repeat(64)),
            json!(permit::sign(&KEY, AD, exp)),
            json!(permit::sign(&operator_key, "fedcba9876543210", exp)),
            // A genuine signature whose permit then had its expiry pushed out.
            json!(permit::sign(&operator_key, AD, exp - 60)),
        ] {
            let body = json!({ "action_digest": AD, "expires": exp, "sig": sig });
            assert!(!consume(home.path(), &body)?, "accepted {body}");
        }
        let unnamed = json!({ "expires": exp, "sig": permit::sign(&operator_key, AD, exp) });
        assert!(!consume(home.path(), &unnamed)?);

        assert!(consume(home.path(), &signed(&operator_key))?);
        fs::write(&data_permit, signed(&operator_key).to_string())?;
        assert!(
            offer(),
            "a data-dir permit signed by the operator key counts"
        );
        assert!(!offer(), "and counts once");
        Ok(())
    }
}
