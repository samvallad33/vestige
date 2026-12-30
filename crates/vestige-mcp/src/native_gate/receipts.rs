use super::{
    File, GENESIS_PREV, GateReceipt, GuardDecision, GuardEvalRequest, GuardEvalVerdict,
    OpenOptions, Path, PathBuf, Read, Seek, SeekFrom, TAIL_READ_BYTES, Utc, Value, Write,
    emit_pre_tool_telemetry, extract_request_candidate_paths, fs, json, resolve_home_subdir,
    sha256_hex_bytes,
};
use vestige_hook::permit;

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

pub use write::canonical_sha256_without_digest;

pub fn compute_action_digest(req: &GuardEvalRequest) -> String {
    let tool_input = if req.payload_json.trim().is_empty() {
        Value::Null
    } else {
        serde_json::from_str::<Value>(&req.payload_json)
            .unwrap_or_else(|_| json!({ "raw": req.payload_json })) // SILENT-OK: preserve unparseable payload verbatim in digest
    };
    let old_text = ["old_string", "old_text", "TargetContent", "Target"]
        .into_iter()
        .find_map(|k| tool_input.get(k).and_then(Value::as_str));
    let new_text = [
        "new_string",
        "new_text",
        "ReplacementContent",
        "Replacement",
        "content",
        "Content",
    ]
    .into_iter()
    .find_map(|k| tool_input.get(k).and_then(Value::as_str));
    let file_norm = req.file_path.as_deref().unwrap_or("").replace('\\', "/");
    let mut extras: Vec<String> = extract_request_candidate_paths(req)
        .into_iter()
        .map(|p| p.replace('\\', "/"))
        .filter(|p| p != &file_norm)
        .collect();
    extras.sort();
    extras.dedup();
    permit::compute_action_digest_v2(
        &req.tool_name,
        req.cwd.as_deref(),
        req.command.as_deref(),
        req.file_path.as_deref(),
        &extras,
        old_text,
        new_text,
        &tool_input,
    )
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

static PERMIT_TMP_NONCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

pub fn try_consume_single_use_permit(operator_home: &Path, action_digest: &str) -> bool {
    use std::sync::atomic::{AtomicU64, Ordering};
    static CLAIM_NONCE: AtomicU64 = AtomicU64::new(1);

    if action_digest.is_empty() || !action_digest.bytes().all(|b| b.is_ascii_hexdigit()) {
        return false;
    }
    let permits = operator_home.join("permits");
    let permit_path = permits.join(format!("{action_digest}.json"));
    let claim_pid = std::process::id();
    let claim_nonce = CLAIM_NONCE.fetch_add(1, Ordering::Relaxed);
    let claimed_path = permits.join(format!(
        "{action_digest}.json.claim.{claim_pid}.{claim_nonce}"
    ));
    // Atomically claim the permit file before reading/verifying so concurrent callers cannot both consume it.
    let mut claimed = false;
    let backoffs = [5u64, 10, 20, 40, 80, 160];
    for attempt in 0..=backoffs.len() {
        match fs::rename(&permit_path, &claimed_path) {
            Ok(()) => {
                claimed = true;
                break;
            }
            Err(err)
                if attempt < backoffs.len()
                    && (err.kind() == std::io::ErrorKind::PermissionDenied
                        || matches!(err.raw_os_error(), Some(5 | 32 | 33))) =>
            {
                if let Some(&ms) = backoffs.get(attempt) {
                    std::thread::sleep(std::time::Duration::from_millis(ms));
                }
            }
            Err(_) => break,
        }
    }
    if !claimed {
        return false;
    }
    let restore = |claimed: &Path, orig: &Path| {
        if let Err(err) = fs::rename(claimed, orig) {
            tracing::warn!(
                error = %err,
                from = %claimed.display(),
                to = %orig.display(),
                "failed restoring unconsumed permit on refusal"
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
    if val.get("action_digest").and_then(Value::as_str) != Some(action_digest) {
        restore(&claimed_path, &permit_path);
        return false;
    }
    let Some(exp_ts) = parse_permit_expiry_epoch(&val) else {
        restore(&claimed_path, &permit_path);
        return false;
    };
    if exp_ts <= Utc::now().timestamp() {
        let expired_path = permits.join(format!("{action_digest}.json.expired"));
        if expired_path.exists() {
            let _ = fs::remove_file(&expired_path); // SILENT-OK: replace prior .expired marker on Windows
        }
        if fs::rename(&claimed_path, &expired_path).is_err() {
            let fallback = permits.join(format!(
                "{action_digest}.json.expired.{claim_pid}.{claim_nonce}"
            ));
            if let Err(err) = fs::rename(&claimed_path, &fallback) {
                tracing::warn!(
                    error = %err,
                    from = %claimed_path.display(),
                    to = %fallback.display(),
                    "failed archiving expired permit claim"
                );
            }
        }
        return false;
    }
    let key_path = operator_home.join(permit::KEY_FILE);
    if !permit::verify(&key_path, action_digest, exp_ts, &val) {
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

pub fn append_receipt_o1(
    path: &Path,
    req: &GuardEvalRequest,
    verdict: &GuardEvalVerdict,
) -> std::io::Result<GateReceipt> {
    append_receipt_with_decision(path, req, verdict, None)
}

/// The Operator home's permit signing key, created by the owner's first grant. An existing file
/// that is not a 32-byte key is reported, never overwritten.
fn load_or_create_permit_key(operator_home: &Path) -> std::io::Result<[u8; 32]> {
    let path = operator_home.join(permit::KEY_FILE);
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    match options.open(&path) {
        Ok(mut file) => {
            let mut key = [0u8; 32];
            let written = getrandom::fill(&mut key)
                .map_err(|err| std::io::Error::other(err.to_string()))
                .and_then(|()| file.write_all(&key))
                .and_then(|()| file.sync_all());
            if let Err(err) = written {
                drop(file);
                fs::remove_file(&path)?;
                return Err(err);
            }
            Ok(key)
        }
        Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
            <[u8; 32]>::try_from(fs::read(&path)?.as_slice()).map_err(|_| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!(
                        "{} is not a 32-byte permit key; move it aside and approve again",
                        path.display()
                    ),
                )
            })
        }
        Err(err) => Err(err),
    }
}

pub fn grant_single_use_permit(
    operator_home: &Path,
    action_digest: &str,
    by: &str,
) -> std::io::Result<PathBuf> {
    let permits = operator_home.join("permits");
    fs::create_dir_all(&permits)?;
    let key = load_or_create_permit_key(operator_home)?;
    let now = Utc::now().timestamp();
    let expires = now + 300;
    let permit_path = permits.join(format!("{action_digest}.json"));
    let body = json!({
        "action_digest": action_digest,
        "granted": now,
        "expires": expires,
        "single_use": true,
        "by": by,
        "sig": permit::sign(&key, action_digest, expires),
    });
    let receipts_path = today_receipts_path(operator_home);
    let stop_info = find_latest_stop_for_action(&receipts_path, action_digest);
    let (stop_receipt, stop_session) = match stop_info {
        Some((digest, session)) => (Some(digest), session),
        None => (None, String::new()),
    };
    let req = GuardEvalRequest {
        event: "Approve".into(),
        runtime: "cli".into(),
        tool_name: "approve".into(),
        session_id: stop_session.clone(),
        ..Default::default()
    };
    let mut verdict = GuardEvalVerdict::allow("owner-tty", 0);
    verdict.reason = format!("Owner granted single-use permit for {action_digest}.");
    let receipt_sig = permit::sign_receipt(
        &key,
        action_digest,
        expires,
        &stop_session,
        stop_receipt.as_deref().unwrap_or(""),
    );
    let _receipt = append_receipt_with_decision_and_action(
        &receipts_path,
        &req,
        &verdict,
        Some("PERMIT_GRANTED"),
        Some(action_digest.to_string()),
        stop_receipt,
        Some((expires, receipt_sig)),
    )?;
    let seq = PERMIT_TMP_NONCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp_path = permit_path.with_extension(format!("json.{}.{seq}.tmp", std::process::id()));
    let permit_json = serde_json::to_string_pretty(&body)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    {
        use std::io::Write as _;
        let mut f = fs::File::create(&tmp_path)?;
        f.write_all(permit_json.as_bytes())?;
        f.sync_all()?;
    }
    let backoffs = [5u64, 10, 20, 40, 80, 160];
    let mut last_err = None;
    let mut renamed = false;
    for attempt in 0..=backoffs.len() {
        match fs::rename(&tmp_path, &permit_path) {
            Ok(()) => {
                renamed = true;
                break;
            }
            Err(err)
                if attempt < backoffs.len()
                    && (err.kind() == std::io::ErrorKind::PermissionDenied
                        || matches!(err.raw_os_error(), Some(5 | 32 | 33))) =>
            {
                last_err = Some(err);
                if let Some(&ms) = backoffs.get(attempt) {
                    std::thread::sleep(std::time::Duration::from_millis(ms));
                }
            }
            Err(err) => {
                last_err = Some(err);
                break;
            }
        }
    }
    if !renamed {
        let _ = fs::remove_file(&tmp_path); // SILENT-OK: temp cleanup before returning rename error
        return Err(last_err.unwrap_or_else(|| std::io::Error::other("permit rename failed")));
    }
    Ok(permit_path)
}

#[path = "receipts/write.rs"]
mod write;
use write::{append_receipt_with_decision_and_action, find_latest_stop_for_action};

pub fn append_receipt_with_decision(
    path: &Path,
    req: &GuardEvalRequest,
    verdict: &GuardEvalVerdict,
    decision_override: Option<&str>,
) -> std::io::Result<GateReceipt> {
    append_receipt_with_decision_and_action(path, req, verdict, decision_override, None, None, None)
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
        Ok(try_consume_single_use_permit(home, AD))
    }

    #[test]
    fn unsigned_permit_with_no_key_is_refused() -> TestResult {
        let home = tempfile::tempdir()?;
        let body = json!({ "action_digest": AD, "expires": soon() });
        assert!(!consume(home.path(), &body)?);
        assert!(home.path().join(format!("permits/{AD}.json")).is_file());
        Ok(())
    }

    #[test]
    fn missing_or_wrong_signature_is_refused() -> TestResult {
        let home = tempfile::tempdir()?;
        fs::write(home.path().join(permit::KEY_FILE), KEY)?;
        let exp = soon();
        for sig in [
            Value::Null,
            json!("0".repeat(64)),
            json!(permit::sign(&[8; 32], AD, exp)),
            json!(permit::sign(&KEY, "fedcba9876543210", exp)),
            // A genuine signature whose permit then had its expiry pushed out.
            json!(permit::sign(&KEY, AD, exp - 60)),
        ] {
            let body = json!({ "action_digest": AD, "expires": exp, "sig": sig });
            assert!(!consume(home.path(), &body)?, "accepted {body}");
        }
        Ok(())
    }

    #[test]
    fn signed_permit_without_action_digest_is_refused() -> TestResult {
        let home = tempfile::tempdir()?;
        fs::write(home.path().join(permit::KEY_FILE), KEY)?;
        let exp = soon();
        let body = json!({ "expires": exp, "sig": permit::sign(&KEY, AD, exp) });
        assert!(!consume(home.path(), &body)?);
        Ok(())
    }

    #[test]
    fn owner_grant_creates_the_key_signs_and_is_accepted_once() -> TestResult {
        let home = tempfile::tempdir()?;
        let key_path = home.path().join(permit::KEY_FILE);
        grant_single_use_permit(home.path(), AD, "owner-tty")?;
        let key = fs::read(&key_path)?;
        assert_eq!(key.len(), 32);
        assert!(try_consume_single_use_permit(home.path(), AD));
        assert!(!try_consume_single_use_permit(home.path(), AD));
        grant_single_use_permit(home.path(), AD, "owner-tty")?;
        assert_eq!(fs::read(&key_path)?, key, "a second grant keeps the key");
        assert!(try_consume_single_use_permit(home.path(), AD));
        Ok(())
    }

    #[test]
    fn grant_receipt_is_signed_and_its_signature_is_no_permit() -> TestResult {
        let home = tempfile::tempdir()?;
        let permit_path = grant_single_use_permit(home.path(), AD, "owner-tty")?;
        let line: Value =
            serde_json::from_str(fs::read_to_string(today_receipts_path(home.path()))?.trim())?;
        let key = permit::load_key(&home.path().join(permit::KEY_FILE)).ok_or("no key")?;
        let grant = permit::verify_receipt(&key, &line).ok_or("receipt is not signed")?;
        // Receipts are readable: the line's signature must not work as a permit file.
        fs::remove_file(permit_path)?;
        let replay = json!({ "action_digest": AD, "expires": grant.expires, "sig": grant.sig });
        assert!(!consume(home.path(), &replay)?);
        Ok(())
    }

    #[test]
    fn grant_refuses_to_overwrite_a_malformed_key() -> TestResult {
        let home = tempfile::tempdir()?;
        let key_path = home.path().join(permit::KEY_FILE);
        fs::write(&key_path, b"short")?;
        assert!(grant_single_use_permit(home.path(), AD, "owner-tty").is_err());
        assert_eq!(fs::read(&key_path)?, b"short");
        assert!(!home.path().join(format!("permits/{AD}.json")).exists());
        Ok(())
    }
}
