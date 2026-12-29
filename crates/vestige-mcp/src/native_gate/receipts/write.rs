use super::{
    GENESIS_PREV, GateReceipt, GuardDecision, GuardEvalRequest, GuardEvalVerdict, OpenOptions,
    Path, Utc, Value, Write, acquire_receipt_lock, canonical_sha256_without_digest,
    compute_action_digest, emit_pre_tool_telemetry, fs, json, read_last_chain_digest_in_dir,
    read_last_receipt_digest,
};

pub(super) fn append_receipt_with_decision_and_action(
    path: &Path,
    req: &GuardEvalRequest,
    verdict: &GuardEvalVerdict,
    decision_override: Option<&str>,
    action_override: Option<String>,
    stop_receipt: Option<String>,
    grant: Option<(i64, String)>,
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
    let today_empty = match fs::metadata(path) {
        Ok(m) => m.len() == 0,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => true,
        Err(err) => return Err(err),
    };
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
    let is_permit_grant = decision == "PERMIT_GRANTED";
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
        permit_expires: grant.as_ref().map(|(expires, _)| *expires),
        permit_sig: grant.map(|(_, sig)| sig),
        single_use: is_permit_grant.then_some(true),
        action_digest: action_override.unwrap_or_else(|| compute_action_digest(req)),
        provider_id: verdict.provider_id.clone(),
        latency_us: verdict.latency_us,
    };
    receipt.digest = canonical_sha256_without_digest(
        &serde_json::to_value(&receipt).unwrap_or_else(|_| json!({})), // SILENT-OK: GateReceipt contains only serializable scalars and Strings
    );
    let mut f = OpenOptions::new().create(true).append(true).open(path)?;
    writeln!(f, "{}", serde_json::to_string(&receipt).unwrap_or_default())?; // SILENT-OK: GateReceipt serialization is infallible for plain structs
    emit_pre_tool_telemetry(req, verdict, Some(&receipt));
    Ok(receipt)
}

pub(super) fn find_latest_stop_for_action(
    receipts_path: &Path,
    action_digest: &str,
) -> Option<(String, String)> {
    let raw = fs::read_to_string(receipts_path).ok()?; // SILENT-OK: missing receipts file simply yields no prior STOP digest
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
            let session = val
                .get("session")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            return Some((digest.to_string(), session));
        }
    }
    None
}
