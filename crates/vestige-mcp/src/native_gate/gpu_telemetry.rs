use super::{
    Digest, GENESIS_PREV, GPU_DRYRUN_TTL_SECS, GateReceipt, GuardDecision, GuardEvalRequest,
    GuardEvalVerdict, Path, PathBuf, Sha256, Utc, Value, canonical_sha256_without_digest,
    compute_action_digest, fs, json, sorted_jsonl_files_checked,
};

pub(super) fn sha256_hex_bytes(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(64);
    for b in Sha256::digest(bytes) {
        let _ = std::fmt::Write::write_fmt(&mut out, format_args!("{b:02x}"));
    }
    out
}

pub(super) fn resolve_home_subdir(env_override: &str, rel_parts: &[&str]) -> PathBuf {
    if let Ok(dir) = std::env::var(env_override)
        && !dir.trim().is_empty()
    {
        return PathBuf::from(dir);
    }
    let mut base = std::env::var("HOME")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            std::env::var("USERPROFILE")
                .ok()
                .filter(|s| !s.trim().is_empty())
        })
        .map(PathBuf::from)
        .or_else(|| directories::UserDirs::new().map(|u| u.home_dir().to_path_buf()))
        .unwrap_or_default();
    for part in rel_parts {
        base.push(part);
    }
    base
}

pub(super) fn gpu_dryruns_dir() -> PathBuf {
    resolve_home_subdir("VESTIGE_GPU_DRYRUNS_DIR", &[".vestige", "gpu_dryruns"])
}

pub fn file_sha256_hex(path: &Path) -> std::io::Result<String> {
    Ok(sha256_hex_bytes(&fs::read(path)?))
}

pub fn record_gpu_dryrun_receipt(
    script_path: &Path,
    summary: &str,
) -> std::io::Result<(String, PathBuf)> {
    let sha = file_sha256_hex(script_path)?;
    let dir = gpu_dryruns_dir();
    fs::create_dir_all(&dir)?;
    let out_path = dir.join(format!("{sha}.json"));
    let body = json!({
        "script": script_path.display().to_string(),
        "sha256": sha,
        "status": "FULL-DRY-RUN PASS",
        "ts": Utc::now().timestamp(),
        "created_at": Utc::now().to_rfc3339(),
        "summary": summary,
    });
    fs::write(
        &out_path,
        serde_json::to_string_pretty(&body).unwrap_or_default(),
    )?;
    Ok((sha, out_path))
}

pub(super) fn is_paid_gpu_launch(lower: &str) -> bool {
    const SAFE_OPS: &[&str] = &[
        "colab stop",
        "colab ls",
        "colab status",
        "colab rm",
        "colab kill",
        "modal app stop",
        "runpodctl stop",
        "runpodctl remove",
        "sky down",
        "sky stop",
        "--dry-run",
        "--dry_run",
        "py_compile",
        "full-dry-run",
    ];
    const LAUNCH_OPS: &[&str] = &[
        "colab exec",
        "colab new",
        "modal run",
        "runpodctl create",
        "sky launch",
        "torchrun ",
        "accelerate launch",
    ];
    !SAFE_OPS.iter().any(|p| lower.contains(p)) && LAUNCH_OPS.iter().any(|p| lower.contains(p))
}

pub(super) fn extract_all_python_scripts_in_cmd(cmd: &str) -> Vec<&str> {
    let mut out = Vec::new();
    for raw in cmd.split_whitespace() {
        let tok = raw.trim_matches(|c: char| matches!(c, '"' | '\'' | '`' | ',' | ';'));
        if Path::new(tok)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("py"))
            && !tok.starts_with('-')
            && !out.contains(&tok)
        {
            out.push(tok);
        }
    }
    out
}

pub(super) fn has_fresh_gpu_dryrun_receipt(cmd: &str, cwd: Option<&str>) -> bool {
    let scripts = extract_all_python_scripts_in_cmd(cmd);
    if scripts.is_empty() {
        return false;
    }
    let now_ts = Utc::now().timestamp();
    scripts.into_iter().all(|script_tok| {
        let p = Path::new(script_tok);
        let candidate = if p.is_absolute() {
            p.to_path_buf()
        } else if let Some(base) = cwd {
            Path::new(base).join(p)
        } else {
            p.to_path_buf()
        };
        let Ok(sha) = file_sha256_hex(&candidate) else {
            return false;
        };
        let Ok(raw) = fs::read_to_string(gpu_dryruns_dir().join(format!("{sha}.json"))) else {
            return false;
        };
        let Ok(val) = serde_json::from_str::<Value>(&raw) else {
            return false;
        };
        val.get("status").and_then(Value::as_str) == Some("FULL-DRY-RUN PASS")
            && now_ts.saturating_sub(val.get("ts").and_then(Value::as_i64).unwrap_or(0))
                <= GPU_DRYRUN_TTL_SECS
    })
}

pub(super) fn resolve_telemetry_data_dir() -> PathBuf {
    std::env::var("VESTIGE_DATA_DIR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .or_else(vestige_core::data_dir::default_data_dir)
        .unwrap_or_else(|| PathBuf::from("."))
}

/// Emit a non-blocking 256-byte `OperatorPreToolUse` binary telemetry frame over local UDP
/// for native pre-tool gate evaluations, preserving real measured microseconds, runtime ID,
/// session hash, rule ID, OWASP ASI tag, receipt SHA-256 digest, and target preview.
pub fn emit_pre_tool_telemetry(
    req: &GuardEvalRequest,
    verdict: &GuardEvalVerdict,
    receipt: Option<&GateReceipt>,
) {
    let data_dir = resolve_telemetry_data_dir();
    emit_pre_tool_telemetry_to_dir(&data_dir, req, verdict, receipt);
}

/// Emit a non-blocking 256-byte `OperatorPreToolUse` binary telemetry frame over local UDP
/// discovering `.telemetry.udp` under `data_dir` (or global fallbacks).
pub fn emit_pre_tool_telemetry_to_dir(
    data_dir: &Path,
    req: &GuardEvalRequest,
    verdict: &GuardEvalVerdict,
    receipt: Option<&GateReceipt>,
) {
    if req.runtime == "self-test" || req.event == "Approve" {
        return;
    }
    let mut pre = crate::dashboard::state::zeroed_pre_tool_use_payload();
    pre.runtime_id = vestige_telemetry::RuntimeKind::from_label(&req.runtime) as u8;
    pre.verdict = match verdict.decision {
        GuardDecision::Deny => vestige_telemetry::GateVerdict::Block as u8,
        GuardDecision::Ask => vestige_telemetry::GateVerdict::Warn as u8,
        GuardDecision::Allow => vestige_telemetry::GateVerdict::Pass as u8,
    };
    pre.block_reason = if verdict.decision == GuardDecision::Deny {
        vestige_telemetry::BlockReason::VestigeRules as u8
    } else {
        vestige_telemetry::BlockReason::None as u8
    };
    let tool_len =
        vestige_telemetry::copy_truncated_utf8(req.tool_name.as_bytes(), &mut pre.tool_label);
    pre.tool_label_len = u8::try_from(tool_len).unwrap_or(32);
    pre.latency_us = u32::try_from(verdict.latency_us).unwrap_or(u32::MAX);
    pre.tool_name_hash = vestige_telemetry::fnv1a_64(req.tool_name.as_bytes());
    let target_str = req
        .command
        .as_deref()
        .or(req.file_path.as_deref())
        .unwrap_or("");
    pre.target_resource_id = if target_str.is_empty() {
        0
    } else {
        vestige_telemetry::fnv1a_64(target_str.as_bytes())
    };
    pre.session_hash = if req.session_id.is_empty() {
        0
    } else {
        vestige_telemetry::fnv1a_64(req.session_id.as_bytes())
    };
    if let Some(rec) = receipt {
        pre.receipt_digest = vestige_telemetry::decode_hex_32(&rec.digest);
    }
    pre.set_rule_id(verdict.rule_id.as_deref().unwrap_or(""));
    pre.set_owasp_asi(verdict.owasp_asi.as_deref().unwrap_or(""));
    pre.set_target_preview(target_str.as_bytes());
    let frame = vestige_telemetry::TelemetryFrame::from_pre_tool_use(
        0,
        crate::dashboard::state::AppState::now_us(),
        &pre,
    );
    crate::dashboard::state::emit_udp_telemetry_nonblocking(data_dir, &frame);
}

/// Format the canonical 3-line STOP stderr block consumed by `guard.cjs`, `agy-bridge.cjs`,
/// `vestige-bridge.cjs`, and `full_flow_stdio`.
pub fn format_stop_stderr(
    verdict: &GuardEvalVerdict,
    receipt: Option<&GateReceipt>,
    req: &GuardEvalRequest,
) -> String {
    let rule = verdict.rule_id.as_deref().unwrap_or("OP-GATE");
    let asi = verdict.owasp_asi.as_deref().unwrap_or("ASI00");
    let action_digest =
        receipt.map_or_else(|| compute_action_digest(req), |r| r.action_digest.clone());
    let receipt_short: String = receipt
        .map_or(action_digest.as_str(), |r| r.digest.as_str())
        .chars()
        .take(16)
        .collect();
    format!(
        "OPERATOR: STOPPED ({rule} {asi}): {} Receipt: {receipt_short}\nNext: do not retry it; call recall(handle=\"op-receipt-{receipt_short}\") to inspect the receipt before proposing an alternative.\nProof: recall(handle=\"op-receipt-{receipt_short}\") | Rule: recall(handle=\"op-rule-{rule}\") | ALLOW ONCE {action_digest}",
        verdict.reason
    )
}

pub fn verify_receipts_chain(operator_home: &Path) -> (usize, Vec<String>) {
    let receipts_dir = operator_home.join("receipts");
    let files = match sorted_jsonl_files_checked(&receipts_dir) {
        Ok(Some(f)) => f,
        Ok(None) => return (0, Vec::new()),
        Err(err) => {
            return (
                0,
                vec![format!(
                    "unreadable receipts dir {}: {err}",
                    receipts_dir.display()
                )],
            );
        }
    };
    let mut checked = 0_usize;
    let mut breaks = Vec::new();
    let mut expected_prev = GENESIS_PREV.to_string();

    for file in files {
        let Ok(raw) = fs::read_to_string(&file) else {
            breaks.push(format!("unreadable file: {}", file.display()));
            continue;
        };
        for (idx, line) in raw.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            checked += 1;
            let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
                breaks.push(format!("{}:{}: invalid JSON", file.display(), idx + 1));
                continue;
            };
            let prev = val.get("prev").and_then(Value::as_str).unwrap_or("");
            let digest = val.get("digest").and_then(Value::as_str).unwrap_or("");
            if prev != expected_prev {
                breaks.push(format!(
                    "{}:{}: prev mismatch (expected {expected_prev}, got {prev})",
                    file.display(),
                    idx + 1
                ));
            }
            let recomputed = canonical_sha256_without_digest(&val);
            if digest != recomputed {
                breaks.push(format!(
                    "{}:{}: digest mismatch (expected {recomputed}, got {digest})",
                    file.display(),
                    idx + 1
                ));
            }
            if !digest.is_empty() {
                expected_prev = digest.to_string();
            }
        }
    }
    (checked, breaks)
}

pub(super) fn contains_invisible_smuggling_char(c: char) -> bool {
    let code = c as u32;
    code == 0
        || (0x200B..=0x200F).contains(&code)
        || (0x202A..=0x202E).contains(&code)
        || (0x2060..=0x206F).contains(&code)
        || code == 0xFEFF
        || (0xE0000..=0xE007F).contains(&code)
}

pub(super) fn strip_invisible_smuggling_for_shell(cmd: &str) -> String {
    let mut out = String::with_capacity(cmd.len());
    for ch in cmd.chars() {
        if contains_invisible_smuggling_char(ch) {
            continue;
        }
        let code = ch as u32;
        if code == 0x00A0
            || (0x2000..=0x200A).contains(&code)
            || matches!(code, 0x202F | 0x205F | 0x3000)
        {
            out.push(' ');
        } else {
            out.push(ch);
        }
    }
    out
}
