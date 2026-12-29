use vestige_telemetry::{
    EventKind, GateVerdict, PassportEventKind, RuntimeKind, TelemetryFrame, encode_hex_32, fnv1a_64,
};

/// Decoded inspection summary for a validated 256-byte `TelemetryFrame` across the live bridge.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedFrameSummary {
    pub kind: EventKind,
    pub seq: u64,
    pub timestamp_us: u64,
    pub focus_kind: &'static str,
    pub process_spawned: bool,
    pub decision: &'static str,
    pub runtime_name: &'static str,
    pub tool_label: String,
    pub rule_id: String,
    pub owasp_asi: String,
    pub target_preview: String,
    pub receipt_digest_hex: String,
    pub exit_code: Option<i32>,
    pub passport_status_code: Option<u32>,
    pub branch_id: Option<u64>,
    pub parent_branch_id: Option<u64>,
    pub itc_hex: Option<String>,
    pub intent_uid: Option<u64>,
    pub gate_uid: Option<u64>,
}

/// Decode a 256-byte wire `TelemetryFrame` into a structured inspection summary without lossy UTF-8 binary corruption.
#[must_use]
pub fn decode_frame_summary(bytes: &[u8]) -> Option<DecodedFrameSummary> {
    let frame = TelemetryFrame::read_unaligned(bytes)?;
    let kind = frame.kind();
    let seq = frame.header.seq;
    let timestamp_us = frame.header.timestamp_us;

    match kind {
        EventKind::RsbHydration => {
            let p = frame.as_rsb_hydration()?;
            Some(DecodedFrameSummary {
                kind,
                seq,
                timestamp_us,
                focus_kind: "memory",
                process_spawned: true,
                decision: "RECALLED",
                runtime_name: "Strata",
                tool_label: format!("RSB {}/{}", p.winning_count, p.candidate_count),
                rule_id: String::new(),
                owasp_asi: String::new(),
                target_preview: String::new(),
                receipt_digest_hex: String::new(),
                exit_code: None,
                passport_status_code: None,
                branch_id: None,
                parent_branch_id: None,
                itc_hex: None,
                intent_uid: None,
                gate_uid: None,
            })
        }
        EventKind::OperatorPreToolUse => {
            let p = frame.as_pre_tool_use()?;
            let is_block = p.verdict == GateVerdict::Block as u8;
            let is_warn = p.verdict == GateVerdict::Warn as u8;
            let tlen = usize::from(p.tool_label_len).min(p.tool_label.len());
            let rlen = usize::from(p.rule_id_len).min(p.rule_id.len());
            let alen = usize::from(p.owasp_asi_len).min(p.owasp_asi.len());
            let (flat, tplen) = p.target_preview_flat();

            let mut intent_key = [0_u8; 17];
            intent_key[..8].copy_from_slice(b"V_INTENT");
            intent_key[8] = p.runtime_id;
            intent_key[9..17].copy_from_slice(&p.session_hash.to_le_bytes());
            let intent_uid = fnv1a_64(&intent_key);

            let mut gate_key = [0_u8; 48];
            gate_key[0..8].copy_from_slice(&seq.to_le_bytes());
            gate_key[8..16].copy_from_slice(&p.session_hash.to_le_bytes());
            gate_key[16..24].copy_from_slice(&p.target_resource_id.to_le_bytes());
            gate_key[24..24 + rlen].copy_from_slice(&p.rule_id[..rlen]);
            let gate_uid = fnv1a_64(&gate_key[..24 + rlen]);

            let has_digest = p.receipt_digest.iter().any(|&b| b != 0);
            let receipt_digest_hex = if has_digest {
                encode_hex_32(&p.receipt_digest)
            } else {
                String::new()
            };

            Some(DecodedFrameSummary {
                kind,
                seq,
                timestamp_us,
                focus_kind: if is_block { "stop" } else { "allow" },
                process_spawned: !is_block,
                decision: if is_block {
                    "STOP"
                } else if is_warn {
                    "WARN"
                } else {
                    "ALLOW"
                },
                runtime_name: RuntimeKind::from_u8(p.runtime_id).display_name(),
                tool_label: String::from_utf8_lossy(&p.tool_label[..tlen]).into_owned(),
                rule_id: String::from_utf8_lossy(&p.rule_id[..rlen]).into_owned(),
                owasp_asi: String::from_utf8_lossy(&p.owasp_asi[..alen]).into_owned(),
                target_preview: String::from_utf8_lossy(&flat[..tplen]).into_owned(),
                receipt_digest_hex,
                exit_code: None,
                passport_status_code: None,
                branch_id: None,
                parent_branch_id: None,
                itc_hex: None,
                intent_uid: Some(intent_uid),
                gate_uid: Some(gate_uid),
            })
        }
        EventKind::OperatorPostToolUse => {
            let p = frame.as_post_tool_use()?;
            let tlen = usize::from(p.tool_label_len).min(p.tool_label.len());
            let slen = usize::from(p.slice_len).min(p.stdout_diff_slice.len());
            Some(DecodedFrameSummary {
                kind,
                seq,
                timestamp_us,
                focus_kind: "allow",
                process_spawned: true,
                decision: "ALLOW",
                runtime_name: RuntimeKind::from_u8(p.runtime_id).display_name(),
                tool_label: String::from_utf8_lossy(&p.tool_label[..tlen]).into_owned(),
                rule_id: String::new(),
                owasp_asi: String::new(),
                target_preview: String::from_utf8_lossy(&p.stdout_diff_slice[..slen]).into_owned(),
                receipt_digest_hex: String::new(),
                exit_code: Some(p.exit_code),
                passport_status_code: None,
                branch_id: None,
                parent_branch_id: None,
                itc_hex: None,
                intent_uid: None,
                gate_uid: None,
            })
        }
        EventKind::PassportLifecycle => {
            let p = frame.as_passport_lifecycle()?;
            let is_quarantine = p.lifecycle_kind == PassportEventKind::Quarantine as u8;
            let is_join = p.lifecycle_kind == PassportEventKind::Join as u8;
            let decision = if is_quarantine {
                "STOP"
            } else if is_join {
                "JOINED"
            } else {
                "FORKED"
            };
            let itc_hex = encode_hex_32(&p.itc_pair_bytes);
            Some(DecodedFrameSummary {
                kind,
                seq,
                timestamp_us,
                focus_kind: if is_quarantine { "stop" } else { "allow" },
                process_spawned: !is_quarantine,
                decision,
                runtime_name: "Passport",
                tool_label: format!("branch {:016x}", p.branch_id),
                rule_id: String::new(),
                owasp_asi: String::new(),
                target_preview: format!(
                    "parent {:016x} status {} itc {}",
                    p.parent_branch_id,
                    p.status_code,
                    &itc_hex[..16]
                ),
                receipt_digest_hex: String::new(),
                exit_code: None,
                passport_status_code: Some(p.status_code),
                branch_id: Some(p.branch_id),
                parent_branch_id: Some(p.parent_branch_id),
                itc_hex: Some(itc_hex),
                intent_uid: None,
                gate_uid: None,
            })
        }
        EventKind::StrataCommit => {
            let p = frame.as_strata_commit()?;
            Some(DecodedFrameSummary {
                kind,
                seq,
                timestamp_us,
                focus_kind: "memory",
                process_spawned: true,
                decision: "SEALED",
                runtime_name: "Strata",
                tool_label: "StrataCommit".to_string(),
                rule_id: String::new(),
                owasp_asi: String::new(),
                target_preview: encode_hex_32(&p.merkle_tip),
                receipt_digest_hex: encode_hex_32(&p.receipt_id),
                exit_code: None,
                passport_status_code: None,
                branch_id: None,
                parent_branch_id: None,
                itc_hex: None,
                intent_uid: None,
                gate_uid: None,
            })
        }
        EventKind::EventsDropped => {
            let p = frame.as_events_dropped()?;
            Some(DecodedFrameSummary {
                kind,
                seq,
                timestamp_us,
                focus_kind: "memory",
                process_spawned: true,
                decision: "DROPPED",
                runtime_name: "Telemetry",
                tool_label: format!("missed {}", p.missed_count),
                rule_id: String::new(),
                owasp_asi: String::new(),
                target_preview: String::new(),
                receipt_digest_hex: String::new(),
                exit_code: None,
                passport_status_code: None,
                branch_id: None,
                parent_branch_id: None,
                itc_hex: None,
                intent_uid: None,
                gate_uid: None,
            })
        }
        EventKind::Heartbeat | EventKind::Unknown => Some(DecodedFrameSummary {
            kind,
            seq,
            timestamp_us,
            focus_kind: "allow",
            process_spawned: true,
            decision: "HEARTBEAT",
            runtime_name: "Telemetry",
            tool_label: "Heartbeat".to_string(),
            rule_id: String::new(),
            owasp_asi: String::new(),
            target_preview: String::new(),
            receipt_digest_hex: String::new(),
            exit_code: None,
            passport_status_code: None,
            branch_id: None,
            parent_branch_id: None,
            itc_hex: None,
            intent_uid: None,
            gate_uid: None,
        }),
    }
}
