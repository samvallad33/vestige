use super::{
    EffectProof, MERGE_POLICY_FILE, MergeOperation, MergePolicy, NodeRecord, NodeWrite, Path,
    PathBuf, Refold, STRATA_REPLAY_BOUNDARY, StorageError, StrataStore, Value,
    finalize_replay_mismatches, hex32, json, ms_to_dt, parse_receipt_seq, receipt_id_for,
    seed_replay_mismatches,
};

pub(super) fn merge_policy_path(data_dir: &Path) -> PathBuf {
    data_dir.join(MERGE_POLICY_FILE)
}

pub(super) fn merge_policy_from_env() -> MergePolicy {
    let default = MergePolicy::default();
    let env_f32 = |name: &str, fallback: f32| {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .unwrap_or(fallback)
    };
    let auto_apply = std::env::var("VESTIGE_MERGE_AUTO_APPLY")
        .ok()
        .map_or(default.auto_apply, |v| {
            v == "1" || v.eq_ignore_ascii_case("true")
        });
    MergePolicy::new(
        env_f32("VESTIGE_MERGE_MATCH_THRESHOLD", default.match_threshold),
        env_f32(
            "VESTIGE_MERGE_POSSIBLE_THRESHOLD",
            default.possible_threshold,
        ),
        auto_apply,
    )
}

pub(super) fn read_merge_policy_file(data_dir: &Path) -> Result<Option<MergePolicy>, StorageError> {
    let bytes = match std::fs::read(merge_policy_path(data_dir)) {
        Ok(bytes) => bytes,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(StorageError::Io(err)),
    };
    let p: MergePolicy = serde_json::from_slice(&bytes)
        .map_err(|err| StorageError::Init(format!("merge policy file is not readable: {err}")))?;
    Ok(Some(MergePolicy::new(
        p.match_threshold,
        p.possible_threshold,
        p.auto_apply,
    )))
}

pub(super) fn rename_with_windows_retry(src: &Path, dst: &Path) -> std::io::Result<()> {
    let backoffs = [5u64, 10, 20, 40, 80, 160];
    let mut last_err = None;
    for attempt in 0..=backoffs.len() {
        match std::fs::rename(src, dst) {
            Ok(()) => return Ok(()),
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
    Err(last_err.unwrap_or_else(|| std::io::Error::other("atomic rename failed")))
}

pub(super) fn write_merge_policy_file(
    data_dir: &Path,
    policy: &MergePolicy,
) -> Result<(), StorageError> {
    let bytes = serde_json::to_vec(policy)
        .map_err(|err| StorageError::Init(format!("merge policy encode failed: {err}")))?;
    let tmp = data_dir.join(format!("{MERGE_POLICY_FILE}.{}.tmp", std::process::id()));
    std::fs::write(&tmp, bytes)?;
    let dst = merge_policy_path(data_dir);
    if let Err(err) = rename_with_windows_retry(&tmp, &dst) {
        let _ = std::fs::remove_file(&tmp);
        return Err(StorageError::Io(err));
    }
    Ok(())
}

pub(super) fn parse_op_frame(operation_id: &str) -> Option<u64> {
    let rest = operation_id.strip_prefix("op-")?;
    (rest.len() == 16 && rest.bytes().all(|b| b.is_ascii_hexdigit()))
        .then(|| u64::from_str_radix(rest, 16).ok())
        .flatten()
}

pub(super) fn live_node_writes(store: &StrataStore) -> Vec<NodeWrite> {
    store
        .node_writes()
        .into_iter()
        .filter(|w| {
            store
                .node_record(&w.record.id)
                .is_some_and(NodeRecord::is_live)
        })
        .collect()
}

pub(super) fn merge_operation(write: NodeWrite) -> MergeOperation {
    let reverts = write.reverts_frame_seq.map(|seq| format!("op-{seq:016x}"));
    let created_at = ms_to_dt(write.record.created_at_ms).to_rfc3339();
    let reason = if write.op_type == "undo" {
        Some(format!(
            "Reverted {} by appending a compensating record",
            reverts.as_deref().unwrap_or("the prior write")
        ))
    } else {
        Some("admitted node write".into())
    };
    MergeOperation {
        id: format!("op-{:016x}", write.frame_seq),
        plan_id: None,
        op_type: write.op_type.to_string(),
        status: write.status.to_string(),
        created_at: created_at.clone(),
        reverted_at: (write.status == "reverted").then_some(created_at),
        reverts_op_id: reverts,
        survivor_id: Some(write.record.id.clone()),
        affected_ids: vec![write.record.id],
        confidence: None,
        signals: None,
        reason,
    }
}

pub(super) fn replay_edge_receipt(
    store: &StrataStore,
    folded: &Refold,
    receipt_id: &str,
    edges: &[EffectProof],
) -> Result<Value, StorageError> {
    let Some(first) = edges.first() else {
        return Err(StorageError::NotFound(format!(
            "Receipt '{receipt_id}' was not found"
        )));
    };
    let receipt_id = receipt_id_for(first.effect_seq);
    let (live_digest, mut mismatches) = seed_replay_mismatches(store, folded);
    let live = store.edges();
    let mut listed = Vec::with_capacity(edges.len());
    for proof in edges {
        let (target, kind) = proof.edge.clone().unwrap_or_default();
        if !live
            .iter()
            .any(|e| e.source_id == proof.node_id && e.target_id == target && e.link_type == kind)
        {
            mismatches.push(format!("edge:{}:{kind}:{target}:missing", proof.node_id));
        }
        listed.push(json!({ "source": proof.node_id, "target": target, "kind": kind }));
    }
    let mismatches = finalize_replay_mismatches(folded, mismatches);
    Ok(json!({
        "action": "replay",
        "kind": "strata",
        "readOnly": true,
        "receiptId": receipt_id,
        "edge": listed.first(),
        "edges": listed,
        "effectSeq": first.effect_seq,
        "matched": mismatches.is_empty(),
        "mismatches": mismatches,
        "stateDigest": hex32(&live_digest),
        "replayedDigest": hex32(&folded.state_digest),
        "frames": folded.frames,
        "claimBoundary": STRATA_REPLAY_BOUNDARY,
    }))
}

pub(super) fn lookup_origin(store: &StrataStore, receipt_or_node: &str) -> Option<(String, u64)> {
    if let Some(seq) = parse_receipt_seq(receipt_or_node) {
        return store
            .origins()
            .into_iter()
            .find(|(_, origin)| *origin == seq);
    }
    store
        .origin_seq(receipt_or_node)
        .map(|seq| (receipt_or_node.to_string(), seq))
}
