use super::*;

pub(super) fn save_snapshot_atomic_locked(
    data_dir: &Path,
    set: &mut CompiledRuleSet,
) -> Result<(), String> {
    validate_snapshot_rules(&set.rules)?;
    let path = rules_snapshot_path(data_dir);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create rules dir failed: {e}"))?;
    }
    set.schema_version = RULES_SCHEMA_VERSION;
    set.revision = set.revision.saturating_add(1);
    set.updated_at_ms = now_epoch_ms();
    set.sha256 = canonical_rules_sha256(&set.rules)?;

    let json =
        serde_json::to_vec_pretty(set).map_err(|e| format!("serialize rules failed: {e}"))?;
    let verified: CompiledRuleSet = serde_json::from_slice(&json)
        .map_err(|e| format!("verify serialized rules failed: {e}"))?;
    let verified_sha = canonical_rules_sha256(&verified.rules)?;
    if verified.sha256 != verified_sha {
        return Err(format!(
            "verify serialized rules sha256 mismatch: expected {}, got {verified_sha}",
            verified.sha256
        ));
    }

    write_file_atomic(&path, &json, "rules snapshot")?;
    let key = load_or_create_offline_key(data_dir)?;
    let mac = keyed_last_good_mac(&key, &json);
    write_file_atomic(&rules_backup_path(data_dir), &json, "rules backup")?;
    let mac_hex = mac.iter().fold(String::with_capacity(64), |mut s, b| {
        let _ = write!(s, "{b:02x}"); // SILENT-OK: writing to a String cannot fail
        s
    });
    write_file_atomic(
        &rules_backup_sig_path(data_dir),
        mac_hex.as_bytes(),
        "rules backup sig",
    )?;
    Ok(())
}

pub fn save_snapshot_atomic(data_dir: &Path, set: &mut CompiledRuleSet) -> Result<(), String> {
    validate_snapshot_rules(&set.rules)?;
    let _lock = acquire_rules_lock(data_dir)?;
    save_snapshot_atomic_locked(data_dir, set)
}
