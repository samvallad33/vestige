use super::*;

pub(super) fn load_or_create_offline_key(rules_dir: &Path) -> Option<[u8; 32]> {
    if std::fs::create_dir_all(rules_dir).is_err() {
        return None;
    }
    let key_path = rules_dir.join("offline.key");
    match std::fs::read(&key_path) {
        Ok(b) if b.len() == 32 => {
            let mut arr = [0u8; 32];
            arr.copy_from_slice(&b);
            Some(arr)
        }
        _ => {
            let mut arr = [0u8; 32];
            if getrandom::fill(&mut arr).is_err() {
                return None;
            }
            if std::fs::write(&key_path, arr).is_err() {
                return None;
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                if let Err(err) =
                    std::fs::set_permissions(&key_path, std::fs::Permissions::from_mode(0o600))
                {
                    tracing::warn!(error = %err, "could not restrict the offline rules key to its owner");
                }
            }
            Some(arr)
        }
    }
}

pub fn sync_offline_rules_context_snapshot(storage: &Storage) {
    let rules_dir = storage.data_dir().join("rules");
    let Some(key_bytes) = load_or_create_offline_key(&rules_dir) else {
        return;
    };
    let items = crate::rules_hook::collect_authoritative_rules(storage, None);
    if let Err(err) = vestige_hook::rules::write_offline_rules_context_with_key(
        storage.data_dir(),
        &key_bytes,
        &items,
    ) {
        tracing::warn!(error = %err, "could not write the offline rules copy");
    }
}

pub fn sync_offline_lessons_snapshot(storage: &Storage) {
    sync_offline_rules_context_snapshot(storage);
    let data_dir = storage.data_dir();
    let rules_dir = data_dir.join("rules");
    let Some(key_bytes) = load_or_create_offline_key(&rules_dir) else {
        return;
    };
    let Ok(retired) = storage.superseded_node_ids() else {
        return;
    };
    let mut lessons = Vec::new();
    for id in storage.resolve_handle("has:decision-why").ids {
        if retired.contains(&id) {
            continue;
        }
        let Ok(Some(node)) = storage.get_node(&id) else {
            continue;
        };
        if node.suppression_count > 0 || !node.is_currently_valid() {
            continue;
        }
        let Some(dw) = vestige_core::codebase::DecisionWhy::parse_from_content(&node.content)
        else {
            continue;
        };
        let rejected: Vec<Value> = dw
            .rejected_tokens()
            .into_iter()
            .map(|(tok, why)| json!({ "token": tok, "why": why }))
            .collect();
        if rejected.is_empty() {
            continue;
        }
        let repo_roots: Vec<String> = node
            .tags
            .iter()
            .filter_map(|t| t.strip_prefix("git-root:"))
            .map(normalize_repo_tag_path)
            .filter(|s| !s.is_empty())
            .collect();
        for tag in &node.tags {
            if let Some(rel) = tag.strip_prefix("file:") {
                let clean = rel.trim().trim_start_matches("./").replace('\\', "/");
                if !clean.is_empty() {
                    lessons.push(json!({
                        "id": node.id,
                        "file": clean,
                        "invariant": dw.invariant,
                        "rejected": rejected,
                        "repo_roots": repo_roots,
                    }));
                }
            }
        }
    }
    let lessons_val = Value::Array(lessons);
    let Ok(canonical_lessons) = serde_json::to_vec(&lessons_val) else {
        return;
    };
    let mac_hex = blake3::keyed_hash(&key_bytes, &canonical_lessons)
        .to_hex()
        .to_string();
    let envelope = json!({
        "version": 1u32,
        "mac_hex": mac_hex,
        "lessons": lessons_val,
    });
    if let Ok(encoded) = serde_json::to_vec_pretty(&envelope) {
        static SNAP_NONCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let nonce = SNAP_NONCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let tmp = rules_dir.join(format!(
            "offline_lessons.json.tmp.{}.{nonce}",
            std::process::id()
        ));
        let dest = rules_dir.join("offline_lessons.json");
        if std::fs::write(&tmp, &encoded).is_ok() {
            let mut replaced = false;
            let mut last_err = None;
            for attempt in 0..6u64 {
                match std::fs::rename(&tmp, &dest) {
                    Ok(()) => {
                        replaced = true;
                        break;
                    }
                    Err(err) => {
                        last_err = Some(err);
                        std::thread::sleep(std::time::Duration::from_millis(5 + attempt * 5));
                    }
                }
            }
            if !replaced {
                let _ = std::fs::remove_file(&tmp);
                if let Some(err) = last_err {
                    tracing::warn!(error = %err, "could not replace the offline lessons copy");
                }
            }
        }
    }
}

/// How old the offline copies may get with no write to the log: a lesson can start or stop being valid
/// by its dates alone.
pub(super) const OFFLINE_COPY_MAX_AGE: std::time::Duration = std::time::Duration::from_mins(1);

/// What the offline copies of one store were last written from.
pub(super) struct OfflineCopies {
    pub(super) log_head: u64,
    pub(super) files: Vec<Option<(u64, std::time::SystemTime)>>,
    pub(super) at: Instant,
}

/// The size and time of each offline copy, so one that was edited, replaced or deleted is written again.
pub(super) fn offline_copy_stamps(data_dir: &Path) -> Vec<Option<(u64, std::time::SystemTime)>> {
    ["offline_lessons.json", "rules_context.json", "offline.key"]
        .iter()
        .map(|name| {
            let meta = std::fs::metadata(data_dir.join("rules").join(name)).ok()?; // SILENT-OK: a missing copy is written again
            Some((meta.len(), meta.modified().ok()?)) // SILENT-OK: a copy with no readable time is written again
        })
        .collect()
}

/// Writes the offline copies only when they can differ from the ones on disk. This runs on every hook
/// call and every connection, and writing them reads every lesson and rule in the store: on a large
/// store that made each tool call wait for seconds.
pub(super) fn refresh_offline_copies(storage: &Storage) {
    static WRITTEN: std::sync::OnceLock<std::sync::Mutex<HashMap<PathBuf, OfflineCopies>>> =
        std::sync::OnceLock::new();

    let data_dir = storage.data_dir();
    // Read before the copies are written: a save that lands meanwhile makes the next call write again
    let log_head = crate::strata_memory::head_seq(storage);
    let mut written = WRITTEN
        .get_or_init(std::sync::Mutex::default)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let stamps = offline_copy_stamps(data_dir);
    let head_marker = data_dir.join("rules").join(".offline_head");
    if let (Some(head), Some(last)) = (log_head, written.get(data_dir))
        && last.log_head == head
        && last.at.elapsed() < OFFLINE_COPY_MAX_AGE
        && last.files == stamps
        && stamps.iter().all(Option::is_some)
    {
        return;
    }
    // Skip expensive full-store snapshot rebuild on cold daemon boot when log head is unchanged.
    if let Some(head) = log_head
        && stamps.iter().all(Option::is_some)
        && std::fs::read_to_string(&head_marker)
            .ok() // SILENT-OK: missing or unreadable marker forces a fresh snapshot write
            .and_then(|s| s.trim().parse::<u64>().ok()) // SILENT-OK: invalid marker forces a fresh snapshot write
            == Some(head)
    {
        written.insert(
            data_dir.to_path_buf(),
            OfflineCopies {
                log_head: head,
                files: stamps,
                at: Instant::now(),
            },
        );
        return;
    }
    sync_offline_lessons_snapshot(storage);
    match log_head {
        Some(log_head) => {
            let _ = std::fs::write(&head_marker, log_head.to_string()); // SILENT-OK: next boot rebuilds if marker write fails
            written.insert(
                data_dir.to_path_buf(),
                OfflineCopies {
                    log_head,
                    files: offline_copy_stamps(data_dir),
                    at: Instant::now(),
                },
            );
        }
        None => {
            written.remove(data_dir);
        }
    }
}

pub fn ensure_compiled_rules_bootstrapped(storage: &Storage) {
    static VERIFIED_SNAP: std::sync::OnceLock<
        std::sync::Mutex<HashMap<PathBuf, (u64, std::time::SystemTime)>>,
    > = std::sync::OnceLock::new();

    refresh_offline_copies(storage);
    let data_dir = storage.data_dir();
    let snap_path = vestige_hook::rules::rules_snapshot_path(data_dir);
    let snap_stamp = std::fs::metadata(&snap_path)
        .ok()
        .and_then(|m| Some((m.len(), m.modified().ok()?)));
    // A lost snapshot beside its last-good copy is rebuilt like any other corrupt one.
    let snap_exists = vestige_hook::rules::has_rules_state(data_dir);
    if let Some(stamp) = snap_stamp {
        let verified = VERIFIED_SNAP
            .get_or_init(std::sync::Mutex::default)
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if verified.get(data_dir) == Some(&stamp) {
            return;
        }
    }
    if snap_exists {
        match vestige_hook::rules::try_load_snapshot(data_dir) {
            Ok(Some(snap)) if snap.schema_version >= vestige_hook::rules::RULES_SCHEMA_VERSION => {
                if let Some(stamp) = snap_stamp {
                    VERIFIED_SNAP
                        .get_or_init(std::sync::Mutex::default)
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .insert(data_dir.to_path_buf(), stamp);
                }
                return;
            }
            Ok(_) | Err(vestige_hook::rules::RuleStoreError::SchemaMismatch { .. }) => {
                VERIFIED_SNAP
                    .get_or_init(std::sync::Mutex::default)
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .remove(data_dir);
            }
            Err(err) => {
                VERIFIED_SNAP
                    .get_or_init(std::sync::Mutex::default)
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .remove(data_dir);
                if let Some(copy_path) =
                    vestige_hook::rules::preserve_corrupt_snapshot_copy(data_dir)
                {
                    tracing::warn!(copy_path = %copy_path.display(), dir = %data_dir.display(), "preserved corrupt compiled_rules.json copy before rebuilding from Strata");
                }
                tracing::error!(error = %err, dir = %data_dir.display(), "compiled_rules.json corrupt during bootstrap; preserving bytes and rebuilding from Strata");
            }
        }
    } else {
        VERIFIED_SNAP
            .get_or_init(std::sync::Mutex::default)
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(data_dir);
    }
    let retired = match storage.superseded_node_ids() {
        Ok(ids) => ids,
        Err(err) => {
            tracing::error!(error = %err, "ensure_compiled_rules_bootstrapped aborted: superseded_node_ids failed");
            return;
        }
    };
    let all_nodes = match storage.get_all_nodes(i32::MAX, 0) {
        Ok(nodes) => nodes,
        Err(err) => {
            tracing::error!(error = %err, "ensure_compiled_rules_bootstrapped aborted: get_all_nodes failed");
            return;
        }
    };
    let mut live_ids: HashSet<String> = HashSet::new();
    let mut records: Vec<(String, String, String, Vec<String>, String, i64)> = Vec::new();
    for node in all_nodes {
        if !retired.contains(&node.id) && node.suppression_count == 0 && node.is_currently_valid() {
            live_ids.insert(node.id.clone());
            if !vestige_hook::rules::compile_memory_to_rules(
                &node.id,
                &node.content,
                &node.node_type,
                &node.tags,
                "user",
                node.created_at.timestamp_millis(),
            )
            .is_empty()
            {
                records.push((
                    node.id,
                    node.content,
                    node.node_type,
                    node.tags,
                    "user".to_string(),
                    node.created_at.timestamp_millis(),
                ));
            }
        }
    }
    if (!records.is_empty() || snap_exists)
        && let Err(err) = vestige_hook::rules::bootstrap_snapshot_preserving_live(
            data_dir,
            records.iter().map(|(id, content, nt, tags, scope, ts)| {
                (
                    id.as_str(),
                    content.as_str(),
                    nt.as_str(),
                    tags.as_slice(),
                    scope.as_str(),
                    *ts,
                )
            }),
            Some(&live_ids),
        )
    {
        tracing::error!(error = %err, dir = %data_dir.display(), "rulesBootstrapError: failed to bootstrap compiled rules snapshot");
    }
}

pub(super) struct CachedEffectiveRules {
    pub(super) stamps: Vec<Option<(u64, std::time::SystemTime)>>,
    pub(super) engine: Option<Arc<vestige_hook::rules::RuleEngine>>,
}

pub(super) fn extra_rule_data_dirs(primary_dir: &Path) -> Vec<PathBuf> {
    let mut extra_dirs: Vec<PathBuf> = Vec::new();
    if let Ok(raw) = std::env::var("VESTIGE_EXTRA_DATA_DIRS") {
        let sep = if cfg!(windows) { ';' } else { ':' };
        for trimmed in raw.split(sep).map(str::trim).filter(|s| !s.is_empty()) {
            let p = PathBuf::from(trimmed);
            if p != primary_dir && !extra_dirs.contains(&p) {
                extra_dirs.push(p);
            }
        }
    }
    extra_dirs
}

pub(super) fn rule_dir_stamps(dirs: &[PathBuf]) -> Vec<Option<(u64, std::time::SystemTime)>> {
    dirs.iter()
        .map(|d| {
            let meta = std::fs::metadata(vestige_hook::rules::rules_snapshot_path(d)).ok()?; // SILENT-OK: missing snapshot forces reload
            Some((meta.len(), meta.modified().ok()?)) // SILENT-OK: unreadable mtime forces reload
        })
        .collect()
}

pub(super) fn try_load_effective_rule_engine(
    primary_dir: &Path,
) -> Result<Option<Arc<vestige_hook::rules::RuleEngine>>, vestige_hook::rules::RuleStoreError> {
    static ENGINE_CACHE: std::sync::OnceLock<
        std::sync::Mutex<HashMap<Vec<PathBuf>, CachedEffectiveRules>>,
    > = std::sync::OnceLock::new();

    let mut dirs = Vec::with_capacity(2);
    dirs.push(primary_dir.to_path_buf());
    dirs.extend(extra_rule_data_dirs(primary_dir));
    let stamps = rule_dir_stamps(&dirs);
    let any_exists_without_stamp = dirs
        .iter()
        .zip(stamps.iter())
        .any(|(d, st)| st.is_none() && vestige_hook::rules::has_rules_state(d));
    if !any_exists_without_stamp {
        let cache = ENGINE_CACHE
            .get_or_init(std::sync::Mutex::default)
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(hit) = cache.get(&dirs)
            && hit.stamps == stamps
        {
            return Ok(hit.engine.clone());
        }
    }
    let snap = try_load_effective_rules_snapshot(primary_dir)?;
    let engine = if snap.rules.is_empty() {
        None
    } else {
        let built = vestige_hook::rules::RuleEngine::try_new(&snap)
            .map_err(vestige_hook::rules::RuleStoreError::Compile)?;
        Some(Arc::new(built))
    };
    if !any_exists_without_stamp {
        ENGINE_CACHE
            .get_or_init(std::sync::Mutex::default)
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                dirs,
                CachedEffectiveRules {
                    stamps,
                    engine: engine.clone(),
                },
            );
    }
    Ok(engine)
}

pub(super) fn try_load_effective_rules_snapshot(
    primary_dir: &Path,
) -> Result<vestige_hook::rules::CompiledRuleSet, vestige_hook::rules::RuleStoreError> {
    try_load_rules_with_backups(primary_dir, &extra_rule_data_dirs(primary_dir))
}

/// Every store's rules. A store whose snapshot fails verification is served from its own signed
/// last-good copy. A store with neither fails the whole load, so no store's rules are dropped.
pub(super) fn try_load_rules_with_backups(
    primary_dir: &Path,
    extra_dirs: &[PathBuf],
) -> Result<vestige_hook::rules::CompiledRuleSet, vestige_hook::rules::RuleStoreError> {
    vestige_hook::rules::try_load_merged_snapshot_with(primary_dir, extra_dirs, |dir| {
        vestige_hook::rules::try_load_snapshot(dir).or_else(|err| {
            match vestige_hook::rules::try_load_last_good_snapshot(dir) {
                Ok(Some(backup)) => {
                    tracing::error!(
                        error = %err,
                        dir = %dir.display(),
                        "compiled_rules.json failed verification; serving signed last_good backup"
                    );
                    Ok(Some(backup))
                }
                Ok(None) => Err(err),
                Err(backup_err) => {
                    tracing::error!(error = %backup_err, dir = %dir.display(), "last_good backup unusable");
                    Err(err)
                }
            }
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use vestige_hook::rules::{CompiledPredicate, CompiledRule, CompiledRuleSet, RuleSurface};

    fn save_one_rule(dir: &Path, rule_id: &str) -> Result<(), String> {
        let mut set = CompiledRuleSet {
            rules: vec![CompiledRule {
                rule_id: rule_id.to_string(),
                source_memory_id: format!("mem-{rule_id}"),
                surface: RuleSurface::ToolShell,
                summary: "never write to secrets".to_string(),
                predicate: CompiledPredicate::ForbidPathPrefix {
                    path_fragment: "secrets/".to_string(),
                },
                scope: "user".to_string(),
                explicit_owner: true,
                created_at_ms: 0,
            }],
            ..CompiledRuleSet::default()
        };
        vestige_hook::rules::save_snapshot_atomic(dir, &mut set)
    }

    #[test]
    fn a_backup_served_for_one_store_keeps_the_other_stores_rules()
    -> Result<(), Box<dyn std::error::Error>> {
        let primary = tempfile::tempdir()?;
        let extra = tempfile::tempdir()?;
        save_one_rule(primary.path(), "primary")?;
        save_one_rule(extra.path(), "extra")?;
        let extras = [extra.path().to_path_buf()];
        std::fs::write(
            vestige_hook::rules::rules_snapshot_path(primary.path()),
            "{not json",
        )?;
        let served = try_load_rules_with_backups(primary.path(), &extras)?;
        let ids: Vec<&str> = served.rules.iter().map(|r| r.rule_id.as_str()).collect();
        assert_eq!(ids, ["primary", "extra"]);

        // A store with no usable copy fails the load instead of being left out.
        std::fs::write(
            vestige_hook::rules::rules_snapshot_path(extra.path()),
            "{not json",
        )?;
        std::fs::remove_file(extra.path().join("rules/compiled_rules.last_good.json"))?;
        let unusable = try_load_rules_with_backups(primary.path(), &extras);
        assert!(unusable.is_err(), "{unusable:?}");
        Ok(())
    }

    #[test]
    fn a_backup_that_appears_alone_is_not_hidden_by_a_cached_empty_engine()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        assert!(try_load_effective_rule_engine(dir.path())?.is_none());
        std::fs::create_dir_all(dir.path().join("rules"))?;
        std::fs::write(
            dir.path().join("rules/compiled_rules.last_good.json"),
            "{not json",
        )?;
        assert!(try_load_effective_rule_engine(dir.path()).is_err());
        Ok(())
    }

    #[test]
    fn a_lost_snapshot_is_rebuilt_even_when_the_log_holds_no_rules()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let storage = crate::strata_memory::open(dir.path().join("store"))?;
        save_one_rule(storage.data_dir(), "stale")?;
        std::fs::remove_file(vestige_hook::rules::rules_snapshot_path(storage.data_dir()))?;
        ensure_compiled_rules_bootstrapped(storage.as_ref());
        let rebuilt = vestige_hook::rules::try_load_snapshot(storage.data_dir())?;
        assert_eq!(rebuilt.map(|set| set.rules.len()), Some(0));
        Ok(())
    }
}
