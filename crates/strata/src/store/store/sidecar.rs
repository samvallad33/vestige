use super::{
    BTreeMap, HashMap, HashMapExt, INTENT_INDEX_FILE, INTENT_INDEX_LOG, INTENT_LOG_CHECKSUM_LEN,
    IntentDurable, IntentIndexEntry, IntentLogRecord, LOG_DIR, MAX_INTENT_FRAME, Path, SIDE_FILES,
    StoreError, Write, borsh_vec,
};

pub(super) fn create_private_dir_all(path: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        std::fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(path)?;
        set_private_dir(path)
    }
    #[cfg(not(unix))]
    {
        std::fs::create_dir_all(path)
    }
}

#[cfg_attr(
    not(unix),
    expect(
        clippy::unnecessary_wraps,
        reason = "Unix implementation enforces 0700 directory permissions via io::Result"
    )
)]
pub(super) fn set_private_dir(path: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700))
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        Ok(())
    }
}

#[cfg_attr(
    not(unix),
    expect(
        clippy::unnecessary_wraps,
        reason = "Unix implementation fsyncs directory fd via io::Result"
    )
)]
pub(super) fn sync_dir(dir: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        std::fs::File::open(dir)?.sync_all()
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
        Ok(())
    }
}

pub(super) fn copy_private_file(from: &Path, to: &Path) -> std::io::Result<()> {
    let mut source = std::fs::File::open(from)?;
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut target = options.open(to)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        target.set_permissions(std::fs::Permissions::from_mode(0o600))?;
    }
    std::io::copy(&mut source, &mut target)?;
    target.sync_all()
}

pub(super) fn publish_backup(
    staging: &Path,
    dest: &Path,
    dest_is_new: bool,
) -> std::io::Result<()> {
    if dest_is_new {
        crate::log::rename_with_windows_retry(staging, dest)?;
        return match dest.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => sync_dir(parent),
            _ => sync_dir(Path::new(".")),
        };
    }
    set_private_dir(dest)?;
    let staging_log = staging.join(LOG_DIR);
    let dest_log = dest.join(LOG_DIR);
    if std::fs::symlink_metadata(&dest_log).is_err() {
        crate::log::rename_with_windows_retry(&staging_log, &dest_log)?;
    } else {
        set_private_dir(&dest_log)?;
        let mut names = Vec::new();
        for entry in std::fs::read_dir(&staging_log)? {
            names.push(entry?.file_name());
        }
        names.sort();
        for name in &names {
            crate::log::rename_with_windows_retry(&staging_log.join(name), &dest_log.join(name))?;
        }
    }
    sync_dir(&dest_log)?;
    for side in SIDE_FILES {
        let staged_file = staging.join(side);
        if staged_file.exists() {
            crate::log::rename_with_windows_retry(&staged_file, &dest.join(side))?;
        }
    }
    sync_dir(dest)?;
    let _ = std::fs::remove_dir_all(staging);
    Ok(())
}

pub(super) fn load_intent_index(
    dir: &Path,
) -> Result<BTreeMap<(String, String), IntentIndexEntry>, StoreError> {
    let bytes = match std::fs::read(dir.join(INTENT_INDEX_FILE)) {
        Ok(bytes) => bytes,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(BTreeMap::new()),
        Err(err) => return Err(StoreError::Io(err)),
    };
    borsh::from_slice(&bytes)
        .map_err(|e| StoreError::Verify(format!("intent index side file is unreadable: {e}")))
}

pub(super) fn load_intent_state(dir: &Path) -> Result<IntentDurable, StoreError> {
    let mut index: HashMap<String, HashMap<String, IntentIndexEntry>> = HashMap::new();
    for ((scope, intent_id), entry) in load_intent_index(dir)? {
        index.entry(scope).or_default().insert(intent_id, entry);
    }
    let path = dir.join(INTENT_INDEX_LOG);
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Ok(IntentDurable { index, log_len: 0 });
        }
        Err(err) => return Err(StoreError::Io(err)),
    };
    let mut offset = 0usize;
    while offset < bytes.len() {
        let rest = bytes.len() - offset;
        let Some(len_arr) = bytes
            .get(offset..offset + 4)
            .and_then(|s| <[u8; 4]>::try_from(s).ok())
        else {
            break;
        };
        let len = u32::from_le_bytes(len_arr) as usize;
        let Some(total) = 4usize
            .checked_add(len)
            .and_then(|n| n.checked_add(INTENT_LOG_CHECKSUM_LEN))
        else {
            break;
        };
        if len == 0 || len > MAX_INTENT_FRAME {
            if total <= rest {
                return Err(StoreError::Verify(format!(
                    "intent log frame at byte {offset} claims {len} payload bytes"
                )));
            }
            break;
        }
        if total > rest {
            break;
        }
        let (Some(payload), Some(checksum)) = (
            bytes.get(offset + 4..offset + 4 + len),
            bytes.get(offset + 4 + len..offset + total),
        ) else {
            break;
        };
        if blake3::hash(payload)
            .as_bytes()
            .get(..INTENT_LOG_CHECKSUM_LEN)
            != Some(checksum)
        {
            return Err(StoreError::Verify(format!(
                "intent log checksum failed at byte {offset}"
            )));
        }
        let record: IntentLogRecord = borsh::from_slice(payload).map_err(|e| {
            StoreError::Verify(format!(
                "intent log frame at byte {offset} is unreadable: {e}"
            ))
        })?;
        index
            .entry(record.scope)
            .or_default()
            .entry(record.intent_id)
            .or_insert(IntentIndexEntry {
                node_id: record.node_id,
                effect_seq: record.effect_seq,
                response_digest: record.response_digest,
            });
        offset += total;
    }
    // Read-only load_intent_index must not truncate the log without holding DirLock;
    // append_intent_record rewrites from valid `prefix = &bytes[..offset]` under DirLock.
    Ok(IntentDurable {
        index,
        log_len: offset as u64,
    })
}

pub(super) fn append_intent_record(
    dir: &Path,
    valid_len: u64,
    record: &IntentLogRecord,
) -> Result<u64, StoreError> {
    let payload = borsh_vec(record)?;
    if payload.is_empty() || payload.len() > MAX_INTENT_FRAME {
        return Err(StoreError::InvalidInput(
            "intent log record does not fit one frame".into(),
        ));
    }
    let payload_len_u32 = u32::try_from(payload.len())
        .map_err(|_| StoreError::InvalidInput("intent log record exceeds u32 frame cap".into()))?;
    let digest = blake3::hash(&payload);
    let mut frame = Vec::with_capacity(4 + payload.len() + INTENT_LOG_CHECKSUM_LEN);
    frame.extend_from_slice(&payload_len_u32.to_le_bytes());
    frame.extend_from_slice(&payload);
    frame.extend_from_slice(
        digest
            .as_bytes()
            .get(..INTENT_LOG_CHECKSUM_LEN)
            .unwrap_or(&[]),
    );

    let path = dir.join(INTENT_INDEX_LOG);
    let valid_usize = usize::try_from(valid_len)
        .map_err(|_| StoreError::Verify("intent log prefix overflows usize".into()))?;
    let existing = match std::fs::read(&path) {
        Ok(bytes) => {
            if bytes.len() < valid_usize {
                return Err(StoreError::Verify(
                    "intent log is shorter than its last durable prefix".into(),
                ));
            }
            bytes
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            if valid_len > 0 {
                return Err(StoreError::Verify(
                    "intent log disappeared after recording durable entries".into(),
                ));
            }
            Vec::new()
        }
        Err(err) => return Err(StoreError::Io(err)),
    };
    let prefix = existing.get(..valid_usize).unwrap_or(&[]);
    let tmp_path = dir.join(format!(
        "{INTENT_INDEX_LOG}.{}.{valid_len}.tmp",
        std::process::id()
    ));
    let mut options = std::fs::OpenOptions::new();
    options.create(true).truncate(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let written = (|| -> std::io::Result<()> {
        let mut tmp_file = options.open(&tmp_path)?;
        tmp_file.write_all(prefix)?;
        tmp_file.write_all(&frame)?;
        tmp_file.sync_all()?;
        drop(tmp_file);
        crate::log::rename_with_windows_retry(&tmp_path, &path)?;
        sync_dir(dir)
    })();
    if let Err(err) = written {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(StoreError::Io(err));
    }
    Ok(valid_len + frame.len() as u64)
}
