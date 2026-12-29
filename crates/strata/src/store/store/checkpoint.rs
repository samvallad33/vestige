use super::{
    BorshDeserialize, Checkpoint, LOG_DIR, META_NAME, Path, PathBuf, SIDE_FILES, StoreError,
    StoreMeta, StrataStore, Write, borsh_vec, checkpoint_hash, copy_private_file,
    create_private_dir_all, publish_backup, set_private_dir, sync_dir, verify_with_head,
};

impl StrataStore {
    pub(super) fn meta_path(&self) -> PathBuf {
        self.dir.join(META_NAME)
    }

    pub(super) fn pending_meta_path(&self) -> PathBuf {
        self.dir.join(format!("{META_NAME}.pending"))
    }

    pub(super) fn write_meta_atomic(
        &self,
        cp: &Checkpoint,
        target: &Path,
        tag: &str,
    ) -> Result<(), StoreError> {
        let meta = StoreMeta {
            magic: *b"STRSTME1",
            head_checkpoint_hash: checkpoint_hash(cp),
            head_log_seq: cp.log_seq,
        };
        let bytes = borsh_vec(&meta)?;
        let tmp = self
            .dir
            .join(format!("{META_NAME}.{tag}.{}.tmp", std::process::id()));
        {
            let mut f = std::fs::File::create(&tmp)?;
            f.write_all(&bytes)?;
            f.sync_all()?;
        }
        std::fs::rename(&tmp, target)?;
        if tag == "live" {
            let _ = std::fs::remove_file(self.pending_meta_path());
        }
        sync_dir(&self.dir)?;
        Ok(())
    }

    pub(super) fn write_anchor(&self, cp: &Checkpoint) -> Result<(), StoreError> {
        self.write_meta_atomic(cp, &self.meta_path(), "live")
    }

    pub(super) fn read_meta_checked(path: &Path) -> Result<Option<StoreMeta>, StoreError> {
        let bytes = match std::fs::read(path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => {
                return Err(StoreError::Verify(format!(
                    "store.meta unreadable ({}): {e}",
                    path.display()
                )));
            }
        };
        let meta = StoreMeta::try_from_slice(&bytes).map_err(|e| {
            StoreError::Verify(format!("store.meta corrupt ({}): {e}", path.display()))
        })?;
        if meta.magic != *b"STRSTME1" {
            return Err(StoreError::Verify(format!(
                "store.meta magic is not STRSTME1 ({})",
                path.display()
            )));
        }
        Ok(Some(meta))
    }

    pub(super) fn read_meta_from(path: &Path) -> Option<StoreMeta> {
        Self::read_meta_checked(path).ok().flatten() // SILENT-OK: callers that must see the error use read_meta_checked
    }

    pub(super) fn read_meta(&self) -> Option<StoreMeta> {
        Self::read_meta_from(&self.meta_path())
    }

    pub(super) fn read_pending_meta(&self) -> Option<StoreMeta> {
        Self::read_meta_from(&self.pending_meta_path())
    }

    pub(super) fn recover_and_verify_checkpoint_chain(&self) -> Result<(), StoreError> {
        if self.checkpoints.is_empty() {
            if self.pending_meta_path().exists()
                && let Ok(_lock) = self.log.acquire_exclusive()
            {
                let _ = std::fs::remove_file(self.pending_meta_path());
            }
            return self.verify_checkpoint_chain();
        }
        let recoverable_head = if let Some(head) = self.checkpoints.last() {
            let head_hash = checkpoint_hash(head);
            let pending_matches_head = self.read_pending_meta().is_some_and(|pending| {
                pending.head_log_seq == head.log_seq && pending.head_checkpoint_hash == head_hash
            });
            match self.read_meta() {
                Some(meta)
                    if meta.head_log_seq == head.log_seq
                        && meta.head_checkpoint_hash == head_hash =>
                {
                    if self.pending_meta_path().exists()
                        && let Ok(_lock) = self.log.acquire_exclusive()
                    {
                        let _ = std::fs::remove_file(self.pending_meta_path());
                    }
                    None
                }
                Some(meta) if self.checkpoints.len() >= 2 && meta.head_log_seq < head.log_seq => {
                    let prior_slice = self
                        .checkpoints
                        .get(..self.checkpoints.len() - 1)
                        .unwrap_or(&[]);
                    let meta_matches_ancestor = prior_slice.iter().any(|cp| {
                        cp.log_seq == meta.head_log_seq
                            && checkpoint_hash(cp) == meta.head_checkpoint_hash
                    });
                    (meta_matches_ancestor || pending_matches_head).then_some(*head)
                }
                None if pending_matches_head => Some(*head),
                _ => None,
            }
        } else {
            None
        };
        if let Some(head) = recoverable_head {
            let _lock = self.log.acquire_exclusive()?;
            let events = self
                .review_events
                .iter()
                .filter(|(seq, _, _)| *seq <= head.log_seq)
                .copied();
            verify_with_head(&self.checkpoints, Some(checkpoint_hash(&head)), events)
                .map_err(StoreError::from)?;
            self.write_anchor(&head)?;
        }
        self.verify_checkpoint_chain()
    }

    /// Verify the checkpoint chain and folded roots anchored by `store.meta`.
    pub fn verify_checkpoint_chain(&self) -> Result<(), StoreError> {
        let meta_opt = Self::read_meta_checked(&self.meta_path())?;
        let anchor = match (self.checkpoints.last(), meta_opt) {
            (None, None) => return Ok(()),
            (None, Some(_)) => {
                return Err(StoreError::Verify(
                    "store.meta exists but the log carries no checkpoint".into(),
                ));
            }
            (Some(_), None) => {
                return Err(StoreError::Verify(
                    "store.meta is missing but the log has frames".into(),
                ));
            }
            (Some(head), Some(meta)) => {
                if meta.head_log_seq != head.log_seq {
                    return Err(StoreError::Verify(format!(
                        "anchor log_seq {} does not match head checkpoint log_seq {}",
                        meta.head_log_seq, head.log_seq
                    )));
                }
                Some(meta.head_checkpoint_hash)
            }
        };
        let last_log_seq = self.checkpoints.last().map_or(0, |head| head.log_seq);
        let events = self
            .review_events
            .iter()
            .filter(|(seq, _, _)| *seq <= last_log_seq)
            .copied();
        verify_with_head(&self.checkpoints, anchor, events).map_err(StoreError::from)
    }

    /// Verify, seal, and atomically back up the store into `dest`.
    pub fn backup_to(&self, dest: impl AsRef<Path>) -> Result<(), StoreError> {
        let dest = dest.as_ref();
        let _guard = self.log.acquire_exclusive()?;
        self.log.verify_log()?;
        self.log.seal()?;
        let dest_is_new = match std::fs::metadata(dest) {
            Ok(_) => false,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => true,
            Err(err) => return Err(err.into()),
        };
        let staging = if dest_is_new {
            let name = dest.file_name().ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("backup destination {} has no name", dest.display()),
                )
            })?;
            let mut staged = std::ffi::OsString::from(".");
            staged.push(name);
            staged.push(format!(".partial-{}", std::process::id()));
            dest.with_file_name(staged)
        } else {
            dest.join(format!(".partial-{}", std::process::id()))
        };
        let published = self
            .stage_backup(&staging)
            .and_then(|()| publish_backup(&staging, dest, dest_is_new));
        if published.is_err() {
            let _ = std::fs::remove_dir_all(&staging);
        }
        Ok(published?)
    }

    pub(super) fn stage_backup(&self, staging: &Path) -> std::io::Result<()> {
        if std::fs::symlink_metadata(staging).is_ok() {
            std::fs::remove_dir_all(staging)?;
        }
        let staging_log = staging.join(LOG_DIR);
        create_private_dir_all(&staging_log)?;
        set_private_dir(staging)?;
        for entry in std::fs::read_dir(&self.log_dir)? {
            let path = entry?.path();
            if let Some(name) = path.file_name().and_then(|n| n.to_str())
                && name != "strata.lock"
            {
                copy_private_file(&path, &staging_log.join(name))?;
            }
        }
        for side in SIDE_FILES {
            let src = self.dir.join(side);
            if src.exists() {
                copy_private_file(&src, &staging.join(side))?;
            }
        }
        sync_dir(&staging_log)?;
        sync_dir(staging)
    }
}
