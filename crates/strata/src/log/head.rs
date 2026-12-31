use super::{
    BorshDeserialize, BorshSerialize, File, HEAD_SIG, HEAD_STATE, MAX_BATCH_FRAMES, Path,
    Signature, Signer, SigningKey, Site, StrataError, SyncPurpose, Write, format, fs, io, sync,
};

/// Domain separator for [`ActiveHeadSig`] Ed25519 signatures over the unsealed active segment.
pub const ACTIVE_HEAD_SIG_DOMAIN: &[u8] = b"vestige.strata.active-head.v1\0";

/// Ed25519 signature over the current unsealed active segment head (`head.sig`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct ActiveHeadSig {
    pub segment_no: u32,
    pub segment_id: [u8; 16],
    pub total_seq: u64,
    pub segment_frame_count: u64,
    pub last_frame_hash: [u8; 32],
    pub merkle_root: [u8; 32],
    pub signature: [u8; 64],
}

impl ActiveHeadSig {
    /// Canonical signing transcript for the active segment head.
    pub fn signing_message(
        segment_no: u32,
        segment_id: &[u8; 16],
        total_seq: u64,
        segment_frame_count: u64,
        last_frame_hash: &[u8; 32],
        merkle_root: &[u8; 32],
    ) -> Vec<u8> {
        let mut msg = Vec::with_capacity(ACTIVE_HEAD_SIG_DOMAIN.len() + 92);
        msg.extend_from_slice(ACTIVE_HEAD_SIG_DOMAIN);
        msg.extend_from_slice(&segment_no.to_le_bytes());
        msg.extend_from_slice(segment_id);
        msg.extend_from_slice(&total_seq.to_le_bytes());
        msg.extend_from_slice(&segment_frame_count.to_le_bytes());
        msg.extend_from_slice(last_frame_hash);
        msg.extend_from_slice(merkle_root);
        msg
    }

    pub fn sign(
        signing: &SigningKey,
        segment_no: u32,
        segment_id: [u8; 16],
        total_seq: u64,
        segment_frame_count: u64,
        last_frame_hash: [u8; 32],
        merkle_root: [u8; 32],
    ) -> Self {
        let msg = Self::signing_message(
            segment_no,
            &segment_id,
            total_seq,
            segment_frame_count,
            &last_frame_hash,
            &merkle_root,
        );
        Self {
            segment_no,
            segment_id,
            total_seq,
            segment_frame_count,
            last_frame_hash,
            merkle_root,
            signature: signing.sign(&msg).to_bytes(),
        }
    }

    pub fn verify_strict(&self, verifying: &ed25519_dalek::VerifyingKey) -> bool {
        let sig = Signature::from_bytes(&self.signature);
        let msg = Self::signing_message(
            self.segment_no,
            &self.segment_id,
            self.total_seq,
            self.segment_frame_count,
            &self.last_frame_hash,
            &self.merkle_root,
        );
        verifying.verify_strict(&msg, &sig).is_ok()
    }

    /// Verify `head.sig` against an active segment's scanned frames (`0..=MAX_BATCH_FRAMES` delta).
    #[allow(
        clippy::too_many_arguments,
        reason = "active segment header and scanned tail invariants verified atomically"
    )]
    pub fn verify_active_tail(
        &self,
        verifying: &ed25519_dalek::VerifyingKey,
        active_no: u32,
        active_id: &[u8; 16],
        active_header_hash: &[u8; 32],
        total_frames: u64,
        active_frame_count: u64,
        active_leaves: &[[u8; 32]],
        active_frame_hashes: &[[u8; 32]],
        prev_sealed: Option<(u32, [u8; 16], u64, [u8; 32])>,
    ) -> Result<(), String> {
        if !self.verify_strict(verifying) {
            return Err("head.sig: Ed25519 signature does not match strata.key".into());
        }
        let mismatch = |op: &str| {
            format!(
                "head.sig mismatch on active segment {active_no}: signed (seg={}, seq={}, frames={}) {op} on-disk (seg={active_no}, seq={total_frames}, frames={active_frame_count})",
                self.segment_no, self.total_seq, self.segment_frame_count,
            )
        };
        if self.segment_no == active_no {
            if &self.segment_id != active_id {
                return Err(format!(
                    "head.sig mismatch on active segment {active_no}: signed segment_id differs from on-disk header"
                ));
            }
            if active_frame_count < self.segment_frame_count || total_frames < self.total_seq {
                return Err(mismatch("exceeds"));
            }
            let seg_delta = active_frame_count - self.segment_frame_count;
            let total_delta = total_frames - self.total_seq;
            if seg_delta != total_delta || seg_delta > MAX_BATCH_FRAMES as u64 {
                return Err(mismatch("!="));
            }
            let signed_n = usize::try_from(self.segment_frame_count)
                .map_err(|_| "head.sig segment_frame_count overflows usize".to_string())?;
            let prefix_leaves = active_leaves
                .get(..signed_n)
                .ok_or_else(|| "head.sig prefix leaves out of bounds".to_string())?;
            let expected_hash = if signed_n == 0 {
                *active_header_hash
            } else {
                active_frame_hashes
                    .get(signed_n - 1)
                    .copied()
                    .ok_or_else(|| "head.sig prefix frame_hashes out of bounds".to_string())?
            };
            if self.last_frame_hash != expected_hash
                || self.merkle_root != format::merkle_root(prefix_leaves)
            {
                return Err(format!(
                    "head.sig mismatch on active segment {active_no}: signed digest/merkle root does not match committed prefix of {signed_n} frame(s)"
                ));
            }
            return Ok(());
        }
        if self.segment_no.saturating_add(1) == active_no
            && let Some((prev_no, prev_id, prev_frames, prev_root)) = prev_sealed
        {
            let total_delta = total_frames.checked_sub(self.total_seq).ok_or_else(|| {
                format!(
                    "head.sig mismatch after segment roll to {active_no}: signed seq {} exceeds on-disk {total_frames}",
                    self.total_seq
                )
            })?;
            if prev_no == self.segment_no
                && prev_id == self.segment_id
                && prev_frames == self.segment_frame_count
                && prev_root == self.merkle_root
                && active_frame_count == total_delta
                && total_delta <= MAX_BATCH_FRAMES as u64
            {
                return Ok(());
            }
        }
        Err(mismatch("!="))
    }
}

pub(super) fn head_state_tmp_name() -> String {
    format!("head.state.{}.tmp", std::process::id())
}

pub(super) fn head_sig_tmp_name() -> String {
    format!("head.sig.{}.tmp", std::process::id())
}

pub(super) fn read_borsh_opt<T: BorshDeserialize>(
    dir: &Path,
    name: &str,
) -> Result<Option<T>, StrataError> {
    let path = dir.join(name);
    #[cfg(windows)]
    let bytes = {
        let mut delay_ms = 2u64;
        let mut attempt = 0u8;
        loop {
            match fs::read(&path) {
                Ok(b) => break b,
                Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
                Err(e)
                    if attempt < 23
                        && (e.kind() == io::ErrorKind::PermissionDenied
                            || matches!(e.raw_os_error(), Some(5 | 32 | 33))) =>
                {
                    std::thread::sleep(std::time::Duration::from_millis(delay_ms));
                    delay_ms = (delay_ms * 2).min(50);
                    attempt += 1;
                }
                Err(e) => return Err(e.into()),
            }
        }
    };
    #[cfg(not(windows))]
    let bytes = match fs::read(&path) {
        Ok(b) => b,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    borsh::from_slice(&bytes)
        .map(Some)
        .map_err(|e| StrataError::Corrupt(format!("{name}: {e}")))
}

pub(super) fn stage_borsh<T: BorshSerialize>(
    dir: &Path,
    tmp_name: &str,
    value: &T,
) -> io::Result<()> {
    let tmp = dir.join(tmp_name);
    let staged = (|| {
        sync::guard_space(Site::HeadState)?;
        let mut f = File::create(&tmp)?;
        f.write_all(&borsh::to_vec(value)?)?;
        sync::sync_file(&f, SyncPurpose::Metadata)
    })();
    if staged.is_err() {
        let _ = fs::remove_file(&tmp); // SILENT-OK: best-effort tmp cleanup before returning staged error
    }
    staged
}

pub(super) fn publish_staged(dir: &Path, tmp_name: &str, live_name: &str) -> io::Result<()> {
    let src = dir.join(tmp_name);
    let dst = dir.join(live_name);
    #[cfg(windows)]
    {
        let mut delay_ms = 2u64;
        for attempt in 0..24u8 {
            match fs::rename(&src, &dst) {
                Ok(()) => return sync::sync_dir(dir),
                Err(err)
                    if attempt < 23
                        && (err.kind() == io::ErrorKind::PermissionDenied
                            || matches!(err.raw_os_error(), Some(5 | 32 | 33))) =>
                {
                    std::thread::sleep(std::time::Duration::from_millis(delay_ms));
                    delay_ms = (delay_ms * 2).min(50);
                }
                Err(err) => return Err(err),
            }
        }
    }
    #[cfg(not(windows))]
    {
        fs::rename(&src, &dst)?;
    }
    sync::sync_dir(dir)
}

/// Read the active segment head signature `head.sig`, or `None` if absent.
pub fn read_active_head_sig(dir: &Path) -> Result<Option<ActiveHeadSig>, StrataError> {
    read_borsh_opt(dir, HEAD_SIG)
}

pub(super) fn write_active_head_sig(dir: &Path, sig: &ActiveHeadSig) -> io::Result<()> {
    let tmp = head_sig_tmp_name();
    stage_borsh(dir, &tmp, sig)?;
    publish_staged(dir, &tmp, HEAD_SIG)
}

#[derive(BorshSerialize, BorshDeserialize)]
pub(super) struct HeadState {
    pub(super) last_acked_seq: u64,
}

/// Read the recorded acked watermark in `dir`, or `None` when `head.state` is absent.
pub fn read_head_state(dir: &Path) -> Result<Option<u64>, StrataError> {
    Ok(read_borsh_opt::<HeadState>(dir, HEAD_STATE)?.map(|s| s.last_acked_seq))
}

pub(crate) fn write_head_state(dir: &Path, seq: u64) -> io::Result<()> {
    let tmp = head_state_tmp_name();
    stage_borsh(
        dir,
        &tmp,
        &HeadState {
            last_acked_seq: seq,
        },
    )?;
    publish_staged(dir, &tmp, HEAD_STATE)
}

/// Acknowledgement for one durably committed frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SeqAck {
    pub seq: u64,
    pub frame_hash: [u8; 32],
}

/// Point-in-time snapshot of log state (advisory; never holds both locks).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeadInfo {
    pub last_acked_seq: u64,
    pub next_seq: u64,
    pub segment_no: u32,
    pub segment_id: [u8; 16],
    pub prev_segment_hash: [u8; 32],
    pub frames_in_segment: u64,
    pub frames_total: u64,
    pub last_frame_hash: [u8; 32],
}

/// Result of sealing the active segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SealInfo {
    pub sealed_segment_no: u32,
    pub segment_id: [u8; 16],
    pub frame_count: u64,
    pub merkle_root: [u8; 32],
    pub segment_hash: [u8; 32],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrailerCheck {
    pub frame_count: u64,
    pub merkle_root: [u8; 32],
    pub signature_valid: bool,
}

/// Result of [`StrataLog::verify_tail`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TailReport {
    pub segment_no: u32,
    pub frames_verified: u64,
    pub first_seq: u64,
    pub last_seq: u64,
    pub last_frame_hash: [u8; 32],
    pub trailer: Option<TrailerCheck>,
}

/// Result of [`StrataLog::verify_log`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LogReport {
    pub segments: u32,
    pub sealed_segments: u32,
    pub frames: u64,
}
