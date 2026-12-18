//! Read-only segment scan without mutating or locking the log directory.

use std::fs;
use std::path::Path;

use ed25519_dalek::{Signature, SigningKey, VerifyingKey};
use strata::{
    GENESIS_PREV_SEGMENT_HASH, SegmentHeader, SegmentTrailer, StrataError, TRAILER_MAGIC,
    header_hash, merkle_root, read_active_head_sig, signature_message,
};

use crate::log::{
    ScanState, TailStop, list_segments as list_log_segments, parse_header, scan_frames_with,
};

/// One durable frame, in log order.
pub(crate) struct ScannedFrame {
    pub kind: u8,
    pub payload: Vec<u8>,
}

pub(crate) struct Scan {
    pub frames: Vec<ScannedFrame>,
    pub segments: u32,
    /// Public half of `strata.key` (or `writer.pub` on a replica), the key that signed segment trailers.
    pub segment_key: [u8; 32],
    /// Key file name trusted during scan (`"strata.key"` or `"writer.pub"`).
    pub key_pin_source: &'static str,
}

/// True when `dir` itself (not a child) contains a `*.seg` file.
pub(crate) fn dir_has_segments(dir: &Path) -> bool {
    fs::read_dir(dir).is_ok_and(|entries| {
        entries
            .filter_map(Result::ok)
            .any(|entry| entry.path().extension().is_some_and(|ext| ext == "seg"))
    })
}

/// Walk every segment in `dir`, verifying hash chains, payload hashes, trailers, and watermarks.
pub(crate) fn scan_log(dir: &Path) -> Result<Scan, String> {
    if !dir.is_dir() {
        return Err(format!("not a directory: {}", dir.display()));
    }
    let (verifying, key_pin_source) = read_verifying_key(dir)?;
    if let Ok(pin_hex) = std::env::var("VESTIGE_STRATA_PIN_KEY") {
        let expected = pin_hex.trim().to_ascii_lowercase();
        if !expected.is_empty() {
            let actual = crate::verify::pin::fingerprint(&verifying.to_bytes());
            if actual != expected {
                return Err(format!(
                    "{key_pin_source} verifying fingerprint {actual} does not match external VESTIGE_STRATA_PIN_KEY pin {expected}"
                ));
            }
        }
    }
    let segs = list_log_segments(dir).map_err(|err| match err {
        StrataError::Io(e) => format!("read {}: {e}", dir.display()),
        StrataError::Corrupt(msg) => msg,
        other => other.to_string(),
    })?;
    if segs.is_empty() {
        return Err(format!("no segment files in {}", dir.display()));
    }

    let mut prev_hash = GENESIS_PREV_SEGMENT_HASH;
    let mut frames = Vec::new();
    let last = segs.len() - 1;
    let mut active_tail: Option<(u32, SegmentHeader, ScanState)> = None;
    let mut prev_sealed_summary: Option<(u32, [u8; 16], u64, [u8; 32])> = None;

    for (idx, (no, path)) in segs.iter().enumerate() {
        let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let header = parse_header(&bytes)
            .ok_or_else(|| format!("segment {no}: header unreadable (bad magic/version/length)"))?;
        if header.prev_segment_hash != prev_hash {
            return Err(format!(
                "segment {no}: prev_segment_hash does not match the previous segment"
            ));
        }
        let (stop, scanned) = scan_frames_with(&bytes, header_hash(&header), |frame, _| {
            frames.push(ScannedFrame {
                kind: frame.kind,
                payload: frame.payload,
            });
        });
        let is_last = idx == last;
        match stop {
            TailStop::Trailer { trailer, .. } => {
                validate_trailer(&trailer, &scanned, &header, &verifying)
                    .map_err(|reason| format!("segment {no}: {reason}"))?;
                prev_sealed_summary = Some((
                    *no,
                    header.segment_id,
                    scanned.frame_count,
                    merkle_root(&scanned.leaves),
                ));
                prev_hash = *blake3::hash(&bytes).as_bytes();
            }
            TailStop::Clean if is_last => {
                active_tail = Some((*no, header, scanned));
            }
            TailStop::Clean => {
                return Err(format!(
                    "segment {no}: sealed segment is missing its trailer"
                ));
            }
            TailStop::Torn { reason, .. } if reason == "trailer-sized tail failed to parse" => {
                return Err(format!("segment {no}: {reason}"));
            }
            TailStop::Torn { offset, reason } => {
                return Err(format!(
                    "segment {no}: damaged at offset {offset}: {reason}"
                ));
            }
        }
    }

    let head_state = strata::read_head_state(dir).map_err(|err| format!("head.state: {err}"))?;
    if let Some(acked) = head_state
        && (frames.len() as u64) < acked
    {
        return Err(format!(
            "head.state records {acked} acked frames but only {} are present: \
             acked history is missing",
            frames.len()
        ));
    }

    if let Some((active_no, active_header, active_scanned)) = active_tail {
        let head_sig = read_active_head_sig(dir).map_err(|err| format!("head.sig: {err}"))?;
        if head_sig.is_none() && !frames.is_empty() {
            let reason = if head_state.is_some() {
                format!(
                    "head.state exists without head.sig on active segment {active_no}: refusing unverified tail"
                )
            } else {
                format!(
                    "head.state and head.sig sidecars are both missing on active segment {active_no}: refusing unverified tail"
                )
            };
            return Err(reason);
        }
        if let Some(sig) = head_sig {
            sig.verify_active_tail(
                &verifying,
                active_no,
                &active_header.segment_id,
                &header_hash(&active_header),
                frames.len() as u64,
                active_scanned.frame_count,
                &active_scanned.leaves,
                &active_scanned.frame_hashes,
                prev_sealed_summary,
            )?;
        }
    }

    Ok(Scan {
        frames,
        segments: u32::try_from(segs.len()).unwrap_or(u32::MAX),
        segment_key: verifying.to_bytes(),
        key_pin_source,
    })
}

fn read_verifying_key(dir: &Path) -> Result<(VerifyingKey, &'static str), String> {
    let seed_path = dir.join("strata.key");
    if seed_path.exists() {
        let bytes =
            fs::read(&seed_path).map_err(|e| format!("read {}: {e}", seed_path.display()))?;
        let seed: [u8; 32] = bytes
            .try_into()
            .map_err(|_| "strata.key is not 32 bytes".to_string())?;
        return Ok((SigningKey::from_bytes(&seed).verifying_key(), "strata.key"));
    }
    let pub_path = dir.join("writer.pub");
    if pub_path.exists() {
        let bytes = fs::read(&pub_path).map_err(|e| format!("read {}: {e}", pub_path.display()))?;
        let raw_pk: [u8; 32] = bytes
            .try_into()
            .map_err(|_| "writer.pub is not 32 bytes".to_string())?;
        let vk = VerifyingKey::from_bytes(&raw_pk)
            .map_err(|e| format!("writer.pub is not a valid Ed25519 verifying key: {e}"))?;
        return Ok((vk, "writer.pub"));
    }
    Err(format!(
        "read {}: neither strata.key nor writer.pub exists in {}",
        seed_path.display(),
        dir.display()
    ))
}

fn validate_trailer(
    trailer: &SegmentTrailer,
    scanned: &ScanState,
    header: &SegmentHeader,
    verifying: &VerifyingKey,
) -> Result<(), String> {
    if trailer.magic != TRAILER_MAGIC {
        return Err("trailer magic mismatch".into());
    }
    if trailer.frame_count != scanned.frame_count {
        return Err(format!(
            "trailer frame_count {} != scanned {}",
            trailer.frame_count, scanned.frame_count
        ));
    }
    if trailer.merkle_root != merkle_root(&scanned.leaves) {
        return Err("trailer merkle root mismatch".into());
    }
    let msg = signature_message(
        &header.segment_id,
        &header.prev_segment_hash,
        &trailer.merkle_root,
    );
    let sig = Signature::from_bytes(&trailer.signature);
    verifying
        .verify_strict(&msg, &sig)
        .map_err(|_| "trailer signature does not match pinned strata.key".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ed25519_dalek::Signer;

    #[test]
    fn validate_trailer_rejects_bad_magic_count_root_and_foreign_signature() {
        let sk = SigningKey::from_bytes(&[7u8; 32]);
        let other = SigningKey::from_bytes(&[9u8; 32]);
        let vk = sk.verifying_key();
        let header = SegmentHeader {
            magic: [0u8; 8],
            version: 1,
            segment_id: [1u8; 16],
            prev_segment_hash: [2u8; 32],
        };
        let scanned = ScanState {
            frame_count: 1,
            last_frame_hash: [3u8; 32],
            leaves: vec![[4u8; 32]],
            frame_hashes: vec![[3u8; 32]],
            end_offset: 64,
        };
        let root = merkle_root(&scanned.leaves);
        let msg = signature_message(&header.segment_id, &header.prev_segment_hash, &root);
        let good_sig = sk.sign(&msg).to_bytes();
        let bad_sig = other.sign(&msg).to_bytes();
        let good = SegmentTrailer {
            magic: TRAILER_MAGIC,
            frame_count: 1,
            merkle_root: root,
            signature: good_sig,
        };
        assert!(validate_trailer(&good, &scanned, &header, &vk).is_ok());

        let mut bad_magic = good;
        bad_magic.magic = [0u8; 8];
        assert!(validate_trailer(&bad_magic, &scanned, &header, &vk).is_err());

        let mut bad_count = good;
        bad_count.frame_count = 2;
        assert!(validate_trailer(&bad_count, &scanned, &header, &vk).is_err());

        let mut bad_root = good;
        bad_root.merkle_root = [9u8; 32];
        assert!(validate_trailer(&bad_root, &scanned, &header, &vk).is_err());

        let mut foreign = good;
        foreign.signature = bad_sig;
        let err = validate_trailer(&foreign, &scanned, &header, &vk).unwrap_err();
        assert!(err.contains("does not match pinned strata.key"), "{err}");
    }
}
