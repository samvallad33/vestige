use super::{
    Frame, HEADER_WIRE_SIZE, HaltDetail, ScanState, SegmentHeader, SegmentTrailer, Signature,
    SigningKey, StrataError, TRAILER_MAGIC, TRAILER_WIRE_SIZE, TailStop, Verifier, format,
};

/// Segments sealed before [`TRAILER_MAGIC`] existed end in `frame_count ||
/// merkle_root || signature`. Accepted only when the count and root match the
/// scanned frames; `validate_trailer` still checks the signature.
pub(super) fn legacy_trailer(tail: &[u8], st: &ScanState) -> Option<SegmentTrailer> {
    if tail.len() != TRAILER_WIRE_SIZE - TRAILER_MAGIC.len() {
        return None;
    }
    let trailer: SegmentTrailer = borsh::from_slice(&[&TRAILER_MAGIC[..], tail].concat()).ok()?; // SILENT-OK: not a legacy trailer, the frame scan decides
    (trailer.frame_count == st.frame_count
        && trailer.merkle_root == format::merkle_root(&st.leaves))
    .then_some(trailer)
}

pub(crate) fn scan_frames(bytes: &[u8], header_hash: [u8; 32]) -> (TailStop, ScanState) {
    scan_frames_with(bytes, header_hash, |_, _| {})
}

pub(crate) fn scan_frames_with(
    bytes: &[u8],
    header_hash: [u8; 32],
    mut on_frame: impl FnMut(Frame, [u8; 32]),
) -> (TailStop, ScanState) {
    let mut st = ScanState {
        frame_count: 0,
        last_frame_hash: header_hash,
        leaves: Vec::new(),
        frame_hashes: Vec::new(),
        end_offset: HEADER_WIRE_SIZE,
    };
    let mut off = HEADER_WIRE_SIZE;
    loop {
        let Some(tail) = bytes.get(off..) else {
            st.end_offset = off;
            return (TailStop::Clean, st);
        };
        let rem = tail.len();
        if rem == 0 {
            st.end_offset = off;
            return (TailStop::Clean, st);
        }
        if rem == TRAILER_WIRE_SIZE && tail.starts_with(&TRAILER_MAGIC) {
            st.end_offset = off;
            let stop = match borsh::from_slice::<SegmentTrailer>(tail) {
                Ok(trailer) if trailer.magic == TRAILER_MAGIC => TailStop::Trailer {
                    trailer,
                    offset: off,
                },
                _ => TailStop::Torn {
                    offset: off,
                    reason: "trailer-sized tail failed to parse".into(),
                },
            };
            return (stop, st);
        }
        if let Some(trailer) = legacy_trailer(tail, &st) {
            st.end_offset = off;
            return (
                TailStop::Trailer {
                    trailer,
                    offset: off,
                },
                st,
            );
        }
        if rem < format::FRAME_FIXED_WIRE_SIZE {
            st.end_offset = off;
            return (
                TailStop::Torn {
                    offset: off,
                    reason: "short frame header".into(),
                },
                st,
            );
        }
        let (frame, used) = match format::parse_frame(tail) {
            Ok(parsed) => parsed,
            Err(e) => {
                st.end_offset = off;
                let reason = if rem == TRAILER_WIRE_SIZE {
                    "trailer-sized tail failed to parse".into()
                } else if rem == TRAILER_WIRE_SIZE - TRAILER_MAGIC.len() {
                    "legacy pre-v7.2.2 104-byte trailer failed count/merkle validation (if opened with v7.2.2/v7.2.3, upgrade to v7.3.0+)".into()
                } else {
                    format!("frame parse: {e}")
                };
                return (
                    TailStop::Torn {
                        offset: off,
                        reason,
                    },
                    st,
                );
            }
        };
        if frame.payload_blake3 != format::payload_blake3(frame.kind, &frame.payload) {
            st.end_offset = off;
            return (
                TailStop::Torn {
                    offset: off,
                    reason: "payload blake3 mismatch".into(),
                },
                st,
            );
        }
        if frame.prev_frame_hash != st.last_frame_hash {
            st.end_offset = off;
            return (
                TailStop::Torn {
                    offset: off,
                    reason: "frame chain link mismatch".into(),
                },
                st,
            );
        }
        let fh = format::frame_hash(&frame);
        st.last_frame_hash = fh;
        st.leaves.push(frame.payload_blake3);
        st.frame_hashes.push(fh);
        st.frame_count += 1;
        on_frame(frame, fh);
        off += used;
    }
}

pub(super) fn is_torn_final_write(tail: &[u8], chain_tip: &[u8; 32]) -> bool {
    let Some(head) = tail.get(..4) else {
        return !tail.is_empty();
    };
    if tail.len() < format::FRAME_FIXED_WIRE_SIZE {
        return !tail.is_empty();
    }
    let Ok(prefix) = <[u8; 4]>::try_from(head) else {
        return true;
    };
    let declared = u64::from(u32::from_le_bytes(prefix));
    if (tail.len() as u64) >= 4u64 + 1 + declared + 32 + 32 {
        return false;
    }
    !holds_intact_frame(tail, chain_tip)
}

pub(super) fn holds_intact_frame(tail: &[u8], chain_tip: &[u8; 32]) -> bool {
    let Some(&kind) = tail.get(4) else {
        return false;
    };
    for end in format::FRAME_FIXED_WIRE_SIZE..=tail.len() {
        if tail.get(end - 32..end) != Some(chain_tip.as_slice()) {
            continue;
        }
        let (Some(payload), Some(hash_slice)) =
            (tail.get(5..end - 64), tail.get(end - 64..end - 32))
        else {
            continue;
        };
        if hash_slice == format::payload_blake3(kind, payload).as_slice() {
            return true;
        }
    }
    false
}

pub(super) fn validate_trailer(
    trailer: &SegmentTrailer,
    st: &ScanState,
    header: &SegmentHeader,
    signing: &SigningKey,
) -> Result<(), String> {
    if trailer.magic != TRAILER_MAGIC {
        return Err("trailer magic invalid".into());
    }
    if trailer.frame_count != st.frame_count {
        return Err(format!(
            "trailer frame_count {} != scanned {}",
            trailer.frame_count, st.frame_count
        ));
    }
    if trailer.merkle_root != format::merkle_root(&st.leaves) {
        return Err("trailer merkle root mismatch".into());
    }
    let msg = format::signature_message(
        &header.segment_id,
        &header.prev_segment_hash,
        &trailer.merkle_root,
    );
    let sig = Signature::from_bytes(&trailer.signature);
    if signing.verifying_key().verify(&msg, &sig).is_err() {
        return Err("trailer signature invalid".into());
    }
    Ok(())
}

pub(super) fn halted_for_writes(detail: &HaltDetail) -> StrataError {
    StrataError::Halt(HaltDetail {
        last_acked_seq: detail.last_acked_seq,
        segment: detail.segment,
        offset: detail.offset,
        reason: format!(
            "writes are refused after damage was found in the durable log: {}",
            detail.reason
        ),
    })
}
