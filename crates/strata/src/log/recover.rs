use super::{
    ActiveHeadSig, Arc, Condvar, GENESIS_PREV_SEGMENT_HASH, Group, HEADER_WIRE_SIZE, HeldDirLock,
    Inner, Mutex, OpenOptions, OpenScanOutcome, Path, PathBuf, ScanState, Seek, SeekFrom,
    SegmentHeader, StrataError, StrataLog, TailStop, WriterState, create_segment, format, fs,
    halt_err, is_torn_final_write, list_segments, load_or_create_key, parse_header,
    read_active_head_sig, read_head_state, scan_frames, truncate_segment, validate_trailer,
    write_active_head_sig,
};

impl StrataLog {
    pub(super) fn scan_and_build(
        dir: &Path,
        seed: Option<[u8; 32]>,
        holding_lock: bool,
    ) -> Result<OpenScanOutcome, StrataError> {
        enum ActiveSetup {
            Existing {
                no: u32,
                path: PathBuf,
                header: SegmentHeader,
                state: ScanState,
            },
            New {
                no: u32,
                prev: [u8; 32],
            },
        }

        let signing = load_or_create_key(dir, seed.as_ref(), holding_lock)?;
        let recorded_watermark = read_head_state(dir)?;
        let existing_head_sig = read_active_head_sig(dir)?;
        let watermark_known = recorded_watermark.is_some() || existing_head_sig.is_some();
        let last_acked_seq = recorded_watermark
            .or_else(|| existing_head_sig.as_ref().map(|sig| sig.total_seq))
            .unwrap_or(0);

        let mut segs = list_segments(dir)?;
        if segs.is_empty() {
            if !holding_lock {
                return Ok(OpenScanOutcome::NeedsLockedRecovery);
            }
            let (_, seg_header, _) =
                create_segment(dir, 0, GENESIS_PREV_SEGMENT_HASH, seed.as_ref())?;
            let genesis_sig = ActiveHeadSig::sign(
                &signing,
                0,
                seg_header.segment_id,
                0,
                0,
                format::header_hash(&seg_header),
                format::merkle_root(&[]),
            );
            write_active_head_sig(dir, &genesis_sig)?;
            segs = list_segments(dir)?;
        }

        let mut prev_hash_expected = GENESIS_PREV_SEGMENT_HASH;
        let mut frames_total: u64 = 0;
        let mut prev_sealed_summary: Option<(u32, [u8; 16], u64, [u8; 32])> = None;
        let mut active: Option<ActiveSetup> = None;

        let last_idx = segs.len() - 1;
        for (idx, (no, path)) in segs.iter().enumerate() {
            let is_last = idx == last_idx;
            let first_seq_here = frames_total + 1;
            let bytes = fs::read(path)?;

            let Some(header) = parse_header(&bytes) else {
                if is_last && frames_total >= last_acked_seq && bytes.len() <= HEADER_WIRE_SIZE {
                    if !holding_lock {
                        return Ok(OpenScanOutcome::NeedsLockedRecovery);
                    }
                    if let Err(err) = fs::remove_file(path)
                        && err.kind() != std::io::ErrorKind::NotFound
                    {
                        return Err(err.into());
                    }
                    active = Some(ActiveSetup::New {
                        no: *no,
                        prev: prev_hash_expected,
                    });
                    break;
                }
                if !holding_lock {
                    return Ok(OpenScanOutcome::NeedsLockedRecovery);
                }
                return Err(halt_err(
                    last_acked_seq,
                    *no,
                    0,
                    "segment header unreadable (bad magic/version/length)",
                ));
            };
            if header.prev_segment_hash != prev_hash_expected {
                if !holding_lock {
                    return Ok(OpenScanOutcome::NeedsLockedRecovery);
                }
                return Err(halt_err(
                    last_acked_seq,
                    *no,
                    0,
                    format!("segment chain: prev_segment_hash does not match segment {no}'s hash"),
                ));
            }

            let (stop, st) = scan_frames(&bytes, format::header_hash(&header));

            if !is_last {
                match stop {
                    TailStop::Trailer { trailer, .. } => {
                        if let Err(reason) = validate_trailer(&trailer, &st, &header, &signing) {
                            if !holding_lock {
                                return Ok(OpenScanOutcome::NeedsLockedRecovery);
                            }
                            return Err(halt_err(
                                last_acked_seq,
                                *no,
                                st.end_offset as u64,
                                format!("sealed segment trailer: {reason}"),
                            ));
                        }
                    }
                    TailStop::Clean => {
                        if !holding_lock {
                            return Ok(OpenScanOutcome::NeedsLockedRecovery);
                        }
                        return Err(halt_err(
                            last_acked_seq,
                            *no,
                            bytes.len() as u64,
                            "sealed segment is missing its trailer",
                        ));
                    }
                    TailStop::Torn { offset, reason } => {
                        if !holding_lock {
                            return Ok(OpenScanOutcome::NeedsLockedRecovery);
                        }
                        return Err(halt_err(
                            last_acked_seq,
                            *no,
                            offset as u64,
                            format!("sealed segment damaged: {reason}"),
                        ));
                    }
                }
                prev_sealed_summary = Some((
                    *no,
                    header.segment_id,
                    st.frame_count,
                    format::merkle_root(&st.leaves),
                ));
                prev_hash_expected = format::hash_slice(&bytes);
                frames_total += st.frame_count;
                continue;
            }

            let wm_note = if watermark_known {
                ""
            } else {
                ", head.state missing"
            };
            match stop {
                TailStop::Clean => {
                    frames_total += st.frame_count;
                    active = Some(ActiveSetup::Existing {
                        no: *no,
                        path: path.clone(),
                        header,
                        state: st,
                    });
                }
                TailStop::Trailer { trailer, offset } => {
                    if !holding_lock {
                        return Ok(OpenScanOutcome::NeedsLockedRecovery);
                    }
                    if let Err(reason) = validate_trailer(&trailer, &st, &header, &signing) {
                        let last_seq_here = (first_seq_here + st.frame_count).saturating_sub(1);
                        if watermark_known && last_seq_here >= last_acked_seq {
                            truncate_segment(path, offset as u64)?;
                            frames_total += st.frame_count;
                            active = Some(ActiveSetup::Existing {
                                no: *no,
                                path: path.clone(),
                                header,
                                state: st,
                            });
                            continue;
                        }
                        return Err(halt_err(
                            last_acked_seq,
                            *no,
                            offset as u64,
                            format!(
                                "last segment trailer: {reason} (frames through seq {last_seq_here}, \
                                 acked watermark {last_acked_seq}{wm_note})"
                            ),
                        ));
                    }
                    prev_sealed_summary = Some((
                        *no,
                        header.segment_id,
                        st.frame_count,
                        format::merkle_root(&st.leaves),
                    ));
                    prev_hash_expected = format::hash_slice(&bytes);
                    frames_total += st.frame_count;
                    let next_no = no.checked_add(1).ok_or_else(|| {
                        StrataError::Corrupt("segment number u32 overflow during recovery".into())
                    })?;
                    active = Some(ActiveSetup::New {
                        no: next_no,
                        prev: prev_hash_expected,
                    });
                }
                TailStop::Torn { offset, reason } => {
                    if !holding_lock {
                        return Ok(OpenScanOutcome::NeedsLockedRecovery);
                    }
                    let bad_seq = first_seq_here + st.frame_count;
                    let unacked = watermark_known && bad_seq > last_acked_seq;
                    if !is_torn_final_write(bytes.get(offset..).unwrap_or(&[]), &st.last_frame_hash)
                        && !unacked
                    {
                        return Err(halt_err(
                            last_acked_seq,
                            *no,
                            offset as u64,
                            format!(
                                "segment damaged at seq {bad_seq}: {reason} (acked watermark \
                                 {last_acked_seq}{wm_note})"
                            ),
                        ));
                    }
                    if bad_seq <= last_acked_seq {
                        return Err(halt_err(
                            last_acked_seq,
                            *no,
                            offset as u64,
                            format!("damage at/below acked watermark (seq {bad_seq}): {reason}"),
                        ));
                    }
                    truncate_segment(path, offset as u64)?;
                    frames_total += st.frame_count;
                    active = Some(ActiveSetup::Existing {
                        no: *no,
                        path: path.clone(),
                        header,
                        state: st,
                    });
                }
            }
        }

        if frames_total < last_acked_seq {
            if !holding_lock {
                return Ok(OpenScanOutcome::NeedsLockedRecovery);
            }
            return Err(halt_err(
                last_acked_seq,
                0,
                0,
                format!(
                    "acked frames missing: watermark {last_acked_seq} but only \
                     {frames_total} frames survived recovery"
                ),
            ));
        }

        let Some(active_setup) = active else {
            return Err(halt_err(
                last_acked_seq,
                0,
                0,
                "recovery did not terminate on an active segment",
            ));
        };

        // Stores written before `head.sig` existed. Adoption is opt-in, meant for
        // a copy being migrated: every frame has just been scanned and chained,
        // and the count has already met the acked watermark.
        let adopt = std::env::var_os("VESTIGE_ADOPT_LEGACY_HEAD").is_some_and(|v| v == "1")
            && recorded_watermark.is_some();
        if adopt
            && existing_head_sig.is_none()
            && let ActiveSetup::Existing {
                no, header, state, ..
            } = &active_setup
        {
            if !holding_lock {
                return Ok(OpenScanOutcome::NeedsLockedRecovery);
            }
            let sig = ActiveHeadSig::sign(
                &signing,
                *no,
                header.segment_id,
                frames_total,
                state.frame_count,
                state.last_frame_hash,
                format::merkle_root(&state.leaves),
            );
            write_active_head_sig(dir, &sig)?;
        }

        if existing_head_sig.is_none()
            && !adopt
            && frames_total > 0
            && matches!(active_setup, ActiveSetup::Existing { .. })
        {
            if !holding_lock {
                return Ok(OpenScanOutcome::NeedsLockedRecovery);
            }
            let (ActiveSetup::Existing { no, .. } | ActiveSetup::New { no, .. }) = &active_setup;
            let reason = if recorded_watermark.is_some() {
                "head.state exists without head.sig on non-empty active segment (for pre-v7.2.2 stores, run once with VESTIGE_ADOPT_LEGACY_HEAD=1 to adopt head.sig)"
            } else {
                "head.state and head.sig sidecars are both missing on non-empty active segment"
            };
            return Err(halt_err(last_acked_seq, *no, 0, reason));
        }

        if let Some(ref sig) = existing_head_sig {
            let verifying = signing.verifying_key();
            let verify_res = match &active_setup {
                ActiveSetup::Existing {
                    no, header, state, ..
                } => sig.verify_active_tail(
                    &verifying,
                    *no,
                    &header.segment_id,
                    &format::header_hash(header),
                    frames_total,
                    state.frame_count,
                    &state.leaves,
                    &state.frame_hashes,
                    prev_sealed_summary,
                ),
                ActiveSetup::New { no, .. }
                    if *no == 0
                        && frames_total == 0
                        && sig.segment_no == 0
                        && sig.total_seq == 0
                        && sig.segment_frame_count == 0 =>
                {
                    if sig.verify_strict(&verifying) {
                        Ok(())
                    } else {
                        Err("head.sig: Ed25519 signature does not match strata.key".into())
                    }
                }
                ActiveSetup::New { no, .. } => sig.verify_active_tail(
                    &verifying,
                    *no,
                    &[0u8; 16],
                    &[0u8; 32],
                    frames_total,
                    0,
                    &[],
                    &[],
                    prev_sealed_summary,
                ),
            };
            if let Err(reason) = verify_res {
                if !holding_lock {
                    return Ok(OpenScanOutcome::NeedsLockedRecovery);
                }
                let (ActiveSetup::Existing { no, .. } | ActiveSetup::New { no, .. }) =
                    &active_setup;
                return Err(halt_err(last_acked_seq, *no, 0, reason));
            }
        }

        let (w_no, w_path, w_header, w_state, w_file) = match active_setup {
            ActiveSetup::Existing {
                no,
                path,
                header,
                state,
            } => {
                let mut file = OpenOptions::new().read(true).write(true).open(&path)?;
                file.seek(SeekFrom::Start(state.end_offset as u64))?;
                (no, path, header, state, file)
            }
            ActiveSetup::New { no, prev } => {
                if !holding_lock {
                    return Ok(OpenScanOutcome::NeedsLockedRecovery);
                }
                let (path, header, file) = create_segment(dir, no, prev, seed.as_ref())?;
                let state = ScanState {
                    frame_count: 0,
                    last_frame_hash: format::header_hash(&header),
                    leaves: Vec::new(),
                    frame_hashes: Vec::new(),
                    end_offset: HEADER_WIRE_SIZE,
                };
                (no, path, header, state, file)
            }
        };

        if holding_lock
            && existing_head_sig.as_ref().is_none_or(|prev_sig| {
                prev_sig.segment_no != w_no
                    || prev_sig.segment_id != w_header.segment_id
                    || prev_sig.total_seq != frames_total
                    || prev_sig.segment_frame_count != w_state.frame_count
            })
        {
            let refreshed = ActiveHeadSig::sign(
                &signing,
                w_no,
                w_header.segment_id,
                frames_total,
                w_state.frame_count,
                w_state.last_frame_hash,
                format::merkle_root(&w_state.leaves),
            );
            write_active_head_sig(dir, &refreshed)?;
        }

        let writer = WriterState {
            file: w_file,
            path: w_path,
            segment_no: w_no,
            segment_id: w_header.segment_id,
            prev_segment_hash: w_header.prev_segment_hash,
            offset: w_state.end_offset as u64,
            frame_count: w_state.frame_count,
            last_frame_hash: w_state.last_frame_hash,
            leaves: w_state.leaves,
            frames_total,
        };
        let group = Group {
            next_seq: frames_total + 1,
            next_ticket: 1,
            last_acked_seq: last_acked_seq.max(frames_total),
            queued: Vec::new(),
            completed: Vec::new(),
            flushing: false,
            poisoned: None,
            halted: None,
            epoch: 0,
            refusal: None,
        };
        Ok(OpenScanOutcome::Ready(StrataLog {
            inner: Arc::new(Inner {
                dir: dir.to_path_buf(),
                signing,
                seed,
                tx_lock: Mutex::new(HeldDirLock::default()),
                files: Mutex::new(writer),
                group: Mutex::new(group),
                cv: Condvar::new(),
            }),
        }))
    }
}
