use super::*;

#[test]
fn fp65_bloom_filter_encryption_survives_1200_punctures_and_epoch_rollover() -> TestResult {
    assert_eq!(BFE_SLOT_COUNT, 65_536);
    let mut bfe = BloomFilterEncryption::new()?;
    assert_eq!(bfe.current_epoch(), 0);
    assert_eq!(bfe.key_byte_size(), 65_536 * 32);

    // Seal a long-lived token in epoch 0 before heavy puncturing and manual epoch rollover.
    let survivor_tag = b"cap-epoch0-survivor";
    let survivor_secret = b"dek-material-survives-until-explicitly-punctured";
    let survivor_ct = bfe.encrypt_for_tag(survivor_tag, survivor_secret)?;

    // Mint, verify, and puncture 1,200 distinct capabilities without saturation or false revocation.
    for i in 0_u32..1_200 {
        let tag = format!("cap-token-{i:05}");
        let payload = format!("secret-dek-{i:05}");
        let sealed = bfe.encrypt_for_tag(tag.as_bytes(), payload.as_bytes())?;
        let recovered = bfe.decrypt_for_tag(tag.as_bytes(), &sealed)?;
        assert_eq!(recovered, payload.as_bytes());

        bfe.puncture(tag.as_bytes());
        assert!(
            bfe.decrypt_for_tag(tag.as_bytes(), &sealed).is_err(),
            "punctured capability {tag} must be cryptographically unrecoverable"
        );
    }
    assert_eq!(bfe.puncture_count(), 1_200);

    // Capability #1,201 still mints and decrypts cleanly in O(k) without bricking.
    let post_stress_ct = bfe.encrypt_for_tag(b"cap-after-1200", b"fresh-dek-1201")?;
    assert_eq!(
        bfe.decrypt_for_tag(b"cap-after-1200", &post_stress_ct)?,
        b"fresh-dek-1201"
    );

    // Explicit epoch rollover preserves unrevoked prior-epoch tokens while isolating new mints,
    // and puncturing across epochs permanently revokes retired-epoch tokens too.
    let new_epoch = bfe.rollover_epoch()?;
    assert_eq!(new_epoch, 1);
    assert_eq!(
        bfe.decrypt_for_tag(survivor_tag, &survivor_ct)?,
        survivor_secret
    );
    bfe.puncture(survivor_tag);
    assert!(
        bfe.decrypt_for_tag(survivor_tag, &survivor_ct).is_err(),
        "cross-epoch puncture must wipe retired epoch slots and deny decryption"
    );
    Ok(())
}

#[derive(Default)]
pub(super) struct MemGateLog {
    pub(super) events: Vec<GateEvent>,
}

impl EventLog for MemGateLog {
    fn events_before(&self, bound: u64) -> Vec<GateEvent> {
        self.events
            .iter()
            .take_while(|e| e.seq < bound)
            .cloned()
            .collect()
    }

    fn append(&mut self, kind: RecordKind, payload: Vec<u8>) -> SeqAck {
        let seq = self.events.len() as u64;
        let frame_hash = strata::payload_blake3(kind.to_u8(), &payload);
        self.events.push(GateEvent { seq, kind, payload });
        SeqAck { seq, frame_hash }
    }
}

#[test]
fn fp65_forget_floor_milli_700_and_lineage_scoped_canary_with_alert_ack() -> TestResult {
    assert_eq!(FORGET_FLOOR_MILLI, 700);

    let lesson_policy = Policy {
        rules: vec![Rule {
            match_kind: ANY_KIND,
            match_params_hash_prefix: WILDCARD_PREFIX,
            max_blast_radius: u32::MAX,
            forbid_forgotten_lessons: true,
            require_human: false,
            verdict: Verdict::Allow,
        }],
    };
    let mut rt = GateRuntime::new(MemGateLog::default(), lesson_policy);

    // 1. Lesson at 850 milli-retrievability (>= 700 floor) is remembered -> Allow!
    let _ = rt.commit_lesson_alarm(LessonAlarmRecord {
        propose_seq: 0,
        lesson_id: 101,
        retention_milli: 850,
    });
    let p_remembered = rt.commit_propose(Propose {
        action_hash: [0x11; 32],
        action_kind: action_kind::WRITE,
        params_hash: [0x11; 32],
        context: Vec::new(),
    });
    let g_remembered = rt.commit_gate(p_remembered.seq)?;
    assert_eq!(
        rt.latest_gate(p_remembered.seq),
        Some((g_remembered.seq, Verdict::Allow)),
        "850 >= FORGET_FLOOR_MILLI (700) must NOT be vetoed as forgotten"
    );

    // 2. Canary scoping + AlertAck recovery in GateRuntime:
    let _ = rt.commit_canary(9001);
    let p_taint = rt.commit_propose(Propose {
        action_hash: [0x22; 32],
        action_kind: action_kind::WRITE,
        params_hash: [0x22; 32],
        context: vec![9001],
    });
    let g_taint = rt.commit_gate(p_taint.seq)?;
    assert_eq!(
        rt.latest_gate(p_taint.seq),
        Some((g_taint.seq, Verdict::Hold))
    );

    // Unrelated proposal after an active canary alert MUST still be Allow!
    let p_clean = rt.commit_propose(Propose {
        action_hash: [0x33; 32],
        action_kind: action_kind::WRITE,
        params_hash: [0x33; 32],
        context: vec![p_remembered.seq],
    });
    let g_clean = rt.commit_gate(p_clean.seq)?;
    assert_eq!(
        rt.latest_gate(p_clean.seq),
        Some((g_clean.seq, Verdict::Allow)),
        "historical canary hit must NEVER brick unrelated writes into Hold"
    );

    // Causal descendant of `p_taint.seq` (alert.reader_seq) IS tainted and clamped to Hold.
    let p_desc = rt.commit_propose(Propose {
        action_hash: [0x44; 32],
        action_kind: action_kind::WRITE,
        params_hash: [0x44; 32],
        context: vec![p_taint.seq],
    });
    let g_desc = rt.commit_gate(p_desc.seq)?;
    assert_eq!(
        rt.latest_gate(p_desc.seq),
        Some((g_desc.seq, Verdict::Hold)),
        "unacknowledged causal descendant of alert.reader_seq must be Held"
    );

    // Operator acknowledges canary 9001 -> descendant of `p_taint.seq` recovers to Allow!
    let _ = rt.acknowledge_canary_alerts(Some(9001));
    let p_recovered = rt.commit_propose(Propose {
        action_hash: [0x55; 32],
        action_kind: action_kind::WRITE,
        params_hash: [0x55; 32],
        context: vec![p_taint.seq],
    });
    let g_recovered = rt.commit_gate(p_recovered.seq)?;
    assert_eq!(
        rt.latest_gate(p_recovered.seq),
        Some((g_recovered.seq, Verdict::Allow)),
        "AlertAck must clear active alert taint on subsequent proposals"
    );

    // Decayed lesson (< 700) still vetoes when forbid_forgotten_lessons is enabled.
    let _ = rt.commit_lesson_alarm(LessonAlarmRecord {
        propose_seq: p_recovered.seq,
        lesson_id: 102,
        retention_milli: 400,
    });
    let p_decayed = rt.commit_propose(Propose {
        action_hash: [0x66; 32],
        action_kind: action_kind::WRITE,
        params_hash: [0x66; 32],
        context: Vec::new(),
    });
    let g_decayed = rt.commit_gate(p_decayed.seq)?;
    assert_ne!(
        rt.latest_gate(p_decayed.seq),
        Some((g_decayed.seq, Verdict::Allow))
    );

    // Rederive every verdict from scratch to prove deterministic replay equivalence!
    let rederived = rt.rederive_verdicts()?;
    assert_eq!(rederived.len(), 6);

    // 3. End-to-end StrataStore verification: tripping a canary on one memory node never bricks
    // unrelated store.ingest or store.review_at calls!
    let tmp = tempfile::tempdir()?;
    let mut store = StrataStore::open(tmp.path())?;
    let honey_id = store.ingest(IngestInput {
        content: "honeypot credential trap record".to_string(),
        created_at_ms: Some(1_000),
        ..Default::default()
    })?;
    let honey_origin = store
        .origin_seq(&honey_id)
        .ok_or("missing honeypot origin")?;
    store.plant_canary(honey_origin)?;

    // Touching honeypot trips Canary -> Alert -> StoreError::Held!
    let held_err = store.review_at(&honey_id, 4, Some(2_000));
    assert!(
        matches!(held_err, Err(StoreError::Held { .. })),
        "direct canary reference must be Held, got: {held_err:?}"
    );

    // Unrelated writes and reviews proceed with 0 bricking!
    let normal_id = store.ingest(IngestInput {
        content: "completely unrelated engineering architecture note".to_string(),
        created_at_ms: Some(3_000),
        ..Default::default()
    })?;
    store.review_at(&normal_id, 4, Some(4_000))?;
    store.acknowledge_canary_alerts(None)?;
    let refold = store.refold()?;
    assert_eq!(refold.gate_mismatches.len(), 0);
    Ok(())
}
