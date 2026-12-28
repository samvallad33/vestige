use super::*;

pub(super) fn find_active_segment(log_dir: &Path) -> Result<PathBuf, Box<dyn Error>> {
    let mut segs: Vec<PathBuf> = fs::read_dir(log_dir)?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("seg"))
        .collect();
    segs.sort();
    segs.pop().ok_or_else(|| "no active segment found".into())
}

#[test]
fn gate7_atomic_wal_crash_truncation_and_hybrid_pq_dsse_proofs() -> TestResult {
    // 1. Atomic single-batch WAL admission + compound edit + segment roll + torn mid-batch crash recovery.
    let tmp = tempfile::tempdir()?;
    let store_dir = tmp.path().join("crash_store");
    let expected_digest: [u8; 32];
    let edited_successor: String;
    {
        let mut store = StrataStore::open(&store_dir)?;
        store.enable_strict_provenance();
        let base_id = store.ingest(IngestInput {
            content: "Atomic WAL v1 with anchor".to_string(),
            created_at_ms: Some(1_000),
            ..Default::default()
        })?;
        store.record_anchors(vec![AnchorRecord {
            id: "anc-wal-1".to_string(),
            node_id: base_id.clone(),
            file_path: "crates/strata/src/log.rs".to_string(),
            symbol: Some("commit_batch".to_string()),
            symbol_kind: Some("fn".to_string()),
            start_line: Some(10),
            end_line: Some(25),
            span_lines: Some(16),
            content_hash: Some("blake3:abcd".to_string()),
            captured_at_ms: 1_100,
            last_verified_at_ms: None,
            last_status: None,
        }])?;

        // Roll a sealed segment and verify its 8-byte TRAILER_MAGIC on disk!
        let seal_info = store.log().seal()?;
        assert_eq!(seal_info.sealed_segment_no, 0);
        let mut segs: Vec<PathBuf> = fs::read_dir(store.log().directory())?
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("seg"))
            .collect();
        segs.sort();
        let seg0_path = segs.first().ok_or("missing seg 0")?;
        let seg0_bytes = fs::read(seg0_path)?;
        let trailer_slice = seg0_bytes
            .get(seg0_bytes.len().saturating_sub(strata::TRAILER_WIRE_SIZE)..)
            .ok_or("missing trailer slice")?;
        assert!(
            trailer_slice.starts_with(&TRAILER_MAGIC),
            "sealed segment trailer must carry 8-byte TRAILER_MAGIC"
        );

        // Compound atomic edit across segment 1 migrates anchors in a single WAL batch.
        let edit_ctx = AdmissionContext {
            rule_id: Some(RULE_EDIT.to_string()),
            confirm: true,
            ..Default::default()
        };
        let (succ, _receipt) = store.edit(&base_id, "Atomic WAL v2 compound batch", &edit_ctx)?;
        assert_eq!(store.anchors_for(&succ).len(), 1);
        edited_successor = succ;
        expected_digest = store.state_digest();
    }

    // Simulate SIGKILL mid-batch: append torn unacked frame prefix bytes onto the active segment
    // after the last committed watermark (`head.state` / `head.sig`).
    let active_seg = find_active_segment(&store_dir.join("log"))?;
    {
        let mut f = fs::OpenOptions::new().append(true).open(&active_seg)?;
        f.write_all(&[0x01, 0x10, 0x00, 0x00, 0x00, 0xDE, 0xAD, 0xBE, 0xEF])?;
        f.sync_all()?;
    }

    let recovered = StrataStore::open(&store_dir)?;
    assert_eq!(recovered.orphan_write_count(), 0);
    assert_eq!(recovered.sweep().len(), 0);
    assert_eq!(recovered.anchors_for(&edited_successor).len(), 1);
    assert_eq!(recovered.state_digest(), expected_digest);
    let refold = recovered.refold()?;
    assert_eq!(refold.gate_mismatches.len(), 0);
    assert_eq!(refold.gaps.len(), 0);

    // 2. Hybrid Ed25519 + NIST FIPS 204 ML-DSA-65 post-quantum DSSE attestation proof & tamper rejection.
    let ed_signing = SigningKey::from_bytes(&[0x42; 32]);
    let ed_vk_bytes = ed_signing.verifying_key().to_bytes();
    let did = strata::store::writer_did(&ed_vk_bytes);
    let trusted_ed = TrustedKey::parse(&did)?;

    let (pq_pk, pq_sk) =
        ml_dsa_65::KG::try_keygen().map_err(|e| format!("ML-DSA-65 keygen failed: {e}"))?;
    let pq_fp = ml_dsa_65_fingerprint(&pq_pk.clone().into_bytes());

    let payload_type = "application/vnd.in-toto+json";
    let statement_body = br#"{"_type":"https://in-toto.io/Statement/v1","predicateType":"https://vestige.dev/attestation/v1"}"#;

    let hybrid = seal_hybrid(
        payload_type,
        statement_body,
        &did,
        |pae| ed_signing.sign(pae).to_bytes(),
        &pq_pk,
        &pq_sk,
    )?;

    let (opened_body, opened_did, opened_pq_fp) = open_hybrid(
        &hybrid,
        std::slice::from_ref(&trusted_ed),
        std::slice::from_ref(&pq_fp),
        payload_type,
    )?;
    assert_eq!(opened_body, statement_body);
    assert_eq!(opened_did, did);
    assert_eq!(opened_pq_fp, pq_fp);

    // Tampering with the untrusted PQ fingerprint list OR PQ signature MUST fail closed!
    assert!(
        open_hybrid(
            &hybrid,
            std::slice::from_ref(&trusted_ed),
            &["0000000000000000000000000000000000000000000000000000000000000000".to_string()],
            payload_type,
        )
        .is_err(),
        "untrusted ML-DSA-65 key fingerprint must reject"
    );

    let mut tampered_pq = hybrid;
    tampered_pq.pq.signature_b64 = "AAAA".to_string();
    assert!(
        open_hybrid(
            &tampered_pq,
            std::slice::from_ref(&trusted_ed),
            std::slice::from_ref(&pq_fp),
            payload_type,
        )
        .is_err(),
        "corrupted ML-DSA-65 signature must reject even when Ed25519 signature is valid"
    );
    Ok(())
}
