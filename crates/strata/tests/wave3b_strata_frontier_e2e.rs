use ed25519_dalek::SigningKey;
use strata::causal_topology::{
    CellularSheafQ16, PetriNetVerifier, PetriTransition, Q16_ONE, SheafEdgeQ16, SimplicialComplexF2,
};
use strata::crypto_frontier::{
    BftEquivocationGuard, CryptoFrontierError, HashChainVdfProof, HlcTimestamp, ItcStamp,
    PathOramVault, SignedWriterRoot,
};
use strata::prolly_frost::{
    EliasFano, FrostThresholdReceipt, HardwareRotDescriptor, HardwareRotKind, HeavyKeeperTopK,
    ProllyFrostError, ProllyTree, SuccinctBitVec,
};

#[test]
fn prolly_rollback_merge_succinct_frost_and_rot_verify_end_to_end() {
    let mut tree = ProllyTree::new();
    for idx in 0_u32..180 {
        let k = format!("edge:{idx:04}").into_bytes();
        let v = format!("payload:{idx:04}:alpha_beta_gamma_delta").into_bytes();
        tree.insert(k, v);
    }
    let v_base = tree.commit_snapshot().version;

    tree.insert(b"edge:0005".to_vec(), b"left-branch-edit".to_vec());
    let v_left = tree.commit_snapshot().version;

    assert!(tree.rollback_to(v_base).is_ok());
    tree.insert(b"edge:0010".to_vec(), b"right-branch-edit".to_vec());
    let v_right = tree.commit_snapshot().version;

    let merged = tree.three_way_merge(v_base, v_left, v_right).unwrap();
    assert_eq!(merged.conflicts.len(), 0);
    assert_eq!(
        merged
            .merged
            .get(b"edge:0005".as_slice())
            .map(Vec::as_slice),
        Some(b"left-branch-edit".as_slice())
    );
    assert_eq!(
        merged
            .merged
            .get(b"edge:0010".as_slice())
            .map(Vec::as_slice),
        Some(b"right-branch-edit".as_slice())
    );
    assert!(tree.cached_page_count() > 0);

    // SuccinctBitVec + Elias-Fano monotone sequence check.
    let seq: Vec<u64> = (0_u64..128).map(|i| 10_000 + i * 7).collect();
    let ef = EliasFano::encode(&seq).unwrap();
    assert!(ef.byte_len() < seq.len() * 8);
    for (idx, expected) in seq.iter().enumerate() {
        assert_eq!(ef.get(idx), Some(*expected));
    }
    let bv = SuccinctBitVec::from_bits(&[true, false, true, true, false, false, true]);
    assert_eq!(bv.rank1(4), 3);
    assert_eq!(bv.select1(2), Some(3));

    // HeavyKeeperTopK heavy hitter sketch.
    let mut hk = HeavyKeeperTopK::new(4, 32, 0xA5A5);
    for _ in 0..25 {
        hk.observe("git_status");
    }
    for _ in 0..3 {
        hk.observe("cargo_test");
    }
    let top = hk.top_k(2);
    assert_eq!(top.first().map(|x| x.0.as_str()), Some("git_status"));

    // FROST threshold Ed25519 quorum verification, trusted roster, & duplicate rejection.
    let sk1 = SigningKey::from_bytes(&[11_u8; 32]);
    let sk2 = SigningKey::from_bytes(&[22_u8; 32]);
    let sk3 = SigningKey::from_bytes(&[33_u8; 32]);
    let rogue_sk = SigningKey::from_bytes(&[99_u8; 32]);
    let roster = [
        sk1.verifying_key().to_bytes(),
        sk2.verifying_key().to_bytes(),
        sk3.verifying_key().to_bytes(),
    ];
    let payload = b"passport:grant:write:crates/strata";
    let mut receipt = FrostThresholdReceipt::sign_with_shares(payload, 2, &[(1, &sk1), (2, &sk2)]);
    assert_eq!(receipt.verify(payload, &roster, 2), Ok(()));

    // Self-minted signer outside roster fails, and lowering min_threshold fails.
    let rogue_receipt = FrostThresholdReceipt::sign_with_shares(payload, 1, &[(99, &rogue_sk)]);
    assert_eq!(
        rogue_receipt.verify(payload, &roster, 1),
        Err(ProllyFrostError::InvalidSignature)
    );
    receipt.threshold = 1;
    assert!(matches!(
        receipt.verify(payload, &roster, 1),
        Err(ProllyFrostError::InvalidSignature)
    ));

    let dup_receipt = FrostThresholdReceipt::sign_with_shares(payload, 2, &[(1, &sk1), (2, &sk1)]);
    assert_eq!(
        dup_receipt.verify(payload, &roster, 2),
        Err(ProllyFrostError::DuplicateSigner)
    );

    // Hardware RoT TPM 2.0 attestation pinned against trusted RoT public key + min epoch.
    let pcr = *blake3::hash(b"pcr0:measured-boot").as_bytes();
    let trusted_rot_pk = sk3.verifying_key().to_bytes();
    let rot = HardwareRotDescriptor::issue(HardwareRotKind::Tpm2, [9_u8; 16], pcr, 7, &sk3);
    assert_eq!(rot.verify(&pcr, &trusted_rot_pk, 7), Ok(()));
    assert_eq!(
        rot.verify(&[0_u8; 32], &trusted_rot_pk, 7),
        Err(ProllyFrostError::InvalidRotAttestation)
    );
    let rogue_rot =
        HardwareRotDescriptor::issue(HardwareRotKind::Tpm2, [9_u8; 16], pcr, 9, &rogue_sk);
    assert_eq!(
        rogue_rot.verify(&pcr, &trusted_rot_pk, 7),
        Err(ProllyFrostError::InvalidRotAttestation)
    );
    assert_eq!(
        rot.verify(&pcr, &trusted_rot_pk, 8),
        Err(ProllyFrostError::InvalidRotAttestation)
    );

    // Audit regression: short word vec in SuccinctBitVec::from_words keeps all low bits intact.
    let short_bv = SuccinctBitVec::from_words(vec![0b1011], 70);
    assert_eq!(short_bv.len(), 70);
    assert_eq!(short_bv.total_ones(), 3);
}

#[test]
fn betti_f2_cellular_sheaf_and_petri_net_verify_causal_obstructions() {
    // Open 1-cycle without DSSE witness triangle => beta_1 == 1 + exact edge witness.
    let mut complex = SimplicialComplexF2::new();
    complex.add_edge(1, 2);
    complex.add_edge(2, 3);
    complex.add_edge(3, 1);
    let open_report = complex.compute_betti_f2();
    assert_eq!(open_report.beta_0, 1);
    assert_eq!(open_report.beta_1, 1);
    assert_eq!(open_report.unclosed_cycle_edges.len(), 1);

    // Seal cycle with a witness 2-simplex triangle => beta_1 drops to 0.
    complex.add_triangle(1, 2, 3);
    let closed_report = complex.compute_betti_f2();
    assert_eq!(closed_report.beta_0, 1);
    assert_eq!(closed_report.beta_1, 0);
    assert_eq!(closed_report.unclosed_cycle_edges.len(), 0);

    // Cellular sheaf coboundary catches global passport mismatch across agreeing local transitions.
    let mut sheaf = CellularSheafQ16::new(3, 1, 1);
    sheaf.add_edge(SheafEdgeQ16 {
        src: 0,
        dst: 1,
        res_src_q16: vec![Q16_ONE],
        res_dst_q16: vec![Q16_ONE],
    });
    sheaf.add_edge(SheafEdgeQ16 {
        src: 1,
        dst: 2,
        res_src_q16: vec![Q16_ONE],
        res_dst_q16: vec![Q16_ONE],
    });
    sheaf.add_edge(SheafEdgeQ16 {
        src: 2,
        dst: 0,
        res_src_q16: vec![Q16_ONE],
        res_dst_q16: vec![-Q16_ONE],
    });
    let consistent = sheaf.verify_sections(&[vec![0], vec![0], vec![0]], 0);
    assert!(consistent.is_global_section);
    let obstructed = sheaf.verify_sections(&[vec![Q16_ONE], vec![Q16_ONE], vec![Q16_ONE]], 0);
    assert!(obstructed.obstructed);
    assert_eq!(obstructed.contradicting_edges, vec![2]);

    // Petri net detects deadlock in circular mutual lock acquisition.
    // Places: 0=A_ready, 1=A_has_X, 2=B_ready, 3=B_has_Y, 4=Lock_X, 5=Lock_Y.
    let mut net = PetriNetVerifier::new(vec![1, 0, 1, 0, 1, 1]);
    net.add_transition(PetriTransition {
        name: "A_take_X".into(),
        inputs: vec![(0, 1), (4, 1)],
        outputs: vec![(1, 1)],
    });
    net.add_transition(PetriTransition {
        name: "B_take_Y".into(),
        inputs: vec![(2, 1), (5, 1)],
        outputs: vec![(3, 1)],
    });
    net.add_transition(PetriTransition {
        name: "A_take_Y".into(),
        inputs: vec![(1, 1), (5, 1)],
        outputs: vec![(4, 1), (5, 1), (0, 1)],
    });
    net.add_transition(PetriTransition {
        name: "B_take_X".into(),
        inputs: vec![(3, 1), (4, 1)],
        outputs: vec![(4, 1), (5, 1), (2, 1)],
    });
    let rep = net.verify(64);
    assert!(rep.deadlock_reachable);
}

#[test]
fn itc_hlc_vdf_path_oram_and_bft_equivocation_hold_cryptographic_invariants() {
    // Dynamic fork/join Interval Tree Clocks with concurrency & causal dominance.
    let genesis = ItcStamp::seed();
    let (a0, b0) = genesis.fork();
    let a1 = a0.event();
    let b1 = b0.event();
    assert!(a1.is_concurrent(&b1));
    let merged = a1.join(&b1);
    assert!(a1.leq(&merged));
    assert!(b1.leq(&merged));

    // HLC anti-drift guard.
    let hlc = HlcTimestamp {
        physical_ms: 1_000,
        logical: 0,
        node_id: 1,
    };
    assert!(matches!(
        hlc.recv_remote(
            1_000,
            HlcTimestamp {
                physical_ms: 100_000,
                logical: 0,
                node_id: 2,
            },
            500,
        ),
        Err(CryptoFrontierError::ClockDriftExceeded { .. })
    ));

    // VDF sequential proof verification & tamper rejection.
    let mut proof = HashChainVdfProof::prove([7_u8; 32], 32, 8);
    assert_eq!(proof.verify(), Ok(()));
    proof.output[0] ^= 0xFF;
    assert_eq!(proof.verify(), Err(CryptoFrontierError::InvalidVdfProof));

    // Path ORAM read/write oblivious round-trips.
    let mut oram = PathOramVault::new(4, 99);
    for id in 1_u64..=12 {
        let mut payload = [0_u8; 64];
        payload[0..8].copy_from_slice(&id.to_le_bytes());
        assert_eq!(oram.access(id, Some(payload)), Some(payload));
    }
    for id in 1_u64..=12 {
        let mut expected = [0_u8; 64];
        expected[0..8].copy_from_slice(&id.to_le_bytes());
        assert_eq!(oram.access(id, None), Some(expected));
    }
    assert!(oram.stash_len() <= 12);

    // BFT Equivocation Guard blocks conflicting sequence signatures.
    let writer = SigningKey::from_bytes(&[55_u8; 32]);
    let mut guard = BftEquivocationGuard::new();
    let m1 = SignedWriterRoot::sign(&writer, 4, [1_u8; 32]);
    let m1_conflict = SignedWriterRoot::sign(&writer, 4, [2_u8; 32]);
    assert_eq!(guard.admit(m1.clone()), Ok(()));
    assert_eq!(guard.admit(m1), Ok(()));
    assert_eq!(
        guard.admit(m1_conflict),
        Err(CryptoFrontierError::ByzantineEquivocationDetected {
            writer_id: writer.verifying_key().to_bytes(),
            seq: 4,
        })
    );

    // Audit regression: degenerate triangle never loops infinitely in compute_betti_f2.
    let mut degen = SimplicialComplexF2::new();
    degen.add_triangle(2, 2, 2);
    degen.add_triangle(1, 1, 2);
    let degen_rep = degen.compute_betti_f2();
    assert_eq!(degen_rep.beta_1, 0);

    // Audit regression: VDF rejects 0-step and stride-malleated commitments.
    let zero_vdf = HashChainVdfProof {
        challenge: [1_u8; 32],
        output: [1_u8; 32],
        steps: 0,
        checkpoint_stride: 1,
        checkpoints: Vec::new(),
        commitment: [0_u8; 32],
    };
    assert_eq!(zero_vdf.verify(), Err(CryptoFrontierError::InvalidVdfProof));
}
