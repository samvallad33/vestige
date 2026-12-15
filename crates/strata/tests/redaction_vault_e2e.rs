//! End-to-end tests for CHET redactable Merkle vault and BFE puncturable capability tokens.

use strata::redaction_vault::{
    BFE_SLOT_COUNT, BloomFilterEncryption, ChetKeypair, ChetLeaf, ChetMerkleTree,
};

#[test]
fn chet_redaction_preserves_merkle_root_and_freezes_security_records() {
    let kp = ChetKeypair::generate().unwrap();
    let secret_leaf = ChetLeaf::new_redactable(&kp, b"API_SECRET_TOKEN=sk_live_redact_me").unwrap();
    let arrest_leaf =
        ChetLeaf::new_frozen_security(&kp, b"OP-006: DROP TABLE audit_receipts blocked").unwrap();

    let mut tree = ChetMerkleTree::default();
    tree.push(secret_leaf);
    tree.push(arrest_leaf);

    let root_before = tree.root();
    assert!(tree.verify_root_and_leaves(&kp.pk_ch, &root_before));

    // GDPR/secret adaptation on leaf 0 succeeds while keeping the exact Merkle root intact.
    let adapted_commit = tree.leaves[0]
        .adapt_to_tombstone(&kp, b"[REDACTED:GDPR_ERASURE_RECEIPT]")
        .unwrap();
    assert_eq!(adapted_commit, tree.leaves[0].commitment);
    assert!(tree.verify_root_and_leaves(&kp.pk_ch, &root_before));

    // Re-adapting an already-redacted leaf fails (ephemeral trapdoor was wiped).
    assert!(tree.leaves[0].adapt_to_tombstone(&kp, b"tamper").is_err());

    // Attempting to adapt the frozen security arrest record fails cryptographically.
    assert!(
        tree.leaves[1]
            .adapt_to_tombstone(&kp, b"erase operator arrest")
            .is_err()
    );
    assert!(tree.leaves[1].verify(&kp.pk_ch));
}

#[test]
fn bfe_punctures_single_use_passport_in_ok_with_zero_key_growth() {
    let mut bfe = BloomFilterEncryption::new().unwrap();
    let initial_bytes = bfe.key_byte_size();
    assert_eq!(initial_bytes, BFE_SLOT_COUNT * 32);

    let tag = b"passport:sess-947:once";
    let cap_payload = b"allow=crates/vestige-core/src/retrieval/mod.rs;ttl=300";

    let sealed = bfe.encrypt_for_tag(tag, cap_payload).unwrap();
    let opened = bfe.decrypt_for_tag(tag, &sealed).unwrap();
    assert_eq!(opened.as_slice(), cap_payload);

    // Redeem / puncture once. Key footprint stays identically constant.
    bfe.puncture(tag);
    assert_eq!(bfe.key_byte_size(), initial_bytes);
    assert_eq!(bfe.puncture_count(), 1);

    assert!(
        bfe.decrypt_for_tag(tag, &sealed).is_err(),
        "punctured BFE capability tag must reject replay/decryption"
    );
    assert!(
        bfe.encrypt_for_tag(tag, cap_payload).is_err(),
        "punctured BFE capability tag must not re-encrypt"
    );

    // Audit regression: BFE maintains OR survivability when unrelated punctures collide on < k slots,
    // and CHET 3-leaf Merkle tree does not collide with duplicated 4-leaf extension.
    for i in 0_u32..8 {
        bfe.puncture(format!("noise-tag-{i}").as_bytes());
    }
    let survivor_tag = b"passport:survivor:or-semantics";
    let sealed_surv = bfe.encrypt_for_tag(survivor_tag, cap_payload).unwrap();
    assert_eq!(
        bfe.decrypt_for_tag(survivor_tag, &sealed_surv).unwrap(),
        cap_payload
    );

    let kp = ChetKeypair::generate().unwrap();
    let mut t3 = ChetMerkleTree::default();
    let l0 = ChetLeaf::new_redactable(&kp, b"a").unwrap();
    let l1 = ChetLeaf::new_redactable(&kp, b"b").unwrap();
    let l2 = ChetLeaf::new_redactable(&kp, b"c").unwrap();
    t3.push(l0.clone());
    t3.push(l1.clone());
    t3.push(l2.clone());
    let mut t4 = ChetMerkleTree::default();
    t4.push(l0);
    t4.push(l1);
    t4.push(l2.clone());
    t4.push(l2);
    assert_ne!(t3.root(), t4.root());
}
