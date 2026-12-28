use super::*;

#[test]
fn scope_isolation_across_team_a_team_b_and_user_prevents_cross_scope_conflict_bleed() {
    let dir = tempdir().expect("tempdir");
    let storage = open_store(dir.path());
    let s = storage.as_ref();

    // 1. In `team-a`, create an owner-pinned slot and an unapproved conflicting challenger -> HoldConflict in `team-a`.
    let team_a_owner = ingest_scoped(
        s,
        "team-a",
        "slot:team-a:gateway:timeout = 30s\ngateway.timeout = 30s",
        "decision",
        &[
            "pinned",
            "owner-directive",
            "gateway",
            "slot:team-a:gateway:timeout=30s",
        ],
    );
    let _ = compile_ingest_write(
        s,
        &IntakeWriteRequest {
            node_id: &team_a_owner,
            content: "slot:team-a:gateway:timeout = 30s\ngateway.timeout = 30s",
            node_type: "decision",
            tags: &[
                "pinned".into(),
                "owner-directive".into(),
                "gateway".into(),
                "slot:team-a:gateway:timeout=30s".into(),
            ],
            scope: "team-a",
            repo_path: None,
            files: &[],
        },
    );

    let team_a_challenger = ingest_scoped(
        s,
        "team-a",
        "slot:team-a:gateway:timeout = 5s\ngateway.timeout = 5s",
        "fact",
        &["gateway", "slot:team-a:gateway:timeout=5s"],
    );
    let rep_a = compile_ingest_write(
        s,
        &IntakeWriteRequest {
            node_id: &team_a_challenger,
            content: "slot:team-a:gateway:timeout = 5s\ngateway.timeout = 5s",
            node_type: "fact",
            tags: &["gateway".into(), "slot:team-a:gateway:timeout=5s".into()],
            scope: "team-a",
            repo_path: None,
            files: &[],
        },
    );
    assert!(
        !rep_a.conflict_holds.is_empty(),
        "team-a slot collision must register HoldConflict in team-a: {rep_a:?}"
    );

    // Also open an active FocusingProcess inside `team-a`.
    let mut cog = CognitiveEngine::new();
    let opened_a = execute_focusing_movement(
        s,
        Some(&mut cog),
        "team-a",
        &json!({
            "mode": "open",
            "referent_handle": team_a_challenger,
            "anchor_instance": "team-a timeout clash",
            "crux_tension": "30s SLA vs 5s fail-fast probe"
        }),
    )
    .expect("open FocusingProcess in team-a");
    assert_eq!(
        opened_a["process"]["state"],
        json!("direct_referent_anchored")
    );

    // 2. `team-b` writes its OWN `gateway:timeout = 12s` slot: must NOT collide with `team-a`'s owner slot!
    let team_b_node = ingest_scoped(
        s,
        "team-b",
        "slot:team-b:gateway:timeout = 12s",
        "fact",
        &["gateway", "slot:team-b:gateway:timeout=12s"],
    );
    let rep_b = compile_ingest_write(
        s,
        &IntakeWriteRequest {
            node_id: &team_b_node,
            content: "slot:team-b:gateway:timeout = 12s",
            node_type: "fact",
            tags: &["gateway".into(), "slot:team-b:gateway:timeout=12s".into()],
            scope: "team-b",
            repo_path: None,
            files: &[],
        },
    );
    assert!(
        rep_b.conflict_holds.is_empty(),
        "team-a slot must NEVER collide with team-b write: {rep_b:?}"
    );

    // 3. `build_focusing_inventory` for `team-b` and `user` must observe 0 unresolved tangles from `team-a`!
    let inv_a = build_focusing_inventory(s, Some("team-a"), 8).expect("team-a inventory");
    assert!(
        inv_a["clearingSpace"]["total_unresolved"]
            .as_u64()
            .unwrap_or(0)
            >= 1,
        "team-a must see its own unresolved conflict tangle: {inv_a}"
    );

    for clean_scope in ["team-b", "user"] {
        let inv = build_focusing_inventory(s, Some(clean_scope), 8).expect("isolated inventory");
        assert_eq!(
            inv["clearingSpace"]["total_unresolved"],
            json!(0),
            "scope `{clean_scope}` must see 0 unresolved concerns from team-a: {inv}"
        );
        assert_eq!(
            inv["clearingSpace"]["clear_space_ratio_bps"],
            json!(10_000),
            "scope `{clean_scope}` must preserve 100% clear space: {inv}"
        );
    }

    // 4. Cross-scope Focusing movement attempt (`team-b` trying to carry_forward or mutate `team-a`'s referent) MUST fail!
    let cross_open_err = execute_focusing_movement(
        s,
        Some(&mut cog),
        "team-b",
        &json!({
            "mode": "carry_forward",
            "referent_handle": team_a_challenger,
            "execution_receipt": team_b_node,
            "statement": "Cross-scope hijack attempt"
        }),
    );
    assert!(
        cross_open_err.is_err(),
        "team-b must never carry_forward a team-a referent: {cross_open_err:?}"
    );
}

#[test]
fn stateful_property_model_of_focusing_process_idempotency_titration_and_movements() {
    // 1. Titration monotonicity & non-saturation on <= 3 items (`FP-61`):
    //    `clear_space_ratio_bps` and `space_saturated` must NOT flip merely because `titration_cap` increases!
    let three_items: Vec<SpaceCandidate> = (0..3)
        .map(|i| SpaceCandidate {
            handle: format!("mem-stop-{i}"),
            kind: ConcernKind::StoppedProcess,
            label: format!("Stopped failure #{i}"),
            repeat_count: 1,
            anchors: vec![format!("src/mod_{i}.rs")],
            counterpart_handle: None,
        })
        .collect();
    let cap_1 = clear_a_space(&three_items, 1);
    let cap_8 = clear_a_space(&three_items, 8);
    assert_eq!(cap_1.total_unresolved, 3);
    assert_eq!(cap_8.total_unresolved, 3);
    assert_eq!(cap_1.parked.len(), 1);
    assert_eq!(cap_8.parked.len(), 3);
    assert!(
        !cap_8.space_saturated,
        "3 single-count stopped items must not saturate workspace (< 4000 bps): {cap_8:?}"
    );

    // 2. Deterministic seeded state-machine sweep across 36 random action sequences in isolated scopes.
    let dir = tempdir().expect("tempdir");
    let storage = open_store(dir.path());
    let s = storage.as_ref();
    let scopes = ["team-a", "team-b", "user"];
    let mut rng = SplitMix64::new(0x6E4D_F0C5_2026_0006);

    for run_idx in 0..18usize {
        let scope = scopes[run_idx % scopes.len()];
        let ref_id = ingest_scoped(
            s,
            scope,
            &format!("Stopped failure referent #{run_idx} in {scope}"),
            "note",
            &["reflex-failure", &format!("fail-model-{run_idx}")],
        );
        let witness_id = ingest_scoped(
            s,
            scope,
            &format!("Verified test witness #{run_idx} in {scope}"),
            "event",
            &["reflex-witness", "verified"],
        );

        let mut proc = FocusingProcess::anchor(DirectReferent {
            referent_handle: ref_id.clone(),
            anchor_instance: format!("Panic at index {run_idx}"),
            crux_tension: "Empty slice vs populated slice".to_string(),
        });
        assert_eq!(proc.state, MovementState::DirectReferentAnchored);

        // Propose bad handle -> idempotent re-propose must NOT lock into StructureBoundLoop (`FP-61`)!
        let first_prop = proc.propose_handle(HandleCandidate {
            candidate_id: "h-bad".to_string(),
            phrasing: "Ignore empty input slice".to_string(),
            rejection_reason: None,
        });
        assert!(first_prop.is_ok(), "{first_prop:?}");
        let idemp_reprop = proc.propose_handle(HandleCandidate {
            candidate_id: "h-bad".to_string(),
            phrasing: "Ignore empty input slice".to_string(),
            rejection_reason: None,
        });
        assert!(
            idemp_reprop.is_ok() && proc.state != MovementState::StructureBoundLoop,
            "re-proposing identical active unrejected handle must be idempotent, not StructureBoundLoop: state={:?} res={idemp_reprop:?}",
            proc.state
        );

        // Reject bad handle -> attempting to reuse rejected phrasing MUST return ReusedRejectedHandle!
        proc.reject_active_handle("Breaks empty-slice callers");
        let reuse_err = proc.propose_handle(HandleCandidate {
            candidate_id: "h-bad-2".to_string(),
            phrasing: "Ignore empty input slice".to_string(),
            rejection_reason: None,
        });
        assert!(
            matches!(
                reuse_err,
                Err(FocusingAuditError::ReusedRejectedHandle { .. })
            ),
            "reusing rejected handle phrasing must fail: {reuse_err:?}"
        );

        // Propose valid handle + randomized supporting/resisting facets sequence
        proc.propose_handle(HandleCandidate {
            candidate_id: format!("h-good-{run_idx}"),
            phrasing: format!("Guard slice bounds before dispatch #{run_idx}"),
            rejection_reason: None,
        })
        .expect("propose valid handle");

        let add_resisting_first = rng.pick(2) == 1;
        if add_resisting_first {
            proc.attach_facet(EvidenceFacet {
                facet_id: "f-resist".to_string(),
                observation: "Counter-example found on trailing whitespace".to_string(),
                witness_handles: vec![ref_id.clone()],
                supports: false,
                reconciled: false,
            });
            let v_talk = proc.check_resonance();
            assert!(matches!(v_talk, ResonanceVerdict::TalksBack { .. }));
            // Carry-forward while resisting facet is unreconciled MUST block PrematureClosure!
            let premature = proc.carry_forward(
                witness_id.clone(),
                "Premature claim while facet talks back".to_string(),
                vec![],
            );
            assert!(
                matches!(premature, Err(FocusingAuditError::PrematureClosure { .. })),
                "unreconciled counter-facet must block carry_forward: {premature:?}"
            );
            // Reconcile resisting facet
            proc.attach_facet(EvidenceFacet {
                facet_id: "f-resist".to_string(),
                observation: "Trimmed trailing whitespace before bounds guard".to_string(),
                witness_handles: vec![ref_id.clone()],
                supports: false,
                reconciled: true,
            });
        }

        proc.attach_facet(EvidenceFacet {
            facet_id: "f-support".to_string(),
            observation: "Unit + integration witnesses pass".to_string(),
            witness_handles: vec![witness_id.clone()],
            supports: true,
            reconciled: true,
        });
        let v_sup = proc.check_resonance();
        assert_eq!(v_sup, ResonanceVerdict::Resonates);

        let carried = proc
            .carry_forward(
                witness_id,
                format!("Carried forward bounds guard #{run_idx}"),
                vec![],
            )
            .expect("verified carry_forward must succeed");
        assert_eq!(carried.referent_handle, ref_id);
        assert_eq!(proc.state, MovementState::CarriedForward);
    }
}
