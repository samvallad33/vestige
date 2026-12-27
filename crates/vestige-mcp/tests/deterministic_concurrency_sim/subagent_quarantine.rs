use super::*;

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cognitive_engine_and_subagent_passport_quarantine_hold_under_interleaving() {
    const TASK_COUNT: usize = 4;
    const STEPS_PER_TASK: usize = 3;
    const DOMAIN: u64 = 0xC06E_B002_u64;

    let base_seed = configured_seed();
    let iterations = configured_iterations();

    for iter in 0..iterations {
        let iter_seed = derive_iteration_seed(base_seed, DOMAIN, iter);
        let dir_a = tempdir().expect("session A tempdir");
        let dir_b = tempdir().expect("session B tempdir");
        let session_a = vestige_mcp::strata_memory::open(dir_a.path()).expect("open session A");
        let session_b = vestige_mcp::strata_memory::open(dir_b.path()).expect("open session B");
        let cognitive = Arc::new(Mutex::new(CognitiveEngine::new()));

        let injected_id = extract_node_id(
            &remember_unified::execute(
                &session_a,
                &cognitive,
                Some(json!({
                    "content": format!("Injected invariant handle for session A iter {iter}"),
                    "node_type": "fact",
                    "tags": [format!("sim:injected:{iter}")],
                    "source": "sim:quarantine-fixture",
                    "evidence": format!("Session A injected invariant handle for iter {iter}."),
                    "implication": "Establishes baseline session A record for interleaving verification.",
                    "scope": "user"
                })),
            )
            .await
            .expect("save injected handle"),
        )
        .expect("injected nodeId");

        let clean_mem_1 = extract_node_id(
            &remember_unified::execute(
                &session_a,
                &cognitive,
                Some(json!({
                    "content": format!("Verified output from clean subagent alpha iter {iter}"),
                    "node_type": "fact",
                    "tags": [format!("sim:clean1:{iter}")],
                    "source": "sim:clean-alpha",
                    "evidence": format!("Clean subagent alpha verified output for iter {iter}."),
                    "implication": "Confirms clean subagent writes remain readable under interleaving.",
                    "scope": "user"
                })),
            )
            .await
            .expect("save clean_mem_1"),
        )
        .expect("clean_mem_1 nodeId");

        let clean_mem_2 = extract_node_id(
            &remember_unified::execute(
                &session_a,
                &cognitive,
                Some(json!({
                    "content": format!("Verified output from clean subagent beta iter {iter}"),
                    "node_type": "fact",
                    "tags": [format!("sim:clean2:{iter}")],
                    "source": "sim:clean-beta",
                    "evidence": format!("Clean subagent beta verified output for iter {iter}."),
                    "implication": "Confirms second clean subagent write remains isolated from tainted writes.",
                    "scope": "user"
                })),
            )
            .await
            .expect("save clean_mem_2"),
        )
        .expect("clean_mem_2 nodeId");

        let clean_agent_a = format!("sim-clean-a-{iter}");
        let clean_agent_b = format!("sim-clean-b-{iter}");
        let staged_clean_a = format!("verified-branch-finding-a-{iter}");
        let staged_clean_b = format!("verified-branch-finding-b-{iter}");
        let tainted_agent = format!("sim-quarantine-{iter}");
        let tainted_handle = format!("tainted-spec-{iter}");
        let unverified_staged = format!("UNVERIFIED:{tainted_handle}");

        let scheduler = DeterministicScheduler::new(iter_seed, TASK_COUNT, STEPS_PER_TASK);

        // Task 0: Clean read-only subagent A (issue -> verify caveats & stage -> fold & revoke).
        let t0 = {
            let sto = Arc::clone(&session_a);
            let cog = Arc::clone(&cognitive);
            let sched = Arc::clone(&scheduler);
            let agent = clean_agent_a.clone();
            let inj = injected_id.clone();
            let mem = clean_mem_1.clone();
            let staged_new = staged_clean_a.clone();
            tokio::spawn(async move {
                let res: Result<(), String> = async {
                    let g0 = sched.wait_turn(0).await?;
                    let (passport, branch) = issue_subagent_passport(
                        sto.as_ref(),
                        "session-a",
                        &agent,
                        vec![inj],
                        &json!({
                            "read_only": true,
                            "allow_tools": ["recall", "read_file"],
                            "allow_path_prefixes": ["crates/vestige-mcp/"],
                            "allow_namespace": "sess-a",
                            "ttl_secs": 300
                        }),
                    );
                    if branch != format!("branch:{agent}") || passport.child_agent_id != agent {
                        return Err("clean subagent A passport/branch mismatch".to_string());
                    }
                    {
                        let mut c = cog.lock().await;
                        c.activity_tracker.record_activity();
                        let _ = c.synaptic_tagging.tag_memory_with_context(&mem, "fact");
                    }
                    drop(g0);
                    tokio::task::yield_now().await;

                    let g1 = sched.wait_turn(0).await?;
                    verify_subagent_tool(
                        sto.as_ref(),
                        &agent,
                        "recall",
                        Some("crates/vestige-mcp/src/lib.rs"),
                        Some("sess-a"),
                        false,
                    )?;
                    if verify_subagent_tool(
                        sto.as_ref(),
                        &agent,
                        "edit_file",
                        Some("crates/vestige-mcp/src/lib.rs"),
                        Some("sess-a"),
                        true,
                    )
                    .is_ok()
                    {
                        return Err("read-only passport must deny edit_file mutation".to_string());
                    }
                    if verify_subagent_tool(
                        sto.as_ref(),
                        &agent,
                        "recall",
                        Some("crates/other/secret.rs"),
                        Some("sess-a"),
                        false,
                    )
                    .is_ok()
                    {
                        return Err("path caveat must deny out-of-prefix read".to_string());
                    }
                    if verify_subagent_tool(
                        sto.as_ref(),
                        &agent,
                        "recall",
                        Some("crates/vestige-mcp/src/lib.rs"),
                        Some("sess-b"),
                        false,
                    )
                    .is_ok()
                    {
                        return Err(
                            "namespace caveat must deny cross-session namespace".to_string()
                        );
                    }
                    stage_subagent_write(sto.as_ref(), &agent, &mem);
                    stage_subagent_write(sto.as_ref(), &agent, &staged_new);
                    drop(g1);
                    tokio::task::yield_now().await;

                    let g2 = sched.wait_turn(0).await?;
                    let report = fold_subagent_stop(sto.as_ref(), &agent)
                        .ok_or_else(|| "clean subagent A fold returned None".to_string())?;
                    if !report.branch_merged
                        || !report.quarantined_handles.is_empty()
                        || report.merged_count == 0
                    {
                        return Err(format!("clean subagent A failed merge: {report:?}"));
                    }
                    if fold_subagent_stop(sto.as_ref(), &agent).is_some() {
                        return Err("revoked passport folded twice".to_string());
                    }
                    drop(g2);
                    Ok(())
                }
                .await;
                if res.is_err() {
                    sched.abort();
                }
                res
            })
        };

        // Task 1: Quarantined subagent staging UNVERIFIED speculative output.
        let t1 = {
            let sto = Arc::clone(&session_a);
            let sched = Arc::clone(&scheduler);
            let agent = tainted_agent.clone();
            let inj = injected_id.clone();
            let staged = unverified_staged.clone();
            let expected_quarantined = tainted_handle.clone();
            tokio::spawn(async move {
                let res: Result<(), String> = async {
                    let g0 = sched.wait_turn(1).await?;
                    let _ = issue_subagent_passport(
                        sto.as_ref(),
                        "session-a",
                        &agent,
                        vec![inj],
                        &json!({
                            "allow_tools": ["recall", "remember"],
                            "allow_namespace": "sess-a",
                            "ttl_secs": 300
                        }),
                    );
                    drop(g0);
                    tokio::task::yield_now().await;

                    let g1 = sched.wait_turn(1).await?;
                    verify_subagent_tool(
                        sto.as_ref(),
                        &agent,
                        "remember",
                        None,
                        Some("sess-a"),
                        true,
                    )?;
                    if verify_subagent_tool(
                        sto.as_ref(),
                        &agent,
                        "Bash",
                        None,
                        Some("sess-a"),
                        true,
                    )
                    .is_ok()
                    {
                        return Err("tainted passport must deny unlisted Bash tool".to_string());
                    }
                    stage_subagent_write(sto.as_ref(), &agent, &staged);
                    drop(g1);
                    tokio::task::yield_now().await;

                    let g2 = sched.wait_turn(1).await?;
                    let report = fold_subagent_stop(sto.as_ref(), &agent)
                        .ok_or_else(|| "quarantined subagent fold returned None".to_string())?;
                    if report.branch_merged
                        || report.merged_count != 0
                        || report.merge_error.is_none()
                        || report.quarantined_handles != [expected_quarantined]
                    {
                        return Err(format!(
                            "quarantined subagent escaped guarded_merge: {report:?}"
                        ));
                    }
                    drop(g2);
                    Ok(())
                }
                .await;
                if res.is_err() {
                    sched.abort();
                }
                res
            })
        };

        // Task 2: Interleaved telemetry reader verifying session B isolation at every step.
        let t2 = {
            let sto_a = Arc::clone(&session_a);
            let sto_b = Arc::clone(&session_b);
            let cog = Arc::clone(&cognitive);
            let sched = Arc::clone(&scheduler);
            let quarantined_name = tainted_agent.clone();
            let clean_a_name = clean_agent_a.clone();
            tokio::spawn(async move {
                for _ in 0..STEPS_PER_TASK {
                    let guard = sched.wait_turn(2).await?;
                    let tel_a = kernel_telemetry(sto_a.as_ref());
                    let tel_b = kernel_telemetry(sto_b.as_ref());
                    if tel_a.get("active").and_then(Value::as_bool) != Some(true) {
                        sched.abort();
                        return Err(format!("session A telemetry inactive: {tel_a}"));
                    }
                    if tel_b.get("activePassports").and_then(Value::as_u64) != Some(0) {
                        sched.abort();
                        return Err(format!("session B leaked activePassports: {tel_b}"));
                    }
                    if let Some(vc_b) = tel_b.get("vectorClock").and_then(Value::as_object)
                        && (vc_b.contains_key(&quarantined_name)
                            || vc_b.contains_key(&clean_a_name))
                    {
                        sched.abort();
                        return Err(format!("session B leaked session A vectorClock: {tel_b}"));
                    }
                    {
                        let mut c = cog.lock().await;
                        c.activity_tracker.record_activity();
                    }
                    drop(guard);
                    tokio::task::yield_now().await;
                }
                Ok(())
            })
        };

        // Task 3: Second clean subagent B running concurrently with quarantine fold.
        let t3 = {
            let sto = Arc::clone(&session_a);
            let cog = Arc::clone(&cognitive);
            let sched = Arc::clone(&scheduler);
            let agent = clean_agent_b.clone();
            let inj = injected_id.clone();
            let mem = clean_mem_2.clone();
            let staged_new = staged_clean_b.clone();
            tokio::spawn(async move {
                let res: Result<(), String> = async {
                    let g0 = sched.wait_turn(3).await?;
                    let _ = issue_subagent_passport(
                        sto.as_ref(),
                        "session-a",
                        &agent,
                        vec![inj.clone()],
                        &json!({
                            "read_only": true,
                            "allow_tools": ["recall"],
                            "allow_namespace": "sess-a",
                            "ttl_secs": 300
                        }),
                    );
                    {
                        let mut c = cog.lock().await;
                        c.activation_network
                            .add_edge(mem.clone(), inj, LinkType::Causal, 0.9);
                    }
                    drop(g0);
                    tokio::task::yield_now().await;

                    let g1 = sched.wait_turn(3).await?;
                    verify_subagent_tool(
                        sto.as_ref(),
                        &agent,
                        "recall",
                        None,
                        Some("sess-a"),
                        false,
                    )?;
                    stage_subagent_write(sto.as_ref(), &agent, &mem);
                    stage_subagent_write(sto.as_ref(), &agent, &staged_new);
                    drop(g1);
                    tokio::task::yield_now().await;

                    let g2 = sched.wait_turn(3).await?;
                    let report = fold_subagent_stop(sto.as_ref(), &agent)
                        .ok_or_else(|| "clean subagent B fold returned None".to_string())?;
                    if !report.branch_merged
                        || !report.quarantined_handles.is_empty()
                        || report.merged_count == 0
                    {
                        return Err(format!("clean subagent B failed merge: {report:?}"));
                    }
                    drop(g2);
                    Ok(())
                }
                .await;
                if res.is_err() {
                    sched.abort();
                }
                res
            })
        };

        for result in [t0.await, t1.await, t2.await, t3.await] {
            let outcome = result.expect("subagent simulation task must not panic");
            assert!(
                outcome.is_ok(),
                "passport/quarantine invariant failed on iter {iter}: {outcome:?}; replay with SHUTTLE_SEED={base_seed}"
            );
        }

        assert_eq!(
            scheduler.observed_trace(),
            scheduler.expected_schedule(),
            "passport schedule diverged on iter {iter}; replay with SHUTTLE_SEED={base_seed}"
        );

        let final_a = kernel_telemetry(session_a.as_ref());
        let final_b = kernel_telemetry(session_b.as_ref());
        assert_eq!(
            final_a.get("activePassports").and_then(Value::as_u64),
            Some(2),
            "session A must keep only the quarantined subagent (its id and its session-scoped id) after all folds on iter {iter}; replay with SHUTTLE_SEED={base_seed}"
        );
        assert_eq!(
            final_b.get("activePassports").and_then(Value::as_u64),
            Some(0),
            "session B must remain isolated with 0 passports on iter {iter}; replay with SHUTTLE_SEED={base_seed}"
        );
        let vc_b = final_b
            .get("vectorClock")
            .and_then(Value::as_object)
            .expect("session B vectorClock object");
        assert!(
            !vc_b.contains_key(&tainted_agent)
                && !vc_b.contains_key(&clean_agent_a)
                && !vc_b.contains_key(&clean_agent_b),
            "session B vectorClock leaked session A state on iter {iter}: {vc_b:?}; replay with SHUTTLE_SEED={base_seed}"
        );

        let cog_guard = cognitive.lock().await;
        assert!(
            cog_guard.synaptic_tagging.has_active_tag(&clean_mem_1),
            "verified memory must remain synaptically tagged; replay with SHUTTLE_SEED={base_seed}"
        );
        assert!(
            !cog_guard.synaptic_tagging.has_active_tag(&tainted_handle)
                && !cog_guard
                    .synaptic_tagging
                    .has_active_tag(&unverified_staged),
            "quarantined handle must never enter CognitiveEngine synaptic tags; replay with SHUTTLE_SEED={base_seed}"
        );
    }
}
