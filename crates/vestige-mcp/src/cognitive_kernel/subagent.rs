use super::{
    BTreeSet, CapabilityContext, Caveat, Path, Storage, SubagentFoldReport, SubagentPassport, Utc,
    Value, fold_child_trail, jstr, jstr_vec, kernel_quarantine_path, kernel_runtime_path,
    make_edge, persist_runtime_locked, store_root_secret, with_kernel,
};

/// Mint an offline-attenuable HMAC-BLAKE3 `SubagentPassport` + fork `branch:<agent>`.
pub fn issue_subagent_passport(
    storage: &Storage,
    parent_session: &str,
    child_agent: &str,
    injected_handles: Vec<String>,
    tool_input: &Value,
) -> (SubagentPassport, String) {
    let secret = store_root_secret(storage);
    let passport_id = format!(
        "pass-{}-{}",
        parent_session.chars().take(8).collect::<String>(),
        child_agent.chars().take(12).collect::<String>()
    );
    let mut passport = SubagentPassport::issue(
        &secret,
        passport_id,
        parent_session,
        child_agent,
        injected_handles,
    );

    let allow_tools: BTreeSet<String> = jstr_vec(tool_input, "allow_tools").into_iter().collect();
    if !allow_tools.is_empty() {
        passport = passport.attenuate(Caveat::AllowTools(allow_tools));
    }
    let allow_prefixes: BTreeSet<String> = jstr_vec(tool_input, "allow_path_prefixes")
        .into_iter()
        .map(|s| s.replace('\\', "/"))
        .collect();
    if !allow_prefixes.is_empty() {
        passport = passport.attenuate(Caveat::AllowPathPrefixes(allow_prefixes));
    }
    let ns = jstr(tool_input, "allow_namespace");
    if !ns.is_empty() {
        passport = passport.attenuate(Caveat::AllowNamespacePrefix(ns.to_string()));
    }
    let role_low = ["role", "subagent_type", "agent_type", "subagentType"]
        .into_iter()
        .find_map(|k| tool_input.get(k).and_then(Value::as_str))
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let explicit_readonly_bool = matches!(
        tool_input
            .get("read_only")
            .or_else(|| tool_input.get("readonly")),
        Some(Value::Bool(true))
    );
    if explicit_readonly_bool
        || matches!(
            role_low.as_str(),
            "explore"
                | "plan"
                | "research"
                | "researcher"
                | "read-only"
                | "readonly"
                | "auditor"
                | "examiner"
        )
    {
        passport = passport.attenuate(Caveat::ReadOnly);
    }
    let ttl_secs = tool_input
        .get("ttl_secs")
        .and_then(Value::as_u64)
        .unwrap_or(4 * 3600);
    let exp = Utc::now()
        .timestamp_millis()
        .max(0)
        .cast_unsigned()
        .saturating_add(ttl_secs.saturating_mul(1000));
    passport = passport.attenuate(Caveat::ExpiresAtMs(exp));

    let branch_name = format!("branch:{child_agent}");
    with_kernel(storage, false, false, |dir, k| {
        if !parent_session.is_empty() {
            k.passports
                .insert(format!("{parent_session}::{child_agent}"), passport.clone());
        }
        k.passports
            .insert(child_agent.to_string(), passport.clone());
        k.subagent_produced
            .entry(child_agent.to_string())
            .or_default();
        k.branch_dag.fork("main", &branch_name);
        k.vector_clock.tick(child_agent);
        persist_runtime_locked(dir, k);
        {
            let mut itc = [0u8; 32];
            let _ = vestige_telemetry::copy_truncated_utf8(branch_name.as_bytes(), &mut itc);
            let payload = vestige_telemetry::PassportLifecyclePayload {
                lifecycle_kind: vestige_telemetry::PassportEventKind::Fork as u8,
                _pad: [0; 3],
                status_code: 0,
                branch_id: vestige_telemetry::fnv1a_64(branch_name.as_bytes()),
                parent_branch_id: vestige_telemetry::fnv1a_64(b"main"),
                itc_pair_bytes: itc,
            };
            let frame = vestige_telemetry::TelemetryFrame::from_passport_lifecycle(
                0,
                crate::dashboard::state::AppState::now_us(),
                &payload,
            );
            crate::dashboard::state::emit_udp_telemetry_nonblocking(dir, &frame);
        }
    });

    (passport, branch_name)
}

/// Cryptographically enforce `SubagentPassport` on every `PreToolUse` or MCP dispatch from a subagent.
pub fn verify_subagent_tool(
    storage: &Storage,
    child_agent: &str,
    tool_name: &str,
    target_path: Option<&str>,
    namespace: Option<&str>,
    is_mutation: bool,
) -> Result<(), String> {
    verify_subagent_tool_ext(
        storage,
        "",
        child_agent,
        None,
        tool_name,
        target_path,
        &[],
        None,
        namespace,
        is_mutation,
    )
}

/// Extended `SubagentPassport` verifier supporting `VESTIGE_PASSPORT` cross-process tokens,
/// `(parent_session, child_agent)` isolation, `cwd` + symlink canonicalization, and all touched paths.
#[allow(
    clippy::too_many_arguments,
    reason = "internal capability verification entry point carries full session, token, path, and mutation context"
)]
pub fn verify_subagent_tool_ext(
    storage: &Storage,
    parent_session: &str,
    child_agent: &str,
    passport_token: Option<&str>,
    tool_name: &str,
    target_path: Option<&str>,
    extra_paths: &[String],
    cwd: Option<&Path>,
    namespace: Option<&str>,
    is_mutation: bool,
) -> Result<(), String> {
    let secret = store_root_secret(storage);
    let passport = if let Some(tok) = passport_token.filter(|s| !s.trim().is_empty()) {
        let decoded = SubagentPassport::decode_token(tok)
            .map_err(|code| format!("SubagentPassport token rejected fail-closed: {code}"))?;
        if !child_agent.is_empty() && decoded.child_agent_id != child_agent {
            return Err(format!(
                "SubagentPassport child_agent mismatch: token minted for `{}` cannot authorize `{child_agent}`.",
                decoded.child_agent_id
            ));
        }
        decoded
    } else {
        if child_agent.is_empty() {
            if std::env::var("VESTIGE_REQUIRE_PASSPORT").ok().as_deref() == Some("1") {
                return Err(
                    "Subagent execution denied: VESTIGE_REQUIRE_PASSPORT=1 requires a valid SubagentPassport."
                        .into(),
                );
            }
            return Ok(());
        }
        let found = with_kernel(storage, false, false, |_, k| {
            if parent_session.is_empty() {
                k.passports.get(child_agent).cloned()
            } else {
                k.passports
                    .get(&format!("{parent_session}::{child_agent}"))
                    .cloned()
                    .or_else(|| {
                        k.passports
                            .get(child_agent)
                            .filter(|p| {
                                p.parent_session_id.is_empty()
                                    || p.parent_session_id == parent_session
                            })
                            .cloned()
                    })
            }
        });
        found.ok_or_else(|| {
            format!(
                "Unregistered subagent `{child_agent}` denied fail-closed: no active SubagentPassport."
            )
        })?
    };

    let ctx = CapabilityContext {
        tool_name: tool_name.to_string(),
        target_path: target_path.map(|s| s.replace('\\', "/")),
        p2p_namespace: namespace.map(str::to_string),
        now_ms: Utc::now().timestamp_millis().max(0).cast_unsigned(),
        is_mutation,
    };
    let agent_label = if child_agent.is_empty() {
        passport.child_agent_id.as_str()
    } else {
        child_agent
    };
    passport
        .verify_with_revocation(storage.data_dir(), &secret, &ctx, cwd, extra_paths)
        .map_err(|code| {
            let mut itc = [0u8; 32];
            let _ = vestige_telemetry::copy_truncated_utf8(agent_label.as_bytes(), &mut itc);
            let payload = vestige_telemetry::PassportLifecyclePayload {
                lifecycle_kind: vestige_telemetry::PassportEventKind::Quarantine as u8,
                _pad: [0; 3],
                status_code: 1,
                branch_id: vestige_telemetry::fnv1a_64(agent_label.as_bytes()),
                parent_branch_id: vestige_telemetry::fnv1a_64(b"main"),
                itc_pair_bytes: itc,
            };
            let frame = vestige_telemetry::TelemetryFrame::from_passport_lifecycle(
                0,
                crate::dashboard::state::AppState::now_us(),
                &payload,
            );
            crate::dashboard::state::emit_udp_telemetry_nonblocking(storage.data_dir(), &frame);
            format!(
                "SubagentPassport `{}` denied `{tool_name}` for agent `{agent_label}`: {code}",
                passport.passport_id
            )
        })
}

/// Record a speculative memory ID produced by a subagent onto its `CognitiveBranchDag` branch.
pub fn stage_subagent_write(storage: &Storage, child_agent: &str, mem_id: &str) {
    if child_agent.is_empty() || mem_id.is_empty() {
        return;
    }
    with_kernel(storage, false, true, |_, k| {
        k.branch_dag
            .append(&format!("branch:{child_agent}"), mem_id.to_string());
        k.subagent_produced
            .entry(child_agent.to_string())
            .or_default()
            .push(mem_id.to_string());
        k.vector_clock.tick(child_agent);
    });
}

/// Why subagent records are missing, if they are: their merges and quarantines cannot be checked.
/// A corrupt file stays set aside across restarts until the owner has dealt with it.
pub fn kernel_runtime_fault(storage: &Storage) -> Option<String> {
    let (unread, file, set_aside) = with_kernel(storage, false, false, |dir, k| {
        (
            k.unread.clone(),
            kernel_runtime_path(dir),
            kernel_quarantine_path(dir),
        )
    });
    let why = match (unread, set_aside.try_exists()) {
        (Some(why), _) => format!("`{}` cannot be read: {why}", file.display()),
        (None, Ok(false)) => return None,
        (None, Ok(true)) => format!("`{}` was corrupt", file.display()),
        (None, Err(err)) => format!("cannot look for `{}`: {err}", set_aside.display()),
    };
    Some(format!(
        "Output Operator blocked [COGNITIVE-KERNEL]: subagent records are missing because {why}. To recover, the owner restores or deletes an unreadable file, reviews the records in `{}`, then deletes that copy.",
        set_aside.display()
    ))
}

/// Fold a finishing subagent's signed child trail and execute `guarded_merge` on `SubagentStop`.
pub fn fold_subagent_stop(storage: &Storage, child_agent: &str) -> Option<SubagentFoldReport> {
    if child_agent.is_empty() {
        return None;
    }
    let (passport, trail_edges, branch_merged, merged_count, merge_error, quarantined_handles, vc) =
        with_kernel(storage, false, false, |dir, k| {
            let passport = k.passports.get(child_agent)?.clone();
            let produced = k
                .subagent_produced
                .get(child_agent)
                .cloned()
                .unwrap_or_default(); // SILENT-OK: an agent with no writes has an empty list
            let quarantined: Vec<String> = produced
                .iter()
                .filter_map(|x| x.strip_prefix("UNVERIFIED:").map(str::to_string))
                .collect();
            let trail_edges = fold_child_trail(&passport, &produced);
            let branch_name = format!("branch:{child_agent}");
            let (merged, count, err) =
                match k
                    .branch_dag
                    .guarded_merge(&branch_name, "main", "UNVERIFIED:")
                {
                    Ok(n) => {
                        k.passports.remove(child_agent);
                        if !passport.parent_session_id.is_empty() {
                            k.passports
                                .remove(&format!("{}::{child_agent}", passport.parent_session_id));
                        }
                        k.subagent_produced.remove(child_agent);
                        (true, n, None)
                    }
                    Err(e) => (false, 0, Some(e.to_string())),
                };
            k.vector_clock.tick("main");
            persist_runtime_locked(dir, k);
            Some((
                passport,
                trail_edges,
                merged,
                count,
                err,
                quarantined,
                k.vector_clock.clone(),
            ))
        })?;

    if branch_merged {
        for edge in &trail_edges {
            let dst = edge
                .produced_handle
                .strip_prefix("UNVERIFIED:")
                .unwrap_or(&edge.produced_handle);
            let src = &edge.from_injected_handle;
            if dst != src
                && storage.get_node(dst).ok().flatten().is_some()
                && storage.get_node(src).ok().flatten().is_some()
            {
                let _ = storage.save_connection(&make_edge(dst, src, "derived_from", 0.85));
            }
        }
    } else {
        for qid in &quarantined_handles {
            let _ = storage.demote_memory(qid);
        }
    }
    {
        let branch_name = format!("branch:{child_agent}");
        let mut itc = [0u8; 32];
        let _ = vestige_telemetry::copy_truncated_utf8(branch_name.as_bytes(), &mut itc);
        let kind = if branch_merged {
            vestige_telemetry::PassportEventKind::Join
        } else {
            vestige_telemetry::PassportEventKind::Quarantine
        };
        let payload = vestige_telemetry::PassportLifecyclePayload {
            lifecycle_kind: kind as u8,
            _pad: [0; 3],
            status_code: u32::try_from(merged_count).unwrap_or(0),
            branch_id: vestige_telemetry::fnv1a_64(branch_name.as_bytes()),
            parent_branch_id: vestige_telemetry::fnv1a_64(b"main"),
            itc_pair_bytes: itc,
        };
        let frame = vestige_telemetry::TelemetryFrame::from_passport_lifecycle(
            0,
            crate::dashboard::state::AppState::now_us(),
            &payload,
        );
        crate::dashboard::state::emit_udp_telemetry_nonblocking(storage.data_dir(), &frame);
    }
    Some(SubagentFoldReport {
        agent: child_agent.to_string(),
        passport_id: passport.passport_id,
        trail_edges,
        branch_merged,
        merged_count,
        merge_error,
        quarantined_handles: if branch_merged {
            Vec::new()
        } else {
            quarantined_handles
        },
        vector_clock: vc,
    })
}
