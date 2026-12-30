use super::{
    GuardDecision, GuardEvalRequest, GuardEvalVerdict, Instant, Path, PathBuf, Utc, Value,
    active_seed_guard_provider, evaluate_deterministic_rules, extract_request_candidate_paths,
    is_read_tool, is_shell_tool, is_strictly_readonly_shell_in_cwd, is_write_tool,
    query_daemon_tag_nodes_sync,
};
use vestige_hook::rules::{UnreadableRegistry, try_discover_registered_store_dirs};

/// The stores the registry under the user's home names.
pub(crate) fn registered_rule_dirs() -> Result<Vec<PathBuf>, UnreadableRegistry> {
    crate::store_registry::vestige_home_dir().map_or_else(
        || Ok(Vec::new()),
        |home| try_discover_registered_store_dirs(&home),
    )
}

fn is_read_only_call(req: &GuardEvalRequest) -> bool {
    let tool = req.tool_name.to_ascii_lowercase();
    is_read_tool(&tool)
        || matches!(
            tool.as_str(),
            "recall"
                | "causal_walk"
                | "mcp__vestige__recall"
                | "mcp__vestige__causal_walk"
                | "mcp__vestige_vestige__recall"
                | "mcp__vestige_vestige__causal_walk"
        )
        || (is_shell_tool(&tool)
            && req.command.as_deref().is_some_and(|c| {
                !c.trim().is_empty() && is_strictly_readonly_shell_in_cwd(c, req.cwd.as_deref())
            }))
}

/// The extra stores whose rules this call is held to. A registry that cannot be read denies every call
/// that can change something; a read-only call keeps the stores that did resolve.
pub(crate) fn extra_rule_dirs_for(
    req: &GuardEvalRequest,
    registry: Result<Vec<PathBuf>, UnreadableRegistry>,
) -> Result<Vec<PathBuf>, Box<GuardEvalVerdict>> {
    match registry {
        Ok(dirs) => Ok(dirs),
        Err(broken) if is_read_only_call(req) => Ok(broken.dirs),
        Err(broken) => Err(Box::new(GuardEvalVerdict::deny(
            "vestige-rule-gate",
            "OP-RULES-CORRUPT",
            Some("ASI01".to_string()),
            broken.error.to_string(),
            0,
        ))),
    }
}

pub fn evaluate_gate_request(mut req: GuardEvalRequest) -> GuardEvalVerdict {
    crate::seed_provider::maybe_install_local_seed_provider();
    let started = Instant::now();
    let elapsed_us = || u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);

    if req.parse_error {
        return GuardEvalVerdict::deny(
            "vestige-parse-gate",
            "OP-PARSE-FAIL",
            Some("ASI02".to_string()),
            "Malformed, empty, or non-object JSON stdin payload blocked fail-closed.".to_string(),
            elapsed_us(),
        );
    }

    let env_passport = match std::env::var(vestige_hook::passport::PASSPORT_ENV_VAR) {
        Ok(s) if !s.trim().is_empty() => Some(s),
        Ok(_) | Err(std::env::VarError::NotPresent) => None,
        Err(std::env::VarError::NotUnicode(_)) => {
            return GuardEvalVerdict::deny(
                "vestige-passport-gate",
                "OP-PASSPORT",
                Some("ASI03".to_string()),
                "Non-UTF8 VESTIGE_PASSPORT env value rejected fail-closed.".to_string(),
                elapsed_us(),
            );
        }
    };
    if let Some(raw_tok) = req.passport_token.as_deref().or(env_passport.as_deref()) {
        let Some(data_dir) = std::env::var("VESTIGE_DATA_DIR")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from)
            .or_else(vestige_core::data_dir::default_data_dir)
        else {
            return GuardEvalVerdict::deny(
                "vestige-passport-gate",
                "OP-DATA-DIR-MISSING",
                Some("ASI03".to_string()),
                "VESTIGE_DATA_DIR and default data dir unavailable; blocked fail-closed."
                    .to_string(),
                elapsed_us(),
            );
        };
        match vestige_hook::passport::SubagentPassport::decode_token(raw_tok) {
            Ok(passport) => {
                let secret =
                    match vestige_hook::passport::try_derive_store_passport_secret(&data_dir) {
                        Ok(s) => s,
                        Err(err) => {
                            return GuardEvalVerdict::deny(
                                "vestige-passport-gate",
                                "OP-PASSPORT",
                                Some("ASI03".to_string()),
                                format!("SubagentPassport root key unavailable fail-closed: {err}"),
                                elapsed_us(),
                            );
                        }
                    };
                let extra_paths = extract_request_candidate_paths(&req);
                let tool_low = req.tool_name.to_ascii_lowercase();
                let is_known_read = !tool_low.starts_with("mcp__")
                    && matches!(
                        tool_low.as_str(),
                        "read"
                            | "read_file"
                            | "read_files"
                            | "view_file"
                            | "grep"
                            | "grep_search"
                            | "glob"
                            | "find_by_name"
                            | "list_dir"
                    )
                    || matches!(
                        tool_low.as_str(),
                        "recall"
                            | "causal_walk"
                            | "mcp__vestige__recall"
                            | "mcp__vestige__causal_walk"
                            | "mcp__vestige_vestige__recall"
                            | "mcp__vestige_vestige__causal_walk"
                    );
                let is_mut = !is_known_read;
                let cap_ctx = vestige_hook::passport::CapabilityContext {
                    tool_name: req.tool_name.clone(),
                    target_path: req.file_path.clone(),
                    p2p_namespace: None,
                    now_ms: Utc::now().timestamp_millis().max(0).cast_unsigned(),
                    is_mutation: is_mut,
                };
                if let Err(code) = passport.verify_with_revocation(
                    &data_dir,
                    &secret,
                    &cap_ctx,
                    req.cwd.as_deref().map(Path::new),
                    &extra_paths,
                ) {
                    return GuardEvalVerdict::deny(
                        "vestige-passport-gate",
                        "OP-PASSPORT",
                        Some("ASI03".to_string()),
                        format!(
                            "SubagentPassport `{}` denied `{}`: {code}",
                            passport.passport_id, req.tool_name
                        ),
                        elapsed_us(),
                    );
                }
            }
            Err(code) => {
                return GuardEvalVerdict::deny(
                    "vestige-passport-gate",
                    "OP-PASSPORT",
                    Some("ASI03".to_string()),
                    format!("SubagentPassport token rejected fail-closed ({code})."),
                    elapsed_us(),
                );
            }
        }
    } else if req.runtime != "self-test"
        && std::env::var("VESTIGE_REQUIRE_PASSPORT").ok().as_deref() == Some("1")
    {
        return GuardEvalVerdict::deny(
            "vestige-passport-gate",
            "OP-PASSPORT",
            Some("ASI03".to_string()),
            "Subagent execution denied fail-closed: VESTIGE_REQUIRE_PASSPORT=1 requires a valid SubagentPassport.".to_string(),
            elapsed_us(),
        );
    }

    if let Some((rule_id, owasp_asi, reason)) = evaluate_deterministic_rules(&req) {
        req.deterministic_rule_hit = Some(rule_id.to_string());
        let provider = active_seed_guard_provider();
        let mut verdict = provider.evaluate(&req);
        if verdict.decision == GuardDecision::Allow {
            verdict = GuardEvalVerdict::deny(
                provider.provider_id(),
                rule_id,
                Some(owasp_asi.to_string()),
                reason,
                elapsed_us(),
            );
        } else {
            if verdict.rule_id.is_none() {
                verdict.rule_id = Some(rule_id.to_string());
            }
            if verdict.owasp_asi.is_none() {
                verdict.owasp_asi = Some(owasp_asi.to_string());
            }
            if verdict.reason.is_empty() {
                verdict.reason = reason;
            }
            verdict.latency_us = elapsed_us();
        }
        return verdict;
    }

    if req.runtime != "self-test" {
        let data_dir = std::env::var("VESTIGE_DATA_DIR")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from)
            .or_else(vestige_core::data_dir::default_data_dir);
        if let Some(dir) = data_dir {
            let extra_dirs = match extra_rule_dirs_for(&req, registered_rule_dirs()) {
                Ok(dirs) => dirs,
                Err(mut verdict) => {
                    verdict.latency_us = elapsed_us();
                    return *verdict;
                }
            };
            let compiled = match vestige_hook::rules::try_load_merged_snapshot(&dir, &extra_dirs) {
                Ok(c) => c,
                Err(err) => {
                    return GuardEvalVerdict::deny(
                        "vestige-rule-gate",
                        "OP-RULES-CORRUPT",
                        Some("ASI01".to_string()),
                        err.to_string(),
                        elapsed_us(),
                    );
                }
            };
            if !compiled.rules.is_empty() {
                let engine = match vestige_hook::rules::RuleEngine::try_new(&compiled) {
                    Ok(e) => e,
                    Err(err) => {
                        return GuardEvalVerdict::deny(
                            "vestige-rule-gate",
                            "OP-RULES-CORRUPT",
                            Some("ASI01".to_string()),
                            err.to_string(),
                            elapsed_us(),
                        );
                    }
                };
                let candidate_paths = extract_request_candidate_paths(&req);
                let cwd_path = req.cwd.as_deref().map(Path::new);
                let payload_opt =
                    (!req.payload_json.is_empty()).then_some(req.payload_json.as_str());
                let mut violations = if candidate_paths.is_empty() {
                    engine.evaluate_tool_payload(
                        &req.tool_name,
                        req.file_path.as_deref(),
                        payload_opt,
                        req.command.as_deref(),
                        cwd_path,
                    )
                } else {
                    candidate_paths
                        .iter()
                        .map(|cp| {
                            engine.evaluate_tool_payload(
                                &req.tool_name,
                                Some(cp.as_str()),
                                payload_opt,
                                req.command.as_deref(),
                                cwd_path,
                            )
                        })
                        .find(|v| !v.is_empty())
                        .unwrap_or_default()
                };
                if violations.is_empty() {
                    violations = engine.evaluate_tool_order(
                        &req.tool_name,
                        req.command.as_deref(),
                        &req.completed_tools,
                    );
                }
                if let Some(hit) = violations.first() {
                    return GuardEvalVerdict::deny(
                        "vestige-compiled-rules",
                        "MEM-RULE",
                        Some("ASI01".to_string()),
                        format!(
                            "{} [rule={}, source={}]",
                            hit.summary, hit.rule_id, hit.source_memory_id
                        ),
                        elapsed_us(),
                    );
                }
            }

            let tool_lower = req.tool_name.to_ascii_lowercase();
            let is_edit_tool = is_write_tool(&tool_lower)
                || ["write", "edit", "replace", "patch"]
                    .iter()
                    .any(|k| tool_lower.contains(k));
            if is_edit_tool
                && !req.payload_json.is_empty()
                && let Ok(parsed_payload) = serde_json::from_str::<Value>(&req.payload_json)
                && let Some(obj) = parsed_payload.as_object()
            {
                let mut new_parts = Vec::new();
                let mut old_parts = Vec::new();
                let push_nonempty =
                    |src: &serde_json::Map<String, Value>, keys: &[&str], dst: &mut Vec<String>| {
                        for k in keys {
                            if let Some(s) = src
                                .get(*k)
                                .and_then(Value::as_str)
                                .filter(|s| !s.is_empty())
                            {
                                dst.push(s.to_string());
                            }
                        }
                    };
                push_nonempty(
                    obj,
                    &[
                        "new_string",
                        "new_text",
                        "content",
                        "Content",
                        "Replacement",
                        "CodeContent",
                        "ReplacementContent",
                        "patch",
                        "diff",
                        "input",
                    ],
                    &mut new_parts,
                );
                push_nonempty(
                    obj,
                    &["old_string", "old_text", "Target", "TargetContent"],
                    &mut old_parts,
                );
                for arr_key in ["Edits", "edits", "ReplacementChunks"] {
                    if let Some(items) = obj.get(arr_key).and_then(Value::as_array) {
                        for item_obj in items.iter().filter_map(Value::as_object) {
                            push_nonempty(
                                item_obj,
                                &[
                                    "Replacement",
                                    "ReplacementContent",
                                    "new_string",
                                    "new_text",
                                    "content",
                                    "Content",
                                ],
                                &mut new_parts,
                            );
                            push_nonempty(
                                item_obj,
                                &["Target", "TargetContent", "old_string", "old_text"],
                                &mut old_parts,
                            );
                        }
                    }
                }
                if !new_parts.is_empty() {
                    let new_joined = new_parts.join("\n");
                    let old_joined = (!old_parts.is_empty()).then(|| old_parts.join("\n"));
                    let cwd_norm = req
                        .cwd
                        .as_deref()
                        .map(|c| c.replace('\\', "/").trim_end_matches('/').to_string());
                    let mut all_ftags: Vec<(String, String)> = Vec::new();
                    for cp in extract_request_candidate_paths(&req) {
                        let clean = cp
                            .trim()
                            .replace('\\', "/")
                            .trim_start_matches("./")
                            .to_string();
                        all_ftags.push((clean.clone(), format!("file:{clean}")));
                        if let Some(ref root) = cwd_norm
                            && let Some((prefix, rest)) = clean.split_at_checked(root.len())
                            && prefix.eq_ignore_ascii_case(root)
                            && let Some(rel_part) = rest.strip_prefix('/')
                        {
                            all_ftags.push((clean.clone(), format!("file:{rel_part}")));
                        }
                    }
                    let use_daemon = dir.join(".serve.endpoint").is_file();
                    let offline_store = if use_daemon {
                        None
                    } else if dir.join("log").is_dir() {
                        match strata::store::StrataStore::open(&dir) {
                            Ok(s) => Some(s),
                            Err(err) => {
                                return GuardEvalVerdict::deny(
                                    "vestige-decision-why",
                                    "OP-REJECTED-ALT",
                                    Some("ASI01".to_string()),
                                    format!(
                                        "Failed to open Strata store for OP-REJECTED-ALT check ({}): {err}. Failing closed.",
                                        dir.display()
                                    ),
                                    elapsed_us(),
                                );
                            }
                        }
                    } else {
                        None
                    };
                    for (clean, ftag) in &all_ftags {
                        let candidates: Vec<(String, String)> = if use_daemon {
                            match query_daemon_tag_nodes_sync(&dir, ftag) {
                                Ok(nodes) => nodes,
                                Err(err) => {
                                    return GuardEvalVerdict::deny(
                                        "vestige-decision-why",
                                        "OP-REJECTED-ALT",
                                        Some("ASI01".to_string()),
                                        format!(
                                            "Daemon OP-REJECTED-ALT lookup failed for `{ftag}`: {err}. Failing closed."
                                        ),
                                        elapsed_us(),
                                    );
                                }
                            }
                        } else if let Some(ref store) = offline_store {
                            let now_ms = Utc::now().timestamp_millis();
                            store
                                .live_node_ids_with_tag(ftag)
                                .into_iter()
                                .filter_map(|id| store.get_node(&id))
                                .filter(|n| {
                                    n.is_live()
                                        && n.superseded_by.is_none()
                                        && n.valid_from_ms <= now_ms
                                        && now_ms <= n.valid_until_ms
                                })
                                .map(|n| (n.id, n.content))
                                .collect()
                        } else {
                            Vec::new()
                        };
                        for (node_id, content) in candidates {
                            if let Some(dw) =
                                vestige_core::codebase::DecisionWhy::parse_from_content(&content)
                                && let Some((tok, why)) = dw.check_counterfactual_violation(
                                    old_joined.as_deref(),
                                    &new_joined,
                                )
                            {
                                return GuardEvalVerdict::deny(
                                    "vestige-decision-why",
                                    "OP-REJECTED-ALT",
                                    Some("ASI01".to_string()),
                                    format!(
                                        "Edit to `{clean}` re-introduces rejected mechanism `{tok}` forbidden by active Decision-Why `{node_id}` (Invariant: {} | Why rejected: {why}). Obey the invariant or supersede `{node_id}` via `curate`.",
                                        dw.invariant
                                    ),
                                    elapsed_us(),
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    let mut verdict = active_seed_guard_provider().evaluate(&req);
    if verdict.latency_us == 0 {
        verdict.latency_us = elapsed_us();
    }
    verdict
}

#[cfg(test)]
mod registry_tests {
    use super::*;

    #[test]
    fn a_corrupt_store_registry_denies_calls_that_can_change_something()
    -> Result<(), Box<dyn std::error::Error>> {
        let home = tempfile::tempdir()?;
        std::fs::create_dir_all(home.path().join(".vestige"))?;
        std::fs::write(home.path().join(".vestige/stores.json"), "{not json")?;
        let call = |tool: &str, command: Option<&str>| GuardEvalRequest {
            tool_name: tool.to_string(),
            command: command.map(str::to_string),
            ..Default::default()
        };
        let gate = |req: &GuardEvalRequest| {
            extra_rule_dirs_for(req, try_discover_registered_store_dirs(home.path()))
        };
        for req in [
            call("Write", None),
            call("delete_file", None),
            call("Bash", Some("rm notes.txt")),
            call("Bash", None),
        ] {
            let Err(verdict) = gate(&req) else {
                return Err(format!("`{}` passed with a corrupt registry", req.tool_name).into());
            };
            assert_eq!(verdict.decision, GuardDecision::Deny);
            assert_eq!(verdict.rule_id.as_deref(), Some("OP-RULES-CORRUPT"));
        }
        for req in [
            call("Read", None),
            call("recall", None),
            call("Bash", Some("ls")),
        ] {
            assert!(gate(&req).is_ok(), "`{}` was blocked", req.tool_name);
        }
        Ok(())
    }
}
