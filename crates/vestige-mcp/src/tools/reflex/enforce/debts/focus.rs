use super::*;

#[allow(clippy::too_many_arguments, reason = "internal Stop closure evaluator")]
pub(super) fn evaluate_stop_closure_gates(
    g: &mut Global,
    inp: &Input,
    storage: &Arc<Storage>,
    waivers: &[vestige_hook::rules::waivers::WaiverEntry],
    edited: &[String],
    held: &HashSet<String>,
    gates: &mut Vec<String>,
    reasons: &mut Vec<String>,
) {
    let cur_agent = inp.agent.trim();
    let (stale_green, contract_drifts, turn_started_ms) = {
        let s = g.session(&inp.session);
        if !cur_agent.is_empty() {
            s.ledger
                .active_file_leases
                .retain(|_, (owner, _)| owner != cur_agent);
        }
        let stale = if !s.ledger.last_green_code_hash.is_empty()
            && !inp.cwd.trim().is_empty()
            && let Some(root) = find_git_root_for(&inp.cwd)
            && let Some(digests) =
                super::super::super::receipt_hash::compute_workspace_digests(Path::new(&root))
        {
            digests.semantic_code_hash != s.ledger.last_green_code_hash
                || digests.test_tree_hash != s.ledger.last_green_test_hash
        } else {
            false
        };
        if stale {
            s.ledger.gates.clear();
            s.ledger.last_executed_tests = 0;
            s.ledger.last_green_code_hash.clear();
            s.ledger.last_green_test_hash.clear();
        }
        (
            stale,
            s.ledger.contract_drift_files.clone(),
            s.ledger.turn_started_ms,
        )
    };
    if stale_green {
        gates.clear();
    }
    if !inp.no_enforce && !contract_drifts.is_empty() {
        let joined = contract_drifts.join(", ");
        let wid = vestige_hook::rules::waivers::short_waiver_id("contract", &joined);
        if !vestige_hook::rules::waivers::is_waived(waivers, &[&wid, "contract-drift"]) {
            reasons.push(format!(
                "Turn blocked [OP-CONTRACT-DRIFT]: modified public/schema contract surface ({joined}) without a passing test run or superseding remember(...) receipt [waive:{wid}]. Run the relevant tests or record the contract change with `supersedes`."
            ));
        }
    }
    if !inp.no_enforce
        && !edited.is_empty()
        && let Ok(inv) =
            crate::cognitive_kernel::build_focusing_inventory(storage.as_ref(), None, 5)
        && let Some(queue) = inv
            .pointer("/expSummary/deepeningQueue")
            .and_then(Value::as_array)
    {
        let edited_set: HashSet<String> = edited.iter().cloned().collect();
        let mut risk_handles: Vec<String> = Vec::new();
        for item in queue {
            if !item
                .get("prematureClosureRisk")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            {
                continue;
            }
            let Some(handle) = item.get("handle").and_then(Value::as_str) else {
                continue;
            };
            if let Ok(Some(node)) = storage.get_node(handle) {
                let is_pre_turn_risk = (turn_started_ms == 0
                    || node.created_at.timestamp_millis() < turn_started_ms)
                    && node.tags.iter().any(|t| {
                        (t.starts_with("fail-")
                            && !matches!(
                                t.as_str(),
                                "fail-loud"
                                    | "fail-closed"
                                    | "fail-safe"
                                    | "fail-fast"
                                    | "fail-open"
                            ))
                            || matches!(
                                t.as_str(),
                                "failure"
                                    | "error"
                                    | "bug"
                                    | "incident"
                                    | "postmortem"
                                    | "tangle"
                                    | "regression"
                                    | "focus-risk"
                            )
                    });
                let touches_edited = node.tags.iter().any(|t| {
                    t.strip_prefix("file:")
                        .is_some_and(|p| edited_set.contains(p))
                });
                if is_pre_turn_risk && touches_edited && !held.iter().any(|h| h == handle) {
                    risk_handles.push(handle.to_string());
                }
            }
        }
        if !risk_handles.is_empty() {
            let joined = risk_handles.join(", ");
            let wid = vestige_hook::rules::waivers::short_waiver_id("focus", &joined);
            if !vestige_hook::rules::waivers::is_waived(waivers, &[&wid, "focus-closure"]) {
                reasons.push(format!(
                    "Turn blocked [OP-FOCUS-CLOSURE]: edited files have unresolved premature-closure focusing risks ({joined}) [waive:{wid}]. Call `recall` on each handle or resolve the underlying tangle before stopping."
                ));
            }
        }
    }
}

pub(super) fn evaluate_quarantined_subagents(
    g: &mut Global,
    inp: &Input,
    storage: &Arc<Storage>,
    reasons: &mut Vec<String>,
) {
    let retired_ids = match storage.superseded_node_ids() {
        Ok(ids) => ids,
        Err(err) => {
            reasons.push(format!(
                "Turn blocked [OP-STORAGE-ERR]: failed to load superseded_node_ids ({err}); refusing to clear quarantined subagent check fail-open."
            ));
            HashSet::new()
        }
    };
    let s = g.session(&inp.session);
    if !s.ledger.quarantined_subagent_ids.is_empty() {
        s.ledger.quarantined_subagent_ids.retain(|qid| {
            if !is_memory_id(qid) {
                return true;
            }
            let retired_or_suppressed = retired_ids.contains(qid)
                || crate::strata_memory::read_store(storage.as_ref(), |st| {
                    st.node_record(qid)
                        .is_some_and(|rec| !rec.is_live() || rec.superseded_by.is_some())
                })
                .unwrap_or(false)
                || storage
                    .get_node(qid)
                    .ok() // SILENT-OK: read error keeps quarantine check fail-closed below
                    .flatten()
                    .is_some_and(|n| n.suppression_count > 0 || !n.is_currently_valid());
            if retired_or_suppressed {
                return false;
            }
            !storage
                .get_connections_for_memory(qid)
                .unwrap_or_default() // SILENT-OK: empty edges keeps quarantined id blocked fail-closed
                .iter()
                .any(|e| {
                    (e.source_id == *qid && e.link_type == "closed_by")
                        || (e.target_id == *qid
                            && matches!(e.link_type.as_str(), "closes" | "supersedes"))
                })
        });
        if s.ledger.quarantined_subagent_ids.is_empty() {
            s.ledger.quarantined_subagent_error = None;
        }
    }
    if let Some(quarantine_err) = s.ledger.quarantined_subagent_error.clone() {
        reasons.push(quarantine_err);
    }
}
