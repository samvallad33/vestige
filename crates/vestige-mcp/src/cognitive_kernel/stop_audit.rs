use super::{
    BTreeSet, HashSet, ReflexPostVerdict, Storage, check_claim_against_memories, kernel_registry,
    labile_memory_ids, pole_summary_for_stop, verify_completion_claim, verify_post_generation,
};

/// Output Operator (`Stop` / `SubagentStop` Post-Generation Verification Gate).
pub fn audit_stop_output<S: std::hash::BuildHasher>(
    storage: &Storage,
    draft_answer: &str,
    held_ids: &HashSet<String, S>,
    edited_files: &[String],
    passed_gates: &[String],
    last_prompt: &str,
) -> Vec<String> {
    let mut reasons = Vec::new();
    if draft_answer.trim().is_empty() && edited_files.is_empty() {
        return reasons;
    }
    let retired: BTreeSet<String> = match storage.superseded_node_ids() {
        Ok(ids) => ids.into_iter().collect(),
        Err(err) => {
            reasons.push(format!(
                "Output Operator blocked [OP-STORAGE-DEGRADED]: failed to load superseded_node_ids ({err}); overruling audit incomplete."
            ));
            BTreeSet::new()
        }
    };

    let conflict_pairs = if edited_files.is_empty() {
        Vec::new()
    } else {
        super::hydrate::collect_active_conflict_holds_nonblocking(storage, &retired)
            .into_iter()
            .filter(|(held_id, partner_id)| {
                held_ids.contains(held_id)
                    || held_ids.contains(partner_id)
                    || [held_id.as_str(), partner_id.as_str()].iter().any(|id| {
                        let node = match storage.get_node(id) {
                            Ok(Some(n)) => n,
                            Ok(None) => return false,
                            Err(error) => {
                                tracing::debug!(%error, id, "stop audit skipping unreadable conflict pole");
                                return false;
                            }
                        };
                        node.tags.iter().any(|t| {
                            t.strip_prefix("file:").is_some_and(|fp| {
                                edited_files
                                    .iter()
                                    .any(|ef| ef.ends_with(fp) || fp.ends_with(ef.as_str()))
                            })
                        })
                    })
            })
            .collect()
    };
    for (held_id, partner_id) in conflict_pairs {
        let (concern_a, scope_a) = pole_summary_for_stop(
            storage,
            &held_id,
            "unverified challenger slot mutation",
            "challenger scope",
            false,
        );
        let (concern_b, scope_b) = pole_summary_for_stop(
            storage,
            &partner_id,
            "existing authoritative slot invariant",
            "authoritative scope",
            true,
        );
        let stance =
            vestige_core::focusing::untangle_conflict(&vestige_core::focusing::CornellTangle {
                pole_a_handle: held_id.clone(),
                protective_concern_a: concern_a,
                scope_a,
                pole_b_handle: partner_id.clone(),
                protective_concern_b: concern_b,
                scope_b,
            });
        reasons.push(format!(
            "Output Operator blocked [FOCUSING-TANGLE]: active HoldConflict between {held_id} and {partner_id} remains untangled ({}; {}; {} [preserved: {}]). Resolve via fossilize(content='Resolved HoldConflict between {held_id} and {partner_id}: <reason>', closes=['{held_id}'], tags=['conflict-resolution']) before stopping.",
            stance.synthesis_statement,
            stance.disidentified_a,
            stance.disidentified_b,
            stance.preserved_handles.join(", ")
        ));
    }

    if draft_answer.trim().is_empty() {
        return reasons;
    }

    let mut overruled = retired;
    overruled.extend(labile_memory_ids(storage));

    let _ = (last_prompt, held_ids); // SILENT-OK: intentionally unused parameters after removing O(H) scan

    let contains_token_bounded = |haystack: &str, needle: &str| -> bool {
        if needle.is_empty() {
            return false;
        }
        let is_handle_byte = |b: u8| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-');
        let h_bytes = haystack.as_bytes();
        let n_len = needle.len();
        for (idx, _) in haystack.match_indices(needle) {
            let left_ok = idx == 0 || !h_bytes.get(idx - 1).copied().is_some_and(is_handle_byte);
            let right_ok = !h_bytes
                .get(idx + n_len)
                .copied()
                .is_some_and(is_handle_byte);
            if left_ok && right_ok {
                return true;
            }
        }
        false
    };

    match verify_post_generation(draft_answer, false, &overruled) {
        ReflexPostVerdict::Valid | ReflexPostVerdict::FalseAbstentionRejected => {}
        ReflexPostVerdict::OverruledCitationRejected(id) => {
            if contains_token_bounded(draft_answer, &id) {
                let low_draft = draft_answer.to_ascii_lowercase();
                let low_id = id.to_ascii_lowercase();
                let marked_outdated = low_draft.match_indices(&low_id).all(|(pos, _)| {
                    let start = low_draft.floor_char_boundary(pos.saturating_sub(48));
                    let end = low_draft.ceil_char_boundary((pos + low_id.len() + 72).min(low_draft.len()));
                    let window = low_draft.get(start..end).unwrap_or("");
                    [
                        "replaced",
                        "superseded",
                        "outdated",
                        "obsolete",
                        "no longer valid",
                        "deprecated",
                        "retired",
                        "overruled",
                        "stale",
                        "invalidated",
                    ]
                    .iter()
                    .any(|kw| window.contains(kw))
                });
                if !marked_outdated {
                    reasons.push(format!(
                        "Output Operator blocked: cited overruled/labile memory {id} as active truth."
                    ));
                }
            }
        }
    }

    let prose_only = vestige_hook::rules::automaton::extract_prose_segments(draft_answer, false);
    // Spans are paired per line. A line with a stray backtick is read whole, so one backtick
    // cannot hide a claim from this check.
    let no_inline_code = prose_only
        .lines()
        .map(|line| {
            if line.matches('`').count() % 2 == 0 {
                line.split('`').step_by(2).collect::<String>()
            } else {
                line.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    let low = no_inline_code.to_ascii_lowercase();
    let has_affirmative_pass_claim = |text: &str, phrase: &str| -> bool {
        for (pos, _) in text.match_indices(phrase) {
            let window_start = text.floor_char_boundary(pos.saturating_sub(36));
            let prefix = text.get(window_start..pos).unwrap_or("");
            let clause = prefix
                .rsplit(['.', '!', '?', ';', '\n', ','])
                .next()
                .unwrap_or(prefix);
            let negated = [
                "not ", "n't ", "no ", "never ", "without ", "whether ", "if ", "check ",
                "checked ", "verify ", "until ", "before ",
            ]
            .iter()
            .any(|neg| clause.contains(neg));
            if !negated {
                return true;
            }
        }
        false
    };
    let claims_verified_pass = [
        "all tests pass",
        "tests passed",
        "tests pass now",
        "tests are green",
        "suite is green",
        "pytest succeeded",
        "cargo test passed",
        "clippy clean",
        "0 warnings",
        "verified passing",
    ]
    .iter()
    .any(|p| has_affirmative_pass_claim(&low, p));
    if !edited_files.is_empty()
        && claims_verified_pass
        && passed_gates.is_empty()
        && let Err(code) = verify_completion_claim("tests completed and fixed", None)
    {
        reasons.push(format!(
            "Output Operator blocked ([OP-STALE-GREEN] / {code}): claimed passing tests after editing [{}] with zero post-edit passing witness gates this turn.",
            edited_files.join(", ")
        ));
    }

    let mut forbid_phrases = Vec::new();
    let mut sorted_held: Vec<&String> = held_ids.iter().collect();
    sorted_held.sort_unstable();
    for id in sorted_held {
        match storage.get_node(id) {
            Ok(Some(node)) => {
                for tag in &node.tags {
                    if let Some(phrase) = tag.strip_prefix("forbid:")
                        && !phrase.trim().is_empty()
                    {
                        forbid_phrases.push((node.id.clone(), phrase.trim().to_string()));
                    }
                }
            }
            Ok(None) => {}
            Err(err) => {
                reasons.push(format!(
                    "Output Operator blocked [OP-STORAGE-DEGRADED]: failed to load forbid-rule memory {id} ({err})."
                ));
            }
        }
    }
    if !forbid_phrases.is_empty() {
        let verdict = check_claim_against_memories(draft_answer, &[], &forbid_phrases);
        if verdict.verdict == vestige_hook::passport::GuardVerdictKind::Contradicted {
            let prefix = verdict
                .receipt_blake3
                .get(..16)
                .unwrap_or(&verdict.receipt_blake3);
            reasons.push(format!(
                "Output Operator blocked: output violated pinned forbid rule(s) [{}] (receipt {prefix}).",
                verdict.cited_memories.join(", "),
            ));
        }
    }

    reasons
}

/// Prospective Memory Live Push Queue (bridging Autopilot timer -> Reflex hooks).
pub fn push_due_intentions(storage: &Storage, due_items: &[(String, String)]) {
    if due_items.is_empty() {
        return;
    }
    let dir = storage.data_dir().to_path_buf();
    let mut reg = match kernel_registry().lock() {
        Ok(guard) => guard,
        Err(err) => {
            tracing::warn!(error = %err, "context_intention_lines: kernel registry mutex poisoned");
            err.into_inner()
        }
    };
    let k = reg.entry(dir).or_default();
    for (id, summary) in due_items {
        if k.announced_due.insert(id.clone()) {
            k.due_intentions.push((id.clone(), summary.clone()));
        }
    }
}

/// Drain pending due intentions on the very next `UserPromptSubmit` or `PreToolUse` hook firing.
pub fn drain_due_intention_lines(storage: &Storage) -> Vec<String> {
    let mut reg = match kernel_registry().lock() {
        Ok(guard) => guard,
        Err(err) => {
            tracing::warn!(error = %err, "context_intention_lines: kernel registry mutex poisoned");
            err.into_inner()
        }
    };
    let Some(k) = reg.get_mut(storage.data_dir()) else {
        return Vec::new();
    };
    std::mem::take(&mut k.due_intentions)
        .into_iter()
        .take(4)
        .map(|(id, summary)| format!("Prospective Trigger due ({id}): {summary}"))
        .collect()
}

/// Synchronously evaluate active context-triggered intentions on `UserPromptSubmit` / `PreToolUse`.
pub fn context_intention_lines(
    storage: &Storage,
    cwd: &str,
    prompt: &str,
    file: &str,
    tool: &str,
) -> Vec<String> {
    if !crate::strata_memory::is_strata_backend(storage) {
        return Vec::new();
    }
    let intentions = match storage.get_active_intentions() {
        Ok(list) => list,
        Err(err) => {
            tracing::debug!(error = %err, "context_intention_lines: get_active_intentions failed");
            return Vec::new();
        }
    };
    let now = chrono::Utc::now();
    let active_files = if file.trim().is_empty() {
        Vec::new()
    } else {
        vec![file.trim().to_string()]
    };
    let recent_events = if tool.trim().is_empty() {
        Vec::new()
    } else {
        vec![tool.trim().to_string()]
    };
    let context = vestige_core::neuroscience::prospective_memory::Context {
        timestamp: now,
        project_path: (!cwd.trim().is_empty()).then(|| cwd.trim().to_string()),
        active_files,
        recent_events: recent_events.clone(),
        conversation_context: (!prompt.trim().is_empty()).then(|| prompt.trim().to_string()),
        ..Default::default()
    };
    let mut reg = match kernel_registry().lock() {
        Ok(guard) => guard,
        Err(err) => {
            tracing::warn!(error = %err, "context_intention_lines: kernel registry mutex poisoned");
            err.into_inner()
        }
    };
    let k = reg.entry(storage.data_dir().to_path_buf()).or_default();
    let mut out = Vec::new();
    for intention in intentions {
        if intention.snoozed_until.is_some_and(|until| until > now)
            || intention.trigger_type != "context"
        {
            continue;
        }
        let trigger = match crate::tools::intention_unified::stored_prospective_trigger(&intention)
        {
            Ok(Some(t)) => t,
            Ok(None) => continue,
            Err(err) => {
                tracing::debug!(error = %err, id = %intention.id, "context_intention_lines: trigger parse skipped");
                continue;
            }
        };
        if trigger.is_triggered(&context, &recent_events)
            && k.announced_due.insert(format!("ctx:{}", intention.id))
        {
            let summary: String = intention.content.chars().take(160).collect();
            out.push(format!(
                "Prospective Context Trigger ({}): {summary}",
                intention.id
            ));
            if out.len() >= 3 {
                break;
            }
        }
    }
    out
}
