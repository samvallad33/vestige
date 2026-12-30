//! Proactive Vestige Reflex injection at `UserPromptSubmit` and `PreInvocation`.
//!
//! Before the agent makes its first tool call, resolves file paths and exact handles named
//! in the user's prompt against Strata and injects active Decision-Why invariants, rejected
//! alternatives, and recent failures labeled `Vestige Reflex:`.

use super::*;

const MAX_PROACTIVE_LINES: usize = 3;
const MAX_REJECTED_SHOWN: usize = 3;
const MAX_INVARIANT_CHARS: usize = 220;
const MAX_REJECTED_CHARS: usize = 140;
const MAX_SNIPPET_CHARS: usize = 220;
const RECENT_FAILURE_DAYS: i64 = 14;

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub(in crate::tools::reflex) struct ProactiveInjection {
    pub handle: String,
    pub memory_id: String,
    pub kind: String,
    pub invariant: String,
    pub rejected_alternatives: Vec<String>,
    pub summary: String,
}

impl ProactiveInjection {
    pub(in crate::tools::reflex) fn to_json(&self) -> Value {
        json!({
            "handle": self.handle,
            "memoryId": self.memory_id,
            "kind": self.kind,
            "invariant": self.invariant,
            "rejectedAlternatives": self.rejected_alternatives,
            "summary": self.summary,
        })
    }
}

pub(in crate::tools::reflex) fn compact_trim(raw: &str, max_chars: usize) -> String {
    let single = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut chars = single.chars();
    let head: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{head}...")
    } else {
        head
    }
}

fn is_direct_handle(raw: &str) -> bool {
    is_memory_id(raw)
        || raw.starts_with("op-receipt-")
        || raw.starts_with("op-rule-")
        || raw.starts_with("eff-")
}

fn classify_node(
    node: &vestige_core::KnowledgeNode,
    display_handle: &str,
    direct_handle: bool,
    now_ts: i64,
) -> Option<(u8, ProactiveInjection)> {
    if let Some(dw) = vestige_core::codebase::DecisionWhy::parse_from_content(&node.content) {
        let invariant = if dw.invariant.trim().is_empty() {
            compact_trim(&dw.root_cause, MAX_INVARIANT_CHARS)
        } else {
            compact_trim(&dw.invariant, MAX_INVARIANT_CHARS)
        };
        let label = if dw.invariant.trim().is_empty() {
            "Root cause"
        } else {
            "Invariant"
        };
        let rejected_alternatives: Vec<String> = dw
            .rejected_alternatives
            .iter()
            .take(MAX_REJECTED_SHOWN)
            .map(|ra| {
                let alt = compact_trim(&ra.alternative, 60);
                let why = compact_trim(&ra.why_rejected, MAX_REJECTED_CHARS);
                if why.is_empty() {
                    alt
                } else {
                    format!("{alt}: {why}")
                }
            })
            .collect();
        let mut summary = format!(
            "Vestige Reflex: [{display_handle}] ({}) {label}: {invariant}",
            node.id
        );
        if !rejected_alternatives.is_empty() {
            let _ = write!(summary, " Rejected: {}.", rejected_alternatives.join("; ")); // SILENT-OK: fmt::Write for String is infallible
        }
        return Some((
            1,
            ProactiveInjection {
                handle: display_handle.to_string(),
                memory_id: node.id.clone(),
                kind: "decision_why".to_string(),
                invariant,
                rejected_alternatives,
                summary,
            },
        ));
    }

    let is_failure = node.tags.iter().any(|t| t == "reflex-failure");
    if is_failure {
        let age_ok =
            now_ts.saturating_sub(node.created_at.timestamp()) <= RECENT_FAILURE_DAYS * 86_400;
        if age_ok {
            let snippet = compact_trim(&node.content, MAX_SNIPPET_CHARS);
            let summary = format!(
                "Vestige Reflex: [{display_handle}] ({}) Recent failure: {snippet}",
                node.id
            );
            return Some((
                1,
                ProactiveInjection {
                    handle: display_handle.to_string(),
                    memory_id: node.id.clone(),
                    kind: "recent_failure".to_string(),
                    invariant: String::new(),
                    rejected_alternatives: Vec::new(),
                    summary,
                },
            ));
        }
        return None;
    }

    let is_standing_authority = node.node_type == "rule"
        || node
            .tags
            .iter()
            .any(|t| matches!(t.as_str(), "owner-directive" | "pinned"));
    let is_lesson = node
        .tags
        .iter()
        .any(|t| matches!(t.as_str(), "operator-stop" | "lesson" | "correction"));
    if direct_handle || is_standing_authority || is_lesson {
        let snippet = compact_trim(&node.content, MAX_SNIPPET_CHARS);
        let kind = if is_standing_authority {
            "rule"
        } else if direct_handle {
            "handle"
        } else {
            "lesson"
        };
        let prio = if is_standing_authority { 0 } else { 2 };
        let summary = format!("Vestige Reflex: [{display_handle}] ({}) {snippet}", node.id);
        return Some((
            prio,
            ProactiveInjection {
                handle: display_handle.to_string(),
                memory_id: node.id.clone(),
                kind: kind.to_string(),
                invariant: String::new(),
                rejected_alternatives: Vec::new(),
                summary,
            },
        ));
    }
    None
}

#[allow(
    clippy::too_many_arguments,
    reason = "shared per-store proactive collector keeps multi-store fan-out allocation-free"
)]
fn collect_proactive_from_store(
    storage: &Storage,
    handles: &[String],
    held: &HashSet<String>,
    cwd: &str,
    now_ts: i64,
    seen_ids: &mut HashSet<String>,
    candidates: &mut Vec<(u8, ProactiveInjection)>,
    resolved_handles: &mut Vec<String>,
) {
    let retired = storage.superseded_node_ids().unwrap_or_default(); // SILENT-OK: on error old lessons stay in force, which is stricter
    for raw in handles {
        if is_direct_handle(raw) {
            let resolution = storage.resolve_handle(raw);
            for id in resolution.ids {
                if retired.contains(&id) || held.contains(&id) || !seen_ids.insert(id.clone()) {
                    continue;
                }
                let Ok(Some(node)) = storage.get_node(&id) else {
                    continue;
                };
                if node.suppression_count > 0 || !node.is_currently_valid() {
                    continue;
                }
                if let Some(entry) = classify_node(&node, raw, true, now_ts) {
                    push_unique(resolved_handles, raw);
                    candidates.push(entry);
                }
            }
            continue;
        }

        let raw_path = raw.strip_prefix("file:").unwrap_or(raw);
        let file_cwd = target_repo_cwd(raw_path, cwd);
        let norm = normalize_repo_path(raw_path, &file_cwd);
        let repo = RepoScope::new(&file_cwd);
        let mut lookups = Vec::new();
        if raw.starts_with("symbol:") || raw.starts_with("commit:") {
            push_unique(&mut lookups, raw);
        } else if !norm.is_empty() {
            for anchor in anchor_paths(&norm) {
                push_unique(&mut lookups, &format!("file:{anchor}"));
            }
            if raw.starts_with("file:") {
                push_unique(&mut lookups, raw);
            }
        }
        for lookup in lookups {
            let resolution = storage.resolve_handle(&lookup);
            for id in resolution.ids {
                if retired.contains(&id) || held.contains(&id) || !seen_ids.insert(id.clone()) {
                    continue;
                }
                let Ok(Some(node)) = storage.get_node(&id) else {
                    continue;
                };
                if node.suppression_count > 0
                    || !node.is_currently_valid()
                    || !repo.matches(&node.tags)
                {
                    continue;
                }
                if let Some(entry) = classify_node(&node, &lookup, false, now_ts) {
                    push_unique(resolved_handles, &lookup);
                    candidates.push(entry);
                }
            }
        }
    }
}

pub(super) fn proactive_handle_lines(
    g: &mut Global,
    inp: &Input,
    storage: &Arc<Storage>,
) -> Vec<String> {
    let handles = prompt_handles(&inp.prompt);
    let held = held_ids(g, &inp.session, &inp.agent);
    let now_ts = Utc::now().timestamp();
    let mut seen_ids = HashSet::new();
    let mut candidates: Vec<(u8, ProactiveInjection)> = Vec::new();
    let mut resolved_handles: Vec<String> = Vec::new();

    if !handles.is_empty() {
        collect_proactive_from_store(
            storage.as_ref(),
            &handles,
            &held,
            &inp.cwd,
            now_ts,
            &mut seen_ids,
            &mut candidates,
            &mut resolved_handles,
        );
        for extra_dir in crate::store_registry::list_registered_store_dirs(storage.data_dir()) {
            if let Ok(extra_store) = crate::strata_memory::open_cached(&extra_dir) {
                collect_proactive_from_store(
                    extra_store.as_ref(),
                    &handles,
                    &held,
                    &inp.cwd,
                    now_ts,
                    &mut seen_ids,
                    &mut candidates,
                    &mut resolved_handles,
                );
            }
        }
    }

    // Standing owner/hardware constraints: fire even when the prompt names no `file:` handle,
    // scoped to the active git root while preserving global directives without a `git-root:` tag.
    let active_git_root = find_git_root_for(&inp.cwd);
    let retired = match storage.superseded_node_ids() {
        Ok(set) => set,
        Err(err) => {
            tracing::warn!(error = %err, "proactive standing lookup failed loading superseded ids");
            HashSet::new()
        }
    };
    for standing_tag in ["owner-directive", "pinned"] {
        for id in storage.resolve_handle(standing_tag).ids {
            if retired.contains(&id) || held.contains(&id) || !seen_ids.insert(id.clone()) {
                continue;
            }
            let Ok(Some(node)) = storage.get_node(&id) else {
                continue;
            };
            if node.suppression_count > 0 || !node.is_currently_valid() {
                continue;
            }
            if let Some(ref root) = active_git_root {
                let mut has_git_root_tag = false;
                let mut matches_root = false;
                for tag in &node.tags {
                    if let Some(tr) = tag.strip_prefix("git-root:") {
                        has_git_root_tag = true;
                        let norm_tr = tr.replace('\\', "/");
                        if norm_tr
                            .trim_end_matches('/')
                            .eq_ignore_ascii_case(root.trim_end_matches('/'))
                        {
                            matches_root = true;
                            break;
                        }
                    }
                }
                if has_git_root_tag && !matches_root {
                    continue;
                }
            }
            if let Some(entry) = classify_node(&node, standing_tag, false, now_ts) {
                candidates.push(entry);
            }
        }
    }

    // Proactive RSB surface: inject top RSB-boosted causes even without a `file:` handle.
    let mut rsb_receipts = match storage.salience_receipts() {
        Ok(v) => v,
        Err(err) => {
            tracing::warn!(error = %err, "proactive RSB lookup failed loading salience receipts");
            Vec::new()
        }
    };
    rsb_receipts.sort_by_key(|r| {
        std::cmp::Reverse(r.get("timestamp_ms").and_then(Value::as_i64).unwrap_or(0))
    });
    for r in &rsb_receipts {
        let (Some(new_q), Some(old_q)) = (
            r.get("new_stability_q").and_then(Value::as_i64),
            r.get("old_stability_q").and_then(Value::as_i64),
        ) else {
            continue;
        };
        if new_q <= old_q {
            continue;
        }
        let Some(id) = r.get("memory_id").and_then(Value::as_str) else {
            continue;
        };
        if retired.contains(id) || held.contains(id) || !seen_ids.insert(id.to_string()) {
            continue;
        }
        let Ok(Some(node)) = storage.get_node(id) else {
            continue;
        };
        if node.suppression_count > 0 || !node.is_currently_valid() {
            continue;
        }
        let snippet = compact_trim(&node.content, MAX_SNIPPET_CHARS);
        let reason = compact_trim(r.get("reason").and_then(Value::as_str).unwrap_or(""), 120);
        candidates.push((
            0,
            ProactiveInjection {
                handle: "rsb-cause".to_string(),
                memory_id: node.id.clone(),
                kind: "rsb_boosted".to_string(),
                invariant: snippet.clone(),
                rejected_alternatives: Vec::new(),
                summary: format!(
                    "Vestige Reflex [RSB] ({}): {snippet} (boosted: {reason})",
                    node.id
                ),
            },
        ));
    }

    candidates.sort_by_key(|(prio, _)| *prio);
    candidates.truncate(MAX_PROACTIVE_LINES);
    if candidates.is_empty() {
        return Vec::new();
    }

    let s = g.session(&inp.session);
    let turn = s.turn;
    let mut lines = Vec::with_capacity(candidates.len());
    let mut records = Vec::with_capacity(candidates.len());
    for h in resolved_handles {
        push_unique(&mut s.ledger.handles_told, &h);
    }
    let mut matched_ids = Vec::with_capacity(candidates.len());
    for (_, rec) in candidates {
        s.context(&inp.agent)
            .hold(&rec.memory_id, turn, "reflex", None);
        matched_ids.push(rec.memory_id.clone());
        lines.push(rec.summary.clone());
        records.push(rec);
    }
    s.ledger.last_proactive_injections.extend(records);
    lines.extend(rsb_receipt_lines_from(&rsb_receipts, &matched_ids, 2));
    lines
}

pub(super) fn rsb_receipt_lines(
    storage: &Storage,
    memory_ids: &[String],
    max_lines: usize,
) -> Vec<String> {
    if memory_ids.is_empty() || max_lines == 0 {
        return Vec::new();
    }
    let receipts = match storage.salience_receipts() {
        Ok(v) => v,
        Err(err) => {
            tracing::warn!(error = %err, "rsb_receipt_lines failed loading salience receipts");
            return Vec::new();
        }
    };
    rsb_receipt_lines_from(&receipts, memory_ids, max_lines)
}

fn rsb_receipt_lines_from(
    receipts: &[Value],
    memory_ids: &[String],
    max_lines: usize,
) -> Vec<String> {
    if memory_ids.is_empty() || max_lines == 0 {
        return Vec::new();
    }
    let id_set: HashSet<&str> = memory_ids.iter().map(String::as_str).collect();
    let mut matching: Vec<&Value> = receipts
        .iter()
        .filter(|r| {
            r.get("memory_id")
                .and_then(Value::as_str)
                .is_some_and(|id| id_set.contains(id))
                || r.get("trigger_id")
                    .and_then(Value::as_str)
                    .is_some_and(|id| id_set.contains(id))
        })
        .collect();
    matching.sort_by_key(|r| {
        std::cmp::Reverse(r.get("timestamp_ms").and_then(Value::as_i64).unwrap_or(0))
    });
    let mut seen_receipts = HashSet::new();
    let mut lines = Vec::new();
    for r in matching {
        let rid = r.get("receipt_id").and_then(Value::as_str).unwrap_or("");
        if !rid.is_empty() && !seen_receipts.insert(rid.to_string()) {
            continue;
        }
        let mem_id = r.get("memory_id").and_then(Value::as_str).unwrap_or("?");
        let trig = r.get("trigger_id").and_then(Value::as_str).unwrap_or("?");
        let new_q = r.get("new_stability_q").and_then(Value::as_i64);
        let old_q = r.get("old_stability_q").and_then(Value::as_i64);
        let dir = if new_q > old_q { "raise" } else { "lower" };
        let reason = compact_trim(r.get("reason").and_then(Value::as_str).unwrap_or(""), 120);
        lines.push(format!(
            "Vestige RSB: {dir} {mem_id} (via {trig}): {reason}"
        ));
        if lines.len() >= max_lines {
            break;
        }
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_store() -> Result<(tempfile::TempDir, Global, Arc<Storage>), Box<dyn std::error::Error>> {
        let td = tempfile::tempdir()?;
        let store_dir = td.path().join("store");
        let storage = crate::strata_memory::open(&store_dir)?;
        let g = Global {
            dir: store_dir.join("reflex"),
            p: Persisted::default(),
            sessions: HashMap::new(),
            in_flight: Vec::new(),
            dirty: false,
            last_persist: 0,
            last_heartbeat: 0,
            bg_running: false,
        };
        Ok((td, g, storage))
    }

    #[test]
    fn prompt_with_windows_path_injects_decision_why_and_failure()
    -> Result<(), Box<dyn std::error::Error>> {
        let (_td, mut g, storage) = mk_store()?;
        let dw_node = storage.ingest(vestige_core::IngestInput {
            node_type: "decision".into(),
            content: "Keep explicit #[path] attributes on mesh submodules.\n\n[DECISION-WHY]\nRoot Cause: store.rs loads mesh via #[path = \"mesh.rs\"].\nInvariant: Keep explicit #[path = \"mesh/<name>.rs\"] attributes in mesh.rs.\nRejected Alternatives:\n- `mod fold;` => REJECTED: Resolves in store/ and triggers duplicate_mod.\nVerification: strata clippy passed.".into(),
            tags: vec!["file:crates/strata/src/store/mesh.rs".into(), "has:decision-why".into()],
            ..vestige_core::IngestInput::default()
        })?;
        let fail_node = storage.ingest(vestige_core::IngestInput {
            node_type: "event".into(),
            content: "TOOL FAILURE: clippy failed with duplicate_mod on store/types.rs".into(),
            tags: vec![
                "file:crates/strata/src/store/mesh.rs".into(),
                "reflex-failure".into(),
            ],
            ..vestige_core::IngestInput::default()
        })?;
        let suppressed_node = storage.ingest(vestige_core::IngestInput {
            node_type: "decision".into(),
            content: "Old decision.\n\n[DECISION-WHY]\nRoot Cause: stale.\nInvariant: should not appear.\nRejected Alternatives:\n- `old_bad` => REJECTED: retired.".into(),
            tags: vec!["file:crates/strata/src/store/mesh.rs".into(), "has:decision-why".into()],
            ..vestige_core::IngestInput::default()
        })?;
        storage.suppress_memory(&suppressed_node.id)?;

        let inp = Input {
            action: String::new(),
            event: "UserPromptSubmit".into(),
            session: "s-proactive".into(),
            host: "antigravity".into(),
            tool: String::new(),
            call: String::new(),
            agent: String::new(),
            command: String::new(),
            source: String::new(),
            format: String::new(),
            since: String::new(),
            error: String::new(),
            exit_code: None,
            interrupt: false,
            file: String::new(),
            cwd: r"C:\repo".into(),
            summary: String::new(),
            trigger: String::new(),
            stdout: String::new(),
            stderr: String::new(),
            error_raw: String::new(),
            background: false,
            prompt:
                r"Clean up C:\repo\crates\strata\src\store\mesh.rs by removing #[path] attributes."
                    .into(),
            last_assistant_message: String::new(),
            stop_hook_active: false,
            tool_input: Value::Null,
            tool_response: Value::Null,
            tool_calls: Value::Null,
            from_model: String::new(),
            to_model: String::new(),
            worktree_path: String::new(),
            open_intentions: Value::Null,
            no_enforce: false,
            completed_tools: Vec::new(),
            command_unreadable: false,
            strict_workflow_override: None,
            synthetic_probe: false,
        };

        let lines = proactive_handle_lines(&mut g, &inp, &storage);
        assert_eq!(lines.len(), 2, "got lines: {lines:?}");
        let line0 = lines.first().map_or("", String::as_str);
        let line1 = lines.get(1).map_or("", String::as_str);
        assert!(line0.starts_with("Vestige Reflex:"));
        assert!(line0.contains(&dw_node.id));
        assert!(line0.contains("Keep explicit #[path = \"mesh/<name>.rs\"]"));
        assert!(line0.contains("mod fold;"));
        assert!(line1.contains(&fail_node.id));
        assert!(line1.contains("duplicate_mod"));
        assert!(lines.iter().all(|l| !l.contains(&suppressed_node.id)));

        let saved = &g.session("s-proactive").ledger.last_proactive_injections;
        assert_eq!(saved.len(), 2);
        assert_eq!(saved.first().map(|s| s.kind.as_str()), Some("decision_why"));
        assert_eq!(
            saved.get(1).map(|s| s.kind.as_str()),
            Some("recent_failure")
        );
        Ok(())
    }
}
