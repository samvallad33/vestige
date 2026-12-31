use super::{
    BTreeMap, BTreeSet, BlastRadiusReport, Cow, LabileRecord, Path, PathBuf, PoisonError,
    ReconsolidationGate, StaleAnchorAlert, Storage, correction_ripple_targets,
    has_episode_failure_tag, kernel_registry, labile_memory_ids, ochiai_failure_spectrum,
    paths_match_component_boundary, with_kernel,
};

pub(super) fn sweep_anchor_watch_internal(
    storage: &Storage,
    touched_file: Option<&str>,
    failure_after_recall: bool,
) -> Vec<StaleAnchorAlert> {
    let fresh_alerts = with_kernel(storage, true, false, |_, k| {
        k.seq += 1;
        let seq_now = k.seq;
        let targets: Vec<(String, String, PathBuf)> = match touched_file {
            Some(f) if !f.trim().is_empty() => k
                .watched_paths
                .iter()
                .filter(|(_, entry)| paths_match_component_boundary(entry, f))
                .map(|(wkey, entry)| {
                    (
                        wkey.clone(),
                        entry.rel_path.clone(),
                        entry.full_path.clone(),
                    )
                })
                .collect(),
            _ => k
                .watched_paths
                .iter()
                .map(|(wkey, entry)| {
                    (
                        wkey.clone(),
                        entry.rel_path.clone(),
                        entry.full_path.clone(),
                    )
                })
                .collect(),
        };

        let mut fresh = Vec::new();
        for (wkey, rel_path, full_path) in targets {
            let Ok(bytes) = std::fs::read(&full_path) else {
                continue;
            };
            for mut alert in k.anchor_watch.on_file_changed(&wkey, &bytes) {
                alert.file_path.clone_from(&rel_path);
                let recon_gate = ReconsolidationGate {
                    recalled_at_seq: Some(seq_now),
                    failure_after_recall,
                    window_seqs: 64,
                };
                if !recon_gate.may_reconsolidate(seq_now) {
                    if !k.pending_edit_drifts.iter().any(|p| {
                        p.decision_id == alert.decision_id && p.file_path == alert.file_path
                    }) {
                        k.pending_edit_drifts.push(alert);
                    }
                    continue;
                }
                let entry = k
                    .labile_anchors
                    .entry(alert.decision_id.clone())
                    .or_insert_with(|| LabileRecord {
                        file_path: alert.file_path.clone(),
                        observed_at_seq: seq_now,
                        alerted: false,
                    });
                if !entry.alerted {
                    entry.alerted = true;
                    if !k.pending_anchor_alerts.iter().any(|p| {
                        p.decision_id == alert.decision_id && p.file_path == alert.file_path
                    }) {
                        k.pending_anchor_alerts.push(alert.clone());
                    }
                    fresh.push(alert);
                }
            }
        }
        fresh
    });

    for alert in &fresh_alerts {
        crate::circuit_index::mark_zset_delta(storage, &alert.decision_id, -1);
    }
    fresh_alerts
}

/// Autonomous Anchor Watch (`#524`) + Reconsolidation Gate (`#558`) on in-turn file edits:
/// sets `failure_after_recall: false` so editing a watched file never immediately marks its memory
/// Labile unless a subsequent command/test failure occurs (`FP-50`).
pub fn sweep_anchor_watch(storage: &Storage, touched_file: Option<&str>) -> Vec<StaleAnchorAlert> {
    sweep_anchor_watch_internal(storage, touched_file, false)
}

/// Promote any pending edited watched-file anchors to `Labile` after a real post-edit command/test failure.
pub fn note_post_edit_failure_for_anchors(storage: &Storage) -> Vec<StaleAnchorAlert> {
    let promoted =
        with_kernel(storage, false, false, |_, k| {
            k.seq += 1;
            let seq_now = k.seq;
            let pending = std::mem::take(&mut k.pending_edit_drifts);
            let mut out = Vec::new();
            for alert in pending {
                let entry = k
                    .labile_anchors
                    .entry(alert.decision_id.clone())
                    .or_insert_with(|| LabileRecord {
                        file_path: alert.file_path.clone(),
                        observed_at_seq: seq_now,
                        alerted: false,
                    });
                if !entry.alerted {
                    entry.alerted = true;
                    if !k.pending_anchor_alerts.iter().any(|p| {
                        p.decision_id == alert.decision_id && p.file_path == alert.file_path
                    }) {
                        k.pending_anchor_alerts.push(alert.clone());
                    }
                    out.push(alert);
                }
            }
            out
        });
    for alert in &promoted {
        crate::circuit_index::mark_zset_delta(storage, &alert.decision_id, -1);
    }
    promoted
}

/// Format fresh out-of-band Anchor Watch disk drift alerts as concise Reflex ledger notices.
pub fn anchor_watch_lines(storage: &Storage, touched_file: Option<&str>) -> Vec<String> {
    let _ = sweep_anchor_watch_internal(storage, touched_file, true);
    let mut reg = kernel_registry()
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let Some(k) = reg.get_mut(storage.data_dir()) else {
        return Vec::new();
    };
    let alerts = std::mem::take(&mut k.pending_anchor_alerts);
    drop(reg);
    alerts
        .into_iter()
        .take(4)
        .map(|a| {
            format!(
                "Anchor Watch: `{}` changed on disk without a fresh receipt; anchored memory {} is now Labile (shunted in GhostCurrent). Re-verify or supersede with curate/remember.",
                a.file_path, a.decision_id
            )
        })
        .collect()
}

/// Compute exact active agent/session targets holding a superseded memory ID.
pub fn compute_correction_ripple(
    retired_id: &str,
    manifests: &BTreeMap<String, BTreeSet<String>>,
) -> Vec<String> {
    correction_ripple_targets(retired_id, manifests)
}

/// Prefrontal Counterfactual Blast-Radius Simulator.
pub fn simulate_edit_blast_radius(
    storage: &Storage,
    target_file: &str,
    cwd: Option<&Path>,
) -> BlastRadiusReport {
    const GENERIC_LEAVES: &[&str] = &[
        "lib.rs",
        "mod.rs",
        "main.rs",
        "index.ts",
        "index.js",
        "index.cjs",
        "package.json",
        "cargo.toml",
        "readme.md",
    ];
    let norm = target_file.replace('\\', "/");
    let leaf = norm.rsplit('/').next().unwrap_or(&norm);
    let leaf_lower = leaf.to_ascii_lowercase();
    let specific_leaf =
        !leaf.is_empty() && leaf.len() >= 5 && !GENERIC_LEAVES.contains(&leaf_lower.as_str());
    let file_tag = format!("file:{norm}");
    let suffix_norm = format!("/{norm}");
    let suffix_leaf = format!("/{leaf}");

    let retired = storage.superseded_node_ids().unwrap_or_default();
    let labile = labile_memory_ids(storage);

    let mut anchored_memories = Vec::new();
    let mut labile_drifted_memories = Vec::new();
    let mut historical_failures = Vec::new();
    let (mut ef, mut ep, mut nf) = (0u64, 0u64, 0u64);

    let repo = crate::tools::reflex::RepoScope::new(cwd.and_then(|p| p.to_str()).unwrap_or(""));
    let has_dir_sep = norm.contains('/');
    let mut eval_node = |id: &String, tags: &[String], _node_type: &str, _content: &str| {
        if retired.contains(id) {
            return;
        }
        if !repo.matches(tags) {
            return;
        }
        let touches_file = tags.iter().any(|t| {
            let t_norm: Cow<'_, str> = if t.contains('\\') {
                Cow::Owned(t.replace('\\', "/"))
            } else {
                Cow::Borrowed(t.as_str())
            };
            t_norm == file_tag
                || t_norm.ends_with(&suffix_norm)
                || (!has_dir_sep && specific_leaf && t_norm.ends_with(&suffix_leaf))
        });

        let is_failure = has_episode_failure_tag(tags);
        if touches_file {
            if is_failure {
                ef += 1;
                historical_failures.push(id.clone());
            } else {
                ep += 1;
                anchored_memories.push(id.clone());
            }
            if labile.contains(id) {
                labile_drifted_memories.push(id.clone());
            }
        } else if is_failure {
            nf += 1;
        }
    };

    // O(k) indexed lookup via Strata tag_index instead of scanning all N nodes on every PreToolUse.
    let strata_total_failures = crate::strata_memory::read_store(storage, |store| {
        let mut candidate_ids: BTreeSet<String> = BTreeSet::new();
        for id in store.live_node_ids_with_tag(&file_tag) {
            candidate_ids.insert(id);
        }
        if !has_dir_sep && specific_leaf {
            for id in store.live_node_ids_with_tag(&format!("file:{leaf}")) {
                candidate_ids.insert(id);
            }
        }
        for id in &candidate_ids {
            if let Some(rec) = store.node_record(id)
                && rec.is_live()
                && rec.superseded_by.is_none()
            {
                eval_node(&rec.id, &rec.tags, &rec.node_type, &rec.content);
            }
        }
        u64::try_from(store.live_node_ids_with_tag("episode-failure").len()).unwrap_or(u64::MAX)
    });
    if let Some(total_failures) = strata_total_failures {
        drop(eval_node);
        nf = total_failures.saturating_sub(ef);
    } else {
        for id in storage.resolve_handle(&file_tag).ids {
            if let Ok(Some(node)) = storage.get_node(&id) {
                eval_node(&node.id, &node.tags, &node.node_type, &node.content);
            }
        }
    }

    let ochiai_risk_score = if ef == 0 {
        0.0
    } else {
        ochiai_failure_spectrum(ef, nf.min(64), ep)
    };
    let required_witnesses: Vec<String> = crate::tools::reflex::config_for(storage.data_dir(), cwd)
        .commands
        .into_iter()
        .take(4)
        .collect();

    anchored_memories.truncate(32);
    historical_failures.truncate(4);
    labile_drifted_memories.truncate(4);

    let summary_line = if anchored_memories.is_empty()
        && historical_failures.is_empty()
        && labile_drifted_memories.is_empty()
    {
        None
    } else {
        let mut parts = Vec::new();
        if !anchored_memories.is_empty() {
            parts.push(format!("anchored=[{}]", anchored_memories.join(", ")));
        }
        if !labile_drifted_memories.is_empty() {
            parts.push(format!(
                "labile_drifted=[{}]",
                labile_drifted_memories.join(", ")
            ));
        }
        if !historical_failures.is_empty() {
            parts.push(format!(
                "prior_failures=[{}] (ochiai={ochiai_risk_score:.2})",
                historical_failures.join(", ")
            ));
        }
        if !required_witnesses.is_empty() {
            parts.push(format!("witnesses=[{}]", required_witnesses.join(" | ")));
        }
        Some(format!(
            "Prefrontal Blast-Radius (`{norm}`): {}.",
            parts.join("; ")
        ))
    };

    BlastRadiusReport {
        target: norm,
        anchored_memories,
        labile_drifted_memories,
        ochiai_risk_score,
        historical_failures,
        required_witnesses,
        summary_line,
    }
}

pub(super) fn pole_summary_for_stop(
    storage: &Storage,
    id: &str,
    default_concern: &str,
    default_scope: &str,
    include_pinned: bool,
) -> (String, String) {
    storage.get_node(id).ok().flatten().map_or_else(
        || (default_concern.to_string(), default_scope.to_string()),
        |n| {
            let snippet: String = n
                .content
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .chars()
                .take(80)
                .collect();
            let sc = n
                .tags
                .iter()
                .find(|t| {
                    t.starts_with("file:")
                        || t.starts_with("slot:")
                        || (include_pinned && *t == "pinned")
                })
                .cloned()
                .unwrap_or_else(|| default_scope.to_string());
            (snippet, sc)
        },
    )
}
