use super::{
    BTreeMap, BTreeSet, BlastRadiusReport, HashMap, HashSet, InducedLawProposal, Path,
    SecretPolicy, Storage, Utc, collect_active_conflict_holds, evaluate_titration_threshold,
    galois_attribute_closure, has_episode_failure_tag, make_edge, ochiai_failure_spectrum,
    simulate_edit_blast_radius, with_kernel,
};

/// Sleep Compiler — Galois Lattice FCA + Ochiai Failure Spectrum + Titration (`k >= 3`).
pub fn induce_standing_laws(
    storage: &Storage,
    scope: &str,
    persist_proposals: bool,
) -> Result<Vec<InducedLawProposal>, String> {
    let nodes = storage
        .get_all_nodes_in_scope(scope, i32::MAX, 0)
        .map_err(|e| e.to_string())?;
    let retired = storage.superseded_node_ids().map_err(|e| e.to_string())?;

    let mut failure_objects: Vec<(String, BTreeSet<String>)> = Vec::new();
    let mut all_attr_pass_counts: HashMap<String, u64> = HashMap::new();
    let mut attr_witnesses: BTreeMap<String, Vec<String>> = BTreeMap::new();

    for node in &nodes {
        if retired.contains(&node.id) {
            continue;
        }
        let attrs: BTreeSet<String> = node
            .tags
            .iter()
            .filter(|t| {
                ["rule:", "file:", "tool:", "slot:", "op-"]
                    .iter()
                    .any(|p| t.starts_with(p))
            })
            .cloned()
            .collect();
        if has_episode_failure_tag(&node.tags) && !attrs.is_empty() {
            for a in &attrs {
                attr_witnesses
                    .entry(a.clone())
                    .or_default()
                    .push(node.id.clone());
            }
            failure_objects.push((node.id.clone(), attrs));
        } else {
            for a in &attrs {
                *all_attr_pass_counts.entry(a.clone()).or_default() += 1;
            }
        }
    }

    let total_failures = u64::try_from(failure_objects.len()).unwrap_or(u64::MAX);
    let mut proposals = Vec::new();
    let mut seen_closures: HashSet<Vec<String>> = HashSet::new();

    for (seed_attr, witnesses) in &attr_witnesses {
        let titration = evaluate_titration_threshold(seed_attr, witnesses, 3);
        if !titration.promoted {
            continue;
        }
        let closure: Vec<String> =
            galois_attribute_closure(&failure_objects, &BTreeSet::from([seed_attr.clone()]))
                .into_iter()
                .collect();
        if closure.is_empty() || !seen_closures.insert(closure.clone()) {
            continue;
        }
        let ef = u64::try_from(witnesses.len()).unwrap_or(u64::MAX);
        let ep = all_attr_pass_counts.get(seed_attr).copied().unwrap_or(0);
        let ochiai = ochiai_failure_spectrum(ef, total_failures.saturating_sub(ef), ep);

        let mut h = blake3::Hasher::new();
        h.update(b"strata-sleep-law-v1:");
        for a in &closure {
            h.update(a.as_bytes());
            h.update(b"|");
        }
        for w in witnesses {
            h.update(w.as_bytes());
            h.update(b",");
        }
        let proof_blake3 = h.finalize().to_hex().to_string();
        let short_hash = proof_blake3.get(..12).unwrap_or(&proof_blake3);
        let law_key = format!("law-proposal:{short_hash}");
        let title = format!(
            "Candidate Standing Law [{law_key}]: {} recurring failure episodes share invariant signature [{}] (Ochiai {ochiai:.2})",
            witnesses.len(),
            closure.join(" & "),
        );

        let mut saved_proposal_id = None;
        let mut crystallized_rules_count = 0usize;
        let synthesized_rule = synthesize_galperin_standing_rule(storage, &closure, witnesses);
        if persist_proposals {
            if let Some(existing) = nodes
                .iter()
                .find(|n| n.tags.iter().any(|t| t == &law_key))
                .map(|n| n.id.clone())
            {
                saved_proposal_id = Some(existing);
            } else {
                let mut prop_tags = vec![
                    "law-proposal".to_string(),
                    "dream-compiled".to_string(),
                    law_key.clone(),
                ];
                prop_tags.extend(closure.iter().take(4).cloned());
                let mut content = format!(
                    "{title}. Derived from witnesses: [{}]. Promote with `curate` or tag `pinned` to activate as standing law.",
                    witnesses.join(", ")
                );
                if let Some(rule_line) = &synthesized_rule {
                    content.push('\n');
                    content.push_str(rule_line);
                }
                let input = vestige_core::IngestInput {
                    content,
                    node_type: "pattern".to_string(),
                    tags: prop_tags,
                    source: Some("dream_compile:law_inducer".to_string()),
                    valid_from: Some(Utc::now()),
                    ..Default::default()
                };
                if let Ok(created) = storage.ingest_in_scope_with_secret_policy(
                    input,
                    scope,
                    SecretPolicy::default(),
                ) {
                    for w in witnesses.iter().take(8) {
                        let _ = storage.save_connection(&make_edge(
                            &created.id,
                            w,
                            "derived_from",
                            0.9,
                        ));
                    }
                    saved_proposal_id = Some(created.id);
                }
            }
            if titration.promoted
                && let (Some(prop_id), Some(rule_line)) = (&saved_proposal_id, &synthesized_rule)
                && let Ok(compiled_rules) = vestige_hook::rules::upsert_memory_rules(
                    storage.data_dir(),
                    prop_id,
                    rule_line,
                    "pattern",
                    &[
                        "standing-rule".to_string(),
                        "pinned".to_string(),
                        "galperin-crystallized".to_string(),
                    ],
                    scope,
                    Utc::now().timestamp_millis(),
                )
            {
                crystallized_rules_count = compiled_rules.len();
            }
        }

        proposals.push(InducedLawProposal {
            law_key,
            title,
            trigger_attributes: closure,
            witness_ids: witnesses.clone(),
            ochiai_score: ochiai,
            promoted_by_titration: titration.promoted,
            proof_blake3,
            saved_proposal_id,
            crystallized_rules_count,
        });
    }

    Ok(proposals)
}

pub(super) fn synthesize_galperin_standing_rule(
    storage: &Storage,
    closure: &[String],
    witnesses: &[String],
) -> Option<String> {
    use vestige_core::cognitive::v11_activity::{GalperinObaCard, ObaStage};
    const GALPERIN_PROMOTE_THRESHOLD: u32 = 3;

    let distinct_verifications = |rule_key: &str| -> usize {
        with_kernel(storage, false, true, |_, k| {
            let entry = k
                .galperin_verifications
                .entry(rule_key.to_string())
                .or_default();
            for wid in witnesses {
                entry.insert(wid.clone());
            }
            entry.len()
        })
    };

    for attr in closure {
        if let Some(tok) = attr.strip_prefix("forbid:")
            && !tok.trim().is_empty()
        {
            let key = format!("forbid:{}", tok.trim());
            let verified_count = distinct_verifications(&key);
            let mut card = GalperinObaCard::new(key, GALPERIN_PROMOTE_THRESHOLD);
            let mut stage = card.stage;
            for _ in 0..verified_count {
                stage = card.record_verification(true);
            }
            if stage == ObaStage::AbbreviatedO1Rule {
                return Some(format!("RULE: forbid {}", tok.trim()));
            }
        }
    }
    None
}

/// Organ 2 (Matzinger Danger Model): Two-Signal Immune Co-Stimulation (`V11-04`).
pub fn evaluate_danger_costimulation(
    storage: &Storage,
    target_file: &str,
    cwd: Option<&Path>,
    has_open_danger_signal: bool,
) -> Option<String> {
    if !has_open_danger_signal {
        return None;
    }
    let blast = simulate_edit_blast_radius(storage, target_file, cwd);
    evaluate_danger_costimulation_with_blast(storage, target_file, &blast, has_open_danger_signal)
}

pub fn evaluate_danger_costimulation_with_blast(
    storage: &Storage,
    target_file: &str,
    blast: &BlastRadiusReport,
    has_open_danger_signal: bool,
) -> Option<String> {
    use vestige_core::cognitive::v11_activity::{DangerCoStimulator, DangerSignals};
    if !has_open_danger_signal {
        return None;
    }
    let retired: BTreeSet<String> = match storage.superseded_node_ids() {
        Ok(ids) => ids.into_iter().collect(),
        Err(err) => {
            tracing::error!(error = %err, "evaluate_danger_costimulation failed to load superseded_node_ids");
            BTreeSet::new()
        }
    };
    let conflict_holds = collect_active_conflict_holds(storage, &retired);
    let anchored_conflicts: Vec<String> = blast
        .anchored_memories
        .iter()
        .filter(|id| conflict_holds.iter().any(|(a, b)| a == *id || b == *id))
        .cloned()
        .collect();
    let verdict = DangerCoStimulator::evaluate(
        has_open_danger_signal,
        &DangerSignals {
            assertion_drop: false,
            labile_drift_count: blast.labile_drifted_memories.len(),
            sensitive_path_touched: false,
            unclosed_failure_burst: anchored_conflicts.len(),
        },
    );
    if !verdict.revoked {
        return None;
    }
    let mut signals = Vec::new();
    if !blast.labile_drifted_memories.is_empty() {
        signals.push(format!(
            "labile=[{}]",
            blast.labile_drifted_memories.join(", ")
        ));
    }
    if !anchored_conflicts.is_empty() {
        signals.push(format!("conflict=[{}]", anchored_conflicts.join(", ")));
    }
    Some(format!(
        "Vestige Immune Co-Stimulation [MATZINGER-DANGER V11-04 damp={}]: mutating `{target_file}` while active failure/quarantine danger co-occurs with unstable tissue signals ({}) is blocked. Run `causal_walk(action=\"fence\", ...)` on `{target_file}` first.",
        verdict.damp_score,
        signals.join("; ")
    ))
}

/// Evaluates the deterministic V9 through V13 cognitive governor suite for kernel gate dispatch.
#[must_use]
pub fn evaluate_cognitive_governors(
    input: &vestige_core::cognitive::CognitiveSuiteInput,
) -> vestige_core::cognitive::CognitiveGovernanceReport {
    vestige_core::cognitive::evaluate_cognitive_suite(input)
}
