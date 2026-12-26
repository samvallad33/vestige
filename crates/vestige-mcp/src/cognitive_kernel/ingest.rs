use super::{
    HashSet, IntakeCompileReport, IntakeWriteRequest, PacketAdmission, PathBuf, ProvenanceRecord,
    SYNAPTIC_MAX_CAPTURES, SYNAPTIC_WINDOW_SECS, Storage, SynapticTagEntry, Utc, VoiceRole,
    WatchedAnchorEntry, canonical_pair, destructive_interference_admit, extract_typed_slots,
    is_owner_tagged, make_edge, persist_runtime_locked, resolve_watch_file, scoped_process_key,
    verify_supersession, with_kernel,
};

/// Write-Time Deterministic Strata Intake Compiler.
pub fn compile_ingest_write(
    storage: &Storage,
    req: &IntakeWriteRequest<'_>,
) -> IntakeCompileReport {
    let IntakeWriteRequest {
        node_id,
        content,
        node_type,
        tags,
        scope,
        repo_path,
        files,
    } = *req;
    let eff_scope = if scope.trim().is_empty() {
        vestige_core::DEFAULT_MEMORY_SCOPE
    } else {
        scope.trim()
    };
    let repo_key = repo_path.map_or_default(|p| p.trim().replace('\\', "/"));

    let report = with_kernel(storage, true, false, |dir, k| {
        k.seq += 1;
        let is_owner = is_owner_tagged(tags);
        let voice = if is_owner {
            VoiceRole::Owner
        } else {
            VoiceRole::Agent
        };

        let mut extracted_slots = Vec::new();
        let mut chiral_bindings = Vec::new();
        let mut auto_superseded_ids = Vec::new();
        let mut conflict_holds = Vec::new();
        let mut facet_crossings = Vec::new();
        let mut carried_forward = Vec::new();
        let mut runtime_dirty = false;

        for decl in extract_typed_slots(content, tags, eff_scope) {
            let slot_scope = &decl.scope;
            let subj = &decl.subj;
            let attr = &decl.attr;
            let val = &decl.val;
            let reg_subj = if repo_key.is_empty() {
                format!("{slot_scope}::{subj}")
            } else {
                format!("{slot_scope}::{repo_key}::{subj}")
            };
            let val_key = format!("{reg_subj}::{attr}");
            let slot_label = format!("slot:{slot_scope}:{subj}:{attr}");
            let proc_storage_key = scoped_process_key(slot_scope, &slot_label);

            extracted_slots.push(slot_label.clone());
            chiral_bindings.push(format!(
                "{} --[{}]--> {}",
                decl.binding.subject, decl.binding.predicate, decl.binding.object
            ));

            if let Some(prev_id) = k.slots.current(&reg_subj, attr).map(str::to_string)
                && prev_id != node_id
            {
                // Short-circuit idempotent same-value writes without firing HoldConflict or superseding.
                if k.slot_values.get(&val_key).is_some_and(|pv| pv == val) {
                    continue;
                }
                let prev_prov = k.slot_provenance.get(&prev_id).cloned().unwrap_or_else(|| {
                    ProvenanceRecord::new(prev_id.clone(), slot_scope, VoiceRole::Agent)
                });
                match verify_supersession(&prev_prov, voice, is_owner) {
                    Ok(()) => {
                        k.slots.assign(&reg_subj, attr, node_id);
                        k.slot_values.insert(val_key, val.clone());
                        k.slot_provenance.insert(
                            node_id.to_string(),
                            ProvenanceRecord::new(node_id, slot_scope, voice),
                        );
                        k.labile_anchors.remove(&prev_id);
                        k.pending_edit_drifts.retain(|a| a.decision_id != prev_id);
                        k.conflict_holds.retain(|held_id, partners| {
                            partners.remove(&prev_id);
                            partners.remove(node_id);
                            held_id != &prev_id && held_id != node_id && !partners.is_empty()
                        });
                        if let Some(mut proc) = k
                            .focusing_processes
                            .remove(&proc_storage_key)
                            .or_else(|| k.focusing_processes.remove(&slot_label))
                        {
                            if proc.active_handle.is_some() {
                                proc.reject_active_handle(format!(
                                    "Superseded by authorized {voice:?} write {node_id} on {slot_label}"
                                ));
                            }
                            for facet in &mut proc.facets {
                                if !facet.supports {
                                    facet.reconciled = true;
                                }
                            }
                            let _ = proc.propose_handle(vestige_core::focusing::HandleCandidate {
                                candidate_id: node_id.to_string(),
                                phrasing: format!("{slot_label} = {val}"),
                                rejection_reason: None,
                            });
                            proc.attach_facet(vestige_core::focusing::EvidenceFacet {
                                facet_id: format!("resolve:{node_id}"),
                                observation: format!(
                                    "Authorized supersession of {prev_id} on {slot_label} = {val}"
                                ),
                                witness_handles: vec![
                                    slot_label.clone(),
                                    node_id.to_string(),
                                    prev_id.clone(),
                                ],
                                supports: true,
                                reconciled: true,
                            });
                            if let Ok(outcome) = proc.carry_forward(
                                node_id,
                                format!(
                                    "Superseding {prev_id} with {node_id} on {slot_label} = {val}"
                                ),
                                vec![prev_id.clone()],
                            ) {
                                carried_forward.push(outcome);
                            }
                        }
                        runtime_dirty = true;
                        if storage
                            .save_connection(&make_edge(node_id, &prev_id, "supersedes", 1.0))
                            .is_ok()
                        {
                            let _ = storage.save_connection(&make_edge(
                                node_id,
                                &prev_id,
                                "derived_from",
                                0.95,
                            ));
                            auto_superseded_ids.push(prev_id);
                        }
                    }
                    Err(reason) => {
                        let admit = destructive_interference_admit(&[
                            (prev_id.clone(), true),
                            (node_id.to_string(), false),
                        ]);
                        if matches!(admit, Some(PacketAdmission::HoldConflict { .. })) {
                            k.untangled_pairs.remove(&canonical_pair(node_id, &prev_id));
                            k.conflict_holds
                                .entry(node_id.to_string())
                                .or_default()
                                .insert(prev_id.clone());
                            let mut proc = k
                                .focusing_processes
                                .remove(&proc_storage_key)
                                .unwrap_or_else(|| {
                                    let space_report = vestige_core::focusing::clear_a_space(
                                        &[vestige_core::focusing::SpaceCandidate {
                                            handle: node_id.to_string(),
                                            kind:
                                                vestige_core::focusing::ConcernKind::TangleConflict,
                                            label: format!("{slot_label} = {val}"),
                                            repeat_count: 1,
                                            anchors: vec![slot_label.clone()],
                                            counterpart_handle: Some(prev_id.clone()),
                                        }],
                                        4,
                                    );
                                    let mut created =
                                        vestige_core::focusing::FocusingProcess::from_cleared_space(
                                            &space_report,
                                            vestige_core::focusing::DirectReferent {
                                                referent_handle: prev_id.clone(),
                                                anchor_instance: slot_label.clone(),
                                                crux_tension: format!(
                                                    "{node_id} collides with {prev_id} ({reason})"
                                                ),
                                            },
                                        );
                                    created.focus_referent();
                                    created
                                });
                            let _ = proc.propose_handle(vestige_core::focusing::HandleCandidate {
                                candidate_id: node_id.to_string(),
                                phrasing: format!("{slot_label} = {val}"),
                                rejection_reason: None,
                            });
                            let challenger_facet = vestige_core::focusing::EvidenceFacet {
                                facet_id: format!("challenger:{node_id}"),
                                observation: format!("Unverified slot write {slot_label} = {val}"),
                                witness_handles: vec![slot_label.clone(), node_id.to_string()],
                                supports: false,
                                reconciled: false,
                            };
                            let incumbent_facet = vestige_core::focusing::EvidenceFacet {
                                facet_id: format!("incumbent:{prev_id}"),
                                observation: format!("Authoritative slot owner {prev_id}"),
                                witness_handles: vec![slot_label.clone(), prev_id.clone()],
                                supports: true,
                                reconciled: true,
                            };
                            let crossing = vestige_core::focusing::cross_facets(
                                &challenger_facet,
                                &incumbent_facet,
                                format!("Exclusive slot collision on {slot_label}"),
                                format!(
                                    "Requires Owner scoping or supersession across {node_id} and {prev_id}"
                                ),
                            );
                            k.facet_crossings
                                .entry(proc_storage_key.clone())
                                .or_default()
                                .push(crossing.clone());
                            facet_crossings.push(crossing);
                            proc.attach_facet(incumbent_facet);
                            proc.attach_facet(challenger_facet);
                            let _ = proc.check_resonance();
                            k.focusing_processes.insert(proc_storage_key, proc);
                            runtime_dirty = true;

                            conflict_holds.push(format!("{slot_label}:{prev_id}({reason})"));
                            let _ = storage
                                .save_connection(&make_edge(node_id, &prev_id, "corrects", 0.9));
                        }
                    }
                }
            } else {
                k.slots.assign(&reg_subj, attr, node_id);
                k.slot_values.insert(val_key, val.clone());
                k.slot_provenance.insert(
                    node_id.to_string(),
                    ProvenanceRecord::new(node_id, slot_scope, voice),
                );
                runtime_dirty = true;
            }
        }

        let mut anchored_files = Vec::new();
        let mut seen_anchors = HashSet::new();
        let base_dir = repo_path
            .map(PathBuf::from)
            .or_else(|| std::env::current_dir().ok());
        for raw_file in files
            .iter()
            .map(String::as_str)
            .chain(tags.iter().filter_map(|t| t.strip_prefix("file:")))
        {
            let Some((wkey, rel_norm, repo_root, full_path)) =
                resolve_watch_file(raw_file, base_dir.as_deref())
            else {
                continue;
            };
            if seen_anchors.insert(wkey.clone())
                && let Ok(bytes) = std::fs::read(&full_path)
            {
                k.anchor_watch.watch(node_id, wkey.clone(), &bytes);
                k.watched_paths.insert(
                    wkey,
                    WatchedAnchorEntry {
                        repo_root,
                        rel_path: rel_norm.clone(),
                        full_path,
                    },
                );
                k.labile_anchors.remove(node_id);
                k.pending_edit_drifts.retain(|a| a.decision_id != node_id);
                k.pending_anchor_alerts.retain(|a| a.decision_id != node_id);
                anchored_files.push(rel_norm);
            }
        }

        let now = Utc::now();
        k.synaptic_tags
            .retain(|entry| (now - entry.ts).num_seconds() <= SYNAPTIC_WINDOW_SECS);
        let is_prp_shock = is_owner
            || node_type.eq_ignore_ascii_case("decision")
            || tags.iter().any(|t| {
                matches!(
                    t.as_str(),
                    "decision" | "directive" | "proven" | "closes" | "root-cause" | "breakthrough"
                )
            });
        let mut synaptic_captured_handles = Vec::new();
        if is_prp_shock {
            let targets: Vec<String> = k
                .synaptic_tags
                .iter()
                .rev()
                .filter(|e| e.scope == eff_scope && e.id != node_id)
                .map(|e| e.id.clone())
                .take(SYNAPTIC_MAX_CAPTURES)
                .collect();
            for target_id in targets {
                if storage
                    .save_connection(&make_edge(node_id, &target_id, "derived_from", 0.72))
                    .is_ok()
                {
                    synaptic_captured_handles.push(target_id);
                }
            }
        }
        k.synaptic_tags.push(SynapticTagEntry {
            id: node_id.to_string(),
            scope: eff_scope.to_string(),
            ts: now,
        });
        if k.synaptic_tags.len() > 256 {
            let drop_n = k.synaptic_tags.len() - 256;
            k.synaptic_tags.drain(..drop_n);
        }

        k.branch_dag.append("main", node_id.to_string());
        k.vector_clock.tick("main");
        if runtime_dirty {
            persist_runtime_locked(dir, k);
        }

        IntakeCompileReport {
            extracted_slots,
            chiral_bindings,
            auto_superseded_ids,
            conflict_holds,
            anchored_files,
            synaptic_captured_handles,
            facet_crossings,
            carried_forward,
        }
    });

    crate::circuit_index::mark_zset_delta(storage, node_id, 1);
    report
}
