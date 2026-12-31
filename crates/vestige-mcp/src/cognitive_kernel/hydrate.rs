use super::{
    BTreeSet, ChiralRoleBinding, HashSet, KernelState, PoisonError, ProvenanceRecord, Storage,
    TypedSlotDecl, VoiceRole, WatchedAnchorEntry, build_edge_index, canonical_pair,
    edge_tension_partner, edges_of, is_node_closed, is_non_tangle_node, is_owner_tagged,
    kernel_registry, load_persisted_runtime_locked, resolve_watch_file, verify_supersession,
    with_kernel,
};

pub(super) fn parse_one_typed_slot(raw: &str, default_scope: &str) -> Option<TypedSlotDecl> {
    let trimmed = raw.trim();
    let after_prefix = trimmed.strip_prefix("slot:")?;
    if after_prefix.contains("==")
        || after_prefix.contains("!=")
        || after_prefix.contains("<=")
        || after_prefix.contains(">=")
        || after_prefix.contains("=>")
    {
        return None;
    }
    let (lhs_raw, rhs_raw) = after_prefix.split_once('=')?;
    let lhs = lhs_raw.trim();
    let val = rhs_raw
        .trim()
        .trim_end_matches(['.', ';', ','])
        .trim()
        .to_string();
    if lhs.is_empty() || val.is_empty() || lhs.len() > 128 || val.len() > 160 {
        return None;
    }
    let parts: Vec<&str> = lhs.split(':').map(str::trim).collect();
    if parts.iter().any(|p| {
        p.is_empty()
            || !p
                .chars()
                .all(|c| c.is_alphanumeric() || matches!(c, '_' | '-' | '.' | '/'))
    }) {
        return None;
    }
    let fallback_scope = if default_scope.trim().is_empty() {
        vestige_core::DEFAULT_MEMORY_SCOPE
    } else {
        default_scope.trim()
    };
    let (scope, subj, attr) = match parts.as_slice() {
        [s_part, a_part] => (
            fallback_scope.to_string(),
            s_part.to_ascii_lowercase(),
            a_part.to_ascii_lowercase(),
        ),
        [sc_part, s_part, rest @ ..] if !rest.is_empty() => (
            (*sc_part).to_string(),
            s_part.to_ascii_lowercase(),
            rest.join(":").to_ascii_lowercase(),
        ),
        _ => return None,
    };
    Some(TypedSlotDecl {
        scope,
        subj: subj.clone(),
        attr: attr.clone(),
        val: val.clone(),
        binding: ChiralRoleBinding {
            subject: subj,
            predicate: format!("sets:{attr}"),
            object: val,
        },
    })
}

pub(super) fn extract_typed_slots(
    content: &str,
    tags: &[String],
    default_scope: &str,
) -> Vec<TypedSlotDecl> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for tag in tags {
        if let Some(decl) = parse_one_typed_slot(tag, default_scope)
            && seen.insert(format!("{}:{}:{}", decl.scope, decl.subj, decl.attr))
        {
            out.push(decl);
        }
    }
    for raw_line in content.lines() {
        let line = raw_line.trim();
        if !line.starts_with("slot:") {
            continue;
        }
        if let Some(decl) = parse_one_typed_slot(line, default_scope)
            && seen.insert(format!("{}:{}:{}", decl.scope, decl.subj, decl.attr))
        {
            out.push(decl);
        }
    }
    out
}

pub(super) fn node_scope_in_storage(storage: &Storage, node_id: &str) -> String {
    crate::strata_memory::read_store(storage, |store| {
        store.node_map().get(node_id).map(|r| {
            if r.scope.trim().is_empty() {
                vestige_core::DEFAULT_MEMORY_SCOPE.to_string()
            } else {
                r.scope.clone()
            }
        })
    })
    .flatten()
    .unwrap_or_else(|| vestige_core::DEFAULT_MEMORY_SCOPE.to_string())
}

pub(super) fn hydrate_kernel_state_locked(storage: &Storage, k: &mut KernelState) {
    load_persisted_runtime_locked(storage.data_dir(), k);
    if k.hydrated {
        return;
    }
    let mut nodes = match storage.get_all_nodes(i32::MAX, 0) {
        Ok(n) => n,
        Err(err) => {
            tracing::error!(error = %err, "cognitive_kernel hydrate failed on get_all_nodes; will retry");
            return;
        }
    };
    let retired: HashSet<String> = match storage.superseded_node_ids() {
        Ok(r) => r,
        Err(err) => {
            tracing::error!(error = %err, "cognitive_kernel hydrate failed on superseded_node_ids; will retry");
            return;
        }
    };
    let conns = match storage.get_all_connections() {
        Ok(c) => c,
        Err(err) => {
            tracing::error!(error = %err, "cognitive_kernel hydrate failed on get_all_connections; will retry");
            return;
        }
    };
    k.hydrated = true;
    let live_ids: HashSet<String> = nodes
        .iter()
        .filter(|n| !retired.contains(&n.id))
        .map(|n| n.id.clone())
        .collect();
    let base_dir = std::env::current_dir().ok();
    let edge_index = build_edge_index(conns);
    nodes.sort_by(|a, b| {
        a.created_at
            .cmp(&b.created_at)
            .then_with(|| a.id.cmp(&b.id))
    });

    let mut closed_ids = HashSet::new();
    let mut non_tangle_ids = HashSet::new();
    for node in &nodes {
        if retired.contains(&node.id) {
            continue;
        }
        let edges = edges_of(&edge_index, &node.id);
        if is_node_closed(&node.id, edges) {
            closed_ids.insert(node.id.clone());
        }
        if is_non_tangle_node(node, edges) {
            non_tangle_ids.insert(node.id.clone());
        }
    }

    // Prune any persisted conflict holds referencing retired or closed nodes.
    k.conflict_holds.retain(|held_id, partners| {
        partners.retain(|p| {
            live_ids.contains(p)
                && !closed_ids.contains(p)
                && !k.untangled_pairs.contains(&canonical_pair(held_id, p))
        });
        live_ids.contains(held_id) && !closed_ids.contains(held_id) && !partners.is_empty()
    });

    for node in &nodes {
        if retired.contains(&node.id) || closed_ids.contains(&node.id) {
            continue;
        }
        let n_scope = node_scope_in_storage(storage, &node.id);
        let is_owner = is_owner_tagged(&node.tags);
        let voice = if is_owner {
            VoiceRole::Owner
        } else {
            VoiceRole::Agent
        };
        let repo_key = node
            .tags
            .iter()
            .find_map(|t| t.strip_prefix("git-root:"))
            .unwrap_or("");
        for decl in extract_typed_slots(&node.content, &node.tags, &n_scope) {
            let reg_subj = if repo_key.is_empty() {
                format!("{}::{}", decl.scope, decl.subj)
            } else {
                format!("{}::{repo_key}::{}", decl.scope, decl.subj)
            };
            let val_key = format!("{reg_subj}::{}", decl.attr);
            if let Some(prev_id) = k.slots.current(&reg_subj, &decl.attr).map(str::to_string)
                && prev_id != node.id
            {
                if k.slot_values
                    .get(&val_key)
                    .is_some_and(|pv| pv == &decl.val)
                {
                    continue;
                }
                let prev_prov = k.slot_provenance.get(&prev_id).cloned().unwrap_or_else(|| {
                    ProvenanceRecord::new(prev_id.clone(), &decl.scope, VoiceRole::Agent)
                });
                if verify_supersession(&prev_prov, voice, is_owner).is_ok() {
                    k.slots.assign(&reg_subj, &decl.attr, &node.id);
                    k.slot_values.insert(val_key, decl.val);
                    k.slot_provenance.insert(
                        node.id.clone(),
                        ProvenanceRecord::new(node.id.clone(), &decl.scope, voice),
                    );
                    k.conflict_holds.retain(|held_id, partners| {
                        partners.remove(&prev_id);
                        held_id != &prev_id && !partners.is_empty()
                    });
                } else if !k
                    .untangled_pairs
                    .contains(&canonical_pair(&node.id, &prev_id))
                {
                    k.conflict_holds
                        .entry(node.id.clone())
                        .or_default()
                        .insert(prev_id);
                }
            } else {
                k.slots.assign(&reg_subj, &decl.attr, &node.id);
                k.slot_values.insert(val_key, decl.val);
                k.slot_provenance.insert(
                    node.id.clone(),
                    ProvenanceRecord::new(node.id.clone(), &decl.scope, voice),
                );
            }
        }
        for e in edges_of(&edge_index, &node.id) {
            if let Some(partner) = edge_tension_partner(&node.id, e, &non_tangle_ids)
                && live_ids.contains(partner)
                && !closed_ids.contains(partner)
                && !k
                    .untangled_pairs
                    .contains(&canonical_pair(&node.id, partner))
            {
                k.conflict_holds
                    .entry(node.id.clone())
                    .or_default()
                    .insert(partner.to_string());
            }
        }
        for tag in &node.tags {
            if let Some(partner) = tag.strip_prefix("conflict:")
                && !partner.is_empty()
                && live_ids.contains(partner)
                && !closed_ids.contains(partner)
                && !k
                    .untangled_pairs
                    .contains(&canonical_pair(&node.id, partner))
            {
                k.conflict_holds
                    .entry(node.id.clone())
                    .or_default()
                    .insert(partner.to_string());
            } else if let Some(raw_file) = tag.strip_prefix("file:")
                && let Some((wkey, rel_norm, repo_root, full_path)) =
                    resolve_watch_file(raw_file, base_dir.as_deref())
                && !k.watched_paths.contains_key(&wkey)
                && let Ok(bytes) = std::fs::read(&full_path)
            {
                k.anchor_watch.watch(&node.id, wkey.clone(), &bytes);
                k.watched_paths.insert(
                    wkey,
                    WatchedAnchorEntry {
                        repo_root,
                        rel_path: rel_norm,
                        full_path,
                    },
                );
            }
        }
    }
}

/// Immediately evict a suppressed or closed node from active conflict holds, exclusive slots,
/// labile anchors, and active Focusing processes so `[FOCUSING-TANGLE]` never deadlocks.
pub fn on_node_suppressed(storage: &Storage, suppressed_id: &str) {
    let trimmed = suppressed_id.trim();
    if trimmed.is_empty() {
        return;
    }
    with_kernel(storage, false, true, |_, k| {
        for (held_id, partners) in &k.conflict_holds {
            if held_id == trimmed {
                for partner_id in partners {
                    k.untangled_pairs
                        .insert(canonical_pair(held_id, partner_id));
                }
            } else if partners.contains(trimmed) {
                k.untangled_pairs.insert(canonical_pair(held_id, trimmed));
            }
        }
        k.conflict_holds.retain(|held_id, partners| {
            partners.remove(trimmed);
            held_id != trimmed && !partners.is_empty()
        });
        k.labile_anchors.remove(trimmed);
        k.pending_edit_drifts.retain(|a| a.decision_id != trimmed);
        k.pending_anchor_alerts.retain(|a| a.decision_id != trimmed);
        k.focusing_processes.retain(|_, proc| {
            proc.referent.referent_handle != trimmed
                && proc
                    .active_handle
                    .as_ref()
                    .is_none_or(|h| h.candidate_id != trimmed)
        });
        // Incremental O(1) provenance eviction instead of resetting k.hydrated = false and re-scanning N nodes + disk.
        k.slot_provenance.remove(trimmed);
    });
}

/// O(1) unresolved Focusing count from already-hydrated kernel state for MCP response badges.
/// Never triggers cold full-graph hydration on hot `exhume`/`retrotrace`/`fossilize` calls.
pub fn focusing_unresolved_badge_count(storage: &Storage) -> usize {
    let dir = storage.data_dir();
    let reg = kernel_registry()
        .lock()
        .unwrap_or_else(PoisonError::into_inner); // SILENT-OK: recover read-only badge state after poisoned mutex
    let Some(k) = reg.get(dir) else {
        return 0;
    };
    if !k.hydrated {
        return 0;
    }
    k.conflict_holds.len() + k.labile_anchors.len() + k.focusing_processes.len()
}

pub(super) fn collect_active_conflict_holds_scoped(
    storage: &Storage,
    retired: &BTreeSet<String>,
    scope_filter: Option<&str>,
) -> Vec<(String, String)> {
    type PairSet = BTreeSet<(String, String)>;
    // O(H) lookup directly from hydrated/incrementally-maintained KernelState.conflict_holds
    // (hydrated once per store and updated on ingest/suppression — never full-scan N nodes on PreToolUse/Stop).
    let (pairs, untangled): (PairSet, PairSet) = with_kernel(storage, true, false, |_, k| {
        let p = k
            .conflict_holds
            .iter()
            .flat_map(|(held_id, partners)| {
                partners
                    .iter()
                    .map(move |partner_id| (held_id.clone(), partner_id.clone()))
            })
            .collect();
        (p, k.untangled_pairs.clone())
    });

    let in_requested_scope = |id: &str| -> bool {
        match scope_filter.map(str::trim).filter(|s| !s.is_empty()) {
            Some(sc) => match storage.node_is_in_scope(id, sc) {
                Ok(in_scope) => in_scope,
                Err(err) => {
                    tracing::error!(error = %err, id, scope = sc, "conflict hold scope check failed closed");
                    true
                }
            },
            None => true,
        }
    };
    let is_pole_live = |id: &str| {
        if retired.contains(id) || !in_requested_scope(id) {
            return false;
        }
        match storage.get_node(id) {
            Ok(Some(_)) => {}
            Ok(None) => return false,
            Err(err) => {
                tracing::error!(error = %err, id, "conflict hold pole read failed closed (retaining hold)");
                return true;
            }
        }
        let conns = match storage.get_connections_for_memory(id) {
            Ok(c) => c,
            Err(err) => {
                tracing::error!(error = %err, id, "conflict hold connection read failed closed (retaining hold)");
                return true;
            }
        };
        !is_node_closed(id, &conns)
    };
    pairs
        .into_iter()
        .filter(|(held_id, partner_id)| {
            !untangled.contains(&canonical_pair(held_id, partner_id))
                && is_pole_live(held_id)
                && is_pole_live(partner_id)
        })
        .collect()
}

pub(super) fn collect_active_conflict_holds(
    storage: &Storage,
    retired: &BTreeSet<String>,
) -> Vec<(String, String)> {
    collect_active_conflict_holds_scoped(storage, retired, None)
}

/// Non-blocking variant for `Stop` / `SubagentStop`: reads already-hydrated conflict holds
/// in O(H) without triggering a synchronous full-graph hydration on cold daemon start.
pub(super) fn collect_active_conflict_holds_nonblocking(
    storage: &Storage,
    retired: &BTreeSet<String>,
) -> Vec<(String, String)> {
    type PairSet = BTreeSet<(String, String)>;
    let dir = storage.data_dir();
    let (pairs, untangled): (PairSet, PairSet) = {
        let reg = kernel_registry()
            .lock()
            .unwrap_or_else(PoisonError::into_inner); // SILENT-OK: recover read-only conflict holds after poisoned mutex
        let Some(k) = reg.get(dir) else {
            return Vec::new();
        };
        if !k.hydrated {
            return Vec::new();
        }
        let p = k
            .conflict_holds
            .iter()
            .flat_map(|(held_id, partners)| {
                partners
                    .iter()
                    .map(move |partner_id| (held_id.clone(), partner_id.clone()))
            })
            .collect();
        (p, k.untangled_pairs.clone())
    };
    pairs
        .into_iter()
        .filter(|(held_id, partner_id)| {
            !retired.contains(held_id)
                && !retired.contains(partner_id)
                && !untangled.contains(&(held_id.clone(), partner_id.clone()))
                && !untangled.contains(&(partner_id.clone(), held_id.clone()))
        })
        .collect()
}

pub(super) fn store_root_secret(storage: &Storage) -> [u8; 32] {
    vestige_hook::passport::derive_store_passport_secret(storage.data_dir())
}

/// Snapshot of currently drifted/labile memory IDs so `circuit_index` shunts their
/// sink conductance immediately.
pub fn labile_memory_ids(storage: &Storage) -> HashSet<String> {
    let dir = storage.data_dir();
    let reg = kernel_registry()
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    reg.get(dir)
        .map_or_default(|k| k.labile_anchors.keys().cloned().collect())
}

/// Extract canonical `(subject, slot_key, value)` + `ChiralRoleBinding` from explicit typed
/// `slot:[<scope>:]<subject>:<attr>=<value>` lines only (never prose `=`, `" is now "`, or `" changed from "`).
pub fn extract_exclusive_slots(content: &str) -> Vec<(String, String, String, ChiralRoleBinding)> {
    extract_typed_slots(content, &[], vestige_core::DEFAULT_MEMORY_SCOPE)
        .into_iter()
        .map(|d| (d.subj, d.attr, d.val, d.binding))
        .collect()
}

/// Structured write-time request passed to [`compile_ingest_write`].
pub struct IntakeWriteRequest<'a> {
    pub node_id: &'a str,
    pub content: &'a str,
    pub node_type: &'a str,
    pub tags: &'a [String],
    pub scope: &'a str,
    pub repo_path: Option<&'a str>,
    pub files: &'a [String],
}
