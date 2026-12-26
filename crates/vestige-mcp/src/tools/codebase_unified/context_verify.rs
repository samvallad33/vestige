use super::*;

pub(super) fn fetch_code_nodes(
    storage: &Arc<Storage>,
    kind: &str,
    codebase: Option<&str>,
    scopes: &[String],
    limit: i32,
) -> Result<Vec<(String, KnowledgeNode)>, String> {
    let cap = usize::try_from(limit).unwrap_or(0);
    let mut out = Vec::new();
    for scope in scopes {
        for node in code_context::current_nodes(storage, kind, codebase, scope, limit)? {
            if out.len() >= cap {
                return Ok(out);
            }
            out.push((scope.clone(), node));
        }
    }
    Ok(out)
}

pub(super) fn empty_answer_note(
    rows: &[ScopeCounts],
    scope: &str,
    all_scopes: bool,
    codebase: Option<&str>,
) -> Option<String> {
    let of_codebase = codebase.map_or_default(|c| format!(" for codebase '{c}'"));
    if rows.is_empty() {
        return Some(format!("No code memories{of_codebase} in any scope."));
    }
    let mut note: Vec<String> = Vec::new();
    let advice_elsewhere: Vec<String> = rows
        .iter()
        .filter(|row| !all_scopes && row.scope != scope && row.has_advice())
        .map(|row| {
            format!(
                "'{}' ({} patterns, {} decisions)",
                row.scope, row.patterns, row.decisions
            )
        })
        .collect();
    if !advice_elsewhere.is_empty() {
        note.push(format!(
            "No code memories{of_codebase} in scope '{scope}', but other scopes hold some: {}. Pass scope=<name> to read one, or allScopes=true to read them all.",
            advice_elsewhere.join(", ")
        ));
    }
    let with_events: Vec<&ScopeCounts> = rows.iter().filter(|row| row.events > 0).collect();
    if let Some(codebase) = codebase
        && !with_events.is_empty()
    {
        if advice_elsewhere.is_empty() {
            note.push(format!(
                "No patterns or decisions{of_codebase} are recorded."
            ));
        }
        let listed = with_events
            .iter()
            .map(|row| format!("'{}' ({})", row.scope, row.events))
            .collect::<Vec<_>>()
            .join(", ");
        let (scopes_word, verify_scope) = match with_events.as_slice() {
            [only] => ("scope", only.scope.as_str()),
            _ => ("scopes", "<scope>"),
        };
        note.push(format!(
            "get_context lists patterns and decisions only; the change records (event memories) for codebase '{codebase}' are in {scopes_word} {listed}. Check them with session action='codebase' params={{action:'verify',codebase:'{codebase}',scope:'{verify_scope}',repoPath:<checkout>}}, or find one with recall handle='commit:<sha>'."
        ));
    }
    (!note.is_empty()).then(|| note.join(" "))
}

pub(super) fn execute_get_context(
    storage: &Arc<Storage>,
    cognitive: &Arc<Mutex<CognitiveEngine>>,
    output_config: &OutputConfig,
    args: &CodebaseArgs,
) -> Result<Value, String> {
    let limit = output_config.resolve_limit(args.limit, 10).clamp(1, 50);
    let all_scopes = args.all_scopes.unwrap_or(false);
    let requested = args
        .scope
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    if all_scopes && requested.is_some() {
        return Err("pass either scope or allScopes=true, not both".into());
    }
    let scope = requested.unwrap_or("user");

    let known = code_scopes(storage, args.codebase.as_deref());
    let read_scopes: Vec<String> = if all_scopes {
        known
            .as_ref()
            .map_err(|e| format!("allScopes needs a scope listing: {e}"))?
            .iter()
            .map(|row| row.scope.clone())
            .collect()
    } else {
        vec![scope.to_string()]
    };

    let format_items = |rows: &[(String, KnowledgeNode)]| -> Vec<Value> {
        let mut out: Vec<Value> = rows
            .iter()
            .map(|(item_scope, n)| {
                json!({
                    "id": n.id,
                    "scope": item_scope,
                    "content": n.content,
                    "tags": n.tags,
                    "retentionStrength": n.retention_strength,
                    "createdAt": n.created_at.to_rfc3339(),
                })
            })
            .collect();
        apply_output_masks(&mut out, output_config);
        out
    };

    let patterns = fetch_code_nodes(
        storage,
        "pattern",
        args.codebase.as_deref(),
        &read_scopes,
        limit,
    )?;
    let decisions = fetch_code_nodes(
        storage,
        "decision",
        args.codebase.as_deref(),
        &read_scopes,
        limit,
    )?;

    let mut items = format_items(&patterns);
    let pattern_count = items.len();
    items.extend(format_items(&decisions));

    let mut universal_patterns = Vec::new();
    if let Some(codebase_name) = &args.codebase
        && (all_scopes || scope == "user")
        && let Ok(cog) = cognitive.try_lock()
    {
        let context = ProjectContext {
            path: None,
            name: Some(codebase_name.clone()),
            languages: Vec::new(),
            frameworks: Vec::new(),
            file_types: HashSet::new(),
            dependencies: Vec::new(),
            structure: Vec::new(),
        };
        for knowledge in cog.cross_project.detect_applicable(&context) {
            universal_patterns.push(json!({"pattern": format!("{knowledge:?}")}));
        }
    }

    let verification = code_context::annotate(
        storage,
        &mut items,
        args.repo_path.as_deref(),
        args.verify.unwrap_or(true),
    )?;
    let stale_ids: Vec<String> = items
        .iter()
        .filter(|v| v.get("stale").and_then(Value::as_bool) == Some(true))
        .filter_map(|v| v.get("id").and_then(Value::as_str).map(str::to_owned))
        .collect();
    let formatted_decisions = items.split_off(pattern_count);
    let formatted_patterns = items;

    let in_view = |row: &ScopeCounts| all_scopes || row.scope == scope;
    let is_empty = formatted_patterns.is_empty() && formatted_decisions.is_empty();
    let (scopes_json, total_patterns, total_decisions, note) = match &known {
        Ok(rows) => {
            let listed: Vec<Value> = rows
                .iter()
                .map(|row| {
                    let mut entry = row.json();
                    if let Some(obj) = entry.as_object_mut() {
                        obj.insert(
                            "requested".to_string(),
                            json!(!all_scopes && row.scope == scope),
                        );
                    }
                    entry
                })
                .collect();
            let total_patterns: usize = rows.iter().filter(|r| in_view(r)).map(|r| r.patterns).sum();
            let total_decisions: usize =
                rows.iter().filter(|r| in_view(r)).map(|r| r.decisions).sum();
            let note = is_empty
                .then(|| empty_answer_note(rows, scope, all_scopes, args.codebase.as_deref()))
                .flatten();
            (
                Value::Array(listed),
                Some(total_patterns),
                Some(total_decisions),
                note,
            )
        }
        Err(reason) => (
            json!({"status": "unavailable", "reason": reason}),
            None,
            None,
            is_empty.then(|| {
                format!(
                    "No code memories found in scope '{scope}'; other scopes could not be listed on this backend."
                )
            }),
        ),
    };

    Ok(json!({
        "action": "get_context",
        "scope": if all_scopes { Value::Null } else { json!(scope) },
        "allScopes": all_scopes,
        "codebase": args.codebase,
        "profile": output_config.profile.as_str(),
        "scopes": scopes_json,
        "note": note,
        "verification": verification,
        "staleMemories": stale_ids,
        "patterns": {
            "count": formatted_patterns.len(),
            "total": total_patterns,
            "items": formatted_patterns,
        },
        "decisions": {
            "count": formatted_decisions.len(),
            "total": total_decisions,
            "items": formatted_decisions,
        },
        "crossProjectInsights": universal_patterns,
    }))
}

pub(super) fn execute_verify(storage: &Arc<Storage>, args: &CodebaseArgs) -> Result<Value, String> {
    let repo_root = explicit_repo_root(args).ok_or(
        "verify requires an explicit `repoPath` pointing at the checkout to verify against; it does not fall back to the server working directory.",
    )?;

    let limit = args
        .limit
        .unwrap_or(DEFAULT_VERIFY_LIMIT)
        .clamp(1, MAX_VERIFY_LIMIT);
    let scope = args.scope.as_deref().unwrap_or("user").trim();
    let codebase = args.codebase.as_deref();
    let kinds: &[&str] = if codebase.is_some() {
        &["pattern", "decision", "event"]
    } else {
        &["pattern", "decision"]
    };
    let mut nodes: Vec<KnowledgeNode> = Vec::new();
    for kind in kinds {
        nodes.extend(code_context::current_nodes(
            storage, kind, codebase, scope, limit,
        )?);
    }

    let node_ids: Vec<String> = nodes.iter().map(|n| n.id.clone()).collect();
    let verified = verify_nodes(storage, &repo_root, &node_ids)?;

    let mut checked_by_type: BTreeMap<String, usize> = BTreeMap::new();
    for node in &nodes {
        *checked_by_type.entry(node.node_type.clone()).or_default() += 1;
    }

    let held = code_scopes(storage, codebase)?;
    let in_scope = held.iter().find(|row| row.scope == scope);
    let mut total_by_type: BTreeMap<String, usize> = BTreeMap::new();
    let mut unchecked_by_type: BTreeMap<String, usize> = BTreeMap::new();
    for kind in kinds {
        let total = in_scope.map_or(0, |row| match *kind {
            "pattern" => row.patterns,
            "decision" => row.decisions,
            _ => row.events,
        });
        let checked = checked_by_type.get(*kind).copied().unwrap_or(0);
        if total > checked {
            unchecked_by_type.insert((*kind).to_string(), total - checked);
        }
        total_by_type.insert((*kind).to_string(), total);
    }
    let unchecked: usize = unchecked_by_type.values().sum();

    let mut stale = Vec::new();
    let mut fresh = 0usize;
    let mut unanchored: Vec<(String, f64)> = Vec::new();
    let mut staleness_observations = Vec::new();
    let now = chrono::Utc::now();

    for node in &nodes {
        #[allow(
            clippy::cast_precision_loss,
            reason = "age in seconds fits within f64 52-bit mantissa"
        )]
        let age_days = (now - node.created_at).num_seconds() as f64 / 86_400.0;
        match verified.get(&node.id) {
            Some((status, verdicts)) if status.is_stale() => {
                staleness_observations.push(StalenessObservation {
                    age_days,
                    drifted: true,
                });
                stale.push(json!({
                    "id": node.id,
                    "nodeType": node.node_type,
                    "status": status.as_str(),
                    "content": node.content,
                    "anchors": verdicts.iter().map(verification_json).collect::<Vec<_>>(),
                }));
            }
            Some((status, _)) if status.is_fresh() => {
                staleness_observations.push(StalenessObservation {
                    age_days,
                    drifted: false,
                });
                fresh += 1;
            }
            _ => unanchored.push((node.id.clone(), age_days)),
        }
    }

    let predictor = StalenessPredictor::fit(&staleness_observations);
    let unverifiable_memories: Vec<Value> = unanchored
        .iter()
        .map(|(id, age_days)| match &predictor {
            Some(fitted) => json!({
                "id": id,
                "predictedStaleProbability":
                    (fitted.predict_stale_probability(*age_days) * 1000.0).round() / 1000.0,
            }),
            None => json!({"id": id}),
        })
        .collect();
    let staleness_prediction = match &predictor {
        Some(fitted) => json!({
            "fitted": true,
            "driftEventsObserved": fitted.events(),
            "verificationsObserved": fitted.observations(),
            "basis": "Kaplan-Meier over this sweep's anchored verdicts (stale = event, fresh = censored)",
        }),
        None => json!({
            "fitted": false,
            "reason": "insufficient verification history: predictions need at least 12 anchored verdicts including 4 observed drift events",
        }),
    };

    let mut message = if stale.is_empty() {
        format!(
            "{fresh} of {} code memories still match their source. Nothing was modified or deleted.",
            nodes.len()
        )
    } else {
        format!(
            "{} of {} code memories no longer match the code they describe. They are listed in full and left untouched - review them, do not assume they are correct.",
            stale.len(),
            nodes.len()
        )
    };
    if unchecked > 0 {
        let _ = write!(
            message,
            " {unchecked} more were not checked; raise limit (max {MAX_VERIFY_LIMIT})."
        );
    }

    Ok(json!({
        "action": "verify",
        "codebase": args.codebase,
        "repoPath": repo_root.display().to_string(),
        "checked": nodes.len(),
        "checkedByType": checked_by_type,
        "totalByType": total_by_type,
        "uncheckedByType": unchecked_by_type,
        "truncated": unchecked > 0,
        "fresh": fresh,
        "stale": stale.len(),
        "unverifiable": unanchored.len(),
        "staleMemories": stale,
        "unverifiableMemories": unverifiable_memories,
        "stalenessPrediction": staleness_prediction,
        "message": message,
    }))
}
