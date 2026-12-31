use super::{
    Arc, Args, BTreeMap, BTreeSet, CausalWalkRequest, DEFAULT_SCAN_LIMIT, HashMap, HashSet,
    Identity, KnowledgeNode, NotFollowed, Ranking, Reached, Storage, Value, WalkOut,
    apply_version_range, classify_starts, core_causal_walk, describe_not_followed,
    extend_revert_ancestry, git_admissible, git_rank, git_structure, held_leads, in_scope, json,
    merge_walks, normalize_path, persist_evidence_edges, rank_causes, refusal, resolve_git_frames,
    shared_on, start_rows, strip_hook_injected_walk_defaults, upstream_note_for, walk_from,
    walk_payload, walk_storage,
};

pub async fn execute_with_authority(
    storage: &Arc<Storage>,
    args: Option<Value>,
    is_control_plane: bool,
) -> Result<Value, String> {
    let action = args
        .as_ref()
        .and_then(|a| a.get("action"))
        .and_then(Value::as_str)
        .unwrap_or("walk");

    if !is_control_plane && !matches!(action, "walk" | "blast" | "fence" | "why_not" | "prove") {
        return Err(format!(
            "unsupported retrotrace action '{action}' on agent surface; use 'walk', 'blast', 'fence', 'why_not', or 'prove'."
        ));
    }
    if !is_control_plane
        && args
            .as_ref()
            .and_then(|a| a.get("promote"))
            .and_then(Value::as_bool)
            == Some(true)
    {
        return Err(
            "retrotrace promote=true is disabled because heuristic co-occurrence is not verified causality; record verified edges via fossilize(links=[{'kind':'evidence_of','to':'<id>'}], ...)."
                .to_string(),
        );
    }

    if !matches!(
        action,
        "walk" | "blast" | "prove" | "fence" | "why_not" | "ablate"
    ) {
        return Err(format!(
            "unknown retrotrace action '{action}'; use walk, blast, prove, fence, why_not, or ablate. Use session action='codebase' or the CLI (vestige ingest-git / vestige verify) for repository ingestion or log verification."
        ));
    }

    if let Some(raw) = args.as_ref() {
        for field in [
            "github_issue",
            "githubIssue",
            "good_ref",
            "goodRef",
            "bad_ref",
            "badRef",
            "test_cmd",
            "testCmd",
        ] {
            if raw.get(field).is_some() {
                return Err(format!(
                    "unsupported retrotrace argument '{field}': this tool does not gather issues or run bisect/tests; prove bundles recorded witnesses using repoPath, commit, and out (use action='ablate' with oracle_cmd for counterfactual hunk ablation)"
                ));
            }
        }
    }
    if action == "blast"
        || (action == "walk"
            && args
                .as_ref()
                .and_then(|a| a.get("direction"))
                .and_then(Value::as_str)
                == Some("forward"))
    {
        return Ok(super::execute_forward_blast(storage, args.as_ref()));
    }
    match action {
        "prove" => {
            let filtered = strip_hook_injected_walk_defaults(args).map(|mut val| {
                if let Some(obj) = val.as_object_mut() {
                    obj.retain(|k, _| {
                        matches!(
                            k.as_str(),
                            "action" | "commit" | "repoPath" | "repo_path" | "out"
                        )
                    });
                }
                val
            });
            return super::super::receipt::execute(storage, filtered).await;
        }
        "fence" => return super::super::causal_frontier::execute_fence(storage, args).await,
        "why_not" => return super::super::causal_frontier::execute_why_not(storage, args).await,
        "ablate" => return super::super::causal_frontier::execute_ablate(args).await,
        _ => {}
    }

    if let Some(raw) = args.as_ref() {
        for field in ["repo", "commit", "out"] {
            if raw.get(field).is_some() {
                return Err(format!(
                    "retrotrace argument '{field}' is not valid for walk"
                ));
            }
        }
    }

    if crate::strata_memory::is_strata_backend(storage.as_ref()) {
        let mut result = recorded_backward_walk(storage, args.clone())?;
        super::super::causal_frontier::enrich_walk_response(storage.as_ref(), &mut result);
        if let Ok(forgotten) = super::super::forgotten_lesson::execute(storage, args).await
            && let Some(res_obj) = result.as_object_mut()
            && let Some(lessons) = forgotten
                .get("lessons")
                .or_else(|| forgotten.get("results"))
        {
            res_obj.insert("forgotten_lessons".to_string(), lessons.clone());
        }
        return Ok(result);
    }

    let args: Args = match args {
        Some(v) => serde_json::from_value(v).map_err(|e| e.to_string())?,
        None => Args::default(),
    };
    let lookback = args
        .lookback_days
        .unwrap_or(core_causal_walk::DEFAULT_LOOKBACK_DAYS)
        .clamp(1, 365);
    let promote = args.promote.unwrap_or(false);
    let scan_limit = args
        .scan_limit
        .unwrap_or(DEFAULT_SCAN_LIMIT)
        .clamp(10, 5000);
    let scope = args.scope.as_deref().unwrap_or("user").trim();
    if scope.is_empty() {
        return Err("scope must not be empty".into());
    }

    let request = CausalWalkRequest {
        scope: scope.to_string(),
        start_points: args.start_points.unwrap_or_default(),
        lookback_days: lookback,
        scan_limit,
    };
    let result = walk_storage(&**storage, &request)?;
    let contents: HashMap<String, String> = storage
        .get_all_nodes_in_scope(scope, scan_limit, 0)
        .map_err(|e| e.to_string())?
        .into_iter()
        .map(|n| (n.id, n.content))
        .collect();
    let preview_of = |id: &str| -> String {
        contents
            .get(id)
            .map_or_default(|c| c.chars().take(140).collect())
    };

    let mut causes: Vec<Value> = Vec::with_capacity(result.causes.len());
    for c in &result.causes {
        let mut v = serde_json::to_value(c).map_err(|e| e.to_string())?;
        if let Some(obj) = v.as_object_mut() {
            obj.insert(
                "score".to_string(),
                json!((c.score * 100.0).round() / 100.0),
            );
            obj.insert("content_preview".to_string(), json!(preview_of(&c.id)));
        }
        causes.push(v);
    }

    let (edges_persisted, edge_list) = if promote && !result.causes.is_empty() {
        let written = persist_evidence_edges(&**storage, &result)?;
        (written.len(), written)
    } else {
        (0, vec![])
    };
    let needs_report = result
        .needs_report
        .as_ref()
        .map(|nr| serde_json::to_value(nr).map_err(|e| e.to_string()))
        .transpose()?;
    let headline = if result.causes.is_empty() {
        "The walk refused: no anchored records from the given start points. See needs_report."
            .to_string()
    } else {
        format!(
            "Found {} suspect change record{} by exact mechanism edges from the start points; hypotheses, not proven causes.",
            result.causes.len(),
            if result.causes.len() == 1 { "" } else { "s" }
        )
    };

    Ok(json!({
        "tool": "retrotrace",
        "scope": scope,
        "preview": !promote,
        "evidence_status": "hypothesis",
        "causality_verified": false,
        "headline": headline,
        "causes": causes,
        "needs_report": needs_report,
        "rejected": result.rejected.iter().map(|r| json!({
            "id": r.id,
            "reason": r.reason,
            "shared_anchors": r.shared_anchors,
            "content_preview": preview_of(&r.id),
        })).collect::<Vec<_>>(),
        "promote": {
            "edges_persisted": edges_persisted,
            "edges": edge_list.iter().map(|(s, t)| json!([s, t])).collect::<Vec<_>>(),
            "link_type": core_causal_walk::EVIDENCE_LINK_TYPE,
        },
        "note": "retrotrace replaces backfill. Causes rank by IDF-weighted shared anchors, change-record bonus and older-first ties; scores are ranking heuristics, not probabilities of causation. Preview writes nothing; promote records evidence_of edges only.",
    }))
}

pub(super) fn duplicate_echo_original(node: &KnowledgeNode) -> Option<String> {
    if !node.tags.iter().any(|t| t == "duplicate") {
        return None;
    }
    let id = node
        .content
        .lines()
        .next()?
        .strip_prefix("duplicate of ")?
        .trim();
    (!id.is_empty() && id != node.id).then(|| id.to_string())
}

pub(crate) fn newest_original_node_id(
    storage: &Storage,
    ids: &[String],
    scope_filter: Option<&str>,
) -> Option<String> {
    let mut found: Vec<KnowledgeNode> = ids
        .iter()
        .filter_map(|id| storage.get_node(id).ok().flatten())
        .map(|node| {
            duplicate_echo_original(&node)
                .and_then(|orig| storage.get_node(&orig).ok().flatten())
                .unwrap_or(node)
        })
        .filter(|node| match scope_filter {
            Some(scope) => in_scope(storage, &node.id, scope).unwrap_or(false),
            None => true,
        })
        .collect();
    found.sort_by(|a, b| b.created_at.cmp(&a.created_at).then(a.id.cmp(&b.id)));
    found.first().map(|n| n.id.clone())
}

pub(crate) fn recorded_backward_walk(
    storage: &Arc<Storage>,
    args: Option<Value>,
) -> Result<Value, String> {
    let mut args: Args = match args {
        Some(value) => serde_json::from_value(value).map_err(|err| err.to_string())?,
        None => Args::default(),
    };
    if let Some(handle) = args
        .from_handle
        .as_deref()
        .map(str::trim)
        .filter(|h| !h.is_empty())
        .map(str::to_string)
        && storage.get_node(&handle).ok().flatten().is_none()
    {
        let resolved_direct = storage.resolve_handle(&handle);
        let ids = if !resolved_direct.ids.is_empty() {
            resolved_direct.ids
        } else if !handle.contains(':')
            && !handle.chars().any(char::is_whitespace)
            && (handle.contains('/') || handle.contains('\\') || handle.contains('.'))
        {
            storage
                .resolve_handle(&format!("file:{}", normalize_path(&handle)))
                .ids
        } else {
            resolved_direct.ids
        };
        if let Some(id) = newest_original_node_id(storage.as_ref(), &ids, None) {
            args.from_handle = Some(id);
        }
    }
    let scope = args.scope.as_deref().unwrap_or("user").trim().to_string();
    if scope.is_empty() {
        return Err("scope must not be empty".into());
    }
    let used_shorthand = expand_shorthand_intake(storage.as_ref(), &scope, &mut args);
    let scope = scope.as_str();
    let node_cap = usize::try_from(
        args.scan_limit
            .unwrap_or(DEFAULT_SCAN_LIMIT)
            .clamp(10, 5000),
    )
    .unwrap_or(10);

    let mut rows = start_rows(&args);
    let mut starts = classify_starts(storage, scope, &mut rows)?;
    let git = resolve_git_frames(storage, scope, &starts, &mut rows)?;
    for row in &mut rows {
        if row.status != "unresolved" {
            continue;
        }
        let Some(loc) = row.locator.as_ref() else {
            continue;
        };
        let norm = normalize_path(&loc.path);
        if norm.is_empty() || (!norm.contains('/') && !norm.contains('.')) {
            continue;
        }
        let handle = format!("file:{norm}");
        let ids = storage.resolve_handle(&handle).ids;
        let newest = super::super::lessons::newest_on_file(storage.as_ref(), scope, &handle)?
            .into_iter()
            .next()
            .or_else(|| newest_original_node_id(storage.as_ref(), &ids, Some(scope)));
        if let Some(id) = newest {
            if !starts.contains(&id) {
                starts.push(id.clone());
            }
            row.node_id = Some(id);
            row.status = "walked";
            row.reason = None;
        }
    }
    let walked_starts = if starts.is_empty() {
        git.anchors.clone()
    } else {
        starts.clone()
    };
    if starts.is_empty() && git.anchors.is_empty() {
        let needs_report = refusal(scope, &rows);
        let mut nodes = Vec::new();
        let mut causes = Vec::new();
        let range = apply_version_range(
            storage,
            args.start_points.as_deref(),
            &mut nodes,
            &mut causes,
        );
        let mut payload = walk_payload(
            storage,
            scope,
            &WalkOut {
                promote_requested: args.promote.unwrap_or(false),
                starts: walked_starts,
                rows,
                nodes,
                causes,
                ranking: Ranking::default(),
                not_followed: NotFollowed::default(),
                truncated: false,
                node_cap,
                needs_report: Some(needs_report),
                structure: BTreeMap::new(),
                upstream_note: None,
                ancestry_note: None,
                range,
                structural_rank: false,
            },
        );
        if used_shorthand
            && let Some(obj) = payload.as_object_mut()
            && obj.get("status").and_then(Value::as_str) != Some("needs_report")
            && obj.get("needs_report").is_none_or(Value::is_null)
        {
            obj.insert("status".to_string(), json!("clean_slate"));
        }
        return Ok(payload);
    }

    let mut walks = Vec::with_capacity(starts.len() + git.anchors.len());
    let mut truncated = false;
    let mut held: BTreeSet<HeldEdge> = BTreeSet::new();
    for start in starts.iter().chain(git.anchors.iter()) {
        let lessons = if start.starts_with("file:") {
            super::super::lessons::newest_on_file(storage.as_ref(), scope, start)?
        } else {
            Vec::new()
        };
        let walked = walk_from(storage.as_ref(), scope, start, &lessons, node_cap)?;
        truncated |= walked.truncated;
        held.extend(walked.held);
        walks.push((start.clone(), walked.reached));
    }
    let (mut nodes, mut causes) = merge_walks(&walks);
    let reached: HashSet<&str> = nodes.iter().map(|node| node.id.as_str()).collect();
    held.retain(|edge| !reached.contains(edge.upstream.as_str()));
    let ancestry_note = extend_revert_ancestry(storage, scope, &git, &mut nodes, &mut causes);
    let reached_after: HashSet<&str> = nodes.iter().map(|node| node.id.as_str()).collect();
    held.retain(|edge| !reached_after.contains(edge.upstream.as_str()));
    let held_shared = shared_on(storage, &held);
    let structural = git.active;
    let structure = if structural {
        let admissible: HashSet<String> = causes
            .iter()
            .filter(|cause| git_admissible(storage, &cause.id, &git))
            .map(|cause| cause.id.clone())
            .collect();
        causes.retain(|cause| admissible.contains(&cause.id));
        nodes.retain(|node| node.depth == 0 || admissible.contains(&node.id));
        let structure = git_structure(storage, &causes, &git);
        causes.sort_by(|a, b| {
            git_rank(storage, a, &git)
                .cmp(&git_rank(storage, b, &git))
                .then_with(|| a.id.cmp(&b.id))
        });
        structure
    } else {
        BTreeMap::new()
    };
    let upstream_note = upstream_note_for(storage, &rows, &causes);
    let range = apply_version_range(
        storage,
        args.start_points.as_deref(),
        &mut nodes,
        &mut causes,
    );
    if nodes.len() > node_cap {
        nodes.truncate(node_cap);
        truncated = true;
    }
    let kept: HashSet<&str> = nodes.iter().map(|node| node.id.as_str()).collect();
    causes.retain(|node| kept.contains(node.id.as_str()));
    let also_counted: BTreeSet<Identity> = held_shared.iter().flatten().cloned().collect();
    let ranking = rank_causes(storage, scope, &mut causes, also_counted, !structural)?;
    let mut not_followed = describe_not_followed(&held, &held_shared, &ranking);
    not_followed.held = held_leads(&held, &held_shared, &ranking, &nodes, node_cap);

    Ok(walk_payload(
        storage,
        scope,
        &WalkOut {
            promote_requested: args.promote.unwrap_or(false),
            starts: walked_starts,
            rows,
            nodes,
            causes,
            ranking,
            not_followed,
            truncated,
            node_cap,
            needs_report: None,
            structure,
            upstream_note,
            ancestry_note,
            range,
            structural_rank: structural,
        },
    ))
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct HeldEdge {
    pub(super) upstream: String,
    pub(super) from: String,
}

pub(super) struct Walked {
    pub(super) reached: Vec<Reached>,
    pub(super) truncated: bool,
    pub(super) held: BTreeSet<HeldEdge>,
}

fn expand_shorthand_intake(storage: &Storage, scope: &str, args: &mut Args) -> bool {
    use vestige_core::advanced::causal_walk::StartPoint;
    let mut used = false;
    let mut extra: Vec<StartPoint> = Vec::new();
    let push_file = |raw: &str, out: &mut Vec<StartPoint>| {
        let stripped = raw.trim().split('#').next().unwrap_or(raw).trim();
        let no_line = if let Some((h, t)) = stripped.rsplit_once(':')
            && !h.is_empty()
            && t.chars()
                .all(|c| c.is_ascii_digit() || c == '-' || c == ':')
        {
            h
        } else {
            stripped
        };
        let norm = normalize_path(no_line);
        if !norm.is_empty() {
            let sp = StartPoint::StackFrame {
                frame: norm,
                node_id: None,
            };
            if !out.contains(&sp) {
                out.push(sp);
            }
        }
    };
    if let Some(ref f) = args.file
        && !f.trim().is_empty()
    {
        used = true;
        push_file(f, &mut extra);
    }
    if let Some(ref fs_list) = args.files {
        for f in fs_list {
            if !f.trim().is_empty() {
                used = true;
                push_file(f, &mut extra);
            }
        }
    }
    if let Some(ref sym) = args.symbol {
        let s = sym.trim();
        if !s.is_empty() {
            used = true;
            let q = if s.contains(':') {
                s.to_string()
            } else {
                format!("symbol:{s}")
            };
            let ids = storage.resolve_handle(&q).ids;
            let node_id = newest_original_node_id(storage, &ids, Some(scope)).unwrap_or(q);
            extra.push(StartPoint::LoggedWrite { node_id });
        }
    }
    if let Some(ref tgt) = args.target {
        let t = tgt.trim();
        if !t.is_empty() {
            used = true;
            if t.starts_with("mem-") || t.contains(':') {
                let ids = storage.resolve_handle(t).ids;
                let node_id = newest_original_node_id(storage, &ids, Some(scope))
                    .unwrap_or_else(|| t.to_string());
                extra.push(StartPoint::LoggedWrite { node_id });
            } else if t.contains('/') || t.contains('\\') || t.contains('.') {
                push_file(t, &mut extra);
            } else {
                let q = format!("symbol:{t}");
                let ids = storage.resolve_handle(&q).ids;
                let node_id = newest_original_node_id(storage, &ids, Some(scope)).unwrap_or(q);
                extra.push(StartPoint::LoggedWrite { node_id });
            }
        }
    }
    if let Some(ref trace) = args.raw_trace
        && !trace.trim().is_empty()
    {
        used = true;
        for raw_tok in trace.split(|c: char| {
            c.is_whitespace() || matches!(c, '(' | ')' | ',' | '\'' | '"' | '[' | ']' | ';')
        }) {
            if extra.len() >= 12 {
                break;
            }
            let tok = raw_tok.trim();
            if tok.is_empty() {
                continue;
            }
            if tok.starts_with("mem-")
                && tok.len() >= 10
                && tok
                    .strip_prefix("mem-")
                    .is_some_and(|h| h.chars().all(|c| c.is_ascii_hexdigit()))
            {
                let sp = StartPoint::LoggedWrite {
                    node_id: tok.to_string(),
                };
                if !extra.contains(&sp) {
                    extra.push(sp);
                }
            } else if tok.contains('/')
                || tok.contains('\\')
                || [".rs", ".ts", ".js", ".py", ".go", ".toml", ".json", ".md"]
                    .iter()
                    .any(|ext| tok.contains(ext))
            {
                push_file(tok, &mut extra);
            }
        }
    }
    if !extra.is_empty() {
        let dest = args.start_points.get_or_insert_with(Vec::new);
        for sp in extra {
            if !dest.contains(&sp) {
                dest.push(sp);
            }
        }
    }
    used
}
