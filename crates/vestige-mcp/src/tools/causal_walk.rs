//! `causal_walk` MCP tool — bounded backward BFS over recorded causal edges,
//! plus dispatch for `fence`, `prove`, `why_not`, and `ablate`.

use chrono::{DateTime, Utc};
use serde::Deserialize;
use serde_json::{Value, json};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::auto_connect::{self, Identity, IdentityKind, RankedCandidate};
use vestige_core::advanced::causal_walk::{
    self as core_causal_walk, CausalWalkRequest, StartPoint, persist_evidence_edges, walk_storage,
};
use vestige_core::{ConnectionRecord, IngestInput, KnowledgeNode, Storage};

const CAUSAL_LINKS: &[&str] = &[
    "closed_by",
    "corrects",
    "derived_from",
    "evidence_of",
    "touched",
];
const MAX_DEPTH: u32 = 8;
const CO_TOUCH: &str = "touched";
const DEFAULT_SCAN_LIMIT: i32 = 25;
const NOT_FOLLOWED_LISTED: usize = 10;
const NOT_FOLLOWED_REASON: &str = "a touched edge records that two memories name the same exact thing, which does not carry over a second step, so a path follows at most one touched edge; these edges lead on from memories already reached over one";
const RANK_ORDER: &str = "depth, then distinct exact identities shared with the start (more first), then rarer identities first (fewer carriers in the scope), then id; hub tags are not counted";
const STRUCTURAL_RANK_ORDER: &str = "structural: reverted after the failure, then blame of the reported line, then the failing hunk, then the lessons saved on the file (newest first), then depth, then edge kind (corrects, then touched, then derived_from), then the time gap to the failure, then id";
const HOOK_INJECTED_WALK_KEYS: &[&str] = &[
    "scan_limit",
    "scanLimit",
    "detail_level",
    "detailLevel",
    "limit",
];

type IdentityRank = (Reverse<usize>, Vec<usize>);

fn symptom_node_id() -> Value {
    json!({
        "type": "string",
        "description": "Optional. The id of the memory that records this symptom. On a Strata log, stack_frame and failing_test also resolve to recorded file anchors by exact path; node_id is the failure memory whose derived_from commit is the revision blame uses. version_range bounds candidates with git rev-list and does not need its own node_id. ci_run still needs node_id."
    })
}

pub fn schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "action": { "type": "string", "enum": ["walk", "fence", "prove"], "default": "walk", "description": "'walk' follows recorded causal edges backward. 'fence' runs forward Chesterton's Fence pre-edit blame+Strata guard check. 'prove' bundles signed Reflex test witnesses." },
            "from_handle": { "type": "string", "description": "For walk/why_not: exact memory ID, or an exact handle such as commit:<sha>." },
            "expected_id": { "type": "string", "description": "For why_not: exact memory ID or handle that did not appear in the walk." },
            "targets": { "type": "array", "items": {"type": "string"}, "description": "For fence: repo-relative target paths or path:start-end ranges (e.g. ['src/auth.rs:10-40']) to check BEFORE editing." },
            "proposed_diff": { "type": "string", "description": "For fence: optional unified diff to hash with `git patch-id --stable` against reverted/rejected commit tombstones." },
            "check_working_tree": { "type": "boolean", "default": true, "description": "For fence: when proposed_diff is omitted, hash `git diff HEAD` against reverted/rejected tombstones." },
            "oracle_cmd": { "type": "string", "description": "For ablate: deterministic command that must FAIL on commit^ and PASS on commit for Halpern-Pearl hunk ablation." },
            "max_hunks": { "type": "integer", "minimum": 1, "maximum": 32, "default": 16, "description": "For ablate: maximum hunks to counterfactually ablate." },
            "commit": {"type":"string", "description":"For prove/ablate: commit/ref (default HEAD)."},
            "repoPath": {"type":"string", "description":"For prove/fence/ablate: absolute git checkout path."},
            "out": {"type":"string", "enum":["file","notes","both","none"], "description":"For prove: proof artifact destination; file is the default."},
            "scope": { "type": "string", "default": "user", "description": "Exact project namespace to walk. Defaults to user; cross-project inference is not performed." },
            "start_points": {
                "type": "array",
                "minItems": 1,
                "description": "Explicit evidence handles; at least one is required or the walk returns needs_report (it never guesses). stack_frame and failing_test resolve by exact path to file anchors ingest_repo recorded. version_range limits commit candidates to git rev-list --first-parent worked_in..broke_in in the local repo. It is not a version-name search. ci_run walks the node_id memory.",
                "items": {
                    "oneOf": [
                        {
                            "type": "object",
                            "properties": {
                                "kind": {"type": "string", "const": "failing_test"},
                                "name": {"type": "string", "description": "Test file path (repo-relative). Resolved to a recorded file anchor by exact path identity. A bare test name is not matched to a file."},
                                "node_id": symptom_node_id()
                            },
                            "required": ["kind", "name"]
                        },
                        {
                            "type": "object",
                            "properties": {
                                "kind": {"type": "string", "const": "stack_frame"},
                                "frame": {"type": "string", "description": "\"file:line\" or \"file:line:col\". Resolved to a recorded file anchor by exact path identity; the line is blamed at the failure revision."},
                                "node_id": symptom_node_id()
                            },
                            "required": ["kind", "frame"]
                        },
                        {
                            "type": "object",
                            "properties": {
                                "kind": {"type": "string", "const": "ci_run"},
                                "run_id": {"type": "string", "description": "Agent-trace run id; its failure channel (vetoed claims, touched memories) seeds the anchors."},
                                "node_id": symptom_node_id()
                            },
                            "required": ["kind", "run_id"]
                        },
                        {
                            "type": "object",
                            "properties": {
                                "kind": {"type": "string", "const": "logged_write"},
                                "node_id": {"type": "string", "description": "Memory / tool-call record id; its edges and shared entities are walked."}
                            },
                            "required": ["kind", "node_id"]
                        },
                        {
                            "type": "object",
                            "properties": {
                                "kind": {"type": "string", "const": "version_range"},
                                "worked_in": {"type": "string", "description": "Last-known-good revision (tag or SHA). Exclusive start of git rev-list --first-parent."},
                                "broke_in": {"type": "string", "description": "First-bad revision (tag or SHA). Inclusive end of git rev-list --first-parent."},
                                "repo": {"type": "string", "description": "Path to the local git repository. Nothing is fetched."},
                                "node_id": symptom_node_id()
                            },
                            "required": ["kind", "worked_in", "broke_in", "repo"]
                        }
                    ]
                }
            },
            "lookback_days": { "type": "integer", "minimum": 1, "maximum": 365, "default": 30, "description": "How far back before the failure anchor suspects may lie." },
            "promote": { "type": "boolean", "default": false, "description": "Legacy engine only: explicitly persist evidence_of trail edges after review. Default false: preview only, no graph mutation. Promotion does not verify causality. A Strata walk follows recorded edges only and records nothing." },
            "scan_limit": { "type": "integer", "minimum": 10, "maximum": 5000, "default": 25, "description": "Max records scanned in the scope." }
        }
    })
}

#[derive(Deserialize, Default)]
struct Args {
    scope: Option<String>,
    #[serde(alias = "startPoints")]
    start_points: Option<Vec<StartPoint>>,
    #[serde(alias = "lookbackDays")]
    lookback_days: Option<i64>,
    promote: Option<bool>,
    #[serde(alias = "scanLimit")]
    scan_limit: Option<i32>,
    #[serde(default, alias = "nodeId")]
    node_id: Option<String>,
    #[serde(default)]
    node: Option<String>,
    #[serde(default, alias = "loggedWrite")]
    logged_write: Option<String>,
    #[serde(default, alias = "fromHandle")]
    from_handle: Option<String>,
}

struct Reached {
    id: String,
    depth: u32,
    path: Vec<Hop>,
    start: String,
    from: Vec<String>,
}

#[derive(Clone)]
struct Hop {
    source_id: String,
    target_id: String,
    link_type: String,
}

fn strip_hook_injected_walk_defaults(args: Option<Value>) -> Option<Value> {
    args.map(|mut value| {
        if let Some(map) = value.as_object_mut() {
            for key in HOOK_INJECTED_WALK_KEYS {
                map.remove(*key);
            }
        }
        value
    })
}

pub async fn execute(storage: &Arc<Storage>, args: Option<Value>) -> Result<Value, String> {
    execute_with_authority(storage, args, false).await
}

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

    if !is_control_plane && !matches!(action, "walk" | "fence" | "prove") {
        return Err(format!(
            "unsupported causal_walk action '{action}' on agent surface; use 'walk', 'fence', or 'prove'."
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
            "causal_walk promote=true is disabled because heuristic co-occurrence is not verified causality; record verified edges via remember(links=[{'kind':'evidence_of','to':'<id>'}], ...)."
                .to_string(),
        );
    }

    if !matches!(action, "walk" | "prove" | "fence" | "why_not" | "ablate") {
        return Err(format!(
            "unknown causal_walk action '{action}'; use walk, prove, fence, why_not, or ablate. Repository ingest_repo/verify use session action='codebase' with the native payload in params; log verification uses precedent query='verify_log'"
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
                    "unsupported causal_walk argument '{field}': this tool does not gather issues or run bisect/tests; prove bundles recorded witnesses using repoPath, commit, and out (use action='ablate' with oracle_cmd for counterfactual hunk ablation)"
                ));
            }
        }
    }
    match action {
        "prove" => {
            return super::receipt::execute(storage, strip_hook_injected_walk_defaults(args)).await;
        }
        "fence" => return super::causal_frontier::execute_fence(storage, args).await,
        "why_not" => return super::causal_frontier::execute_why_not(storage, args).await,
        "ablate" => return super::causal_frontier::execute_ablate(args).await,
        _ => {}
    }

    if let Some(raw) = args.as_ref() {
        for field in ["repo", "repoPath", "commit", "out"] {
            if raw.get(field).is_some() {
                return Err(format!(
                    "causal_walk argument '{field}' is not valid for walk"
                ));
            }
        }
    }

    if crate::strata_memory::is_strata_backend(storage.as_ref()) {
        let mut result = recorded_backward_walk(storage, args.clone())?;
        super::causal_frontier::enrich_walk_response(storage.as_ref(), &mut result);
        if let Ok(forgotten) = super::forgotten_lesson::execute(storage, args).await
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
        "tool": "causal_walk",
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
        "note": "causal_walk replaces backfill (still dispatchable as a hidden alias). Causes rank by IDF-weighted shared anchors, change-record bonus and older-first ties; scores are ranking heuristics, not probabilities of causation. Preview writes nothing; promote records evidence_of edges only.",
    }))
}

fn duplicate_echo_original(node: &KnowledgeNode) -> Option<String> {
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

fn newest_original_node_id(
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
    let scope = args.scope.as_deref().unwrap_or("user").trim();
    if scope.is_empty() {
        return Err("scope must not be empty".into());
    }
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
        let newest = super::lessons::newest_on_file(storage.as_ref(), scope, &handle)?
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
        return Ok(walk_payload(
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
        ));
    }

    let mut walks = Vec::with_capacity(starts.len() + git.anchors.len());
    let mut truncated = false;
    let mut held: BTreeSet<HeldEdge> = BTreeSet::new();
    for start in starts.iter().chain(git.anchors.iter()) {
        let lessons = if start.starts_with("file:") {
            super::lessons::newest_on_file(storage.as_ref(), scope, start)?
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
struct HeldEdge {
    upstream: String,
    from: String,
}

struct Walked {
    reached: Vec<Reached>,
    truncated: bool,
    held: BTreeSet<HeldEdge>,
}

fn walk_from(
    storage: &Storage,
    scope: &str,
    start_id: &str,
    lessons: &[String],
    node_cap: usize,
) -> Result<Walked, String> {
    let mut reached = vec![Reached {
        id: start_id.to_string(),
        depth: 0,
        path: Vec::new(),
        start: start_id.to_string(),
        from: Vec::new(),
    }];
    let mut listed = HashSet::from([start_id.to_string()]);
    let mut expanded = HashSet::from([(start_id.to_string(), false)]);
    let mut queue = VecDeque::from([(start_id.to_string(), 0u32, Vec::new(), false)]);
    let mut held: BTreeSet<HeldEdge> = BTreeSet::new();
    let mut truncated = false;
    // A lesson names its file in a tag, not in an edge. It counts as the path's one touched step.
    for lesson in lessons {
        if reached.len() >= node_cap {
            truncated = true;
            break;
        }
        if !listed.insert(lesson.clone()) {
            continue;
        }
        let path = vec![Hop {
            source_id: lesson.clone(),
            target_id: start_id.to_string(),
            link_type: CO_TOUCH.to_string(),
        }];
        expanded.insert((lesson.clone(), true));
        queue.push_back((lesson.clone(), 1, path.clone(), true));
        reached.push(Reached {
            id: lesson.clone(),
            depth: 1,
            path,
            start: start_id.to_string(),
            from: Vec::new(),
        });
    }

    while let Some((current, depth, path, used_touch)) = queue.pop_front() {
        if depth >= MAX_DEPTH {
            if has_admissible_cause(storage, &current, scope, used_touch, &listed)? {
                truncated = true;
            }
            continue;
        }
        let mut steps = Vec::new();
        for (upstream, edge) in upstream_causal(storage, &current)? {
            let co_touch = edge.link_type == CO_TOUCH;
            if co_touch && used_touch {
                if in_scope(storage, &upstream, scope)? {
                    held.insert(HeldEdge {
                        upstream,
                        from: current.clone(),
                    });
                }
                continue;
            }
            steps.push((
                upstream,
                Hop {
                    source_id: edge.source_id,
                    target_id: edge.target_id,
                    link_type: edge.link_type,
                },
                co_touch,
            ));
        }
        for (upstream, hop) in child_corrections(storage, &current)? {
            steps.push((upstream, hop, false));
        }
        for (upstream, hop, co_touch) in steps {
            let next_used = used_touch || co_touch;
            if expanded.contains(&(upstream.clone(), false))
                || (next_used && expanded.contains(&(upstream.clone(), true)))
                || !in_scope(storage, &upstream, scope)?
            {
                continue;
            }
            let unlisted = !listed.contains(upstream.as_str());
            if unlisted && reached.len() >= node_cap {
                truncated = true;
                break;
            }
            expanded.insert((upstream.clone(), next_used));
            let mut next_path = path.clone();
            next_path.push(hop);
            let next_depth = depth + 1;
            queue.push_back((upstream.clone(), next_depth, next_path.clone(), next_used));
            if unlisted {
                listed.insert(upstream.clone());
                reached.push(Reached {
                    id: upstream,
                    depth: next_depth,
                    path: next_path,
                    start: start_id.to_string(),
                    from: Vec::new(),
                });
            }
        }
        if reached.len() >= node_cap {
            for (pending, _, _, pending_used) in &queue {
                if has_admissible_cause(storage, pending, scope, *pending_used, &listed)? {
                    truncated = true;
                    break;
                }
            }
            break;
        }
    }
    held.retain(|edge| !listed.contains(edge.upstream.as_str()));
    Ok(Walked {
        reached,
        truncated,
        held,
    })
}

pub(crate) fn salience_candidate_ids(
    storage: &Storage,
    scope: &str,
    trigger_id: &str,
    node_cap: usize,
) -> Result<Vec<String>, String> {
    Ok(walk_from(storage, scope, trigger_id, &[], node_cap)?
        .reached
        .into_iter()
        .filter(|node| node.depth > 0)
        .map(|node| node.id)
        .collect())
}

fn absorb_walk_node(into: &mut BTreeMap<String, Reached>, start: &str, node: &Reached) {
    match into.get_mut(&node.id) {
        Some(existing) => {
            if !existing.from.iter().any(|from| from == start) {
                existing.from.push(start.to_string());
            }
            if node.depth < existing.depth {
                existing.depth = node.depth;
                existing.path.clone_from(&node.path);
                existing.start.clone_from(&node.start);
            }
        }
        None => {
            into.insert(
                node.id.clone(),
                Reached {
                    id: node.id.clone(),
                    depth: node.depth,
                    path: node.path.clone(),
                    start: node.start.clone(),
                    from: vec![start.to_string()],
                },
            );
        }
    }
}

fn merge_walks(walks: &[(String, Vec<Reached>)]) -> (Vec<Reached>, Vec<Reached>) {
    let mut nodes = BTreeMap::new();
    let mut causes = BTreeMap::new();
    for (start, reached) in walks {
        for node in reached {
            absorb_walk_node(&mut nodes, start, node);
            if node.depth > 0 {
                absorb_walk_node(&mut causes, start, node);
            }
        }
    }
    let order = |map: BTreeMap<String, Reached>| {
        let mut rows: Vec<Reached> = map.into_values().collect();
        rows.sort_by(|a, b| a.depth.cmp(&b.depth).then_with(|| a.id.cmp(&b.id)));
        rows
    };
    (order(nodes), order(causes))
}

struct Evidence {
    shared: Vec<(Identity, usize)>,
    count: usize,
    hub_tags: Vec<(Identity, usize)>,
}

#[derive(Default)]
struct Ranking {
    scope_size: usize,
    evidence: BTreeMap<String, Evidence>,
    carriers: BTreeMap<Identity, usize>,
}

impl Ranking {
    fn carried_by(&self, identity: &Identity) -> usize {
        self.carriers.get(identity).copied().unwrap_or(0)
    }

    fn is_hub(&self, identity: &Identity) -> bool {
        identity.kind == IdentityKind::Tag
            && auto_connect::is_hub_tag(self.carried_by(identity), self.scope_size)
    }
}

fn identities_of(storage: &Arc<Storage>, id: &str) -> Result<BTreeSet<Identity>, String> {
    Ok(storage
        .get_node(id)
        .map_err(|err| err.to_string())?
        .map_or_default(|node| {
            auto_connect::extract_identities(&node.content, &node.tags)
                .into_iter()
                .collect()
        }))
}

fn rank_causes(
    storage: &Arc<Storage>,
    scope: &str,
    causes: &mut [Reached],
    also_counted: BTreeSet<Identity>,
    reorder: bool,
) -> Result<Ranking, String> {
    if causes.is_empty() {
        return Ok(Ranking::default());
    }
    let mut of_start: BTreeMap<String, BTreeSet<Identity>> = BTreeMap::new();
    for cause in causes.iter() {
        if !of_start.contains_key(&cause.start) {
            of_start.insert(cause.start.clone(), identities_of(storage, &cause.start)?);
        }
    }
    let mut wanted = also_counted;
    wanted.extend(of_start.values().flatten().cloned());
    let scan = auto_connect::scan_scope(storage.as_ref(), scope, &wanted)?;
    let recorded: BTreeMap<&str, &[Identity]> = scan
        .holders
        .iter()
        .map(|holder| (holder.id.as_str(), holder.identities.as_slice()))
        .collect();
    let mut ranking = Ranking {
        scope_size: scan.scope_size,
        evidence: BTreeMap::new(),
        carriers: scan.carriers(),
    };

    let nothing = BTreeSet::new();
    let mut strength: Option<BTreeMap<String, IdentityRank>> = reorder.then(BTreeMap::new);
    for cause in causes.iter() {
        let start = of_start.get(&cause.start).unwrap_or(&nothing);
        let mut shared: Vec<(Identity, usize)> = Vec::new();
        let mut hub_tags: Vec<(Identity, usize)> = Vec::new();
        for identity in recorded.get(cause.id.as_str()).copied().unwrap_or_default() {
            if !start.contains(identity) {
                continue;
            }
            let carried_by = ranking.carried_by(identity);
            if ranking.is_hub(identity) {
                hub_tags.push((identity.clone(), carried_by));
            } else {
                shared.push((identity.clone(), carried_by));
            }
        }
        let candidate = RankedCandidate {
            id: cause.id.clone(),
            shared,
        };
        let (count, rarity) = candidate.strength();
        ranking.evidence.insert(
            cause.id.clone(),
            Evidence {
                count: count.0,
                shared: candidate.shared,
                hub_tags,
            },
        );
        if let Some(strength) = strength.as_mut() {
            strength.insert(cause.id.clone(), (count, rarity));
        }
    }
    if let Some(strength) = strength.as_ref() {
        causes.sort_by(|a, b| {
            a.depth
                .cmp(&b.depth)
                .then_with(|| strength.get(&a.id).cmp(&strength.get(&b.id)))
                .then_with(|| a.id.cmp(&b.id))
        });
    }
    Ok(ranking)
}

#[derive(Default)]
struct NotFollowed {
    edges: usize,
    memories: usize,
    shared: Vec<(Identity, usize, usize)>,
    no_counted_identity: usize,
    held: Vec<HeldLead>,
}

struct HeldLead {
    upstream: String,
    from: String,
    from_depth: u32,
    shared: Vec<(Identity, usize)>,
}

fn held_leads(
    held: &BTreeSet<HeldEdge>,
    held_shared: &[BTreeSet<Identity>],
    ranking: &Ranking,
    nodes: &[Reached],
    cap: usize,
) -> Vec<HeldLead> {
    let depth_of: BTreeMap<&str, u32> = nodes
        .iter()
        .map(|node| (node.id.as_str(), node.depth))
        .collect();
    let mut best: BTreeMap<&str, HeldLead> = BTreeMap::new();
    for (edge, shared) in held.iter().zip(held_shared) {
        let Some(&from_depth) = depth_of.get(edge.from.as_str()) else {
            continue;
        };
        let mut shared: Vec<(Identity, usize)> = shared
            .iter()
            .filter(|identity| !ranking.is_hub(identity))
            .map(|identity| (identity.clone(), ranking.carried_by(identity)))
            .collect();
        shared.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        let candidate = HeldLead {
            upstream: edge.upstream.clone(),
            from: edge.from.clone(),
            from_depth,
            shared,
        };
        let better = match best.get(edge.upstream.as_str()) {
            None => true,
            Some(current) => {
                (
                    candidate.from_depth,
                    Reverse(candidate.shared.len()),
                    &candidate.from,
                ) < (
                    current.from_depth,
                    Reverse(current.shared.len()),
                    &current.from,
                )
            }
        };
        if better {
            best.insert(edge.upstream.as_str(), candidate);
        }
    }
    let mut out: Vec<HeldLead> = best.into_values().collect();
    out.sort_by(|a, b| {
        (a.from_depth, Reverse(a.shared.len()), &a.upstream).cmp(&(
            b.from_depth,
            Reverse(b.shared.len()),
            &b.upstream,
        ))
    });
    out.truncate(cap);
    out
}

fn shared_on(storage: &Arc<Storage>, held: &BTreeSet<HeldEdge>) -> Vec<BTreeSet<Identity>> {
    let mut identities: BTreeMap<&str, BTreeSet<Identity>> = BTreeMap::new();
    for id in held
        .iter()
        .flat_map(|edge| [edge.upstream.as_str(), edge.from.as_str()])
    {
        identities
            .entry(id)
            .or_insert_with(|| identities_of(storage, id).unwrap_or_default());
    }
    held.iter()
        .map(|edge| {
            match (
                identities.get(edge.upstream.as_str()),
                identities.get(edge.from.as_str()),
            ) {
                (Some(upstream), Some(from)) => upstream.intersection(from).cloned().collect(),
                _ => BTreeSet::new(),
            }
        })
        .collect()
}

fn describe_not_followed(
    held: &BTreeSet<HeldEdge>,
    held_shared: &[BTreeSet<Identity>],
    ranking: &Ranking,
) -> NotFollowed {
    let mut on: BTreeMap<&Identity, usize> = BTreeMap::new();
    let mut no_counted_identity = 0usize;
    for shared in held_shared {
        let mut any = false;
        for identity in shared.iter().filter(|identity| !ranking.is_hub(identity)) {
            *on.entry(identity).or_insert(0) += 1;
            any = true;
        }
        if !any {
            no_counted_identity += 1;
        }
    }
    let mut shared: Vec<(Identity, usize, usize)> = on
        .into_iter()
        .map(|(identity, edges)| (identity.clone(), ranking.carried_by(identity), edges))
        .collect();
    shared.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
    NotFollowed {
        edges: held.len(),
        memories: held
            .iter()
            .map(|edge| edge.upstream.as_str())
            .collect::<BTreeSet<_>>()
            .len(),
        shared,
        no_counted_identity,
        held: Vec::new(),
    }
}

struct StartRow {
    index: Option<usize>,
    kind: &'static str,
    label: String,
    node_id: Option<String>,
    status: &'static str,
    reason: Option<String>,
    locator: Option<PathLoc>,
}

#[derive(Clone)]
struct PathLoc {
    path: String,
    line: Option<u32>,
}

impl StartRow {
    fn json(&self) -> Value {
        json!({
            "index": self.index,
            "kind": self.kind,
            "label": self.label,
            "node_id": self.node_id,
            "status": self.status,
            "reason": self.reason,
        })
    }
}

struct WalkOut {
    promote_requested: bool,
    starts: Vec<String>,
    rows: Vec<StartRow>,
    nodes: Vec<Reached>,
    causes: Vec<Reached>,
    ranking: Ranking,
    not_followed: NotFollowed,
    truncated: bool,
    node_cap: usize,
    needs_report: Option<Value>,
    structure: BTreeMap<String, Value>,
    upstream_note: Option<String>,
    range: Option<Value>,
    ancestry_note: Option<String>,
    structural_rank: bool,
}

fn start_rows(args: &Args) -> Vec<StartRow> {
    let mut rows = Vec::new();
    for handle in [
        &args.node_id,
        &args.node,
        &args.logged_write,
        &args.from_handle,
    ] {
        if let Some(id) = nonempty(handle.as_deref()) {
            rows.push(StartRow {
                index: None,
                kind: "logged_write",
                label: format!("logged_write {id}"),
                node_id: Some(id),
                status: "pending",
                reason: None,
                locator: None,
            });
        }
    }
    for (index, point) in args.start_points.iter().flatten().enumerate() {
        rows.push(StartRow {
            index: Some(index),
            kind: point.kind(),
            label: point.label(),
            node_id: point.record_id().map(str::to_string),
            status: "pending",
            reason: None,
            locator: locator_of(point),
        });
    }
    rows
}

fn classify_starts(
    storage: &Arc<Storage>,
    scope: &str,
    rows: &mut [StartRow],
) -> Result<Vec<String>, String> {
    let mut seen: HashSet<String> = HashSet::new();
    let mut walkable = Vec::new();
    for row in rows {
        let Some(id) = row.node_id.clone() else {
            if row.locator.is_some() {
                row.status = "pending";
            } else {
                row.status = "unresolved";
                row.reason = Some(format!(
                    "this {} start point carries no node_id; the walk begins at a recorded node, so add node_id (the id of the memory that records this symptom)",
                    row.kind
                ));
            }
            continue;
        };
        if !seen.insert(id.clone()) {
            row.status = "duplicate";
            row.reason = Some("names a node an earlier start point already walks".to_string());
        } else if !in_scope(storage.as_ref(), &id, scope)? {
            row.status = "not_in_scope";
            let actual_scopes: Vec<&str> = ["user", "project", "global"]
                .into_iter()
                .filter(|sc| *sc != scope && in_scope(storage.as_ref(), &id, sc).unwrap_or(false))
                .collect();
            let hint = if let Some(first_scope) = actual_scopes.first() {
                format!(
                    "; node is recorded in scope {} — pass scope='{first_scope}' to walk it",
                    actual_scopes.join("/")
                )
            } else {
                String::new()
            };
            row.reason = Some(format!("node is not recorded in scope '{scope}'{hint}"));
        } else {
            row.status = "walked";
            walkable.push(id);
        }
    }
    Ok(walkable)
}

fn refusal(scope: &str, rows: &[StartRow]) -> Value {
    let file_miss = rows.iter().any(|row| {
        row.reason
            .as_deref()
            .is_some_and(|reason| reason.starts_with("no recorded file anchor"))
    });
    let (missing, detail) = if rows.is_empty() {
        (
            "node_id",
            "no start point given; causal_walk does not guess. Pass start_points with a node_id on at least one start point (any kind), or a logged_write start point".to_string(),
        )
    } else if file_miss && rows.iter().all(|row| row.node_id.is_none()) {
        (
            "file",
            rows.iter()
                .find_map(|row| row.reason.clone())
                .unwrap_or_else(|| "no recorded file anchor matches the path".to_string()),
        )
    } else if rows.iter().all(|row| row.node_id.is_none()) {
        (
            "node_id",
            "no start point carries a node_id. The walk begins at a recorded node, so add node_id (the id of the memory that records the symptom) to any start point, for example {\"kind\":\"stack_frame\",\"frame\":\"src/a.rs:10\",\"node_id\":\"mem-...\"}. A stack_frame or failing_test that names a repo-relative path resolves without node_id once ingest_repo has recorded that file.".to_string(),
        )
    } else {
        (
            "node",
            format!(
                "no start node is recorded in scope '{scope}'; pass the scope the symptom was written to"
            ),
        )
    };
    json!({
        "missing": [missing],
        "detail": detail,
        "unresolved_start_points": rows
            .iter()
            .filter(|row| row.status != "walked")
            .map(StartRow::json)
            .collect::<Vec<_>>(),
    })
}

fn nonempty(value: Option<&str>) -> Option<String> {
    value
        .map(str::trim)
        .filter(|id| !id.is_empty())
        .map(str::to_string)
}

fn in_scope(storage: &Storage, id: &str, scope: &str) -> Result<bool, String> {
    storage
        .node_is_in_scope(id, scope)
        .map_err(|err| err.to_string())
}

fn has_admissible_cause(
    storage: &Storage,
    node_id: &str,
    scope: &str,
    used_touch: bool,
    listed: &HashSet<String>,
) -> Result<bool, String> {
    for (upstream, edge) in upstream_causal(storage, node_id)? {
        if !(listed.contains(upstream.as_str()) || (used_touch && edge.link_type == CO_TOUCH))
            && in_scope(storage, &upstream, scope)?
        {
            return Ok(true);
        }
    }
    for (upstream, _) in child_corrections(storage, node_id)? {
        if !listed.contains(upstream.as_str()) && in_scope(storage, &upstream, scope)? {
            return Ok(true);
        }
    }
    Ok(false)
}

fn child_corrections(storage: &Storage, node_id: &str) -> Result<Vec<(String, Hop)>, String> {
    let edges = storage
        .get_connections_for_memory(node_id)
        .map_err(|err| err.to_string())?;
    let mut children: Vec<String> = edges
        .into_iter()
        .filter(|e| {
            e.link_type == "derived_from" && e.target_id == node_id && e.source_id != node_id
        })
        .map(|e| e.source_id)
        .collect();
    children.sort();
    children.dedup();
    let mut out = Vec::new();
    for child in children {
        let child_edges = storage
            .get_connections_for_memory(&child)
            .map_err(|err| err.to_string())?;
        for edge in child_edges {
            if edge.link_type == "corrects" && edge.source_id == child && edge.target_id != node_id
            {
                out.push((
                    edge.target_id.clone(),
                    Hop {
                        source_id: edge.source_id,
                        target_id: edge.target_id,
                        link_type: edge.link_type,
                    },
                ));
            }
        }
    }
    out.sort_by(|left, right| left.0.cmp(&right.0));
    out.dedup_by(|left, right| left.0 == right.0);
    Ok(out)
}

/// Which end of a recorded causal edge is upstream of `node_id`, if the edge
/// leads upstream from it at all.
///
/// An edge is stored the way its writer names it, so the earlier record is
/// not always the source:
///
/// - `A derived_from B` (a link declared at save, a GhostLink weave): A came
///   from B, so from A the walk goes to B. The same edge seen from B leads
///   downstream, to something built on B, and is not followed.
/// - `E evidence_of S`, `I closed_by F`, `C touched S`: the source is the
///   earlier record, so from the target the walk goes to the source.
///
/// 4.1.0 followed every kind from target to source. For `derived_from` that
/// reported the memories derived from a symptom as its causes and never
/// reached what the symptom itself derives from.
pub(crate) fn upstream_end<'a>(
    edge: &'a vestige_core::ConnectionRecord,
    node_id: &str,
) -> Option<&'a str> {
    vestige_core::causal::upstream_end(&edge.link_type, &edge.source_id, &edge.target_id, node_id)
}

fn upstream_causal(
    storage: &Storage,
    node_id: &str,
) -> Result<Vec<(String, ConnectionRecord)>, String> {
    let mut out: Vec<(String, ConnectionRecord)> = storage
        .get_connections_for_memory(node_id)
        .map_err(|err| err.to_string())?
        .into_iter()
        .filter_map(|edge| {
            let upstream = upstream_end(&edge, node_id)?.to_string();
            Some((upstream, edge))
        })
        .collect();
    out.sort_by(|a, b| (&a.1.link_type, &a.0).cmp(&(&b.1.link_type, &b.0)));
    Ok(out)
}

fn walk_payload(storage: &Arc<Storage>, scope: &str, walk: &WalkOut) -> Value {
    let node_json = |node: &Reached| {
        let mut row = json!({
            "id": node.id,
            "depth": node.depth,
            "content": content_of(storage, &node.id),
            "path": node.path.iter().map(|hop| json!({
                "source_id": hop.source_id,
                "target_id": hop.target_id,
                "link_type": hop.link_type,
            })).collect::<Vec<_>>(),
            "from": node.from,
        });
        if let (Some(structure), Some(obj)) = (walk.structure.get(&node.id), row.as_object_mut()) {
            obj.insert("structure".to_string(), structure.clone());
        }
        row
    };
    let with_carriers = |entries: &[(Identity, usize)]| -> Vec<Value> {
        entries
            .iter()
            .map(|(identity, carriers)| {
                json!({ "identity": identity.to_string(), "carriers": carriers })
            })
            .collect()
    };
    let cause_json = |(index, node): (usize, &Reached)| {
        let mut value = node_json(node);
        if let Some(obj) = value.as_object_mut() {
            obj.insert("rank".to_string(), json!(index + 1));
            if let Some(evidence) = walk.ranking.evidence.get(&node.id) {
                obj.insert("start".to_string(), json!(node.start));
                obj.insert("shared_count".to_string(), json!(evidence.count));
                obj.insert(
                    "joined_on".to_string(),
                    json!(with_carriers(&evidence.shared)),
                );
                obj.insert(
                    "not_counted_hub_tags".to_string(),
                    json!(with_carriers(&evidence.hub_tags)),
                );
            }
        }
        value
    };
    let ranking = (!walk.causes.is_empty()).then(|| {
        json!({
            "order": if walk.structural_rank { STRUCTURAL_RANK_ORDER } else { RANK_ORDER },
            "scope_size": walk.ranking.scope_size,
            "joined_on": "per cause: the exact identities it records that its start records too, each with its carriers out of scope_size; a depth-1 cause is linked to the start itself, a deeper one is only compared with it",
            "touched": "a path follows lineage edges (derived_from, evidence_of, closed_by) freely and at most one touched edge",
            "evidence_status": "hypothesis",
        })
    });
    let not_followed = (walk.not_followed.edges > 0).then(|| {
        json!({
            "touched_edges": walk.not_followed.edges,
            "memories": walk.not_followed.memories,
            "shared": walk
                .not_followed
                .shared
                .iter()
                .take(NOT_FOLLOWED_LISTED)
                .map(|(identity, carriers, edges)| {
                    json!({ "identity": identity.to_string(), "carriers": carriers, "edges": edges })
                })
                .collect::<Vec<_>>(),
            "shared_identities": walk.not_followed.shared.len(),
            "no_counted_identity": walk.not_followed.no_counted_identity,
            "scope_size": walk.ranking.scope_size,
            "reason": NOT_FOLLOWED_REASON,
            "held": walk.not_followed.held.iter().map(|lead| json!({
                "memory": lead.upstream,
                "from": lead.from,
                "depth": lead.from_depth + 1,
                "shared": with_carriers(&lead.shared),
                "content": content_of(storage, &lead.upstream),
            })).collect::<Vec<_>>(),
            "held_note": "the memories behind those edges, one touched edge beyond a reached memory, in the order the causes use; not ranked with them and not followed. A tool that tests hypotheses may try them after the causes",
        })
    });
    let empty = (walk.needs_report.is_none() && walk.causes.is_empty())
        .then(|| why_empty(storage, scope, &walk.starts));
    let empty_because = empty.as_ref().map(|(why, _)| {
        let mut text = match &walk.upstream_note {
            Some(note) => format!("{why}. {note}"),
            None => why.clone(),
        };
        if let Some(note) = &walk.ancestry_note {
            text = format!("{text}. {note}");
        }
        text
    });
    let ingest_hints = build_ingest_hints(walk, scope);
    let walk_status = if walk.needs_report.is_some() {
        "needs_report"
    } else if walk.causes.is_empty() {
        "no_causes"
    } else {
        "completed"
    };
    let causes_json: Vec<Value> = walk.causes.iter().enumerate().map(cause_json).collect();
    let vwc1 = super::wire_codec::format_vwc1_chain(
        walk.starts.first().map_or("none", String::as_str),
        if walk.truncated { "PARTIAL" } else { "EXACT" },
        &causes_json,
    );
    json!({
        "tool": "causal_walk",
        "status": walk_status,
        "vwc1": vwc1,
        "scope": scope,
        "direction": "backward",
        "emptyBecause": empty_because,
        "incomingEdges": empty.map(|(_, edges)| edges),
        "promote": {
            "requested": walk.promote_requested,
            "edges_persisted": 0,
            "note": "A recorded walk follows only edges the log already holds, so there is no inferred trail to record; promote=true changes nothing here.",
        },
        "start": walk.starts.first(),
        "starts": walk.starts,
        "start_points": walk.rows.iter().map(StartRow::json).collect::<Vec<_>>(),
        "truncated": walk.truncated,
        "bounds": { "max_depth": MAX_DEPTH, "max_nodes": walk.node_cap },
        "nodes": walk.nodes.iter().map(&node_json).collect::<Vec<_>>(),
        "causes": causes_json,
        "ranking": ranking,
        "not_followed": not_followed,
        "needs_report": walk.needs_report,
        "ingest_hints": ingest_hints,
        "upstreamSkipped": walk.upstream_note,
        "ancestrySkipped": walk.ancestry_note,
        "range": walk.range,
        "note": "Backward BFS over recorded causal edges only, plus the newest lessons saved on a start file, from every start node and from file or package anchors a stack_frame or failing_test resolved. From a memory to what it is derived_from, along corrects (a git revert to the commit it names, or a lesson to the failure), and to the records that are evidence_of it, that it closed, or that touched it. A path follows lineage freely and at most one touched edge; not_followed counts the rest. When a frame, package anchor, or failure revision resolved, rank is structural (reverted after the failure, blame of the line, hunk, hop, edge kind). Otherwise rank is depth, then exact identities shared with the start. A node_id on any start point names the recorded symptom.",
    })
}

fn build_ingest_hints(walk: &WalkOut, scope: &str) -> Option<Vec<Value>> {
    let mut hints = Vec::new();
    let unresolved_files: Vec<&str> = walk
        .rows
        .iter()
        .filter(|row| {
            matches!(row.kind, "stack_frame" | "failing_test")
                && row.status != "resolved"
                && row.status != "walked"
        })
        .filter_map(|row| row.locator.as_ref().map(|loc| loc.path.as_str()))
        .collect();
    if !unresolved_files.is_empty() {
        hints.push(json!({
            "code": "missing_file_anchor",
            "paths": unresolved_files,
            "action": format!(
                "Run session(action='codebase', params={{'action':'ingest_repo','repo_path':'<repo>','scope':'{scope}'}}) or save memories with files=[...] so stack_frame/failing_test resolves to exact file: anchors."
            ),
        }));
    }
    if walk.not_followed.edges > 0 {
        hints.push(json!({
            "code": "touched_edge_cap",
            "blocked_edges": walk.not_followed.edges,
            "blocked_memories": walk.not_followed.memories,
            "action": "Memories stopped behind the 1-touched-edge cap. Pass repo_path + explicit links=[{'kind':'derived_from'|'evidence_of'|'closes','to':'<id>'}] on remember(action='save') so causal_walk traverses full lineage depth.",
        }));
    }
    if walk.causes.is_empty() && walk.needs_report.is_none() {
        hints.push(json!({
            "code": "no_upstream_lineage",
            "action": "Install git hooks (`vestige init --git-hooks`) and pass repo_path + files + links on remember(action='save') so commits, test witnesses, failures, and fixes form a traversable backward chain.",
        }));
    }
    (!hints.is_empty()).then_some(hints)
}

fn why_empty(storage: &Arc<Storage>, scope: &str, starts: &[String]) -> (String, Value) {
    let mut other_scope = 0usize;
    let mut downstream = 0usize;
    let mut non_causal: BTreeMap<String, usize> = BTreeMap::new();
    for start in starts {
        let Ok(edges) = storage.get_connections_for_memory(start) else {
            continue;
        };
        for edge in edges {
            if edge.source_id == edge.target_id {
                continue;
            }
            if let Some(upstream) = upstream_end(&edge, start) {
                if !in_scope(storage.as_ref(), upstream, scope).unwrap_or(false) {
                    other_scope += 1;
                }
            } else if CAUSAL_LINKS.contains(&edge.link_type.as_str()) {
                downstream += 1;
            } else if edge.target_id == *start {
                *non_causal.entry(edge.link_type).or_default() += 1;
            }
        }
    }
    let mut why = format!(
        "no recorded causal edge (closed_by, corrects, derived_from, evidence_of, touched) leads upstream from the start node{} in scope '{scope}'",
        if starts.len() == 1 { "" } else { "s" }
    );
    if other_scope > 0 {
        let _ = write!(
            why,
            "; {other_scope} causal edge(s) lead upstream into another scope, which this walk does not cross"
        );
    }
    if downstream > 0 {
        let _ = write!(
            why,
            "; {downstream} causal edge(s) lead downstream from here (to memories that came after), which a backward walk does not follow"
        );
    }
    if !non_causal.is_empty() {
        let kinds: Vec<String> = non_causal
            .iter()
            .map(|(kind, count)| format!("{count} {kind}"))
            .collect();
        let _ = write!(
            why,
            "; incoming edges that are not causal: {}",
            kinds.join(", ")
        );
    }
    why.push_str(". A cause becomes walkable once the symptom records a link to it: save the symptom with links [{kind: 'derived_from', to: <cause id>}], or save the evidence with links [{kind: 'evidence_of', to: <symptom id>}].");
    (
        why,
        json!({
            "causalFromOtherScopes": other_scope,
            "causalDownstream": downstream,
            "nonCausal": non_causal,
        }),
    )
}

struct GitQuery {
    anchors: Vec<String>,
    files: Vec<String>,
    line: Option<u32>,
    failure_commit_id: Option<String>,
    failure_time: Option<DateTime<Utc>>,
    blame_shas: HashSet<String>,
    failure_sha: Option<String>,
    root: Option<PathBuf>,
    active: bool,
}

struct Revision {
    id: String,
    sha: String,
    time: DateTime<Utc>,
    root: Option<PathBuf>,
}

fn resolve_git_frames(
    storage: &Arc<Storage>,
    scope: &str,
    starts: &[String],
    rows: &mut [StartRow],
) -> Result<GitQuery, String> {
    let recorded = file_anchors_in_scope(storage, scope)?;
    let recorded_packages = package_anchors_in_scope(storage, scope)?;
    let mut anchors = Vec::new();
    let mut anchor_seen = HashSet::new();
    let mut files = Vec::new();
    let mut file_seen = HashSet::new();
    let mut line = None;
    for row in rows {
        let Some(loc) = row.locator.clone() else {
            continue;
        };
        let package = recorded_package(&loc.path, &recorded_packages);
        let matched = match_paths(&loc.path, &recorded);
        if matched.is_empty() && package.is_none() {
            if row.status == "pending" {
                row.status = "unresolved";
                row.reason = Some(file_miss_reason(&loc));
            }
            continue;
        }
        if row.status == "pending" {
            row.status = "walked";
            row.reason = None;
        }
        if line.is_none() {
            line = loc.line;
        }
        if let Some(package) = package
            && anchor_seen.insert(package.clone())
        {
            anchors.push(package);
        }
        for (anchor, path) in matched {
            if file_seen.insert(path.clone()) {
                files.push(path);
            }
            if anchor_seen.insert(anchor.clone()) {
                anchors.push(anchor);
            }
        }
    }

    let mut revision: Option<Revision> = None;
    for id in starts {
        if let Some(rev) = failure_revision(storage, id)?
            && revision.as_ref().is_none_or(|have| rev.time >= have.time)
        {
            revision = Some(rev);
        }
    }
    let (failure_commit_id, failure_time, failure_sha, mut root) = match revision {
        Some(rev) => (Some(rev.id), Some(rev.time), Some(rev.sha), rev.root),
        None => (None, None, None, None),
    };
    if root.is_none() && !files.is_empty() {
        root = git_root_from_touchers(storage, scope, &files)?;
    }
    let mut blame_shas = HashSet::new();
    if let (Some(line), Some(sha), Some(root)) = (line, failure_sha.as_deref(), root.as_ref()) {
        for file in &files {
            if let Ok(Some(blamed)) = crate::tools::repo_ingest::blame_line(root, sha, file, line) {
                blame_shas.insert(blamed);
            }
        }
    }
    if files.is_empty()
        && let Some(failure_id) = failure_commit_id.as_deref()
    {
        for package in packages_on_parent_chain(storage, failure_id, MAX_DEPTH)? {
            if anchor_seen.insert(package.clone()) {
                anchors.push(package);
            }
        }
    }
    let active = !files.is_empty() || failure_sha.is_some() || !anchors.is_empty();
    Ok(GitQuery {
        anchors,
        files,
        line,
        failure_commit_id,
        failure_time,
        blame_shas,
        failure_sha,
        root,
        active,
    })
}

fn recorded_package(path: &str, recorded: &HashSet<String>) -> Option<String> {
    let (ecosystem, name, version) = vestige_core::advanced::git_records::registry_package(path)?;
    let id = vestige_core::advanced::git_records::package_anchor_id(&ecosystem, &name, &version);
    recorded.contains(&id).then_some(id)
}

fn collect_in_scope_edges<T>(
    storage: &Arc<Storage>,
    scope: &str,
    mut on_edge: impl FnMut(&str, &str, &str) -> Option<T>,
) -> Result<Vec<T>, String> {
    if let Some(items) = crate::strata_memory::read_store(storage.as_ref(), |store| {
        let mut out = Vec::new();
        for edge in store.edge_list() {
            if store.node_record(&edge.source_id).is_some_and(|rec| {
                rec.is_live() && rec.superseded_by.is_none() && rec.scope == scope
            }) && let Some(item) = on_edge(&edge.source_id, &edge.target_id, &edge.link_type)
            {
                out.push(item);
            }
        }
        out
    }) {
        return Ok(items);
    }
    let mut out = Vec::new();
    for edge in storage
        .get_all_connections()
        .map_err(|err| err.to_string())?
    {
        if let Some(item) = on_edge(&edge.source_id, &edge.target_id, &edge.link_type)
            && in_scope(storage.as_ref(), &edge.source_id, scope)?
        {
            out.push(item);
        }
    }
    Ok(out)
}

fn package_anchors_in_scope(
    storage: &Arc<Storage>,
    scope: &str,
) -> Result<HashSet<String>, String> {
    Ok(collect_in_scope_edges(storage, scope, |_, target, kind| {
        ((kind == "touched" || kind == "supersedes") && target.starts_with("pkg:"))
            .then(|| target.to_string())
    })?
    .into_iter()
    .collect())
}

fn bfs_packages_on_parents<F>(
    start: &str,
    max_depth: u32,
    mut edges_of: F,
) -> Result<Vec<String>, String>
where
    F: FnMut(&str) -> Result<Vec<(String, String, String)>, String>,
{
    let mut out = Vec::new();
    let mut seen_nodes = HashSet::new();
    let mut seen_pkg = HashSet::new();
    let mut queue = VecDeque::from([(start.to_string(), 0u32)]);
    while let Some((id, depth)) = queue.pop_front() {
        if !seen_nodes.insert(id.clone()) || depth > max_depth {
            continue;
        }
        for (source_id, target_id, link_type) in edges_of(&id)? {
            if link_type == "touched"
                && source_id == id
                && target_id.starts_with("pkg:")
                && seen_pkg.insert(target_id.clone())
            {
                out.push(target_id);
            } else if link_type == "derived_from" && source_id == id && depth < max_depth {
                queue.push_back((target_id, depth + 1));
            }
        }
    }
    Ok(out)
}

fn packages_on_parent_chain(
    storage: &Arc<Storage>,
    start: &str,
    max_depth: u32,
) -> Result<Vec<String>, String> {
    if let Some(res) = crate::strata_memory::read_store(storage.as_ref(), |store| {
        bfs_packages_on_parents(start, max_depth, |id| {
            Ok(store
                .get_connections_for_memory(id)
                .into_iter()
                .map(|e| (e.source_id, e.target_id, e.link_type))
                .collect())
        })
    }) {
        return res;
    }
    bfs_packages_on_parents(start, max_depth, |id| {
        storage
            .get_connections_for_memory(id)
            .map(|v| {
                v.into_iter()
                    .map(|e| (e.source_id, e.target_id, e.link_type))
                    .collect()
            })
            .map_err(|err| err.to_string())
    })
}

fn file_miss_reason(loc: &PathLoc) -> String {
    let shown = match loc.line {
        Some(line) => format!("{}:{line}", loc.path),
        None => loc.path.clone(),
    };
    format!(
        "no recorded file anchor matches `{shown}` by exact path (a bare file name does not match). ingest_repo records file:<repo-relative path> from the diff; add node_id to walk a memory instead"
    )
}

fn file_anchors_in_scope(
    storage: &Arc<Storage>,
    scope: &str,
) -> Result<Vec<(String, String)>, String> {
    let raw = collect_in_scope_edges(storage, scope, |_, target, kind| {
        if kind != "touched" {
            return None;
        }
        let path = target.strip_prefix("file:")?;
        (!path.is_empty()).then(|| (target.to_string(), path.to_string()))
    })?;
    let mut seen = HashSet::new();
    Ok(raw
        .into_iter()
        .filter(|(target, _)| seen.insert(target.clone()))
        .collect())
}

fn match_paths(reported: &str, recorded: &[(String, String)]) -> Vec<(String, String)> {
    let reported = normalize_path(reported);
    let exact: Vec<(String, String)> = recorded
        .iter()
        .filter(|(_, path)| path == &reported)
        .cloned()
        .collect();
    if !exact.is_empty() {
        return exact;
    }
    recorded
        .iter()
        .filter(|(_, path)| paths_identify(&reported, path))
        .cloned()
        .collect()
}

fn paths_identify(reported: &str, recorded: &str) -> bool {
    if reported == recorded {
        return true;
    }
    let rep: Vec<&str> = reported.split('/').filter(|p| !p.is_empty()).collect();
    let rec: Vec<&str> = recorded.split('/').filter(|p| !p.is_empty()).collect();
    rep.iter()
        .rev()
        .zip(rec.iter().rev())
        .take_while(|(l, r)| l == r)
        .count()
        >= 2
}

fn normalize_path(path: &str) -> String {
    path.trim()
        .replace('\\', "/")
        .trim_start_matches("./")
        .to_string()
}

fn split_frame(frame: &str) -> (String, Option<u32>) {
    let frame = frame.trim();
    let Some((rest, last)) = frame.rsplit_once(':') else {
        return (frame.to_string(), None);
    };
    if parse_line(last).is_none() || rest.is_empty() {
        return (frame.to_string(), None);
    }
    if let Some((path, mid)) = rest.rsplit_once(':')
        && parse_line(mid).is_some()
        && !path.is_empty()
    {
        return (path.to_string(), parse_line(mid));
    }
    (rest.to_string(), parse_line(last))
}

fn parse_line(text: &str) -> Option<u32> {
    (!text.is_empty() && text.bytes().all(|b| b.is_ascii_digit()))
        .then(|| text.parse::<u32>().ok())
        .flatten()
        .filter(|line| *line > 0)
}

fn locator_of(point: &StartPoint) -> Option<PathLoc> {
    match point {
        StartPoint::StackFrame { frame, .. } => {
            let (path, line) = split_frame(frame);
            let path = normalize_path(&path);
            (!path.is_empty()).then_some(PathLoc { path, line })
        }
        StartPoint::FailingTest { name, .. } => failing_test_path(name).map(|path| PathLoc {
            path: normalize_path(&path),
            line: None,
        }),
        _ => None,
    }
}

fn failing_test_path(name: &str) -> Option<String> {
    let file = name
        .trim()
        .split("::")
        .next()
        .unwrap_or("")
        .split_whitespace()
        .next()
        .unwrap_or("");
    (file.contains('/') || file.contains('\\') || file.contains('.')).then(|| file.to_string())
}

fn full_sha(sha: &str) -> bool {
    sha.len() == 40 && sha.bytes().all(|b| b.is_ascii_hexdigit())
}

fn commit_sha(node: &KnowledgeNode) -> Option<String> {
    node.tags.iter().find_map(|tag| {
        let sha = tag.strip_prefix("commit:")?;
        full_sha(sha).then(|| sha.to_ascii_lowercase())
    })
}

fn git_root_of(node: &KnowledgeNode) -> Option<PathBuf> {
    node.tags.iter().find_map(|tag| {
        tag.strip_prefix(crate::tools::repo_ingest::GIT_ROOT_PREFIX)
            .filter(|path| !path.is_empty())
            .map(PathBuf::from)
    })
}

fn failure_revision(storage: &Arc<Storage>, id: &str) -> Result<Option<Revision>, String> {
    let edges = storage
        .get_connections_for_memory(id)
        .map_err(|err| err.to_string())?;
    let mut best: Option<Revision> = None;
    for edge in edges {
        if edge.link_type != "derived_from" || edge.source_id != id {
            continue;
        }
        let Some(node) = storage
            .get_node(&edge.target_id)
            .map_err(|err| err.to_string())?
        else {
            continue;
        };
        let (Some(sha), Some(time)) = (commit_sha(&node), node.valid_from) else {
            continue;
        };
        if best.as_ref().is_none_or(|have| time >= have.time) {
            best = Some(Revision {
                id: node.id.clone(),
                sha,
                time,
                root: git_root_of(&node),
            });
        }
    }
    Ok(best)
}

fn git_root_from_touchers(
    storage: &Arc<Storage>,
    scope: &str,
    files: &[String],
) -> Result<Option<PathBuf>, String> {
    let file_set: HashSet<&str> = files.iter().map(String::as_str).collect();
    let raw_sources = collect_in_scope_edges(storage, scope, |source, target, kind| {
        if kind != "touched" {
            return None;
        }
        let path = target.strip_prefix("file:")?;
        file_set.contains(path).then(|| source.to_string())
    })?;
    let mut seen = HashSet::new();
    for source_id in raw_sources {
        if seen.insert(source_id.clone())
            && let Some(node) = storage
                .get_node(&source_id)
                .map_err(|err| err.to_string())?
            && let Some(root) = git_root_of(&node)
        {
            return Ok(Some(root));
        }
    }
    Ok(None)
}

fn git_admissible(storage: &Arc<Storage>, id: &str, git: &GitQuery) -> bool {
    if id.starts_with("file:")
        || id.starts_with("hunk:")
        || id.starts_with("pkg:")
        || id.starts_with("upstream:")
    {
        return false;
    }
    let resolved_evidence =
        !git.files.is_empty() || !git.anchors.is_empty() || !git.blame_shas.is_empty();
    if resolved_evidence && git.failure_commit_id.as_deref() == Some(id) {
        return false;
    }
    if let Some(failure_time) = git.failure_time
        && let Ok(Some(node)) = storage.get_node(id)
        && node.valid_from.is_some_and(|valid| valid > failure_time)
    {
        return false;
    }
    true
}

fn reverted_after(storage: &Arc<Storage>, id: &str, failure_time: Option<DateTime<Utc>>) -> bool {
    let Some(failure_time) = failure_time else {
        return false;
    };
    let Ok(edges) = storage.get_connections_for_memory(id) else {
        return false;
    };
    edges.into_iter().any(|edge| {
        edge.link_type == "corrects"
            && edge.target_id == id
            && storage
                .get_node(&edge.source_id)
                .ok()
                .flatten()
                .and_then(|rev| rev.valid_from)
                .is_some_and(|valid| valid > failure_time)
    })
}

fn touched_line(storage: &Arc<Storage>, id: &str, files: &[String], line: Option<u32>) -> bool {
    let Some(line) = line else {
        return false;
    };
    let Ok(edges) = storage.get_connections_for_memory(id) else {
        return false;
    };
    for edge in edges {
        if edge.link_type != "touched" || edge.source_id != id {
            continue;
        }
        let Some((file, span)) = edge
            .target_id
            .strip_prefix("hunk:")
            .and_then(|rest| rest.rsplit_once(':'))
        else {
            continue;
        };
        if !files.iter().any(|candidate| candidate == file) {
            continue;
        }
        if let Some((start_s, len_s)) = span.split_once('+')
            && let (Ok(start), Ok(len)) = (start_s.parse::<u32>(), len_s.parse::<u32>())
            && len > 0
            && line >= start
            && line < start.saturating_add(len)
        {
            return true;
        }
    }
    false
}

fn edge_rank(path: &[Hop]) -> u8 {
    match path.last().map(|hop| hop.link_type.as_str()) {
        Some("corrects") => 0,
        Some("touched") => 1,
        Some("derived_from") => 2,
        _ => 3,
    }
}

fn git_rank(
    storage: &Arc<Storage>,
    cause: &Reached,
    git: &GitQuery,
) -> (u8, u8, u8, i64, u32, u8, i64, String) {
    let node = storage.get_node(&cause.id).ok().flatten();
    let sha = node.as_ref().and_then(commit_sha);
    let reverted = u8::from(!reverted_after(storage, &cause.id, git.failure_time));
    let blame = u8::from(!sha.as_ref().is_some_and(|s| git.blame_shas.contains(s)));
    let hunk = u8::from(!touched_line(storage, &cause.id, &git.files, git.line));
    // Newest first. Every other cause sorts after the lessons.
    let lesson = match node.as_ref() {
        Some(n)
            if cause.depth == 1
                && cause
                    .path
                    .last()
                    .is_some_and(|hop| hop.target_id.starts_with("file:"))
                && super::lessons::is_lesson(n) =>
        {
            n.created_at.timestamp_millis().saturating_neg()
        }
        _ => i64::MAX,
    };
    let gap = match (git.failure_time, node.as_ref().and_then(|n| n.valid_from)) {
        (Some(failure), Some(commit)) if commit <= failure => {
            (failure - commit).num_milliseconds().max(0)
        }
        _ => i64::MAX,
    };
    (
        reverted,
        blame,
        hunk,
        lesson,
        cause.depth,
        edge_rank(&cause.path),
        gap,
        cause.id.clone(),
    )
}

fn git_structure(
    storage: &Arc<Storage>,
    causes: &[Reached],
    git: &GitQuery,
) -> BTreeMap<String, Value> {
    let mut out = BTreeMap::new();
    for cause in causes {
        let node = storage.get_node(&cause.id).ok().flatten();
        let sha = node.as_ref().and_then(commit_sha);
        out.insert(
            cause.id.clone(),
            json!({
                "sha": sha,
                "revertedAfterFailure": reverted_after(storage, &cause.id, git.failure_time),
                "blameOfLine": sha.as_ref().is_some_and(|s| git.blame_shas.contains(s)),
                "touchedFailingHunk": touched_line(storage, &cause.id, &git.files, git.line),
                "hop": cause.depth,
                "edge": cause.path.last().map(|hop| hop.link_type.as_str()),
                "lockfile": lockfile_of(storage, &cause.id),
            }),
        );
    }
    out
}

fn lockfile_of(storage: &Arc<Storage>, id: &str) -> Option<Value> {
    let edges = storage.get_connections_for_memory(id).ok()?;
    let mut touched = Vec::new();
    let mut replaced = Vec::new();
    for edge in edges {
        if edge.source_id != id {
            continue;
        }
        let Some(package) = parse_package_anchor(&edge.target_id) else {
            continue;
        };
        if edge.link_type == "touched" {
            touched.push(package);
        } else if edge.link_type == "supersedes" {
            replaced.push(package);
        }
    }
    for new in &touched {
        if let Some(old) = replaced.iter().find(|old| {
            old.ecosystem == new.ecosystem && old.name == new.name && old.version != new.version
        }) {
            return Some(json!({
                "ecosystem": new.ecosystem,
                "package": new.name,
                "from": old.version,
                "to": new.version,
            }));
        }
    }
    None
}

struct PackageAnchor {
    ecosystem: String,
    name: String,
    version: String,
}

fn parse_package_anchor(id: &str) -> Option<PackageAnchor> {
    let (head, version) = id.strip_prefix("pkg:")?.rsplit_once('@')?;
    let (ecosystem, name) = head.split_once(':')?;
    (!ecosystem.is_empty() && !name.is_empty() && !version.is_empty()).then(|| PackageAnchor {
        ecosystem: ecosystem.to_string(),
        name: name.to_string(),
        version: version.to_string(),
    })
}

fn upstream_note_for(
    storage: &Arc<Storage>,
    rows: &[StartRow],
    causes: &[Reached],
) -> Option<String> {
    if rows.iter().any(|row| {
        row.locator
            .as_ref()
            .is_some_and(|loc| registry_path_without_local_vcs(&loc.path))
    }) {
        return Some(
            "no local .cargo_vcs_info.json or package.json gitHead for the registry path; the upstream commit range was not recorded and nothing was fetched"
                .to_string(),
        );
    }
    let lockfile_cause = causes.iter().any(|cause| {
        storage
            .get_connections_for_memory(&cause.id)
            .is_ok_and(|edges| {
                edges.iter().any(|e| {
                    e.source_id == cause.id
                        && e.link_type == "touched"
                        && e.target_id.starts_with("pkg:")
                }) && !edges.iter().any(|e| {
                    e.source_id == cause.id
                        && e.link_type == "anchored_to"
                        && e.target_id.starts_with("upstream:")
                })
            })
    });
    lockfile_cause.then(|| {
        "no local .cargo_vcs_info.json or package.json gitHead for the lockfile bump; the upstream old..new range was not recorded and nothing was fetched"
            .to_string()
    })
}

fn extend_revert_ancestry(
    storage: &Arc<Storage>,
    scope: &str,
    git: &GitQuery,
    nodes: &mut Vec<Reached>,
    causes: &mut Vec<Reached>,
) -> Option<String> {
    let (Some(failure_sha), Some(root), Some(failure_id)) = (
        git.failure_sha.as_deref(),
        git.root.as_ref(),
        git.failure_commit_id.as_deref(),
    ) else {
        return None;
    };
    if !git.active || !root.is_dir() {
        return None;
    }
    let edges = storage.get_all_connections().ok()?;
    let mut missing_objects = false;
    let mut added = Vec::new();
    for edge in edges {
        if edge.link_type != "corrects"
            || edge.source_id == edge.target_id
            || edge.target_id == failure_id
            || causes.iter().any(|cause| cause.id == edge.target_id)
            || !in_scope(storage.as_ref(), &edge.source_id, scope).unwrap_or(false)
            || !in_scope(storage.as_ref(), &edge.target_id, scope).unwrap_or(false)
        {
            continue;
        }
        let (Ok(Some(revert)), Ok(Some(cause))) = (
            storage.get_node(&edge.source_id),
            storage.get_node(&edge.target_id),
        ) else {
            continue;
        };
        let (Some(revert_sha), Some(cause_sha)) = (commit_sha(&revert), commit_sha(&cause)) else {
            continue;
        };
        if revert_sha == failure_sha || cause_sha == failure_sha {
            continue;
        }
        match crate::tools::repo_ingest::git_is_ancestor(root, &cause_sha, failure_sha) {
            Ok(true) => added.push((edge.target_id, edge.source_id)),
            Err(_) => missing_objects = true,
            Ok(false) => {}
        }
    }
    let failure_node = nodes.iter().find(|node| node.id == failure_id);
    let from = failure_node.map_or_default(|node| node.from.clone());
    let depth = failure_node.map_or(1, |node| node.depth.saturating_add(1));
    for (cause_id, revert_id) in added {
        if nodes.iter().any(|node| node.id == cause_id) {
            continue;
        }
        let start = from
            .first()
            .cloned()
            .unwrap_or_else(|| failure_id.to_string());
        let path = vec![Hop {
            source_id: revert_id,
            target_id: cause_id.clone(),
            link_type: "corrects".into(),
        }];
        nodes.push(Reached {
            id: cause_id.clone(),
            depth,
            path: path.clone(),
            start: start.clone(),
            from: from.clone(),
        });
        causes.push(Reached {
            id: cause_id,
            depth,
            path,
            start,
            from: from.clone(),
        });
    }
    missing_objects.then(|| {
        "a revert's ancestry could not be checked because a commit object is not in the local repository; nothing was fetched".to_string()
    })
}

fn apply_version_range(
    storage: &Arc<Storage>,
    points: Option<&[StartPoint]>,
    nodes: &mut Vec<Reached>,
    causes: &mut Vec<Reached>,
) -> Option<Value> {
    let (worked_in, broke_in, repo) = points?.iter().find_map(|point| match point {
        StartPoint::VersionRange {
            worked_in,
            broke_in,
            repo,
            ..
        } => Some((worked_in.as_str(), broke_in.as_str(), repo.as_str())),
        _ => None,
    })?;
    let window = match crate::tools::repo_ingest::first_parent_rev_list(
        Path::new(repo),
        worked_in,
        broke_in,
    ) {
        Ok(window) => window,
        Err(err) => {
            return Some(json!({
                "workedIn": worked_in,
                "brokeIn": broke_in,
                "repo": repo,
                "good": Value::Null,
                "bad": Value::Null,
                "excluded": 0,
                "excludedShas": [],
                "because": err,
            }));
        }
    };
    let mut excluded = Vec::new();
    causes.retain(|cause| match node_commit_sha(storage, &cause.id) {
        Some(sha) if !window.shas.contains(&sha) => {
            excluded.push(sha);
            false
        }
        _ => true,
    });
    let dropped: HashSet<&str> = excluded.iter().map(String::as_str).collect();
    nodes.retain(|node| {
        node_commit_sha(storage, &node.id).is_none_or(|sha| !dropped.contains(sha.as_str()))
    });
    let because = if excluded.is_empty() {
        format!(
            "no commit candidate was outside git rev-list --first-parent {}..{}",
            window.good, window.bad
        )
    } else {
        format!(
            "{} commit(s) excluded: outside git rev-list --first-parent {}..{}",
            excluded.len(),
            window.good,
            window.bad
        )
    };
    Some(json!({
        "workedIn": worked_in,
        "brokeIn": broke_in,
        "repo": repo,
        "good": window.good,
        "bad": window.bad,
        "excluded": excluded.len(),
        "excludedShas": excluded,
        "because": because,
    }))
}

fn node_commit_sha(storage: &Arc<Storage>, id: &str) -> Option<String> {
    storage
        .get_node(id)
        .ok()
        .flatten()
        .as_ref()
        .and_then(commit_sha)
}

fn registry_path_without_local_vcs(path: &str) -> bool {
    vestige_core::advanced::git_records::registry_package(path).is_some()
        && local_crate_sha(path).is_none()
}

fn local_crate_sha(path: &str) -> Option<String> {
    let mut dir = Path::new(path).parent()?.to_path_buf();
    for _ in 0..8 {
        for (file, key) in [
            (".cargo_vcs_info.json", "sha1"),
            ("package.json", "gitHead"),
        ] {
            if let Some(sha) = std::fs::read_to_string(dir.join(file))
                .ok()
                .as_deref()
                .and_then(|text| json_object_sha(text, key))
            {
                return Some(sha);
            }
        }
        if !dir.pop() {
            break;
        }
    }
    None
}

fn json_object_sha(text: &str, key: &str) -> Option<String> {
    let value: Value = serde_json::from_str(text).ok()?;
    let sha = value.get(key)?.as_str()?.to_ascii_lowercase();
    full_sha(&sha).then_some(sha)
}

fn content_of(storage: &Arc<Storage>, id: &str) -> String {
    storage
        .get_node(id)
        .ok()
        .flatten()
        .map_or_default(|node| node.content.chars().take(160).collect())
}

#[doc(hidden)]
pub fn seed_recorded_cause(dir: &Path) -> Result<(String, String, String), String> {
    let storage = crate::strata_memory::open(dir).map_err(|err| err.to_string())?;
    let effect = ingest_id(&storage, "user", "login handler failed")?;
    let cause = ingest_id(&storage, "user", "commit flipped the auth timeout")?;
    let decoy = ingest_id(&storage, "user", "commit flipped the auth timeout")?;
    let downstream = ingest_id(&storage, "user", "pager incident after the failure")?;
    save_link(&storage, &effect, &cause, "derived_from")?;
    save_link(&storage, &decoy, &effect, "projected_to")?;
    save_link(&storage, &downstream, &effect, "derived_from")?;
    Ok((effect, cause, decoy))
}

fn ingest_id(storage: &Arc<Storage>, scope: &str, content: &str) -> Result<String, String> {
    storage
        .ingest_in_scope(
            IngestInput {
                content: content.to_string(),
                ..Default::default()
            },
            scope,
        )
        .map(|node| node.id)
        .map_err(|err| err.to_string())
}

fn save_link(
    storage: &Arc<Storage>,
    source: &str,
    target: &str,
    link_type: &str,
) -> Result<(), String> {
    let now = Utc::now();
    storage
        .save_connection(&ConnectionRecord {
            source_id: source.to_string(),
            target_id: target.to_string(),
            strength: 1.0,
            link_type: link_type.to_string(),
            created_at: now,
            last_activated: now,
            activation_count: 0,
        })
        .map_err(|err| err.to_string())
}
