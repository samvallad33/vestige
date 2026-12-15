//! `causal_walk` Frontier Engines — Forward Chesterton's Fence (`fence`),
//! Zombie-Patch Tombstone Detection, Halpern–Pearl Hunk Ablator (`ablate`),
//! Algebraic Why-Not Debugger (`why_not`), Walk Enrichments, and PR Causal Audit.

use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::fmt::Write as _;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;

use vestige_core::codebase::{DECISION_WHY_HEADER, DecisionWhy, HAS_DECISION_WHY_TAG};
use vestige_core::{
    ConnectionRecord, GuardAuthority, GuardDecision, GuardEvalRequest, KnowledgeNode, Storage,
};

const WALK_MAX_DEPTH: u32 = 8;
const FENCE_MAX_DEPTH: u32 = 6;
const WHY_NOT_DIAG_DEPTH: u32 = 16;
const MAX_ABLATE_HUNKS_CAP: usize = 32;
const LINEAGE_LINKS: &[&str] = &[
    "derived_from",
    "evidence_of",
    "closed_by",
    "closes",
    "corrects",
];
// hardcode-scan: protocol (conventional-commit & git trailer guard markers)
const GUARD_PREFIXES: &[&str] = &[
    "fix", "revert", "hotfix", "security", "sec(", "bugfix", "fix(",
];

type DiagHop = (String, String, String, bool);

fn prefix_str(s: &str, max: usize) -> &str {
    s.get(..max).unwrap_or(s)
}

fn is_full_sha(s: &str) -> bool {
    s.len() == 40 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn is_nonzero_full_sha(s: &str) -> bool {
    is_full_sha(s) && s.bytes().any(|b| b != b'0')
}

fn val_str<'a>(v: &'a Value, key: &str, default: &'a str) -> &'a str {
    v.get(key).and_then(Value::as_str).unwrap_or(default)
}

fn first_trimmed<'a>(v: &'a Value, keys: &[&str]) -> Option<&'a str> {
    keys.iter().find_map(|k| {
        v.get(*k)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
    })
}

fn git_cmd(repo: &Path) -> Command {
    let mut cmd = Command::new("git");
    cmd.arg("-C")
        .arg(repo)
        .args([
            "-c",
            "core.fsmonitor=false",
            "-c",
            "color.ui=false",
            "-c",
            "diff.external=",
        ])
        .stdin(Stdio::null());
    cmd
}

fn git_stdout(repo: &Path, args: &[&str]) -> Result<String, String> {
    let out = git_cmd(repo)
        .args(args)
        .output()
        .map_err(|e| format!("failed to run git {args:?}: {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Err(format!("git {args:?} failed: {stderr}"));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn git_patch_id_stable(_repo: &Path, diff_text: &str) -> Option<String> {
    super::git_native::stable_patch_id_native(diff_text)
}

fn validate_repo_dir(args: &Value) -> Result<PathBuf, String> {
    let raw = first_trimmed(args, &["repoPath", "repo_path", "repo"]).ok_or_else(|| {
        "repoPath is required and must be an absolute git checkout path".to_string()
    })?;
    let path = PathBuf::from(raw);
    if !path.is_absolute() {
        return Err(format!("repoPath '{raw}' must be an absolute path"));
    }
    if !path.is_dir() {
        return Err(format!(
            "repoPath '{raw}' does not exist or is not a directory"
        ));
    }
    super::git_native::canonical_repo_path(&path)
}

fn actor_provenance(node: &KnowledgeNode) -> &'static str {
    if node.tags.iter().any(|t| t == "actor:human-git") {
        "human-git"
    } else if node.tags.iter().any(|t| t == "actor:agent-mcp") {
        "agent-mcp"
    } else if node
        .tags
        .iter()
        .any(|t| t == "operator-stop" || t == "operator-rule")
    {
        "operator-gate"
    } else if node
        .source
        .as_deref()
        .is_some_and(|s| s.starts_with("vestige hook post-commit"))
    {
        "git-hook"
    } else {
        "agent-or-user"
    }
}

fn trust_tier(node: &KnowledgeNode) -> &'static str {
    if node
        .tags
        .iter()
        .any(|t| t == "pinned" || t == "owner-directive")
    {
        "owner_pinned"
    } else if node
        .tags
        .iter()
        .any(|t| t.starts_with("tree-") || t == "reflex-witness" || t == "operator-stop")
    {
        "reflex_witness"
    } else if node
        .tags
        .iter()
        .any(|t| t == crate::commit_receipt::RECEIPT_TAG || t == "git-commit")
    {
        "commit_receipt"
    } else if node.tags.iter().any(|t| {
        matches!(
            t.as_str(),
            "untrusted" | "external" | "web" | "scraped" | "third-party"
        )
    }) || node.source.as_deref().is_some_and(|s| {
        let lower = s.to_ascii_lowercase();
        lower.starts_with("http://") || lower.starts_with("https://") || lower.contains("untrusted")
    }) {
        "untrusted_external"
    } else {
        "agent_derived"
    }
}

#[derive(Debug, Clone)]
struct FenceTarget {
    path: String,
    start_line: Option<u32>,
    end_line: Option<u32>,
}

fn strip_windows_verbatim(raw: &str) -> &str {
    raw.strip_prefix("//?/")
        .or_else(|| raw.strip_prefix(r"\\?\"))
        .unwrap_or(raw)
}

fn relativize_to_repo_root(raw: &str, repo: &Path) -> String {
    let raw_clean = strip_windows_verbatim(raw.trim()).replace('\\', "/");
    let repo_str = repo.to_string_lossy();
    let repo_clean = strip_windows_verbatim(repo_str.trim()).replace('\\', "/");
    let repo_prefix = repo_clean.trim_end_matches('/');
    if !repo_prefix.is_empty()
        && raw_clean.len() > repo_prefix.len()
        && raw_clean.as_bytes().get(repo_prefix.len()) == Some(&b'/')
        && raw_clean
            .get(..repo_prefix.len())
            .is_some_and(|head| head.eq_ignore_ascii_case(repo_prefix))
    {
        return raw_clean
            .get(repo_prefix.len() + 1..)
            .unwrap_or("")
            .trim_start_matches("./")
            .to_string();
    }
    raw_clean.trim_start_matches("./").to_string()
}

fn parse_fence_target_in_repo(repo: &Path, raw: &str) -> Option<FenceTarget> {
    let mut t = parse_fence_target(raw)?;
    t.path = relativize_to_repo_root(&t.path, repo);
    (!t.path.is_empty()).then_some(t)
}

fn parse_fence_target(raw: &str) -> Option<FenceTarget> {
    let trimmed = strip_windows_verbatim(raw.trim()).replace('\\', "/");
    let clean = trimmed.strip_prefix("./").unwrap_or(&trimmed);
    if clean.is_empty() {
        return None;
    }
    if let Some((path, range)) = clean.rsplit_once(':') {
        if let Some((a, b)) = range.split_once('-')
            && let (Ok(s), Ok(e)) = (a.parse::<u32>(), b.parse::<u32>())
            && s > 0
            && e >= s
        {
            return Some(FenceTarget {
                path: path.to_string(),
                start_line: Some(s),
                end_line: Some(e),
            });
        }
        if let Ok(line) = range.parse::<u32>()
            && line > 0
        {
            return Some(FenceTarget {
                path: path.to_string(),
                start_line: Some(line),
                end_line: Some(line),
            });
        }
    }
    Some(FenceTarget {
        path: clean.to_string(),
        start_line: None,
        end_line: None,
    })
}

#[derive(Debug, Clone)]
struct BlamedCommit {
    sha: String,
    author: String,
    lines_blamed: usize,
}

fn blame_target(repo: &Path, target: &FenceTarget) -> Result<Vec<BlamedCommit>, String> {
    let blamed = super::git_native::blame_lines_native(
        repo,
        "HEAD",
        &target.path,
        target.start_line,
        target.end_line,
    )?;
    Ok(blamed
        .into_iter()
        .map(|b| BlamedCommit {
            sha: b.sha,
            author: if b.author.is_empty() {
                "unknown".to_string()
            } else {
                b.author
            },
            lines_blamed: b.lines_blamed,
        })
        .collect())
}

fn resolve_commit_handles(storage: &Storage, sha: &str) -> Vec<String> {
    let short = prefix_str(sha, 7);
    let mut out = Vec::new();
    for handle in [format!("commit:{sha}"), format!("commit:{short}")] {
        for id in storage.resolve_handle(&handle).ids {
            if !out.contains(&id) {
                out.push(id);
            }
        }
    }
    out
}

fn collect_fence_seeds(storage: &Storage, blamed: &[BlamedCommit], file_path: &str) -> Vec<String> {
    let mut seed_ids = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for b in blamed {
        for id in resolve_commit_handles(storage, &b.sha) {
            if seen.insert(id.clone()) {
                seed_ids.push(id);
            }
        }
    }
    for id in storage.resolve_handle(&format!("file:{file_path}")).ids {
        if seen.insert(id.clone()) {
            seed_ids.push(id);
        }
    }
    seed_ids
}

fn fence_forward_next<'a>(
    link_type: &str,
    source_id: &'a str,
    target_id: &'a str,
    curr: &str,
) -> Option<&'a str> {
    match link_type {
        "derived_from" | "evidence_of" | "corrects" | "supersedes" => {
            (target_id == curr).then_some(source_id)
        }
        "closes" | "closed_by" => {
            if source_id == curr {
                Some(target_id)
            } else if target_id == curr {
                Some(source_id)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn forward_fence_walk(
    storage: &Storage,
    scope: &str,
    seeds: &[String],
    all_edges: &[ConnectionRecord],
) -> Vec<(KnowledgeNode, String, u32)> {
    let mut adj: HashMap<&str, Vec<(&str, &str)>> = HashMap::new();
    for e in all_edges {
        if let Some(next) =
            fence_forward_next(&e.link_type, &e.source_id, &e.target_id, &e.target_id)
        {
            adj.entry(e.target_id.as_str())
                .or_default()
                .push((next, e.link_type.as_str()));
        }
        if e.source_id != e.target_id
            && let Some(next) =
                fence_forward_next(&e.link_type, &e.source_id, &e.target_id, &e.source_id)
        {
            adj.entry(e.source_id.as_str())
                .or_default()
                .push((next, e.link_type.as_str()));
        }
    }

    let mut visited: HashSet<String> = HashSet::new();
    let mut queue: VecDeque<(String, String, u32)> = VecDeque::new();
    for s in seeds {
        if visited.insert(s.clone()) {
            queue.push_back((s.clone(), "seed".to_string(), 0));
        }
    }

    let mut out = Vec::new();
    while let Some((curr, via, depth)) = queue.pop_front() {
        if let Ok(Some(node)) = storage.get_node(&curr)
            && storage.node_is_in_scope(&curr, scope).unwrap_or(false)
        {
            out.push((node, via, depth));
        }
        if depth >= FENCE_MAX_DEPTH {
            continue;
        }
        if let Some(neighbors) = adj.get(curr.as_str()) {
            for &(next, kind) in neighbors {
                if visited.insert(next.to_string()) {
                    queue.push_back((next.to_string(), kind.to_string(), depth + 1));
                }
            }
        }
    }
    out
}

fn forward_fence_walk_local(
    storage: &Storage,
    scope: &str,
    seeds: &[String],
) -> Vec<(KnowledgeNode, String, u32)> {
    if let Some(matches) = crate::strata_memory::read_store(storage, |store| {
        let mut visited: HashSet<String> = HashSet::new();
        let mut queue: VecDeque<(String, String, u32)> = VecDeque::new();
        for s in seeds {
            if visited.insert(s.clone()) {
                queue.push_back((s.clone(), "seed".to_string(), 0));
            }
        }
        let mut pairs: Vec<(String, String, u32)> = Vec::new();
        while let Some((curr, via, depth)) = queue.pop_front() {
            if store.node_record(&curr).is_some_and(|rec| {
                rec.is_live() && rec.superseded_by.is_none() && rec.scope == scope
            }) {
                pairs.push((curr.clone(), via, depth));
            }
            if depth >= FENCE_MAX_DEPTH {
                continue;
            }
            for e in store.get_connections_for_memory(&curr) {
                if let Some(next) =
                    fence_forward_next(&e.link_type, &e.source_id, &e.target_id, &curr)
                    && visited.insert(next.to_string())
                {
                    queue.push_back((next.to_string(), e.link_type.clone(), depth + 1));
                }
            }
        }
        pairs
    }) {
        return matches
            .into_iter()
            .filter_map(|(id, via, depth)| {
                storage
                    .get_node(&id)
                    .ok()
                    .flatten()
                    .map(|n| (n, via, depth))
            })
            .collect();
    }
    storage
        .get_all_connections()
        .map_or_default(|edges| forward_fence_walk(storage, scope, seeds, &edges))
}

fn extract_commit_sha_from_node(node: &KnowledgeNode) -> Option<String> {
    node.tags.iter().find_map(|tag| {
        let sha = tag.strip_prefix("commit:")?;
        (sha.len() >= 7 && sha.bytes().all(|b| b.is_ascii_hexdigit()))
            .then(|| sha.to_ascii_lowercase())
    })
}

fn detect_zombie_patch(
    storage: &Storage,
    repo: &Path,
    all_edges: &[ConnectionRecord],
    proposed_diff: &str,
) -> (Option<String>, Vec<Value>) {
    let Some(proposed_pid) = git_patch_id_stable(repo, proposed_diff) else {
        return (None, Vec::new());
    };

    let mut tombstones: BTreeMap<String, (String, String)> = BTreeMap::new();
    for edge in all_edges {
        if edge.link_type == "corrects"
            && let Ok(Some(target)) = storage.get_node(&edge.target_id)
            && let Some(sha) = extract_commit_sha_from_node(&target)
        {
            tombstones.insert(
                sha,
                (
                    edge.source_id.clone(),
                    format!("reverted/corrected by {}", edge.source_id),
                ),
            );
        }
    }
    for tag in ["rejected", "zombie-tombstone"] {
        for id in storage.resolve_handle(tag).ids {
            if let Ok(Some(node)) = storage.get_node(&id)
                && let Some(sha) = extract_commit_sha_from_node(&node)
            {
                tombstones
                    .entry(sha)
                    .or_insert_with(|| (id, format!("marked `{tag}` in Strata")));
            }
        }
    }

    let mut matches = Vec::new();
    for (sha, (reverter_id, reason)) in tombstones {
        if let Ok(commit_diff) = git_stdout(repo, &["show", "--format=", &sha])
            && git_patch_id_stable(repo, &commit_diff).as_deref() == Some(proposed_pid.as_str())
        {
            matches.push(json!({
                "code": "ZOMBIE_REGRESSION_DETECTED",
                "patch_id": proposed_pid,
                "reverted_commit": sha,
                "tombstone_memory_id": reverter_id,
                "reason": reason,
                "action": "STOP — your proposed diff has the exact canonical git patch-id of a previously reverted or rejected commit. Review the tombstone memory before re-introducing it.",
            }));
        }
    }
    (Some(proposed_pid), matches)
}

fn classify_guard_node(
    node: &KnowledgeNode,
    via: &str,
) -> (bool, bool, Option<DecisionWhy>, &'static str, bool) {
    let is_pinned = node.tags.iter().any(|t| t == "pinned");
    let parsed_why = DecisionWhy::parse_from_content(&node.content);
    let has_dw = parsed_why.is_some()
        || node.tags.iter().any(|t| t == HAS_DECISION_WHY_TAG)
        || node.content.contains(DECISION_WHY_HEADER);
    let is_fix_or_revert = matches!(via, "closes" | "closed_by" | "corrects");
    let actor = actor_provenance(node);
    let is_critical = is_pinned || has_dw || is_fix_or_revert || actor == "human-git";
    (is_pinned, has_dw, parsed_why, actor, is_critical)
}

pub async fn execute_fence(storage: &Arc<Storage>, args: Option<Value>) -> Result<Value, String> {
    let raw = args.unwrap_or_else(|| json!({}));
    let repo = validate_repo_dir(&raw)?;
    let scope = val_str(&raw, "scope", "user").to_string();
    let target_list: Vec<FenceTarget> = raw
        .get("targets")
        .or_else(|| raw.get("files"))
        .and_then(Value::as_array)
        .map_or_default(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .filter_map(|s| parse_fence_target_in_repo(&repo, s))
                .collect()
        });
    if target_list.is_empty() {
        return Err(
            "causal_walk action='fence' requires non-empty `targets` (e.g. [\"src/auth.rs:10-40\"]) or `files`"
                .to_string(),
        );
    }
    let proposed_diff = raw
        .get("proposed_diff")
        .or_else(|| raw.get("proposedDiff"))
        .and_then(Value::as_str)
        .map(str::to_string);
    let check_working_tree = raw
        .get("check_working_tree")
        .or_else(|| raw.get("checkWorkingTree"))
        .and_then(Value::as_bool)
        .unwrap_or(true);

    let storage = Arc::clone(storage);
    tokio::task::spawn_blocking(move || {
        let all_edges = storage
            .get_all_connections()
            .map_err(|e| format!("failed to read Strata connections: {e}"))?;

        let mut fence_reports = Vec::new();
        let mut highest_severity = "OPEN_GROUND";

        for target in &target_list {
            let blamed = blame_target(&repo, target).unwrap_or_default();
            let seed_ids = collect_fence_seeds(storage.as_ref(), &blamed, &target.path);
            let guarded = forward_fence_walk(storage.as_ref(), &scope, &seed_ids, &all_edges);
            let mut has_critical = false;
            let mut has_guarded = false;
            let mut guards_json = Vec::new();

            for (node, via, depth) in &guarded {
                if node_scoped_to_other_files(node, &target.path) {
                    continue;
                }
                let (is_pinned, has_dw, parsed_why, actor, is_critical) =
                    classify_guard_node(node, via);
                if is_critical {
                    has_critical = true;
                } else {
                    has_guarded = true;
                }
                let summary_cap = if has_dw { 2_400 } else { 240 };
                let mut rec = json!({
                    "id": node.id,
                    "node_type": node.node_type,
                    "via": via,
                    "depth": depth,
                    "actor": actor,
                    "trust_tier": trust_tier(node),
                    "pinned": is_pinned,
                    "tags": node.tags,
                    "summary": node.content.chars().take(summary_cap).collect::<String>(),
                });
                if let (Some(dw), Some(map)) = (parsed_why, rec.as_object_mut()) {
                    map.insert("decision_why".to_string(), json!(dw));
                }
                guards_json.push(rec);
            }

            let severity = if has_critical {
                highest_severity = "CRITICAL_FENCE";
                "CRITICAL_FENCE"
            } else if has_guarded {
                if highest_severity == "OPEN_GROUND" {
                    highest_severity = "GUARDED_FENCE";
                }
                "GUARDED_FENCE"
            } else {
                "OPEN_GROUND"
            };

            fence_reports.push(json!({
                "path": target.path,
                "start_line": target.start_line,
                "end_line": target.end_line,
                "severity": severity,
                "blamed_commits": blamed.iter().map(|b| json!({
                    "sha": b.sha,
                    "author": b.author,
                    "lines_blamed": b.lines_blamed,
                })).collect::<Vec<_>>(),
                "guarding_records": guards_json,
            }));
        }

        let effective_diff = match proposed_diff {
            Some(d) => d,
            None if check_working_tree => git_stdout(&repo, &["diff", "HEAD"]).unwrap_or_default(),
            None => String::new(),
        };
        let (proposed_patch_id, mut zombie_matches) =
            detect_zombie_patch(storage.as_ref(), &repo, &all_edges, &effective_diff);
        let (_, git_zombies) = git_native_zombie_matches(&repo, &effective_diff);
        for gz in git_zombies {
            let rev = val_str(&gz, "reverted_commit", "");
            if !zombie_matches
                .iter()
                .any(|z| val_str(z, "reverted_commit", "") == rev)
            {
                zombie_matches.push(gz);
            }
        }
        let blocked_by_zombie = !zombie_matches.is_empty();
        if blocked_by_zombie {
            highest_severity = "ZOMBIE_REGRESSION_BLOCKED";
        }

        Ok(json!({
            "tool": "causal_walk",
            "action": "fence",
            "direction": "forward",
            "scope": scope,
            "severity": highest_severity,
            "blocked_by_zombie": blocked_by_zombie,
            "proposed_patch_id": proposed_patch_id,
            "zombie_matches": zombie_matches,
            "fences": fence_reports,
            "note": "Forward Chesterton's Fence shield: blames target lines via local git, walks forward across recorded Strata lineage/closes/corrects/pinned edges, and hashes the proposed diff against reverted/rejected commit patch-ids.",
        }))
    })
    .await
    .map_err(|e| format!("fence task failed: {e}"))?
}

fn resolve_single_handle_in_scope(storage: &Storage, handle: &str, scope: &str) -> Option<String> {
    if storage.get_node(handle).ok().flatten().is_some() {
        return Some(handle.to_string());
    }
    let ids = storage.resolve_handle(handle).ids;
    ids.iter()
        .find(|id| storage.node_is_in_scope(id, scope).unwrap_or(false))
        .cloned()
        .or_else(|| ids.into_iter().next())
}

fn constrained_backward_path(
    storage: &Storage,
    scope: &str,
    start: &str,
    expected: &str,
    edges: &[ConnectionRecord],
) -> Option<Vec<Value>> {
    let mut visited: HashSet<(String, bool)> = HashSet::from([(start.to_string(), false)]);
    let mut queue: VecDeque<(String, bool, u32, Vec<Value>)> =
        VecDeque::from([(start.to_string(), false, 0, Vec::new())]);

    while let Some((curr, touched_used, depth, path)) = queue.pop_front() {
        if curr == expected {
            return Some(path);
        }
        if depth >= WALK_MAX_DEPTH {
            continue;
        }
        for e in edges {
            let Some(next) = crate::tools::causal_walk::upstream_end(e, curr.as_str()) else {
                continue;
            };
            let is_touched = e.link_type == "touched";
            if (is_touched && touched_used)
                || (storage.get_node(next).ok().flatten().is_some()
                    && !storage.node_is_in_scope(next, scope).unwrap_or(false))
            {
                continue;
            }
            let next_touched = touched_used || is_touched;
            if visited.insert((next.to_string(), next_touched)) {
                let mut next_path = path.clone();
                next_path.push(json!({"from": curr, "to": next, "edge": e.link_type}));
                queue.push_back((next.to_string(), next_touched, depth + 1, next_path));
            }
        }
    }
    None
}

/// Unconstrained diagnostic BFS using canonical `vestige_core::causal::EDGE_RULES`
/// (`upstream_end` for forward-legal hops, plus reverse hops when `allow_reverse` is true)
/// to isolate the minimal algebraic obstruction when the constrained walk fails.
fn unconstrained_diagnostic_path(
    start: &str,
    expected: &str,
    edges: &[ConnectionRecord],
    allow_reverse: bool,
) -> Option<Vec<DiagHop>> {
    // Each hop: (from, to, link_type, was_reversed)
    let mut adj: BTreeMap<&str, Vec<(&str, &str, bool)>> = BTreeMap::new();
    for e in edges {
        if e.source_id == e.target_id {
            continue;
        }
        let src_up = vestige_core::causal::upstream_end(
            &e.link_type,
            &e.source_id,
            &e.target_id,
            &e.source_id,
        );
        let tgt_up = vestige_core::causal::upstream_end(
            &e.link_type,
            &e.source_id,
            &e.target_id,
            &e.target_id,
        );
        if let Some(next) = src_up {
            adj.entry(e.source_id.as_str())
                .or_default()
                .push((next, e.link_type.as_str(), false));
        } else if allow_reverse {
            adj.entry(e.source_id.as_str()).or_default().push((
                e.target_id.as_str(),
                e.link_type.as_str(),
                true,
            ));
        }
        if let Some(next) = tgt_up {
            adj.entry(e.target_id.as_str())
                .or_default()
                .push((next, e.link_type.as_str(), false));
        } else if allow_reverse {
            adj.entry(e.target_id.as_str()).or_default().push((
                e.source_id.as_str(),
                e.link_type.as_str(),
                true,
            ));
        }
    }
    for neighbors in adj.values_mut() {
        neighbors.sort_unstable();
        neighbors.dedup();
    }

    let mut visited: BTreeSet<String> = BTreeSet::new();
    let mut queue: VecDeque<(String, Vec<DiagHop>)> = VecDeque::new();
    visited.insert(start.to_string());
    queue.push_back((start.to_string(), Vec::new()));

    while let Some((curr, path)) = queue.pop_front() {
        if curr == expected {
            return Some(path);
        }
        if u32::try_from(path.len()).unwrap_or(u32::MAX) >= WHY_NOT_DIAG_DEPTH {
            continue;
        }
        if let Some(neighbors) = adj.get(curr.as_str()) {
            for &(next, kind, rev) in neighbors {
                if visited.insert(next.to_string()) {
                    let mut next_path = path.clone();
                    next_path.push((curr.clone(), next.to_string(), kind.to_string(), rev));
                    queue.push_back((next.to_string(), next_path));
                }
            }
        }
    }
    None
}

fn why_not_resp(code: &str, extra: Value) -> Value {
    let mut base = json!({
        "tool": "causal_walk",
        "action": "why_not",
        "obstruction_code": code,
    });
    if let (Some(dst), Value::Object(src)) = (base.as_object_mut(), extra) {
        dst.extend(src);
    }
    base
}

#[allow(
    clippy::unused_async,
    reason = "MCP tool entrypoint keeps async signature for uniform dispatch"
)]
pub async fn execute_why_not(storage: &Arc<Storage>, args: Option<Value>) -> Result<Value, String> {
    let raw = args.unwrap_or_else(|| json!({}));
    let scope = val_str(&raw, "scope", "user");
    let from_raw = first_trimmed(&raw, &["from_handle", "fromHandle", "node_id", "nodeId"])
        .ok_or_else(|| {
            "causal_walk action='why_not' requires `from_handle` (or `node_id`) and `expected_id`"
                .to_string()
        })?;
    let expected_raw = first_trimmed(&raw, &["expected_id", "expectedId"])
        .ok_or_else(|| "causal_walk action='why_not' requires `expected_id`".to_string())?;

    let Some(start_id) = resolve_single_handle_in_scope(storage.as_ref(), from_raw, scope) else {
        return Ok(why_not_resp(
            "MISSING_START_NODE",
            json!({
                "why_not_reason": vestige_core::causal::WhyNotReason::NodeMissingOrOutOfScope,
                "from_handle": from_raw,
            "expected_id": expected_raw,
            "detail": format!("Start handle `{from_raw}` does not resolve to any recorded Strata node."), }),
        ));
    };
    let Some(expected_id) = resolve_single_handle_in_scope(storage.as_ref(), expected_raw, scope)
    else {
        return Ok(why_not_resp(
            "MISSING_EXPECTED_NODE",
            json!({
                "why_not_reason": vestige_core::causal::WhyNotReason::NodeMissingOrOutOfScope,
                "from_id": start_id,
            "expected_id": expected_raw,
            "detail": format!("Expected handle `{expected_raw}` does not exist in Strata (never ingested or wrong handle)."),
            "remedy": "Ingest the commit/memory via remember(action='save') or session(action='codebase', params={'action':'ingest_repo', ...}).", }),
        ));
    };

    let start_node = storage
        .get_node(&start_id)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("start node `{start_id}` disappeared"))?;
    let expected_node = storage
        .get_node(&expected_id)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("expected node `{expected_id}` disappeared"))?;

    let start_in_scope = storage
        .node_is_in_scope(&start_id, scope)
        .map_err(|e| e.to_string())?;
    let in_walk_scope = storage
        .node_is_in_scope(&expected_id, scope)
        .map_err(|e| e.to_string())?;
    if !start_in_scope || !in_walk_scope {
        return Ok(why_not_resp(
            "SCOPE_MISMATCH",
            json!({
                "why_not_reason": vestige_core::causal::WhyNotReason::NodeMissingOrOutOfScope,
                "from_id": start_id,
            "expected_id": expected_id,
            "walk_scope": scope,
            "detail": format!("Start node `{start_id}` or expected node `{expected_id}` is outside walk scope `{scope}` (cross-scope traversal is strictly disabled)."),
            "remedy": "Re-run causal_walk with the matching scope where both nodes were recorded.", }),
        ));
    }

    // Tier 2: Bitemporal validity check (`valid_until <= now`).
    let now = chrono::Utc::now();
    if expected_node.valid_until.is_some_and(|vu| vu <= now) {
        return Ok(json!({
            "tool": "causal_walk",
            "action": "why_not",
            "why_not_reason": vestige_core::causal::WhyNotReason::TemporallyInvalidAtT,
            "obstruction_code": "TEMPORALLY_INVALID_AT_T",
            "from_id": start_id,
            "expected_id": expected_id,
            "valid_until": expected_node.valid_until.map(|t| t.to_rfc3339()),
            "detail": format!("Expected node `{expected_id}` expired before the query instant."),
        }));
    }

    let edges = storage
        .get_all_connections()
        .map_err(|e| format!("failed to load edges: {e}"))?;

    if let Some(path) =
        constrained_backward_path(storage.as_ref(), scope, &start_id, &expected_id, &edges)
    {
        return Ok(why_not_resp(
            "ALREADY_REACHED",
            json!({
                "why_not_reason": vestige_core::causal::WhyNotReason::Reached,
                "from_id": start_id,
            "expected_id": expected_id,
            "hops": path.len(),
            "path": path,
            "detail": "No obstruction — expected_id IS reachable under standard causal_walk constraints.", }),
        ));
    }

    // Tier 3: Check if superseded or suppressed before edge obstructions.
    let superseder = edges
        .iter()
        .find(|e| e.link_type == "supersedes" && e.target_id == expected_id)
        .map(|e| e.source_id.clone());
    let is_suppressed = expected_node.tags.iter().any(|t| t == "suppressed");
    if superseder.is_some() || is_suppressed {
        return Ok(json!({
            "tool": "causal_walk",
            "action": "why_not",
            "why_not_reason": vestige_core::causal::WhyNotReason::SuppressedOrSuperseded,
            "obstruction_code": if superseder.is_some() { "SUPERSEDED_NODE" } else { "SUPPRESSED_NODE" },
            "from_id": start_id,
            "expected_id": expected_id,
            "superseded_by": superseder,
            "suppressed": is_suppressed,
            "detail": format!("Expected node `{expected_id}` is superseded or suppressed."),
        }));
    }

    if let Some(diag_path) = unconstrained_diagnostic_path(&start_id, &expected_id, &edges, false) {
        let touched_hops: Vec<&DiagHop> = diag_path
            .iter()
            .filter(|(_, _, kind, _)| kind == "touched")
            .collect();
        let path_json: Vec<Value> = diag_path
            .iter()
            .map(|(u, v, k, _)| json!({"from": u, "to": v, "edge": k}))
            .collect();

        if touched_hops.len() >= 2
            && let Some(cut) = touched_hops.get(1)
        {
            return Ok(why_not_resp(
                "TOUCHED_EDGE_CAP_OBSTRUCTION",
                json!({
                    "why_not_reason": vestige_core::causal::WhyNotReason::DirectionReversedObstruction,
                    "from_id": start_id,
                "expected_id": expected_id,
                "superseded_by": superseder,
                "touched_edges_on_path": touched_hops.len(),
                "blocking_cut_edge": { "from": cut.0, "to": cut.1, "edge": cut.2 },
                "unconstrained_path": path_json,
                "detail": format!(
                    "Path from `{start_id}` to `{expected_id}` crosses {} `touched` edges; causal_walk allows at most 1 `touched` edge per path (blocked at `{} --touched--> {}`).",
                    touched_hops.len(), cut.0, cut.1
                ),
                "remedy": format!(
                    "Promote the blocking co-touch into lineage: curate(action='link', source_id='{}', target_id='{}', link_type='derived_from')",
                    cut.0, cut.1
                ), }),
            ));
        }
        if u32::try_from(diag_path.len()).unwrap_or(u32::MAX) > WALK_MAX_DEPTH {
            return Ok(why_not_resp(
                "DEPTH_BOUND_OBSTRUCTION",
                json!({
                    "why_not_reason": vestige_core::causal::WhyNotReason::CutByRankCap,
                    "from_id": start_id,
                "expected_id": expected_id,
                "required_depth": diag_path.len(),
                "max_depth": WALK_MAX_DEPTH,
                "unconstrained_path": path_json,
                "detail": format!(
                    "Valid lineage path exists at depth {}, exceeding MAX_DEPTH ({WALK_MAX_DEPTH}).",
                    diag_path.len()
                ), }),
            ));
        }
    }

    if let Some(rev_path) = unconstrained_diagnostic_path(&start_id, &expected_id, &edges, true) {
        let path_json: Vec<Value> = rev_path
            .iter()
            .map(|(u, v, k, rev)| json!({"from": u, "to": v, "edge": k, "reversed": rev}))
            .collect();
        return Ok(why_not_resp(
            "DIRECTION_REVERSED_OBSTRUCTION",
            json!({
                "why_not_reason": vestige_core::causal::WhyNotReason::DirectionReversedObstruction,
                "from_id": start_id,
            "expected_id": expected_id,
            "superseded_by": superseder,
            "undirected_path": path_json,
            "detail": format!(
                "`{expected_id}` is connected to `{start_id}` only by traversing forward/downstream edges (it is downstream or sibling, not an upstream causal ancestor)."
            ),
            "remedy": "Use causal_walk(action='fence') for forward traversal, or verify edge direction (`derived_from` points from child -> parent).", }),
        ));
    }

    if let Some(sup_id) = superseder {
        return Ok(why_not_resp(
            "SUPERSEDED_NODE",
            json!({
                "why_not_reason": vestige_core::causal::WhyNotReason::SuppressedOrSuperseded,
                "from_id": start_id,
            "expected_id": expected_id,
            "superseded_by": sup_id,
            "detail": format!("`{expected_id}` has no path from `{start_id}` and was superseded by `{sup_id}`."), }),
        ));
    }

    let start_tags: HashSet<&str> = start_node.tags.iter().map(String::as_str).collect();
    let shared_anchors: Vec<&str> = expected_node
        .tags
        .iter()
        .map(String::as_str)
        .filter(|t| start_tags.contains(t))
        .collect();

    Ok(why_not_resp(
        "DISCONNECTED_COMPONENT",
        json!({
            "why_not_reason": vestige_core::causal::WhyNotReason::DisconnectedComponent,
            "from_id": start_id,
        "expected_id": expected_id,
        "shared_exact_tags": shared_anchors,
        "detail": format!(
            "No graph path (directed or undirected, within depth {WHY_NOT_DIAG_DEPTH}) connects `{start_id}` and `{expected_id}` in Strata."
        ),
        "remedy": format!(
            "Record the exact causal edge with curate(action='link', source_id='{start_id}', target_id='{expected_id}', link_type='derived_from')."
        ), }),
    ))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AblationHunk {
    pub index: usize,
    pub file: String,
    pub header: String,
    pub patch: String,
}

pub fn split_unified_diff_into_hunks(diff: &str) -> Vec<AblationHunk> {
    let mut out = Vec::new();
    let mut file_header = String::new();
    let mut current_file = String::new();
    let mut current_hunk_header = String::new();
    let mut current_hunk_body = String::new();

    let flush = |out: &mut Vec<AblationHunk>,
                 file_header: &str,
                 current_file: &str,
                 hunk_header: &mut String,
                 hunk_body: &mut String| {
        if !hunk_header.is_empty() && !file_header.is_empty() {
            let mut patch = String::with_capacity(file_header.len() + hunk_body.len());
            patch.push_str(file_header);
            patch.push_str(hunk_body);
            let idx = out.len();
            out.push(AblationHunk {
                index: idx,
                file: current_file.to_string(),
                header: hunk_header.clone(),
                patch,
            });
            hunk_header.clear();
            hunk_body.clear();
        }
    };

    for line in diff.lines() {
        if line.starts_with("diff --git ") {
            flush(
                &mut out,
                &file_header,
                &current_file,
                &mut current_hunk_header,
                &mut current_hunk_body,
            );
            file_header.clear();
            current_file.clear();
            file_header.push_str(line);
            file_header.push('\n');
        } else if line.starts_with("@@ ") {
            flush(
                &mut out,
                &file_header,
                &current_file,
                &mut current_hunk_header,
                &mut current_hunk_body,
            );
            current_hunk_header = line.to_string();
            current_hunk_body.push_str(line);
            current_hunk_body.push('\n');
        } else if current_hunk_header.is_empty() {
            if let Some(rest) = line.strip_prefix("+++ b/") {
                current_file = rest.to_string();
            } else if current_file.is_empty()
                && let Some(rest) = line.strip_prefix("--- a/")
            {
                current_file = rest.to_string();
            }
            file_header.push_str(line);
            file_header.push('\n');
        } else {
            current_hunk_body.push_str(line);
            current_hunk_body.push('\n');
        }
    }
    flush(
        &mut out,
        &file_header,
        &current_file,
        &mut current_hunk_header,
        &mut current_hunk_body,
    );
    out
}

struct WorktreeGuard {
    repo: PathBuf,
    worktree: PathBuf,
    _tempdir: tempfile::TempDir,
}

impl WorktreeGuard {
    fn create(repo: &Path, rev: &str) -> Result<Self, String> {
        let tempdir = tempfile::tempdir().map_err(|e| format!("tempdir failed: {e}"))?;
        let worktree = tempdir.path().join("wt");
        let wt_str = worktree
            .to_str()
            .ok_or_else(|| "non-UTF-8 worktree path".to_string())?;
        git_stdout(
            repo,
            &["worktree", "add", "--detach", "--quiet", wt_str, rev],
        )?;
        Ok(Self {
            repo: repo.to_path_buf(),
            worktree,
            _tempdir: tempdir,
        })
    }
}

impl Drop for WorktreeGuard {
    fn drop(&mut self) {
        if let Some(wt) = self.worktree.to_str() {
            let _ = git_cmd(&self.repo)
                .args(["worktree", "remove", "--force", wt])
                .output();
        }
    }
}

fn verify_oracle_gate(cwd: &Path, oracle_cmd: &str) -> Result<(), String> {
    let gate_verdict = crate::native_gate::evaluate_gate_request(GuardEvalRequest {
        event: "PreToolUse".into(),
        runtime: "vestige-mcp-ablate".into(),
        tool_name: "Bash".into(),
        command: Some(oracle_cmd.to_string()),
        cwd: Some(cwd.display().to_string()),
        authority: GuardAuthority::Agent,
        ..Default::default()
    });
    if gate_verdict.decision != GuardDecision::Allow {
        let rule = gate_verdict.rule_id.unwrap_or_else(|| "OPERATOR".into());
        return Err(format!(
            "oracle_cmd blocked by Operator gate ({rule}): {}",
            gate_verdict.reason
        ));
    }
    Ok(())
}

fn run_oracle(
    worktree: &Path,
    oracle_argv: &[String],
    per_run_timeout: std::time::Duration,
    global_deadline: std::time::Instant,
) -> Result<bool, String> {
    let outcome = super::git_native::run_sandboxed_oracle(
        worktree,
        oracle_argv,
        per_run_timeout,
        global_deadline,
    )?;
    if outcome.timed_out {
        return Err(format!(
            "sandboxed oracle {:?} timed out after {}ms",
            oracle_argv, outcome.elapsed_ms
        ));
    }
    Ok(outcome.passed)
}

/// Apply reverse patch purely in memory via byte-slice hunk rewriting first
/// (zero `git apply` subprocess), falling back to `git apply -R` only if needed.
fn apply_reverse_patch_hunk(worktree: &Path, hunk: &AblationHunk) -> bool {
    let rel = super::git_native::unquote_git_c_path(&hunk.file);
    let target = worktree.join(&rel);
    if let Ok(content) = std::fs::read_to_string(&target)
        && let Ok(parsed) = super::git_native::parse_unified_hunks(&hunk.patch)
        && !parsed.is_empty()
        && let Ok(reverted) = super::git_native::apply_hunks_in_memory(&content, &parsed, true)
        && std::fs::write(&target, reverted).is_ok()
    {
        return true;
    }
    let Ok(mut child) = Command::new("git")
        .arg("-C")
        .arg(worktree)
        .args(["apply", "-R", "--whitespace=nowarn", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    else {
        return false;
    };
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(hunk.patch.as_bytes());
    }
    child.wait().is_ok_and(|s| s.success())
}

pub async fn execute_ablate(args: Option<Value>) -> Result<Value, String> {
    let raw = args.unwrap_or_else(|| json!({}));
    let repo = validate_repo_dir(&raw)?;
    let commit_ref = raw
        .get("commit")
        .and_then(Value::as_str)
        .unwrap_or("HEAD")
        .trim()
        .to_string();
    let oracle_argv: Vec<String> = if let Some(arr) = raw
        .get("oracle_argv")
        .or_else(|| raw.get("oracleArgv"))
        .and_then(Value::as_array)
    {
        let parsed: Vec<String> = arr
            .iter()
            .filter_map(Value::as_str)
            .map(str::to_string)
            .collect();
        if parsed.is_empty() {
            return Err("oracle_argv must be a non-empty array of strings".to_string());
        }
        parsed
    } else {
        let oracle_cmd = raw
            .get("oracle_cmd")
            .or_else(|| raw.get("oracleCmd"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                "causal_walk action='ablate' requires `oracle_argv` or `oracle_cmd` (direct executable + arguments, no shell metacharacters)"
                    .to_string()
            })?;
        super::git_native::parse_oracle_argv(oracle_cmd)?
    };
    let oracle_cmd = oracle_argv.join(" ");
    let per_run_timeout_secs = raw
        .get("timeout_secs")
        .or_else(|| raw.get("timeoutSecs"))
        .and_then(Value::as_u64)
        .unwrap_or(super::git_native::DEFAULT_ORACLE_TIMEOUT_SECS)
        .clamp(1, super::git_native::MAX_ORACLE_TIMEOUT_SECS);
    let per_run_timeout = std::time::Duration::from_secs(per_run_timeout_secs);
    let global_deadline = std::time::Instant::now()
        + std::time::Duration::from_secs(super::git_native::GLOBAL_ABLATE_BUDGET_SECS);
    let max_hunks = raw
        .get("max_hunks")
        .or_else(|| raw.get("maxHunks"))
        .and_then(Value::as_u64)
        .map_or(16, |n| {
            usize::try_from(n)
                .unwrap_or(usize::MAX)
                .clamp(1, MAX_ABLATE_HUNKS_CAP)
        });

    verify_oracle_gate(&repo, &oracle_cmd)?;

    tokio::task::spawn_blocking(move || {
        let target_sha = git_stdout(
            &repo,
            &["rev-parse", "--verify", "--end-of-options", &commit_ref],
        )?
        .trim()
        .to_ascii_lowercase();
        let Ok(parent_raw) = git_stdout(
            &repo,
            &[
                "rev-parse",
                "--verify",
                "--end-of-options",
                &format!("{target_sha}^"),
            ],
        ) else {
            return Ok(json!({
                "tool": "causal_walk",
                "action": "ablate",
                "status": "root_commit_unsupported",
                "code": "ROOT_COMMIT_NO_PARENT",
                "commit": target_sha,
                "joint_minimality_verified": false,
                "detail": "Target commit is a root commit with no parent; differential hunk ablation requires a parent commit.",
            }));
        };
        let parent_sha = parent_raw.trim().to_ascii_lowercase();
        let guard = WorktreeGuard::create(&repo, &parent_sha)?;

        // Step 1: Tautology / Self-Confirming Test Proof (oracle MUST FAIL on parent commit!).
        let parent_passes = run_oracle(&guard.worktree, &oracle_argv, per_run_timeout, global_deadline)?;
        if parent_passes {
            return Ok(json!({
                "tool": "causal_walk",
                "action": "ablate",
                "status": "rejected_tautology",
                "code": "TAUTOLOGICAL_SELF_CONFIRMING_TEST",
                "commit": target_sha,
                "parent": parent_sha,
                "tautology_check": "failed",
                "detail": "oracle_cmd ALREADY PASSED on parent commit (before the fix). This is a self-confirming test and proves zero causal effect for the commit.",
            }));
        }

        // Step 2: Target commit MUST PASS oracle_cmd.
        git_stdout(&guard.worktree, &["checkout", "--quiet", "--force", &target_sha])?;
        let target_passes = run_oracle(&guard.worktree, &oracle_argv, per_run_timeout, global_deadline)?;
        if !target_passes {
            return Ok(json!({
                "tool": "causal_walk",
                "action": "ablate",
                "status": "target_failed",
                "code": "TARGET_NOT_GREEN",
                "commit": target_sha,
                "parent": parent_sha,
                "tautology_check": "passed",
                "detail": "oracle_cmd failed on target commit; cannot ablate a non-passing fix.",
            }));
        }

        let diff = git_stdout(
            &repo,
            &[
                "diff",
                "--no-ext-diff",
                "--no-color",
                "--unified=3",
                &parent_sha,
                &target_sha,
            ],
        )?;
        let hunks = split_unified_diff_into_hunks(&diff);
        if hunks.is_empty() {
            return Ok(json!({
                "tool": "causal_walk",
                "action": "ablate",
                "status": "no_text_hunks",
                "code": "NO_TEXT_DIFF_HUNKS",
                "commit": target_sha,
                "parent": parent_sha,
                "total_hunks": 0,
                "necessary_hunks": [],
                "superstitious_hunks": [],
                "coupled_hunks": [],
                "joint_minimality_verified": false,
                "detail": "Diff between parent and target produced zero text hunks (binary, mode-only, or pure rename); joint minimality cannot be claimed.",
            }));
        }
        let truncated_hunks = hunks.len() > max_hunks;
        let tested_hunks: Vec<&AblationHunk> = hunks.iter().take(max_hunks).collect();

        let mut necessary = Vec::new();
        let mut superstitious = Vec::new();
        let mut coupled = Vec::new();

        for hunk in &tested_hunks {
            let _ = git_stdout(
                &guard.worktree,
                &["checkout", "--quiet", "--force", &target_sha],
            );
            let _ = git_stdout(&guard.worktree, &["clean", "-fdq"]);
            if !apply_reverse_patch_hunk(&guard.worktree, hunk) {
                coupled.push(*hunk);
                continue;
            }
            let still_passes =
                run_oracle(&guard.worktree, &oracle_argv, per_run_timeout, global_deadline)?;
            if still_passes {
                superstitious.push(*hunk);
            } else {
                necessary.push(*hunk);
            }
        }

        let (joint_minimality_verified, interacting_hunk_warning) = if superstitious.is_empty() {
            (true, false)
        } else {
            let _ = git_stdout(
                &guard.worktree,
                &["checkout", "--quiet", "--force", &target_sha],
            );
            let _ = git_stdout(&guard.worktree, &["clean", "-fdq"]);
            let all_applied = superstitious
                .iter()
                .all(|h| apply_reverse_patch_hunk(&guard.worktree, h));
            if all_applied {
                let joint_passes =
                    run_oracle(&guard.worktree, &oracle_argv, per_run_timeout, global_deadline)?;
                (joint_passes, !joint_passes)
            } else {
                (false, true)
            }
        };

        let digest_input = format!(
            "ablate:{parent_sha}->{target_sha}:nec={}:sup={}:coup={}:joint={joint_minimality_verified}",
            necessary.len(),
            superstitious.len(),
            coupled.len()
        );
        let proof_digest = blake3::hash(digest_input.as_bytes()).to_hex().to_string();

        let hunk_json = |h: &&AblationHunk, verdict: &str| {
            json!({
                "index": h.index,
                "file": h.file,
                "header": h.header,
                "verdict": verdict,
            })
        };

        Ok(json!({
            "tool": "causal_walk",
            "action": "ablate",
            "status": "completed",
            "commit": target_sha,
            "parent": parent_sha,
            "tautology_check": "passed",
            "total_hunks": hunks.len(),
            "tested_hunks": tested_hunks.len(),
            "truncated": truncated_hunks,
            "necessary_hunks": necessary.iter().map(|h| hunk_json(h, "NECESSARY_CAUSE")).collect::<Vec<_>>(),
            "superstitious_hunks": superstitious.iter().map(|h| hunk_json(h, "SUPERSTITIOUS_NOISE")).collect::<Vec<_>>(),
            "coupled_hunks": coupled.iter().map(|h| hunk_json(h, "COUPLED_HUNK")).collect::<Vec<_>>(),
            "joint_minimality_verified": joint_minimality_verified,
            "interacting_hunk_warning": interacting_hunk_warning,
            "proof_digest_blake3": proof_digest,
            "note": "Halpern-Pearl counterfactual hunk ablation in an isolated temporary git worktree: verified oracle RED on parent, GREEN on target, and leave-one-hunk-out necessity per hunk.",
        }))
    })
    .await
    .map_err(|e| format!("ablate task failed: {e}"))?
}

pub fn enrich_walk_response(storage: &Storage, response: &mut Value) {
    let Some(causes) = response.get("causes").and_then(Value::as_array) else {
        return;
    };
    if causes.is_empty() {
        return;
    }

    let mut nodes_by_id: BTreeMap<String, KnowledgeNode> = BTreeMap::new();
    let mut ordered_cause_ids: Vec<String> = Vec::new();
    for row in causes {
        if let Some(id) = row.get("id").and_then(Value::as_str) {
            ordered_cause_ids.push(id.to_string());
            if let Ok(Some(node)) = storage.get_node(id) {
                nodes_by_id.insert(id.to_string(), node);
            }
        }
    }
    if let Some(starts) = response.get("starts").and_then(Value::as_array) {
        for s in starts {
            if let Some(id) = s.as_str()
                && let Ok(Some(node)) = storage.get_node(id)
            {
                nodes_by_id.insert(id.to_string(), node);
            }
        }
    }

    let diverse_causes = select_diverse_causes(causes, &nodes_by_id, 5);
    let interaction_pairs = detect_interaction_pairs(&ordered_cause_ids, &nodes_by_id);
    let all_edges = storage.get_all_connections().unwrap_or_default();
    let zombie_oscillations = detect_zombie_oscillations(&nodes_by_id, &all_edges);
    let trust_audit = audit_trust_floor(&ordered_cause_ids, &nodes_by_id, &all_edges);
    let env_drift = detect_env_drift(&nodes_by_id);

    if let Some(obj) = response.as_object_mut() {
        obj.insert("diverse_causes".to_string(), json!(diverse_causes));
        obj.insert("interaction_pairs".to_string(), json!(interaction_pairs));
        obj.insert(
            "zombie_oscillations".to_string(),
            json!(zombie_oscillations),
        );
        obj.insert("trust_audit".to_string(), trust_audit);
        obj.insert("env_drift".to_string(), json!(env_drift));
    }
}

fn anchor_set(node: &KnowledgeNode) -> BTreeSet<String> {
    node.tags
        .iter()
        .filter(|t| {
            t.starts_with("file:")
                || t.starts_with("pkg:")
                || t.starts_with("env:")
                || t.starts_with("cfg:")
                || t.starts_with("commit:")
        })
        .cloned()
        .collect()
}

fn select_diverse_causes(
    causes: &[Value],
    nodes_by_id: &BTreeMap<String, KnowledgeNode>,
    k: usize,
) -> Vec<Value> {
    let mut covered_anchors: HashSet<String> = HashSet::new();
    let mut chosen_indices: Vec<usize> = Vec::new();
    let mut used = vec![false; causes.len()];

    for _ in 0..k.min(causes.len()) {
        let mut best_idx: Option<usize> = None;
        let mut best_gain: usize = 0;

        for (idx, row) in causes.iter().enumerate() {
            if used.get(idx).copied().unwrap_or(true) {
                continue;
            }
            let id = val_str(row, "id", "");
            let gain = nodes_by_id.get(id).map_or(0, |n| {
                anchor_set(n)
                    .into_iter()
                    .filter(|a| !covered_anchors.contains(a))
                    .count()
            });
            if best_idx.is_none() || gain > best_gain {
                best_idx = Some(idx);
                best_gain = gain;
            }
        }
        let Some(pick) = best_idx else {
            break;
        };
        if !chosen_indices.is_empty() && best_gain == 0 {
            break;
        }
        if let Some(slot) = used.get_mut(pick) {
            *slot = true;
        }
        chosen_indices.push(pick);
        if let Some(id) = causes
            .get(pick)
            .and_then(|c| c.get("id"))
            .and_then(Value::as_str)
            && let Some(node) = nodes_by_id.get(id)
        {
            covered_anchors.extend(anchor_set(node));
        }
    }

    chosen_indices
        .into_iter()
        .filter_map(|idx| {
            let row = causes.get(idx)?;
            let id = row.get("id").and_then(Value::as_str)?;
            let anchors: Vec<String> = nodes_by_id
                .get(id)
                .map_or_default(|n| anchor_set(n).into_iter().collect());
            Some(json!({
                "id": id,
                "rank_index": idx,
                "distinct_anchors": anchors,
            }))
        })
        .collect()
}

fn detect_interaction_pairs(
    cause_ids: &[String],
    nodes_by_id: &BTreeMap<String, KnowledgeNode>,
) -> Vec<Value> {
    let mut file_to_commits: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
    for id in cause_ids {
        let Some(node) = nodes_by_id.get(id) else {
            continue;
        };
        let Some(sha) = extract_commit_sha_from_node(node) else {
            continue;
        };
        for file in node.tags.iter().filter_map(|t| t.strip_prefix("file:")) {
            file_to_commits
                .entry(file.to_string())
                .or_default()
                .push((id.clone(), sha.clone()));
        }
    }

    let mut pairs: BTreeMap<(String, String), (String, String, BTreeSet<String>)> = BTreeMap::new();
    for (file, commits) in file_to_commits {
        for (i, (id_a, sha_a)) in commits.iter().enumerate() {
            for (id_b, sha_b) in commits.iter().skip(i + 1) {
                if sha_a == sha_b {
                    continue;
                }
                let ((ka, kb), (sa, sb)) = if id_a <= id_b {
                    ((id_a.clone(), id_b.clone()), (sha_a.clone(), sha_b.clone()))
                } else {
                    ((id_b.clone(), id_a.clone()), (sha_b.clone(), sha_a.clone()))
                };
                pairs
                    .entry((ka, kb))
                    .or_insert_with(|| (sa, sb, BTreeSet::new()))
                    .2
                    .insert(file.clone());
            }
        }
    }

    pairs
        .into_iter()
        .take(10)
        .map(|((id_a, id_b), (sha_a, sha_b, files))| {
            json!({
                "commit_a": sha_a,
                "commit_b": sha_b,
                "memory_a": id_a,
                "memory_b": id_b,
                "shared_files": files.into_iter().collect::<Vec<_>>(),
                "hypothesis": "Multi-commit interaction candidate (TraceVIC/TrAC): both commits mutated overlapping file anchor(s); test joint contingency if single-commit bisect is inconclusive.",
            })
        })
        .collect()
}

fn detect_zombie_oscillations(
    nodes_by_id: &BTreeMap<String, KnowledgeNode>,
    edges: &[ConnectionRecord],
) -> Vec<Value> {
    let mut file_flips: BTreeMap<String, Vec<Value>> = BTreeMap::new();
    for edge in edges {
        if !matches!(edge.link_type.as_str(), "corrects" | "supersedes") {
            continue;
        }
        let (Some(src), Some(dst)) = (
            nodes_by_id.get(&edge.source_id),
            nodes_by_id.get(&edge.target_id),
        ) else {
            continue;
        };
        let dst_files: HashSet<&str> = dst
            .tags
            .iter()
            .filter_map(|t| t.strip_prefix("file:"))
            .collect();
        for f in src.tags.iter().filter_map(|t| t.strip_prefix("file:")) {
            if dst_files.contains(f) {
                file_flips.entry(f.to_string()).or_default().push(json!({
                    "source": edge.source_id,
                    "target": edge.target_id,
                    "edge": edge.link_type,
                }));
            }
        }
    }

    file_flips
        .into_iter()
        .filter(|(_, flips)| flips.len() >= 2)
        .map(|(file, flips)| {
            json!({
                "file": file,
                "flip_count": flips.len(),
                "flips": flips,
                "warning": "RETRACE oscillation cycle detected: >= 2 revert/supersede flips on the same file anchor.",
            })
        })
        .collect()
}

fn audit_trust_floor(
    cause_ids: &[String],
    nodes_by_id: &BTreeMap<String, KnowledgeNode>,
    edges: &[ConnectionRecord],
) -> Value {
    let mut tiers: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut untrusted_ids: HashSet<&str> = HashSet::new();
    for id in cause_ids {
        if let Some(node) = nodes_by_id.get(id) {
            let tier = trust_tier(node);
            *tiers.entry(tier).or_insert(0) += 1;
            if tier == "untrusted_external" {
                untrusted_ids.insert(id.as_str());
            }
        }
    }

    let mut laundering_alerts = Vec::new();
    if !untrusted_ids.is_empty() {
        for edge in edges {
            if LINEAGE_LINKS.contains(&edge.link_type.as_str())
                && untrusted_ids.contains(edge.target_id.as_str())
                && let Some(downstream) = nodes_by_id.get(&edge.source_id)
            {
                let dtier = trust_tier(downstream);
                if matches!(dtier, "owner_pinned" | "agent_derived") {
                    laundering_alerts.push(json!({
                        "code": "UNTRUSTED_UPSTREAM_LAUNDERING_RISK",
                        "untrusted_source_id": edge.target_id,
                        "downstream_id": edge.source_id,
                        "downstream_tier": dtier,
                        "edge": edge.link_type,
                    }));
                }
            }
        }
    }

    json!({
        "tier_counts": tiers,
        "laundering_risk": !laundering_alerts.is_empty(),
        "laundering_alerts": laundering_alerts,
    })
}

fn detect_env_drift(nodes_by_id: &BTreeMap<String, KnowledgeNode>) -> Vec<Value> {
    let mut key_values: BTreeMap<String, BTreeMap<String, Vec<String>>> = BTreeMap::new();
    for (id, node) in nodes_by_id {
        for tag in &node.tags {
            let Some((prefix, rest)) = tag.split_once(':') else {
                continue;
            };
            if !matches!(prefix, "env" | "cfg") {
                continue;
            }
            if let Some((key, val)) = rest.split_once(':')
                && !key.is_empty()
                && !val.is_empty()
            {
                key_values
                    .entry(format!("{prefix}:{key}"))
                    .or_default()
                    .entry(val.to_string())
                    .or_default()
                    .push(id.clone());
            }
        }
    }

    key_values
        .into_iter()
        .filter(|(_, vals)| vals.len() >= 2)
        .map(|(key, vals)| {
            let distinct: Vec<Value> = vals
                .into_iter()
                .map(|(v, ids)| json!({"value": v, "node_ids": ids}))
                .collect();
            json!({
                "key": key,
                "distinct_values": distinct,
                "warning": "OOM-RL II environment/config drift detected across causal chain.",
            })
        })
        .collect()
}

fn git_reverted_commits(repo: &Path) -> Vec<(String, String)> {
    const SEP: &str = "---VESTIGE-COMMIT-END---";
    let Ok(log) = git_stdout(
        repo,
        &[
            "log",
            "-n",
            "250",
            "--grep=This reverts commit ",
            &format!("--format=%H%n%B%n{SEP}"),
        ],
    ) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for block in log.split(SEP) {
        let mut lines = block.trim().lines();
        let Some(revert_sha) = lines.next().map(str::trim).filter(|s| is_full_sha(s)) else {
            continue;
        };
        let revert_lower = revert_sha.to_ascii_lowercase();
        for line in lines {
            if let Some(rest) = line.trim().strip_prefix("This reverts commit ") {
                let target = rest.trim_end_matches('.').trim();
                if is_full_sha(target) && seen.insert(target.to_ascii_lowercase()) {
                    out.push((target.to_ascii_lowercase(), revert_lower.clone()));
                }
            }
        }
    }
    out
}

pub fn git_native_zombie_matches(repo: &Path, proposed_diff: &str) -> (Option<String>, Vec<Value>) {
    let Some(proposed_pid) = git_patch_id_stable(repo, proposed_diff) else {
        return (None, Vec::new());
    };
    let mut matches = Vec::new();
    for (reverted_sha, revert_by_sha) in git_reverted_commits(repo) {
        if let Ok(commit_diff) = git_stdout(repo, &["show", "--format=", &reverted_sha])
            && git_patch_id_stable(repo, &commit_diff).as_deref() == Some(proposed_pid.as_str())
        {
            matches.push(json!({
                "code": "ZOMBIE_REGRESSION_DETECTED",
                "patch_id": proposed_pid,
                "reverted_commit": reverted_sha,
                "reverted_by_commit": revert_by_sha,
                "reason": format!(
                    "matches canonical git patch-id of commit {} previously reverted by {}",
                    prefix_str(&reverted_sha, 8),
                    prefix_str(&revert_by_sha, 8)
                ),
                "action": "STOP — this diff re-introduces a previously reverted commit. Inspect the revert commit before proceeding.",
            }));
        }
    }
    (Some(proposed_pid), matches)
}

fn node_scoped_to_other_files(node: &KnowledgeNode, target_path: &str) -> bool {
    let norm_target = target_path.trim_start_matches("./").replace('\\', "/");
    let mut has_file_tag = false;
    for tag in &node.tags {
        if let Some(raw) = tag.strip_prefix("file:") {
            has_file_tag = true;
            let nft = raw.trim_start_matches("./").replace('\\', "/");
            if nft == norm_target
                || nft.ends_with(&format!("/{norm_target}"))
                || norm_target.ends_with(&format!("/{nft}"))
            {
                return false;
            }
        }
    }
    has_file_tag
}

pub fn pre_edit_fence_summary(storage: &Storage, file: &str, cwd: Option<&Path>) -> Option<String> {
    let base = cwd.or_else(|| Path::new(file).parent())?.to_path_buf();
    if !base.exists() {
        return None;
    }
    let repo_root_str = git_stdout(&base, &["rev-parse", "--show-toplevel"]).ok()?;
    let repo_root = PathBuf::from(strip_windows_verbatim(repo_root_str.trim()));
    let rel = relativize_to_repo_root(file, &repo_root);

    let target = parse_fence_target(&rel)?;
    let mut blamed = blame_target(&repo_root, &target).unwrap_or_default();
    blamed.truncate(24);
    let seed_ids = collect_fence_seeds(storage, &blamed, &target.path);
    if seed_ids.is_empty() {
        return None;
    }
    let mut guarded = forward_fence_walk_local(storage, "user", &seed_ids);
    if let Some(codebase_scope) = repo_root
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty() && *s != "user")
    {
        for entry in forward_fence_walk_local(storage, codebase_scope, &seed_ids) {
            if !guarded
                .iter()
                .any(|(existing, _, _)| existing.id == entry.0.id)
            {
                guarded.push(entry);
            }
        }
    }
    let mut critical_ids = Vec::new();
    let mut why_clauses = Vec::new();
    let mut critical_seen: HashSet<String> = HashSet::new();
    for (node, via, _) in &guarded {
        if node_scoped_to_other_files(node, &target.path) {
            continue;
        }
        let (_, _, parsed_why, _, is_critical) = classify_guard_node(node, via);
        if is_critical && critical_seen.insert(node.id.clone()) {
            critical_ids.push(node.id.clone());
            if let Some(dw) = parsed_why
                && why_clauses.len() < 2
            {
                why_clauses.push(format!("{} ({})", node.id, dw.compact_guard_summary()));
            }
        }
    }
    if critical_ids.is_empty() {
        return None;
    }
    let preview: Vec<&str> = critical_ids.iter().take(3).map(String::as_str).collect();
    let why_suffix = if why_clauses.is_empty() {
        String::new()
    } else {
        format!(" Decision-Why: {}.", why_clauses.join(" || "))
    };
    Some(format!(
        "Chesterton's Fence [CRITICAL_FENCE]: `{}` is guarded by {} pinned/fix/decision-why Strata invariant(s) [{}].{why_suffix} Run causal_walk(action='fence') before altering guarded lines.",
        target.path,
        critical_ids.len(),
        preview.join(", "),
    ))
}

#[derive(Debug, Clone)]
pub struct PrAuditConfig {
    pub repo: PathBuf,
    pub base: String,
    pub head: String,
    pub oracle_cmd: Option<String>,
    pub max_hunks: usize,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct PrAuditReport {
    pub base_sha: String,
    pub head_sha: String,
    pub commits_audited: usize,
    pub files_touched: usize,
    pub proof_notes_present: usize,
    pub blocked_by_zombie: bool,
    pub zombie_matches: Vec<Value>,
    pub chesterton_fences: Vec<Value>,
    pub ablation: Option<Value>,
    pub proof_digest_blake3: String,
}

fn parse_old_side_ranges(diff: &str) -> Vec<(String, Vec<(u32, u32)>)> {
    let mut files: Vec<(String, Vec<(u32, u32)>)> = Vec::new();
    let mut current_path = String::new();
    for line in diff.lines() {
        if let Some(rest) = line.strip_prefix("--- ") {
            current_path = rest.strip_prefix("a/").unwrap_or("").to_string();
            if !current_path.is_empty() && !files.iter().any(|(p, _)| p == &current_path) {
                files.push((current_path.clone(), Vec::new()));
            }
        } else if let Some(rest) = line.strip_prefix("@@ ")
            && !current_path.is_empty()
            && let Some(spec) = rest.split_whitespace().find_map(|w| w.strip_prefix('-'))
        {
            let (start, count) = match spec.split_once(',') {
                Some((s, c)) => (s.parse::<u32>().ok(), c.parse::<u32>().ok()),
                None => (spec.parse::<u32>().ok(), Some(1)),
            };
            if let (Some(s), Some(c)) = (start, count)
                && s > 0
                && c > 0
                && let Some((_, ranges)) = files.last_mut()
            {
                ranges.push((s, s.saturating_add(c.saturating_sub(1))));
            }
        }
    }
    files
}

fn commit_subject_is_guard(subject: &str) -> bool {
    let lower = subject.trim().to_ascii_lowercase();
    GUARD_PREFIXES.iter().any(|p| lower.starts_with(p))
        || lower.contains("fixes #")
        || lower.contains("closes #")
        || lower.contains("regression")
}

pub fn run_pr_audit(
    storage: Option<&Storage>,
    cfg: &PrAuditConfig,
) -> Result<PrAuditReport, String> {
    if !cfg.repo.is_dir() {
        return Err(format!("repo '{}' is not a directory", cfg.repo.display()));
    }
    let base_sha = git_stdout(&cfg.repo, &["rev-parse", &cfg.base])?
        .trim()
        .to_ascii_lowercase();
    let head_sha = git_stdout(&cfg.repo, &["rev-parse", &cfg.head])?
        .trim()
        .to_ascii_lowercase();
    let range = format!("{base_sha}..{head_sha}");

    let commit_shas: Vec<String> = git_stdout(&cfg.repo, &["rev-list", "--no-merges", &range])
        .unwrap_or_default()
        .lines()
        .map(str::trim)
        .filter(|s| s.len() == 40)
        .map(str::to_ascii_lowercase)
        .collect();

    let mut zombie_matches = Vec::new();
    let mut seen_zombie: HashSet<(String, String)> = HashSet::new();
    let all_edges = storage
        .and_then(|st| st.get_all_connections().ok())
        .unwrap_or_default();

    let mut check_diff = |label: &str, diff_text: &str| {
        let (_, mut found) = git_native_zombie_matches(&cfg.repo, diff_text);
        if let Some(st) = storage {
            let (_, strata_found) = detect_zombie_patch(st, &cfg.repo, &all_edges, diff_text);
            found.extend(strata_found);
        }
        for mut z in found {
            let rev = val_str(&z, "reverted_commit", "").to_string();
            if seen_zombie.insert((label.to_string(), rev)) {
                if let Some(obj) = z.as_object_mut() {
                    obj.insert("offending_source".to_string(), json!(label));
                }
                zombie_matches.push(z);
            }
        }
    };

    for sha in &commit_shas {
        if let Ok(cdiff) = git_stdout(&cfg.repo, &["show", "--format=", sha]) {
            check_diff(prefix_str(sha, 8), &cdiff);
        }
    }
    if let Ok(net_diff) = git_stdout(
        &cfg.repo,
        &["diff", "--no-ext-diff", "--no-color", &base_sha, &head_sha],
    ) {
        check_diff("pr-net-diff", &net_diff);
    }

    let diff_u0 = git_stdout(
        &cfg.repo,
        &[
            "diff",
            "-U0",
            "--no-ext-diff",
            "--no-color",
            &base_sha,
            &head_sha,
        ],
    )
    .unwrap_or_default();
    let touched_old = parse_old_side_ranges(&diff_u0);
    let files_touched = touched_old.len();
    let mut chesterton_fences = Vec::new();
    let mut seen_fence: HashSet<(String, String)> = HashSet::new();

    for (file, ranges) in touched_old.iter().take(24) {
        for &(start, end) in ranges.iter().take(4) {
            let span = format!("{start},{end}");
            let Ok(blame_out) = git_stdout(
                &cfg.repo,
                &["blame", "--porcelain", &base_sha, "-L", &span, "--", file],
            ) else {
                continue;
            };
            let blamed_shas: BTreeSet<String> = blame_out
                .lines()
                .filter_map(|l| l.split_whitespace().next())
                .filter(|tok| is_nonzero_full_sha(tok))
                .map(str::to_ascii_lowercase)
                .collect();
            for sha in blamed_shas {
                if !seen_fence.insert((file.clone(), sha.clone())) {
                    continue;
                }
                let meta = git_stdout(&cfg.repo, &["show", "-s", "--format=%an\t%s", &sha])
                    .unwrap_or_default();
                let (author, subject) = meta.trim().split_once('\t').map_or_else(
                    || ("unknown".to_string(), String::new()),
                    |(a, s)| (a.to_string(), s.to_string()),
                );
                let strata_guards =
                    storage.map_or_else(Vec::new, |st| resolve_commit_handles(st, &sha));

                if commit_subject_is_guard(&subject) || !strata_guards.is_empty() {
                    let severity = if !strata_guards.is_empty()
                        || subject.to_ascii_lowercase().starts_with("revert")
                    {
                        "CRITICAL_FENCE"
                    } else {
                        "GUARDED_FENCE"
                    };
                    chesterton_fences.push(json!({
                        "file": file,
                        "lines_at_base": format!("{start}-{end}"),
                        "blamed_commit": sha,
                        "author": author,
                        "subject": subject,
                        "strata_records": strata_guards,
                        "severity": severity,
                    }));
                }
            }
        }
    }

    let proof_notes_present = commit_shas
        .iter()
        .filter(|sha| {
            git_stdout(
                &cfg.repo,
                &["notes", "--ref=refs/notes/vestige-proof", "show", sha],
            )
            .is_ok()
        })
        .count();

    let ablation = if let Some(ref oracle) = cfg.oracle_cmd {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|e| format!("failed to build runtime for ablation: {e}"))?;
        Some(rt.block_on(execute_ablate(Some(json!({
            "repoPath": cfg.repo.display().to_string(),
            "commit": head_sha,
            "oracle_cmd": oracle,
            "max_hunks": cfg.max_hunks,
        }))))?)
    } else {
        None
    };

    let blocked_by_zombie = !zombie_matches.is_empty();
    let digest_input = format!(
        "pr-audit:{base_sha}..{head_sha}:commits={}:files={files_touched}:zombies={}:fences={}:notes={proof_notes_present}",
        commit_shas.len(),
        zombie_matches.len(),
        chesterton_fences.len(),
    );
    let proof_digest_blake3 = blake3::hash(digest_input.as_bytes()).to_hex().to_string();

    Ok(PrAuditReport {
        base_sha,
        head_sha,
        commits_audited: commit_shas.len(),
        files_touched,
        proof_notes_present,
        blocked_by_zombie,
        zombie_matches,
        chesterton_fences,
        ablation,
        proof_digest_blake3,
    })
}

pub fn render_pr_audit_markdown(report: &PrAuditReport) -> String {
    let status_badge = if report.blocked_by_zombie {
        "🔴 **BLOCKED — ZOMBIE REGRESSION DETECTED**"
    } else if !report.chesterton_fences.is_empty() {
        "🟡 **PASSED WITH CHESTERTON'S FENCE WARNINGS**"
    } else {
        "🟢 **VERIFIED CLEAN**"
    };

    let mut md = String::new();
    let _ = write!(
        md,
        "<!-- vestige-causal-gate -->\n## ⚡ Vestige Causal Gate — Deterministic Proof Card\n\n**Status:** {status_badge}\n\n| Metric | Value |\n| :--- | :--- |\n| **Range** | `{}..{}` ({} commits, {} files) |\n| **Zombie Regressions (`patch-id --stable`)** | **{}** |\n| **Chesterton's Fence Guards Touched** | **{}** |\n| **Signed `refs/notes/vestige-proof` Commits** | **{}/{}** |\n| **BLAKE3 Audit Digest** | `{}` |\n\n",
        prefix_str(&report.base_sha, 8),
        prefix_str(&report.head_sha, 8),
        report.commits_audited,
        report.files_touched,
        report.zombie_matches.len(),
        report.chesterton_fences.len(),
        report.proof_notes_present,
        report.commits_audited,
        prefix_str(&report.proof_digest_blake3, 24),
    );

    if !report.zombie_matches.is_empty() {
        md.push_str("### 🚨 Zombie-Regression Tombstone Hits (`git patch-id --stable`)\n\n| PR Source | Re-Introduced Commit | Originally Reverted By | Canonical Patch-ID |\n| :--- | :--- | :--- | :--- |\n");
        for z in &report.zombie_matches {
            let src = val_str(z, "offending_source", "?");
            let rev = val_str(z, "reverted_commit", "?");
            let by = z
                .get("reverted_by_commit")
                .and_then(Value::as_str)
                .or_else(|| z.get("tombstone_memory_id").and_then(Value::as_str))
                .unwrap_or("?");
            let pid = val_str(z, "patch_id", "?");
            let _ = writeln!(
                md,
                "| `{src}` | `{}` | `{}` | `{}` |",
                prefix_str(rev, 8),
                prefix_str(by, 12),
                prefix_str(pid, 12)
            );
        }
        md.push('\n');
    }

    if !report.chesterton_fences.is_empty() {
        md.push_str("### 🛡️ Forward Chesterton's Fence Audit (Prior Fixes/Reverts Modified)\n\n| Severity | File & Lines (`base`) | Blamed Commit | Author | Original Guard Subject |\n| :--- | :--- | :--- | :--- | :--- |\n");
        for f in report.chesterton_fences.iter().take(20) {
            let sev = val_str(f, "severity", "GUARDED_FENCE");
            let file = val_str(f, "file", "?");
            let lines = val_str(f, "lines_at_base", "?");
            let sha = val_str(f, "blamed_commit", "?");
            let author = val_str(f, "author", "?");
            let subj = val_str(f, "subject", "").replace('|', "\\|");
            let _ = writeln!(
                md,
                "| `{sev}` | `{file}:{lines}` | `{}` | {author} | {subj} |",
                prefix_str(sha, 8)
            );
        }
        md.push('\n');
    }

    if let Some(ref abl) = report.ablation {
        let status = val_str(abl, "status", "unknown");
        let taut = val_str(abl, "tautology_check", "unknown");
        let nec = abl
            .get("necessary_hunks")
            .and_then(Value::as_array)
            .map_or(0, Vec::len);
        let sup = abl
            .get("superstitious_hunks")
            .and_then(Value::as_array)
            .map_or(0, Vec::len);
        let _ = write!(
            md,
            "### 🔬 Halpern–Pearl Counterfactual Hunk Ablation\n\n- **Status:** `{status}` · **Tautology Check:** `{taut}` · **Necessary Hunks:** `{nec}` · **Superstitious Noise Hunks:** `{sup}`\n\n"
        );
    }

    md.push_str("---\n*Computed 100% locally by **Vestige** — zero LLMs, zero vectors, zero cloud, \\$0.00.*\n");
    md
}

pub fn render_pr_audit_sarif(report: &PrAuditReport) -> Value {
    let mut results: Vec<Value> = Vec::new();
    for z in &report.zombie_matches {
        let src = val_str(z, "offending_source", "PR");
        let rev = val_str(z, "reverted_commit", "?");
        let pid = val_str(z, "patch_id", "?");
        let uri = val_str(z, "file", "README.md");
        results.push(json!({
            "ruleId": "VST-ZOMBIE-001",
            "level": "error",
            "message": {
                "text": format!(
                    "Zombie regression detected: `{src}` matches canonical `git patch-id --stable` ({}) of previously reverted commit `{}`.",
                    prefix_str(pid, 12),
                    prefix_str(rev, 8)
                )
            },
            "locations": [{
                "physicalLocation": {
                    "artifactLocation": { "uri": uri },
                    "region": { "startLine": 1 }
                }
            }]
        }));
    }
    for f in &report.chesterton_fences {
        let file = val_str(f, "file", "unknown");
        let start_line = val_str(f, "lines_at_base", "1")
            .split('-')
            .next()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(1)
            .max(1);
        let sev = val_str(f, "severity", "GUARDED_FENCE");
        let sha = val_str(f, "blamed_commit", "?");
        let subj = val_str(f, "subject", "");
        results.push(json!({
            "ruleId": "VST-FENCE-001",
            "level": if sev == "CRITICAL_FENCE" { "error" } else { "warning" },
            "message": {
                "text": format!(
                    "Chesterton's Fence ({sev}): modifies lines originally guarded by `{}` ({subj}).",
                    prefix_str(sha, 8)
                )
            },
            "locations": [{
                "physicalLocation": {
                    "artifactLocation": { "uri": file },
                    "region": { "startLine": start_line }
                }
            }]
        }));
    }
    json!({
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [{
            "tool": {
                "driver": {
                    "name": "Vestige Causal Gate",
                    "version": env!("CARGO_PKG_VERSION"),
                    "informationUri": "https://github.com/samvallad33/vestige",
                    "rules": [
                        {
                            "id": "VST-ZOMBIE-001",
                            "name": "ZombieRegressionPatchId",
                            "shortDescription": { "text": "Commit re-introduces a previously reverted patch-id" },
                            "defaultConfiguration": { "level": "error" }
                        },
                        {
                            "id": "VST-FENCE-001",
                            "name": "ChestertonsFenceGuardTouched",
                            "shortDescription": { "text": "PR modifies code lines blamed to a prior fix, revert, or pinned Strata guard" },
                            "defaultConfiguration": { "level": "warning" }
                        }
                    ]
                }
            },
            "properties": {
                "baseSha": report.base_sha,
                "headSha": report.head_sha,
                "blockedByZombie": report.blocked_by_zombie,
                "proofDigestBlake3": report.proof_digest_blake3
            },
            "results": results
        }]
    })
}
