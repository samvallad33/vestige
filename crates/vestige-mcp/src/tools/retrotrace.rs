//! `retrotrace` MCP tool — bounded backward BFS over recorded causal edges,
//! forward blast-radius projection, plus dispatch for `fence`, `prove`, `why_not`, and `ablate`.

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

#[path = "retrotrace/authority.rs"]
mod authority;
#[path = "retrotrace/blast.rs"]
mod blast;
#[path = "retrotrace/classify.rs"]
mod classify;
#[path = "retrotrace/git_rank.rs"]
mod git_rank;
#[path = "retrotrace/payload.rs"]
mod payload;
#[path = "retrotrace/rank.rs"]
mod rank;
#[path = "retrotrace/scope.rs"]
mod scope;
pub use authority::*;
use blast::execute_forward_blast;
pub(crate) use classify::*;
use git_rank::{
    apply_version_range, extend_revert_ancestry, git_admissible, git_rank, git_root_from_touchers,
    git_structure, upstream_note_for,
};
use payload::{GitQuery, Revision, resolve_git_frames, walk_payload};
pub(crate) use rank::*;
use scope::{
    collect_in_scope_edges, commit_sha, failure_revision, file_anchors_in_scope, file_miss_reason,
    full_sha, git_root_of, locator_of, match_paths, normalize_path, package_anchors_in_scope,
    packages_on_parent_chain, recorded_package,
};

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
            "action": { "type": "string", "enum": ["walk", "blast", "fence", "why_not", "prove"], "default": "walk", "description": "'walk' follows recorded causal edges backward (zero-friction intake accepts file/files/symbol/target/raw_trace). 'blast' (or direction='forward') projects downstream incidents, owner directives, and contracts. 'fence' runs pre-edit Chesterton's Fence blame+Strata guard check. 'why_not' explains minimal graph obstructions. 'prove' bundles signed Reflex test witnesses." },
            "direction": { "type": "string", "enum": ["backward", "forward"], "default": "backward", "description": "Use 'forward' on action='walk' to run forward blast-radius projection." },
            "from_handle": { "type": "string", "description": "For walk/blast/why_not: exact memory ID, bare file path, or handle such as commit:<sha>." },
            "file": { "type": "string", "description": "Shorthand file path (auto-strips ./, :line, #symbol) for walk/blast." },
            "files": { "type": "array", "items": {"type": "string"}, "description": "Shorthand list of file paths for walk/blast." },
            "symbol": { "type": "string", "description": "Shorthand symbol name for walk/blast." },
            "target": { "type": "string", "description": "Shorthand file/symbol/handle target for walk/blast." },
            "raw_trace": { "type": "string", "description": "Pasted compiler error or stack trace; deterministically extracts mem- ids and file paths for walk." },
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
    #[serde(default)]
    file: Option<String>,
    #[serde(default)]
    files: Option<Vec<String>>,
    #[serde(default)]
    symbol: Option<String>,
    #[serde(default)]
    target: Option<String>,
    #[serde(default, alias = "rawTrace")]
    raw_trace: Option<String>,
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
