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

#[path = "causal_frontier/ablate.rs"]
mod ablate;
#[path = "causal_frontier/fence.rs"]
mod fence;
#[path = "causal_frontier/pr_audit.rs"]
mod pr_audit;
#[path = "causal_frontier/rank.rs"]
mod rank;
#[path = "causal_frontier/why_not.rs"]
mod why_not;
pub use ablate::*;
pub use fence::*;
pub use pr_audit::*;
pub use rank::*;
pub use why_not::*;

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
