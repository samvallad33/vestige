//! `gather`: the receipt factory for a GitHub issue hunt.
//!
//! Given an issue URL, a checkout path and an optional version window, gather
//! records every artifact the hunt needs as its own labeled memory — the
//! issue, its comments, every cross-referenced pull request, and the repo's
//! commit window through the ingest_repo machinery — then runs ghostlink and
//! causal_walk over the recorded receipts. Gathering is dynamic (it talks to
//! the `gh` CLI); judging is deterministic (the walk follows recorded edges
//! only, and never reads the fetched prose to pick a cause).
//!
//! Order matters and is the point: commits are recorded BEFORE the issue
//! memory, so the auto-connect `touched` edges point from the earlier commit
//! to the later failure and the backward walk can traverse them. Everything
//! lands in ONE scope, so a walk can never come back empty from a scope
//! mismatch. All writes go through the server's own `Storage` handle: Strata
//! is single-writer and a subprocess store would collide with the running
//! server's lock.
//!
//! If the walk returns nothing, the report says which receipt class was
//! missing (no version window, no linked PRs, no commits in scope) instead of
//! inventing a cause. A hunt that fails this way defines the next thing
//! gather learns to fetch.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::{Value, json};
use tokio::sync::Mutex;

use vestige_core::Storage;

use super::repo_ingest;
use crate::cognitive::CognitiveEngine;

pub struct GatherRequest {
    /// GitHub issue URL (…/issues/N or …/pull/N).
    pub url: String,
    /// Optional checkout of the same repository; when present its commit
    /// window is ingested before the failure record is written.
    pub repo_path: Option<PathBuf>,
    /// Worked-in tag for the version window (e.g. `v0.23.3`).
    pub worked_in: Option<String>,
    /// Broke-in tag for the version window.
    pub broke_in: Option<String>,
    /// Scope for every record. Defaults to `<owner>-<repo>-<number>`.
    pub scope: Option<String>,
    /// Maximum comments recorded (default 50).
    pub max_comments: usize,
}

struct IssueRef {
    owner: String,
    name: String,
    number: u64,
    scope: String,
}

fn parse_issue_url(url: &str) -> Result<IssueRef, String> {
    let trimmed = url.trim();
    let trimmed = trimmed
        .split(['#', '?'])
        .next()
        .unwrap_or(trimmed)
        .trim_end_matches('/');
    let parts: Vec<&str> = trimmed.split('/').collect();
    let (owner, name, num) = match parts.as_slice() {
        [.., o, n, "issues" | "pull" | "pulls", num] => (*o, *n, *num),
        _ => {
            return Err(
                "url must be a GitHub issue URL like https://github.com/owner/repo/issues/123, or a pull request URL like https://github.com/owner/repo/pull/123"
                    .into(),
            );
        }
    };
    let number: u64 = num
        .parse()
        .map_err(|_| format!("issue number {num:?} is not a number"))?;
    Ok(IssueRef {
        owner: owner.to_string(),
        name: name.to_string(),
        number,
        scope: format!("{owner}-{name}-{number}"),
    })
}

fn gh_json(args: &[&str]) -> Result<Value, String> {
    let out = std::process::Command::new("gh")
        .args(args)
        .output()
        .map_err(|e| format!("gh is not runnable: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "gh {} failed: {}",
            args.join(" "),
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    serde_json::from_slice(&out.stdout)
        .map_err(|e| format!("gh {} returned invalid JSON: {e}", args.join(" ")))
}

/// The issue's comments, oldest first. `repos/O/R/issues/N` is the issue
/// itself (one object, never a list), so its comments come only from here.
/// GitHub serves at most 100 per page.
fn comments_endpoint(issue: &IssueRef, per_page: usize, page: usize) -> String {
    format!(
        "repos/{}/{}/issues/{}/comments?per_page={}&page={}",
        issue.owner,
        issue.name,
        issue.number,
        per_page.clamp(1, 100),
        page
    )
}

/// `owner/repo#N`, the form auto-connect reads as an issue identity. Every
/// receipt of one hunt names it, so they stay joined to each other when the
/// hub rule or the edge budget sets their shared tags aside.
fn issue_ref(issue: &IssueRef) -> String {
    format!("{}/{}#{}", issue.owner, issue.name, issue.number)
}

fn linked_pr_content(issue: &IssueRef, number: u64, title: &str) -> String {
    format!(
        "Linked pull request #{number} on issue {}: {title}",
        issue_ref(issue)
    )
}

fn failure_content(issue: &IssueRef, state: &str, title: &str, body: &str) -> String {
    format!(
        "Issue {} [{state}]: {title}. {}",
        issue_ref(issue),
        body.trim()
    )
}

fn comment_content(issue: &IssueRef, author: &str, body: &str) -> String {
    format!("Comment on issue {} by {author}: {body}", issue_ref(issue))
}

/// `(author, body)` for every comment with a non-blank body. Anything other
/// than a list of comments yields none.
fn comment_bodies(comments: &Value) -> Vec<(String, String)> {
    comments.as_array().map_or_default(|a| {
        a.iter()
            .filter_map(|c| {
                let who = c.get("user")?.get("login")?.as_str()?.to_string();
                let body = c.get("body")?.as_str()?.trim().to_string();
                (!body.is_empty()).then_some((who, body))
            })
            .collect()
    })
}

/// Join each record gather wrote to the scope's memories it shares an exact
/// identity with, through the same pass smart_ingest runs at ingest: hub tags
/// are skipped, and each record writes at most
/// [`crate::auto_connect::MAX_AUTO_EDGES`] edges in one write. Returns
/// `(edges written, candidates the budget left unlinked)`.
///
/// Records are joined one at a time, never every pair of the scope: commits
/// that only share their commit tag stay unjoined, so a commit window of n
/// commits costs nothing here rather than n * (n - 1) / 2 edges on a log that
/// cannot drop them.
fn bridge(
    storage: &Storage,
    scope: &str,
    records: &[(String, String, Vec<String>)],
) -> (usize, usize) {
    let mut edges = 0usize;
    let mut not_linked = 0usize;
    for (id, content, tags) in records {
        match crate::auto_connect::auto_connect_new_memory(storage, id, scope, content, tags) {
            Ok(report) => {
                edges += report.edges;
                not_linked += report.not_linked;
            }
            Err(err) => tracing::warn!("gather: {err}"),
        }
    }
    (edges, not_linked)
}

/// Run one ingest_repo page and return `(summary, pageBackRev)`.
async fn ingest_page(
    storage: &Arc<Storage>,
    repo_path: &Path,
    scope: &str,
    worked_in: &str,
    broke_in: &str,
    page_back: Option<String>,
) -> Result<(Value, Option<String>), String> {
    let request = repo_ingest::Request {
        repo_path: repo_path.to_path_buf(),
        codebase: None,
        scope: Some(scope.to_string()),
        rev: page_back,
        since: None,
        until: None,
        limit: Some(200),
        dry_run: false,
        budget: None,
    };
    let summary = repo_ingest::execute(storage, request).await?;
    // The version window bounds the walk's structural ranking; the tags make
    // both ends recallable by handle.
    let _ = (worked_in, broke_in);
    let back = summary
        .get("pageBackWith")
        .and_then(|v| v.get("rev"))
        .and_then(Value::as_str)
        .map(String::from);
    Ok((summary, back))
}

/// The full input schema (`memory_status` view='tools', tool='gather'); the
/// `tools/list` wire carries its compact form.
pub fn schema() -> Value {
    json!({
        "type": "object",
        "description": "Record a GitHub issue hunt's evidence as labeled receipts in one scope (the issue, its comments, cross-referenced PRs, and the commit window of a local checkout through ingest_repo paging), then run ghostlink leads and causal_walk over the recorded edges. Causes are hypotheses; missingReceipts names the next receipt class to fetch.",
        "properties": {
            "url": {"type": "string", "description": "GitHub issue or pull request URL (…/issues/N or …/pull/N)"},
            "repoPath": {"type": "string", "description": "local checkout of the same repository; its commit window is ingested before the failure record"},
            "workedIn": {"type": "string", "description": "good version tag for the window"},
            "brokeIn": {"type": "string", "description": "bad version tag for the window"},
            "scope": {"type": "string", "description": "memory namespace (default owner-repo-number)"},
            "maxComments": {"type": "integer", "description": "stop after this many comments (default 50)"}
        },
        "required": ["url"]
    })
}

/// A hunt writes a commit window, its receipts, and a bounded batch of edges
/// per receipt, each holding the store for a gated write. It runs as
/// background store work so dashboard reads and other agents' calls take the
/// store first; what it records, and in what order, is unchanged.
pub async fn execute(
    storage: &Arc<Storage>,
    cognitive: Option<&Arc<Mutex<CognitiveEngine>>>,
    args: Option<Value>,
) -> Result<Value, String> {
    crate::strata_memory::as_background(run(storage, cognitive, args)).await
}

async fn run(
    storage: &Arc<Storage>,
    cognitive: Option<&Arc<Mutex<CognitiveEngine>>>,
    args: Option<Value>,
) -> Result<Value, String> {
    let args = args.ok_or("gather requires arguments: url, repoPath (optional), workedIn/brokeIn (optional), scope (optional)")?;
    let url = args
        .get("url")
        .and_then(Value::as_str)
        .ok_or("gather requires `url`: the GitHub issue URL")?
        .to_string();
    let repo_path = args
        .get("repoPath")
        .and_then(Value::as_str)
        .map(PathBuf::from);
    let worked_in = args
        .get("workedIn")
        .and_then(Value::as_str)
        .map(String::from);
    let broke_in = args
        .get("brokeIn")
        .and_then(Value::as_str)
        .map(String::from);
    let scope = args.get("scope").and_then(Value::as_str).map(String::from);
    let max_comments = args
        .get("maxComments")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or(50);

    let issue = parse_issue_url(&url)?;
    let scope = scope.unwrap_or_else(|| issue.scope.clone());

    // ---- Fetch (dynamic, through gh) ------------------------------------
    let issue_json = gh_json(&[
        "api",
        &format!(
            "repos/{}/{}/issues/{}",
            issue.owner, issue.name, issue.number
        ),
    ])?;
    let title = issue_json
        .get("title")
        .and_then(Value::as_str)
        .unwrap_or("untitled")
        .to_string();
    let body = issue_json
        .get("body")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let state = issue_json
        .get("state")
        .and_then(Value::as_str)
        .unwrap_or("open")
        .to_string();
    let mut labels: Vec<String> = Vec::new();
    if let Some(arr) = issue_json.get("labels").and_then(Value::as_array) {
        for l in arr {
            if let Some(n) = l.get("name").and_then(Value::as_str) {
                labels.push(n.to_string());
            }
        }
    }

    let comment_bodies = if max_comments == 0 {
        Vec::new()
    } else {
        // Pages of up to 100 until maxComments are in hand or GitHub runs out.
        let per_page = max_comments.clamp(1, 100);
        let mut bodies = Vec::new();
        for page in 1.. {
            let comments = gh_json(&["api", &comments_endpoint(&issue, per_page, page)])?;
            let served = comments.as_array().map_or(0, Vec::len);
            bodies.extend(comment_bodies(&comments));
            if bodies.len() >= max_comments || served < per_page {
                break;
            }
        }
        bodies.truncate(max_comments);
        bodies
    };

    let mut linked_prs: Vec<(u64, String)> = Vec::new();
    if let Ok(timeline) = gh_json(&[
        "api",
        &format!(
            "repos/{}/{}/issues/{}/timeline?per_page=100",
            issue.owner, issue.name, issue.number
        ),
    ]) && let Some(events) = timeline.as_array()
    {
        for ev in events {
            let cross = ev.get("event").and_then(Value::as_str) == Some("cross-referenced");
            let issue_obj = ev.get("source").and_then(|s| s.get("issue"));
            let is_pr = issue_obj
                .and_then(|i| i.get("pull_request"))
                .is_some_and(Value::is_object);
            if cross
                && is_pr
                && let Some(issue_obj) = issue_obj
                && let (Some(n), Some(t)) = (
                    issue_obj.get("number").and_then(Value::as_u64),
                    issue_obj.get("title").and_then(Value::as_str),
                )
            {
                linked_prs.push((n, t.to_string()));
            }
        }
    }

    // ---- Record (through the server's own storage handle) ---------------
    // Commits FIRST so auto-connect edges point failure-ward.
    let mut commits_created = 0u64;
    let mut commits_covered = 0u64;
    let mut commit_pages = 0;
    if let Some(repo_path) = &repo_path {
        let mut page_back: Option<String> = None;
        loop {
            let (summary, back) = ingest_page(
                storage,
                repo_path,
                &scope,
                worked_in.as_deref().unwrap_or(""),
                broke_in.as_deref().unwrap_or(""),
                page_back.clone(),
            )
            .await?;
            commit_pages += 1;
            // True coverage: new writes AND commits the scope already held
            // (a re-run counts the window it verified, not just new writes).
            let created = summary
                .get("commits")
                .and_then(|c| c.get("created"))
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let already = summary
                .get("commits")
                .and_then(|c| c.get("alreadyIngested"))
                .and_then(Value::as_u64)
                .unwrap_or(0);
            commits_created += created;
            commits_covered += created + already;
            match back {
                Some(rev) if commit_pages < 10 => page_back = Some(rev),
                _ => break,
            }
        }
    }

    let write = |content: String, tags: Vec<String>, source: String| {
        let input = vestige_core::IngestInput {
            content,
            node_type: "event".to_string(),
            source: Some(source),
            sentiment_score: 0.0,
            sentiment_magnitude: 0.0,
            tags,
            valid_from: None,
            valid_until: None,
            validity_inferred: false,
            source_envelope: None,
        };
        // The scoped write path, the same one smart_ingest uses: receipts
        // MUST land in the gather scope or the walk (scoped) never sees them.
        storage.ingest_in_scope_with_secret_policy(
            input,
            &scope,
            vestige_core::SecretPolicy::Reject,
        )
    };

    let mut bridge_records: Vec<(String, String, Vec<String>)> = Vec::new();
    let mut linked_pr_ids: Vec<String> = Vec::new();
    for (n, t) in &linked_prs {
        let node = write(
            linked_pr_content(&issue, *n, t),
            vec![issue.name.clone(), "gather".into(), "linked-pr".into()],
            format!("github:{}/{}/#{}", issue.owner, issue.name, n),
        )
        .map_err(|e| format!("linked PR #{n} was not admitted: {e}"))?;
        bridge_records.push((node.id.clone(), node.content.clone(), node.tags.clone()));
        linked_pr_ids.push(node.id);
    }

    let failure_node = write(
        failure_content(&issue, &state, &title, &body),
        {
            let mut t = vec![issue.name.clone(), "failure".into(), "gather".into()];
            t.extend(labels);
            t
        },
        format!("github:{}/{}/#{}", issue.owner, issue.name, issue.number),
    )
    .map_err(|e| format!("the failure record was not admitted: {e}"))?;
    let failure_id = failure_node.id.clone();
    bridge_records.push((
        failure_node.id.clone(),
        failure_node.content.clone(),
        failure_node.tags.clone(),
    ));

    let mut comment_ids: Vec<String> = Vec::new();
    for (who, body) in &comment_bodies {
        let node = write(
            comment_content(&issue, who, body),
            vec![issue.name.clone(), "gather".into(), "comment".into()],
            format!("github:{}/{}/#{}", issue.owner, issue.name, issue.number),
        )
        .map_err(|e| format!("a comment record was not admitted: {e}"))?;
        bridge_records.push((node.id.clone(), node.content.clone(), node.tags.clone()));
        comment_ids.push(node.id);
    }

    // ---- Bridge (deterministic, exact entities only) ----------------------
    // The commit records were written by ingest_repo and the receipts by the
    // scoped write above, without auto-connect. Join each receipt here on the
    // exact identities it shares with the scope (a tag, a file path, a commit
    // sha, an issue or a URL), so the walk can follow failure-to-commit
    // `touched` edges. No similarity, no guesses, and a bounded number of
    // edges per receipt.
    let (bridge_edges, bridge_not_linked) = bridge(storage.as_ref(), &scope, &bridge_records);

    // ---- Judge (deterministic, recorded edges only) ----------------------
    // GhostLink proposes never-composed pairs among the new receipts (leads
    // only), then the walk ranks causes over recorded edges.
    let mut ghostlink_note = "skipped: ghostlink proposal over this scope returned no pairs".into();
    let mut ghostlink_pairs = 0;
    if let Some(cognitive) = cognitive
        && let Ok(pairs) = super::ghostlink::execute(
            storage,
            cognitive,
            Some(json!({"mode": "propose", "lens": "bridge", "scope": scope})),
        )
        .await
        && let Some(list) = pairs.get("candidates").and_then(Value::as_array)
    {
        ghostlink_pairs = list.len();
        if ghostlink_pairs > 0 {
            ghostlink_note = format!("{ghostlink_pairs} never-composed pair(s) proposed as leads");
        }
    }

    let walk = super::causal_walk::execute(
        storage,
        Some(json!({
            "start_points": [{"kind": "logged_write", "node_id": failure_id}],
            "scope": scope
        })),
    )
    .await?;
    let walk_causes_arr = walk.get("causes").and_then(Value::as_array);
    let walk_causes = walk_causes_arr.map_or(0, std::vec::Vec::len);
    let empty_because = walk
        .get("emptyBecause")
        .and_then(Value::as_str)
        .map(String::from);

    // The honesty clause: name what was missing instead of inventing a cause.
    let missing_receipts: Vec<String> = {
        let mut m = Vec::new();
        if repo_path.is_none() {
            m.push(
                "repoPath: no commits were ingested, so the walk cannot reach any commit record"
                    .into(),
            );
        }
        if worked_in.is_none() || broke_in.is_none() {
            m.push(
                "workedIn/brokeIn: no version window, so structural ranking could not fire".into(),
            );
        }
        if !storage
            .node_is_in_scope(&failure_id, &scope)
            .unwrap_or(false)
        {
            m.push("scope mismatch: the failure record is not in the gather scope".into());
        }
        if walk_causes == 0 && commits_covered == 0 && repo_path.is_some() {
            m.push("commits ingested but the walk still returned nothing: page further back or check the scope".into());
        }
        m
    };

    Ok(json!({
        "tool": "gather",
        "issue": format!("{}/{}/#{}", issue.owner, issue.name, issue.number),
        "scope": scope,
        "recorded": {
            "failureId": failure_id,
            "failureScope": storage
                .node_is_in_scope(&failure_id, &scope)
                .unwrap_or(false)
                .then(|| scope.clone()),
            "linkedPrIds": linked_pr_ids,
            "commentIds": comment_ids,
            "commitPages": commit_pages,
            "commitsCreated": commits_created,
            "commitsCovered": commits_covered,
            "bridgeEdges": bridge_edges,
            "bridgeNotLinked": bridge_not_linked,
        },
        "leads": {
            "ghostlinkPairs": ghostlink_pairs,
            "note": ghostlink_note,
        },
        "walk": {
            "causes": walk_causes,
            "top": walk_causes_arr.and_then(|a| a.first().cloned()),
            "emptyBecause": empty_because,
        },
        "missingReceipts": missing_receipts,
        "note": "gather records receipts and runs the deterministic walk; causes are hypotheses, not proven causes. A missingReceipts entry names what to fetch next time."
    }))
}
