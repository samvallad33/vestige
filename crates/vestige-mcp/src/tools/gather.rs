//! `gather`: receipt factory for a GitHub issue hunt followed by `ghostlink` leads and `causal_walk`.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::{Value, json};
use tokio::sync::Mutex;

use vestige_core::{IngestInput, SecretPolicy, Storage};

use super::repo_ingest;
use crate::cognitive::CognitiveEngine;

pub struct GatherRequest {
    pub url: String,
    pub repo_path: Option<PathBuf>,
    pub worked_in: Option<String>,
    pub broke_in: Option<String>,
    pub scope: Option<String>,
    pub max_comments: usize,
}

struct IssueRef {
    owner: String,
    name: String,
    number: u64,
    scope: String,
}

impl IssueRef {
    fn ident(&self) -> String {
        format!("{}/{}#{}", self.owner, self.name, self.number)
    }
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

async fn ingest_page(
    storage: &Arc<Storage>,
    repo_path: &Path,
    scope: &str,
    page_back: Option<String>,
) -> Result<(Value, Option<String>), String> {
    let summary = repo_ingest::execute(
        storage,
        repo_ingest::Request {
            repo_path: repo_path.to_path_buf(),
            codebase: None,
            scope: Some(scope.to_string()),
            rev: page_back,
            since: None,
            until: None,
            limit: Some(200),
            dry_run: false,
            budget: None,
        },
    )
    .await?;
    let back = summary
        .get("pageBackWith")
        .and_then(|v| v.get("rev"))
        .and_then(Value::as_str)
        .map(String::from);
    Ok((summary, back))
}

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
    let args = args.ok_or(
        "gather requires arguments: url, repoPath (optional), workedIn/brokeIn (optional), scope (optional)",
    )?;
    let url = args
        .get("url")
        .and_then(Value::as_str)
        .ok_or("gather requires `url`: the GitHub issue URL")?;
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
    let max_comments = args
        .get("maxComments")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or(50);

    let issue = parse_issue_url(url)?;
    let scope = args
        .get("scope")
        .and_then(Value::as_str)
        .map_or_else(|| issue.scope.clone(), String::from);
    let base_api = format!(
        "repos/{}/{}/issues/{}",
        issue.owner, issue.name, issue.number
    );

    let issue_json = gh_json(&["api", &base_api])?;
    let title = issue_json
        .get("title")
        .and_then(Value::as_str)
        .unwrap_or("untitled");
    let body = issue_json.get("body").and_then(Value::as_str).unwrap_or("");
    let state = issue_json
        .get("state")
        .and_then(Value::as_str)
        .unwrap_or("open");
    let labels: Vec<String> = issue_json
        .get("labels")
        .and_then(Value::as_array)
        .map_or_default(|arr| {
            arr.iter()
                .filter_map(|l| l.get("name").and_then(Value::as_str).map(str::to_string))
                .collect()
        });

    let comments = if max_comments == 0 {
        Vec::new()
    } else {
        let per_page = max_comments.clamp(1, 100);
        let mut bodies = Vec::new();
        for page in 1.. {
            let endpoint = format!("{base_api}/comments?per_page={per_page}&page={page}");
            let page_val = gh_json(&["api", &endpoint])?;
            let served = page_val.as_array().map_or(0, Vec::len);
            bodies.extend(comment_bodies(&page_val));
            if bodies.len() >= max_comments || served < per_page {
                break;
            }
        }
        bodies.truncate(max_comments);
        bodies
    };

    let mut linked_prs: Vec<(u64, String)> = Vec::new();
    if let Ok(timeline) = gh_json(&["api", &format!("{base_api}/timeline?per_page=100")])
        && let Some(events) = timeline.as_array()
    {
        for ev in events {
            if ev.get("event").and_then(Value::as_str) == Some("cross-referenced")
                && let Some(issue_obj) = ev.get("source").and_then(|s| s.get("issue"))
                && issue_obj.get("pull_request").is_some_and(Value::is_object)
                && let (Some(n), Some(t)) = (
                    issue_obj.get("number").and_then(Value::as_u64),
                    issue_obj.get("title").and_then(Value::as_str),
                )
            {
                linked_prs.push((n, t.to_string()));
            }
        }
    }

    let mut commits_created = 0u64;
    let mut commits_covered = 0u64;
    let mut commit_pages = 0usize;
    if let Some(repo_path) = &repo_path {
        let mut page_back: Option<String> = None;
        loop {
            let (summary, back) = ingest_page(storage, repo_path, &scope, page_back).await?;
            commit_pages += 1;
            let commits = summary.get("commits");
            let created = commits
                .and_then(|c| c.get("created"))
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let already = commits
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

    let write_event = |content: String, tags: Vec<String>, source: String| {
        storage.ingest_in_scope_with_secret_policy(
            IngestInput {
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
            },
            &scope,
            SecretPolicy::Reject,
        )
    };

    let ident = issue.ident();
    let issue_src = format!("github:{}/{}/#{}", issue.owner, issue.name, issue.number);
    let mut bridge_records: Vec<(String, String, Vec<String>)> = Vec::new();
    let mut linked_pr_ids: Vec<String> = Vec::new();
    for (n, t) in &linked_prs {
        let node = write_event(
            format!("Linked pull request #{n} on issue {ident}: {t}"),
            vec![issue.name.clone(), "gather".into(), "linked-pr".into()],
            format!("github:{}/{}/#{n}", issue.owner, issue.name),
        )
        .map_err(|e| format!("linked PR #{n} was not admitted: {e}"))?;
        bridge_records.push((node.id.clone(), node.content, node.tags));
        linked_pr_ids.push(node.id);
    }

    let mut failure_tags = vec![issue.name.clone(), "failure".into(), "gather".into()];
    failure_tags.extend(labels);
    let failure_node = write_event(
        format!("Issue {ident} [{state}]: {title}. {}", body.trim()),
        failure_tags,
        issue_src.clone(),
    )
    .map_err(|e| format!("the failure record was not admitted: {e}"))?;
    let failure_id = failure_node.id.clone();
    bridge_records.push((failure_node.id, failure_node.content, failure_node.tags));

    let mut comment_ids: Vec<String> = Vec::new();
    for (who, comment_body) in &comments {
        let node = write_event(
            format!("Comment on issue {ident} by {who}: {comment_body}"),
            vec![issue.name.clone(), "gather".into(), "comment".into()],
            issue_src.clone(),
        )
        .map_err(|e| format!("a comment record was not admitted: {e}"))?;
        bridge_records.push((node.id.clone(), node.content, node.tags));
        comment_ids.push(node.id);
    }

    let (bridge_edges, bridge_not_linked) = bridge(storage.as_ref(), &scope, &bridge_records);

    let mut ghostlink_note = "skipped: ghostlink proposal over this scope returned no pairs".into();
    let mut ghostlink_pairs = 0usize;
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
    let walk_causes = walk_causes_arr.map_or(0, Vec::len);
    let in_scope = storage
        .node_is_in_scope(&failure_id, &scope)
        .unwrap_or(false);

    let mut missing_receipts = Vec::new();
    if repo_path.is_none() {
        missing_receipts.push(
            "repoPath: no commits were ingested, so the walk cannot reach any commit record"
                .to_string(),
        );
    }
    if worked_in.is_none() || broke_in.is_none() {
        missing_receipts.push(
            "workedIn/brokeIn: no version window, so structural ranking could not fire".to_string(),
        );
    }
    if !in_scope {
        missing_receipts
            .push("scope mismatch: the failure record is not in the gather scope".to_string());
    }
    if walk_causes == 0 && commits_covered == 0 && repo_path.is_some() {
        missing_receipts.push(
            "commits ingested but the walk still returned nothing: page further back or check the scope"
                .to_string(),
        );
    }

    Ok(json!({
        "tool": "gather",
        "issue": issue_src.trim_start_matches("github:"),
        "scope": scope,
        "recorded": {
            "failureId": failure_id,
            "failureScope": in_scope.then(|| scope.clone()),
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
            "emptyBecause": walk.get("emptyBecause").and_then(Value::as_str),
        },
        "missingReceipts": missing_receipts,
        "note": "gather records receipts and runs the deterministic walk; causes are hypotheses, not proven causes. A missingReceipts entry names what to fetch next time."
    }))
}
