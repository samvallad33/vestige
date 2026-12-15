//! `source_sync` MCP tool (#57) — index an external system (GitHub Issues, Redmine) into Vestige.

use std::sync::Arc;

use serde::Deserialize;
use serde_json::{Value, json};
use vestige_core::ConnectionRecord;
use vestige_core::storage::Storage;

// hardcode-scan: protocol (GitHub documented issue-closing keywords)
const CLOSING_KEYWORDS: &[&str] = &[
    "close", "closes", "closed", "fix", "fixes", "fixed", "resolve", "resolves", "resolved",
];

#[cfg(not(feature = "connectors"))]
const NO_CONNECTORS_MSG: &str = "This Vestige build was compiled without the 'connectors' feature. Rebuild with --features connectors to enable source_sync.";

pub fn schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "source": {
                "type": "string",
                "enum": ["github", "redmine"],
                "description": "'github' (issues) or 'redmine' (a project).",
                "default": "github"
            },
            "repo": {"type": "string", "description": "GitHub: repository as 'owner/name'."},
            "project": {"type": "string", "description": "Redmine: project slug or id. Host from REDMINE_URL."},
            "reconcile": {
                "type": "boolean",
                "description": "Also tombstone local memories for issues gone upstream (full enumeration). Default false.",
                "default": false
            },
            "max_pages": {
                "type": "integer",
                "description": "Max API pages per run (100 issues each); resume a large first sync across calls. Default 10.",
                "default": 10,
                "minimum": 1,
                "maximum": 1000
            }
        },
        "required": []
    })
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct SourceSyncArgs {
    #[serde(default = "default_source")]
    source: String,
    #[serde(default)]
    repo: Option<String>,
    #[serde(default)]
    project: Option<String>,
    #[serde(default)]
    reconcile: bool,
    #[serde(default, alias = "max_pages")]
    max_pages: Option<usize>,
}

fn default_source() -> String {
    "github".to_string()
}

fn env_nonempty(primary: &str, fallback: &str) -> Option<String> {
    std::env::var(primary)
        .or_else(|_| std::env::var(fallback))
        .ok()
        .filter(|s| !s.trim().is_empty())
}

pub async fn execute(storage: &Arc<Storage>, args: Option<Value>) -> Result<Value, String> {
    let args: SourceSyncArgs = match args {
        Some(v) => serde_json::from_value(v).map_err(|e| format!("Invalid arguments: {e}"))?,
        None => return Err("Missing arguments".to_string()),
    };
    let max_pages = args.max_pages.unwrap_or(10).clamp(1, 1000);

    match args.source.as_str() {
        "github" => {
            let repo = args
                .repo
                .as_deref()
                .ok_or_else(|| "github requires a 'repo' ('owner/name')".to_string())?;
            let (owner, repo) = repo
                .split_once('/')
                .filter(|(o, r)| !o.is_empty() && !r.is_empty())
                .ok_or_else(|| {
                    "repo must be in 'owner/name' form, e.g. 'samvallad33/vestige'".to_string()
                })?;
            execute_github(storage, owner, repo, args.reconcile, max_pages).await
        }
        "redmine" => {
            let project = args
                .project
                .as_deref()
                .filter(|p| !p.trim().is_empty())
                .ok_or_else(|| "redmine requires a 'project' identifier".to_string())?;
            let base_url = env_nonempty("REDMINE_URL", "VESTIGE_REDMINE_URL").ok_or_else(|| {
                "set the REDMINE_URL env var to the Redmine host (e.g. https://redmine.example.com)"
                    .to_string()
            })?;
            execute_redmine(storage, &base_url, project, args.reconcile, max_pages).await
        }
        other => Err(format!(
            "Unsupported source '{other}'. Supported: 'github', 'redmine'."
        )),
    }
}

#[cfg(not(feature = "connectors"))]
#[allow(
    clippy::unused_async,
    reason = "matches feature-enabled async signature"
)]
async fn execute_github(
    _storage: &Arc<Storage>,
    _owner: &str,
    _repo: &str,
    _reconcile: bool,
    _max_pages: usize,
) -> Result<Value, String> {
    Err(NO_CONNECTORS_MSG.to_string())
}

#[cfg(not(feature = "connectors"))]
#[allow(
    clippy::unused_async,
    reason = "matches feature-enabled async signature"
)]
async fn execute_redmine(
    _storage: &Arc<Storage>,
    _base_url: &str,
    _project: &str,
    _reconcile: bool,
    _max_pages: usize,
) -> Result<Value, String> {
    Err(NO_CONNECTORS_MSG.to_string())
}

#[cfg(feature = "connectors")]
async fn execute_github(
    storage: &Arc<Storage>,
    owner: &str,
    repo: &str,
    reconcile: bool,
    max_pages: usize,
) -> Result<Value, String> {
    use vestige_core::connectors::github::{GithubConfig, GithubConnector};
    use vestige_core::connectors::run_sync;

    let token = env_nonempty("GITHUB_TOKEN", "VESTIGE_GITHUB_TOKEN");
    let authed = token.is_some();
    let connector = GithubConnector::new(GithubConfig::new(owner, repo).with_token(token))
        .map_err(|e| format!("connector init failed: {e}"))?;

    let report = run_sync(storage.as_ref(), &connector, reconcile, max_pages)
        .await
        .map_err(|e| format!("sync failed: {e}"))?;

    let scope = format!("{owner}/{repo}");
    let total = report.created + report.updated + report.unchanged;
    let closed_by_links = link_closed_by_from_local_commits(storage, &scope);

    let summary = format!(
        "Synced {scope}: {} created, {} updated, {} unchanged{}{} ({total} records seen{}).",
        report.created,
        report.updated,
        report.unchanged,
        if report.reconciled {
            format!(", {} tombstoned", report.tombstoned)
        } else {
            String::new()
        },
        if closed_by_links > 0 {
            format!(", {closed_by_links} closed_by links ensured")
        } else {
            String::new()
        },
        if authed { "" } else { ", unauthenticated" },
    );

    Ok(json!({
        "ok": true,
        "summary": summary,
        "source": "github",
        "scope": scope,
        "created": report.created,
        "updated": report.updated,
        "unchanged": report.unchanged,
        "tombstoned": report.tombstoned,
        "reconciled": report.reconciled,
        "closedByLinks": closed_by_links,
        "cursor": report.new_cursor.map(|d| d.to_rfc3339()),
        "authenticated": authed,
        "warnings": report.warnings,
        "hint": if total == 0 && !authed {
            "No records returned. For private repos or higher rate limits, set GITHUB_TOKEN in the server environment."
        } else if report.new_cursor.is_some() && total >= 100 {
            "More may remain — run source_sync again to continue from the saved cursor."
        } else {
            "Search these with the normal search tools; results cite the GitHub issue URL."
        }
    }))
}

fn line_has_closing_keyword(line_lower: &str) -> bool {
    for keyword in CLOSING_KEYWORDS {
        let mut from = 0usize;
        while let Some(pos) = line_lower.get(from..).and_then(|s| s.find(keyword)) {
            let start = from + pos;
            let end = start + keyword.len();
            let before_ok = line_lower
                .get(..start)
                .unwrap_or("")
                .chars()
                .next_back()
                .is_none_or(|c| !(c.is_alphanumeric() || c == '_'));
            let after_ok = line_lower
                .get(end..)
                .unwrap_or("")
                .chars()
                .next()
                .is_none_or(|c| !(c.is_alphanumeric() || c == '_'));
            if before_ok && after_ok {
                return true;
            }
            from = start + 1;
        }
    }
    false
}

fn line_references_issue(line: &str, issue_number: &str) -> bool {
    let target = format!("#{issue_number}");
    let mut from = 0usize;
    while let Some(pos) = line.get(from..).and_then(|s| s.find(&target)) {
        let start = from + pos;
        let end = start + target.len();
        let leading_ok = line
            .get(..start)
            .unwrap_or("")
            .chars()
            .next_back()
            .is_none_or(|c| !(c.is_alphanumeric() || c == '_' || c == '#'));
        let trailing_ok = line
            .get(end..)
            .unwrap_or("")
            .chars()
            .next()
            .is_none_or(|c| !c.is_ascii_digit());
        if leading_ok && trailing_ok {
            return true;
        }
        from = start + 1;
    }
    false
}

fn commit_closes_issue(content: &str, issue_number: &str) -> bool {
    !issue_number.is_empty()
        && issue_number.bytes().all(|b| b.is_ascii_digit())
        && content.lines().any(|line| {
            line_has_closing_keyword(&line.to_lowercase())
                && line_references_issue(line, issue_number)
        })
}

pub(crate) fn link_closed_by_from_local_commits(storage: &Arc<Storage>, scope: &str) -> usize {
    let Ok(issues) = storage.closed_issue_nodes("github", scope) else {
        return 0;
    };
    if issues.is_empty() {
        return 0;
    }
    let Ok(commits) = storage.git_commit_nodes(1_000) else {
        return 0;
    };
    let now = chrono::Utc::now();
    let mut linked = 0usize;
    for issue in &issues {
        for commit in &commits {
            if commit_closes_issue(&commit.content, &issue.issue_number)
                && storage
                    .save_connection(&ConnectionRecord {
                        source_id: issue.node_id.clone(),
                        target_id: commit.node_id.clone(),
                        strength: 1.0,
                        link_type: "closed_by".to_string(),
                        created_at: now,
                        last_activated: now,
                        activation_count: 0,
                    })
                    .is_ok()
            {
                linked += 1;
            }
        }
    }
    linked
}

#[cfg(feature = "connectors")]
async fn execute_redmine(
    storage: &Arc<Storage>,
    base_url: &str,
    project: &str,
    reconcile: bool,
    max_pages: usize,
) -> Result<Value, String> {
    use vestige_core::connectors::redmine::{RedmineConfig, RedmineConnector};
    use vestige_core::connectors::run_sync;

    let api_key = env_nonempty("REDMINE_API_KEY", "VESTIGE_REDMINE_API_KEY");
    let authed = api_key.is_some();
    let connector =
        RedmineConnector::new(RedmineConfig::new(base_url, project).with_api_key(api_key))
            .map_err(|e| format!("connector init failed: {e}"))?;

    let report = run_sync(storage.as_ref(), &connector, reconcile, max_pages)
        .await
        .map_err(|e| format!("sync failed: {e}"))?;

    let total = report.created + report.updated + report.unchanged;
    let summary = format!(
        "Synced redmine project '{project}': {} created, {} updated, {} unchanged{} ({total} records seen{}).",
        report.created,
        report.updated,
        report.unchanged,
        if report.reconciled {
            format!(", {} tombstoned", report.tombstoned)
        } else {
            String::new()
        },
        if authed { "" } else { ", anonymous" },
    );

    Ok(json!({
        "ok": true,
        "summary": summary,
        "source": "redmine",
        "scope": project,
        "created": report.created,
        "updated": report.updated,
        "unchanged": report.unchanged,
        "tombstoned": report.tombstoned,
        "reconciled": report.reconciled,
        "cursor": report.new_cursor.map(|d| d.to_rfc3339()),
        "authenticated": authed,
        "warnings": report.warnings,
        "hint": if total == 0 && !authed {
            "No records returned. Set REDMINE_API_KEY (and confirm the REST API is enabled on the instance) for private projects."
        } else if report.new_cursor.is_some() && total >= 100 {
            "More may remain — run source_sync again to continue from the saved cursor."
        } else {
            "Search these with the normal search tools; results cite the Redmine issue URL."
        }
    }))
}
