//! Incremental GitHub Issues connector.

use chrono::{DateTime, SecondsFormat, Utc};
use serde::Deserialize;
use std::fmt::Write as _;
use std::time::Duration;

use super::{
    Connector, ConnectorError, ConnectorResult, FetchPage, NormalizedRecord, SkippedRecord,
    content_hash,
};
use crate::memory::SourceEnvelope;

const API_ROOT: &str = "https://api.github.com";
const USER_AGENT: &str = concat!("vestige-connector/", env!("CARGO_PKG_VERSION"));
const PER_PAGE: u32 = 100;

/// Configuration for a GitHub Issues connector instance.
#[derive(Clone)]
pub struct GithubConfig {
    pub owner: String,
    pub repo: String,
    pub token: Option<String>,
    pub api_root: Option<String>,
    pub max_comments: usize,
}

impl std::fmt::Debug for GithubConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GithubConfig")
            .field("owner", &self.owner)
            .field("repo", &self.repo)
            .field("token", &self.token.as_ref().map(|_| "<redacted>"))
            .field("api_root", &self.api_root)
            .field("max_comments", &self.max_comments)
            .finish()
    }
}

impl GithubConfig {
    pub fn new(owner: impl Into<String>, repo: impl Into<String>) -> Self {
        Self {
            owner: owner.into(),
            repo: repo.into(),
            token: None,
            api_root: None,
            max_comments: 50,
        }
    }

    pub fn with_token(mut self, token: Option<String>) -> Self {
        self.token = token;
        self
    }

    fn scope(&self) -> String {
        format!("{}/{}", self.owner, self.repo)
    }

    fn root(&self) -> &str {
        self.api_root.as_deref().unwrap_or(API_ROOT)
    }
}

/// GitHub Issues connector bound to one repository.
pub struct GithubConnector {
    config: GithubConfig,
    scope: String,
    client: reqwest::Client,
}

impl GithubConnector {
    pub fn new(config: GithubConfig) -> ConnectorResult<Self> {
        if config.owner.is_empty() || config.repo.is_empty() {
            return Err(ConnectorError::Config(
                "owner and repo are required".to_string(),
            ));
        }
        let valid = |s: &str| {
            s.chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        };
        if !valid(&config.owner) || !valid(&config.repo) {
            return Err(ConnectorError::Config(
                "owner/repo may only contain [A-Za-z0-9._-]".to_string(),
            ));
        }
        let client = reqwest::Client::builder()
            .user_agent(USER_AGENT)
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(30))
            .build()
            .map_err(|e| ConnectorError::Transport(e.to_string()))?;
        let scope = config.scope();
        Ok(Self {
            config,
            scope,
            client,
        })
    }

    fn auth(&self, req: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        let req = req
            .header("Accept", "application/vnd.github+json")
            .header("X-GitHub-Api-Version", "2022-11-28");
        match &self.config.token {
            Some(t) => req.bearer_auth(t),
            None => req,
        }
    }

    async fn send_get(&self, url: &str) -> ConnectorResult<reqwest::Response> {
        let resp = self
            .auth(self.client.get(url))
            .send()
            .await
            .map_err(|e| ConnectorError::Transport(format!("GET {url}: {e}")))?;
        if let Some(err) = Self::rate_limited(&resp) {
            return Err(err);
        }
        if !resp.status().is_success() {
            return Err(Self::source_error(resp, url).await);
        }
        Ok(resp)
    }

    fn rate_limited(resp: &reqwest::Response) -> Option<ConnectorError> {
        let status = resp.status().as_u16();
        if status != 403 && status != 429 {
            return None;
        }
        let remaining = resp
            .headers()
            .get("x-ratelimit-remaining")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.parse::<i64>().ok());
        let retry_after = resp
            .headers()
            .get("retry-after")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.parse::<u64>().ok())
            .map(Duration::from_secs);
        (remaining == Some(0) || retry_after.is_some() || status == 429)
            .then_some(ConnectorError::RateLimited(retry_after))
    }

    async fn source_error(resp: reqwest::Response, url: &str) -> ConnectorError {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        let api_message = serde_json::from_str::<serde_json::Value>(&body)
            .ok()
            .and_then(|v| {
                v.get("message")
                    .and_then(|m| m.as_str())
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
            });
        let hint = match status.as_u16() {
            401 => "unauthorized — the token was rejected; check GITHUB_TOKEN validity",
            403 => {
                "forbidden — the token lacks access to this repo (or a secondary rate limit applied)"
            }
            404 => {
                "not found — check owner/repo spelling, and that the token (if set) can see this private repo"
            }
            _ => status.canonical_reason().unwrap_or("request failed"),
        };
        ConnectorError::Source {
            status: status.as_u16(),
            message: match api_message {
                Some(m) => format!("GET {url} -> {status}: {m} ({hint})"),
                None => format!("GET {url} -> {status}: {hint}"),
            },
        }
    }

    fn next_link(resp: &reqwest::Response, expected_host: Option<&str>) -> Option<String> {
        let link = resp.headers().get(reqwest::header::LINK)?.to_str().ok()?;
        for part in link.split(',').map(str::trim) {
            if part.contains("rel=\"next\"")
                && let (Some(start), Some(end)) = (part.find('<'), part.find('>'))
                && start < end
                && let Some(url) = part.get(start + 1..end)
            {
                let Some(expected) = expected_host else {
                    tracing::warn!(
                        next_url = url,
                        "dropping Link next url: no pinned host (fail-closed)"
                    );
                    return None;
                };
                return match reqwest::Url::parse(url) {
                    Ok(parsed) if parsed.host_str() == Some(expected) => Some(url.to_string()),
                    _ => {
                        tracing::warn!(
                            next_url = url,
                            "dropping cross-host Link next url (host pin)"
                        );
                        None
                    }
                };
            }
        }
        None
    }

    fn api_host(&self) -> Option<String> {
        reqwest::Url::parse(self.config.root())
            .ok()
            .and_then(|u| u.host_str().map(str::to_string))
    }

    async fn fetch_comments(&self, issue_number: u64) -> ConnectorResult<Vec<RawComment>> {
        let url = format!(
            "{}/repos/{}/{}/issues/{issue_number}/comments?per_page={}",
            self.config.root(),
            self.config.owner,
            self.config.repo,
            self.config.max_comments.min(100),
        );
        self.send_get(&url)
            .await?
            .json::<Vec<RawComment>>()
            .await
            .map_err(|e| ConnectorError::Transport(format!("GET {url}: decode failed: {e}")))
    }

    fn normalize(&self, issue: &RawIssue, comments: &[RawComment]) -> NormalizedRecord {
        let author = issue.user.as_ref().map(|u| u.login.clone());
        let mut content = format!(
            "[{}#{}] {}\nState: {}\n",
            self.scope, issue.number, issue.title, issue.state
        );
        if let Some(body) = &issue.body
            && !body.trim().is_empty()
        {
            content.push('\n');
            content.push_str(body.trim());
            content.push('\n');
        }
        let mut sorted_comments: Vec<&RawComment> = comments.iter().collect();
        sorted_comments.sort_by_key(|c| c.id);
        for c in &sorted_comments {
            let who = c.user.as_ref().map_or("?", |u| u.login.as_str());
            let _ = write!(content, "\n— {who}: {}", c.body.trim());
        }

        let mut labels: Vec<String> = issue.labels.iter().map(|l| l.name.clone()).collect();
        labels.sort();

        let comments_blob = sorted_comments
            .iter()
            .map(|c| format!("{}:{}", c.id, c.body.trim()))
            .collect::<Vec<_>>()
            .join("\u{1f}");
        let labels_blob = labels.join(",");
        let number_str = issue.number.to_string();
        let body_str = issue.body.clone().unwrap_or_default();
        let hash = content_hash(&[
            ("number", &number_str),
            ("title", &issue.title),
            ("state", &issue.state),
            ("body", &body_str),
            ("labels", &labels_blob),
            ("comments", &comments_blob),
        ]);

        let mut tags = vec![
            "github".to_string(),
            "issue".to_string(),
            format!("state:{}", issue.state),
        ];
        tags.extend(
            labels
                .into_iter()
                .map(|l| format!("label:{}", l.to_lowercase())),
        );

        let envelope = SourceEnvelope {
            source_system: Some("github".to_string()),
            source_id: Some(issue.number.to_string()),
            source_url: Some(issue.html_url.clone()),
            source_updated_at: DateTime::parse_from_rfc3339(&issue.updated_at)
                .ok()
                .map(|d| d.with_timezone(&Utc)),
            content_hash: Some(hash),
            synced_at: Some(Utc::now()),
            source_project: Some(self.scope.clone()),
            source_type: Some("issue".to_string()),
            source_author: author,
        };

        NormalizedRecord {
            content,
            tags,
            envelope,
        }
    }
}

impl Connector for GithubConnector {
    #[allow(
        clippy::unnecessary_literal_bound,
        reason = "Connector::source_system returns &str to support dynamic connector names"
    )]
    fn source_system(&self) -> &str {
        "github"
    }

    fn scope(&self) -> &str {
        &self.scope
    }

    async fn fetch_updated(
        &self,
        since: Option<DateTime<Utc>>,
        cursor: Option<String>,
    ) -> ConnectorResult<FetchPage> {
        let url = if let Some(u) = cursor {
            u
        } else {
            let mut u = format!(
                "{}/repos/{}/{}/issues?state=all&sort=updated&direction=asc&per_page={PER_PAGE}",
                self.config.root(),
                self.config.owner,
                self.config.repo,
            );
            if let Some(s) = since {
                let _ = write!(u, "&since={}", s.to_rfc3339_opts(SecondsFormat::Secs, true));
            }
            u
        };

        let resp = self.send_get(&url).await?;
        let next_cursor = Self::next_link(&resp, self.api_host().as_deref());
        let issues: Vec<RawIssue> = resp
            .json()
            .await
            .map_err(|e| ConnectorError::Transport(format!("GET {url}: decode failed: {e}")))?;

        let mut records = Vec::new();
        let mut skipped = Vec::new();
        for issue in issues.iter().filter(|i| i.pull_request.is_none()) {
            let updated_at = DateTime::parse_from_rfc3339(&issue.updated_at)
                .ok()
                .map(|d| d.with_timezone(&Utc));
            let comments = if issue.comments > 0 {
                match self.fetch_comments(issue.number).await {
                    Ok(c) => c,
                    Err(first) => match self.fetch_comments(issue.number).await {
                        Ok(c) => c,
                        Err(second) => {
                            skipped.push(SkippedRecord {
                                source_updated_at: updated_at,
                                reason: format!(
                                    "{}#{} comments: {first}; retry also failed: {second}",
                                    self.scope, issue.number
                                ),
                            });
                            continue;
                        }
                    },
                }
            } else {
                Vec::new()
            };
            records.push(self.normalize(issue, &comments));
        }

        Ok(FetchPage {
            records,
            next_cursor,
            skipped,
        })
    }

    async fn list_live_ids(&self) -> ConnectorResult<Option<Vec<String>>> {
        const MAX_PAGES: u32 = 10_000;
        let mut ids = Vec::new();
        let mut url = Some(format!(
            "{}/repos/{}/{}/issues?state=all&per_page={PER_PAGE}",
            self.config.root(),
            self.config.owner,
            self.config.repo,
        ));
        let mut pages = 0u32;
        while let Some(u) = url {
            pages += 1;
            if pages > MAX_PAGES {
                return Err(ConnectorError::Source {
                    status: 0,
                    message: format!(
                        "live-id enumeration exceeded {MAX_PAGES} pages; aborting reconcile \
                         (possible pagination loop)"
                    ),
                });
            }
            let resp = self.send_get(&u).await?;
            let next = Self::next_link(&resp, self.api_host().as_deref());
            let issues: Vec<RawIssue> = resp
                .json()
                .await
                .map_err(|e| ConnectorError::Transport(format!("GET {u}: decode failed: {e}")))?;
            for issue in issues {
                if issue.pull_request.is_none() {
                    ids.push(issue.number.to_string());
                }
            }
            url = next;
        }
        Ok(Some(ids))
    }
}

#[derive(Debug, Deserialize)]
struct RawIssue {
    number: u64,
    title: String,
    #[serde(default)]
    body: Option<String>,
    state: String,
    html_url: String,
    updated_at: String,
    #[serde(default)]
    comments: u64,
    #[serde(default)]
    labels: Vec<RawLabel>,
    #[serde(default)]
    user: Option<RawUser>,
    #[serde(default)]
    pull_request: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct RawLabel {
    name: String,
}

#[derive(Debug, Deserialize)]
struct RawUser {
    login: String,
}

#[derive(Debug, Deserialize)]
struct RawComment {
    id: u64,
    body: String,
    #[serde(default)]
    user: Option<RawUser>,
}
