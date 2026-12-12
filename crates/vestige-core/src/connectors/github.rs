//! GitHub Issues connector (#57).
//!
//! Indexes a repository's issues + comments into source-aware Vestige memories
//! so an agent can search and reason over the full issue history **offline**,
//! **semantically**, and **cited back to the canonical issue URL**. Unlike the
//! official GitHub MCP server — a stateless live API proxy — this builds a
//! durable, embedded, temporally-versioned local index.
//!
//! ## Incremental sync (per the connector sync contract)
//!
//! - `state=all` so closing an issue is not mistaken for a deletion.
//! - `sort=updated&direction=asc` so we page forward in cursor order and a
//!   mid-run interruption resumes safely.
//! - `since=<cursor − overlap>` filters on `updated_at`; the overlap + the
//!   `content_hash` no-op makes re-scans safe and cheap.
//! - `Link: rel="next"` drives pagination (never hand-built page urls).
//! - Entries carrying a `pull_request` key are dropped (PRs are not issues).
//! - Per issue we fold the body + comments into one memory; the hash covers
//!   the stable fields only (title, body, state, labels, comments) — never the
//!   cursor timestamp or volatile counts.
//!
//! GitHub has no deletion feed, so deletions are reconciled out-of-band via
//! [`list_live_ids`](Connector::list_live_ids).

use chrono::{DateTime, Utc};
use serde::Deserialize;
use std::fmt::Write as _;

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
    /// Repository owner (user or org).
    pub owner: String,
    /// Repository name.
    pub repo: String,
    /// Personal access token. Optional for public repos (60 req/hr
    /// unauthenticated) but strongly recommended (5000 req/hr authenticated).
    pub token: Option<String>,
    /// Override the API root (for GitHub Enterprise or tests).
    pub api_root: Option<String>,
    /// Max comments to fold into one issue memory (defense against huge threads).
    pub max_comments: usize,
}

// Manual Debug that NEVER prints the token — a derived Debug would leak the
// bearer credential into any `{:?}` log line or panic message.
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

/// A GitHub Issues connector bound to one repository.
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
        // owner/repo are interpolated raw into request URLs; restrict them to
        // GitHub's actual charset so `/`, `%`, `?`, `#`, traversal sequences, etc.
        // cannot break out of the path or redirect the request.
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
            // Without explicit timeouts a hung connection (silently dropped
            // peer, stalled proxy) blocks the sync — and the MCP tool call —
            // forever. Connect fast, read bounded.
            .connect_timeout(std::time::Duration::from_secs(10))
            .timeout(std::time::Duration::from_secs(30))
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

    /// Detect GitHub rate limiting on a response, so the driver can back off
    /// politely instead of hammering.
    ///
    /// - *Primary* limit: 403/429 with `x-ratelimit-remaining: 0`.
    /// - *Secondary* limit: 403/429 carrying a `Retry-After` header even when
    ///   `remaining` is nonzero (per GitHub's secondary-rate-limit docs).
    ///   Classifying those as a generic 403 caused callers to see a bare
    ///   "forbidden" and retry immediately, deepening the penalty.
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
            .map(std::time::Duration::from_secs);
        if remaining == Some(0) || retry_after.is_some() || status == 429 {
            return Some(ConnectorError::RateLimited(retry_after));
        }
        None
    }

    /// Build a `Source` error that names the exact failing call: method + URL,
    /// status, GitHub's own `message` body when present, and a hint for the
    /// statuses that actually confuse users (401/403/404 on a repo path read
    /// as "bug" when they mean "wrong name, private, or token without access").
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

    /// Parse the `Link` header for the `rel="next"` url, if any.
    ///
    /// The `next` url comes from the server response, so we pin it to the
    /// configured API host before following it: otherwise a malicious or
    /// compromised endpoint could redirect the connector — which attaches the
    /// bearer token to every request — to an attacker-controlled URL and
    /// exfiltrate the credential (SSRF / token leak). `expected_host` is the
    /// host of the connector's API root.
    fn next_link(resp: &reqwest::Response, expected_host: Option<&str>) -> Option<String> {
        let link = resp.headers().get(reqwest::header::LINK)?.to_str().ok()?;
        for part in link.split(',') {
            let part = part.trim();
            if part.contains("rel=\"next\"")
                && let (Some(start), Some(end)) = (part.find('<'), part.find('>'))
                && start < end
            {
                let url = &part[start + 1..end];
                // Host-pin: only follow a next-url on the same host as the API
                // root we were configured with. FAIL-CLOSED: if we could not
                // determine the expected host (unparseable/hostless api_root), we
                // must NOT follow the url — the bearer token would otherwise ride
                // along to an attacker-influenced host (SSRF / token exfiltration).
                let Some(expected) = expected_host else {
                    tracing::warn!(
                        next_url = url,
                        "dropping Link next url: no pinned host (fail-closed)"
                    );
                    return None;
                };
                match reqwest::Url::parse(url) {
                    Ok(parsed) if parsed.host_str() == Some(expected) => {
                        return Some(url.to_string());
                    }
                    _ => {
                        tracing::warn!(
                            next_url = url,
                            "dropping cross-host Link next url (host pin)"
                        );
                        return None;
                    }
                }
            }
        }
        None
    }

    /// Host of the configured API root, used to pin Link `next` urls.
    fn api_host(&self) -> Option<String> {
        reqwest::Url::parse(self.config.root())
            .ok()
            .and_then(|u| u.host_str().map(std::string::ToString::to_string))
    }

    /// Fetch the comments for one issue (a single page; capped by `max_comments`).
    async fn fetch_comments(&self, issue_number: u64) -> ConnectorResult<Vec<RawComment>> {
        let url = format!(
            "{}/repos/{}/{}/issues/{}/comments?per_page={}",
            self.config.root(),
            self.config.owner,
            self.config.repo,
            issue_number,
            self.config.max_comments.min(100),
        );
        let resp = self
            .auth(self.client.get(&url))
            .send()
            .await
            .map_err(|e| ConnectorError::Transport(format!("GET {url}: {e}")))?;
        if let Some(err) = Self::rate_limited(&resp) {
            return Err(err);
        }
        if !resp.status().is_success() {
            return Err(Self::source_error(resp, &url).await);
        }
        resp.json::<Vec<RawComment>>()
            .await
            .map_err(|e| ConnectorError::Transport(format!("GET {url}: decode failed: {e}")))
    }

    /// Fold a raw issue + its comments into one normalized memory record.
    fn normalize(&self, issue: &RawIssue, comments: &[RawComment]) -> NormalizedRecord {
        let author = issue.user.as_ref().map(|u| u.login.clone());

        // Human-readable content: header + body + chronological comments.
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

        // Labels, sorted for a stable hash.
        let mut labels: Vec<String> = issue.labels.iter().map(|l| l.name.clone()).collect();
        labels.sort();

        // Stable content hash — meaning only, never the cursor timestamp or
        // volatile counts. Comments contribute their id+body in id order.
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
        // Labels lowercased for tag_prefix matching: `tag_prefix` is
        // case-sensitive and GitHub labels are commonly mixed-case ("Bug",
        // "Good First Issue"), which would make `tag_prefix=label:bug` miss
        // them. Same convention the Redmine connector uses.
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
        // `cursor` is a full next-page url from a previous Link header; on the
        // first page we build the url from owner/repo + since.
        let url = if let Some(u) = cursor {
            u
        } else {
            let mut u = format!(
                "{}/repos/{}/{}/issues?state=all&sort=updated&direction=asc&per_page={}",
                self.config.root(),
                self.config.owner,
                self.config.repo,
                PER_PAGE,
            );
            if let Some(s) = since {
                // GitHub documents the `since` format as YYYY-MM-DDTHH:MM:SSZ.
                // `to_rfc3339()` emits the `+00:00` offset form, and the `+`
                // is a reserved query char that the server decodes as a
                // space — corrupting the timestamp and silently re-fetching
                // all history every run. Emit the `Z` form (no reserved
                // char, exact documented format) instead.
                let since_z = s.to_rfc3339_opts(chrono::SecondsFormat::Secs, true);
                let _ = write!(u, "&since={since_z}");
            }
            u
        };

        let resp = self
            .auth(self.client.get(&url))
            .send()
            .await
            .map_err(|e| ConnectorError::Transport(format!("GET {url}: {e}")))?;
        if let Some(err) = Self::rate_limited(&resp) {
            return Err(err);
        }
        if !resp.status().is_success() {
            return Err(Self::source_error(resp, &url).await);
        }
        let next_cursor = Self::next_link(&resp, self.api_host().as_deref());
        let issues: Vec<RawIssue> = resp
            .json()
            .await
            .map_err(|e| ConnectorError::Transport(format!("GET {url}: decode failed: {e}")))?;

        let mut records = Vec::new();
        let mut skipped = Vec::new();
        for issue in &issues {
            // Drop pull requests — "every PR is an issue, but not vice versa".
            if issue.pull_request.is_some() {
                continue;
            }
            let updated_at = DateTime::parse_from_rfc3339(&issue.updated_at)
                .ok()
                .map(|d| d.with_timezone(&Utc));
            // Fetch comments only when the issue has any. A comment-fetch
            // failure must neither swallow into a comment-less record with a
            // corrupted hash (the historical bug) NOR abort the whole page —
            // one flaky comment response used to kill a multi-thousand-issue
            // sync mid-run. Retry once, then SKIP the issue with a cursor
            // clamp: the driver records it under `skipped`, holds the run
            // cursor at/below this issue's `updated_at`, and the next sync
            // re-fetches it (the idempotent upsert makes that safe).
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
        // Enumerate all issue numbers (ids only) for the reconcile pass, paging
        // via Link. Cheap relative to full sync (no comment fetch, no bodies).
        // Hard-capped like the Redmine connector: a hostile/broken endpoint
        // that always serves a `rel="next"` link must not paginate forever.
        const MAX_PAGES: u32 = 10_000;
        let mut ids = Vec::new();
        let mut url = Some(format!(
            "{}/repos/{}/{}/issues?state=all&per_page={}",
            self.config.root(),
            self.config.owner,
            self.config.repo,
            PER_PAGE,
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
            let resp = self
                .auth(self.client.get(&u))
                .send()
                .await
                .map_err(|e| ConnectorError::Transport(format!("GET {u}: {e}")))?;
            if let Some(err) = Self::rate_limited(&resp) {
                return Err(err);
            }
            if !resp.status().is_success() {
                return Err(Self::source_error(resp, &u).await);
            }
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

// ---------------------------------------------------------------------------
// Raw GitHub API shapes (only the fields we use)
// ---------------------------------------------------------------------------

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
    /// Present iff this "issue" is actually a pull request.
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
