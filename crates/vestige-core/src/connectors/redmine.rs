//! Incremental Redmine Issues + Journals connector.

use chrono::{DateTime, SecondsFormat, Utc};
use serde::{Deserialize, de::DeserializeOwned};
use std::fmt::Write as _;
use std::net::IpAddr;
use std::time::Duration;

use super::{
    Connector, ConnectorError, ConnectorResult, FetchPage, NormalizedRecord, content_hash,
};
use crate::memory::SourceEnvelope;

const USER_AGENT: &str = concat!("vestige-connector/", env!("CARGO_PKG_VERSION"));
const PAGE_LIMIT: u32 = 100;

/// Configuration for a Redmine connector instance bound to one project.
#[derive(Clone)]
pub struct RedmineConfig {
    pub base_url: String,
    pub project: String,
    pub api_key: Option<String>,
    pub max_journals: usize,
}

impl std::fmt::Debug for RedmineConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RedmineConfig")
            .field("base_url", &self.base_url)
            .field("project", &self.project)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field("max_journals", &self.max_journals)
            .finish()
    }
}

impl RedmineConfig {
    pub fn new(base_url: impl Into<String>, project: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into(),
            project: project.into(),
            api_key: None,
            max_journals: 100,
        }
    }

    pub fn with_api_key(mut self, key: Option<String>) -> Self {
        self.api_key = key;
        self
    }

    fn root(&self) -> String {
        self.base_url.trim_end_matches('/').to_string()
    }
}

/// Redmine connector bound to one project.
pub struct RedmineConnector {
    config: RedmineConfig,
    scope: String,
    client: reqwest::Client,
}

impl RedmineConnector {
    pub fn new(config: RedmineConfig) -> ConnectorResult<Self> {
        if config.base_url.trim().is_empty() {
            return Err(ConnectorError::Config("base_url is required".to_string()));
        }
        if config.project.trim().is_empty() {
            return Err(ConnectorError::Config("project is required".to_string()));
        }
        let url = reqwest::Url::parse(&config.root()).map_err(|_| {
            ConnectorError::Config(format!("base_url is not a valid URL: {}", config.base_url))
        })?;
        let scheme = url.scheme();
        if scheme != "http" && scheme != "https" {
            return Err(ConnectorError::Config(format!(
                "base_url scheme must be http or https, got {scheme}"
            )));
        }
        if std::env::var("VESTIGE_ALLOW_PRIVATE_CONNECTOR_HOSTS").is_err() {
            let host = url
                .host_str()
                .ok_or_else(|| ConnectorError::Config("base_url has no host".to_string()))?;
            let host_clean = host.trim_start_matches('[').trim_end_matches(']');
            if host_clean.eq_ignore_ascii_case("localhost") {
                return Err(ConnectorError::Config(
                    "base_url host localhost is blocked (SSRF guard)".to_string(),
                ));
            }
            if let Ok(ip) = host_clean.parse::<IpAddr>() {
                let reserved = match ip {
                    IpAddr::V4(v4) => {
                        v4.is_loopback()
                            || v4.is_private()
                            || v4.is_link_local()
                            || v4.is_unspecified()
                    }
                    IpAddr::V6(v6) => v6.is_loopback() || v6.is_unspecified(),
                };
                if reserved {
                    return Err(ConnectorError::Config(format!(
                        "base_url host {ip} is a reserved/internal address (SSRF guard)"
                    )));
                }
            }
        }
        let client = reqwest::Client::builder()
            .user_agent(USER_AGENT)
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(30))
            .build()
            .map_err(|e| ConnectorError::Transport(e.to_string()))?;
        let scope = config.project.clone();
        Ok(Self {
            config,
            scope,
            client,
        })
    }

    fn auth(&self, req: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        let req = req.header("Accept", "application/json");
        match &self.config.api_key {
            Some(k) => req.header("X-Redmine-API-Key", k),
            None => req,
        }
    }

    async fn get_json<T: DeserializeOwned>(
        &self,
        url: &str,
        params: &[(&str, String)],
    ) -> ConnectorResult<T> {
        let resp = self
            .auth(self.client.get(url))
            .query(params)
            .send()
            .await
            .map_err(|e| ConnectorError::Transport(format!("GET {url}: {e}")))?;
        if let Some(err) = Self::classify_status(&resp, url) {
            return Err(err);
        }
        resp.json()
            .await
            .map_err(|e| ConnectorError::Transport(format!("GET {url}: decode failed: {e}")))
    }

    fn classify_status(resp: &reqwest::Response, url: &str) -> Option<ConnectorError> {
        let status = resp.status();
        if status.is_success() {
            return None;
        }
        if status.as_u16() == 429 {
            let retry = resp
                .headers()
                .get("retry-after")
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.parse::<u64>().ok())
                .map(Duration::from_secs);
            return Some(ConnectorError::RateLimited(retry));
        }
        let message = match status.as_u16() {
            401 | 403 => {
                "unauthorized — check REDMINE_API_KEY and that the instance has the REST API enabled (Administration → Settings → API)"
                    .to_string()
            }
            _ => status
                .canonical_reason()
                .unwrap_or("request failed")
                .to_string(),
        };
        Some(ConnectorError::Source {
            status: status.as_u16(),
            message: format!("GET {url} -> {status}: {message}"),
        })
    }

    async fn fetch_detail(&self, issue_id: u64) -> ConnectorResult<RawIssue> {
        let url = format!("{}/issues/{issue_id}.json", self.config.root());
        let wrapper: IssueWrapper = self
            .get_json(&url, &[("include", "journals,relations".to_string())])
            .await?;
        Ok(wrapper.issue)
    }

    fn normalize(&self, issue: &RawIssue) -> NormalizedRecord {
        let status_name = issue.status.as_ref().map(|s| s.name.clone());
        let tracker_name = issue.tracker.as_ref().map(|t| t.name.clone());
        let author = issue.author.as_ref().map(|a| a.name.clone());

        let mut journals: Vec<&RawJournal> = issue
            .journals
            .iter()
            .filter(|j| {
                j.notes.as_deref().is_some_and(|n| !n.trim().is_empty()) || !j.details.is_empty()
            })
            .collect();
        journals.sort_by_key(|j| j.id);
        if journals.len() > self.config.max_journals {
            journals.drain(0..(journals.len() - self.config.max_journals));
        }

        let mut content = format!("[{}#{}] {}\n", self.scope, issue.id, issue.subject);
        if let Some(s) = &status_name {
            let _ = writeln!(content, "Status: {s}");
        }
        if let Some(t) = &tracker_name {
            let _ = writeln!(content, "Tracker: {t}");
        }
        if let Some(desc) = &issue.description
            && !desc.trim().is_empty()
        {
            content.push('\n');
            content.push_str(desc.trim());
            content.push('\n');
        }
        for j in &journals {
            let who = j.user.as_ref().map_or("?", |u| u.name.as_str());
            let note = j.notes.as_deref().unwrap_or("").trim();
            if !note.is_empty() {
                let _ = write!(content, "\n- {who}: {note}");
            }
            for detail in &j.details {
                let _ = write!(
                    content,
                    "\n- {who} changed {}{}: {} -> {}",
                    detail.property.as_deref().unwrap_or("field"),
                    detail.name.as_deref().map_or_default(|n| format!(".{n}")),
                    detail.old_value.as_deref().unwrap_or(""),
                    detail.new_value.as_deref().unwrap_or("")
                );
            }
        }
        let mut sorted_relations: Vec<&RawRelation> = issue.relations.iter().collect();
        sorted_relations.sort_by_key(|r| r.id);
        if !sorted_relations.is_empty() {
            content.push_str("\n\nRelations:");
            for relation in &sorted_relations {
                let related = relation.related_issue_id(issue.id);
                let _ = write!(
                    content,
                    "\n- #{related} ({})",
                    relation.relation_type.as_deref().unwrap_or("relates")
                );
                if let Some(delay) = relation.delay {
                    let _ = write!(content, ", delay {delay}");
                }
            }
        }

        let journals_blob = journals
            .iter()
            .map(|j| {
                let details = j
                    .details
                    .iter()
                    .map(|d| {
                        format!(
                            "{}:{}:{}:{}",
                            d.property.as_deref().unwrap_or(""),
                            d.name.as_deref().unwrap_or(""),
                            d.old_value.as_deref().unwrap_or(""),
                            d.new_value.as_deref().unwrap_or("")
                        )
                    })
                    .collect::<Vec<_>>()
                    .join("\u{1e}");
                format!(
                    "{}:{}:{details}",
                    j.id,
                    j.notes.as_deref().unwrap_or("").trim()
                )
            })
            .collect::<Vec<_>>()
            .join("\u{1f}");
        let relations_blob = sorted_relations
            .iter()
            .map(|r| {
                format!(
                    "{}:{}:{}:{}",
                    r.id,
                    r.issue_id.unwrap_or_default(),
                    r.issue_to_id.unwrap_or_default(),
                    r.relation_type.as_deref().unwrap_or("")
                )
            })
            .collect::<Vec<_>>()
            .join("\u{1f}");

        let id_str = issue.id.to_string();
        let status_id_str = issue.status.as_ref().map_or_default(|s| s.id.to_string());
        let tracker_id_str = issue.tracker.as_ref().map_or_default(|t| t.id.to_string());
        let done_ratio_str = issue.done_ratio.unwrap_or(0).to_string();
        let desc_str = issue.description.clone().unwrap_or_default();
        let hash = content_hash(&[
            ("id", &id_str),
            ("subject", &issue.subject),
            ("description", &desc_str),
            ("status_id", &status_id_str),
            ("tracker_id", &tracker_id_str),
            ("done_ratio", &done_ratio_str),
            ("journals", &journals_blob),
            ("relations", &relations_blob),
        ]);

        let mut tags = vec!["redmine".to_string(), "issue".to_string()];
        if let Some(s) = &status_name {
            tags.push(format!("status:{}", s.to_lowercase()));
        }
        if let Some(t) = &tracker_name {
            tags.push(format!("tracker:{}", t.to_lowercase()));
        }
        if let Some(p) = &issue.priority {
            tags.push(format!("priority:{}", p.name.to_lowercase()));
        }

        let envelope = SourceEnvelope {
            source_system: Some("redmine".to_string()),
            source_id: Some(issue.id.to_string()),
            source_url: Some(format!("{}/issues/{}", self.config.root(), issue.id)),
            source_updated_at: issue
                .updated_on
                .as_deref()
                .and_then(|s| DateTime::parse_from_rfc3339(s).ok())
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

impl Connector for RedmineConnector {
    #[allow(
        clippy::unnecessary_literal_bound,
        reason = "Connector::source_system returns &str to support dynamic connector names"
    )]
    fn source_system(&self) -> &str {
        "redmine"
    }

    fn scope(&self) -> &str {
        &self.scope
    }

    async fn fetch_updated(
        &self,
        since: Option<DateTime<Utc>>,
        cursor: Option<String>,
    ) -> ConnectorResult<FetchPage> {
        let offset: u32 = cursor.as_deref().and_then(|c| c.parse().ok()).unwrap_or(0);
        let url = format!("{}/issues.json", self.config.root());
        let mut params = vec![
            ("status_id", "*".to_string()),
            ("sort", "updated_on:asc".to_string()),
            ("project_id", self.config.project.clone()),
            ("limit", PAGE_LIMIT.to_string()),
            ("offset", offset.to_string()),
        ];
        if let Some(s) = since {
            params.push((
                "updated_on",
                format!(">={}", s.to_rfc3339_opts(SecondsFormat::Secs, true)),
            ));
        }

        let page: IssueListResponse = self.get_json(&url, &params).await?;
        let mut records = Vec::with_capacity(page.issues.len());
        for summary in &page.issues {
            let detailed = self.fetch_detail(summary.id).await.map_err(|e| {
                ConnectorError::Transport(format!(
                    "detail fetch failed for issue {}; not advancing cursor to avoid a silent gap: {e}",
                    summary.id
                ))
            })?;
            records.push(self.normalize(&detailed));
        }

        let next_offset =
            offset.saturating_add(u32::try_from(page.issues.len()).unwrap_or(u32::MAX));
        let next_cursor = (u64::from(next_offset) < page.total_count && !page.issues.is_empty())
            .then(|| next_offset.to_string());

        Ok(FetchPage {
            records,
            next_cursor,
            skipped: Vec::new(),
        })
    }

    async fn list_live_ids(&self) -> ConnectorResult<Option<Vec<String>>> {
        const MAX_PAGES: u32 = 10_000;
        let url = format!("{}/issues.json", self.config.root());
        let mut ids = Vec::new();
        let mut offset: u64 = 0;
        let mut pages = 0u32;
        loop {
            let page: IssueListResponse = self
                .get_json(
                    &url,
                    &[
                        ("status_id", "*".to_string()),
                        ("project_id", self.config.project.clone()),
                        ("limit", PAGE_LIMIT.to_string()),
                        ("offset", offset.to_string()),
                    ],
                )
                .await?;
            if page.issues.is_empty() {
                break;
            }
            ids.extend(page.issues.iter().map(|i| i.id.to_string()));
            let new_offset = offset + u64::try_from(page.issues.len()).unwrap_or(u64::MAX);
            if new_offset <= offset {
                break;
            }
            offset = new_offset;
            pages += 1;
            if offset >= page.total_count || pages >= MAX_PAGES {
                break;
            }
        }
        Ok(Some(ids))
    }
}

#[derive(Debug, Deserialize)]
struct IssueListResponse {
    #[serde(default)]
    issues: Vec<RawIssue>,
    #[serde(default)]
    total_count: u64,
}

#[derive(Debug, Deserialize)]
struct IssueWrapper {
    issue: RawIssue,
}

#[derive(Debug, Clone, Deserialize)]
struct RawIssue {
    id: u64,
    #[serde(default)]
    subject: String,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    status: Option<NamedRef>,
    #[serde(default)]
    tracker: Option<NamedRef>,
    #[serde(default)]
    priority: Option<NamedRef>,
    #[serde(default)]
    author: Option<NamedRef>,
    #[serde(default)]
    done_ratio: Option<i64>,
    #[serde(default)]
    updated_on: Option<String>,
    #[serde(default)]
    journals: Vec<RawJournal>,
    #[serde(default)]
    relations: Vec<RawRelation>,
}

#[derive(Debug, Clone, Deserialize)]
struct NamedRef {
    #[serde(default)]
    id: i64,
    #[serde(default)]
    name: String,
}

#[derive(Debug, Clone, Deserialize)]
struct RawJournal {
    id: u64,
    #[serde(default)]
    notes: Option<String>,
    #[serde(default)]
    user: Option<NamedRef>,
    #[serde(default)]
    details: Vec<RawJournalDetail>,
}

#[derive(Debug, Clone, Deserialize)]
struct RawJournalDetail {
    #[serde(default)]
    property: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    old_value: Option<String>,
    #[serde(default)]
    new_value: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct RawRelation {
    #[serde(default)]
    id: u64,
    #[serde(default)]
    issue_id: Option<u64>,
    #[serde(default)]
    issue_to_id: Option<u64>,
    #[serde(default)]
    relation_type: Option<String>,
    #[serde(default)]
    delay: Option<i64>,
}

impl RawRelation {
    fn related_issue_id(&self, current_issue_id: u64) -> u64 {
        match (self.issue_id, self.issue_to_id) {
            (Some(from), Some(to)) if from == current_issue_id => to,
            (Some(from), Some(to)) if to == current_issue_id => from,
            (_, Some(to)) => to,
            (Some(from), _) => from,
            _ => 0,
        }
    }
}
