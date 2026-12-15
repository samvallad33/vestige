//! External-source connectors, sync orchestration, and order-independent content hashing.

use chrono::{DateTime, Utc};
use std::time::Duration;

use crate::memory::{IngestInput, SourceEnvelope};
use crate::storage::{ConnectorCursor, SourceUpsertOutcome, Storage};

#[cfg(feature = "connectors")]
pub mod github;

#[cfg(feature = "connectors")]
pub mod redmine;

/// Overlap subtracted from saved cursor before the next fetch to absorb clock skew.
pub const CURSOR_OVERLAP_SECS: i64 = 120;

const MAX_RATE_LIMIT_BACKOFF: Duration = Duration::from_secs(60);

/// Normalized external record ready for idempotent upsert.
#[derive(Debug, Clone)]
pub struct NormalizedRecord {
    pub content: String,
    pub tags: Vec<String>,
    pub envelope: SourceEnvelope,
}

impl NormalizedRecord {
    pub fn into_ingest_input(self) -> IngestInput {
        IngestInput {
            content: self.content,
            node_type: "event".to_string(),
            source: self.envelope.source_url.clone(),
            tags: self.tags,
            source_envelope: Some(self.envelope),
            ..Default::default()
        }
    }
}

/// One page of normalized records plus pagination cursor and non-fatally skipped records.
#[derive(Debug, Clone, Default)]
pub struct FetchPage {
    pub records: Vec<NormalizedRecord>,
    pub next_cursor: Option<String>,
    pub skipped: Vec<SkippedRecord>,
}

/// Record dropped mid-page for a non-fatal reason; clamps cursor for retry on next sync.
#[derive(Debug, Clone)]
pub struct SkippedRecord {
    pub source_updated_at: Option<DateTime<Utc>>,
    pub reason: String,
}

/// Connector errors.
#[derive(Debug, thiserror::Error)]
pub enum ConnectorError {
    #[error("configuration error: {0}")]
    Config(String),
    #[error("transport error: {0}")]
    Transport(String),
    #[error(
        "rate limited by upstream (Retry-After {0:?}; None means the server gave no header — back off and retry later)"
    )]
    RateLimited(Option<Duration>),
    #[error("source error ({status}): {message}")]
    Source { status: u16, message: String },
}

pub type ConnectorResult<T> = Result<T, ConnectorError>;

/// Incremental external-source connector contract.
#[allow(
    async_fn_in_trait,
    reason = "Connector trait intentionally uses RPITIT async fn on Rust 2024"
)]
pub trait Connector {
    fn source_system(&self) -> &str;
    fn scope(&self) -> &str;

    async fn fetch_updated(
        &self,
        since: Option<DateTime<Utc>>,
        cursor: Option<String>,
    ) -> ConnectorResult<FetchPage>;

    async fn list_live_ids(&self) -> ConnectorResult<Option<Vec<String>>> {
        Ok(None)
    }
}

async fn fetch_page_with_retry<C: Connector>(
    connector: &C,
    since: Option<DateTime<Utc>>,
    cursor: Option<String>,
) -> ConnectorResult<FetchPage> {
    match connector.fetch_updated(since, cursor.clone()).await {
        Err(ConnectorError::RateLimited(Some(wait))) if wait <= MAX_RATE_LIMIT_BACKOFF => {
            tracing::warn!(wait_secs = wait.as_secs(), "rate limited; backing off once");
            tokio::time::sleep(wait).await;
            connector.fetch_updated(since, cursor).await
        }
        other => other,
    }
}

/// Summary of one connector sync run.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct SyncReport {
    pub source_system: String,
    pub scope: String,
    pub created: usize,
    pub updated: usize,
    pub unchanged: usize,
    pub tombstoned: usize,
    pub new_cursor: Option<DateTime<Utc>>,
    pub reconciled: bool,
    pub warnings: Vec<String>,
}

/// Drive an incremental sync of `connector` into `store`.
pub async fn run_sync<C: Connector>(
    store: &Storage,
    connector: &C,
    reconcile: bool,
    max_pages: usize,
) -> ConnectorResult<SyncReport> {
    let source_system = connector.source_system().to_string();
    let scope = connector.scope().to_string();
    let mut report = SyncReport {
        source_system: source_system.clone(),
        scope: scope.clone(),
        ..Default::default()
    };

    let checkpoint = store
        .get_connector_cursor(&source_system, &scope)
        .map_err(|e| ConnectorError::Transport(e.to_string()))?;
    let since = checkpoint
        .cursor_updated_at
        .map(|c| c - chrono::Duration::seconds(CURSOR_OVERLAP_SECS));

    let mut cursor: Option<String> = None;
    let mut max_seen = checkpoint.cursor_updated_at;
    let mut oldest_failure: Option<DateTime<Utc>> = None;
    let mut created_this_run = 0i64;

    let save_checkpoint = |max_seen: Option<DateTime<Utc>>,
                           created_this_run: i64,
                           reconciled_at: Option<DateTime<Utc>>|
     -> ConnectorResult<()> {
        store
            .save_connector_cursor(&ConnectorCursor {
                source_system: source_system.clone(),
                scope: scope.clone(),
                cursor_updated_at: max_seen,
                last_synced_at: Some(Utc::now()),
                last_full_reconcile_at: reconciled_at.or(checkpoint.last_full_reconcile_at),
                records_seen: checkpoint.records_seen + created_this_run,
            })
            .map_err(|e| ConnectorError::Transport(e.to_string()))
    };

    for _ in 0..max_pages.max(1) {
        let page = fetch_page_with_retry(connector, since, cursor.clone()).await?;
        for record in page.records {
            let observed = record.envelope.source_updated_at;
            match store.upsert_by_source(record.into_ingest_input()) {
                Ok(res) => {
                    match res.outcome {
                        SourceUpsertOutcome::Created => {
                            report.created += 1;
                            created_this_run += 1;
                        }
                        SourceUpsertOutcome::Updated => report.updated += 1,
                        SourceUpsertOutcome::Unchanged => report.unchanged += 1,
                    }
                    if let Some(ts) = observed
                        && max_seen.is_none_or(|m| ts > m)
                    {
                        max_seen = Some(ts);
                    }
                }
                Err(e) => {
                    report.warnings.push(format!("upsert failed: {e}"));
                    note_failure(&mut oldest_failure, observed);
                }
            }
        }
        for skipped in page.skipped {
            report.warnings.push(format!(
                "skipped record (will retry next sync): {}",
                skipped.reason
            ));
            note_failure(&mut oldest_failure, skipped.source_updated_at);
        }

        if let Err(e) = save_checkpoint(
            clamp_cursor(max_seen, oldest_failure),
            created_this_run,
            None,
        ) {
            report
                .warnings
                .push(format!("checkpoint save failed mid-run: {e}"));
            break;
        }

        match page.next_cursor {
            Some(next) => cursor = Some(next),
            None => break,
        }
    }

    max_seen = clamp_cursor(max_seen, oldest_failure);

    let mut reconciled = false;
    if reconcile {
        match connector.list_live_ids().await {
            Ok(Some(live_ids)) if live_ids.is_empty() => report.warnings.push(
                "list_live_ids returned an empty set; skipping reconcile to avoid \
                 mass-tombstoning the entire source"
                    .to_string(),
            ),
            Ok(Some(live_ids)) => {
                match store.reconcile_source_tombstones(&source_system, &scope, &live_ids) {
                    Ok(r) => {
                        report.tombstoned = r.tombstoned.len();
                        reconciled = true;
                    }
                    Err(e) => report.warnings.push(format!("reconcile failed: {e}")),
                }
            }
            Ok(None) => report
                .warnings
                .push("connector cannot enumerate live ids; skipped reconcile".to_string()),
            Err(e) => report.warnings.push(format!("list_live_ids failed: {e}")),
        }
    }
    report.reconciled = reconciled;
    report.new_cursor = max_seen;

    let now = Utc::now();
    save_checkpoint(max_seen, created_this_run, reconciled.then_some(now))?;
    Ok(report)
}

fn clamp_cursor(
    max_seen: Option<DateTime<Utc>>,
    oldest_failure: Option<DateTime<Utc>>,
) -> Option<DateTime<Utc>> {
    let Some(failed_at) = oldest_failure else {
        return max_seen;
    };
    let clamp_to = failed_at - chrono::Duration::seconds(1);
    Some(match max_seen {
        Some(m) if m < clamp_to => m,
        _ => clamp_to,
    })
}

/// Compute a stable, key-order-independent length-prefixed BLAKE3 content hash.
pub fn content_hash(fields: &[(&str, &str)]) -> String {
    let mut pairs: Vec<(&str, &str)> = fields.to_vec();
    pairs.sort_by(|a, b| a.0.cmp(b.0).then(a.1.cmp(b.1)));

    let mut hasher = blake3::Hasher::new();
    for (k, v) in pairs {
        hasher.update(&u64::try_from(k.len()).unwrap_or(u64::MAX).to_le_bytes());
        hasher.update(k.as_bytes());
        hasher.update(&u64::try_from(v.len()).unwrap_or(u64::MAX).to_le_bytes());
        hasher.update(v.as_bytes());
    }
    hasher.finalize().to_hex().to_string()
}

fn note_failure(oldest: &mut Option<DateTime<Utc>>, ts: Option<DateTime<Utc>>) {
    if let Some(t) = ts
        && oldest.is_none_or(|f| t < f)
    {
        *oldest = Some(t);
    }
}
