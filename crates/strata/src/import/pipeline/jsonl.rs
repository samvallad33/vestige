//! Universal JSONL and NDJSON snapshot source connector.

use std::fs;

use crate::import::connector::{
    ConnectorFamily, ConnectorReadError, PullPage, RawSourceRecord, SourceConnector,
};

#[allow(
    clippy::needless_pass_by_value,
    reason = "accepts both &str/String and error values directly"
)]
fn read_err(code: &str, detail: impl ToString) -> ConnectorReadError {
    ConnectorReadError {
        code: code.to_string(),
        detail: detail.to_string(),
    }
}

/// Family H / Universal JSONL & NDJSON Snapshot Connector.
pub struct JsonlSnapshotConnector {
    pub store_slug: String,
    pub store_family: ConnectorFamily,
    pub path: std::path::PathBuf,
    pub page_size: usize,
    pub reported_total_override: Option<u64>,
}

impl JsonlSnapshotConnector {
    pub fn new(
        store_slug: impl Into<String>,
        store_family: ConnectorFamily,
        path: impl Into<std::path::PathBuf>,
    ) -> Self {
        Self {
            store_slug: store_slug.into(),
            store_family,
            path: path.into(),
            page_size: 250,
            reported_total_override: None,
        }
    }

    fn read_lines(&self) -> Result<Vec<String>, ConnectorReadError> {
        let bytes = fs::read(&self.path).map_err(|e| read_err("SourceReadIoError", e))?;
        let text = String::from_utf8(bytes).map_err(|e| read_err("InvalidUtf8Payload", e))?;
        Ok(text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(str::to_owned)
            .collect())
    }
}

impl SourceConnector for JsonlSnapshotConnector {
    fn slug(&self) -> &str {
        &self.store_slug
    }

    fn family(&self) -> ConnectorFamily {
        self.store_family
    }

    fn list_collections(&self) -> Result<Vec<String>, ConnectorReadError> {
        Ok(vec!["default".to_string()])
    }

    fn count(&self, _collection: &str) -> Result<Option<u64>, ConnectorReadError> {
        if let Some(ov) = self.reported_total_override {
            return Ok(Some(ov));
        }
        Ok(Some(self.read_lines()?.len() as u64))
    }

    fn pull_page(
        &self,
        _collection: &str,
        cursor: Option<&str>,
    ) -> Result<PullPage, ConnectorReadError> {
        let lines = self.read_lines()?;
        let start = cursor
            .map(|c| c.parse::<usize>().map_err(|e| read_err("InvalidCursor", e)))
            .transpose()?
            .unwrap_or(0);

        if self.page_size == 0 {
            return Err(read_err("InvalidPageSize", "page_size must be at least 1"));
        }
        let end = start.saturating_add(self.page_size).min(lines.len());
        let records = lines
            .get(start..end)
            .unwrap_or(&[])
            .iter()
            .map(|line| {
                serde_json::from_str::<RawSourceRecord>(line)
                    .map_err(|e| read_err("MalformedRecordJson", e))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let next_cursor = (end < lines.len()).then(|| end.to_string());
        Ok(PullPage {
            records,
            next_cursor,
        })
    }

    fn snapshot_digest(&self, _collection: &str) -> Result<String, ConnectorReadError> {
        let bytes = fs::read(&self.path).map_err(|e| read_err("SourceReadIoError", e))?;
        Ok(blake3::hash(&bytes).to_hex().to_string())
    }
}
