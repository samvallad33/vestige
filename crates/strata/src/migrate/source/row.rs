//! Portable table lookup, typed row accessors, timestamp parsing, and legacy tag decoding.

use chrono::DateTime;
use vestige_core::storage::{PortableArchive, PortableTable, PortableValue};

use crate::migrate::MigrationError;

/// Find a table by exact name.
pub fn table<'a>(archive: &'a PortableArchive, name: &str) -> Option<&'a PortableTable> {
    archive.tables.iter().find(|t| t.name == name)
}

/// Value accessor for one row of a [`PortableTable`].
pub struct Row<'a> {
    table: &'a PortableTable,
    index: usize,
}

impl<'a> Row<'a> {
    pub fn new(table: &'a PortableTable, index: usize) -> Self {
        Self { table, index }
    }

    pub fn columns(&self) -> &'a [String] {
        &self.table.columns
    }

    pub fn get(&self, name: &str) -> Result<&'a PortableValue, MigrationError> {
        let column = self
            .table
            .columns
            .iter()
            .position(|c| c == name)
            .ok_or_else(|| {
                MigrationError::Corrupt(format!("table {} has no column {}", self.table.name, name))
            })?;
        self.table
            .rows
            .get(self.index)
            .and_then(|row| row.get(column))
            .ok_or_else(|| {
                MigrationError::Corrupt(format!(
                    "table {} row {} is missing column {}",
                    self.table.name, self.index, name
                ))
            })
    }

    pub fn text(&self, name: &str) -> Result<&'a str, MigrationError> {
        match self.get(name)? {
            PortableValue::Text(s) => Ok(s.as_str()),
            other => Err(type_error(&self.table.name, name, "text", other)),
        }
    }

    pub fn integer(&self, name: &str) -> Result<i64, MigrationError> {
        match self.get(name)? {
            PortableValue::Integer(v) => Ok(*v),
            other => Err(type_error(&self.table.name, name, "integer", other)),
        }
    }

    pub fn real(&self, name: &str) -> Result<f64, MigrationError> {
        match self.get(name)? {
            PortableValue::Real(v) => Ok(*v),
            #[expect(
                clippy::cast_precision_loss,
                reason = "SQLite dynamic typing coerces 64-bit integer columns into IEEE-754 f64"
            )]
            PortableValue::Integer(v) => Ok(*v as f64),
            other => Err(type_error(&self.table.name, name, "real", other)),
        }
    }

    pub fn opt_text(&self, name: &str) -> Result<Option<&'a str>, MigrationError> {
        match self.get(name)? {
            PortableValue::Null => Ok(None),
            PortableValue::Text(s) => Ok(Some(s.as_str())),
            other => Err(type_error(&self.table.name, name, "text?", other)),
        }
    }

    pub fn integer_or(&self, name: &str, default: i64) -> Result<i64, MigrationError> {
        match self.get(name)? {
            PortableValue::Null => Ok(default),
            PortableValue::Integer(v) => Ok(*v),
            other => Err(type_error(&self.table.name, name, "integer?", other)),
        }
    }

    pub fn real_or(&self, name: &str, default: f64) -> Result<f64, MigrationError> {
        match self.get(name)? {
            PortableValue::Null => Ok(default),
            PortableValue::Real(v) => Ok(*v),
            #[expect(
                clippy::cast_precision_loss,
                reason = "SQLite dynamic typing coerces 64-bit integer columns into IEEE-754 f64"
            )]
            PortableValue::Integer(v) => Ok(*v as f64),
            other => Err(type_error(&self.table.name, name, "real?", other)),
        }
    }
}

fn type_error(table: &str, column: &str, wanted: &str, got: &PortableValue) -> MigrationError {
    MigrationError::Corrupt(format!(
        "table {table} column {column}: expected {wanted}, found {got:?}"
    ))
}

/// Parse an RFC3339 or SQLite UTC datetime string into Unix epoch milliseconds.
pub fn timestamp_ms(raw: &str) -> Result<i64, MigrationError> {
    if let Ok(dt) = DateTime::parse_from_rfc3339(raw) {
        return Ok(dt.timestamp_millis());
    }
    for format in ["%Y-%m-%d %H:%M:%S%.f", "%Y-%m-%dT%H:%M:%S%.f"] {
        if let Ok(naive) = chrono::NaiveDateTime::parse_from_str(raw, format) {
            return Ok(naive.and_utc().timestamp_millis());
        }
    }
    Err(MigrationError::Corrupt(format!(
        "timestamp {raw:?} is neither RFC3339 nor a SQLite UTC datetime"
    )))
}

/// Tolerantly parse a legacy JSON tag array; NULL or malformed input yields empty tags.
pub fn parse_tags(raw: Option<&str>) -> Vec<String> {
    raw.and_then(|s| serde_json::from_str::<Vec<String>>(s).ok()) // SILENT-OK: legacy v3 tags may be NULL or malformed JSON
        .unwrap_or_default() // SILENT-OK: legacy v3 tags default to empty vector when NULL or malformed
}
