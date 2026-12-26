//! Table extraction into Strata node, edge, tombstone, walk-receipt, and carryover records.

use std::collections::HashMap;

use vestige_core::storage::{PortableArchive, PortableValue};

use super::fsrs_fit::{column_text, has_col, opt_col_ms, opt_col_str, opt_col_string};
use super::{
    AnchorRow, CODE_ANCHORS_TABLE, Carryover, EdgeRecord, INTENTIONS_TABLE, IntentionRow,
    LEGACY_INFERRED_KIND, MigrationError, NodeRecord, RECORD_VERSION, STRATA_EDGE_VOCABULARY,
    SourceKey, SupersessionRecord, TombstoneRecord, source,
};

pub(super) fn extract_walk_receipts(
    snapshot: &source::SourceSnapshot,
    kernel_ids: &HashMap<String, u64>,
) -> Vec<NodeRecord> {
    let base_kernel_id = kernel_ids.values().copied().max().unwrap_or(0);
    snapshot
        .walk_receipts
        .iter()
        .enumerate()
        .map(|(offset, row)| NodeRecord {
            record_version: RECORD_VERSION,
            legacy_id: row.receipt_id.clone(),
            kernel_id: base_kernel_id + offset as u64 + 1,
            content: row.canonical_json.clone(),
            node_type: "walk_receipt".to_string(),
            tags: vec!["migrated_from_v4".to_string()],
            created_ms: row.created_ms,
            updated_ms: row.created_ms,
            last_accessed_ms: row.created_ms,
            legacy: Vec::new(),
            source: None,
            source_updated_at_ms: None,
        })
        .collect()
}

fn legacy_value(value: &source::PortableValue) -> String {
    match value {
        PortableValue::Null => String::new(),
        PortableValue::Integer(v) => v.to_string(),
        PortableValue::Real(v) => v.to_string(),
        PortableValue::Text(t) | PortableValue::Blob(t) => t.clone(),
    }
}

const NODE_MAPPED_COLUMNS: &[&str] = &[
    "id",
    "content",
    "node_type",
    "tags",
    "created_at",
    "updated_at",
    "last_accessed",
    "superseded_by",
];

pub(super) fn capture_legacy(
    table: &str,
    row: &source::Row<'_>,
    mapped: &[&str],
) -> Result<Vec<(String, String)>, MigrationError> {
    let mut out = Vec::new();
    for column in row.columns() {
        if !mapped.contains(&column.as_str()) {
            out.push((format!("{table}.{column}"), legacy_value(row.get(column)?)));
        }
    }
    Ok(out)
}

pub(super) type NodeSet = (
    Vec<NodeRecord>,
    HashMap<String, u64>,
    Vec<SupersessionRecord>,
);

fn node_provenance(
    row: &source::Row<'_>,
) -> Result<(Option<SourceKey>, Option<i64>), MigrationError> {
    let system = column_text(row, "source_system")?;
    let project = column_text(row, "source_project")?.unwrap_or("");
    let id = column_text(row, "source_id")?;
    let label = column_text(row, "source")?;
    let source = if let (Some(system), Some(id)) = (system, id) {
        Some(SourceKey {
            system: system.to_string(),
            project: project.to_string(),
            id: id.to_string(),
        })
    } else {
        label.map(|label| SourceKey {
            system: label.to_string(),
            project: String::new(),
            id: String::new(),
        })
    };
    let source_updated_at_ms = if has_col(row, "source_updated_at") {
        opt_col_ms(row, "source_updated_at")?
    } else if source.is_some() {
        Some(source::timestamp_ms(row.text("updated_at")?)?)
    } else {
        None
    };
    Ok((source, source_updated_at_ms))
}

pub(super) fn extract_nodes(archive: &PortableArchive) -> Result<NodeSet, MigrationError> {
    let Some(table) = source::table(archive, "knowledge_nodes") else {
        return Ok((Vec::new(), HashMap::new(), Vec::new()));
    };
    let has_superseded_by = table.columns.iter().any(|c| c == "superseded_by");

    let mut records = Vec::with_capacity(table.rows.len());
    let mut kernel_ids = HashMap::with_capacity(table.rows.len());
    for index in 0..table.rows.len() {
        let row = source::Row::new(table, index);
        let legacy_id = row.text("id")?.to_string();
        let kernel_id = (index as u64) + 1;
        kernel_ids.insert(legacy_id.clone(), kernel_id);
        let legacy = capture_legacy("knowledge_nodes", &row, NODE_MAPPED_COLUMNS)?;
        let (source, source_updated_at_ms) = node_provenance(&row)?;
        records.push(NodeRecord {
            record_version: RECORD_VERSION,
            kernel_id,
            content: row.text("content")?.to_string(),
            node_type: row.text("node_type")?.to_string(),
            tags: source::parse_tags(row.opt_text("tags")?),
            created_ms: source::timestamp_ms(row.text("created_at")?)?,
            updated_ms: source::timestamp_ms(row.text("updated_at")?)?,
            last_accessed_ms: source::timestamp_ms(row.text("last_accessed")?)?,
            legacy,
            legacy_id,
            source,
            source_updated_at_ms,
        });
    }

    let mut supersessions = Vec::new();
    if has_superseded_by {
        for index in 0..table.rows.len() {
            let row = source::Row::new(table, index);
            if let Some(target) = row.opt_text("superseded_by")? {
                let superseded_legacy_id = row.text("id")?.to_string();
                let superseded_by_legacy_id = target.to_string();
                supersessions.push(SupersessionRecord {
                    record_version: RECORD_VERSION,
                    superseded_kernel_id: kernel_ids
                        .get(&superseded_legacy_id)
                        .copied()
                        .unwrap_or(0),
                    superseded_by_kernel_id: kernel_ids
                        .get(&superseded_by_legacy_id)
                        .copied()
                        .unwrap_or(0),
                    superseded_legacy_id,
                    superseded_by_legacy_id,
                });
            }
        }
    }
    Ok((records, kernel_ids, supersessions))
}

const EDGE_MAPPED_COLUMNS: &[&str] = &[
    "source_id",
    "target_id",
    "strength",
    "link_type",
    "created_at",
    "last_activated",
    "activation_count",
];

pub(super) fn extract_edges(
    archive: &PortableArchive,
    kernel_ids: &HashMap<String, u64>,
) -> Result<(Vec<EdgeRecord>, u64), MigrationError> {
    let Some(table) = source::table(archive, "memory_connections") else {
        return Ok((Vec::new(), 0));
    };
    let mut records = Vec::with_capacity(table.rows.len());
    let mut skipped = 0u64;
    for index in 0..table.rows.len() {
        let row = source::Row::new(table, index);
        let source_legacy_id = row.text("source_id")?.to_string();
        let target_legacy_id = row.text("target_id")?.to_string();
        let (Some(&source_kernel_id), Some(&target_kernel_id)) = (
            kernel_ids.get(&source_legacy_id),
            kernel_ids.get(&target_legacy_id),
        ) else {
            skipped += 1;
            continue;
        };
        let legacy_link_type = row.text("link_type")?.to_string();
        let (link_type, legacy_inferred) =
            if STRATA_EDGE_VOCABULARY.contains(&legacy_link_type.as_str()) {
                (legacy_link_type.clone(), false)
            } else {
                (LEGACY_INFERRED_KIND.to_string(), true)
            };
        records.push(EdgeRecord {
            record_version: RECORD_VERSION,
            source_kernel_id,
            target_kernel_id,
            strength_q32: strata::kernel::canonical::to_q32_32(row.real("strength")?),
            link_type,
            legacy_inferred,
            legacy_link_type,
            created_ms: source::timestamp_ms(row.text("created_at")?)?,
            last_activated_ms: source::timestamp_ms(row.text("last_activated")?)?,
            activation_count: i32::try_from(
                row.integer_or("activation_count", 0)?
                    .clamp(i64::from(i32::MIN), i64::from(i32::MAX)),
            )
            .unwrap_or(0),
            legacy: capture_legacy("memory_connections", &row, EDGE_MAPPED_COLUMNS)?,
            source_legacy_id,
            target_legacy_id,
        });
    }
    Ok((records, skipped))
}

pub(super) fn extract_tombstones(
    archive: &PortableArchive,
) -> Result<Vec<TombstoneRecord>, MigrationError> {
    let mut records = Vec::new();
    if let Some(table) = source::table(archive, "sync_tombstones") {
        for index in 0..table.rows.len() {
            let row = source::Row::new(table, index);
            records.push(TombstoneRecord {
                record_version: RECORD_VERSION,
                origin_table: "sync_tombstones".to_string(),
                source_table: row.opt_text("table_name")?.map(str::to_string),
                row_id: row.text("row_id")?.to_string(),
                deleted_ms: source::timestamp_ms(row.text("deleted_at")?)?,
                reason: row.opt_text("reason")?.map(str::to_string),
                node_type: None,
                tags: Vec::new(),
            });
        }
    }
    if let Some(table) = source::table(archive, "deletion_tombstones") {
        for index in 0..table.rows.len() {
            let row = source::Row::new(table, index);
            records.push(TombstoneRecord {
                record_version: RECORD_VERSION,
                origin_table: "deletion_tombstones".to_string(),
                source_table: None,
                row_id: row.text("memory_id")?.to_string(),
                deleted_ms: source::timestamp_ms(row.text("deleted_at")?)?,
                reason: row.opt_text("reason")?.map(str::to_string),
                node_type: row.opt_text("node_type")?.map(str::to_string),
                tags: source::parse_tags(row.opt_text("tags")?),
            });
        }
    }
    Ok(records)
}

pub(super) fn extract_carryover(archive: &PortableArchive) -> Result<Carryover, MigrationError> {
    Ok(Carryover {
        intentions: extract_intention_rows(archive)?,
        anchors: extract_anchor_rows(archive)?,
    })
}

fn extract_anchor_rows(archive: &PortableArchive) -> Result<Vec<AnchorRow>, MigrationError> {
    let Some(table) = source::table(archive, CODE_ANCHORS_TABLE) else {
        return Ok(Vec::new());
    };
    let mut anchors = Vec::with_capacity(table.rows.len());
    for index in 0..table.rows.len() {
        let row = source::Row::new(table, index);
        let opt_line = |name: &str| -> Result<Option<u32>, MigrationError> {
            if !has_col(&row, name) {
                return Ok(None);
            }
            match row.integer_or(name, -1)? {
                -1 => Ok(None),
                value => u32::try_from(value).map(Some).map_err(|_| {
                    MigrationError::Corrupt(format!(
                        "code_memory_anchors row {index} column {name}: {value} is out of range"
                    ))
                }),
            }
        };
        anchors.push(AnchorRow {
            id: row.text("id")?.to_string(),
            node_id: row.text("node_id")?.to_string(),
            file_path: row.text("file_path")?.to_string(),
            symbol: opt_col_string(&row, "symbol")?,
            symbol_kind: opt_col_string(&row, "symbol_kind")?,
            start_line: opt_line("start_line")?,
            end_line: opt_line("end_line")?,
            span_lines: opt_line("span_lines")?,
            content_hash: opt_col_string(&row, "content_hash")?,
            captured_at_ms: source::timestamp_ms(row.text("captured_at")?)?,
            last_verified_at_ms: opt_col_ms(&row, "last_verified_at")?,
            last_status: opt_col_string(&row, "last_status")?,
        });
    }
    Ok(anchors)
}

fn extract_intention_rows(archive: &PortableArchive) -> Result<Vec<IntentionRow>, MigrationError> {
    let Some(table) = source::table(archive, INTENTIONS_TABLE) else {
        return Ok(Vec::new());
    };
    let mut intentions = Vec::with_capacity(table.rows.len());
    for index in 0..table.rows.len() {
        let row = source::Row::new(table, index);
        let int32 = |name: &str, default: i64| -> Result<i32, MigrationError> {
            let value = if has_col(&row, name) {
                row.integer_or(name, default)?
            } else {
                default
            };
            i32::try_from(value).map_err(|_| {
                MigrationError::Corrupt(format!(
                    "intentions row {index} column {name}: {value} is out of range"
                ))
            })
        };
        intentions.push(IntentionRow {
            id: row.text("id")?.to_string(),
            content: row.text("content")?.to_string(),
            trigger_type: row.text("trigger_type")?.to_string(),
            trigger_data: row.text("trigger_data")?.to_string(),
            priority: int32("priority", 2)?,
            status: opt_col_string(&row, "status")?.unwrap_or_else(|| "active".to_string()),
            created_at_ms: source::timestamp_ms(row.text("created_at")?)?,
            deadline_ms: opt_col_ms(&row, "deadline")?,
            fulfilled_at_ms: opt_col_ms(&row, "fulfilled_at")?,
            reminder_count: int32("reminder_count", 0)?,
            last_reminded_at_ms: opt_col_ms(&row, "last_reminded_at")?,
            notes: opt_col_string(&row, "notes")?,
            tags: source::parse_tags(opt_col_str(&row, "tags")?),
            related_memories: source::parse_tags(opt_col_str(&row, "related_memories")?),
            snoozed_until_ms: opt_col_ms(&row, "snoozed_until")?,
            source_type: opt_col_string(&row, "source_type")?.unwrap_or_else(|| "api".to_string()),
            source_data: opt_col_string(&row, "source_data")?,
            scope: opt_col_string(&row, "scope")?,
        });
    }
    Ok(intentions)
}
