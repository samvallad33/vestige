//! Optional-column helpers and FSRS state fitting for uncarded Vestige v3 nodes.

use std::collections::{HashMap, HashSet};

use vestige_core::storage::{PortableArchive, PortableValue};

use super::extract::capture_legacy;
use super::{FSRS_STATE_ALGO, FsrsStateRecord, MigrationError, NodeRecord, RECORD_VERSION, source};

pub(super) fn has_col(row: &source::Row<'_>, name: &str) -> bool {
    row.columns().iter().any(|c| c == name)
}

pub(super) fn opt_col_str<'a>(
    row: &source::Row<'a>,
    name: &str,
) -> Result<Option<&'a str>, MigrationError> {
    if !has_col(row, name) {
        return Ok(None);
    }
    row.opt_text(name)
}

pub(super) fn opt_col_string(
    row: &source::Row<'_>,
    name: &str,
) -> Result<Option<String>, MigrationError> {
    Ok(opt_col_str(row, name)?.map(str::to_string))
}

pub(super) fn opt_col_ms(row: &source::Row<'_>, name: &str) -> Result<Option<i64>, MigrationError> {
    match opt_col_str(row, name)? {
        Some(raw) if !raw.is_empty() => Ok(Some(source::timestamp_ms(raw)?)),
        _ => Ok(None),
    }
}

pub(super) fn column_text<'a>(
    row: &source::Row<'a>,
    name: &str,
) -> Result<Option<&'a str>, MigrationError> {
    Ok(opt_col_str(row, name)?.filter(|text| !text.is_empty()))
}

pub(super) fn fsrs_ratings_for(reps: i64, lapses: i64) -> Vec<u8> {
    if reps <= 0 {
        return Vec::new();
    }
    let reps = usize::try_from(reps.min(i64::from(u32::MAX))).unwrap_or(usize::MAX);
    let again = usize::try_from(lapses.max(0)).unwrap_or(0).min(reps);
    let good = reps - again;
    let mut ratings = Vec::with_capacity(good + again);
    ratings.resize(good, 3);
    ratings.resize(good + again, 1);
    ratings
}

const FSRS_MAPPED_COLUMNS: &[&str] = &["memory_id", "reps", "lapses"];

pub(super) fn attach_fsrs_legacy(
    archive: &PortableArchive,
    kernel_ids: &HashMap<String, u64>,
    node_records: &mut [NodeRecord],
) -> Result<(), MigrationError> {
    let Some(table) = source::table(archive, "fsrs_cards") else {
        return Ok(());
    };
    for index in 0..table.rows.len() {
        let row = source::Row::new(table, index);
        let Some(&kernel_id) = kernel_ids.get(row.text("memory_id")?) else {
            continue;
        };
        let legacy = capture_legacy("fsrs_cards", &row, FSRS_MAPPED_COLUMNS)?;
        if let Some(node) = node_records.iter_mut().find(|n| n.kernel_id == kernel_id) {
            node.legacy.extend(legacy);
        }
    }
    Ok(())
}

const DAY_MS: i64 = 86_400_000;
const V3_SENTIMENT_STABILITY_BOOST: f64 = 0.5;

fn carded_memory_ids(archive: &PortableArchive) -> Result<HashSet<String>, MigrationError> {
    let mut ids = HashSet::new();
    if let Some(table) = source::table(archive, "fsrs_cards") {
        for index in 0..table.rows.len() {
            ids.insert(
                source::Row::new(table, index)
                    .text("memory_id")?
                    .to_string(),
            );
        }
    }
    Ok(ids)
}

pub(super) fn planned_fsrs_states(archive: &PortableArchive) -> Result<u64, MigrationError> {
    let Some(table) = source::table(archive, "knowledge_nodes") else {
        return Ok(0);
    };
    let carded = carded_memory_ids(archive)?;
    let mut count = 0u64;
    for i in 0..table.rows.len() {
        let id = source::Row::new(table, i).text("id")?;
        if !carded.contains(id) {
            count += 1;
        }
    }
    Ok(count)
}

fn v3_decay(archive: &PortableArchive) -> Result<f64, MigrationError> {
    let default = vestige_core::fsrs::DEFAULT_DECAY;
    let Some(table) = source::table(archive, "fsrs_config") else {
        return Ok(default);
    };
    for i in 0..table.rows.len() {
        let row = source::Row::new(table, i);
        if row.text("key")? == "w20" {
            let value = row.get("value")?;
            return Ok(portable_f64(value)
                .filter(|w20| w20.is_finite() && *w20 > 0.0)
                .unwrap_or(default));
        }
    }
    Ok(default)
}

fn portable_f64(value: &PortableValue) -> Option<f64> {
    match value {
        PortableValue::Real(v) => Some(*v),
        #[expect(
            clippy::cast_precision_loss,
            reason = "integer coercion to f64 follows dynamic typing rules"
        )]
        PortableValue::Integer(v) => Some(*v as f64),
        PortableValue::Text(text) => text.trim().parse().ok(), // SILENT-OK: non-numeric SQLite text yields None
        PortableValue::Null | PortableValue::Blob(_) => None,
    }
}

fn fsrs_column(row: &source::Row<'_>, name: &str, default: f64) -> Result<f64, MigrationError> {
    if !has_col(row, name) {
        return Ok(default);
    }
    let value = row.get(name)?;
    Ok(portable_f64(value)
        .filter(|v| v.is_finite())
        .unwrap_or(default))
}

fn v3_phase(row: &source::Row<'_>) -> Result<strata::kernel::fsrs::CardPhase, MigrationError> {
    use strata::kernel::fsrs::CardPhase;
    let state = opt_col_str(row, "learning_state")?.unwrap_or("");
    Ok(match state.trim().to_ascii_lowercase().as_str() {
        "review" => CardPhase::Review,
        "relearning" => CardPhase::Relearning,
        _ => CardPhase::Learning,
    })
}

pub(super) fn extract_fsrs_states(
    archive: &PortableArchive,
    node_records: &[NodeRecord],
) -> Result<Vec<FsrsStateRecord>, MigrationError> {
    use strata::kernel::canonical::to_q32_32;
    use strata::kernel::fsrs::{D_MAX, D_MIN, FsrsFold};

    let Some(table) = source::table(archive, "knowledge_nodes") else {
        return Ok(Vec::new());
    };
    if node_records.len() != table.rows.len() {
        return Err(MigrationError::Corrupt(format!(
            "knowledge_nodes has {} rows but {} node records",
            table.rows.len(),
            node_records.len()
        )));
    }
    let carded = carded_memory_ids(archive)?;
    let w20 = v3_decay(archive)?;
    let import_clock_ms = chrono::Utc::now().timestamp_millis();
    let source_clock = node_records
        .iter()
        .map(|n| n.created_ms.max(n.updated_ms).max(n.last_accessed_ms))
        .max()
        .unwrap_or(0)
        .min(import_clock_ms);

    let mut records = Vec::new();
    for (index, node) in node_records.iter().enumerate() {
        let row = source::Row::new(table, index);
        if row.text("id")? != node.legacy_id {
            return Err(MigrationError::Corrupt(format!(
                "knowledge_nodes row {index} is not node {}",
                node.legacy_id
            )));
        }
        if carded.contains(&node.legacy_id) {
            continue;
        }
        let stability = fsrs_column(&row, "stability", 1.0)?;
        let difficulty = fsrs_column(&row, "difficulty", 5.0)?;
        let sentiment = fsrs_column(&row, "sentiment_magnitude", 0.0)?;
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "value is clamped to 0.0..=f64::from(u32::MAX) before narrowing to u32"
        )]
        let reps = fsrs_column(&row, "reps", 0.0)?.clamp(0.0, f64::from(u32::MAX)) as u32;
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "value is clamped to 0.0..=f64::from(reps) before narrowing to u32"
        )]
        let lapses = fsrs_column(&row, "lapses", 0.0)?.clamp(0.0, f64::from(reps)) as u32;

        let reviewed_at_ms = node.last_accessed_ms;
        let fitted_at_ms = source_clock.max(reviewed_at_ms.saturating_add(DAY_MS));
        let elapsed_ms = fitted_at_ms.saturating_sub(reviewed_at_ms);
        #[expect(
            clippy::cast_precision_loss,
            reason = "elapsed seconds easily fit within 52-bit IEEE-754 mantissa"
        )]
        let v3_days = (elapsed_ms / 1000) as f64 / 86_400.0;
        let v3_retrievability = vestige_core::fsrs::retrievability_with_decay(
            stability * (1.0 + sentiment * V3_SENTIMENT_STABILITY_BOOST),
            v3_days,
            w20,
        );
        let whole_days = FsrsFold::elapsed_review_days(reviewed_at_ms, fitted_at_ms);
        let fitted =
            FsrsFold::stability_for_retrievability(v3_retrievability, whole_days, FSRS_STATE_ALGO)
                .map_err(|e| MigrationError::Kernel(e.to_string()))?;

        records.push(FsrsStateRecord {
            record_version: RECORD_VERSION,
            kernel_id: node.kernel_id,
            legacy_id: node.legacy_id.clone(),
            algo_version: FSRS_STATE_ALGO,
            stability_q: to_q32_32(fitted),
            difficulty_q: to_q32_32(difficulty.clamp(D_MIN, D_MAX)),
            review_count: reps,
            lapse_count: lapses,
            phase: v3_phase(&row)?,
            reviewed_at_ms,
            v3_retrievability_q: to_q32_32(v3_retrievability),
            v3_decay_q: to_q32_32(w20),
            fitted_at_ms,
        });
    }
    Ok(records)
}
