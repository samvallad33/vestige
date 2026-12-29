//! Batched Strata log replay, receipt sealing, and post-seal verification for migration.

use std::path::Path;
use std::time::Instant;

use strata::StrataLog;
use strata::kernel::checkpoint::{Checkpoint, checkpoint_hash};
use strata::kernel::event::ReviewEvent;
use strata::kernel::fsrs::ALGO_V1;
use strata::kernel::kernel::Kernel;
use strata::kernel::verify::verify_with_head;

use super::extract::{extract_edges, extract_nodes, extract_tombstones, extract_walk_receipts};
use super::fsrs_fit::{attach_fsrs_legacy, extract_fsrs_states, fsrs_ratings_for, opt_col_ms};
use super::stage::skipped_tables_for;
use super::{
    GenesisRecord, MigrationError, MigrationReceipt, MigrationReport, PARAMS_ID, ParamsRecord,
    RECEIPT_SIGNING_KEY_ID, RECORD_VERSION, ReceiptBody, read_snapshot, records, source,
};

const BATCH_FRAMES: usize = 1024;

pub(super) struct ReplayOutcome {
    nodes: u64,
    edges: u64,
    fsrs_events: u64,
    fsrs_states: u64,
    skipped_dangling_edges: u64,
    skipped_dangling_cards: u64,
    anchor: [u8; 32],
}

pub(super) fn migrate_snapshot_into(
    snapshot: &source::SourceSnapshot,
    log: &StrataLog,
    source_blake3: &str,
) -> Result<ReplayOutcome, MigrationError> {
    let archive = &snapshot.archive;

    let (mut node_records, kernel_ids, supersessions) = extract_nodes(archive)?;
    let (edge_records, skipped_dangling_edges) = extract_edges(archive, &kernel_ids)?;
    let tombstones = extract_tombstones(archive)?;
    let walk_nodes = extract_walk_receipts(snapshot, &kernel_ids);
    attach_fsrs_legacy(archive, &kernel_ids, &mut node_records)?;

    let mut nodes = 0u64;
    let mut edges = 0u64;
    let mut fsrs_events = 0u64;
    let mut skipped_dangling_cards = 0u64;

    let mut writer = Writer::new(log);
    if log.head().frames_total == 0 {
        writer.push(
            records::KIND_GENESIS,
            borsh::to_vec(&GenesisRecord {
                record_version: RECORD_VERSION,
                archive_format: archive.archive_format.clone(),
                vestige_version: archive.vestige_version.clone(),
                schema_version: snapshot.schema_version,
            }),
        )?;
        writer.push(
            records::KIND_PARAMS,
            borsh::to_vec(&ParamsRecord {
                record_version: RECORD_VERSION,
                params_id: PARAMS_ID.to_string(),
                schema_version: snapshot.schema_version,
                source_blake3: source_blake3.to_string(),
                envelope_head: snapshot.envelope_head.clone().unwrap_or_else(String::new),
            }),
        )?;
    }
    for record in node_records.iter().chain(walk_nodes.iter()) {
        writer.push(records::KIND_NODE, borsh::to_vec(record))?;
        nodes += 1;
    }
    for record in &edge_records {
        writer.push(records::KIND_EDGE, borsh::to_vec(record))?;
        edges += 1;
    }
    for record in &tombstones {
        writer.push(records::KIND_TOMBSTONE, borsh::to_vec(record))?;
    }
    for record in &supersessions {
        writer.push(records::KIND_SUPERSESSION, borsh::to_vec(record))?;
    }

    if let Some(table) = source::table(archive, "fsrs_cards") {
        for index in 0..table.rows.len() {
            let row = source::Row::new(table, index);
            let memory_id = row.text("memory_id")?;
            let Some(&kernel_id) = kernel_ids.get(memory_id) else {
                skipped_dangling_cards += 1;
                continue;
            };
            let reps = row.integer_or("reps", 0)?.clamp(0, i64::from(u32::MAX));
            let lapses = row.integer_or("lapses", 0)?.clamp(0, reps);
            let reviewed_at_ms = opt_col_ms(&row, "last_review")?;
            let ratings = fsrs_ratings_for(reps, lapses);
            let last = ratings.len().saturating_sub(1);
            for (i, rating) in ratings.into_iter().enumerate() {
                let event = ReviewEvent {
                    card_id: kernel_id,
                    rating,
                    event_seq: writer.next_seq(),
                };
                let mut payload = borsh::to_vec(&event)
                    .map_err(|e| MigrationError::Corrupt(format!("borsh encode review: {e}")))?;
                let clock = if i == last { reviewed_at_ms } else { None };
                payload.extend(
                    borsh::to_vec(&clock).map_err(|e| {
                        MigrationError::Corrupt(format!("borsh encode review: {e}"))
                    })?,
                );
                writer.push(records::KIND_FSRS_REVIEW, Ok(payload))?;
                fsrs_events += 1;
            }
        }
    }

    let mut fsrs_states = 0u64;
    for record in extract_fsrs_states(archive, &node_records)? {
        writer.push(records::KIND_FSRS_STATE, borsh::to_vec(&record))?;
        fsrs_states += 1;
    }
    writer.flush()?;

    let before_checkpoint = read_snapshot(log)?;
    let kernel = Kernel::<ReviewEvent>::for_version(ALGO_V1)
        .map_err(|e| MigrationError::Kernel(e.to_string()))?;
    let mut state = strata::kernel::state::State::default();
    kernel.apply_all(&mut state, before_checkpoint.reviews.iter());

    let prev = before_checkpoint
        .checkpoints
        .last()
        .map_or([0u8; 32], checkpoint_hash);
    let anchor = if writer.appended > 0 {
        let checkpoint = Checkpoint::seal(ALGO_V1, writer.last_frame_seq, prev, &state);
        let anchor = checkpoint_hash(&checkpoint);
        let bytes = borsh::to_vec(&checkpoint)
            .map_err(|e| MigrationError::Corrupt(format!("borsh encode checkpoint: {e}")))?;
        log.append(records::KIND_CHECKPOINT, &bytes)
            .map_err(|e| MigrationError::Strata(e.to_string()))?;
        anchor
    } else {
        prev
    };

    Ok(ReplayOutcome {
        nodes,
        edges,
        fsrs_events,
        fsrs_states,
        skipped_dangling_edges,
        skipped_dangling_cards,
        anchor,
    })
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "consumes and drops StrataLog inside finish so Windows releases file handles before publish rename"
)]
pub(super) fn finish(
    log: StrataLog,
    strata_dir: &Path,
    outcome: &ReplayOutcome,
    snapshot: source::SourceSnapshot,
    source_blake3: &str,
    started: Instant,
) -> Result<MigrationReport, MigrationError> {
    let mut table_counts = snapshot.table_counts.clone();
    if !snapshot.walk_receipts.is_empty() {
        table_counts.push((
            "walk_receipts".to_string(),
            snapshot.walk_receipts.len() as u64,
        ));
    }
    if outcome.skipped_dangling_edges > 0 {
        table_counts.push((
            "skipped_dangling_edges".to_string(),
            outcome.skipped_dangling_edges,
        ));
    }
    if outcome.skipped_dangling_cards > 0 {
        table_counts.push((
            "skipped_dangling_cards".to_string(),
            outcome.skipped_dangling_cards,
        ));
    }
    table_counts.sort();

    let key_dir = strata_dir.parent().unwrap_or(strata_dir);
    let signing = records::load_or_create_receipt_key(key_dir)?;
    let receipt = MigrationReceipt::seal(
        ReceiptBody {
            record_version: RECORD_VERSION,
            source_blake3_before: source_blake3.to_string(),
            source_blake3_after: source_blake3.to_string(),
            schema_version: snapshot.schema_version,
            envelope_head: snapshot.envelope_head.clone().unwrap_or_else(String::new),
            counts: table_counts,
            dropped_vectors: snapshot.dropped_vectors,
            dropped_columns: vec![
                "node_embeddings.embedding (H1: vector values are dropped and counted)".to_string(),
                "schema_version.applied_at".to_string(),
                "receipt_envelopes.receipt_id/projection_json/issued_at/stored_at".to_string(),
            ],
            signing_key_id: RECEIPT_SIGNING_KEY_ID.to_string(),
        },
        &signing,
    );
    let receipt_bytes = borsh::to_vec(&receipt)
        .map_err(|e| MigrationError::Corrupt(format!("borsh encode receipt: {e}")))?;
    log.append(records::KIND_MIGRATION_RECEIPT, &receipt_bytes)
        .map_err(|e| MigrationError::Strata(e.to_string()))?;
    log.seal()
        .map_err(|e| MigrationError::Strata(e.to_string()))?;

    let verify_passed = verify_migrated(&log, outcome.anchor)?;

    Ok(MigrationReport {
        nodes: outcome.nodes,
        edges: outcome.edges,
        fsrs_events: outcome.fsrs_events,
        intentions_carried: 0,
        skipped_tables: skipped_tables_for(&snapshot),
        verify_passed,
        dropped_vectors: snapshot.dropped_vectors,
        fsrs_states: outcome.fsrs_states,
        skipped_dangling_edges: outcome.skipped_dangling_edges,
        skipped_dangling_cards: outcome.skipped_dangling_cards,
        envelope_head: snapshot.envelope_head.unwrap_or_else(String::new),
        source_blake3: source_blake3.to_string(),
        receipt_digest: Some(
            blake3::Hash::from_bytes(receipt.checksum)
                .to_hex()
                .to_string(),
        ),
        receipt_verified: receipt.verify_checksum() && receipt.verify_signature(),
        idempotent_reuse: false,
        duration: started.elapsed(),
    })
}

struct Writer<'a> {
    log: &'a StrataLog,
    batch: Vec<(u8, Vec<u8>)>,
    next: u64,
    appended: u64,
    last_frame_seq: u64,
}

impl<'a> Writer<'a> {
    fn new(log: &'a StrataLog) -> Self {
        Self {
            log,
            batch: Vec::new(),
            next: log.head().next_seq,
            appended: 0,
            last_frame_seq: 0,
        }
    }

    fn next_seq(&self) -> u64 {
        self.next
    }

    fn push(
        &mut self,
        kind: u8,
        payload: Result<Vec<u8>, borsh::io::Error>,
    ) -> Result<(), MigrationError> {
        let payload = payload
            .map_err(|e| MigrationError::Corrupt(format!("borsh encode kind {kind:#04x}: {e}")))?;
        if self.batch.len() >= BATCH_FRAMES {
            self.flush()?;
        }
        self.batch.push((kind, payload));
        self.last_frame_seq = self.next;
        self.next += 1;
        self.appended += 1;
        Ok(())
    }

    fn flush(&mut self) -> Result<(), MigrationError> {
        if self.batch.is_empty() {
            return Ok(());
        }
        let expected_base = self.next - self.batch.len() as u64;
        let acks = self
            .log
            .append_batch(std::mem::take(&mut self.batch))
            .map_err(|e| MigrationError::Strata(e.to_string()))?;
        for (offset, ack) in acks.iter().enumerate() {
            let expected = expected_base + offset as u64;
            if ack.seq != expected {
                return Err(MigrationError::Strata(format!(
                    "append ack mismatch: frame {expected} acked at seq {}",
                    ack.seq
                )));
            }
        }
        Ok(())
    }
}

fn verify_migrated(log: &StrataLog, anchor: [u8; 32]) -> Result<bool, MigrationError> {
    log.verify_log()
        .map_err(|e| MigrationError::Strata(format!("log verification failed: {e}")))?;
    let snapshot = read_snapshot(log)?;
    let events = snapshot
        .reviews
        .iter()
        .map(|event| {
            let bytes = borsh::to_vec(event)
                .map_err(|e| MigrationError::Corrupt(format!("re-encode review event: {e}")))?;
            Ok((event.event_seq, blake3::hash(&bytes).into(), *event))
        })
        .collect::<Result<Vec<_>, MigrationError>>()?;
    verify_with_head(&snapshot.checkpoints, Some(anchor), events.into_iter())
        .map_err(|e| MigrationError::Strata(format!("replay verification failed: {e}")))?;
    Ok(true)
}
