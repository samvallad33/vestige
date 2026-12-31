//! Lock-guarded staging directory management, idempotency matching, and atomic publish.

use std::collections::HashSet;
use std::path::Path;
use std::time::{Duration, Instant};

use strata::StrataLog;
use vestige_core::storage::PortableArchive;

use super::extract::extract_carryover;
use super::fsrs_fit::planned_fsrs_states;
use super::replay::{finish, migrate_snapshot_into};
use super::{
    BeforePublish, CODE_ANCHORS_TABLE, CarryOverHook, Carryover, INTENTIONS_TABLE, MigrationError,
    MigrationReport, STAGING_SUFFIX, records, source,
};

const MAPPED_TABLES: &[&str] = &[
    "knowledge_nodes",
    "memory_connections",
    "fsrs_cards",
    "sync_tombstones",
    "deletion_tombstones",
];

pub(super) struct Hooks {
    pub(super) before_import: Option<BeforePublish>,
    pub(super) before_publish: Option<BeforePublish>,
    pub(super) carry_over: Option<CarryOverHook>,
}

const STAGING_LOCK_POLL: Duration = Duration::from_millis(20);

fn staging_path(dest: &Path) -> std::path::PathBuf {
    let name = dest
        .file_name()
        .unwrap_or_else(|| std::ffi::OsStr::new("strata"));
    let mut staging_name = name.to_os_string();
    staging_name.push(STAGING_SUFFIX);
    dest.with_file_name(staging_name)
}

fn staging_lock_path(staging: &Path) -> std::path::PathBuf {
    let name = staging
        .file_name()
        .unwrap_or_else(|| std::ffi::OsStr::new("strata-staging"));
    let mut lock_name = std::ffi::OsString::from(".");
    lock_name.push(name);
    lock_name.push(".lock");
    staging.with_file_name(lock_name)
}

fn destination_occupied(dir: &Path) -> Result<bool, MigrationError> {
    if !dir.exists() {
        return Ok(false);
    }
    if !dir.is_dir() {
        return Ok(true);
    }
    for entry in std::fs::read_dir(dir)? {
        if !entry?.file_name().to_string_lossy().starts_with('.') {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Read a `MIGRATION_RECEIPT` for `source_blake3` without opening the log.
fn receipt_matching(dir: &Path, source_blake3: &str) -> Option<records::MigrationReceipt> {
    use borsh::BorshDeserialize;

    if !dir.is_dir() {
        return None;
    }
    let key_path = dir
        .parent()
        .map(|p| p.join(records::RECEIPT_KEY_FILE))
        .filter(|p| p.exists())
        .unwrap_or_else(|| dir.join(records::RECEIPT_KEY_FILE));
    let pinned_receipt_vk = if key_path.exists() {
        let seed: [u8; 32] = std::fs::read(&key_path).ok()?.try_into().ok()?; // SILENT-OK: None fails closed with DestinationNotEmpty
        Some(
            ed25519_dalek::SigningKey::from_bytes(&seed)
                .verifying_key()
                .to_bytes(),
        )
    } else {
        None
    };
    let mut segs: Vec<_> = std::fs::read_dir(dir)
        .ok()? // SILENT-OK: None fails closed with DestinationNotEmpty
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "seg"))
        .collect();
    segs.sort();
    for path in segs {
        let bytes = std::fs::read(&path).ok()?; // SILENT-OK: None fails closed with DestinationNotEmpty
        let mut cursor = bytes.as_slice();
        let header = strata::SegmentHeader::deserialize_reader(&mut cursor).ok()?; // SILENT-OK: None fails closed with DestinationNotEmpty
        let mut expected_prev_frame = strata::header_hash(&header);
        while !cursor.is_empty() {
            if (cursor.len() == strata::TRAILER_WIRE_SIZE
                && cursor.starts_with(&strata::TRAILER_MAGIC))
                || cursor.len() == strata::TRAILER_WIRE_SIZE - strata::TRAILER_MAGIC.len()
            {
                break;
            }
            let frame = strata::Frame::deserialize_reader(&mut cursor).ok()?; // SILENT-OK: None fails closed with DestinationNotEmpty
            if frame.payload_blake3 != strata::payload_blake3(frame.kind, &frame.payload)
                || frame.prev_frame_hash != expected_prev_frame
            {
                return None;
            }
            expected_prev_frame = strata::frame_hash(&frame);
            if frame.kind == records::KIND_MIGRATION_RECEIPT
                && let Ok(receipt) = records::decode_receipt(&frame.payload)
                && receipt.body.source_blake3_before == source_blake3
                && receipt.body.source_blake3_after == source_blake3
                && receipt.verify_checksum()
                && receipt.verify_signature()
                && pinned_receipt_vk.is_none_or(|vk| vk == receipt.verifying_key)
            {
                return Some(receipt);
            }
        }
    }
    None
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal staging coordinator threads caller-prepared migration state, lock, and hooks"
)]
pub(super) fn stage_import(
    dest: &Path,
    seed: Option<[u8; 32]>,
    source_blake3: &str,
    allow_idempotent: bool,
    snapshot: source::SourceSnapshot,
    started: Instant,
    files: Option<&source::SourceFiles>,
    hooks: Hooks,
) -> Result<MigrationReport, MigrationError> {
    let staging = staging_path(dest);
    if let Some(parent) = staging.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let lock_path = staging_lock_path(&staging);
    loop {
        if destination_occupied(dest)? {
            if allow_idempotent && let Some(receipt) = receipt_matching(dest, source_blake3) {
                return unwritten_report(&snapshot, source_blake3, Some(&receipt), started);
            }
            return Err(MigrationError::DestinationNotEmpty {
                path: dest.display().to_string(),
            });
        }
        let Some(lock) = try_staging_lock(&lock_path)? else {
            std::thread::sleep(STAGING_LOCK_POLL);
            continue;
        };
        if destination_occupied(dest)? {
            drop(lock);
            continue;
        }
        if staging.exists() {
            std::fs::remove_dir_all(&staging)?;
        }
        std::fs::create_dir(&staging)?;
        let res = run_staged_import(
            &staging,
            dest,
            seed,
            source_blake3,
            snapshot,
            started,
            files,
            hooks,
        );
        if res.is_err() {
            let _ = std::fs::remove_dir_all(&staging); // SILENT-OK: best-effort staging cleanup before returning original error
        }
        drop(lock);
        return res;
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal lock-guarded importer threads staging paths, seed, snapshot, and hooks"
)]
fn run_staged_import(
    staging: &Path,
    dest: &Path,
    seed: Option<[u8; 32]>,
    source_blake3: &str,
    snapshot: source::SourceSnapshot,
    started: Instant,
    files: Option<&source::SourceFiles>,
    hooks: Hooks,
) -> Result<MigrationReport, MigrationError> {
    let Hooks {
        before_import,
        before_publish,
        carry_over,
    } = hooks;
    let carryover = if carry_over.is_some() {
        extract_carryover(&snapshot.archive)?
    } else {
        Carryover::default()
    };
    if let Some(hook) = before_import {
        hook(staging).map_err(MigrationError::Strata)?;
    }
    let log = open_log(staging, seed)?;
    let outcome = migrate_snapshot_into(&snapshot, &log, source_blake3)?;

    #[cfg(debug_assertions)]
    if std::env::var_os("STRATA_MIGRATE_SIGKILL_WINDOW").is_some() {
        std::thread::sleep(Duration::from_secs(60));
    }

    let sealed_hash = if let Some(files) = files {
        let blake3_after = files.blake3_hex()?;
        if source_blake3 != blake3_after {
            return Err(MigrationError::SourceTampered {
                before: source_blake3.to_string(),
                after: blake3_after,
            });
        }
        blake3_after
    } else {
        source_blake3.to_string()
    };

    let mut report = finish(log, staging, &outcome, snapshot, &sealed_hash, started)?;
    if !report.verify_passed {
        return Err(MigrationError::Strata("replay verification failed".into()));
    }
    if let Some(hook) = before_publish {
        hook(staging).map_err(MigrationError::Strata)?;
    }
    if let Some(hook) = carry_over {
        let expected = carryover.intentions.len() as u64;
        let carried = hook(staging, &carryover).map_err(MigrationError::Strata)?;
        if carried != expected {
            return Err(MigrationError::Strata(format!(
                "carry-over admitted {carried} of {expected} intentions"
            )));
        }
        report.intentions_carried = carried;
        report
            .skipped_tables
            .retain(|t| t != INTENTIONS_TABLE && t != CODE_ANCHORS_TABLE);
    }
    publish(staging, dest)?;
    Ok(report)
}

fn try_staging_lock(path: &Path) -> Result<Option<std::fs::File>, MigrationError> {
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)?;
    match file.try_lock() {
        Ok(()) => Ok(Some(file)),
        Err(std::fs::TryLockError::WouldBlock) => Ok(None),
        Err(std::fs::TryLockError::Error(err)) => Err(err.into()),
    }
}

fn rename_with_windows_retry(src: &Path, dst: &Path) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        let mut delay_ms = 2u64;
        for attempt in 0..24u8 {
            match std::fs::rename(src, dst) {
                Ok(()) => return Ok(()),
                Err(err)
                    if attempt < 23
                        && (err.kind() == std::io::ErrorKind::PermissionDenied
                            || matches!(err.raw_os_error(), Some(5 | 32 | 33))) =>
                {
                    std::thread::sleep(Duration::from_millis(delay_ms));
                    delay_ms = (delay_ms * 2).min(50);
                }
                Err(err) => return Err(err),
            }
        }
    }
    std::fs::rename(src, dst)
}

#[cfg_attr(
    not(unix),
    allow(
        clippy::unnecessary_wraps,
        reason = "Unix implementation propagates directory sync_all I/O errors"
    )
)]
fn sync_parent_dir(path: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    if let Some(parent) = path.parent() {
        let dir = std::fs::File::open(parent)?;
        dir.sync_all()?;
    }
    #[cfg(not(unix))]
    let _ = path; // SILENT-OK: parent directory sync_all is Unix-only; Windows uses rename semantics
    Ok(())
}

fn copy_path_recursive(src: &Path, dst: &Path) -> std::io::Result<()> {
    let meta = std::fs::symlink_metadata(src)?;
    if meta.is_dir() {
        std::fs::create_dir_all(dst)?;
        for entry in std::fs::read_dir(src)? {
            let entry = entry?;
            copy_path_recursive(&entry.path(), &dst.join(entry.file_name()))?;
        }
        Ok(())
    } else if meta.is_file() {
        std::fs::copy(src, dst)?;
        Ok(())
    } else {
        Ok(())
    }
}

fn publish(staging: &Path, dest: &Path) -> Result<(), MigrationError> {
    if dest.exists() {
        let bak = dest.with_extension(format!("bak.{}", std::process::id()));
        if bak.exists() {
            std::fs::remove_dir_all(&bak)?;
        }
        rename_with_windows_retry(dest, &bak)?;
        // Copy dotfiles from bak into staging so bak remains intact until dest swap succeeds.
        let copy_res: std::io::Result<()> = (|| {
            for entry in std::fs::read_dir(&bak)? {
                let entry = entry?;
                let name = entry.file_name();
                if name.to_string_lossy().starts_with('.') {
                    copy_path_recursive(&entry.path(), &staging.join(&name))?;
                }
            }
            Ok(())
        })();
        if let Err(err) = copy_res {
            return match rename_with_windows_retry(&bak, dest) {
                Ok(()) => Err(err.into()),
                Err(rb_err) => Err(MigrationError::Io(std::io::Error::other(format!(
                    "{err}; rollback rename failed: {rb_err}"
                )))),
            };
        }
        if let Err(err) = rename_with_windows_retry(staging, dest) {
            return match rename_with_windows_retry(&bak, dest) {
                Ok(()) => Err(err.into()),
                Err(rb_err) => Err(MigrationError::Io(std::io::Error::other(format!(
                    "{err}; rollback rename failed: {rb_err}"
                )))),
            };
        }
        sync_parent_dir(dest)?;
        let _ = std::fs::remove_dir_all(&bak); // SILENT-OK: published destination is already live
        return Ok(());
    }
    rename_with_windows_retry(staging, dest)?;
    sync_parent_dir(dest)?;
    Ok(())
}

pub(super) fn unwritten_report(
    snapshot: &source::SourceSnapshot,
    source_blake3: &str,
    receipt: Option<&records::MigrationReceipt>,
    started: Instant,
) -> Result<MigrationReport, MigrationError> {
    let dangling = dangling_rows(&snapshot.archive)?;
    let fsrs_states = planned_fsrs_states(&snapshot.archive)?;
    Ok(MigrationReport {
        nodes: table_rows(snapshot, "knowledge_nodes"),
        edges: table_rows(snapshot, "memory_connections") - dangling.edges,
        fsrs_events: table_rows(snapshot, "fsrs_cards") - dangling.cards,
        intentions_carried: 0,
        skipped_tables: skipped_tables_for(snapshot),
        verify_passed: true,
        dropped_vectors: snapshot.dropped_vectors,
        fsrs_states,
        skipped_dangling_edges: dangling.edges,
        skipped_dangling_cards: dangling.cards,
        envelope_head: snapshot.envelope_head.clone().unwrap_or_default(),
        source_blake3: receipt.map_or_else(
            || source_blake3.to_string(),
            |r| r.body.source_blake3_before.clone(),
        ),
        receipt_digest: receipt.map(|r| blake3::Hash::from_bytes(r.checksum).to_hex().to_string()),
        receipt_verified: receipt.is_some_and(|r| r.verify_checksum() && r.verify_signature()),
        idempotent_reuse: receipt.is_some(),
        duration: started.elapsed(),
    })
}

fn open_log(strata_dir: &Path, pinned_seed: Option<[u8; 32]>) -> Result<StrataLog, MigrationError> {
    let seed = if let Some(seed) = pinned_seed {
        seed
    } else {
        let mut seed = [0u8; 32];
        getrandom::fill(&mut seed).map_err(|e| {
            MigrationError::Io(std::io::Error::other(format!(
                "no OS entropy for the log signing seed: {e}"
            )))
        })?;
        seed
    };
    StrataLog::open_seeded(strata_dir, seed).map_err(|e| MigrationError::Strata(e.to_string()))
}

#[derive(Default)]
struct DanglingRows {
    edges: u64,
    cards: u64,
}

fn dangling_rows(archive: &PortableArchive) -> Result<DanglingRows, MigrationError> {
    let mut out = DanglingRows::default();
    let mut ids: HashSet<&str> = HashSet::new();
    if let Some(table) = source::table(archive, "knowledge_nodes") {
        for i in 0..table.rows.len() {
            ids.insert(source::Row::new(table, i).text("id")?);
        }
    }
    if let Some(table) = source::table(archive, "memory_connections") {
        for index in 0..table.rows.len() {
            let row = source::Row::new(table, index);
            let src_live = ids.contains(row.text("source_id")?);
            let dst_live = ids.contains(row.text("target_id")?);
            if !(src_live && dst_live) {
                out.edges += 1;
            }
        }
    }
    if let Some(table) = source::table(archive, "fsrs_cards") {
        for index in 0..table.rows.len() {
            let mem_id = source::Row::new(table, index).text("memory_id")?;
            if !ids.contains(mem_id) {
                out.cards += 1;
            }
        }
    }
    Ok(out)
}

fn table_rows(snapshot: &source::SourceSnapshot, table: &str) -> u64 {
    source::table(&snapshot.archive, table).map_or(0, |t| t.rows.len() as u64)
}

pub(super) fn skipped_tables_for(snapshot: &source::SourceSnapshot) -> Vec<String> {
    snapshot
        .all_nonempty_tables
        .iter()
        .filter(|(name, _)| !MAPPED_TABLES.contains(&name.as_str()))
        .map(|(name, _)| name.clone())
        .collect()
}
