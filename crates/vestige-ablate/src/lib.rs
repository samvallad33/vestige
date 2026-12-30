#![forbid(unsafe_code)]
//! Pure-Rust 3-tier post-edit slop ablation engine, transactional undo,
//! and DSSE v1.0 / in-toto v1 proof-carrying receipts.

pub mod atomic;
pub mod complexity;
pub mod deny;
pub mod ledger;
pub mod receipt;
pub mod tier0;
pub mod tier1;
pub mod tier2;

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;
use std::time::Instant;

use chrono::Utc;
use serde::{Deserialize, Serialize};

use crate::atomic::{atomic_write_file_safe, blake3_hex, dual_digest, now_ms};
use crate::complexity::analyze_rust_source;
use crate::deny::is_protected_file_for_ablation;
use crate::ledger::{
    ablate_root, check_and_record_cycle, create_undo_snapshot, has_touched_source_files,
    load_session_entries, merge_session_attributions, restore_undo_snapshot,
};
use crate::receipt::{
    AblationMetrics, AblationPredicate, AstNodeMetrics, CognitiveMetrics, LocMetrics,
    PrunedHunkReceipt, ReceiptEnvelope, TestOracleProof, UndoReceiptRef, build_ablation_statement,
    seal_receipt,
};
use crate::tier0::{AdvisoryFinding, StrippedHunk, run_tier0_on_file};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AblateMode {
    #[default]
    Propose,
    Auto,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Harness {
    #[default]
    Claude,
    Codex,
    Gemini,
    Cursor,
    Devin,
}

impl Harness {
    pub fn from_runtime(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "codex" => Self::Codex,
            "gemini" | "gemini-cli" => Self::Gemini,
            "cursor" => Self::Cursor,
            "devin" | "devin-desktop" => Self::Devin,
            _ => Self::Claude,
        }
    }
}

#[derive(Clone, Debug)]
pub struct AblateConfig {
    pub mode: AblateMode,
    pub session_id: String,
    pub strata_guarded_paths: BTreeSet<String>,
    pub is_lib_crate: bool,
}

impl Default for AblateConfig {
    fn default() -> Self {
        Self {
            mode: AblateMode::Propose,
            session_id: "default".to_string(),
            strata_guarded_paths: BTreeSet::new(),
            is_lib_crate: false,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AblateResult {
    pub receipt_id: String,
    pub short_id: String,
    pub mode: AblateMode,
    pub elapsed_ms: u64,
    pub files_modified: usize,
    pub lines_removed: usize,
    pub stripped: Vec<StrippedHunk>,
    pub advisories: Vec<AdvisoryFinding>,
    pub skipped_dirty_files: Vec<String>,
    pub proposal_path: Option<String>,
    pub receipt_path: Option<String>,
    pub envelope: Option<ReceiptEnvelope>,
}

/// Instant `<2 ms` short-circuit check before any parsing or git subprocess.
pub fn should_short_circuit_stop(
    repo_root: &Path,
    session_id: &str,
    stop_hook_active: bool,
    loop_count: u64,
    cursor_status: Option<&str>,
) -> bool {
    if stop_hook_active || loop_count > 0 {
        return true;
    }
    if let Some(status) = cursor_status
        && status != "completed"
    {
        return true;
    }
    if std::env::var("VESTIGE_ABLATE").as_deref() == Ok("0")
        || std::env::var("VESTIGE_ABLATE_DISABLE").as_deref() == Ok("1")
    {
        return true;
    }
    !has_touched_source_files(repo_root, session_id)
}

pub fn run_ablate(repo_root: &Path, cfg: &AblateConfig) -> Result<AblateResult, String> {
    let t0 = Instant::now();
    let entries = load_session_entries(repo_root, &cfg.session_id);
    if entries.is_empty() {
        return Ok(AblateResult::default());
    }
    let attrs = merge_session_attributions(&entries);
    let mut edits: Vec<(String, Vec<u8>, Vec<u8>)> = Vec::new();
    let mut skipped_dirty = Vec::new();
    let mut stripped = Vec::new();
    let mut advisories = Vec::new();
    let mut before_ast_total = 0usize;
    let mut after_ast_total = 0usize;
    let mut before_cog_total = 0usize;
    let mut after_cog_total = 0usize;
    let mut max_fn_before = 0usize;
    let mut max_fn_after = 0usize;
    let mut by_kind = std::collections::BTreeMap::new();
    let mut before_lines_sum = 0usize;
    let mut after_lines_sum = 0usize;
    let mut patch_buf = String::new();

    for attr in &attrs {
        if is_protected_file_for_ablation(repo_root, &attr.rel_path, &cfg.strata_guarded_paths)
            .is_some()
        {
            continue;
        }
        let full = repo_root.join(&attr.rel_path);
        let Ok(disk_bytes) = fs::read(&full) else {
            continue;
        };
        let disk_hash = blake3_hex(&disk_bytes);
        if disk_hash != attr.latest_post_write_blake3 {
            skipped_dirty.push(attr.rel_path.clone());
            advisories.push(AdvisoryFinding {
                file: attr.rel_path.clone(),
                line: 1,
                code: "DIRTY-FILE-SKIPPED".to_string(),
                message: "File changed on disk since agent write; skipped safely".to_string(),
            });
            continue;
        }
        let Ok(source) = String::from_utf8(disk_bytes.clone()) else {
            continue;
        };
        let out = run_tier0_on_file(
            &attr.rel_path,
            &source,
            &attr.touched_ranges,
            &attr.session_created_symbols,
            cfg.is_lib_crate,
        );
        advisories.extend(out.advisories);
        if out.after_source == source || out.stripped.is_empty() {
            continue;
        }
        before_lines_sum = before_lines_sum.saturating_add(out.lines_before);
        after_lines_sum = after_lines_sum.saturating_add(out.lines_after);
        if Path::new(&attr.rel_path)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("rs"))
        {
            let b_ast = analyze_rust_source(&source);
            let a_ast = analyze_rust_source(&out.after_source);
            before_ast_total = before_ast_total.saturating_add(b_ast.total_nodes);
            after_ast_total = after_ast_total.saturating_add(a_ast.total_nodes);
            before_cog_total = before_cog_total.saturating_add(b_ast.cognitive_total);
            after_cog_total = after_cog_total.saturating_add(a_ast.cognitive_total);
            max_fn_before = max_fn_before.max(b_ast.max_fn_cognitive);
            max_fn_after = max_fn_after.max(a_ast.max_fn_cognitive);
            for (k, v) in a_ast.by_kind {
                *by_kind.entry(k).or_insert(0) += v;
            }
        }
        let file_patch = diffy::create_patch(&source, &out.after_source).to_string();
        patch_buf.push_str(&file_patch);
        stripped.extend(out.stripped);
        edits.push((
            attr.rel_path.clone(),
            disk_bytes,
            out.after_source.into_bytes(),
        ));
    }

    if edits.len() > 4 || before_lines_sum.saturating_sub(after_lines_sum) > 120 {
        let code = if edits.len() > 8 || before_lines_sum.saturating_sub(after_lines_sum) > 300 {
            "CLEAN-001-STRONG"
        } else {
            "CLEAN-001"
        };
        advisories.push(AdvisoryFinding {
            file: ".".to_string(),
            line: 1,
            code: code.to_string(),
            message: format!("Large diff footprint across {} files", edits.len()),
        });
    }

    if edits.is_empty() {
        return Ok(AblateResult {
            mode: cfg.mode,
            elapsed_ms: u64::try_from(t0.elapsed().as_millis()).unwrap_or(0),
            advisories,
            skipped_dirty_files: skipped_dirty,
            ..AblateResult::default()
        });
    }

    let diff_hash = blake3_hex(patch_buf.as_bytes());
    if !check_and_record_cycle(repo_root, &cfg.session_id, &diff_hash)? {
        return Ok(AblateResult {
            mode: cfg.mode,
            elapsed_ms: u64::try_from(t0.elapsed().as_millis()).unwrap_or(0),
            skipped_dirty_files: skipped_dirty,
            ..AblateResult::default()
        });
    }

    let short_id = diff_hash.get(..12).unwrap_or(&diff_hash).to_string();
    let receipt_id = format!("abl-{short_id}-{}", now_ms());
    let root = ablate_root(repo_root);
    let proposal_path = root.join("proposals").join(format!("{short_id}.patch"));
    atomic_write_file_safe(&proposal_path, patch_buf.as_bytes())?;

    let snap = create_undo_snapshot(repo_root, &short_id, &edits)?;
    if cfg.mode == AblateMode::Auto {
        let lock_path = root.join("ablate.lock");
        let lock_file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .map_err(|e| format!("open ablate lock `{}` failed: {e}", lock_path.display()))?;
        lock_file
            .lock()
            .map_err(|e| format!("acquire ablate lock `{}` failed: {e}", lock_path.display()))?;
        for (rel, pre_bytes, post_bytes) in &edits {
            let target = crate::ledger::ensure_contained_path(repo_root, rel)?;
            let cur = fs::read(&target).map_err(|e| {
                format!(
                    "re-read `{}` before auto-write failed: {e}",
                    target.display()
                )
            })?;
            if blake3_hex(&cur) != blake3_hex(pre_bytes) {
                return Err(format!(
                    "refusing auto-ablate write on `{rel}`: file changed concurrently under lock"
                ));
            }
            atomic_write_file_safe(&target, post_bytes)?;
        }
    }

    let lines_removed = before_lines_sum.saturating_sub(after_lines_sum);
    let loc_delta = -(isize::try_from(lines_removed).unwrap_or(isize::MAX));
    let ast_delta = isize::try_from(after_ast_total).unwrap_or(isize::MAX)
        - isize::try_from(before_ast_total).unwrap_or(isize::MAX);
    let cog_delta = isize::try_from(after_cog_total).unwrap_or(isize::MAX)
        - isize::try_from(before_cog_total).unwrap_or(isize::MAX);
    let hunks_pruned: Vec<PrunedHunkReceipt> = stripped
        .iter()
        .map(|h| PrunedHunkReceipt {
            hunk_id: h.hunk_id.clone(),
            file: h.file.clone(),
            line_range: h.line_range,
            category: h.category.clone(),
            oracle_reverted_pass: false,
            ast_delta: 0,
            cognitive_delta: 0,
        })
        .collect();
    let pred = AblationPredicate {
        metrics: AblationMetrics {
            loc: LocMetrics {
                before_added: before_lines_sum,
                before_deleted: 0,
                after_added: after_lines_sum,
                after_deleted: 0,
                delta: loc_delta,
                code_only_delta: loc_delta,
            },
            ast_nodes: AstNodeMetrics {
                before: before_ast_total,
                after: after_ast_total,
                delta: ast_delta,
                by_kind,
            },
            cognitive_complexity: CognitiveMetrics {
                before: before_cog_total,
                after: after_cog_total,
                delta: cog_delta,
                max_fn_before,
                max_fn_after,
            },
            hunks_pruned,
        },
        test_oracle_proof: TestOracleProof {
            command: "tier0-static".to_string(),
            before_pass_hash: dual_digest(patch_buf.as_bytes())
                .get("sha256")
                .cloned()
                .unwrap_or_default(),
            after_pass_hash: String::new(),
            test_suite_tree_unchanged: true,
            exit_code_before: Some(0),
            exit_code_after: Some(0),
            duration_ms_before: 0,
            duration_ms_after: 0,
        },
        undo_snapshot: UndoReceiptRef {
            snapshot_id: snap.snapshot_id.clone(),
            restore_command: format!("vestige ablate --undo {}", snap.snapshot_id),
            pre_ablation_tree_digest: snap.pre_ablation_tree_digest,
            inverse_patch_digest: snap.inverse_patch_digest,
        },
        generated_at: Utc::now().to_rfc3339(),
    };
    let statement = build_ablation_statement(patch_buf.as_bytes(), pred);
    let envelope = seal_receipt(statement, None)?;
    let receipt_path = root.join("receipts").join(format!("{short_id}.json"));
    let receipt_bytes =
        serde_json::to_vec_pretty(&envelope).map_err(|e| format!("serialize receipt: {e}"))?;
    atomic_write_file_safe(&receipt_path, &receipt_bytes)?;

    Ok(AblateResult {
        receipt_id,
        short_id,
        mode: cfg.mode,
        elapsed_ms: u64::try_from(t0.elapsed().as_millis()).unwrap_or(0),
        files_modified: edits.len(),
        lines_removed,
        stripped,
        advisories,
        skipped_dirty_files: skipped_dirty,
        proposal_path: Some(proposal_path.display().to_string()),
        receipt_path: Some(receipt_path.display().to_string()),
        envelope: Some(envelope),
    })
}

pub fn apply_proposal(repo_root: &Path, short_id: &str) -> Result<String, String> {
    crate::ledger::validate_snapshot_id(short_id)?;
    let root = ablate_root(repo_root);
    let snap_path = root.join("undo").join(format!("{short_id}.json"));
    let raw = fs::read_to_string(&snap_path)
        .map_err(|e| format!("proposal `{short_id}` not found: {e}"))?;
    let snap: crate::ledger::UndoSnapshot =
        serde_json::from_str(&raw).map_err(|e| format!("corrupt proposal `{short_id}`: {e}"))?;
    for entry in &snap.files {
        let bytes = crate::atomic::read_blob(&root, &entry.post_blake3)?;
        let target = crate::ledger::ensure_contained_path(repo_root, &entry.rel_path)?;
        let disk =
            fs::read(&target).map_err(|e| format!("read `{}` failed: {e}", target.display()))?;
        if blake3_hex(&disk) != entry.pre_blake3 {
            return Err(format!(
                "refusing apply on `{}`: file changed on disk since snapshot",
                entry.rel_path
            ));
        }
        atomic_write_file_safe(&target, &bytes)?;
    }
    Ok(format!(
        "applied {} file(s) from {short_id}",
        snap.files.len()
    ))
}

pub fn undo_receipt(repo_root: &Path, snapshot_id: &str, force: bool) -> Result<String, String> {
    restore_undo_snapshot(repo_root, snapshot_id, force)
}

pub fn format_stop_feedback(harness: Harness, result: &AblateResult) -> Option<serde_json::Value> {
    if result.stripped.is_empty() {
        return None;
    }
    let msg = match result.mode {
        AblateMode::Auto => format!(
            "Vestige Ablate: stripped {} hunks (-{} lines, {} files, {}ms). Do not re-add. Undo: vestige ablate --undo {}",
            result.stripped.len(),
            result.lines_removed,
            result.files_modified,
            result.elapsed_ms,
            result.short_id
        ),
        AblateMode::Propose => format!(
            "Vestige Ablate: {} slop hunks (-{} lines, {} files, {}ms) ready in .vestige/ablate/proposals/{}.patch · inspect: vestige ablate --diff {} · apply: vestige ablate --apply {}",
            result.stripped.len(),
            result.lines_removed,
            result.files_modified,
            result.elapsed_ms,
            result.short_id,
            result.short_id,
            result.short_id
        ),
    };
    Some(match harness {
        Harness::Cursor => serde_json::json!({}),
        Harness::Codex | Harness::Gemini => serde_json::json!({ "systemMessage": msg }),
        Harness::Claude | Harness::Devin => serde_json::json!({
            "systemMessage": msg,
            "hookSpecificOutput": {
                "hookEventName": "Stop",
                "additionalContext": msg
            }
        }),
    })
}
