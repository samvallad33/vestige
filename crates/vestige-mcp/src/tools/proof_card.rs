//! Screenshot-ready terminal & Markdown proof scorecard (`vestige card`).

use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};

use serde::Serialize;
use serde_json::Value;

use crate::tools::reflex::{self, lease};

#[derive(Debug, Clone, Serialize)]
pub struct ProofCardMetrics {
    pub version: String,
    pub window: String,
    pub firings: u64,
    pub chain_checked: u64,
    pub chain_breaks: u64,
    pub stops_recorded: u64,
    pub resolutions_recorded: u64,
    pub folds: u64,
    pub chars_saved: u64,
    pub chars_told: u64,
    pub duplicates_dropped: u64,
    pub sessions_active: u64,
    pub strata_segments: usize,
    pub strata_bytes: u64,
    pub proof_notes_commits: usize,
    pub lease_active: bool,
    pub lease_halted: bool,
    pub lease_guards_count: usize,
    pub card_digest_blake3: String,
}

fn dir_stats(dir: &Path) -> (usize, u64) {
    let Ok(entries) = fs::read_dir(dir) else {
        return (0, 0);
    };
    entries.flatten().fold((0, 0), |(files, bytes), entry| {
        if let Ok(meta) = entry.metadata()
            && meta.is_file()
        {
            (files + 1, bytes.saturating_add(meta.len()))
        } else {
            (files, bytes)
        }
    })
}

fn count_git_proof_notes(repo: &Path) -> usize {
    if !repo.is_dir() {
        return 0;
    }
    Command::new("git")
        .arg("-C")
        .arg(repo)
        .args(["notes", "--ref=refs/notes/vestige-proof", "list"])
        .stdin(Stdio::null())
        .output()
        .ok()
        .filter(|out| out.status.success())
        .map_or(0, |out| {
            String::from_utf8_lossy(&out.stdout)
                .lines()
                .filter(|l| !l.trim().is_empty())
                .count()
        })
}

fn u64_at(v: &Value, path: &[&str]) -> u64 {
    path.iter()
        .try_fold(v, |cur, seg| cur.get(*seg))
        .and_then(Value::as_u64)
        .unwrap_or(0)
}

pub fn collect_proof_card(data_dir: &Path, repo: Option<&Path>, since: &str) -> ProofCardMetrics {
    let trimmed = since.trim();
    let window = if trimmed.is_empty() { "7d" } else { trimmed }.to_string();
    let rep = reflex::report(data_dir, &window);

    let firings = u64_at(&rep, &["firings"]);
    let chain_checked = u64_at(&rep, &["chain", "checked"]);
    let chain_breaks = u64_at(&rep, &["chain", "breaks"]);
    let stops_recorded =
        u64_at(&rep, &["stopsRecorded"]).max(u64_at(&rep, &["receipts", "stopsRecorded"]));
    let resolutions_recorded = u64_at(&rep, &["resolutionsRecorded"]);
    let folds = u64_at(&rep, &["context", "folds"]);
    let chars_saved = u64_at(&rep, &["context", "charsSaved"]);
    let chars_told = u64_at(&rep, &["charsTold"]);
    let duplicates_dropped = u64_at(&rep, &["context", "duplicates"]);
    let sessions_active = rep
        .get("sessions")
        .and_then(Value::as_array)
        .map_or(0, |a| u64::try_from(a.len()).unwrap_or(u64::MAX));

    let (strata_segments, strata_bytes) = dir_stats(&data_dir.join("log"));
    let proof_notes_commits = repo.map_or(0, count_git_proof_notes);

    let (lease_active, lease_halted, lease_guards_count) = lease::load_lease(data_dir)
        .filter(|l| l.active)
        .map_or((false, false, 0), |l| {
            let guards = l.allowed_paths.len()
                + l.denied_paths.len()
                + l.denied_command_patterns.len()
                + l.mutex_command_patterns.len()
                + usize::from(l.max_tool_calls_per_turn.is_some())
                + usize::from(l.max_identical_failures.is_some());
            (true, l.halted, guards)
        });

    let digest_src = format!(
        "card:v={}:win={window}:firings={firings}:checked={chain_checked}:breaks={chain_breaks}:stops={stops_recorded}:saved={chars_saved}:seg={strata_segments}:notes={proof_notes_commits}",
        env!("CARGO_PKG_VERSION")
    );

    ProofCardMetrics {
        version: env!("CARGO_PKG_VERSION").to_string(),
        window,
        firings,
        chain_checked,
        chain_breaks,
        stops_recorded,
        resolutions_recorded,
        folds,
        chars_saved,
        chars_told,
        duplicates_dropped,
        sessions_active,
        strata_segments,
        strata_bytes,
        proof_notes_commits,
        lease_active,
        lease_halted,
        lease_guards_count,
        card_digest_blake3: blake3::hash(digest_src.as_bytes()).to_hex().to_string(),
    }
}

fn ascii_bar(pct: u64, width: usize) -> String {
    let clamped = usize::try_from(pct.min(100)).unwrap_or(100);
    let filled = (clamped * width + 50) / 100;
    (0..width)
        .map(|i| if i < filled { '█' } else { '░' })
        .collect()
}

fn format_scaled_tenths(bytes: u64, unit_size: u64, suffix: &str) -> String {
    let whole = bytes / unit_size;
    let tenths = ((bytes % unit_size).saturating_mul(10) + unit_size / 2) / unit_size;
    if tenths >= 10 {
        format!("{}.0 {suffix}", whole.saturating_add(1))
    } else {
        format!("{whole}.{tenths} {suffix}")
    }
}

fn format_bytes(bytes: u64) -> String {
    if bytes >= 1024 * 1024 {
        format_scaled_tenths(bytes, 1024 * 1024, "MB")
    } else if bytes >= 1024 {
        format_scaled_tenths(bytes, 1024, "KB")
    } else {
        format!("{bytes} B")
    }
}

fn fold_efficiency_pct(saved: u64, told: u64) -> u64 {
    saved
        .saturating_mul(100)
        .checked_div(saved.saturating_add(told))
        .unwrap_or(0)
}

fn pad_row(content: &str) -> String {
    const INNER: usize = 68;
    let trimmed = if content.chars().count() > INNER {
        format!("{}…", content.chars().take(INNER - 1).collect::<String>())
    } else {
        content.to_string()
    };
    let pad = INNER.saturating_sub(trimmed.chars().count());
    format!("│ {trimmed}{} │", " ".repeat(pad))
}

pub fn render_proof_card_ascii(m: &ProofCardMetrics) -> String {
    let bar = "─".repeat(70);
    let (top, mid, bot) = (format!("┌{bar}┐"), format!("├{bar}┤"), format!("└{bar}┘"));
    let chain_status = if m.chain_breaks == 0 {
        format!("VERIFIED ({} links, 0 breaks)", m.chain_checked)
    } else {
        format!(
            "ALERT ({} breaks / {} links)",
            m.chain_breaks, m.chain_checked
        )
    };
    let fold_pct = fold_efficiency_pct(m.chars_saved, m.chars_told);
    let lease_label = if m.lease_halted {
        "HALTED (emergency brake engaged)".to_string()
    } else if m.lease_active {
        format!("ARMED ({} active drift guards)", m.lease_guards_count)
    } else {
        "STANDBY (`vestige lease set` to arm)".to_string()
    };
    [
        top,
        pad_row(&format!(
            "VESTIGE v{} · CAUSAL PROOF SCORECARD ({}) · ZERO-CLOUD RUST",
            m.version, m.window
        )),
        mid.clone(),
        pad_row(&format!("Strata Chain   : {chain_status}")),
        pad_row(&format!(
            "Strata Log     : {} segments · {} on local disk",
            m.strata_segments,
            format_bytes(m.strata_bytes)
        )),
        pad_row(&format!(
            "Reflex Hooks   : {} firings across {} session(s)",
            m.firings, m.sessions_active
        )),
        pad_row(&format!(
            "Operator Stops : {} caught · {} closed with receipts",
            m.stops_recorded, m.resolutions_recorded
        )),
        pad_row(&format!(
            "Context Saved  : {} (~{} tok) · {} folds · {} dupes cut",
            format_bytes(m.chars_saved),
            m.chars_saved / 4,
            m.folds,
            m.duplicates_dropped
        )),
        pad_row(&format!(
            "Fold Bar       : [{}] {fold_pct:>3}% kept out",
            ascii_bar(fold_pct, 20)
        )),
        pad_row(&format!(
            "Git Proof Notes: {} signed commits (`refs/notes/vestige-proof`)",
            m.proof_notes_commits
        )),
        pad_row(&format!("Execution Lease: {lease_label}")),
        mid,
        pad_row(&format!(
            "BLAKE3 Digest  : {} · $0.00 cloud · 0 LLMs · 0 vectors",
            m.card_digest_blake3
                .get(..12)
                .unwrap_or(&m.card_digest_blake3)
        )),
        bot,
    ]
    .join("\n")
}

pub fn render_proof_card_markdown(m: &ProofCardMetrics) -> String {
    let fold_pct = fold_efficiency_pct(m.chars_saved, m.chars_told);
    let chain = if m.chain_breaks == 0 {
        format!("🟢 VERIFIED (`{}` links, `0` breaks)", m.chain_checked)
    } else {
        format!(
            "🔴 `{}` breaks across `{}` links",
            m.chain_breaks, m.chain_checked
        )
    };
    let lease = if m.lease_halted {
        "🛑 HALTED".to_string()
    } else if m.lease_active {
        format!("🛡️ ARMED (`{}` drift guards)", m.lease_guards_count)
    } else {
        "⚪ STANDBY".to_string()
    };
    format!(
        "## ⚡ Vestige v{} — Causal Proof Scorecard (`{}`)\n\n\
| Metric | Verified Value |\n\
| :--- | :--- |\n\
| **Strata Hash Chain** | {chain} |\n\
| **Local Strata Store** | `{}` segments · `{}` |\n\
| **Reflex Hook Firings** | `{}` firings across `{}` session(s) |\n\
| **Operator Stops Caught** | `{}` caught · `{}` closed with receipts |\n\
| **Context Folded Out** | `{}` (~`{}` tokens, `{fold_pct}%` `[{}]`, `{}` folds) |\n\
| **Git Proof Commits** | `{}` (`refs/notes/vestige-proof`) |\n\
| **Execution Lease** | {lease} |\n\
| **BLAKE3 Card Digest** | `{}` |\n\n\
*100% local Rust · Zero vectors · Zero LLMs · Zero telemetry · \\$0.00 cloud cost.*\n",
        m.version,
        m.window,
        m.strata_segments,
        format_bytes(m.strata_bytes),
        m.firings,
        m.sessions_active,
        m.stops_recorded,
        m.resolutions_recorded,
        format_bytes(m.chars_saved),
        m.chars_saved / 4,
        ascii_bar(fold_pct, 12),
        m.folds,
        m.proof_notes_commits,
        m.card_digest_blake3
            .get(..24)
            .unwrap_or(&m.card_digest_blake3),
    )
}
