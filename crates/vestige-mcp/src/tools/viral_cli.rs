//! Viral CLI commands (`bench-proof`, `demo`, `diff-mind`, `vaccine`, `replay`).

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;
use std::process::Command;
use std::time::Instant;

use chrono::{Duration, Utc};
use serde::Serialize;
use strata::kernel::canonical::from_q32_32;
use strata::kernel::checkpoint::{Checkpoint, checkpoint_hash, state_root};
use strata::kernel::event::ReviewEvent;
use strata::kernel::fsrs::{ALGO_V1, ALGO_V2, ALGO_V3, ALGO_V4, FsrsFold, is_known_algo_version};
use strata::kernel::kernel::Kernel;
use strata::kernel::state::State;
use vestige_core::fsrs::{
    Rating, initial_state_fsrs7, next_interval_fsrs7, next_state_fsrs7, retrievability_fsrs7,
};
use vestige_core::retrieval::{Params, Query, RankRequest, Session, Turn, rank};
use vestige_core::{IngestInput, Storage};

#[path = "viral_cli/bench.rs"]
mod bench;
#[path = "viral_cli/vaccine_replay.rs"]
mod vaccine_replay;
pub use bench::*;
pub use vaccine_replay::*;

pub fn run_demo() -> DemoReport {
    const FIX_EXCERPT: &str = "Root cause confirmed: switched the Redis session TTL to 900 seconds with jittered refresh; checkout timeouts dropped to zero.";
    let t0 = Instant::now();
    let ranked = rank(&RankRequest {
        sessions: vec![
            mk_session(
                "day1_incident",
                "2026-07-01",
                1,
                vec![mk_turn(
                    "m_initial",
                    "user",
                    "We initially set the Redis session TTL to 60 seconds, which caused checkout timeouts under spike load.",
                )],
            ),
            mk_session(
                "day3_fix",
                "2026-07-03",
                2,
                vec![mk_turn("m_verified_fix", "user", FIX_EXCERPT)],
            ),
        ],
        queries: vec![Query {
            text: "What is the configured Redis session TTL?".into(),
            date: String::new(),
        }],
        top_k: 5,
        params: Params::default(),
    });
    let retrieval_latency_us = t0.elapsed().as_micros();
    let winner_id = ranked
        .results
        .first()
        .and_then(|r| r.turns.first())
        .map_or_default(|t| t.id.clone());
    let winner_excerpt = if winner_id == "m_verified_fix" {
        FIX_EXCERPT.to_string()
    } else {
        winner_id.clone()
    };

    let fs7_1 = next_state_fsrs7(initial_state_fsrs7(Rating::Good), 3.0, Rating::Easy);
    let (strata_state_root, checkpoint_hash) =
        if let Ok(k) = Kernel::<ReviewEvent>::for_version(ALGO_V4) {
            let mut state = State::default();
            k.apply(
                &mut state,
                &ReviewEvent {
                    card_id: 101,
                    rating: 3,
                    event_seq: 1,
                },
            );
            k.apply(
                &mut state,
                &ReviewEvent {
                    card_id: 101,
                    rating: 4,
                    event_seq: 4,
                },
            );
            let genesis = Checkpoint::genesis(ALGO_V4);
            let sealed = Checkpoint::seal(ALGO_V4, 4, checkpoint_hash(&genesis), &state);
            (
                blake3::Hash::from_bytes(sealed.state_root)
                    .to_hex()
                    .to_string(),
                blake3::Hash::from_bytes(sealed.hash()).to_hex().to_string(),
            )
        } else {
            (String::new(), String::new())
        };

    DemoReport {
        winner_turn_id: winner_id,
        winner_excerpt,
        retrieval_latency_us,
        fsrs7_s_long_days: fs7_1.s_long,
        fsrs7_s_short_days: fs7_1.s_short,
        fsrs7_r_day1: retrievability_fsrs7(fs7_1, 1.0),
        fsrs7_r_day7: retrievability_fsrs7(fs7_1, 7.0),
        fsrs7_r_day30: retrievability_fsrs7(fs7_1, 30.0),
        fsrs7_next_review_days: next_interval_fsrs7(fs7_1, 0.90),
        strata_state_root,
        checkpoint_hash,
    }
}

pub fn render_demo_ascii(d: &DemoReport) -> String {
    format!(
        "=== VESTIGE LIVE DEMO (0 vectors, 0 LLM calls, $0.00 cost) ===\n\n\
         1. Bi-Temporal Supersession Retrieval ({} us):\n\
            Query:  \"What is the configured Redis session TTL?\"\n\
            Rank 1: [{}] {}\n\n\
         2. FSRS-7 (ALGO_V4) Dual-Stability Memory Curve:\n\
            S_long = {:.2}d | S_short = {:.2}d | Next 90% review = {:.1}d\n\
            Retention: Day 1 = {:.1}% | Day 7 = {:.1}% | Day 30 = {:.1}%\n\n\
         3. Strata Cryptographic Proof (BLAKE3):\n\
            State Root:      {}\n\
            Checkpoint Hash: {}\n",
        d.retrieval_latency_us,
        d.winner_turn_id,
        d.winner_excerpt,
        d.fsrs7_s_long_days,
        d.fsrs7_s_short_days,
        d.fsrs7_next_review_days,
        d.fsrs7_r_day1 * 100.0,
        d.fsrs7_r_day7 * 100.0,
        d.fsrs7_r_day30 * 100.0,
        d.strata_state_root,
        d.checkpoint_hash,
    )
}

#[derive(Debug, Clone, Serialize)]
pub struct MindDiffItem {
    pub id: String,
    pub node_type: String,
    pub retention_pct: f64,
    pub stability_days: f64,
    pub excerpt: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct DiffMindReport {
    pub since_days: i64,
    pub total_memories: usize,
    pub added_count: usize,
    pub fading_count: usize,
    pub strongest_count: usize,
    pub added: Vec<MindDiffItem>,
    pub fading: Vec<MindDiffItem>,
    pub strongest: Vec<MindDiffItem>,
}

pub fn run_diff_mind(storage: &Storage, since_days: i64) -> Result<DiffMindReport, String> {
    let nodes = storage
        .get_all_nodes(2000, 0)
        .map_err(|e| format!("failed to read memories: {e}"))?;
    let cutoff = Utc::now() - Duration::days(since_days.max(1));
    let mut added = Vec::new();
    let mut fading = Vec::new();
    let mut strongest = Vec::new();

    for n in &nodes {
        let item = MindDiffItem {
            id: n.id.clone(),
            node_type: n.node_type.clone(),
            retention_pct: (n.retention_strength * 100.0).clamp(0.0, 100.0),
            stability_days: n.stability,
            excerpt: n.content.replace('\n', " ").chars().take(88).collect(),
        };
        if n.created_at >= cutoff {
            added.push(item.clone());
        }
        if n.retention_strength < 0.60 {
            fading.push(item);
        } else {
            strongest.push(item);
        }
    }

    added.sort_by(|a, b| b.stability_days.total_cmp(&a.stability_days));
    fading.sort_by(|a, b| a.retention_pct.total_cmp(&b.retention_pct));
    strongest.sort_by(|a, b| b.stability_days.total_cmp(&a.stability_days));

    let (added_count, fading_count, strongest_count) = (added.len(), fading.len(), strongest.len());
    added.truncate(12);
    fading.truncate(10);
    strongest.truncate(10);

    Ok(DiffMindReport {
        since_days,
        total_memories: nodes.len(),
        added_count,
        fading_count,
        strongest_count,
        added,
        fading,
        strongest,
    })
}

pub fn render_diff_mind_text(r: &DiffMindReport, markdown: bool) -> String {
    let mut out = if markdown {
        format!(
            "## Vestige Cognitive Diff (last {}d | {} total memories)\n\n",
            r.since_days, r.total_memories
        )
    } else {
        format!(
            "=== VESTIGE DIFF-MIND (last {}d | {} total memories) ===\n",
            r.since_days, r.total_memories
        )
    };
    let _ = writeln!(
        out,
        "+ Newly Anchored: {} | Strong Core: {} | Fading (<60%): {}\n",
        r.added_count, r.strongest_count, r.fading_count
    );
    if !r.added.is_empty() {
        out.push_str("--- Newly Anchored (+) ---\n");
        for it in &r.added {
            let _ = writeln!(
                out,
                "  + [{}] ({}, {:.0}% ret) {}",
                it.id, it.node_type, it.retention_pct, it.excerpt
            );
        }
        out.push('\n');
    }
    if !r.fading.is_empty() {
        out.push_str("--- Fading Memories Due For Review (-) ---\n");
        for it in &r.fading {
            let _ = writeln!(
                out,
                "  - [{}] ({:.0}% ret, S={:.1}d) {}",
                it.id, it.retention_pct, it.stability_days, it.excerpt
            );
        }
        out.push('\n');
    }
    if !r.strongest.is_empty() {
        out.push_str("--- Strongest Load-Bearing Invariants (^) ---\n");
        for it in &r.strongest {
            let _ = writeln!(
                out,
                "  ^ [{}] (S={:.1}d, {:.0}% ret) {}",
                it.id, it.stability_days, it.retention_pct, it.excerpt
            );
        }
    }
    out
}

#[derive(Debug, Clone, Serialize)]
pub struct VaccineAntibody {
    pub file: String,
    pub bug_commits: usize,
    pub revert_commits: usize,
    pub rule: String,
    pub sample_subject: String,
    pub anchored_memory_id: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct VaccineReport {
    pub repo: String,
    pub commits_scanned: usize,
    pub injected: bool,
    pub antibodies: Vec<VaccineAntibody>,
}
