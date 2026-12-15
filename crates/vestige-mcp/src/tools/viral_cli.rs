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

#[derive(Debug, Clone, Serialize)]
pub struct BenchProofCase {
    pub id: String,
    pub category: String,
    pub passed: bool,
    pub top1_id: String,
    pub expected_id: String,
    pub latency_us: u128,
}

#[derive(Debug, Clone, Serialize)]
pub struct BenchProofReport {
    pub version: String,
    pub passed: usize,
    pub total: usize,
    pub total_latency_ms: f64,
    pub cost_usd: f64,
    pub vectors: usize,
    pub receipt_blake3: String,
    pub cases: Vec<BenchProofCase>,
}

fn mk_turn(id: &str, role: &str, content: &str) -> Turn {
    Turn {
        id: id.to_string(),
        role: role.to_string(),
        content: content.to_string(),
        links: Vec::new(),
        stability: 0.0,
    }
}

fn mk_session(id: &str, date: &str, timestamp: i64, turns: Vec<Turn>) -> Session {
    Session {
        id: id.into(),
        date: date.into(),
        timestamp,
        turns,
    }
}

fn run_rank_case(
    id: &str,
    category: &str,
    expected_id: &str,
    query: &str,
    sessions: Vec<Session>,
) -> BenchProofCase {
    let c_start = Instant::now();
    let res = rank(&RankRequest {
        sessions,
        queries: vec![Query {
            text: query.into(),
            date: String::new(),
        }],
        top_k: 5,
        params: Params::default(),
    });
    let top1 = res
        .results
        .first()
        .and_then(|r| r.turns.first())
        .map_or_default(|t| t.id.clone());
    BenchProofCase {
        id: id.into(),
        category: category.into(),
        passed: top1 == expected_id,
        top1_id: top1,
        expected_id: expected_id.into(),
        latency_us: c_start.elapsed().as_micros(),
    }
}

pub fn run_bench_proof() -> BenchProofReport {
    let t_start = Instant::now();
    let mut cases = vec![
        run_rank_case(
            "supersession_update",
            "Bi-Temporal Supersession",
            "t_new",
            "What time is the database migration scheduled?",
            vec![
                mk_session(
                    "s0",
                    "2026-05-01",
                    1,
                    vec![mk_turn(
                        "t_old",
                        "user",
                        "I initially scheduled the database migration for Tuesday afternoon at 2 PM.",
                    )],
                ),
                mk_session(
                    "s1",
                    "2026-05-03",
                    2,
                    vec![mk_turn(
                        "t_new",
                        "user",
                        "Ops called to reschedule the database migration, and now it is moved to Wednesday at 9 AM.",
                    )],
                ),
            ],
        ),
        run_rank_case(
            "exact_entity_anchor",
            "Exact Entity Anchor",
            "t_gold",
            "For the Starlight renewal, what is the approved discount percentage?",
            vec![
                mk_session(
                    "s0",
                    "2026-06-01",
                    1,
                    vec![
                        mk_turn(
                            "t_noise",
                            "user",
                            "Let us check the general settings before launch.",
                        ),
                        mk_turn(
                            "t_gold",
                            "user",
                            "I configured the Starlight renewal discount cap at 5% after reviewing margins.",
                        ),
                    ],
                ),
                mk_session(
                    "s1",
                    "2026-06-02",
                    2,
                    vec![mk_turn(
                        "t_decoy",
                        "user",
                        "All assets for the quarterly newsletter were approved ahead of schedule.",
                    )],
                ),
            ],
        ),
        run_rank_case(
            "causal_source_snap",
            "Source-Attribution Snap",
            "u_origin",
            "How many weeks are between finishing the transaction management features and the final deployment deadline?",
            vec![mk_session(
                "s0",
                "2026-03-15",
                1,
                vec![
                    mk_turn(
                        "u_origin",
                        "user",
                        "I'm working on two-week sprints and sprint one finishes on March 29 before our final deployment deadline on April 19 for transaction management features, can you help me plan?",
                    ),
                    mk_turn(
                        "a_echo",
                        "assistant",
                        "Certainly! Let us build a comprehensive sprint plan covering March 29, April 19, transaction management features, and the final deployment deadline with thorough weekly milestones.",
                    ),
                ],
            )],
        ),
        run_rank_case(
            "standing_policy_rule",
            "Standing Policy Recall",
            "t_rule",
            "Draft a production deployment checklist for tonight's release.",
            vec![
                mk_session(
                    "s0",
                    "2026-04-01",
                    1,
                    vec![mk_turn(
                        "t_rule",
                        "user",
                        "Always include rollback verification steps whenever I ask you to draft a production deployment checklist.",
                    )],
                ),
                mk_session(
                    "s1",
                    "2026-04-10",
                    2,
                    vec![mk_turn(
                        "t_chatter",
                        "user",
                        "The staging deployment finished quickly today.",
                    )],
                ),
            ],
        ),
    ];

    let c_start = Instant::now();
    if let Ok(k) = Kernel::<ReviewEvent>::for_version(ALGO_V4) {
        let events = [
            ReviewEvent {
                card_id: 1,
                rating: 3,
                event_seq: 1,
            },
            ReviewEvent {
                card_id: 1,
                rating: 4,
                event_seq: 5,
            },
            ReviewEvent {
                card_id: 1,
                rating: 1,
                event_seq: 20,
            },
            ReviewEvent {
                card_id: 1,
                rating: 3,
                event_seq: 23,
            },
        ];
        let (mut s1, mut s2) = (State::default(), State::default());
        for e in &events {
            k.apply(&mut s1, e);
            k.apply(&mut s2, e);
        }
        let (r1, r2) = (state_root(&s1), state_root(&s2));
        let ok = s1.cards.get(&1).is_some_and(|c| {
            let short = s1.short_stability_q.get(&1).copied();
            let ret_now = FsrsFold::retrievability_v4(c, short, 23);
            let ret_30d = FsrsFold::retrievability_v4(c, short, 53);
            r1 == r2 && (ret_now - 1.0).abs() < 1e-12 && ret_30d < ret_now && ret_30d > 0.0
        });
        cases.push(BenchProofCase {
            id: "fsrs7_strata_replay".into(),
            category: "FSRS-7 Bit-Exact Replay".into(),
            passed: ok,
            top1_id: hex_prefix(&r1, 16),
            expected_id: hex_prefix(&r2, 16),
            latency_us: c_start.elapsed().as_micros(),
        });
    } else {
        cases.push(BenchProofCase {
            id: "fsrs7_strata_replay".into(),
            category: "FSRS-7 Bit-Exact Replay".into(),
            passed: false,
            top1_id: "kernel-error".into(),
            expected_id: "ok".into(),
            latency_us: c_start.elapsed().as_micros(),
        });
    }

    let passed = cases.iter().filter(|c| c.passed).count();
    let total = cases.len();
    let total_latency_ms = t_start.elapsed().as_secs_f64() * 1000.0;

    let mut hasher = blake3::Hasher::new();
    hasher.update(b"vestige-bench-proof-v1:");
    for c in &cases {
        hasher.update(c.id.as_bytes());
        hasher.update(if c.passed { b":PASS:" } else { b":FAIL:" });
        hasher.update(c.top1_id.as_bytes());
    }
    BenchProofReport {
        version: env!("CARGO_PKG_VERSION").to_string(),
        passed,
        total,
        total_latency_ms,
        cost_usd: 0.0,
        vectors: 0,
        receipt_blake3: hasher.finalize().to_hex().to_string(),
        cases,
    }
}

pub fn render_bench_proof_ascii(r: &BenchProofReport) -> String {
    const SEP: &str = "+------------------------------------------------------------------+\n";
    let mut out = String::from(SEP);
    let _ = writeln!(
        out,
        "| VESTIGE v{:<8} DETERMINISTIC BENCH-PROOF ({}/{} PASSED)          |",
        r.version, r.passed, r.total
    );
    out.push_str(SEP);
    for c in &r.cases {
        let _ = writeln!(
            out,
            "| [{}] {:<26} top1={:<16} {:>6} us |",
            if c.passed { "PASS" } else { "FAIL" },
            c.category,
            c.top1_id,
            c.latency_us
        );
    }
    out.push_str(SEP);
    let _ = writeln!(
        out,
        "| Latency: {:>6.2} ms | Vectors: {} | LLM Calls: 0 | Cost: $0.00   |",
        r.total_latency_ms, r.vectors
    );
    let _ = writeln!(
        out,
        "| BLAKE3 Receipt: {:<48} |",
        r.receipt_blake3.get(..48).unwrap_or(&r.receipt_blake3)
    );
    out.push_str(SEP);
    out
}

pub fn render_bench_proof_markdown(r: &BenchProofReport) -> String {
    let mut out = format!(
        "## Vestige v{} Bench-Proof ({}/{} Passed)\n\n\
         | Check | Category | Result | Top-1 | Latency |\n\
         | :--- | :--- | :---: | :--- | ---: |\n",
        r.version, r.passed, r.total
    );
    for c in &r.cases {
        let _ = writeln!(
            out,
            "| `{}` | {} | {} | `{}` | {} us |",
            c.id,
            c.category,
            if c.passed { "PASS" } else { "FAIL" },
            c.top1_id,
            c.latency_us
        );
    }
    let _ = writeln!(
        out,
        "\n- Total latency: `{:.2} ms` | Vectors: `0` | LLM calls: `0` | API cost: `$0.00`\n- BLAKE3 receipt: `{}`",
        r.total_latency_ms, r.receipt_blake3
    );
    out
}

#[derive(Debug, Clone, Serialize)]
pub struct DemoReport {
    pub winner_turn_id: String,
    pub winner_excerpt: String,
    pub retrieval_latency_us: u128,
    pub fsrs7_s_long_days: f64,
    pub fsrs7_s_short_days: f64,
    pub fsrs7_r_day1: f64,
    pub fsrs7_r_day7: f64,
    pub fsrs7_r_day30: f64,
    pub fsrs7_next_review_days: f64,
    pub strata_state_root: String,
    pub checkpoint_hash: String,
}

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

pub fn run_vaccine(
    repo: &Path,
    max_commits: usize,
    inject: bool,
    storage: Option<&Storage>,
) -> Result<VaccineReport, String> {
    let limit = max_commits.clamp(10, 2000).to_string();
    let out = Command::new("git")
        .arg("-C")
        .arg(repo)
        .args([
            "log",
            "-n",
            &limit,
            "--name-only",
            "--pretty=format:===COMMIT===%H|%s",
        ])
        .output()
        .map_err(|e| format!("failed to run git log: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "git log failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut commits_scanned = 0usize;
    let mut cur_is_bug = false;
    let mut cur_is_revert = false;
    let mut cur_subject = String::new();
    let mut hotspots: BTreeMap<String, (usize, usize, String)> = BTreeMap::new();

    for raw in stdout.lines() {
        let line = raw.trim();
        if let Some(rest) = line.strip_prefix("===COMMIT===") {
            commits_scanned += 1;
            let subj = rest.split_once('|').map_or("", |(_, s)| s);
            let low = subj.to_ascii_lowercase();
            cur_is_revert = low.starts_with("revert ") || low.contains("revert \"");
            cur_is_bug = cur_is_revert
                || low.starts_with("fix")
                || ["hotfix", "regression", "bugfix", "panic"]
                    .iter()
                    .any(|k| low.contains(k));
            cur_subject = subj.to_string();
        } else if !line.is_empty() && cur_is_bug {
            let entry = hotspots
                .entry(line.to_string())
                .or_insert_with(|| (0, 0, cur_subject.clone()));
            entry.0 += 1;
            if cur_is_revert {
                entry.1 += 1;
            }
        }
    }

    let mut ranked: Vec<(String, usize, usize, String)> = hotspots
        .into_iter()
        .filter(|(_, (bugs, revs, _))| *bugs >= 2 || *revs >= 1)
        .map(|(f, (b, r, s))| (f, b, r, s))
        .collect();
    ranked.sort_by(|a, b| {
        b.2.cmp(&a.2)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.0.cmp(&b.0))
    });
    ranked.truncate(10);

    let antibodies = ranked
        .into_iter()
        .map(|(file, bugs, revs, sample)| {
            let rule = format!(
                "VACCINE GUARD for `{file}` ({bugs} fix commits, {revs} reverts; latest: \"{sample}\"): run targeted tests + `vestige fence --target {file}` before modifying."
            );
            let anchored_memory_id = if inject {
                storage.and_then(|st| {
                    st.ingest(IngestInput {
                        content: rule.clone(),
                        node_type: "correction".to_string(),
                        source: Some(format!("vestige-vaccine:{file}")),
                        tags: vec!["vaccine".to_string(), "guard".to_string()],
                        ..Default::default()
                    })
                    .ok()
                    .map(|n| n.id)
                })
            } else {
                None
            };
            VaccineAntibody {
                file,
                bug_commits: bugs,
                revert_commits: revs,
                rule,
                sample_subject: sample,
                anchored_memory_id,
            }
        })
        .collect();

    Ok(VaccineReport {
        repo: repo.display().to_string(),
        commits_scanned,
        injected: inject && storage.is_some(),
        antibodies,
    })
}

pub fn render_vaccine_text(r: &VaccineReport, markdown: bool) -> String {
    let mut out = if markdown {
        format!(
            "## Vestige Regression Vaccine ({} commits scanned, {} antibodies)\n\n",
            r.commits_scanned,
            r.antibodies.len()
        )
    } else {
        format!(
            "=== VESTIGE VACCINE ({} commits scanned | {} regression antibodies | injected={}) ===\n",
            r.commits_scanned,
            r.antibodies.len(),
            r.injected
        )
    };
    if r.antibodies.is_empty() {
        out.push_str("No repeat regression hotspots found in the scanned commit window.\n");
        return out;
    }
    for a in &r.antibodies {
        let id_tag = a
            .anchored_memory_id
            .as_deref()
            .map_or_default(|id| format!(" [anchored: {id}]"));
        let _ = writeln!(
            out,
            "- `{}` ({} fixes, {} reverts){id_tag}\n  {}",
            a.file, a.bug_commits, a.revert_commits, a.rule
        );
    }
    out
}

#[derive(Debug, Clone, Serialize)]
pub struct ReplayStep {
    pub step: usize,
    pub event_seq: u64,
    pub rating: u8,
    pub s_long_days: f64,
    pub s_short_days: Option<f64>,
    pub difficulty: f64,
    pub state_root: String,
    pub checkpoint_hash: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ReplayComparison {
    pub elapsed_days: u64,
    pub fsrs6_v3_r: f64,
    pub fsrs7_v4_r: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ReplayReport {
    pub algo_version: u32,
    pub algo_label: String,
    pub deterministic_verified: bool,
    pub final_state_root: String,
    pub steps: Vec<ReplayStep>,
    pub fsrs6_vs_fsrs7: Vec<ReplayComparison>,
}

fn algo_name(v: u32) -> &'static str {
    match v {
        ALGO_V1 => "ALGO_V1 (Strata FSRS-v1)",
        ALGO_V2 => "ALGO_V2 (Strata FSRS-v2)",
        ALGO_V3 => "ALGO_V3 (Official FSRS-6 21-param)",
        ALGO_V4 => "ALGO_V4 (Official FSRS-7 34-param Dual-Stability)",
        _ => "UNKNOWN",
    }
}

pub fn run_replay(algo_version: u32, compare: bool) -> Result<ReplayReport, String> {
    if !is_known_algo_version(algo_version) {
        return Err(format!(
            "unknown algorithm version {algo_version} (supported: 1, 2, 3, 4)"
        ));
    }
    let trace = [
        ReviewEvent {
            card_id: 1,
            rating: 3,
            event_seq: 1,
        },
        ReviewEvent {
            card_id: 1,
            rating: 3,
            event_seq: 5,
        },
        ReviewEvent {
            card_id: 1,
            rating: 4,
            event_seq: 16,
        },
        ReviewEvent {
            card_id: 1,
            rating: 1,
            event_seq: 40,
        },
        ReviewEvent {
            card_id: 1,
            rating: 3,
            event_seq: 42,
        },
        ReviewEvent {
            card_id: 1,
            rating: 4,
            event_seq: 56,
        },
    ];
    let kernel = Kernel::<ReviewEvent>::for_version(algo_version)
        .map_err(|e| format!("kernel error: {e}"))?;

    let mut state = State::default();
    let mut prev_cp = Checkpoint::genesis(algo_version);
    let mut steps = Vec::with_capacity(trace.len());
    for (idx, ev) in trace.iter().enumerate() {
        kernel.apply(&mut state, ev);
        let cp = Checkpoint::seal(
            algo_version,
            ev.event_seq,
            checkpoint_hash(&prev_cp),
            &state,
        );
        let card = state.cards.get(&1).ok_or("missing card 1 after replay")?;
        steps.push(ReplayStep {
            step: idx + 1,
            event_seq: ev.event_seq,
            rating: ev.rating,
            s_long_days: from_q32_32(card.stability_q),
            s_short_days: state.short_stability_q.get(&1).map(|&q| from_q32_32(q)),
            difficulty: from_q32_32(card.difficulty_q),
            state_root: hex_prefix(&cp.state_root, 24),
            checkpoint_hash: hex_prefix(&cp.hash(), 24),
        });
        prev_cp = cp;
    }

    let mut state_check = State::default();
    for ev in &trace {
        kernel.apply(&mut state_check, ev);
    }
    let (root1, root2) = (state_root(&state), state_root(&state_check));

    let mut fsrs6_vs_fsrs7 = Vec::new();
    if compare {
        let k3 = Kernel::<ReviewEvent>::for_version(ALGO_V3)
            .map_err(|e| format!("kernel v3 error: {e}"))?;
        let k4 = Kernel::<ReviewEvent>::for_version(ALGO_V4)
            .map_err(|e| format!("kernel v4 error: {e}"))?;
        let (mut s3, mut s4) = (State::default(), State::default());
        for ev in &trace {
            k3.apply(&mut s3, ev);
            k4.apply(&mut s4, ev);
        }
        let c3 = s3.cards.get(&1).ok_or("missing v3 card 1")?;
        let c4 = s4.cards.get(&1).ok_or("missing v4 card 1")?;
        let ss4 = s4.short_stability_q.get(&1).copied();
        for elapsed in [1u64, 3, 7, 14, 30, 90] {
            fsrs6_vs_fsrs7.push(ReplayComparison {
                elapsed_days: elapsed,
                fsrs6_v3_r: FsrsFold::retrievability(c3, c3.last_seq + elapsed, ALGO_V3)
                    .unwrap_or(0.0),
                fsrs7_v4_r: FsrsFold::retrievability_v4(c4, ss4, c4.last_seq + elapsed),
            });
        }
    }

    Ok(ReplayReport {
        algo_version,
        algo_label: algo_name(algo_version).to_string(),
        deterministic_verified: root1 == root2,
        final_state_root: blake3::Hash::from_bytes(root1).to_hex().to_string(),
        steps,
        fsrs6_vs_fsrs7,
    })
}

pub fn render_replay_text(r: &ReplayReport) -> String {
    let mut out = format!(
        "=== VESTIGE STRATA REPLAY | {} | bit-exact={} ===\n",
        r.algo_label, r.deterministic_verified
    );
    for s in &r.steps {
        let ss = s
            .s_short_days
            .map_or_default(|v| format!(" S_short={v:>6.2}d"));
        let _ = writeln!(
            out,
            "  step {:>2} | seq={:<3} G={} | S={:>6.2}d{ss} D={:.2} | root={} cp={}",
            s.step,
            s.event_seq,
            s.rating,
            s.s_long_days,
            s.difficulty,
            s.state_root,
            s.checkpoint_hash
        );
    }
    let _ = writeln!(out, "Final BLAKE3 state_root: {}", r.final_state_root);
    if !r.fsrs6_vs_fsrs7.is_empty() {
        out.push_str("\n--- FSRS-6 (ALGO_V3) vs FSRS-7 (ALGO_V4) Retention Curve ---\n");
        for cmp in &r.fsrs6_vs_fsrs7 {
            let _ = writeln!(
                out,
                "  +{:>2}d | FSRS-6 R = {:>5.1}% | FSRS-7 R = {:>5.1}%",
                cmp.elapsed_days,
                cmp.fsrs6_v3_r * 100.0,
                cmp.fsrs7_v4_r * 100.0
            );
        }
    }
    out
}

fn hex_prefix(bytes: &[u8; 32], chars: usize) -> String {
    blake3::Hash::from_bytes(*bytes)
        .to_hex()
        .chars()
        .take(chars)
        .collect()
}
