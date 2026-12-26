use super::*;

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

pub(super) fn mk_turn(id: &str, role: &str, content: &str) -> Turn {
    Turn {
        id: id.to_string(),
        role: role.to_string(),
        content: content.to_string(),
        links: Vec::new(),
        stability: 0.0,
    }
}

pub(super) fn mk_session(id: &str, date: &str, timestamp: i64, turns: Vec<Turn>) -> Session {
    Session {
        id: id.into(),
        date: date.into(),
        timestamp,
        turns,
    }
}

pub(super) fn run_rank_case(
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
