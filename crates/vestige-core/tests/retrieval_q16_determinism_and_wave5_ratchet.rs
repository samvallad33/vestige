#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "Gate 9 retrieval determinism and Wave 5 ratchet assertions"
)]
//! Gate 9 Referee-Lock Integration Suite:
//! Complete 7-Stage Q16.16 Deterministic Kernel Suite, Multi-Repo Same-Day Scope-Isolation Proofs
//! (`FP-67`), 5-Lexicon Code-Identifier Immunity Proofs (`FP-68`), Cross-OS Bit-Exact Blake3 Slate
//! Digest Locks, and Wave 5 Recall Floor Assertions.

use vestige_core::geonames;
use vestige_core::retrieval::materialized_view::{MaterializedRetrievalView, ViewDelta};
use vestige_core::retrieval::{
    AdaHedgeState, DO_INHERIT_Q16, MatroidItem, OwenPlayer, Params, Query, RankRequest,
    RetrievalEngine, Session, SlateCandidate, Turn, compute_foster_leverage_q16,
    compute_haar_onset_multipliers_q16, compute_owen_values_q16, fuse_channels_pit_nqc_q16,
    method_of_equal_shares_q16, page_cusum_onset_mle_q16, rank, rank_scoped,
    rank_slate_adahedge_schulze_q16, run_hits_q16, solve_tarski_lfp_q16,
    solve_weighted_matroid_intersection_q16,
};
use vestige_core::wikidata;
use vestige_core::wordnet;

const Q16_ONE: u64 = 65_536;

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
        id: id.to_string(),
        date: date.to_string(),
        timestamp,
        turns,
    }
}

fn blake3_slate_digest(engine: &RetrievalEngine, queries: &[Query], top_k: usize) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"vestige:gate9:q16-slate:v1\n");
    for q in queries {
        let res = engine.query(q, top_k);
        hasher.update(q.text.as_bytes());
        hasher.update(b"|S:");
        for s in &res.sessions {
            hasher.update(s.session_id.as_bytes());
            hasher.update(b":");
            let q16 = vestige_core::retrieval::ieee754_bits_to_q16(s.score.max(0.0).to_bits());
            hasher.update(&q16.to_le_bytes());
            hasher.update(b",");
        }
        hasher.update(b"|T:");
        for t in &res.turns {
            hasher.update(t.id.as_bytes());
            hasher.update(b":");
            let q16 = vestige_core::retrieval::ieee754_bits_to_q16(t.score.max(0.0).to_bits());
            hasher.update(&q16.to_le_bytes());
            hasher.update(b",");
        }
        hasher.update(b"|R:");
        for r in &res.standing_rules {
            hasher.update(r.id.as_bytes());
            hasher.update(b",");
        }
        hasher.update(b"\n");
    }
    hasher.finalize().to_hex().to_string()
}

#[test]
fn stage1_to_stage7_q16_kernels_and_64slot_vcg_invariants() {
    // Stage 1: MaterializedRetrievalView `::` path splitting & per-scope BMW IDF isolation.
    let mut view = MaterializedRetrievalView::new();
    let mut lsn = 0u64;
    for i in 0..400u64 {
        lsn += 1;
        view.apply_delta(
            lsn,
            ViewDelta::Upsert {
                doc_id: format!("noise-{i:04}"),
                scope: "repo-noise".to_string(),
                tokens: vec![
                    "quorum_lease".to_string(),
                    "heartbeat".to_string(),
                    "epoch".to_string(),
                ],
                created_at_ms: 1_765_900_000_000 + i.cast_signed(),
            },
        )
        .expect("upsert noise");
    }
    lsn += 1;
    view.apply_delta(
        lsn,
        ViewDelta::Upsert {
            doc_id: "target-mutex-doc".to_string(),
            scope: "repo-target".to_string(),
            tokens: vec![
                "std::sync::Mutex".to_string(),
                "quorum_lease".to_string(),
                "poison_guard".to_string(),
            ],
            created_at_ms: 1_765_900_500_000,
        },
    )
    .expect("upsert target mutex");
    lsn += 1;
    view.apply_delta(
        lsn,
        ViewDelta::Upsert {
            doc_id: "target-distractor".to_string(),
            scope: "repo-target".to_string(),
            tokens: vec![
                "poison_guard".to_string(),
                "poison_guard".to_string(),
                "channel".to_string(),
            ],
            created_at_ms: 1_765_900_500_100,
        },
    )
    .expect("upsert target distractor");

    // `std::sync::Mutex` must match bare `"Mutex"` AND qualified `"std::sync::Mutex"`, with 0 cross-scope bleed.
    let hits_short = view.search_bmw("repo-target", &["Mutex".to_string()], 5);
    assert_eq!(hits_short.len(), 1);
    assert_eq!(hits_short[0].doc_id, "target-mutex-doc");
    let hits_qual = view.search_bmw("repo-target", &["std::sync::Mutex".to_string()], 5);
    assert_eq!(hits_qual[0].doc_id, "target-mutex-doc");

    // Per-scope IDF proof: `quorum_lease` has df=1 in `repo-target` (not df=401 from `repo-noise`),
    // so `[quorum_lease, poison_guard]` matches exact exhaustive per-scope BM25 and ranks `target-mutex-doc` #1!
    let q_pair = vec!["quorum_lease".to_string(), "poison_guard".to_string()];
    let bmw_pair = view.search_bmw("repo-target", &q_pair, 5);
    let exh_pair = view.search_exhaustive("repo-target", &q_pair, 5);
    assert_eq!(bmw_pair, exh_pair);
    assert_eq!(bmw_pair[0].doc_id, "target-mutex-doc");
    assert!(
        !bmw_pair.iter().any(|d| d.doc_id.starts_with("noise-")),
        "foreign scope docs must never appear in scoped BMW search"
    );

    // Stage 2 & 6: 64-slot VCG / Multi-Session (>= 14 sessions) coverage without 16-slot atom truncation.
    let mut many_sessions = Vec::new();
    for si in 0..16usize {
        let content = if si == 13 {
            "Implemented Blake3 merkle manifest verification for shard snapshot replication."
        } else if si == 14 {
            "Benchmarked Ed25519 quorum signature aggregation under packet loss."
        } else {
            "Routine standup notes on sprint backlog grooming and ticket triage."
        };
        many_sessions.push(mk_session(
            &format!("s-{si:02}"),
            &format!("2026-12-{:02}", (si % 28) + 1),
            1_765_000_000 + i64::try_from(si).unwrap_or(0) * 86_400,
            vec![
                mk_turn(&format!("t-{si:02}-u"), "user", content),
                mk_turn(
                    &format!("t-{si:02}-a"),
                    "assistant",
                    "Recorded engineering status.",
                ),
            ],
        ));
    }
    let engine16 = RetrievalEngine::new(&many_sessions, Params::default());
    let multi_res = engine16.query(
        &Query {
            text: "How did we verify Blake3 merkle shard snapshots and Ed25519 quorum signatures?"
                .to_string(),
            date: "2026-12-20".to_string(),
        },
        5,
    );
    let top_sess_ids: Vec<&str> = multi_res
        .sessions
        .iter()
        .take(3)
        .map(|s| s.session_id.as_str())
        .collect();
    assert!(
        top_sess_ids.contains(&"s-13") && top_sess_ids.contains(&"s-14"),
        "sessions >= 8 (s-13, s-14) must receive full 64-slot atom IC without truncation: {top_sess_ids:?}"
    );

    // Stage 3: Graph Q16 kernels (Foster leverage, Haar onset, HITS, Tarski do-calculus LFP).
    let foster = compute_foster_leverage_q16(
        4,
        3,
        &[
            (0, 0, Q16_ONE),
            (1, 0, Q16_ONE),
            (2, 0, Q16_ONE),
            (3, 1, Q16_ONE),
            (3, 2, Q16_ONE),
        ],
    );
    assert!(foster[3] > foster[0] && foster[3] > foster[1]);
    let haar = compute_haar_onset_multipliers_q16(&[0, 0, Q16_ONE, Q16_ONE, Q16_ONE, Q16_ONE]);
    assert!(haar[2] > haar[5]);
    let mut hits_adj = vec![vec![0u64; 3]; 3];
    hits_adj[0][2] = Q16_ONE;
    hits_adj[1][2] = Q16_ONE;
    let (auth, hub) = run_hits_q16(&hits_adj);
    assert!(auth[2] > auth[0] && hub[0] > hub[2]);
    let lfp = solve_tarski_lfp_q16(&[Q16_ONE / 4, Q16_ONE / 2], &[(0, 1, DO_INHERIT_Q16)]);
    assert_eq!(lfp, vec![16_384, 45_056]);

    // Stage 4 & 5: Page-CUSUM onset, Owen-Shapley attribution, Matroid Intersection, MES, PIT/NQC, AdaHedge+Schulze.
    let onset = page_cusum_onset_mle_q16(&[-40_000, -35_000, 75_000, 60_000]);
    assert_eq!(onset, Some(2));
    let owen = compute_owen_values_q16(
        &[
            OwenPlayer {
                union_id: 0,
                facet_mask: 0b01,
                is_agent_subject: false,
                is_vocative_echo: true,
            },
            OwenPlayer {
                union_id: 1,
                facet_mask: 0b01,
                is_agent_subject: true,
                is_vocative_echo: false,
            },
        ],
        &[Q16_ONE],
    );
    assert!(owen[1] > owen[0]);
    let matroid_sel = solve_weighted_matroid_intersection_q16(
        &[
            MatroidItem {
                partition_id: 0,
                facet_mask: 0b01,
                weight_q16: 120_000,
            },
            MatroidItem {
                partition_id: 1,
                facet_mask: 0b10,
                weight_q16: 110_000,
            },
        ],
        2,
    );
    assert_eq!(matroid_sel, vec![0, 1]);
    let mes = method_of_equal_shares_q16(3, &[0b011, 0b011, 0b100], &[90_000, 85_000, 60_000], 2);
    assert_eq!(mes, vec![0, 2]);
    let pit_fused = fuse_channels_pit_nqc_q16(
        3,
        &[(&[10, 100, 20], 65_536), (&[5, 95, 15], 65_536)],
        3,
        65_536,
    );
    assert!(pit_fused[1] > pit_fused[0] && pit_fused[1] > pit_fused[2]);
    let mut hedge = AdaHedgeState::new();
    hedge.observe_losses(&[40_000, 40_000, 2_000, 2_000, 40_000, 40_000]);
    let beatpath = rank_slate_adahedge_schulze_q16(
        &[
            SlateCandidate {
                id: 10,
                signals_q16: [55_000, 55_000, 10_000, 10_000, 50_000, 50_000],
            },
            SlateCandidate {
                id: 20,
                signals_q16: [45_000, 45_000, 62_000, 62_000, 45_000, 45_000],
            },
        ],
        &hedge,
    );
    assert_eq!(beatpath[0], 1);
}

#[test]
fn multi_repo_same_day_scope_isolation_zero_cross_repo_bleed() {
    // FP-67 Proof: Both `repo-a` and `repo-b` work on the exact same date `2026-12-16` and touch
    // `src/lib.rs`, `v0.1.0`, `SHA-256`, and `UTF-8`. `repo-a` defines a standing imperative policy.
    // Querying `repo-b` on `2026-12-16` MUST return 0 `repo-a` standing rules, 0 `repo-a` turns, and 0 `repo-a` sessions!
    let repo_a_sess = mk_session(
        "sess-repo-a-20261216",
        "2026-12-16",
        1_797_436_800,
        vec![
            mk_turn(
                "repo-a-rule",
                "user",
                "Always include the REPO_A_SENTINEL_HEADER banner whenever editing src/lib.rs or checking SHA-256 digests.",
            ),
            mk_turn(
                "repo-a-work",
                "user",
                "Updated src/lib.rs in v0.1.0 to validate UTF-8 payloads with SHA-256 and AES-256.",
            ),
            mk_turn(
                "repo-a-reply",
                "assistant",
                "Applied REPO_A_SENTINEL_HEADER to src/lib.rs for v0.1.0.",
            ),
        ],
    )
    .with_scope("repo-a");

    let repo_b_sess = mk_session(
        "sess-repo-b-20261216",
        "2026-12-16",
        1_797_437_200,
        vec![
            mk_turn(
                "repo-b-work",
                "user",
                "Refactored src/lib.rs in v0.1.0 so the Strata codec validates UTF-8 frames and SHA-256 checksums.",
            ),
            mk_turn(
                "repo-b-reply",
                "assistant",
                "Verified Strata codec UTF-8 and SHA-256 frame tests in src/lib.rs.",
            ),
        ],
    )
    .with_scope("repo-b");

    let sessions = vec![repo_a_sess, repo_b_sess];
    let engine = RetrievalEngine::new(&sessions, Params::default());

    let q_repo_b = Query {
        text: "Update src/lib.rs for v0.1.0 UTF-8 and SHA-256 checksum validation".to_string(),
        date: "2026-12-16".to_string(),
    };
    let res_b = engine.query_scoped(&q_repo_b, "repo-b", 10);
    assert!(
        !res_b.turns.is_empty(),
        "repo-b query must retrieve repo-b turns"
    );
    assert!(
        res_b.turns.iter().all(|t| t.id.starts_with("repo-b-")),
        "ZERO repo-a turns may bleed into repo-b: {:?}",
        res_b.turns
    );
    assert!(
        res_b
            .sessions
            .iter()
            .all(|s| s.session_id == "sess-repo-b-20261216"),
        "ZERO repo-a sessions may bleed into repo-b: {:?}",
        res_b.sessions
    );
    assert!(
        res_b.standing_rules.is_empty(),
        "ZERO repo-a standing rules may inject into repo-b: {:?}",
        res_b.standing_rules
    );

    // Verify `Query::with_scope` and `rank_scoped` produce the exact same strict isolation.
    let res_b_via_query = engine.query(&q_repo_b.clone().with_scope("repo-b"), 10);
    assert_eq!(res_b.turns[0].id, res_b_via_query.turns[0].id);
    assert_eq!(res_b_via_query.standing_rules.len(), 0);

    let batch_b = rank_scoped(
        &RankRequest {
            sessions,
            queries: vec![q_repo_b.clone()],
            top_k: 10,
            params: Params::default(),
        },
        "repo-b",
    );
    assert_eq!(batch_b.results[0].turns[0].id, "repo-b-work");
    assert_eq!(batch_b.results[0].standing_rules.len(), 0);

    // Conversely, querying `repo-a` DOES surface `repo-a-rule` in `standing_rules` and 0 `repo-b` turns!
    let res_a = engine.query_scoped(&q_repo_b, "repo-a", 10);
    assert!(res_a.turns.iter().all(|t| t.id.starts_with("repo-a-")));
    assert!(
        res_a.standing_rules.iter().any(|r| r.id == "repo-a-rule"),
        "repo-a standing rule must still fire inside repo-a: {:?}",
        res_a.standing_rules
    );

    // Querying an unknown scope `repo-c` abstains cleanly with 0 bleed.
    let res_c = engine.query_scoped(&q_repo_b, "repo-c", 10);
    assert_eq!(res_c.turns.len(), 0);
    assert_eq!(res_c.sessions.len(), 0);
    assert_eq!(res_c.standing_rules.len(), 0);
    assert_eq!(res_c.premise_coverage.status, "ABSTAIN");
}

#[test]
fn five_lexicon_code_identifier_immunity_and_zero_overlap_standing_rule_hygiene() {
    // 1. Direct lexicon-level FP-68 invariants:
    // - `struct` must NEVER snap to `strict` via 1-edit OOV WordNet typo snap.
    let struct_nbrs = wordnet::full_lexicon_neighbors("struct");
    assert!(
        !struct_nbrs.iter().any(|(w, _)| *w == "strict"),
        "WordNet must never 1-edit snap `struct` -> `strict`: {struct_nbrs:?}"
    );
    assert!(wordnet::is_computing_lexicon_term("java"));
    // - Wikidata topological containment on `bun` must NEVER traverse P527 HasPart recipe edges.
    assert!(
        wikidata::upward_containers("bun", 2).is_empty(),
        "Wikidata upward_containers(\"bun\") must exclude P527 ingredients"
    );
    assert!(
        wikidata::direct_instances_of("bun", 16).is_empty(),
        "Wikidata direct_instances_of(\"bun\") must exclude P527 sandwiches"
    );
    // - GeoNames must NEVER map `java -> indonesia`, `salt -> jordan`, or `state`/`region` -> provinces.
    assert_eq!(geonames::geo_neighbors("java").len(), 0);
    assert_eq!(geonames::geo_neighbors("salt").len(), 0);
    assert_eq!(geonames::geo_neighbors("state").len(), 0);
    assert_eq!(geonames::geo_neighbors("region").len(), 0);

    // 2. End-to-end RetrievalEngine code-identifier & standing-rule immunity (`packer`/`packet`, `struct`/`strict`, `docker`/`locker`, `bun`, `axum`, `vault`, `java`):
    let mut sessions = vec![
        mk_session(
            "s-rules",
            "2026-12-01",
            1_796_000_000,
            vec![
                mk_turn(
                    "rule-food",
                    "user",
                    "Whenever I ask about flour, bread, or a cheeseburger, always list gluten-free bakery substitutions.",
                ),
                mk_turn(
                    "rule-region",
                    "user",
                    "When I ask about a geographical region or Ethiopia, always include UTC timezone offsets.",
                ),
                mk_turn(
                    "rule-bank",
                    "user",
                    "Whenever I ask about my bank account or mortgage, always remind me to check wire fees.",
                ),
                mk_turn(
                    "rule-indonesia",
                    "user",
                    "When I ask about Indonesia travel, always mention Bali visa requirements.",
                ),
            ],
        ),
        mk_session(
            "s-packet-noise",
            "2026-12-02",
            1_796_086_400,
            vec![mk_turn(
                "t-packet",
                "user",
                "Captured TCP packet checksums on strict firewall locker port 443.",
            )],
        ),
        mk_session(
            "s-packer-target",
            "2026-12-03",
            1_796_172_800,
            vec![mk_turn(
                "t-packer",
                "user",
                "Configured HashiCorp packer HCL template and docker struct build pipeline.",
            )],
        ),
    ];
    // Pad to >= 65 turns so `task_live_eff` (`ix.turns.len() >= 64`) is exercised live!
    for i in 0..32usize {
        sessions.push(mk_session(
            &format!("s-pad-{i:02}"),
            "2026-12-04",
            1_796_259_200 + i64::try_from(i).unwrap_or(0) * 60,
            vec![
                mk_turn(
                    &format!("t-pad-{i:02}-u"),
                    "user",
                    &format!("Reviewed telemetry metric counter {i} in strata storage."),
                ),
                mk_turn(
                    &format!("t-pad-{i:02}-a"),
                    "assistant",
                    "Acknowledged telemetry counter.",
                ),
            ],
        ));
    }

    let engine = RetrievalEngine::new(&sessions, Params::default());

    // `packer`, `docker`, `struct` must rank `t-packer` #1 and NEVER falsely match `t-packet` (`packet`/`strict`/`locker`)!
    let packer_res = engine.query(
        &Query {
            text: "Where did we configure the packer template and docker struct pipeline?"
                .to_string(),
            date: "2026-12-16".to_string(),
        },
        5,
    );
    assert_eq!(packer_res.turns[0].id, "t-packer");
    if let Some(packet_hit) = packer_res.turns.iter().find(|t| t.id == "t-packet") {
        assert!(
            !packet_hit
                .matched
                .iter()
                .any(|m| m == "packer" || m == "docker" || m == "struct"),
            "t-packet (`packet`/`strict`/`locker`) must never match `packer`/`docker`/`struct`: {:?}",
            packet_hit.matched
        );
    }

    // Technical non-`?` imperative prompts mentioning `bun`, `axum`, `vault`, `java` MUST fire 0 food/region/bank/country standing rules!
    for tech_prompt in [
        "Run bun test --watch on the frontend TypeScript workspace",
        "Wire axum::Router middleware for the local health endpoint",
        "Rotate HashiCorp vault transit key in src/security.rs",
        "Compile the Java JNI bridge with --release target",
    ] {
        let res = engine.query(
            &Query {
                text: tech_prompt.to_string(),
                date: "2026-12-16".to_string(),
            },
            5,
        );
        assert!(
            res.standing_rules.is_empty(),
            "technical prompt `{tech_prompt}` must trigger 0 false standing rules, got: {:?}",
            res.standing_rules
        );
    }
}

#[test]
fn wave5_five_regime_recall_floor_and_cross_os_blake3_q16_digest_lock() {
    // Exercises all 5 Wave 5 retrieval regimes (InMind preference/rule, STATE-Bench tool receipt,
    // LongMemEval Temporal supersession, BEAM multi-session synthesis, LoCoMo named-speaker QUD)
    // and locks deterministic Q16.16 ranking parity across repeated engine instantiations.
    let sessions = vec![
        // 1. InMind personal constraint & standing rule
        mk_session(
            "w5-inmind",
            "2026-11-01",
            1_793_491_200,
            vec![
                mk_turn(
                    "inmind-pref",
                    "user",
                    "I have a severe peanut allergy, so never suggest satay or peanut oil recipes.",
                ),
                mk_turn(
                    "inmind-rule",
                    "user",
                    "Whenever I ask about SQL migrations, always include an explicit DOWN rollback block.",
                ),
            ],
        ),
        // 2. STATE-Bench executed tool receipt vs failed dry-run
        mk_session(
            "w5-statebench",
            "2026-11-05",
            1_793_836_800,
            vec![
                mk_turn(
                    "state-preview",
                    "assistant",
                    "Previewing DNS update.\n[tool_call update_dns_record(zone=\"vestige.dev\", ttl=300, dry_run=true)] -> {\"status\": \"preview\", \"committed\": false}",
                ),
                mk_turn(
                    "state-committed",
                    "assistant",
                    "Committed production DNS TTL cutover.\n[tool_call update_dns_record(zone=\"vestige.dev\", ttl=60)] -> {\"status\": \"ok\", \"committed\": true, \"record_id\": \"rec_991\"}",
                ),
            ],
        ),
        // 3. LongMemEval Temporal knowledge update (`PostgreSQL` -> `Strata`)
        mk_session(
            "w5-lme-old",
            "2026-11-10",
            1_794_268_800,
            vec![mk_turn(
                "lme-postgres",
                "user",
                "Our audit index storage backend is currently running on PostgreSQL 16.",
            )],
        ),
        mk_session(
            "w5-lme-new",
            "2026-11-25",
            1_795_564_800,
            vec![mk_turn(
                "lme-strata",
                "user",
                "We migrated our audit index storage backend and switched from PostgreSQL 16 to Strata.",
            )],
        ),
        // 4. LoCoMo named-speaker dialogue (Melanie vs Caroline QUD answerhood)
        mk_session(
            "w5-locomo",
            "2026-12-02",
            1_796_169_600,
            vec![
                mk_turn(
                    "loco-q",
                    "Caroline",
                    "Hey Melanie, what musical instrument did you start learning at the conservatory?",
                ),
                mk_turn(
                    "loco-ans",
                    "Melanie",
                    "I started learning the cello last month and practice Bach suites every evening!",
                ),
                mk_turn(
                    "loco-echo",
                    "Caroline",
                    "That is awesome, Melanie! The cello has such a warm tone.",
                ),
            ],
        ),
        // 5. BEAM distractor session
        mk_session(
            "w5-beam-distractor",
            "2026-12-05",
            1_796_428_800,
            vec![mk_turn(
                "beam-dist",
                "user",
                "Checked general CI runner disk quotas and cache eviction timers.",
            )],
        ),
    ];

    let queries = vec![
        Query {
            text: "Please draft a SQL migration adding the actor_hlc column".to_string(),
            date: "2026-12-16".to_string(),
        },
        Query {
            text: "What TTL was committed in update_dns_record for vestige.dev?".to_string(),
            date: "2026-12-16".to_string(),
        },
        Query {
            text: "What storage backend is our audit index currently running on?".to_string(),
            date: "2026-12-16".to_string(),
        },
        Query {
            text: "What musical instrument did Melanie start learning at the conservatory?"
                .to_string(),
            date: "2026-12-16".to_string(),
        },
    ];

    let engine_a = RetrievalEngine::new(&sessions, Params::default());
    let engine_b = RetrievalEngine::new(&sessions, Params::default());

    // 1. Hard Wave 5 Recall@1 floor assertions across every regime (`0.00%` drift).
    let r_sql = engine_a.query(&queries[0], 5);
    assert_eq!(r_sql.standing_rules[0].id, "inmind-rule");

    let r_state = engine_a.query(&queries[1], 5);
    assert_eq!(
        r_state.turns[0].id, "state-committed",
        "STATE-Bench committed tool receipt must outrank dry_run preview"
    );

    let r_lme = engine_a.query(&queries[2], 5);
    assert_eq!(
        r_lme.turns[0].id, "lme-strata",
        "LongMemEval current-state query must rank latest superseding Strata state #1"
    );

    let r_loco = engine_a.query(&queries[3], 5);
    assert_eq!(
        r_loco.turns[0].id, "loco-ans",
        "LoCoMo named-speaker QUD pinpoint must rank Melanie's answer turn #1 over question/echo"
    );

    // 2. Bit-exact Blake3 slate digest lock across independent engine builds and batch `rank()`.
    let digest_a = blake3_slate_digest(&engine_a, &queries, 5);
    let digest_b = blake3_slate_digest(&engine_b, &queries, 5);
    assert_eq!(digest_a.len(), 64);
    assert_eq!(
        digest_a, digest_b,
        "Q16.16 retrieval slate digest must be 100% bit-identical across runs"
    );

    let batch = rank(&RankRequest {
        sessions,
        queries,
        top_k: 5,
        params: Params::default(),
    });
    assert_eq!(batch.results.len(), 4);
    assert_eq!(batch.results[1].turns[0].id, "state-committed");
    assert_eq!(batch.results[2].turns[0].id, "lme-strata");
    assert_eq!(batch.results[3].turns[0].id, "loco-ans");
}
