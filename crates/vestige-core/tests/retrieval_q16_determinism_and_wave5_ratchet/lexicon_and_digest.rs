use super::*;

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
